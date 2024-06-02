import copy
import torch
from torch import distributions as D
from torch._C import _LinAlgError
from torch import optim, nn
from transform import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)

"""
Converts block diagonal submatrices (T, state_dim, state_dim)
and block offdiagonal submatrices (T - 1, state_dim, state_dim)
into a dense bi/tridiagonal matrix of size (T*state_dim, T*state_dim)
"""
def vec_to_trid(diag, off, upper=True): # off must be block *lower* off diagonal
    T, state_dim, _ = diag.shape
    trid = torch.zeros((T*state_dim, T*state_dim), device=device)
    
    for t in range(T):
        i = t * state_dim
        trid[i:i+state_dim, i:i+state_dim] = diag[t]
        if t > 0:
            trid[i:i+state_dim, i-state_dim:i] = off[t-1]       # lower diagonal
            if upper:
                trid[i-state_dim:i, i:i+state_dim] = off[t-1].T # upper diagonal
            
    return trid

"""
Converts a dense symmetric tridiagonal matrix of size (T*state_dim, T*state_dim)
into a block diagonal submatrices (T, state_dim, state_dim)
and a block offdiagonal submatrices (T - 1, state_dim, state_dim)
"""
def trid_to_vec(trid, state_dim):
    trid_dim, _ = trid.shape
    T = trid_dim // state_dim
    diag = torch.zeros((T, state_dim, state_dim))
    off = torch.zeros((T - 1, state_dim, state_dim))
    
    for t in range(T):
        i = t * state_dim
        diag[t] = trid[i:i+state_dim, i:i+state_dim]
        if t > 0:
            off[t-1] = trid[i:i+state_dim, i-state_dim:i]
        
    return diag, off

# Block tridiagonal matrix inverse: (dense) Sigma -> (block-trid) Lambda
def block_trid_inv(sigma_diag, sigma_off, symmetric=True):
    B, T, state_dim, _ = sigma_diag.shape
    
    # Invert all submatrices along the tridiagonal (i.e. the maximal cliques)
    P_c = []
    for t in range(T-1):
        diag1 = sigma_diag[:, t]
        diag2 = sigma_diag[:, t+1]
        off = sigma_off[:, t]
        #print(diag1.shape, diag2.shape, off.shape)
        top = torch.cat((diag1, off.mT), dim=-1)
        bot = torch.cat((off, diag2), dim=-1)
        clique = torch.cat((top, bot), dim=-2)
        assert clique.shape[-2:] == ((state_dim*2, state_dim*2))
        P_c.append(clique)
    P_c = torch.stack(P_c, dim=-3)
    P_c_inv = torch.linalg.inv(P_c)
    #print(P_c_inv)
        
    # Add to lambda_diag and lambda_off
    lambda_diag = torch.zeros((B, T, state_dim, state_dim))
    lambda_off = torch.zeros((B, T-1, state_dim, state_dim))
    for t in range(T - 1):
        #print(t)
        lambda_diag[:, t] += P_c_inv[:, t, :state_dim, :state_dim]   # top left
        lambda_diag[:, t+1] += P_c_inv[:, t, state_dim:, state_dim:] # bottom right
        lambda_off[:, t] += P_c_inv[:, t, state_dim:, :state_dim]    # bottom left
        
    # Invert the separator sets
    P_s_inv = torch.linalg.inv(sigma_diag[:, 1:-1])
        
    # Subtract from lambda_diag
    lambda_diag[:, 1:-1] -= P_s_inv
    
    if symmetric:
        lambda_diag = (lambda_diag + lambda_diag.mT) / 2.0
    
    return lambda_diag, lambda_off

# Block Cholesky
def block_chol(lambda_diag, lambda_off):
    T = lambda_diag.shape[-3]
    chol_diag = [cholesky(lambda_diag[..., 0, :, :])]
    chol_off = []
    for t in range(1, T):
        chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].mT, lambda_off[..., t-1, :, :], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
        chol_diag_sq = lambda_diag[..., t, :, :] - chol_off_prev @ chol_off_prev.mT
        chol_diag_t = cholesky((chol_diag_sq + chol_diag_sq.mT)/2.0)
        chol_off.append(chol_off_prev)
        chol_diag.append(chol_diag_t)
    chol_diag = torch.stack(chol_diag, dim=-3) # (T, state_dim, state_dim)
    chol_off = torch.stack(chol_off, dim=-3)   # (T - 1, state_dim, state_dim)
    #assert torch.all(D.constraints.lower_cholesky.check(chol_diag))
    return chol_diag, chol_off

# Matrix multiply Ax, where A is a tridiagonal matrix
def trid_matmul(diag, off, x):
    #print(diag.shape, off.shape, x.shape)
    zero_off = torch.cat((torch.zeros(1, device=device), off))
    off_zero = torch.cat((off, torch.zeros(1, device=device)))
    tmp_left = torch.stack((zero_off, diag, off_zero), dim=-1) # (T, 3)

    zero_x = torch.cat((torch.zeros(1, device=device), x[:-1]))
    x_zero = torch.cat((x[1:], torch.zeros(1, device=device)))
    #tmp_right = torch.tensor([[i, j, k] for i, j, k in zip(zero_x, x, x_zero)])
    tmp_right = torch.stack((zero_x, x, x_zero), dim=-1)

    return torch.sum(tmp_left * tmp_right, dim=-1)

# Matrix multiply Ax, where A is a block tridiagonal matrix
def block_trid_matmul(diag, off, x): # (T, D, D), (T-1, D, D), (T, D) => (T, D)
    # Dense: (TD, TD) x (TD, ) => (TD, )
    _, state_dim = x.shape
    zero_off = torch.cat((torch.zeros((1, state_dim, state_dim), device=device), off), dim=0) # (T, D, D)
    off_zero = torch.cat((off.mT, torch.zeros((1, state_dim, state_dim), device=device)), dim=0) # (T, D, D)
    tmp_left = torch.cat((zero_off, diag, off_zero), dim=-1) # (T, D, 3D)

    zero_x = torch.cat((torch.zeros((1, state_dim), device=device), x[:-1]), dim=0) # (T, D)
    x_zero = torch.cat((x[1:], torch.zeros((1, state_dim), device=device))) # (T, D)
    tmp_right = torch.cat((zero_x, x, x_zero), dim=-1) # (T, 3D)

    return (tmp_left @ tmp_right.unsqueeze(-1)).squeeze()

# Test block_trid_matmul correctness against dense matmul
#def block_trid_matmul1(diag, off, x, upper=True):
#    a, b = x.shape
#    mat_dense = vec_to_trid(diag, off, upper=upper)
#    return (mat_dense @ x.reshape(-1)).reshape((a, b))

# Maps Lambda (NOT -0.5 Lambda) -> unconstrained Cholesky of Lambda
def nat_to_unc(lambda_diag, lambda_off):
    # Calculate (constrained) chol_diag and chol_off
    chol_diag = block_chol(lambda_diag, lambda_off)
    
    # Transform to unconstrained diagonal entries
    unconstrained_chol_diag = LowerCholeskyTransform(SoftplusTransform()).inv(chol_diag)

    return unconstrained_chol_diag

# Force Cholesky if not PD without throwing an error (prints a warning)
def cholesky(x):
    x = (x + x.mT) / 2.0
    try:
        return torch.linalg.cholesky(x)
    except _LinAlgError:
        eigvals = torch.linalg.eigh(x)[0]
        print('Warning: Input not PD, forcing Cholesky, eigvals <= 0:', eigvals[eigvals <= 0])
        return torch.linalg.cholesky_ex(x)[0]

# Older version of get_prior_features
def get_prior_features1(model, theta, num_samples):
    batch_size, param_dim = theta.shape
    state_dim, T = model.state_dim, model.N
    theta_tmp = (theta * torch.ones((num_samples, 1, 1), device=device)).reshape((-1, param_dim))                            # (num_samples * batch_size, param_dim)
    x = model.sample(num_samples * batch_size, theta_tmp)[0].reshape((num_samples, batch_size, T, state_dim)) # (num_samples, batch_size, T, D)
    
    # Prior mean
    prior_loc = torch.mean(x, 0)                             # (batch_size, T, D)    
    
    # Prior covariance of neighboring states
    batched_cov = torch.vmap(torch.cov)                      # (*M, D, S) -> (*M, D, D)
    x_tmp = torch.cat((x[..., :-1, :], x[..., 1:, :]), dim=-1) # (num_samples, batch_size, T-1, 2D)
    x_tmp = x_tmp.permute((1, 2, 3, 0)).reshape((-1, 2*state_dim, num_samples)) # (batch_size * (T-1), 2D, num_samples)
    prior_cov = batched_cov(x_tmp).reshape((batch_size, T-1, 2*state_dim, 2*state_dim)) # (batch_size, T-1, 2D, 2D)
    cov_prior_diag = torch.cat((prior_cov[..., :state_dim, :state_dim],
                                prior_cov[..., -1, state_dim:, state_dim:].unsqueeze(-3)), dim=-3) # (batch_size, T, D, D)
    cov_prior_off = torch.cat((torch.zeros((batch_size, 1, state_dim, state_dim)),
                               prior_cov[..., state_dim:, :state_dim]), dim=-3)  # (batch_size, T, D, D)
    
    # Turn covariance -> Cholesky(Lambda)
    #precision_prior_diag, precision_prior_off = block_trid_inv(cov_prior_diag, cov_prior_off)
    #chol_prior_diag, chol_prior_off = block_chol(precision_prior_diag, precision_prior_off)
    #chol_prior_diag = LowerCholeskyTransform(SoftplusTransform()).inv(chol_prior_diag)
    #chol_prior_off = torch.cat((chol_prior_off, torch.zeros((batch_size, 1, state_dim, state_dim))), dim=-3) # (batch_size, T, D, D)

    # Concatenate into feature vectors
    features = torch.cat((prior_loc,
                          cov_prior_diag.reshape(batch_size, T, -1),
                          cov_prior_off.reshape(batch_size, T, -1)), dim=-1) # (batch_size, T, D+2D^2)
    assert features.shape == (batch_size, T, state_dim + 2*state_dim**2)
    return features

# Get prior features by sampling from the prior and computing empirical statistics
def get_prior_features(model, theta, num_samples):
    batch_size, param_dim = theta.shape
    state_dim, T = model.state_dim, model.N
    theta_tmp = (theta * torch.ones((num_samples, 1, 1), device=device)).reshape((-1, param_dim)) # (num_samples * batch_size, param_dim)
    x = model.sample(num_samples * batch_size, theta_tmp)[0].reshape((num_samples, batch_size, T, state_dim)) # (num_samples, batch_size, T, D)
    loc_prior = torch.mean(x, 0)                             # (batch_size, T, D)    
    batched_cov = torch.vmap(torch.cov)                      # (batch_size * T, D, num_samples) -> (batch_size * T, D, D)
    x_tmp = torch.cat((x[..., :-1, :], x[..., 1:, :]), dim=-1) # (num_samples, batch_size, T-1, 2D)
    x_tmp = x_tmp.permute((1, 2, 3, 0)).reshape((-1, 2*state_dim, num_samples))
    cov_pair_prior = batched_cov(x_tmp).reshape((batch_size, T-1, 2*state_dim, 2*state_dim)) # (batch_size, T, D, D)    
    
    assert loc_prior.shape == (batch_size, T, state_dim)
    assert cov_pair_prior.shape == (batch_size, T-1, 2*state_dim, 2*state_dim)    
    return loc_prior, cov_pair_prior

# Get obs features: (y, sigma_y) - assumes sigma_y is known
def get_obs_features(y, theta, sigma_obs=None):
    batch_size, num_obs, obs_dim = y.shape
    if sigma_obs is None:
        sigma_obs = theta[..., -1].reshape((-1, 1, 1)) * torch.ones((batch_size, num_obs, obs_dim), device=device)  # (batch_size, num_obs, obs_dim)
    assert sigma_obs.shape == (batch_size, num_obs, obs_dim)
    return (y, sigma_obs) # (y, sigma_y)

# Get neural network encoder input: prior features, obs features
def get_encoder_input(model, theta, y, num_samples=500, theta_obs=None):
    prior_features = get_prior_features(model, theta, num_samples) # (batch_size, T, D+2D^2)
    obs_features = get_obs_features(y, theta, theta_obs)                      # (batch_size, T, D+1)
    return prior_features, obs_features

# Sample time steps with available observations
def sample_obs_idx(model, num_samples, obs_rate, num_obs):
    dist = D.poisson.Poisson(torch.tensor(obs_rate))
    obs_times = []
    for i in range(num_samples):
        tmp = dist.sample((model.T, )).cumsum(dim=0).unique()[:num_obs]
        while len(tmp) != num_obs or (tmp > model.T).any():
            tmp = dist.sample((model.T, )).cumsum(dim=0).unique()[:num_obs]
        obs_times.append(tmp)
    obs_times = torch.stack(obs_times)
    return (obs_times // model.dt).long()

# Initialize NN weights/biases with vals
def custom_init_(tensor, vals):
    print('custom init shapes', tensor.shape, vals.shape)
    if tensor.shape != vals.shape:
        tmp = torch.zeros_like(tensor)
        a, b = vals.shape
        tmp[:a, :b] = vals.clone()
        tensor.data = tmp
    else:
        tensor.data = vals.clone()

# Iterative refinement (inner loop) in semi-amortized inference, or full optimization in classical VI
def infer(*args, **kwargs):
    return infer_man_optim(*args, **kwargs)

# Full optimization manual (works for semi-amortized unrolled gradient)
def infer_man_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx, max_grad_norm=5.0,
                    nat_grad=False, seed=None, train_mode=True, num_samples_prior=500, print_every=False,
                    debug_mode=False, skip_encode=False, theta_obs=None):
    if not skip_encode:
        prior_features, obs_features = get_encoder_input(model, theta, y, num_samples=num_samples_prior, theta_obs=theta_obs)
        # prior_features: (mu_x, cov_pair_x)
        # obs_features: (y, sigma_y)
        q_x.encode(obs_features, y_idx, theta=prior_features, debug_mode=debug_mode)
    else:
        print('Skipped encode')

    # Save initial state of q(x)
    q_x_init = copy.deepcopy(q_x)

    loss_hist = []

    # If eval_mode is on, don't create/retain grad graph at the end of each iteration
    # Otherwise, will cause a memory leak
    create_graph = train_mode
    retain_graph = train_mode
    
    # Fully-optimized inference loop
    batch_size = y.shape[0]
    for jt in range(infer_iters + 1):
        #print(jt)
        loss, nat_params, mean_params = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None, theta_obs=theta_obs)
        if loss is None:
            return None, (loss_hist, nat_params, mean_params)
        loss_hist.append(loss.item())

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            print('Iterative refinement {} loss: {}'.format(jt, loss))
        
        if jt < infer_iters:
            # Take gradient step
            g = q_x.backward(loss, nat_params, mean_params, nat_grad=nat_grad,
                             create_graph=create_graph, retain_graph=retain_graph, scale=1.0 / batch_size)
            if max_grad_norm is not None:
                g = clip_grad_norm(g, max_grad_norm)
            #print('info grad', g[0].mean((0, 1)))
            #print('chol_diag grad', g[1].mean((0, 1)))
            #print('chol_off_grad', g[2].mean((0, 1)))
            q_x.step(infer_lr, g)
            
    return loss, loss_hist, q_x_init

# Full optimization using Torch optimizer (potentially doesn't work for semi-amortized unrolled gradient)
def infer_torch_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx, max_grad_norm=5.0,
                      nat_grad=False, seed=None, train_mode=True, batch_size_prior=500, print_every=False,
                      debug_mode=False, skip_encode=False, theta_obs=None):
    if not skip_encode:
        prior_features, obs_features = get_encoder_input(model, theta, y, num_samples=batch_size_prior, theta_obs=theta_obs)
        # prior_features: (mu_x, cov_pair_x)
        # obs_features: (y, sigma_y)
        q_x.encode(obs_features, y_idx, theta=prior_features, debug_mode=debug_mode)    
    else:
        print('Skipped encode')
    q_x.info = nn.Parameter(q_x.info)
    q_x.chol_diag = nn.Parameter(q_x.chol_diag)
    q_x.chol_off = nn.Parameter(q_x.chol_off)
    #print('Param shapes', q_x.info.shape, q_x.chol_diag.shape, q_x.chol_off.shape)

    # Save initial state of q(x)
    q_x_init = copy.deepcopy(q_x)

    loss_hist = []
    print(infer_lr)
    optimizer = optim.Adagrad(q_x.parameters(), lr=infer_lr, foreach=False)

    # If eval_mode is on, don't create/retain grad graph at the end of each iteration
    # Otherwise, will cause a memory leak
    create_graph = train_mode
    retain_graph = train_mode
    
    # Fully-optimized inference loop
    batch_size = y.shape[0]

    #drift_weights = [] # are these the same for all iters?
    #drift_biases = []

    for jt in range(infer_iters + 1):
        #print(jt)
        optimizer.zero_grad()

        loss, nat_params, mean_params = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None, theta_obs=theta_obs)
        if loss is None:
            return None, (loss_hist, nat_params, mean_params)
        loss_hist.append(loss.item())
        #drift_weights.append(weight_alpha)
        #drift_biases.append(bias_alpha)

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            print('Iterative refinement {} loss: {}'.format(jt, loss))
        
        if jt < infer_iters:
            # Backward and step
            g = q_x.backward(loss, nat_params, mean_params, nat_grad=nat_grad,
                             create_graph=create_graph, retain_graph=retain_graph, scale=1.0 / batch_size)
            q_x.info.grad, q_x.chol_diag.grad, q_x.chol_off.grad = g
            #print(q_x.info.grad.shape)
            #print(q_x.info.grad.mean((0, 1)))
            #print(q_x.chol_diag.grad.mean((0, 1)))
            #print(q_x.chol_off.grad.mean((0, 1)))
            
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(q_x.parameters(), max_grad_norm)
            optimizer.step()
            
    return loss, loss_hist, q_x_init #, drift_weights, drift_biases

def calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None, min_x=None, max_x=None, theta_obs=None):
    if seed is not None:
        torch.manual_seed(seed)
    batch_size = y.shape[0]
    dt, T, p_x0 = model.dt, model.N, model.p_x0
    if model.transform is not None and min_x is None:
        try:
            min_x = model.transform[-1].loc + 1e-6
        except:
            min_x = 1e-6
    
    # Sample x ~ q(x)
    nat_params, mean_params, x_marginal, x, log_abs_det_jac_x, entropy_x = q_x(num_samples, min_x, max_x)

    eta, lambda_diag, lambda_off = nat_params
    mu, sigma, sigma_pair = mean_params
    #print(eta[0].mean(0), lambda_diag[0].mean(0), lambda_off[0].mean(0))
    #print(mu[0].mean(0), sigma[0].mean(0), sigma_pair[0].mean(0))
    #print(entropy_x[0], log_abs_det_jac_x.mean(0)[0])
    #print(x.shape) # torch.Size([50, 100, 101, 3]) > 50, 20, 101, 3
    #print(theta.mean(0))
    #print(mu.mean((0, 1)), sigma.mean((0, 1, 2)), sigma_pair.mean((0, 1, 2)))
    if x is None:
        return None, nat_params, mean_params
    if min_x is not None:
        assert (x < min_x).sum() == 0, x[x < min_x]
    assert x.shape == (num_samples, batch_size, T, model.state_dim)
    assert log_abs_det_jac_x.shape == (num_samples, batch_size) and entropy_x.shape == (batch_size, )
    
    # Compute conditional log p(x|theta)
    #print(theta.shape)
    log_p_x = model.sde_log_prob(x, theta) #, weight_alpha, bias_alpha
    assert log_p_x.shape == (num_samples, batch_size)
    
    # Compute log p(y|x)
    log_p_y = model.obs_log_prob(x_marginal, y, y_idx, theta, scale_obs=theta_obs)
    assert log_p_y.shape == (num_samples, batch_size)

    # Compute negative ELBO loss
    loss = - log_p_x.mean() - log_p_y.mean() - log_abs_det_jac_x.mean() - entropy_x.mean()
    #print(log_p_x.mean(), log_p_y.mean(), log_abs_det_jac_x.mean(), entropy_x.mean())

    return loss, nat_params, mean_params #, weight_alpha, bias_alpha

def straight_through(f, x, *args, **kwargs):
    #print('straight_through', f)
    zero = x - x.detach()
    return f(x, *args, **kwargs).detach() + zero

def clip_grad_norm(grads, max_norm, norm_type=2.0):
    norms = [torch.linalg.vector_norm(g, norm_type) for g in grads]
    total_norm = torch.linalg.vector_norm(torch.stack(norms), norm_type)
    clip_coef = max_norm / (total_norm + 1e-6)
    
    # Note: multiplying by the clamped coef is redundant when the coef is clamped to 1, but doing so
    # avoids a `if clip_coef < 1:` conditional which can require a CPU <=> device synchronization
    # when the gradients do not reside in CPU memory.
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    for g in grads:
        g.detach().mul_(clip_coef_clamped)

    return grads
