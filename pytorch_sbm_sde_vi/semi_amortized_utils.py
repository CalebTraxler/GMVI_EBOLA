import copy
import torch
from torch import distributions as D
from torch._C import _LinAlgError
from torch import optim, nn
from pytorch_sbm_sde_vi.transform import *

from matplotlib import cm
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import time
import sys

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
    lambda_diag = torch.zeros((B, T, state_dim, state_dim)).to(sigma_diag.device)
    lambda_off = torch.zeros((B, T-1, state_dim, state_dim)).to(sigma_diag.device)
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

# Get prior features by sampling from the prior and computing empirical statistics
def get_prior_features(model, theta, num_samples, return_samples=False):
    if return_samples:
        og_batch_size = theta.shape[0]
        theta = theta[:1]
    batch_size, param_dim = theta.shape
    state_dim, T = model.state_dim, model.N
    theta_tmp = (theta * torch.ones((num_samples, 1, 1), device=device)).reshape((-1, param_dim)) # (num_samples * batch_size, param_dim)
    x = model.sample(num_samples * batch_size, theta_tmp)[0].reshape((num_samples, batch_size, T, state_dim)) # (num_samples, batch_size, T, D)
    if model.weight_obs.ndim > 2: # (B x num_samples, num_obs, 4, 3)
        model.weight_obs = model.weight_obs.reshape((num_samples, batch_size) + model.weight_obs.shape[-3:]).mean(0)

    loc_prior = torch.mean(x, 0)                             # (batch_size, T, D)    
    batched_cov = torch.vmap(torch.cov)                      # (batch_size * T, D, num_samples) -> (batch_size * T, D, D)
    x_tmp = torch.cat((x[..., :-1, :], x[..., 1:, :]), dim=-1) # (num_samples, batch_size, T-1, 2D)
    x_tmp = x_tmp.permute((1, 2, 3, 0)).reshape((-1, 2*state_dim, num_samples))
    cov_pair_prior = batched_cov(x_tmp).reshape((batch_size, T-1, 2*state_dim, 2*state_dim)) # (batch_size, T, D, D)    
    
    assert loc_prior.shape == (batch_size, T, state_dim)
    assert cov_pair_prior.shape == (batch_size, T-1, 2*state_dim, 2*state_dim) 
    if return_samples:
        loc_prior = loc_prior * torch.ones((og_batch_size, 1, 1), device=device)
        cov_pair_prior = cov_pair_prior * torch.ones((og_batch_size, 1, 1, 1), device=device)
        return loc_prior, cov_pair_prior, x.squeeze(1)
    return loc_prior, cov_pair_prior

# Get obs features: (y, sigma_y) - assumes sigma_y is known
def get_obs_features(y, theta, model):
    batch_size, num_obs, obs_dim = y.shape
    if model.fix_obs_scale:
        sigma_obs = model.get_obs_sd(theta).reshape((-1, 1, 1)) * torch.ones((batch_size, num_obs, obs_dim), device=device)
    else:
        sigma_obs = model.get_obs_sd(theta).reshape((-1, 1, 1)) * y  # (batch_size, num_obs, obs_dim)
    assert sigma_obs.shape == (batch_size, num_obs, obs_dim)
    return (y, sigma_obs, model.weight_obs) # (y, sigma_y)

# Get neural network encoder input: prior features, obs features
def get_encoder_input(model, theta, y, num_samples=500, return_samples=False):
    prior_features = get_prior_features(model, theta, num_samples, return_samples=return_samples) # (batch_size, T, D+2D^2)
    obs_features = get_obs_features(y, theta, model)                      # (batch_size, T, D+1)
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
def infer_man_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx, max_grad_norm=None, dks=False,
                    nat_grad=False, optimize_natparams=True, optimize_mu=False, seed=None, train_mode=False, 
                    num_samples_prior=500, print_every=False, debug_mode=False, learn_lr=False, mean_loss=False,
                    no_pbar=False, skip_encode=False, lr_decay_factor=1., normalize_grads=False, copy_init=True, 
                    return_times=False):
    if train_mode:
        no_pbar = True

    start = time.time()

    if not skip_encode:
        prior_features, obs_features = get_encoder_input(model, theta, y, num_samples=num_samples_prior)
        # prior_features: (mu_x, cov_pair_x)
        # obs_features: (y, sigma_y)
        q_x.encode(obs_features, y_idx, theta=prior_features, debug_mode=debug_mode)

    if hasattr(q_x, 'lambda_diag_skip'):
        del q_x.lambda_diag_skip
        del q_x.lambda_off_skip
    # Save initial state of q(x)
    if copy_init:
        q_x_init = copy.deepcopy(q_x)
    else:
        q_x_init = None

    loss = np.inf
    loss_hist = []
    seq_losses = []
    times = []

    # If eval_mode is on, don't create/retain grad graph at the end of each iteration
    # Otherwise, will cause a memory leak
    create_graph = train_mode
    retain_graph = train_mode
    
    # Fully-optimized inference loop
    batch_size = y.shape[0]
    if not no_pbar:
        pbar = tqdm(total=infer_iters + 1, file=sys.stdout)

    starting_lr = infer_lr
    ending_lr = infer_lr * lr_decay_factor
    if learn_lr:
        starting_lr = starting_lr #* q_x.beta[0].exp()
        ending_lr = ending_lr #* q_x.beta[0].exp() * q_x.beta[1].exp()

    if normalize_grads:
        m = (0., 0., 0.)
        v = 0.
        if learn_lr:
            beta_m = q_x.beta[2].exp() * 0.2
            beta_v = q_x.beta[3].exp() * 0.2
        else:
            beta_m = 0.2
            beta_v = 0.2

    for jt in range(infer_iters + 1):

        try:
            if dks:
                loss, nat_params, mean_params, seq_loss = calc_elbo_dks(num_samples, q_x, model, y, seed=None)
            else:
                loss, nat_params, mean_params, seq_loss = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None)
        except ValueError:
            print("Exiting early on iteration {}".format(jt))
            return loss, loss_hist, seq_losses, q_x_init

        if mean_loss:
            loss_hist.append(loss)
        else:
            loss_hist.append(loss.item())

        seq_losses.append(seq_loss.detach())
#         seq_losses.append(mean_params[0].detach()) # dissertation

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters and not no_pbar:
            pbar.write('Iterative refinement {} loss: {}'.format(jt, loss))
        
        if jt < infer_iters:
            # Take gradient step
            g = q_x.backward(loss, nat_params, mean_params, nat_grad=nat_grad,
                             create_graph=create_graph, retain_graph=retain_graph, scale=1.0 / batch_size)
            if max_grad_norm is not None:
                g = clip_grad_norm(g, max_grad_norm)

            if normalize_grads:
                g_norm = (g[0]**2).sum([-2,-1]) + (g[1]**2).sum([-3,-2,-1]) + (g[2]**2).sum([-3,-2,-1]) + 1e-6
                v = beta_v * v + (1-beta_v) * g_norm.unsqueeze(-1).unsqueeze(-1)
                v_hat = (v/(1-beta_v**(jt+1))).sqrt()

                m = (beta_m * m[0] + (1-beta_m) * g[0], beta_m * m[1] + (1-beta_m) * g[1], beta_m * m[2] + (1-beta_m) * g[2])
                m_hat = (m[0]/(1-beta_m**(jt+1)), m[1]/(1-beta_m**(jt+1)), m[2]/(1-beta_m**(jt+1)))

                g = m_hat[0]/v_hat, m_hat[1]/v_hat.unsqueeze(-1), m_hat[2]/v_hat.unsqueeze(-1)

            infer_lr = starting_lr * (1-jt/infer_iters) + ending_lr * (jt/infer_iters)
            q_x.step(infer_lr, g, train_mode)
        times.append(time.time() - start)
        
        if not no_pbar:
            pbar.update(1)

    if mean_loss:
        loss_hist = torch.stack(loss_hist)
        loss = loss_hist.mean()
        loss_hist = loss_hist.detach()

    if return_times:
        return loss, loss_hist, seq_losses, q_x_init, times
    return loss, loss_hist, seq_losses, q_x_init

# Full optimization using Torch optimizer (potentially doesn't work for semi-amortized unrolled gradient)
def infer_torch_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx, max_grad_norm=None, dks=False,
                      nat_grad=False, optimize_natparams=True, optimize_mu=False, seed=None, 
                      no_pbar=False, train_mode=False, num_samples_prior=500, print_every=False, lr_decay_factor=1.,
                      debug_mode=False, mean_loss=False, skip_encode=False, copy_init=True, return_times=False):
    if train_mode:
        no_pbar = True

    start = time.time()

    if not skip_encode:
        prior_features, obs_features = get_encoder_input(model, theta, y, num_samples=num_samples_prior)
        # prior_features: (mu_x, cov_pair_x)
        # obs_features: (y, sigma_y)
        q_x.encode(obs_features, y_idx, theta=prior_features, debug_mode=debug_mode)
    else:
        print('Skipped encode')

    if hasattr(q_x, 'lambda_diag_skip'):
        del q_x.lambda_diag_skip
        del q_x.lambda_off_skip
    # Save initial state of q(x)
    if copy_init:
        q_x_init = copy.deepcopy(q_x)
    else:
        q_x_init = None

    if not optimize_mu:
        q_x.info = nn.Parameter(q_x.info)
    else:
        q_x.mu = nn.Parameter(q_x.mu)
    q_x.chol_diag = nn.Parameter(q_x.chol_diag)
    q_x.chol_off = nn.Parameter(q_x.chol_off)
#     optimizer = optim.Adagrad(q_x.parameters(), lr=infer_lr, foreach=False)
    optimizer = optim.Adam(q_x.parameters(), lr=infer_lr)
#     optimizer = optim.SGD(q_x.parameters(), lr=infer_lr)

    loss = np.inf
    loss_hist = []
    seq_losses = []
    times = []

    # If eval_mode is on, don't create/retain grad graph at the end of each iteration
    # Otherwise, will cause a memory leak
    create_graph = train_mode
    retain_graph = train_mode
    
    # Fully-optimized inference loop
    batch_size = y.shape[0]
    if not no_pbar:
        pbar = tqdm(total=infer_iters + 1, file=sys.stdout)
    starting_lr = infer_lr
    ending_lr = infer_lr * lr_decay_factor

    for jt in range(infer_iters + 1):
        optimizer.zero_grad()

        try:
            if dks:
                loss, nat_params, mean_params, seq_loss = calc_elbo_dks(num_samples, q_x, model, y, seed=None)
            else:
                loss, nat_params, mean_params, seq_loss = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None)
        except ValueError as e:
            print("Exiting early on iteration {}".format(jt))
            print(e)
            return loss, loss_hist, seq_losses, q_x_init

        if mean_loss:
            loss_hist.append(loss)
        else:
            loss_hist.append(loss.item())
        seq_losses.append(seq_loss.detach())
#         seq_losses.append(mean_params[0].detach()) # dissertation

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters and not no_pbar:
            pbar.write('Iterative refinement {} loss: {}'.format(jt, loss))
        
        if jt < infer_iters:
            # Backward and step
            g = q_x.backward(loss, nat_params, mean_params, nat_grad=nat_grad,
                             create_graph=create_graph, retain_graph=retain_graph, scale=1.0 / batch_size)

            if max_grad_norm is not None:
                g = clip_grad_norm(g, max_grad_norm)

            if not optimize_mu:
                q_x.info.grad, q_x.chol_diag.grad, q_x.chol_off.grad = g
            else:
                q_x.mu.grad, q_x.chol_diag.grad, q_x.chol_off.grad = g

            for g in optimizer.param_groups:
                g['lr'] = starting_lr * (1-jt/infer_iters) + ending_lr * (jt/infer_iters)

            optimizer.step()
        times.append(time.time() - start)
            
        if not no_pbar:
            pbar.update(1)

    if mean_loss:
        loss_hist = torch.stack(loss_hist)
        loss = loss_hist.mean()
        loss_hist = loss_hist.detach()

    if return_times:
        return loss, loss_hist, seq_losses, q_x_init, times
    return loss, loss_hist, seq_losses, q_x_init

def calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None, min_x=None, max_x=None):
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

    if x is None:
        return None, nat_params, mean_params
    if min_x is not None:
        assert (x < min_x).sum() == 0, x[x < min_x]
    assert x.shape == (num_samples, batch_size, T, model.state_dim)
    assert log_abs_det_jac_x.shape == (num_samples, batch_size) and entropy_x.shape == (batch_size, )
    
    # Compute conditional log p(x|theta)
    log_p_x = model.sde_log_prob(x, theta) #, weight_alpha, bias_alpha
    assert log_p_x.shape == (num_samples, batch_size)
    
    # Compute log p(y|x)
    log_p_y = model.obs_log_prob(x_marginal, y, y_idx, theta)
    assert log_p_y.shape == (num_samples, batch_size)

    # Compute negative ELBO loss
    loss = - log_p_x.mean() - log_p_y.mean() - log_abs_det_jac_x.mean() - entropy_x.mean()
    seq_loss = - log_p_x.mean(0) - log_p_y.mean(0) - log_abs_det_jac_x.mean(0) - entropy_x
    #print(log_p_x.mean().item(), log_p_y.mean().item(), log_abs_det_jac_x.mean().item(), entropy_x.mean().item())

    return loss, nat_params, mean_params, seq_loss

def calc_elbo_dks(num_samples, q_x, model, y, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    batch_size = y.shape[0]
    dt, T = model.dt, model.N
    
    # Sample x ~ q(x)
    nat_params, mean_params, x_marginal, x, log_abs_det_jac_x, entropy_x = q_x(num_samples)
    assert x.shape == (num_samples, batch_size, T, model.state_dim)
    assert log_abs_det_jac_x.shape == (num_samples, batch_size) and entropy_x.shape == (batch_size, )
    
    # Compute log p(x|theta) and log p(y|x)
    log_p_y, log_p_x = model.loss_from_samples(x.to(dtype=y.dtype), y)
    log_p_y, log_p_x = log_p_y.double(), log_p_x.double()
    assert log_p_x.shape == (num_samples, batch_size)
    assert log_p_y.shape == (num_samples, batch_size)

    # Compute negative ELBO loss
    loss = - log_p_x.mean() - log_p_y.mean() - log_abs_det_jac_x.mean() - entropy_x.mean()
    seq_loss = - log_p_x.mean(0) - log_p_y.mean(0) - log_abs_det_jac_x.mean(0) - entropy_x
    return loss, nat_params, mean_params, seq_loss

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

def sample_post(q_x, num_samples, batch_size, model):
    x = q_x(num_samples)[-3]
    return x.reshape((num_samples, batch_size, model.N, model.state_dim))

def plot_states_post(x_list, T, dt, y, t_y, labels=None, alg_list=None,
                     title=None, state_dim=1, colors=None, lidx=0, gt=None, ridx=None,
                     log=False):
    # algs: 0 - Old architecture, 1 - ADVI, 2 - Kalman smoother
    if alg_list is None:
        alg_list = [1] * len(x_list)
    if colors is None:
        colors = [cm.tab10(i+1) for i in range(len(labels))]
        
    times = torch.tensor(np.arange(0, T + dt, dt)).to(y.device)
    fig, axes = plt.subplots(state_dim, figsize=(15, 4*state_dim), sharex=True)
    axes = np.atleast_1d(axes)
    if ridx is None: ridx = len(times)
    
    #M = int(T / dt) + 1
    for i, ax in enumerate(axes):        
        #ax.plot(t_x, x[i, :], label='latent state')
        for x, alg, label, color in zip(x_list, alg_list, labels, colors):
            if alg: # x is a set of samples - old architecture or advi
                left, center, right = torch.quantile(x[:, :, i], torch.tensor([0.025, 0.5, 0.975]).to(y.device), dim=0).detach()
                #print(left, center, right)
            else: # kalman smoother
                center = x.mu_smooth[:, i]
                sd = x.sigma_smooth[:, i, i].sqrt()
                left, right = center - 2*sd, center + 2*sd
            
            #label_str = 'state {}'.format(label)
            ax.plot(times[lidx:ridx].cpu(), center[lidx:ridx].cpu(), label = label, color=color)
            ax.fill_between(times[lidx:ridx].cpu(), left[lidx:ridx].cpu(), right[lidx:ridx].cpu(),
                            alpha = 0.4, color=color)
            
        obs_every = t_y[1] - t_y[0]
        y_lidx, y_ridx = int(lidx / obs_every), int(ridx / obs_every)
        ax.plot(t_y.cpu() * dt, y[:, i].cpu(), label='observation', linestyle='', marker='o', color=cm.tab10(0))
        if x is not None:
            ax.plot(times.cpu(), gt[:, i].cpu(), linestyle='dashed', label='gt')
        ax.legend()
        if log:
            ax.set_yscale('log')
        if i == 0 and title:
            ax.set_title(title)
    ax.set_xlabel('hour')
    plt.tight_layout()
