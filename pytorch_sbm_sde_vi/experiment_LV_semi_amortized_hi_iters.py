import sys, os, copy, time
import torch
from torch import optim
from torch import distributions as D
import numpy as np
from advi_semi_amortized import GaussMarkovCholeskyLC
from models import LotkaVolterra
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
    trid = torch.zeros((T*state_dim, T*state_dim))
    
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

def block_trid_inv(sigma_diag, sigma_off, symmetric=True):
    T, state_dim = sigma_diag.shape[-3:-1] # (T, D, D) vs (N, T, D, D)

    # Invert all submatrices along the tridiagonal (i.e. the maximal cliques)
    P_c = []
    for i in range(T - 1):
        diag1 = sigma_diag[..., i, :, :]
        diag2 = sigma_diag[..., i+1, :, :]
        off = sigma_off[..., i, :, :]
        #print(diag1.shape, diag2.shape, off.shape)
        top = torch.cat((diag1, off.mT), dim=-1)
        bot = torch.cat((off, diag2), dim=-1)
        #print(top.shape, bot.shape)
        clique = torch.cat((top, bot), dim=-2)
        P_c.append(clique)
    P_c = torch.stack(P_c, dim=-3)
    assert P_c.shape[-3:] == (T-1, state_dim*2, state_dim*2)
    P_c_inv = torch.linalg.inv(P_c)
    #print(P_c_inv)
        
    # Add to lambda_diag and lambda_off
    lambda_diag = torch.zeros_like(sigma_diag)
    lambda_off = torch.zeros_like(sigma_off)
    for t in range(T - 1):
        #print(t)
        lambda_diag[..., t, :, :] += P_c_inv[..., t, :state_dim, :state_dim]   # top left
        lambda_diag[..., t+1, :, :] += P_c_inv[..., t, state_dim:, state_dim:] # bottom right
        lambda_off[..., t, :, :] += P_c_inv[..., t, state_dim:, :state_dim]    # bottom left
        
    # Invert the separator sets
    P_s_inv = torch.linalg.inv(sigma_diag[..., 1:-1, :, :])
        
    # Subtract from lambda_diag
    lambda_diag[..., 1:-1, :, :] -= P_s_inv
    
    if symmetric:
        lambda_diag = (lambda_diag + lambda_diag.mT) / 2.0
    
    return lambda_diag, lambda_off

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

# Maps Lambda (NOT -0.5 Lambda) -> unconstrained Cholesky of Lambda
def nat_to_unc(lambda_diag, lambda_off):
    # Calculate (constrained) chol_diag and chol_off
    chol_diag = block_chol(lambda_diag, lambda_off)
    
    # Transform to unconstrained diagonal entries
    unconstrained_chol_diag = LowerCholeskyTransform(SoftplusTransform()).inv(chol_diag)

    return unconstrained_chol_diag

def cholesky(x):
    x = (x + x.mT) / 2.0
    try:
        return torch.linalg.cholesky(x)
    except _LinAlgError:
        eigvals = torch.linalg.eigh(x)[0]
        print('Input not PD, forcing Cholesky, eigvals <= 0:', eigvals[eigvals <= 0])
        return torch.linalg.cholesky_ex(x)[0]

def get_prior_features1(model, theta, num_samples):
    batch_size, param_dim = theta.shape
    state_dim, T = model.state_dim, model.N
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    cov_prior_off = torch.cat((prior_cov[..., state_dim:, :state_dim],
                               torch.zeros((batch_size, 1, state_dim, state_dim))), dim=-3)  # (batch_size, T, D, D)
    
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

def prior_stats(model, theta, num_samples):
    batch_size, param_dim = theta.shape
    state_dim, T = model.state_dim, model.N
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    theta_tmp = (theta * torch.ones((num_samples, 1, 1), device=device)).reshape((-1, param_dim)) # (num_samples * batch_size, param_dim)
    x = model.sample(num_samples * batch_size, theta_tmp)[0].reshape((num_samples, batch_size, T, state_dim)) # (num_samples, batch_size, T, D)
    prior_loc = torch.mean(x, 0)                             # (batch_size, T, D)    
    batched_cov = torch.vmap(torch.cov)                      # (batch_size * T, D, num_samples) -> (batch_size * T, D, D)
    x_tmp = x.permute((1, 2, 3, 0)).reshape((-1, state_dim, num_samples))
    prior_cov = batched_cov(x_tmp).reshape((batch_size, T, state_dim, state_dim)) # (batch_size, T, D, D)    
    assert prior_loc.shape == (batch_size, T, state_dim) and prior_cov.shape == (batch_size, T, state_dim, state_dim)
        
    return prior_loc, prior_cov

def get_prior_features(model, theta, num_samples):
    loc, cov = prior_stats(model, theta, num_samples) # (B, T, D), (B, T, D, D)
    B, T, D = loc.shape
    features = torch.cat((loc.reshape((B, T, -1)), cov.reshape(B, T, -1)), dim=-1) # (batch_size, T, num_features)
    assert features.shape == (B, T, D+D**2)
    return features

def get_obs_features(y, theta):
    batch_size, num_obs, state_dim = y.shape
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sigma = theta[..., -1].reshape((-1, 1, 1)) * torch.ones((batch_size, num_obs, 1), device=device)  # (batch_size, num_obs, 1)
    unc_precision = SoftplusTransform().inv(1.0 / sigma)
    features = torch.cat((y, unc_precision), dim=-1)                # (batch_size, num_obs, num_features)
    assert features.shape == (batch_size, num_obs, state_dim + 1)
    return features

def get_encoder_input(model, theta, y, num_samples=500):
    prior_features = get_prior_features(model, theta, num_samples) # (batch_size, T, D+2D^2)
    obs_features = get_obs_features(y, theta)                      # (batch_size, T, D+1)
    return prior_features, obs_features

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

def custom_init_(tensor, vals):
    print('custom init shapes', tensor.shape, vals.shape)
    if tensor.shape != vals.shape:
        tmp = torch.zeros_like(tensor)
        a, b = vals.shape
        tmp[:a, :b] = vals.clone()
        tensor.data = tmp
    else:
        tensor.data = vals.clone()

def train(device, model, amort_lr, infer_lr, amort_iters, infer_iters, batch_size, num_samples,
          net_arch=None, net_init=None, obs_rate=5.0, num_obs=10, seed=0, print_every=10,
          y_dict_test=None, nat_grad=False, progress_dir=None, batch_size_prior=500):
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    print('device', device)
    print('obs rate', obs_rate, 'num obs', num_obs)
    sys.stdout.flush()
    
    # Initialize posterior q(x)
    q_x = GaussMarkovCholeskyLC(model.N, model.state_dim, transform=ScaledSoftplusInvTransform(loc=1.0),
                                net_arch=net_arch, net_init=net_init)
    
    # Save initial state of q(x)
    q_x_init = copy.deepcopy(q_x)
    
    #Record loss throughout training
    losses = []
    losses_test = []
    times = [0]
    t0 = time.time()
    
    # Initialize amortized optimizer
    #param_groups = [{'params': q_x.net_prior.parameters()},
    #                {'params': q_x.net_obs.parameters()}, #, 'lr': lr*0.1
    #                {'params': q_x.loc_prior.parameters()},
    #                {'params': q_x.loc_obs.parameters()}, # , 'lr': lr*0.1
    #                {'params': q_x.chol_diag_prior.parameters(), 'lr': amort_lr*0.1},
    #                {'params': q_x.chol_off_prior.parameters(), 'lr': amort_lr*0.1},
    #                {'params': q_x.chol_diag_obs.parameters(), 'lr': amort_lr*0.1}]
    amort_optim = optim.Adagrad(q_x.parameters(), lr = amort_lr)
    
    # Load test sequences
    if y_dict_test is not None:
        y_test, y_test_idx = y_dict_test['y'].to(device), y_dict_test['y_idx'].to(device)
        
    # Create output dir if doesn't yet exist
    if progress_dir is not None and not os.path.exists(progress_dir):
        os.makedirs(progress_dir)
    
    # Semi-amortized inference loop
    for it in range(amort_iters + 1): #tqdm(range(amort_iters + 1)):
        print_info = (it % print_every == 0)
        if print_info:
            print('Iteration', it)

        # Check test loss
        if print_info and y_dict_test is not None:
            test_loss, test_loss_hist = \
                infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y_test, y_test_idx,
                      nat_grad=nat_grad, seed=None, eval_mode=True, batch_size_prior=batch_size_prior)
            losses_test.append(test_loss_hist)
            print('Test loss: {}'.format(test_loss.item()))
        
        # Generate training batch
        #if it == 0:
        obs_idx = sample_obs_idx(model, batch_size, obs_rate, num_obs)
        theta, x, y, y_idx = model.sample(batch_size, None, obs_idx=obs_idx)
        y = torch.stack(y)
        
        # Run inference optimization and compute loss
        amort_optim.zero_grad()
        loss, loss_hist = infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                                nat_grad=nat_grad, seed=None, print_info=print_info)
        if loss is None: return None
        losses.append(loss_hist)

        if print_info:
            print('Train loss:', loss.item())
            print('Time elapsed', times[-1])
            
            if progress_dir is not None:
                progress_file = '{}/iter{}.pt'.format(progress_dir, it)
                a, b = it - print_every + 1, it + 1
                progress_dict = {'q_x': q_x,
                                 'losses': losses[a:b],
                                 'times': times[a:b]}
                if y_dict_test is not None:
                    progress_dict['losses_test'] = losses_test[-1]
                
                torch.save(progress_dict, progress_file)
                print('Saved progress to', progress_file)

            print()
            sys.stdout.flush()
        
        if it < amort_iters:
            #q_x.chol_off_prior_vals.requires_grad = False

            # Take gradient step
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            amort_optim.step()
            times.append(time.time() - t0)

    print('\nAll finished! Now, we need to check outputs to see if things worked...')
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': losses,
           'losses_test': losses_test,
           'times': times}

    return out

def infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
          nat_grad=False, seed=None, train_mode=True, batch_size_prior=500, print_info=False):
    #q_x.chol_off_prior_vals.requires_grad = True
    prior_features, obs_features = get_encoder_input(model, theta, y, num_samples=batch_size_prior)
    q_x.encode(obs_features, y_idx, theta=prior_features)
    loss_hist = []

    # If eval_mode is on, don't create/retain grad graph at the end of each iteration
    # Otherwise, will cause a memory leak
    create_graph = train_mode
    retain_graph = train_mode
    
    # Fully-optimized inference loop
    for jt in range(infer_iters + 1):
        #print(jt)
        loss, nat_params, mean_params = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None)
        loss_hist.append(loss.item())
        if loss is None:
            return None, None

        if print_info and jt < infer_iters:
            print('Iterative refinement {} loss: {}'.format(jt, loss))
        
        if jt < infer_iters:
            # Take gradient step
            #torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            g = q_x.backward(loss, nat_params, mean_params, nat_grad=nat_grad)
            q_x.step(infer_lr, g)
            
    return loss, loss_hist

def calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    batch_size = y.shape[0]
    dt, T, p_x0 = model.dt, model.N, model.p_x0
    min_x = model.transform[-1].loc
    
    # Sample x ~ q(x)
    nat_params, mean_params, x, log_abs_det_jac_x, entropy_x = q_x(num_samples)
    if x is None:
        mean_params0, mean_params1 = mean_params
        debug_file = '{}/debug.pt'.format(save_dir)
        torch.save((nat_params, mean_params0, mean_params1), debug_file)
        print('Debug file saved to', debug_file)
        return [None] * 3
    assert (x < min_x).sum() == 0, x[x < min_x]
    assert x.shape == (num_samples, batch_size, T, model.state_dim)
    assert log_abs_det_jac_x.shape == (num_samples, batch_size) and entropy_x.shape == (batch_size, )
    
    # Compute conditional log p(x|theta)
    log_p_x = model.sde_log_prob(x, theta)
    assert log_p_x.shape == (num_samples, batch_size)
    
    # Compute log p(y|x)
    log_p_y = model.obs_log_prob(x, y, y_idx, theta)
    assert log_p_y.shape == (num_samples, batch_size)

    # Compute negative ELBO loss
    loss = - log_p_x.mean() - log_p_y.mean() - log_abs_det_jac_x.mean() - entropy_x.mean()
    
    return loss, nat_params, mean_params

def main():
    T = 30
    dt = 0.2
    c = 1.0
    model = LotkaVolterra(T, dt, c)

    # Training parameters
    seed = 100
    amort_lr = 1e-4
    amort_iters = 10000
    batch_size = 100
    batch_size_prior = 500
    infer_lr = 1e-2
    infer_iters = 20
    num_samples = 20
    print_every = amort_iters//10
    K = 16

    # Input files
    in_dir = 'data/sim/LV_SP_dt0-2_encode_theta'
    data_file = '{}/y_dict_test.pt'.format(in_dir)
    p_theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)
    init_file = '{}/pretrain_lc_bregman_cov_features.pt'.format(in_dir)

    # Output files
    out_dir = 'results/sim/LV_SP_dt0-2_encode_theta/semi_amortized_hi_lr'
    out_file = '{}/out.pt'.format(out_dir)

    # Load input
    y_dict_test = torch.load(data_file)
    obs_rate, num_obs = y_dict_test['obs_rate'], y_dict_test['num_obs']
    p_theta = torch.load(p_theta_file)
    p_x0 = torch.load(x0_file)
    pretrain = torch.load(init_file)['net'].to(device)
    model.p_theta = p_theta
    model.p_x0 = p_x0
    model.fix_obs_scale = True

    # Network architecture
    net_prior_arch = {'n_layers': 3,
                      'n_in': model.state_dim + 2*model.state_dim**2, #(y_t, )
                      'n_units': 16,
                      'connection_type': 'residual',
                      'activation': 'relu',
                      'batch_norm': False,
                      'layer_norm': True,
                      'weight_norm': False,
                      'dropout': False}
    net_obs_arch = {'n_layers': 3,
                    'n_in': model.state_dim + 1,
                    'n_units': 16,
                    'connection_type': 'residual',
                    'activation': 'relu',
                    'batch_norm': False,
                    'layer_norm': True,
                    'weight_norm': False,
                    'dropout': False}
    net_arch = {'net_prior': net_prior_arch,
                'net_obs': net_obs_arch}

    # Prior network init: (loc, unc_chol_precision_diag, unc_chol_precision_off)
    assert pretrain.chol_lambda_prior_vals.shape == (K, model.state_dim, model.state_dim)
    net_prior_init = {'net_init': pretrain.net_prior}
    loc_prior_init = {'net_init': pretrain.loc_prior}
    chol_diag_prior_net_init = {'net_init': pretrain.chol_lambda_prior_net}
    chol_diag_prior_vals_init = {'val_init': pretrain.chol_lambda_prior_vals} # (K, D, D)
    #chol_off_prior_vals_init = {'val_init': torch.zeros(K, model.N - 1, model.state_dim, model.state_dim)} # (K, T-1, D, D) torch.normal(, 0.01)
    chol_off_prior_vals_init = {'val_init': torch.normal(torch.zeros(model.state_dim, model.state_dim, device=device), 1e-3)} # (D, D)

    # Observation network init (pretrained)
    net_obs_init = {'net_init': pretrain.net_obs}
    loc_obs_init = {'net_init': pretrain.loc_obs}
    chol_diag_obs_init = {'net_init': pretrain.chol_lambda_obs}

    net_init = {'net_prior': net_prior_init, 'loc_prior': loc_prior_init,
                'chol_diag_prior_net': chol_diag_prior_net_init, 'chol_diag_prior_vals': chol_diag_prior_vals_init, 'chol_off_prior_vals': chol_off_prior_vals_init,
                'net_obs': net_obs_init, 'loc_obs': loc_obs_init, 'chol_diag_obs': chol_diag_obs_init}

    # Train
    out = train(device, model, amort_lr, infer_lr, amort_iters, infer_iters, batch_size, num_samples,
                net_arch=net_arch, net_init=net_init, obs_rate=obs_rate, num_obs=num_obs, seed=seed, print_every=print_every,
                nat_grad=True, progress_dir=out_dir, y_dict_test=None, batch_size_prior=batch_size_prior)

    # Save output
    torch.save(out, out_file)
    print('Output saved to', out_file)

if __name__ == "__main__":
    main()
