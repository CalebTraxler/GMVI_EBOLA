import sys, os, copy, time
import torch
from torch import optim
from torch import distributions as D
import numpy as np
from advi_semi_amortized import GaussMarkovCholesky
from models import LotkaVolterra
from transform import *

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

def get_prior_features(model, theta, num_samples):
    batch_size, param_dim = theta.shape
    state_dim, T = model.state_dim, model.N
    theta_tmp = (theta * torch.ones((num_samples, 1, 1))).reshape((-1, param_dim))                            # (num_samples * batch_size, param_dim)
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
    cov_prior_off = prior_cov[..., state_dim:, :state_dim]  # (batch_size, T-1, D, D)
    
    # Turn covariance -> Cholesky(Lambda)
    precision_prior_diag, precision_prior_off = block_trid_inv(cov_prior_diag, cov_prior_off)
    chol_prior_diag, chol_prior_off = block_chol(precision_prior_diag, precision_prior_off)
    chol_prior_diag = LowerCholeskyTransform(SoftplusTransform()).inv(chol_prior_diag)
    chol_prior_off = torch.cat((chol_prior_off, torch.zeros((batch_size, 1, state_dim, state_dim))), dim=-3) # (batch_size, T, D, D)

    # Concatenate into feature vectors
    features = torch.cat((prior_loc,
                          chol_prior_diag.reshape(batch_size, T, -1),
                          chol_prior_off.reshape(batch_size, T, -1)), dim=-1) # (batch_size, T, D+2D^2)
    assert features.shape == (batch_size, T, state_dim + 2*state_dim**2)
    return features

def get_obs_features(y, theta):
    batch_size, num_obs, state_dim = y.shape
    sigma = theta[..., -1].reshape((-1, 1, 1)) * torch.ones((batch_size, num_obs, 1))  # (batch_size, num_obs, 1)
    unc_precision = SoftplusTransform().inv(1.0 / sigma)
    features = torch.cat((y, unc_precision), dim=-1)                # (batch_size, num_obs, num_features)
    assert features.shape == (batch_size, num_obs, state_dim + 1)
    return features

def get_encoder_input(model, theta, y, num_samples=100):
    prior_features = get_prior_features(model, theta, num_samples) # (batch_size, T, D+2D^2)
    obs_features = get_obs_features(y, theta)                      # (batch_size, T, D+1)
    return prior_features, obs_features

def sample_obs_idx(model, num_samples, obs_rate, num_obs):
    dist = D.poisson.Poisson(torch.tensor(obs_rate))
    obs_times = dist.sample((num_samples, model.T)).cumsum(dim=-1)[:, :num_obs]
    mask = (obs_times > model.T).any(-1)
    while mask.any():
        tmp = dist.sample((mask.sum(), model.T)).cumsum(dim=-1)[:, :num_obs]
        obs_times[mask] = tmp
        mask = (obs_times > model.T).any(-1)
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
          net_arch=None, net_init=None, pretrain_net=None, obs_rate=5.0, num_obs=10, seed=0, print_every=10,
          y_dict_test=None, nat_grad=False, progress_dir=None):
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    print('net_init', net_init)
    print('device', device)
    sys.stdout.flush()
    
    # Initialize posterior q(x)
    pretrain_init = copy.deepcopy(pretrain_net) if pretrain_net else None
    q_x = GaussMarkovCholesky(model.N, model.state_dim, transform=ScaledSoftplusInvTransform(loc=1.0),
                              net_arch=net_arch, net_init=net_init,
                              pretrain_net=pretrain_init).to(device)
    
    # Save initial state of q(x)
    q_x_init = copy.deepcopy(q_x)
    
    #Record loss throughout training
    losses = []
    losses_test = []
    times = [0]
    t0 = time.time()
    
    # Initialize amortized optimizer
    obs_parameters = list(q_x.net_obs.parameters()) + list(q_x.loc_obs.parameters()) + list(q_x.chol_diag_obs.parameters())
    #amort_optim = optim.Adagrad(q_x.parameters(), lr = amort_lr)
    amort_optim = optim.Adagrad(obs_parameters, lr = amort_lr)
    
    # Load test sequences
    if y_dict_test is not None:
        y_test, y_test_idx = y_dict_test['y'].to(device), y_dict_test['y_idx'].to(device)
        
    # Create output dir if doesn't yet exist
    if progress_dir is not None and not os.path.exists(progress_dir):
        os.makedirs(progress_dir)
    
    # Semi-amortized inference loop
    for it in range(amort_iters + 1): #tqdm(range(amort_iters + 1)):
        # Check test loss
        if it % print_every == 0 and y_dict_test is not None:
            test_loss, test_loss_hist = \
                infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y_test, y_test_idx,
                      nat_grad=nat_grad, seed=None, eval_mode=True)
            losses_test.append(test_loss.item())
        
        # Generate training batch
        #if it == 0:
        obs_idx = sample_obs_idx(model, batch_size, obs_rate, num_obs)
        theta, x, y, y_idx = model.sample(batch_size, None, obs_idx=obs_idx)
        y = torch.stack(y)
        
        # Run inference optimization and compute loss
        amort_optim.zero_grad()
        loss, loss_hist = infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                                nat_grad=nat_grad, seed=None)
        if loss is None: return None
        losses.append(loss_hist)

        if it % print_every == 0:
            print('Iteration', it)
            if y_dict_test is not None:
                print('Test loss: {}'.format(test_loss.item()))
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
          nat_grad=False, seed=None, train_mode=True):
    prior_features, obs_features = get_encoder_input(model, theta, y, num_samples=num_samples)
    q_x.encode(obs_features, y_idx, theta=prior_features)
    loss_hist = []
    
    # If eval_mode is on, don't create/retain grad graph at the end of each iteration
    # Otherwise, will cause a memory leak
    create_graph = train_mode
    retain_graph = train_mode
    
    # Fully-optimized inference loop
    for jt in range(infer_iters + 1):
        loss, nat_params, mean_params = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None)
        loss_hist.append(loss.item())
        if loss is None:
            return None, None
        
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LotkaVolterra(T, dt, c).to(device)

    # Training parameters
    seed = 100
    amort_iters = 500 #1000
    batch_size = 100
    infer_iters = 20
    num_samples = 20

    # Input files
    in_dir = 'data/sim/LV_SP_dt0-2_encode_theta'
    data_file = '{}/y_dict_test.pt'.format(in_dir)
    p_theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)

    # Output files
    out_dir = 'results/sim/LV_SP_dt0-2_encode_theta/test1'
    out_file = '{}/out.pt'.format(out_dir)

    # Load input
    y_dict_test = torch.load(data_file)
    obs_rate, num_obs = y_dict_test['obs_rate'], y_dict_test['num_obs']
    p_theta = torch.load(p_theta_file)
    p_x0 = torch.load(x0_file)
    model.p_theta = p_theta
    model.p_x0 = p_x0
    model.fix_obs_scale = True    

    # Net architecture
    net_prior_arch = {'n_layers': 3,
                      'n_in': model.state_dim + 2*model.state_dim**2, #(y_t, )
                      'n_units': 16,
                      'connection_type': 'residual',
                      'activation': 'relu',
                      'batch_norm': False,
                      'layer_norm': False,
                      'weight_norm': False,
                      'dropout': False}
    net_obs_arch = {'n_layers': 3,
                    'n_in': model.state_dim + 1,
                    'n_units': 16,
                    'connection_type': 'residual',
                    'activation': 'relu',
                    'batch_norm': False,
                    'layer_norm': False,
                    'weight_norm': False,
                    'dropout': False}
    net_arch = {'net_prior': net_prior_arch,
                'net_obs': net_obs_arch}

    # Net init
    loc_vals = torch.cat((torch.eye(2), torch.zeros((2, 16-2))), dim=-1)
    chol_diag_prior_vals = torch.cat((torch.zeros((4, 2)), torch.eye(4), torch.zeros((4, 16-4-2))), dim=-1)
    chol_off_prior_vals = torch.cat((torch.zeros((4, 6)), torch.eye(4), torch.zeros((4, 16-4-6))), dim=-1)

    # (loc, unc_chol_precision_diag, unc_chol_precision_off)
    net_prior_init = {'weight_init': nn.init.zeros_,
                   'bias_init': nn.init.zeros_}
    loc_prior_init = {'weight_init': (lambda x: custom_init_(x, loc_vals)), # (I, 0), (2, 16)
                      'bias_init': nn.init.zeros_}
    chol_diag_prior_init = {'weight_init': (lambda x: custom_init_(x, chol_diag_prior_vals)), # (0, I), (4, 16)
                            'bias_init': nn.init.zeros_}
    chol_off_prior_init = {'weight_init': (lambda x: custom_init_(x, chol_off_prior_vals)), # (0, I), (4, 16)
                           'bias_init': nn.init.zeros_}

    net_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                    'bias_init': (lambda x: nn.init.normal_(x, std=0.1))}
    loc_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                    'bias_init': (lambda x: nn.init.normal_(x, std=0.1))}
    chol_diag_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.001)), # custom_init_(x, chol_diag_obs_vals)
                          'bias_init': (lambda x: nn.init.normal_(x, std=0.001))}

    net_init = {'net_prior': net_prior_init, 'loc_prior': loc_prior_init, 'chol_diag_prior': chol_diag_prior_init, 'chol_off_prior': chol_off_prior_init,
                'net_obs': net_obs_init, 'loc_obs': loc_obs_init, 'chol_diag_obs': chol_diag_obs_init}

    # Train
    out = train(device, model, 1e-4, 1e-4, amort_iters, infer_iters, batch_size, num_samples,
                net_arch=net_arch, net_init=net_init, obs_rate=obs_rate, num_obs=num_obs, seed=seed, print_every=1,
                nat_grad=True, progress_dir=out_dir, y_dict_test=None)

    # Save output
    torch.save(out, out_file)
    print('Output saved to', out_file)

if __name__ == "__main__":
    main()
