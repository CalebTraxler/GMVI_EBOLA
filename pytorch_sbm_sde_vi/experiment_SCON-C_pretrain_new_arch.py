import copy, sys, os, time
import torch
from torch import distributions as D
from torch import optim

# Hack to import from a parent directory
from models import SCON
from modules import *
from pretrain_enc_theta1 import *
from transform import *
from LogitNormal import *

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
    T, state_dim, _ = sigma_diag.shape
    
    # Invert all submatrices along the tridiagonal (i.e. the maximal cliques)
    P_c = []
    for diag1, diag2, off in zip(sigma_diag[:-1], sigma_diag[1:], sigma_off):
        #print(diag1.shape, diag2.shape, off.shape)
        top = torch.cat((diag1, off.T), dim=-1)
        bot = torch.cat((off, diag2), dim=-1)
        clique = torch.cat((top, bot), dim=0)
        assert clique.shape == ((state_dim*2, state_dim*2))
        P_c.append(clique)
    P_c = torch.stack(P_c)
    P_c_inv = torch.linalg.inv(P_c)
    #print(P_c_inv)
        
    # Add to lambda_diag and lambda_off
    lambda_diag = torch.zeros((T, state_dim, state_dim))
    lambda_off = torch.zeros((T-1, state_dim, state_dim))
    for t in range(T - 1):
        #print(t)
        lambda_diag[t] += P_c_inv[t][:state_dim, :state_dim]   # top left
        lambda_diag[t+1] += P_c_inv[t][state_dim:, state_dim:] # bottom right
        lambda_off[t] += P_c_inv[t][state_dim:, :state_dim]    # bottom left
        
    # Invert the separator sets
    P_s_inv = torch.linalg.inv(sigma_diag[1:-1])
        
    # Subtract from lambda_diag
    lambda_diag[1:-1] -= P_s_inv
    
    if symmetric:
        lambda_diag = (lambda_diag + lambda_diag.mT) / 2.0
    
    return lambda_diag, lambda_off

def block_chol(lambda_diag, lambda_off):
    chol_diag = [cholesky(lambda_diag[0])]
    chol_off = []
    for t in range(1, model.N):
        chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].T, lambda_off[t-1], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
        chol_diag_sq = lambda_diag[t] - chol_off_prev @ chol_off_prev.T
        chol_diag_t = cholesky((chol_diag_sq + chol_diag_sq.T)/2.0)
        chol_off.append(chol_off_prev)
        chol_diag.append(chol_diag_t)
    chol_diag = torch.stack(chol_diag) # (T, state_dim, state_dim)
    chol_off = torch.stack(chol_off)   # (T - 1, state_dim, state_dim)
    #assert torch.all(D.constraints.lower_cholesky.check(chol_diag))
    return chol_diag, chol_off

def cholesky(x):
    x = (x + x.mT) / 2.0
    try:
        return torch.linalg.cholesky(x)
    except _LinAlgError:
        eigvals = torch.linalg.eigh(x)[0]
        print('Input not PD, forcing Cholesky, eigvals <= 0:', eigvals[eigvals <= 0])
        return torch.linalg.cholesky_ex(x)[0]

# Maps unconstrained Cholesky of Lambda -> Lambda (NOT -0.5 Lambda)
def unc_to_nat(unconstrained_chol_diag):
    # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
    chol_diag = LowerCholeskyTransform(SoftplusTransform())(unconstrained_chol_diag)

    # Calculate Lambda
    lambda_diag = torch.matmul(chol_diag, chol_diag.mT)

    return lambda_diag

# Maps Lambda (NOT -0.5 Lambda) -> unconstrained Cholesky of Lambda
def nat_to_unc(lambda_diag):
    # Calculate (constrained) chol_diag and chol_off
    chol_diag = torch.linalg.cholesky(lambda_diag)
    
    # Transform to unconstrained diagonal entries
    unconstrained_chol_diag = LowerCholeskyTransform(SoftplusTransform()).inv(chol_diag)

    return unconstrained_chol_diag

def custom_init_(tensor, vals):
    print('custom init shapes', tensor.shape, vals.shape)
    if tensor.shape != vals.shape:
        tmp = torch.zeros_like(tensor)
        a, b = vals.shape
        tmp[:a, :b] = vals.clone()
        tensor.data = tmp
    else:
        tensor.data = vals.clone()

def prior_stats(model, theta, num_samples):
    batch_size, param_dim = theta.shape
    state_dim, T = model.state_dim, model.N
    theta_tmp = (theta * torch.ones((num_samples, 1, 1), device=model.device)).reshape((-1, param_dim)) # (num_samples * batch_size, param_dim)
    _, x = model.sample(num_samples * batch_size, theta_tmp)
    x = x.reshape((num_samples, batch_size, T, state_dim))   # (num_samples, batch_size, T, D)
    prior_loc = torch.mean(x, 0)                             # (batch_size, T, D)    
    batched_cov = torch.vmap(torch.cov)                      # (batch_size * T, D, num_samples) -> (batch_size * T, D, D)
    x_tmp = x.permute((1, 2, 3, 0)).reshape((-1, state_dim, num_samples))
    prior_cov = batched_cov(x_tmp).reshape((batch_size, T, state_dim, state_dim)) # (batch_size, T, D, D)    
    assert prior_loc.shape == (batch_size, T, state_dim) and prior_cov.shape == (batch_size, T, state_dim, state_dim)
        
    return prior_loc, prior_cov

def extract_prior_features(model, theta, num_samples):
    loc, cov = prior_stats(model, theta, num_samples) # (B, T, D), (B, T, D, D)
    B, T, D = loc.shape
    #precision = torch.linalg.inv(cov)      # (B, T, D, D)
    #unc_precision = nat_to_unc(precision)  # (B, T, D, D)
    features = torch.cat((loc.reshape((B, T, -1)), cov.reshape(B, T, -1)), dim=-1) # (batch_size, T, num_features)
    assert features.shape == (B, T, D+D**2)
    return features

def extract_obs_features(y, theta): # y.shape == (batch_size, num_obs, D)
    #batch_size, num_obs, obs_dim = y.shape
    #sigma = theta[..., -1].reshape((-1, 1, 1)) * torch.ones((batch_size, num_obs, 1))  # (batch_size, num_obs, 1)
    #unc_precision = SoftplusTransform().inv(1.0 / sigma)
    #features = torch.cat((y, unc_precision), dim=-1)                # (batch_size, num_obs, num_features)
    #print(features.shape, y.shape)
    #assert features.shape == (batch_size, num_obs, 3)
    return 1.0 * y

def infer(pretrain_net, model, theta, y, y_idx, batch_size, num_prior_samples):
    # Encode
    prior_features = extract_prior_features(model, theta, num_samples=batch_size)
    obs_features = extract_obs_features(y, theta)
    q_x = pretrain_net.encode(prior_features, obs_features, y_idx)
    
    # Sample x
    x = q_x.rsample()
    if pretrain_net.transform is not None:
        assert False, 'Should not be here!'
        x = torch.clamp(x, min=model.transform[-1].loc + 1e-6)
    assert x.shape == (batch_size, model.N, model.state_dim)

    # Evaluate prior p(x)
    mean_p_x, cov_p_x = prior_stats(model, theta, num_samples=num_prior_samples)
    p_x = pretrain_net.prior_dist(mean_p_x, cov_p_x)

    # Loss
    loss = pretrain_net.loss(theta, x, y, q_x, p_x, y_idx)
    
    return loss, q_x

def pretrain(model, lr, num_iters, batch_size, net_arch, net_init,
             num_prior_samples=500, print_every=None, seed=0, network=MultivariateGaussianNetworkLC,
             y_test=None, y_test_idx=None, theta_test=None, progress_dir=None):
    torch.manual_seed(seed)

    # Init network
    pretrain_net = network(model, net_arch, net_init, transform=None).to(model.device)
    pretrain_net_init = copy.deepcopy(pretrain_net)

    # Optimizer
    #param_groups = [{'params': pretrain_net.net.parameters()},
    #                {'params': pretrain_net.out_loc_x.parameters()},
    #                {'params': pretrain_net.out_loc_y.parameters()}, # , 'lr': lr*0.1
    #                {'params': pretrain_net.out_w_x.parameters()}, #, 'lr': lr*0.1
    #                {'params': pretrain_net.out_w_y.parameters()},
    #                {'params': pretrain_net.chol_lambda_x},
    #                {'params': pretrain_net.chol_lambda_y}] #, 'lr': lr*0.1
    #print(pretrain_net.parameters().get_device(), pretrain_net.parameters().get_device().dtype)
    optimizer = optim.Adagrad(pretrain_net.parameters(), lr = lr, foreach=False) # Adam
    #scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 500], gamma=0.1)
    #scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)
        
    losses = []
    losses_test = []
    cov_hist = []
    
    for i in range(num_iters + 1):
        # Check test sequence
        #if y_test is not None:
        #    with torch.no_grad():
        #        loss_test, q_x_test = infer(pretrain_net, model, theta_test, y_test, y_test_idx, batch_size, num_prior_samples)
        #        losses_test.append(loss_test.item())
        
        optimizer.zero_grad()
        
        # Draw a new batch of training sequences
        #obs_idx = torch.arange(0, model.N, 2) * torch.ones((batch_size, 1), dtype=int)
        theta, x, y, y_idx = model.sample(batch_size, None, obs=True)
        #y = torch.stack(y)
        assert torch.all(x > 0)
        
        loss, q_x = infer(pretrain_net, model, theta, y, y_idx, batch_size, num_prior_samples)
        losses.append(loss.item())

        # Record cov hist
        base_dist = q_x if pretrain_net.transform is None else q_x.base_dist
        cov_hist.append(base_dist.covariance_matrix.detach().mean(0))
        
        loss.backward()
        optimizer.step()
        #scheduler.step()
        
        if print_every is not None and i % print_every == 0:
            if y_test is not None:
                print('Iteration {} loss: {}, test loss: {}'.format(i, loss.item(), loss_test.item()))
            else:
                print('Iteration {} loss: {}'.format(i, loss.item()))
            print('Cov', cov_hist[-1].mean(0))

            if progress_dir is not None:
                progress_file = '{}/iter{}.pt'.format(progress_dir, i)
                a, b = i - print_every + 1, i + 1
                progress_dict = {'net': pretrain_net,
                                 'losses': losses[a:b]}
                if y_test is not None:
                    progress_dict['losses_test'] = losses_test[a:b] #-1
                
                torch.save(progress_dict, progress_file)
                print('Saved progress to', progress_file)

            print()
            sys.stdout.flush()
        
    out = {'net': pretrain_net,
           'net_init': pretrain_net_init,
           'losses': losses,
           'losses_test': losses_test,
           'cov_hist': cov_hist}

    return out
           
def main():
    # Initialize model
    T = 100
    dt = 1.0
    obs_every = 5
    obs_error_scale = 0.02
    x0_error_scale = 0.1
    temp_ref = 283
    temp_rise = 5 #High estimate of 5 celsius temperature rise by 2100.
    diffusion_type = 'C'
    obs_CO2 = False
    model = SCON(T, dt, obs_error_scale, x0_error_scale, temp_ref, temp_rise, diffusion_type, obs_CO2=obs_CO2)

    K = 16

    # Input files
    in_dir = 'data/sim/SCON-C_T100'
    theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)
    hyperparams_file = '{}/theta_hyperparams.pt'.format(in_dir)
    init_cov_file = '{}/cov_clusters_bregman.pt'.format(in_dir)

    # Output files
    out_dir = 'results/sim/SCON-C_T100/pretrain_SCON-C'
    out_file = '{}/out.pt'.format(out_dir)

    # Create output dir if doesn't yet exist
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    
    # Load model parameters
    p_x0 = torch.load(x0_file)
    p_theta = torch.load(theta_file)
    param_names = list(torch.load(hyperparams_file).keys())
    cov_clusters = torch.load(init_cov_file)

    model.p_x0 = p_x0
    model.p_theta = p_theta
    model.param_names = param_names
    model.obs_every = obs_every
    model.obs_error_scale = obs_error_scale

    # Network architecture
    net_arch = {'n_layers': 3,
                'n_in_x': model.state_dim + model.state_dim**2, #(y_t, )
                'n_in_y': model.obs_dim,
                'n_units': 16,
                'connection_type': 'residual',
                'activation': 'relu',
                'batch_norm': False,
                'layer_norm': True,
                'weight_norm': False,
                'dropout': False}
    
    # Network init
    lambda_clusters = torch.linalg.inv(cov_clusters)
    chol_lambda_init_vals = nat_to_unc(lambda_clusters) # (K, D, D)

    net_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                      'bias_init': nn.init.zeros_} #(lambda x: nn.init.normal_(x, std=0.1))}
    
    # Prior network init
    out_loc_x_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                      'bias_init': nn.init.zeros_} #(lambda x: nn.init.normal_(x, std=0.1))}
    out_w_x_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                    'bias_init': nn.init.zeros_}
    chol_lambda_x_init = {'val_init': chol_lambda_init_vals,
                          'K': K}
    
    # Obs network init (pretrained)
    out_loc_y_init = {'weight_init':  (lambda x: nn.init.normal_(x, std=0.1)),
                      'bias_init': nn.init.zeros_}
    out_chol_lambda_y_init = {'weight_init':  (lambda x: nn.init.normal_(x, std=0.1)),
                              'bias_init': nn.init.zeros_}
    #chol_lambda_y_init = {'val_init': chol_lambda_init_vals,
    #                      'K': 16}

    net_init = {'net': net_prior_init,
                'out_loc_x': out_loc_x_init, 'out_w_x': out_w_x_init, 'chol_lambda_x': chol_lambda_x_init,
                'out_loc_y': out_loc_y_init, 'out_chol_lambda_y': out_chol_lambda_y_init}
    
    seed = 100 # 200, 300
    pretrain_lr = 1e-2
    pretrain_iters = 10000
    batch_size = 100
    print_every = pretrain_iters//10
    
    out = pretrain(model, pretrain_lr, pretrain_iters, batch_size, net_arch, net_init,
                   print_every=print_every, seed=seed, y_test=None, network=MultivariateGaussianNetworkLC, progress_dir=out_dir)
    torch.save(out, out_file)

if __name__ == "__main__":
    main()