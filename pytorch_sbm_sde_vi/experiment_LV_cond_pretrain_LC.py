import copy, sys, os, time
import torch
from torch import distributions as D
from torch import optim

# Hack to import from a parent directory
from models import LotkaVolterra
from modules import *
from cond_pretrain_enc_theta import *
from transform import *

torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    diag = torch.zeros((T, state_dim, state_dim), device=device)
    off = torch.zeros((T - 1, state_dim, state_dim), device=device)
    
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
    lambda_diag = torch.zeros((T, state_dim, state_dim), device=device)
    lambda_off = torch.zeros((T-1, state_dim, state_dim), device=device)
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

def sample_data(num_samples, obs_rate, num_obs, seed=0):
    torch.manual_seed(seed)
    obs_idx = sample_obs_idx(model, num_samples, obs_rate, num_obs)
    #obs_idx = [torch.arange(model.N)] * num_samples
    theta, x, y, y_idx = model.sample(num_samples, None, obs_idx=obs_idx)
    y = torch.stack(y)
    data_dict = {'theta': theta, 'x': x, 'y': y, 'y_idx': y_idx,
                 'num_obs': num_obs, 'obs_rate': obs_rate}
    return data_dict

def custom_init_(tensor, vals):
    print('custom init shapes', tensor.shape, vals.shape)
    if tensor.shape != vals.shape:
        tmp = torch.zeros_like(tensor, device=device)
        a, b = vals.shape
        tmp[:a, :b] = vals.clone()
        tensor.data = tmp
    else:
        tensor.data = vals.clone()

def get_prior_features(model, theta, num_samples):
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
    cov_prior_off = torch.cat((torch.zeros((batch_size, 1, state_dim, state_dim), device=device),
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

def get_obs_features(y, theta): # y.shape == (batch_size, num_obs, D)
    batch_size, num_obs, state_dim = y.shape
    sigma = theta[..., -1].reshape((-1, 1, 1)) * torch.ones((batch_size, num_obs, 1), device=device)  # (batch_size, num_obs, 1)
    unc_precision = SoftplusTransform().inv(1.0 / sigma)
    features = torch.cat((y, unc_precision), dim=-1)                # (batch_size, num_obs, num_features)
    assert features.shape == (batch_size, num_obs, 3)
    return features

def get_encoder_input(model, theta, y, num_samples=500):
    prior_features = get_prior_features(model, theta, num_samples) # (batch_size, T, D+2D^2)
    obs_features = get_obs_features(y, theta)                      # (batch_size, T, D+1)
    return prior_features, obs_features

def infer(pretrain_q_x, model, theta, y, y_idx, batch_size, num_prior_samples):
    # Encode
    #prior_features = extract_prior_features(model, theta, num_samples=batch_size)
    #obs_features = extract_obs_features(y, theta)
    prior_features, obs_features = get_encoder_input(model, theta, y, num_samples=num_prior_samples)
    pretrain_q_x.encode(obs_features, y_idx, prior_features)
    
    # Sample x
    x, log_abs_det_jac, entropy = pretrain_q_x(batch_size)
    #x = q_x.rsample()
    #if pretrain_net.transform is not None:
    #    assert False, 'Should not be here!'
    #    x = torch.clamp(x, min=model.transform[-1].loc + 1e-6)
    assert x.shape == (batch_size, model.N, model.state_dim)
    assert log_abs_det_jac.shape == (batch_size, )
    assert entropy.shape == (batch_size, )

    # Compute conditional log p(x|theta)
    log_p_x = model.sde_log_prob(x, theta)
    assert log_p_x.shape == (batch_size, )
    
    # Compute log p(y|x)
    log_p_y = model.obs_log_prob(x, y, y_idx, theta)
    assert log_p_y.shape == (batch_size, )

    # Evaluate prior p(x)
    #mean_p_x, cov_p_x = prior_stats(model, theta, num_samples=num_prior_samples)
    #p_x = pretrain_net.prior_dist(mean_p_x, cov_p_x)
    
    # Loss
    loss = - log_p_x.mean() - log_p_y.mean() - log_abs_det_jac.mean() - entropy.mean()
    if torch.isnan(loss):
        print(log_p_x.mean(), log_p_y.mean(), log_abs_det_jac.mean(), entropy.mean())
    #loss, loss_parts = pretrain_net.loss(theta, x, y, q_x, p_x, y_idx)
    
    return loss

def pretrain(model, lr, num_iters, batch_size, net_arch, net_init, obs_rate, num_obs,
             num_prior_samples=500, print_every=None, seed=0, network=GaussMarkovCholeskyLC,
             y_dict_test=None, progress_dir=None, entropy_scale=1.0):
    torch.manual_seed(seed)

    # Init network
    pretrain_q_x = network(model, net_arch, net_init, transform=model.transform).to(device) #transform=SoftplusInvTransform(), 
    pretrain_q_x_init = copy.deepcopy(pretrain_q_x)

    # Optimizer
    #param_groups = [{'params': pretrain_net.net_prior.parameters()},
    #                {'params': pretrain_net.net_obs.parameters()}, #, 'lr': lr*0.1
    #                {'params': pretrain_net.loc_prior.parameters()},
    #                {'params': pretrain_net.loc_obs.parameters()}, # , 'lr': lr*0.1
    #                {'params': pretrain_net.chol_lambda_prior_net.parameters()},
    #                {'params': pretrain_net.chol_lambda_prior_vals},
    #                {'params': pretrain_net.chol_lambda_obs.parameters()}] #, 'lr': lr*0.1
    optimizer = optim.Adagrad(pretrain_q_x.parameters(), lr = lr, foreach=False)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 100], gamma=0.1)
    #scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)
    
    # Load test sequences
    if y_dict_test is not None:
        theta_test = y_dict_test['theta'].to(device)
        y_test, y_test_idx = y_dict_test['y'].to(device), y_dict_test['y_idx'].to(device)
        assert torch.all(y_test >= 1)

    losses = []
    losses_test = []
    #losses_parts = []
    #cov_hist = []
    
    for i in range(num_iters + 1):
        # Check test sequence
        if y_dict_test is not None:
            with torch.no_grad():
                loss_test = infer(pretrain_q_x, model, theta_test, y_test, y_test_idx, batch_size, num_prior_samples)
                losses_test.append(loss_test.item())
        
        optimizer.zero_grad()
        
        # Draw a new batch of training sequences
        if obs_rate is not None and num_obs is not None:
            #print('Obs rate, num obs:', obs_rate, num_obs)
            obs_idx = sample_obs_idx(model, batch_size, obs_rate, num_obs)
        else:
            obs_idx = torch.arange(0, model.N, 2, device=device) * torch.ones((batch_size, 1), dtype=int, device=device)
        theta, x_true, y, y_idx = model.sample(batch_size, None, obs_idx=obs_idx)
        y = torch.stack(y)
        assert torch.all(y >= 1)
        
        loss = infer(pretrain_q_x, model, theta, y, y_idx, batch_size, num_prior_samples)
        losses.append(loss.item())
        #losses_parts.append(loss_parts)
        #base_dist = q_x if pretrain_net.transform is None else q_x.base_dist
        #cov_hist.append(base_dist.covariance_matrix.mean(0).detach())
        
        if i < num_iters // 10:
            pretrain_q_x.chol_lambda_diag_x.requires_grad = False
        else:
            pretrain_q_x.chol_lambda_diag_x.requires_grad = True

        loss.backward()
        torch.nn.utils.clip_grad_norm_(pretrain_q_x.parameters(), 3.0)
        optimizer.step()
        scheduler.step()
        
        if print_every is not None and i % print_every == 0:
            if y_dict_test is not None:
                print('Iteration {} loss: {}, test loss: {}'.format(i, loss.item(), loss_test.item()))
            else:
                print('Iteration {} loss: {}'.format(i, loss.item()))
            #print('Cov', cov_hist[-1].mean(0))
            print('Train chol_lambda_diag vals:', pretrain_q_x.chol_lambda_diag_x.requires_grad)

            if progress_dir is not None:
                progress_file = '{}/iter{}.pt'.format(progress_dir, i)
                a, b = i - print_every + 1, i + 1
                progress_dict = {'net': pretrain_q_x,
                                 'losses': losses[a:b]}
                                 #'losses_parts': losses_parts[a:b]}
                if y_dict_test is not None:
                    progress_dict['losses_test'] = losses_test[a:b] #-1
                
                torch.save(progress_dict, progress_file)
                print('Saved progress to', progress_file)

            print()
            sys.stdout.flush()
        
    out = {'net': pretrain_q_x,
           'net_init': pretrain_q_x_init,
           'losses': losses,
           #'losses_parts': losses_parts,
           'losses_test': losses_test}
           #'cov_hist': cov_hist}

    return out
           
def main():
    # Initialize model
    T = 30
    dt = 0.2
    model = LotkaVolterra(T, dt).to(device)
    obs_rate = None #3.0
    num_obs = None #8
    K = 16

    # Input files
    in_dir = 'data/sim/LV_SP_dt0-2_encode_theta'
    data_file = '{}/y_dict_test.pt'.format(in_dir)
    p_theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)
    init_file_obs = '{}/pretrain_obs.pt'.format(in_dir)
    init_file_cov = '{}/cov_clusters_bregman.pt'.format(in_dir)

    # Output files
    out_dir = 'results/sim/LV_SP_dt0-2_encode_theta/cond_pretrain'
    out_file = '{}/out.pt'.format(out_dir)

    # Create output dir if doesn't yet exist
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    
    # Model parameters
    #x0 = torch.tensor([91.0, 99.0])
    #p_x0 = D.multivariate_normal.MultivariateNormal(loc=x0, covariance_matrix=torch.eye(model.state_dim))
    
    #theta_loc = torch.tensor([-1.0, -6.0, -1.0, 10.0])
    #theta_cov = torch.eye(4) * torch.tensor([0.1, 0.1, 0.1, 1])
    #p_theta_base = D.multivariate_normal.MultivariateNormal(theta_loc, covariance_matrix=theta_cov)
    #p_theta = D.transformed_distribution.TransformedDistribution(p_theta_base, D.transforms.SoftplusTransform())
    
    # Load model parameters
    y_dict_test = None #torch.load(data_file, map_location=device)
    p_x0 = torch.load(x0_file, map_location=device)
    p_theta = torch.load(p_theta_file, map_location=device)
    pretrain_obs = torch.load(init_file_obs, map_location=device)
    cov_clusters = torch.load(init_file_cov, map_location=device)
    model.p_x0 = p_x0
    model.p_theta = p_theta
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
    
    # Prior network init
    lambda_clusters = torch.linalg.inv(cov_clusters)
    chol_diag_vals_init = nat_to_unc(lambda_clusters) #diag_rnd + off_rnd # (K, D, D)
    chol_off_vals_init = torch.zeros(model.state_dim, model.state_dim, device=device) #torch.normal(, 1e-3)

    net_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.01)),
                      'bias_init': nn.init.zeros_}
    loc_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.01)),
                      'bias_init': nn.init.zeros_}
    diag_prior_w_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.01)),
                            'bias_init': nn.init.zeros_}
    off_prior_w_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.01)),
                           'bias_init': nn.init.zeros_}
    chol_diag_prior_vals_init = {'val_init': chol_diag_vals_init,
                                 'K': K}
    chol_off_prior_vals_init = {'val_init': chol_off_vals_init,
                                'K': K}
    
    # Obs network init (pretrained)
    net_obs_init = {'net_init': pretrain_obs.network}
    loc_obs_init = {'net_init': pretrain_obs.loc}
    chol_diag_obs_init = {'net_init': pretrain_obs.chol_lambda_net}

    #net_obs_init = {'weight_init': nn.init.normal_,
    #                  'bias_init': nn.init.normal_}
    #loc_obs_init = {'weight_init': nn.init.normal_,
    #                  'bias_init': nn.init.normal_}
    #chol_diag_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.001)), # custom_init_(x, chol_diag_prior_vals)
    #                        'bias_init': (lambda x: custom_init_(x, chol_diag_bias_init))}
    
    net_init = {'net_prior': net_prior_init, 'loc_prior': loc_prior_init,
                'out_w_diag_x': diag_prior_w_init, 'chol_lambda_diag_x': chol_diag_prior_vals_init,
                'out_w_off_x': off_prior_w_init, 'chol_lambda_off_x': chol_off_prior_vals_init,
                'net_obs': net_obs_init, 'loc_obs': loc_obs_init, 'chol_lambda_y': chol_diag_obs_init}
    
    seed = 100 # 200, 300
    pretrain_lr = 1e-3
    pretrain_iters = 1000#0
    batch_size = 100
    print_every = 10#pretrain_iters//10
    
    out = pretrain(model, pretrain_lr, pretrain_iters, batch_size, net_arch, net_init, obs_rate, num_obs,
                   print_every=print_every, seed=seed, y_dict_test=y_dict_test, network=GaussMarkovCholeskyLC, progress_dir=out_dir)
    torch.save(out, out_file)

if __name__ == "__main__":
    main()
