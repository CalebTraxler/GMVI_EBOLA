import copy
import time
import torch
import torch.autograd.forward_ad as fwAD
from torch import distributions as D
from torch.distributions import constraints
from torch import optim
from matplotlib import pyplot as plt
from matplotlib import cm
from tqdm.notebook import tqdm

# Hack to import from a parent directory
import sys, os
path = '..'
if path not in sys.path:
    sys.path.append(path)

from LogitNormal import *
from TruncatedNormal import *
from advi_amortized import GaussMarkovCholesky
from models import LotkaVolterra
from modules import *
from pretrain import *
from transform import *

torch.set_default_dtype(torch.float64)

def sample_obs_idx(model, num_samples, obs_rate, num_obs):
    dist = D.poisson.Poisson(torch.tensor(obs_rate))
    obs_times = (dist.sample((num_samples, model.T))).cumsum(dim=-1)[:, :num_obs]
    mask = (obs_times > model.T).any(-1)
    while mask.any():
        tmp = dist.sample((mask.sum(), model.T)).cumsum(dim=-1)[:, :num_obs]
        obs_times[mask] = tmp
        mask = (obs_times > model.T).any(-1)
    return (obs_times // model.dt).long()

def sample_data(num_samples, theta, seed=0):
    torch.manual_seed(seed)
    obs_idx = sample_obs_idx(model, num_samples, obs_rate, num_obs)
    #obs_idx = [torch.arange(model.N)] * num_samples
    x, y, y_idx = model.sample(num_samples, theta, obs_idx=obs_idx)
    y = torch.stack(y)
    data_dict = {'theta': theta, 'x': x, 'y': y, 'y_idx': y_idx,
                 'num_obs': num_obs, 'obs_rate': obs_rate}
    return data_dict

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

def prior_stats(model, theta, num_samples):
    batch_size, param_dim = theta.shape
    state_dim, T = model.state_dim, model.N
    theta_tmp = (theta * torch.ones((num_samples, 1, 1))).reshape((-1, param_dim)) # (num_samples * batch_size, param_dim)
    x = model.sample(num_samples * batch_size, theta_tmp)[0].reshape((num_samples, batch_size, T, state_dim)) # (num_samples, batch_size, T, D)
    prior_loc = torch.mean(x, 0)                             # (batch_size, T, D)    
    batched_cov = torch.vmap(torch.cov)                      # (batch_size * T, D, num_samples) -> (batch_size * T, D, D)
    x_tmp = x.permute((1, 2, 3, 0)).reshape((-1, state_dim, num_samples))
    prior_cov = batched_cov(x_tmp).reshape((batch_size, T, state_dim, state_dim)) # (batch_size, T, D, D)    
    assert prior_loc.shape == (batch_size, T, state_dim) and prior_cov.shape == (batch_size, T, state_dim, state_dim)
        
    return prior_loc, prior_cov

def extract_obs_features(y, theta): # y.shape == (batch_size, num_obs, D)
    batch_size, num_obs, state_dim = y.shape
    sigma = theta[..., -1].reshape((-1, 1, 1)) * torch.ones((batch_size, num_obs, 1))  # (batch_size, num_obs, 1)
    unc_precision = SoftplusTransform().inv(1.0 / sigma)
    features = torch.cat((y, unc_precision), dim=-1)                # (batch_size, num_obs, num_features)
    assert features.shape == (batch_size, num_obs, 3)
    return features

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
    print('shapes', tensor.shape, vals.shape)
    if tensor.shape != vals.shape:
        tmp = torch.zeros_like(tensor)
        a, b = vals.shape
        tmp[:a, :b] = vals.clone()
        tensor.data = tmp
    else:
        tensor.data = vals.clone()

def pretrain(model, theta_x, lr, num_iters, batch_size, p_y, net_arch, net_init,
             num_prior_samples=100, print_every=None, seed=0, y_test=None, y_test_idx=None, theta_test=None,
             network=DiagonalGaussianNetwork, freeze_precision_iters=0, direct_precision_iters=0):
    torch.manual_seed(seed)
    prior_samples_dense = model.sample(num_prior_samples, theta_x)[0].reshape((-1, model.state_dim))
    pretrain_net = network(model, net_arch, net_init, prior_samples_dense)
    
    optimizer = optim.Adagrad(pretrain_net.parameters(), lr = lr)
    if freeze_precision_iters > 0:
        freeze_params = list(pretrain_net.chol_lambda_net.parameters())
        if direct_precision_iters > 0:
            freeze_params += [pretrain_net.chol_lambda]
        for param in freeze_params:
            param.requires_grad = False
        print('Precision parameters frozen', freeze_params)
        
    if direct_precision_iters > 0:
        pretrain_net.precision_net = False
        
    pretrain_losses = []
    test_losses = []
    cov_hist = []
    
    for i in tqdm(range(num_iters + 1)):
        # Check test sequence
        if y_test is not None:
            with torch.no_grad():
                y_features_test = extract_obs_features(y_test, theta_test)
                q_x_test = pretrain_net.encode(y_features_test)
                x_test = torch.clamp(q_x_test.rsample(), min=model.transform[-1].loc + 1e-6)
                loss_test = pretrain_net.loss(x_test, q_x_test, y_test, theta_test)
                test_losses.append(loss_test.item())
                cov_hist.append(q_x_test.covariance_matrix.detach())
                #print(q_x.covariance_matrix.detach())
                #cov_hist.append(torch.diagonal(cov_y, dim1=-2, dim2=-1).mean(0).detach())
        
        optimizer.zero_grad()
        
        # Draw a new batch of training sequences
        sigma_y = p_y.sample((batch_size, 1))
        theta = torch.cat((theta_x * torch.ones((batch_size, 1)), sigma_y), dim=-1)
        obs_idx = torch.arange(model.N) * torch.ones((batch_size, 1), dtype=int) #sample_obs_idx(model, batch_size, obs_rate, num_obs)
        x_true, y, y_idx = model.sample(batch_size, theta, obs_idx=obs_idx)
        y = torch.stack(y)
        assert torch.all(x_true > 0)
        
        y_features = extract_obs_features(y, theta)
        q_x = pretrain_net.encode(y_features)
        x = torch.clamp(q_x.rsample(), min=model.transform[-1].loc + 1e-6)
        #print(x.shape)
        loss = pretrain_net.loss(x, q_x, y, theta)
        pretrain_losses.append(loss.item())
        
        if freeze_precision_iters > 0 and i == freeze_precision_iters:
            for param in freeze_params:
                param.requires_grad = True
            print('Learning precision network')
            
        if direct_precision_iters > 0 and i == direct_precision_iters:
            pretrain_net.precision_net = True
        
        loss.backward()
        optimizer.step()
        
        if print_every is not None and i % print_every == 0:
            print('Iteration {} loss: {}'.format(i, loss.item()))
        
    return pretrain_net, pretrain_losses, test_losses, cov_hist

def main():
    # Initialize model
    T = 30
    dt = 0.2
    model = LotkaVolterra(T, dt)
    
    # Model parameters
    theta_x = torch.tensor([0.4, 0.0025, 0.3])
    x0 = torch.tensor([91.0, 99.0])
    p_x0 = D.multivariate_normal.MultivariateNormal(loc=x0, covariance_matrix=torch.eye(model.state_dim))

    obs_loc = torch.tensor(10.0)
    obs_scale = torch.tensor(1.0)
    p_y_base = D.normal.Normal(obs_loc, obs_scale)
    p_y = D.transformed_distribution.TransformedDistribution(p_y_base, D.transforms.SoftplusTransform())
    
    model.p_x0 = p_x0
    model.fix_obs_scale = True

    # Init
    shared_net_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                       'bias_init': (lambda x: nn.init.normal_(x, std=0.1))}
    loc_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                    'bias_init': (lambda x: nn.init.normal_(x, std=0.1))}
    chol_diag_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.001)),
                          'bias_init': (lambda x: nn.init.normal_(x, std=0.1))}
    rand_init = {'shared_net': shared_net_init, 'loc_obs': loc_obs_init, 'chol_diag_obs': chol_diag_obs_init}
    
    # Net architecture
    net_arch = {'n_layers': 3,
                'n_in': model.state_dim + 1, #(y_t, )
                'n_units': 16,
                'connection_type': 'residual',
                'activation': 'relu',
                'batch_norm': False,
                'weight_norm': False,
                'dropout': False}

    seed = 100 # 200, 300
    pretrain_lr = 1e-3
    pretrain_iters = 10000
    batch_size = 100

    net, losses, losses_test, cov_hist = \
        pretrain(model, theta_x, lr, iters, batch_size, p_y, net_arch, rand_init, 
                 print_every=pretrain_iters//10, seed=seed, network=MultivariateGaussianNetwork)

    # Save output
    torech.save(out, out_file)
    print('Output saved to', out_file)