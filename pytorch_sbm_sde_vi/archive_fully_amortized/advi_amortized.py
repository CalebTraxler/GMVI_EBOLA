import torch
from torch import distributions as D
from torch.distributions import constraints
from torch._C import _LinAlgError
from torch import nn
import numpy as np
from modules import *
from transform import *

def cholesky(x):
    x = (x + x.mT) / 2.0
    try:
        return torch.linalg.cholesky(x)
    except _LinAlgError:
        eigvals = torch.linalg.eigh(x)[0]
        print('Input not PD, forcing Cholesky, eigvals <= 0:', eigvals[eigvals <= 0])
        return torch.linalg.cholesky_ex(x)[0]

def trid_matmul(diag, off, x):
    #print(diag.shape, off.shape, x.shape)
    zero_off = torch.cat((torch.zeros(1), off))
    off_zero = torch.cat((off, torch.zeros(1)))
    tmp_left = torch.stack((zero_off, diag, off_zero), dim=-1) # (T, 3)

    zero_x = torch.cat((torch.zeros(1), x[:-1]))
    x_zero = torch.cat((x[1:], torch.zeros(1)))
    #tmp_right = torch.tensor([[i, j, k] for i, j, k in zip(zero_x, x, x_zero)])
    tmp_right = torch.stack((zero_x, x, x_zero), dim=-1)

    return torch.sum(tmp_left * tmp_right, dim=-1)

def block_trid_matmul(diag, off, x): # (T, D, D), (T-1, D, D), (T, D) => (T, D)
    # Dense: (TD, TD) x (TD, ) => (TD, )
    _, state_dim = x.shape
    zero_off = torch.cat((torch.zeros((1, state_dim, state_dim)), off), dim=0) # (T, D, D)
    off_zero = torch.cat((off.mT, torch.zeros((1, state_dim, state_dim))), dim=0) # (T, D, D)
    tmp_left = torch.cat((zero_off, diag, off_zero), dim=-1) # (T, D, 3D)

    zero_x = torch.cat((torch.zeros((1, state_dim)), x[:-1]), dim=0) # (T, D)
    x_zero = torch.cat((x[1:], torch.zeros((1, state_dim)))) # (T, D)
    tmp_right = torch.cat((zero_x, x, x_zero), dim=-1) # (T, 3D)

    return (tmp_left @ tmp_right.unsqueeze(-1)).squeeze()

def block_trid_matmul1(diag, off, x, upper=True):
    a, b = x.shape
    mat_dense = vec_to_trid(diag, off, upper=upper)
    return (mat_dense @ x.reshape(-1)).reshape((a, b))

def vec_to_trid(diag, off, upper=False): # off must be block *lower* off diagonal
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

class ADVI(nn.Module):
    def __init__(self, transform=None):
        super().__init__()
        self.transform = transform if transform else IdentityTransform()
    
    def forward(self, batch_size):
        # Instantiate current variational distribution
        dist = self.get_dist()

        # Draw samples, compute log_abs_det_jacobian and entropy
        unconstrained_samples = dist.rsample((batch_size, ))
        samples = self.transform.inv(unconstrained_samples) # (batch_size, *param_shape)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, *param_shape)
        entropy = dist.entropy() # (*param_shape) if mean-field or (*param_shape[:-1]) if full-rank

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, *param_shape), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1), entropy.sum()

class UnivariateGaussMarkovCholesky(ADVI):
    def __init__(self, init_loc=0, init_chol_diag=1, init_chol_off=1, transform=None,
                 net_arch=None, net_init=None): # theta, s, r
        print(net_arch)
        if net_init is None:
            net_init = {'shared_net': dict(), 'loc_obs': dict(), 'chol_diag_obs': dict()}

        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T = init_loc.shape[0]
        self.arg_transforms = {'chol_diag': SoftplusTransform()}
        if net_arch is not None:
            kwargs = {**net_arch, **net_init['shared_net']}
            self.network = MultiLayerPerceptron(**kwargs)
            n_units = net_arch['n_units']
        else:
            self.network = None
            n_units = 1
        state_dim = 1

        # Initialize information (inv(covariance) * loc) parameters
        self.loc_obs = Dense(n_units, state_dim, **net_init['loc_obs']) # (T, )
        self.loc_prior = nn.Parameter(init_loc)

        # Initialize precision (inv(covariance)) parameters
        self.chol_diag_obs = Dense(n_units, state_dim, **net_init['chol_diag_obs']) # (T, )
        unconstrained_chol_diag = self.arg_transforms['chol_diag'].inv(init_chol_diag)
        self.chol_diag_prior =  nn.Parameter(unconstrained_chol_diag) # (T, )
        self.chol_off_prior = nn.Parameter(init_chol_off) # (T - 1, )

    # Maps unconstrained Cholesky of Lambda -> -0.5 * Lambda
    def unc_to_nat(self, unconstrained_chol_diag, chol_off=None):
        # Transform diagonal entries to their constrained values
        chol_diag = self.arg_transforms['chol_diag'](unconstrained_chol_diag)

        # Calculate Lambda
        #lambda_diag = torch.cat((chol_diag[0]**2, chol_diag[1:]**2 + chol_off**2))
        if chol_off is None:
            lambda_diag = chol_diag**2
            lambda_off = torch.zeros_like(lambda_diag)
        else:
            lambda_diag = chol_diag**2 + torch.cat((torch.zeros(1), chol_off))**2
            lambda_off = chol_diag[:-1] * chol_off

        # Calculate -0.5*Lambda (the natural parameter)
        neg_half_lambda_diag = -0.5 * lambda_diag
        neg_half_lambda_off = -0.5 * lambda_off

        return neg_half_lambda_diag, neg_half_lambda_off

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    def nat_to_unc(self, neg_half_lambda_diag, neg_half_lambda_off=None):
        # Calculate Lambda from -0.5 Lambda (the natural parameter)
        lambda_diag = -2 * neg_half_lambda_diag
        if neg_half_lambda_off is not None:
            lambda_off = -2 * neg_half_lambda_off
        
        # Calculate (constrained) chol_diag and chol_off
        if neg_half_lambda_off is None:
            chol_diag = torch.sqrt(lambda_diag)
            chol_off = torch.zeros_like(lambda_diag)
        else:
            chol_diag = [torch.sqrt(lambda_diag[0])]
            chol_off = []
            for t in range(1, self.T):
                chol_off_prev = lambda_off[t-1] / chol_diag[-1]
                chol_diag_t = torch.sqrt(lambda_diag[t] - chol_off_prev**2)
                chol_off.append(chol_off_prev)
                chol_diag.append(chol_diag_t)
            chol_diag = torch.stack(chol_diag)
            chol_off = torch.stack(chol_off)
        
        # Transform to unconstrained diagonal entries
        unconstrained_chol_diag = self.arg_transforms['chol_diag'].inv(chol_diag)

        return unconstrained_chol_diag, chol_off

    def nat_params(self, data, obs_idx):
        if self.network is not None:
            h = self.network(data.unsqueeze(-1)) # network input shape: (num_obs, 1)
        else:
            h = data.unsqueeze(-1)

        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_prior, lambda_off_prior = self.unc_to_nat(self.chol_diag_prior, self.chol_off_prior)
        tmp = self.chol_diag_obs(h).squeeze()
        #print(tmp)
        lambda_diag_obs, _ = self.unc_to_nat(tmp)
        #print(lambda_diag_obs)
        lambda_diag_post = lambda_diag_prior * 1.0
        lambda_off_post = lambda_off_prior * 1.0
        #print(lambda_diag_obs)
        lambda_diag_post[obs_idx] += lambda_diag_obs

        # eta = Lambda_x mu_x + Lambda_y mu_y
        eta_post = trid_matmul(-2*lambda_diag_prior, -2*lambda_off_prior,  self.loc_prior)
        #lambda_dense = torch.diag(-2*lambda_diag_prior) + torch.diag_embed(-2*lambda_off_prior, 1) + torch.diag_embed(-2*lambda_off_prior, -1)
        #eta_prior = lambda_dense @ self.loc_prior
        loc_obs = self.loc_obs(h).squeeze()
        eta_obs = -2*lambda_diag_obs * loc_obs
        #print(torch.all(eta_obs == torch.zeros([])))
        eta_post[obs_idx] += eta_obs

        return eta_post, lambda_diag_post, lambda_off_post

    def expectations(self, nat_params):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params
        lambda_diag = -2 * neg_half_lambda_diag
        lambda_off = -2 * neg_half_lambda_off
        #print(lambda_diag, lambda_off)

        # Forward pass (t = 0, ..., T - 1)
        big_F = lambda_diag[0] # F_0 = lambda_{00}
        little_f = eta[0] # f_0
        big_H = 0
        big_F_list = [big_F]
        little_f_list = [little_f]
        for t in range(1, self.T):
            big_H -= 0.5 * torch.log(torch.abs(big_F))
            little_f = eta[t] - lambda_off[t-1] * 1/big_F * little_f # f_t
            big_F = lambda_diag[t] - lambda_off[t-1]**2 * 1/big_F # F_t
            little_f_list.append(little_f)
            big_F_list.append(big_F)
        big_H -= 0.5 * torch.log(torch.abs(big_F))

        # Backward pass (t = T - 1, ..., 0)
        big_M = big_F
        little_m = little_f
        sigma = 1/big_M
        mu = sigma * little_m
        sigma_list = [sigma]
        mu_list = [mu]
        sigma_pair_list = []
        for t in range(self.T - 2, -1, -1):
            big_C = big_M - big_F_list[t+1] + lambda_diag[t+1]
            big_M = big_F_list[t] - lambda_off[t]**2 * 1/big_C
            little_m = little_f_list[t] - lambda_off[t] * 1/big_C * (little_m - little_f_list[t+1] + eta[t+1])
            sigma = 1/big_M
            mu = sigma * little_m
            sigma_pair = -sigma * lambda_off[t] * 1/big_C
            mu_list.append(mu)
            sigma_list.append(sigma)
            sigma_pair_list.append(sigma_pair)

        # Compute expected statistics
        mu = torch.stack(mu_list[::-1])
        sigma = torch.stack(sigma_list[::-1])
        sigma_pair = torch.stack(sigma_pair_list[::-1])
        e_x_sq = sigma + mu**2
        e_x_pair = (sigma_pair + mu[:-1]*mu[1:]) * 2
        e_x = mu + 0
        assert torch.all(torch.isfinite(mu))
        assert torch.all(sigma > 0)
        assert torch.all(torch.isfinite(sigma_pair))

        # Straight-through trick to compute natural gradients
        #mu = mu.detach() + self.info - self.info.detach()
        #e_x_sq = e_x_sq.detach() - 0.5*lambda_diag  + (0.5*lambda_diag).detach()
        #e_x_pair = e_x_pair.detach() - 0.5*lambda_off  + (0.5*lambda_off).detach()
        #e_x.retain_grad() 
        #e_x_sq.retain_grad()
        #e_x_pair.retain_grad()

        # Compute entropy
        entropy = big_H + 0.5 * self.T * (1 + torch.log(2*np.pi*torch.ones([])))

        # Return mean_params = (mu, e_x_sq, e_x_pair) of shape (T, ) each
        return (e_x, e_x_sq, e_x_pair), entropy

    def entropy(self, mean_params):
        mu, e_x_sq, e_x_pair = mean_params
        sigma = e_x_sq - mu**2
        sigma_pair = e_x_pair - mu[:-1]*mu[1:]
        tmp = torch.cat((sigma_pair**2 / sigma[1:], torch.zeros(1)))
        sigma_cond = torch.sqrt(sigma - tmp)

        entropy = torch.log(sigma_cond).sum() + 0.5 * self.T * (1 + torch.log(2*np.pi*torch.ones([])))
        return entropy

    def rsample(self, mean_params, batch_size):
        mu, e_x_sq, e_x_pair = mean_params
        e_x_pair = e_x_pair / 2
        sigma = e_x_sq - mu**2
        sigma_pair = e_x_pair - mu[:-1]*mu[1:]

        #assert torch.all(torch.isfinite(mu))
        #assert torch.all(sigma > 0)
        #assert torch.all(torch.isfinite(sigma_pair))

        dist = self.dist(loc=0.0, scale=torch.ones(self.T))
        base = dist.sample((batch_size, ))         # (batch_size, T)
        sample = torch.sqrt(sigma[-1]) * base[:, -1]   # (batch_size, )
        sample_list = [sample]                     # (T, )
        for t in range(self.T - 2, -1, -1):
            #print(sigma[t], sigma_pair[t], sigma[t+1], sigma[t] - sigma_pair[t]**2/sigma[t+1])
            sample = sigma_pair[t] / sigma[t+1] * sample + \
                torch.sqrt(sigma[t] - sigma_pair[t]**2/sigma[t+1]) * base[:, t]
            #if not torch.all(torch.isfinite(sample)):
            #    print(sigma[t] - sigma_pair[t]**2/sigma[t+1])
            sample_list.append(sample)

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=-1) + mu # (batch_size, T)

        # Constrain samples and compute log_abs_det_jacobian
        samples = self.transform.inv(unconstrained_samples) # (batch_size, T)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, T)

        # Return (samples, log_abs_det_jacobian) of shape (batch_size, T), (batch_size, )
        return samples, log_abs_det_jacobian.sum(-1)

    def forward(self, data, obs_idx, batch_size):
        nat_params = self.nat_params(data, obs_idx) # (T, ), (T, ), (T - 1, )
        mean_params, entropy = self.expectations(nat_params) # (T, ), (T, ), (T, )
        samples, log_abs_det_jacobian = self.rsample(mean_params, batch_size) # (batch_size, T), (batch_size, )
        #entropy = self.entropy(mean_params)         # scalar
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy

class GaussMarkovCholesky(ADVI):
    def __init__(self, init_loc=0, init_chol_diag=1, init_chol_off=1, transform=None,
                 net_arch=None, net_init=None, pretrain_net=None):
        print(net_arch)
        if pretrain_net is None and net_init is None:
            net_init = {'shared_net': dict(), 'loc_obs': dict(), 'chol_diag_obs': dict()}

        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal # or D.multivariate_normal.MultivariateNormal?
        self.T, self.state_dim = init_loc.shape
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        assert torch.all(constraints.lower_cholesky.check(init_chol_diag))

        # Initialize prior information (inv(covariance) * loc) parameters
        self.loc_prior = nn.Parameter(init_loc) # (T, state_dim)
        
        # Initialize prior precision (inv(covariance)) parameters        
        unconstrained_chol_diag = self.arg_transforms['chol_diag'].inv(init_chol_diag)
        self.chol_diag_prior =  nn.Parameter(unconstrained_chol_diag) # (T, state_dim, state_dim)
        self.chol_off_prior = nn.Parameter(init_chol_off) # (T - 1, state_dim, state_dim)

        # Initialize observation likelihood networks
        if pretrain_net is not None:
            self.network = pretrain_net.network
            self.loc_obs = pretrain_net.loc
            self.chol_diag_obs_net = pretrain_net.chol_lambda_net
        elif net_arch is not None:
            kwargs = {**net_arch, **net_init['shared_net']}
            self.network = MultiLayerPerceptron(**kwargs)
            n_units = net_arch['n_units']
            self.loc_obs = Dense(n_units, self.state_dim, **net_init['loc_obs'])
            self.chol_diag_obs_net = Dense(n_units, (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])
            
        self.precision_net = True
        if 'val_init' in net_init['chol_diag_obs']:
            self.chol_diag_obs = nn.Parameter(net_init['chol_diag_obs']['val_init'])
        else:
            raise ValueError

    # Maps unconstrained Cholesky of Lambda -> Lambda (NOT -0.5 Lambda)
    def unc_to_nat(self, unconstrained_chol_diag, chol_off=None):
        # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
        chol_diag = self.arg_transforms['chol_diag'](unconstrained_chol_diag)

        # Calculate Lambda
        if chol_off is None:
            lambda_diag = torch.matmul(chol_diag, chol_diag.mT)
            lambda_off = torch.zeros_like(lambda_diag)
        else:
            tmp = torch.cat((torch.zeros((1, self.state_dim, self.state_dim)), torch.matmul(chol_off, chol_off.mT)), dim=0)
            lambda_diag = torch.matmul(chol_diag, chol_diag.mT) + tmp # (T, state_dim, state_dim)
            lambda_off = torch.matmul(chol_off, chol_diag[:-1].mT) # (T-1, state_dim, state_dim)

        return lambda_diag, lambda_off

    def nat_params(self, data, obs_idx):
        if self.network is not None:
            h = self.network(data) # network input shape: (num_obs, 1)
        else:
            h = data

        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_prior, lambda_off_prior = self.unc_to_nat(self.chol_diag_prior, self.chol_off_prior)
        #diag_out = self.chol_diag_obs_diag(h) # (num_obs, state_dim, state_dim)
        #off_out = self.chol_diag_obs_off(h) # (num_obs)
        #print(torch.eye(self.state_dim).unsqueeze(0).shape, diag_out.unsqueeze(-1).shape)
        #a_tmp = torch.eye(self.state_dim).unsqueeze(0) * diag_out.unsqueeze(-1)
        #print(1 - torch.eye(self.state_dim).unsqueeze(0), off_out.reshape((-1, self.state_dim, self.state_dim)))
        #b_tmp = (1 - torch.eye(self.state_dim).unsqueeze(0)) * off_out.reshape((-1, self.state_dim, self.state_dim))
        if self.precision_net:
            chol_diag_obs_out = self.chol_diag_obs_net(h).reshape(-1, self.state_dim, self.state_dim) # (num_obs, state_dim, state_dim)
        else:
            chol_diag_obs_out = self.chol_diag_obs # (state_dim, state_dim)
        lambda_diag_obs, _ = self.unc_to_nat(chol_diag_obs_out) # (num_obs, state_dim, state_dim)
        lambda_diag_post = lambda_diag_prior * 1.0
        lambda_off_post = lambda_off_prior * 1.0
        lambda_diag_post[obs_idx] = lambda_diag_post[obs_idx] + lambda_diag_obs

        # eta = Lambda_x mu_x + Lambda_y mu_y
        #eta_post1 = block_trid_matmul1(lambda_diag_prior, lambda_off_prior,  self.loc_prior)
        eta_post = block_trid_matmul(lambda_diag_prior, lambda_off_prior,  self.loc_prior)
        #print('in nat_params() function', lambda_diag_prior[:5], lambda_off_prior[:5])
        loc_obs_out = self.loc_obs(h) # (num_obs, state_dim)
        #print(loc_obs_out[:5])
        eta_obs = (lambda_diag_obs @ loc_obs_out.reshape((-1, self.state_dim, 1))).squeeze() # (num_obs, state_dim)
        #print(torch.all(eta_obs == 0))
        eta_post[obs_idx] = eta_post[obs_idx] + eta_obs # (num_obs, state_dim)

        return (eta_post, lambda_diag_post, lambda_off_post), lambda_diag_obs

    def expectations(self, nat_params):
        eta, lambda_diag, lambda_off = nat_params # eta.shape == (T, state_dim)
        #lambda_diag = -2 * (neg_half_lambda_diag.tril() + neg_half_lambda_diag.tril(-1).mT) # (T, state_dim, state_dim)
        #lambda_off = -2 * neg_half_lambda_off # (T - 1, state_dim, state_dim)
        #print(lambda_diag, lambda_off)

        # Forward pass (t = 0, ..., T - 1)
        big_F = lambda_diag[0] # (state_dim, state_dim)
        little_f = eta[0] # (state_dim, )
        big_H = 0 # (state_dim, state_dim)
        big_F_list = [big_F]
        little_f_list = [little_f]
        for t in range(1, self.T):
            big_H -= 0.5 * torch.log(torch.linalg.det(big_F))
            tmp = torch.linalg.solve(big_F, lambda_off[t-1], left=False) # lambda_off[t-1] @ torch.linalg.inv(big_F)
            little_f = eta[t] - tmp @ little_f
            big_F = lambda_diag[t] - tmp @ lambda_off[t-1].T
            little_f_list.append(little_f)
            big_F_list.append(big_F)
        big_H -= 0.5 * torch.log(torch.linalg.det(big_F))

        # Backward pass (t = T - 1, ..., 0)
        big_M = big_F # (state_dim, state_dim)
        little_m = little_f # (state_dim, )
        sigma = torch.linalg.inv(big_M) # (state_dim, state_dim)
        sigma = (sigma + sigma.T) / 2.0
        mu = sigma @ little_m # (state_dim, )
        #if not torch.all(torch.isfinite(mu)):
        #    print(self.T - 1, mu, sigma, little_m)
        sigma_list = [sigma]
        mu_list = [mu]
        sigma_pair_list = []
        for t in range(self.T - 2, -1, -1):
            big_C = big_M - big_F_list[t+1] + lambda_diag[t+1]
            tmp = torch.linalg.solve(big_C, lambda_off[t].T, left=False) # lambda_off[t].T @ torch.linalg.inv(big_C)
            big_M = big_F_list[t] - tmp @ lambda_off[t]
            #if not torch.all(torch.isfinite(big_M)):
            #    print(t, big_M, big_F_list[t], tmp, lambda_off[t])
            little_m = little_f_list[t] - tmp @ (little_m - little_f_list[t+1] + eta[t+1])
            sigma = torch.linalg.inv(big_M)
            sigma = (sigma + sigma.T) / 2.0
            #if not torch.all(torch.isfinite(sigma)):
            #    print(t, sigma, big_M)
            mu = sigma @ little_m
            #if not torch.all(torch.isfinite(mu)):
            #    print(t, mu, sigma, little_m)
            sigma_pair = -sigma @ tmp # upper off diagonal covariance submatrix
            mu_list.append(mu)
            sigma_list.append(sigma)
            sigma_pair_list.append(sigma_pair)

        # Compute expected statistics
        mu = torch.stack(mu_list[::-1])
        sigma = torch.stack(sigma_list[::-1])
        sigma_pair = torch.stack(sigma_pair_list[::-1])
        #e_x_sq = sigma + torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(1)) # mu @ mu.T
        #e_x_sq = e_x_sq.tril() + e_x_sq.triu(1).mT
        #e_x_pair = (sigma_pair + torch.matmul(mu[:-1].unsqueeze(-1), mu[1:].unsqueeze(1))).mT * 2 # mu[:-1] @ mu[1:].T
        #e_x = mu + 0

        # Check constraints
        if not torch.all(torch.isfinite(mu)):
            print('Mu not finite: ', mu[~torch.isfinite(mu)])
        if not torch.all(torch.isfinite(sigma_pair)):
            print('Sigma off diagonal not finite: ', sigma_pair[~torch.isfinite(sigma_pair)])
        if not torch.all(constraints.positive_definite.check(sigma)):
            eigvals = torch.linalg.eigh(sigma)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(sigma, sigma.mT))

        # Compute entropy
        entropy = big_H + 0.5 * self.state_dim * self.T * (1 + torch.log(2*np.pi*torch.ones([])))

        # Return mean_params = (mu, e_x_sq, e_x_pair) and entropy
        return (mu, sigma, sigma_pair), entropy

    def entropy(self, mean_params):
        raise NotImplementedError

    def rsample(self, mean_params, batch_size):
        mu, sigma, sigma_pair = mean_params # mu.shape == (T, state_dim)
        #e_x_sq = e_x_sq.diagonal(dim1=-2, dim2=-1).diag_embed() + (e_x_sq.tril(-1) + e_x_sq.tril(-1).mT) / 2
        #e_x_pair = e_x_pair.mT / 2
        #sigma = e_x_sq - torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(1)) # (T, state_dim, state_dim)
        #sigma_pair = e_x_pair - torch.matmul(mu[:-1].unsqueeze(-1), mu[1:].unsqueeze(1)) # (T, state_dim, state_dim)

        dist = self.dist(loc=0.0, scale=torch.ones(self.T, self.state_dim)) # _standard_normal
        base = dist.sample((batch_size, ))         # (batch_size, T, state_dim)
        sample = base[:, -1] @ cholesky(sigma[-1]).T   # (batch_size, state_dim)
        sample_list = [sample]                     # (T, )
        for t in range(self.T - 2, -1, -1):
            tmp = torch.linalg.solve(sigma[t+1], sigma_pair[t], left=False) # sigma_pair[t] @ torch.linalg.inv(sigma[t+1])
            sample = sample @ tmp.T + \
                base[:, t] @ cholesky(sigma[t] - tmp @ sigma_pair[t].T).T
            sample_list.append(sample)

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=1) + mu # (batch_size, T, state_dim)

        # Constrain samples and compute log_abs_det_jacobian
        samples = self.transform.inv(unconstrained_samples) # (batch_size, T, state_dim)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, T, state_dim)

        # Return (samples, log_abs_det_jacobian) of shape (batch_size, T, state_dim), (batch_size, )
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1)

    def forward(self, data, obs_idx, batch_size, eps=1.0):
        nat_params, lambda_y = self.nat_params(data, obs_idx)              # (T, state_dim), (T, state_dim, state_dim), (T - 1, state_dim, state_dim)
        mean_params, entropy = self.expectations(nat_params) # ((T, state_dim), (T, state_dim, state_dim), (T - 1, state_dim, state_dim)), scalar
        samples, log_abs_det_jacobian = self.rsample(mean_params, batch_size) # (batch_size, T, state_dim), (batch_size, )
        # # (batch_size, T, state_dim)
        mask = samples.min(-1).values.min(-1).values < eps
        num_bad = mask.sum()
        while num_bad > 0:
            #print(num_bad)
            samples_tmp, log_abs_det_jacobian_tmp = self.rsample(mean_params, num_bad)
            samples[mask] = samples_tmp
            log_abs_det_jacobian[mask] = log_abs_det_jacobian_tmp
            mask = samples.min(-1).values.min(-1).values < eps
            num_bad = mask.sum()
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy, lambda_y
        #return nat_params, mean_params, None, None, entropy

class FullRank(ADVI):
    def __init__(self, init_info=0, init_chol_lambda=1, transform=None):
        # Initialize base dist
        super().__init__(transform)
        self.dist = D.multivariate_normal.MultivariateNormal

        # Validate args
        self.arg_constraints = {'chol_lambda': constraints.lower_cholesky}
        assert torch.all(constraints.lower_cholesky.check(init_chol_lambda))

        # Initialize information (inv(covariance) * loc) parameters
        self.info = nn.Parameter(init_info) # (T * state_dim)

        # Initialize precision (inv(covariance)) parameters
        unconstrained_chol_lambda = D.transform_to(self.arg_constraints['chol_lambda']).inv(init_chol_lambda)
        self.chol_lambda = nn.Parameter(unconstrained_chol_lambda) # (T * state_dim, T * state_dim)        

    # Maps unconstrained Cholesky of Lambda -> -0.5 * Lambda
    def unc_to_nat(self, unconstrained_chol_lambda):
        # Transform Cholesky(Lambda) to the constrained values (i.e. lower Cholesky)
        chol_lambda = D.transform_to(self.arg_constraints['chol_lambda'])(unconstrained_chol_lambda)
        #print(chol_diag)

        # Calculate Lambda
        lambda_dense = torch.matmul(chol_lambda, chol_lambda.mT)

        # Calculate -0.5*Lambda (the natural parameter)
        neg_half_lambda = -0.5 * lambda_dense.tril()

        return neg_half_lambda

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    def nat_to_unc(self, neg_half_lambda):
        # Calculate Lambda from -0.5 Lambda (the natural parameter)
        lambda_dense = -2 * (neg_half_lambda + neg_half_lambda.tril(-1).mT)
        
        # Calculate Cholesky(Lambda)
        chol_lambda = torch.linalg.cholesky(lambda_dense)
        assert torch.all(constraints.lower_cholesky.check(chol_lambda))
        
        # Transform to unconstrained diagonal entries
        unconstrained_chol_lambda = D.transform_to(self.arg_constraints['chol_lambda']).inv(chol_lambda)

        return unconstrained_chol_lambda

    def nat_params(self):
        lambda_dense = self.unc_to_nat(self.chol_lambda)
        return self.info, lambda_dense # (T * state_dim), (T * state_dim, T * state_dim), (T - 1, state_dim, state_dim)
    
    def expectations(self, nat_params):
        # Return E(X) = mu and E(X^2) = sigma + mu @ mu.T
        eta, neg_half_lambda = nat_params # eta.shape == (T * state_dim)
        lambda_dense = -2 * (neg_half_lambda + neg_half_lambda.tril(-1).mT) # (T * state_dim, T * state_dim)

        # Compute expected statistics
        mu = torch.linalg.solve(lambda_dense, eta)
        chol_lambda = torch.linalg.cholesky(lambda_dense)
        sigma = torch.cholesky_inverse(chol_lambda)
        e_x_sq = sigma + torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(0)) # mu @ mu.T
        e_x_sq = e_x_sq.tril() + e_x_sq.triu(1).mT
        e_x = mu + 0

        # Check constraints
        assert torch.all(torch.isfinite(mu))
        try:            
            assert torch.all(constraints.positive_definite.check(sigma))
        except:
            eigvals = torch.linalg.eigh(sigma)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0])

        # Straight-through trick to compute natural gradients
        e_x.retain_grad() 
        e_x_sq.retain_grad()

        # Return mean_params = (mu, e_x_sq)
        return (e_x, e_x_sq)

    def rsample(self, mean_params, batch_size):
        mu, e_x_sq = mean_params # mu.shape == (T * state_dim)
        e_x_sq = e_x_sq.diagonal(dim1=-2, dim2=-1).diag_embed() + (e_x_sq.tril(-1) + e_x_sq.tril(-1).mT) / 2
        sigma = e_x_sq - torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(0)) # (T * state_dim, T * state_dim)

        # Instantiate current variational distribution
        dist = self.dist(loc=mu, covariance_matrix=sigma)

        # Draw samples, compute log_abs_det_jacobian and entropy
        unconstrained_samples = dist.rsample((batch_size, ))
        samples = self.transform.inv(unconstrained_samples) # (batch_size, *param_shape)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, *param_shape)
        entropy = dist.entropy() # (*param_shape) if mean-field or (*param_shape[:-1]) if full-rank

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, *param_shape), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1), entropy.sum()

    def forward(self, batch_size):
        nat_params = self.nat_params()              # (T * state_dim), (T * state_dim, T * tate_dim)
        mean_params = self.expectations(nat_params) # ((T, state_dim), (T, state_dim, state_dim), (T - 1, state_dim, state_dim)), scalar
        samples, log_abs_det_jacobian, entropy = self.rsample(mean_params, batch_size) # (batch_size, T, state_dim), (batch_size, )
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy
        #return nat_params, mean_params, None, None, entropy
