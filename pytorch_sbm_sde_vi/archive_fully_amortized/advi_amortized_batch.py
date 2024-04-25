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
            self.chol_diag_obs = pretrain_net.chol_lambda_net
        elif net_arch is not None:
            kwargs = {**net_arch, **net_init['shared_net']}
            self.network = MultiLayerPerceptron(**kwargs)
            n_units = net_arch['n_units']
            self.loc_obs = Dense(n_units, self.state_dim, **net_init['loc_obs'])
            self.chol_diag_obs = Dense(n_units, (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])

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
        # data.shape == (batch_size, num_obs, obs_dim)
        # obs_idx.shape == (batch_size, num_obs)
        batch_size, num_obs = obs_idx.shape
        h = self.network(data) # (batch_size, num_obs, num_units)

        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_prior, lambda_off_prior = self.unc_to_nat(self.chol_diag_prior, self.chol_off_prior)
        chol_diag_obs_out = self.chol_diag_obs(h).reshape(batch_size, -1, self.state_dim, self.state_dim) # (batch_size, num_obs, state_dim, state_dim)
        lambda_diag_obs, _ = self.unc_to_nat(chol_diag_obs_out) # (batch_size, num_obs, state_dim, state_dim)
        lambda_diag_post = lambda_diag_prior * torch.ones((batch_size, 1, 1, 1)) # (batch_size, T, D, D)
        lambda_off_post = lambda_off_prior * torch.ones((batch_size, 1, 1, 1))   # (batch_size, T - 1, D, D)
        row_idx = torch.arange(batch_size, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int) # (batch_size, num_obs)
        lambda_diag_post[row_idx, obs_idx] += lambda_diag_obs

        # eta = Lambda_x mu_x + Lambda_y mu_y
        eta_prior = block_trid_matmul(lambda_diag_prior, lambda_off_prior,  self.loc_prior) # (T, D)
        eta_post = eta_prior * torch.ones((batch_size, 1, 1)) # (batch_size, T, D)
        loc_obs_out = self.loc_obs(h) # (batch_size, num_obs, state_dim)
        eta_obs = (lambda_diag_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)

        return eta_post, lambda_diag_post, lambda_off_post

    def expectations(self, nat_params):
        eta, lambda_diag, lambda_off = nat_params
        # eta.shape == (batch_size, T, state_dim)
        # lambda_diag.shape == (batch_size, T, D, D)
        # lambda_off.shape == (batch_size, T - 1, D, D)

        # Forward pass (t = 0, ..., T - 1)
        big_F = lambda_diag[:, 0] # (batch_size, state_dim, state_dim)
        little_f = eta[:, 0] # (batch_size, state_dim)
        big_H = 0
        big_F_list = [big_F]
        little_f_list = [little_f]
        for t in range(1, self.T):
            big_H -= 0.5 * torch.log(torch.linalg.det(big_F))
            tmp = torch.linalg.solve(big_F, lambda_off[:, t-1], left=False) # lambda_off[t-1] @ torch.linalg.inv(big_F)
            little_f = eta[:, t] - torch.matmul(tmp, little_f.unsqueeze(-1)).squeeze(-1)
            big_F = lambda_diag[:, t] - torch.matmul(tmp, lambda_off[:, t-1].mT)
            little_f_list.append(little_f)
            big_F_list.append(big_F)
        big_H -= 0.5 * torch.log(torch.linalg.det(big_F))

        # Backward pass (t = T - 1, ..., 0)
        big_M = big_F # (batch_size, state_dim, state_dim)
        little_m = little_f # (batch_size, state_dim)
        sigma = torch.linalg.inv(big_M) # (batch_size, state_dim, state_dim)
        sigma = (sigma + sigma.mT) / 2.0
        mu = torch.matmul(sigma, little_m.unsqueeze(-1)).squeeze(-1) # (state_dim, )
        sigma_list = [sigma]
        mu_list = [mu]
        sigma_pair_list = []
        for t in range(self.T - 2, -1, -1):
            big_C = big_M - big_F_list[t+1] + lambda_diag[:, t+1]
            tmp_left = torch.linalg.solve(big_C, lambda_off[:, t].mT, left=False) # lambda_off[t].T @ torch.linalg.inv(big_C)
            big_M = big_F_list[t] - torch.matmul(tmp_left, lambda_off[:, t])
            tmp_right = (little_m - little_f_list[t+1] + eta[:, t+1]).unsqueeze(-1)
            little_m = little_f_list[t] - torch.matmul(tmp_left, tmp_right).squeeze(-1)
            sigma = torch.linalg.inv(big_M)
            sigma = (sigma + sigma.mT) / 2.0
            mu = torch.matmul(sigma, little_m.unsqueeze(-1)).squeeze(-1)
            sigma_pair = torch.matmul(-sigma, tmp_left) # upper off diagonal covariance submatrix
            mu_list.append(mu)
            sigma_list.append(sigma)
            sigma_pair_list.append(sigma_pair)

        # Compute expected statistics
        mu = torch.stack(mu_list[::-1], dim=1)       # (batch_size, T, D)
        sigma = torch.stack(sigma_list[::-1], dim=1) # (batch_size, T, D, D)
        sigma_pair = torch.stack(sigma_pair_list[::-1], dim=1)

        # Check constraints
        if not torch.all(torch.isfinite(mu)):
            print('Mu not finite: ', mu[~torch.isfinite(mu)])
        if not torch.all(torch.isfinite(sigma_pair)):
            print('Sigma off diagonal not finite: ', sigma_pair[~torch.isfinite(sigma_pair)])
        if not torch.all(constraints.positive_definite.check(sigma)):
            eigvals = torch.linalg.eigh(sigma)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(sigma, sigma.mT))

        # Compute entropy
        entropy = big_H + 0.5 * self.state_dim * self.T * (1 + torch.log(2*np.pi*torch.ones([]))) # (batch_size, )

        # Return mean_params = (mu, e_x_sq, e_x_pair) and entropy
        return (mu, sigma, sigma_pair), entropy

    def rsample(self, mean_params):
        mu, sigma, sigma_pair = mean_params # mu.shape == (T, state_dim)
        batch_size = mu.shape[0]
        # mu.shape == (batch_size, T, state_dim)
        # sigma.shape == (batch_size, T, D, D)
        # sigma_pair.shape == (batch_size, T - 1, D, D)

        dist = self.dist(loc=0.0, scale=torch.ones(batch_size, self.T, self.state_dim)) # _standard_normal
        base = dist.sample()                               # (batch_size, T, state_dim)
        #print(base[:, -1].shape, (cholesky(sigma[:, -1]).mT).shape)
        #sample = base[:, -1] @ cholesky(sigma[:, -1]).mT   # (batch_size, state_dim)
        sample = (cholesky(sigma[:, -1]) @ base[:, -1].unsqueeze(-1)).squeeze(-1)
        #print(sample.shape)
        sample_list = [sample]                             # (batch_size, state_dim)
        for t in range(self.T - 2, -1, -1):
            tmp = torch.linalg.solve(sigma[:, t+1], sigma_pair[:, t], left=False) # sigma_pair[t] @ torch.linalg.inv(sigma[t+1])
            sample = (tmp @ sample.unsqueeze(-1)).squeeze(-1) + \
                (cholesky(sigma[:, t] - tmp @ sigma_pair[:, t].mT) @ base[:, t].unsqueeze(-1)).squeeze(-1)
                #base[:, t] @ cholesky(sigma[:, t] - tmp @ sigma_pair[:, t].mT).mT
            sample_list.append(sample)

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=1) + mu # (batch_size, T, state_dim)

        # Constrain samples and compute log_abs_det_jacobian
        samples = self.transform.inv(unconstrained_samples) # (batch_size, T, state_dim)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, T, state_dim)
        #samples1 = 1.0 * unconstrained_samples
        #transform1 = [D.transforms.SoftplusTransform(), D.transforms.AffineTransform(loc=self.transform.loc, scale=1.0)]
        #for t1 in transform1:
        #    samples1 = t1(samples1)
        #print(torch.all(samples == samples1))

        # Return (samples, log_abs_det_jacobian) of shape (batch_size, T, state_dim), (batch_size, )
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1)

    def forward(self, data, obs_idx, reject_cond=None):
        nat_params = self.nat_params(data, obs_idx)               # (batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)
        mean_params, entropy = self.expectations(nat_params)      # ((batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)), (batch_size, )
        samples, log_abs_det_jacobian = self.rsample(mean_params) # (batch_size, T, D), (batch_size, )
        
        if reject_cond is not None:
            mask = reject_cond(samples) #samples.min(-1).values.min(-1).values < reject_min
            #print(mask.sum())
            #num_rejects = mask.sum()
            while torch.any(mask):
                mean_params_tmp = [p[mask] for p in mean_params]
                samples_tmp, log_abs_det_jacobian_tmp = self.rsample(mean_params_tmp)
                samples[mask] = samples_tmp
                log_abs_det_jacobian[mask] = log_abs_det_jacobian_tmp
                mask = reject_cond(samples) #samples.min(-1).values.min(-1).values < reject_min
                #print(mask.sum())
                #num_rejects = mask.sum()
        
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy
