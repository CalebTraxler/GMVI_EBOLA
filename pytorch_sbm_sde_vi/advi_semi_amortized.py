import torch
from torch import distributions as D
from torch.distributions import constraints
from torch._C import _LinAlgError
from torch import nn
from torch.autograd import forward_ad as fwAD
import numpy as np
from modules import *
from transform import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    zero_off = torch.cat((torch.zeros(1, device=device), off))
    off_zero = torch.cat((off, torch.zeros(1, device=device)))
    tmp_left = torch.stack((zero_off, diag, off_zero), dim=-1) # (T, 3)

    zero_x = torch.cat((torch.zeros(1, device=device), x[:-1]))
    x_zero = torch.cat((x[1:], torch.zeros(1, device=device)))
    #tmp_right = torch.tensor([[i, j, k] for i, j, k in zip(zero_x, x, x_zero)])
    tmp_right = torch.stack((zero_x, x, x_zero), dim=-1)

    return torch.sum(tmp_left * tmp_right, dim=-1)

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

def block_trid_matmul1(diag, off, x, upper=True):
    a, b = x.shape
    mat_dense = vec_to_trid(diag, off, upper=upper)
    return (mat_dense @ x.reshape(-1)).reshape((a, b))

def vec_to_trid(diag, off, upper=False): # off must be block *lower* off diagonal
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

class ADVI(nn.Module):
    def __init__(self, transform=None):
        super().__init__()
        self.transform = transform if transform else IdentityTransform()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
    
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
    def __init__(self, T, state_dim, init_loc=0, init_chol_diag=1, init_chol_off=1, transform=None,
                 net_arch=None, net_init=None):
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T, self.state_dim = T, state_dim
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        print(net_arch, net_init)

        # Encode model parameters theta
        if 'net_init' in net_init['net_prior']:
            self.net_prior = net_init['net_prior']['net_init']
        else:
            kwargs = {**net_arch['net_prior'], **net_init['net_prior']}
            self.net_prior = MultiLayerPerceptron(**kwargs)
        if 'net_init' in net_init['loc_prior']:
            self.loc_prior = net_init['loc_prior']['net_init']
        else:
            self.loc_prior = Dense(net_arch['net_prior']['n_units'], self.state_dim, **net_init['loc_prior'])
        if 'net_init' in net_init['chol_diag_prior']:
            self.chol_diag_prior = net_init['chol_diag_prior']['net_init']
        else:
            self.chol_diag_prior = Dense(net_arch['net_prior']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_prior'])
        if 'net_init' in net_init['chol_off_prior']:
            self.chol_off_prior = net_init['chol_off_prior']['net_init']
        else:
            self.chol_off_prior = Dense(net_arch['net_prior']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_off_prior'])
        
        # Encode observations y
        if 'net_init' in net_init['net_obs']:
            self.net_obs = net_init['net_obs']['net_init']
        else:
            kwargs = {**net_arch['net_obs'], **net_init['net_obs']}
            self.net_obs = MultiLayerPerceptron(**kwargs)
        if 'net_init' in net_init['loc_obs']:
            self.loc_obs = net_init['loc_obs']['net_init']
        else:
            self.loc_obs = Dense(net_arch['net_obs']['n_units'], self.state_dim, **net_init['loc_obs'])
        if 'net_init' in net_init['chol_diag_obs']:
            self.chol_diag_obs = net_init['chol_diag_obs']['net_init']
        else:
            self.chol_diag_obs = Dense(net_arch['net_obs']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])

        # Fully optimized variational parameters
        self.info = None
        self.chol_diag = None
        self.chol_off = None

    # Maps unconstrained Cholesky of Lambda -> Lambda (or -0.5 Lambda, if neg_half is True) 
    def unc_to_nat(self, unconstrained_chol_diag, chol_off=None, neg_half=False):
        # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
        chol_diag = self.arg_transforms['chol_diag'](unconstrained_chol_diag)

        # Calculate Lambda
        if chol_off is None:
            lambda_diag = torch.matmul(chol_diag, chol_diag.mT)
            lambda_off = torch.zeros_like(lambda_diag, device=self.device)
        else:
            # chol_diag.shape == (batch_size, T, D, D) or (T, D, D)
            zeros = torch.zeros_like(chol_off[..., 0, :, :], device=self.device).unsqueeze(-3)
            tmp = torch.cat((zeros, torch.matmul(chol_off, chol_off.mT)), dim=-3)
            lambda_diag = torch.matmul(chol_diag, chol_diag.mT) + tmp # (T, state_dim, state_dim)
            lambda_off = torch.matmul(chol_off, chol_diag[..., :-1, :, :].mT) # (T-1, state_dim, state_dim)

        if neg_half:
            # Calculate -0.5*Lambda (the natural parameter)
            lambda_diag = -0.5 * lambda_diag.tril()
            lambda_off = -0.5 * lambda_off

        return lambda_diag, lambda_off

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    def nat_to_unc(self, lambda_diag, lambda_off, neg_half=False):
        if neg_half:
            # Calculate Lambda from -0.5 Lambda (the natural parameter)
            lambda_diag = -2 * (lambda_diag.tril() + lambda_diag.tril(-1).mT)
            lambda_off = -2 * lambda_off
        
        # Calculate (constrained) chol_diag and chol_off
        # lambda_diag.shape == (batch_size, T, D, D)
        chol_diag = [torch.linalg.cholesky(lambda_diag[:, 0])]
        chol_off = []
        for t in range(1, self.T):
            chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].mT, lambda_off[:, t-1], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
            chol_diag_sq = lambda_diag[:, t] - chol_off_prev @ chol_off_prev.mT
            chol_diag_t = torch.linalg.cholesky((chol_diag_sq + chol_diag_sq.mT)/2.0)
            chol_off.append(chol_off_prev)
            chol_diag.append(chol_diag_t)
        chol_diag = torch.stack(chol_diag, dim=-3) # (batch_size, T, D, D)
        chol_off = torch.stack(chol_off, dim=-3)   # (batch_size, T - 1, D, D)
        assert torch.all(constraints.lower_cholesky.check(chol_diag))
        
        # Transform to unconstrained diagonal entries
        unconstrained_chol_diag = self.arg_transforms['chol_diag'].inv(chol_diag)

        return unconstrained_chol_diag, chol_off

    def encode_lambda(self, h_theta, h_y, obs_idx):
        # Prior contribution: Cholesky_inv(diag_x, off_x)
        batch_size, num_obs, _ = h_y.shape
        if h_theta is not None:
            chol_diag_prior_out = self.chol_diag_prior(h_theta).reshape(batch_size, -1, self.state_dim, self.state_dim) # (batch_size, T, state_dim, state_dim)
            chol_off_prior_out = self.chol_off_prior(h_theta).reshape(batch_size, -1, self.state_dim, self.state_dim)[:, :-1]   # (batch_size, T-1, state_dim, state_dim)
        else:
            chol_diag_prior_out = self.chol_diag_prior
            chol_off_prior_out = self.chol_off_prior
        lambda_diag_prior, lambda_off_prior = self.unc_to_nat(chol_diag_prior_out, chol_off_prior_out)

        # Obs contribution: Cholesky_inv(diag_y)
        chol_diag_obs_out = self.chol_diag_obs(h_y).reshape(batch_size, -1, self.state_dim, self.state_dim) # (batch_size, num_obs, state_dim, state_dim)
        lambda_diag_obs, _ = self.unc_to_nat(chol_diag_obs_out) # (batch_size, num_obs, state_dim, state_dim)
        
        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_post = lambda_diag_prior * torch.ones((batch_size, 1, 1, 1), device=self.device) # (batch_size, T, D, D)
        lambda_off_post = lambda_off_prior * torch.ones((batch_size, 1, 1, 1), device=self.device)   # (batch_size, T - 1, D, D)
        row_idx = torch.arange(batch_size, dtype=torch.int, device=self.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device) # (batch_size, num_obs)
        lambda_diag_post[row_idx, obs_idx] += lambda_diag_obs

        return lambda_diag_post, lambda_off_post, (lambda_diag_prior, lambda_off_prior, lambda_diag_obs, row_idx)

    def encode_eta(self, h_theta, h_y, obs_idx, lambda_diag_prior, lambda_off_prior, lambda_diag_obs, row_idx):
        # Prior contribution: Lambda_x mu_x
        batch_size, num_obs, _ = h_y.shape
        if h_theta is not None:
            loc_prior_out = self.loc_prior(h_theta)
        else:
            loc_prior_out = self.loc_prior
        batched_block_trid_matmul = torch.vmap(block_trid_matmul)
        eta_prior = batched_block_trid_matmul(lambda_diag_prior, lambda_off_prior,  loc_prior_out) # (batch_size, T, D)
        
        # Obs contribution: Lambda_y mu_y
        loc_obs_out = self.loc_obs(h_y) # (batch_size, num_obs, state_dim)
        eta_obs = (lambda_diag_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)
        
        # eta = Lambda_x mu_x + Lambda_y mu_y
        eta_post = eta_prior * torch.ones((batch_size, 1, 1), device=self.device) # (batch_size, T, D)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)

        return eta_post

    def encode(self, data, obs_idx, theta=None):
        # data.shape == (batch_size, num_obs, D)
        # obs_idx.shape == (batch_size, num_obs)
        # theta.shape == (batch_size, T, D+2D^2)
        if theta is not None:
            h_theta = self.net_prior(theta)  # (batch_size, T, num_units)
        h_y = self.net_obs(data)             # (batch_size, num_obs, num_units)

        # Reset precision (inv(covariance)) parameters
        lambda_diag_post, lambda_off_post, lambda_tmp = self.encode_lambda(h_theta, h_y, obs_idx)
        self.chol_diag, self.chol_off = self.nat_to_unc(lambda_diag_post, lambda_off_post)
        self.chol_diag.retain_grad()     # (batch_size, T, D, D)
        self.chol_off.retain_grad()      # (batch_size, T - 1, D, D)

        # Reset information (inv(covariance) * loc) parameters
        self.info = self.encode_eta(h_theta, h_y, obs_idx, *lambda_tmp)
        self.info.retain_grad()          # (batch_size, T, D)

    def nat_params(self):
        lambda_diag, lambda_off = self.unc_to_nat(self.chol_diag, self.chol_off, neg_half=True)
        return self.info, lambda_diag, lambda_off # (batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)

    def expectations(self, nat_params):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params                         # eta.shape == (batch_size, T, D)
        lambda_diag = -2 * (neg_half_lambda_diag.tril() + neg_half_lambda_diag.tril(-1).mT) # (batch_size, T, D, D)
        lambda_off = -2 * neg_half_lambda_off                                               # (batch_size, T - 1, D, D)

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

        e_x = mu + 0
        e_x_sq = sigma + torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(-2)) # mu @ mu.T
        e_x_sq = e_x_sq.tril() + e_x_sq.triu(1).mT
        e_x_pair = (sigma_pair + torch.matmul(mu[:, :-1].unsqueeze(-1), mu[:, 1:].unsqueeze(-2))).mT * 2 # mu[:-1] @ mu[1:].T

        # Check constraints
        if not torch.all(torch.isfinite(mu)):
            print('Mu not finite: ', mu[~torch.isfinite(mu)])
        if not torch.all(torch.isfinite(sigma_pair)):
            print('Sigma off diagonal not finite: ', sigma_pair[~torch.isfinite(sigma_pair)])
        if not torch.all(constraints.positive_definite.check(sigma)):
            eigvals = torch.linalg.eigh(sigma)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(sigma, sigma.mT))

        # Straight-through trick to compute natural gradients
        e_x.retain_grad()
        e_x_sq.retain_grad()
        e_x_pair.retain_grad()

        # Compute entropy
        entropy = big_H + 0.5 * self.state_dim * self.T * (1 + torch.log(2*np.pi*torch.ones([], device=self.device))) # (batch_size, )

        # Return mean_params = (mu, e_x_sq, e_x_pair) and entropy
        return (e_x, e_x_sq, e_x_pair), (mu, sigma, sigma_pair), entropy

    def rsample(self, mean_params, num_samples):
        ((mu, e_x_sq, e_x_pair), (mu1, sigma1, sigma_pair1)) = mean_params # mu.shape == (batch_size, T, D)
        e_x_sq = e_x_sq.diagonal(dim1=-2, dim2=-1).diag_embed() + (e_x_sq.tril(-1) + e_x_sq.tril(-1).mT) / 2
        e_x_pair = e_x_pair.mT / 2
        sigma = e_x_sq - torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(-2)) # (batch_size, T, D, D)
        sigma_pair = e_x_pair - torch.matmul(mu[:, :-1].unsqueeze(-1), mu[:, 1:].unsqueeze(-2)) # (batch_size, T-1, D, D)
        batch_size = mu.shape[0]
        
        try:
            assert torch.allclose(mu, mu1, atol=1e-4), mu1[~torch.isclose(mu, mu1)]
            assert torch.allclose(sigma, sigma1, atol=1e-4), sigma1[~torch.isclose(sigma, sigma1)]
            assert torch.allclose(sigma_pair, sigma_pair1, atol=1e-4), sigma_pair1[~torch.isclose(sigma_pair, sigma_pair1)]
        except:
            return None, mean_params

        if not torch.all(torch.isfinite(mu)):
            print('rsample mu not finite: ', mu[~torch.isfinite(mu)])
        if not torch.all(torch.isfinite(sigma_pair)):
            print('rsample sigma off diagonal not finite: ', sigma_pair[~torch.isfinite(sigma_pair)])
        if not torch.all(constraints.positive_definite.check(sigma)):
            eigvals = torch.linalg.eigh(sigma)[0]
            print('rsample sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(sigma, sigma.mT))

        dist = self.dist(loc=0.0, scale=torch.ones(batch_size, self.T, self.state_dim, device=self.device)) # _standard_normal
        base = dist.sample((num_samples, )).to(self.device)         # (num_samples, batch_size, T, D)
        sample = (cholesky(sigma[:, -1]) @ base[:, :, -1].unsqueeze(-1)).squeeze(-1) # (num_samples, batch_size, D)
        sample_list = [sample]                      # (T, )
        for t in range(self.T - 2, -1, -1):
            tmp = torch.linalg.solve(sigma[:, t+1], sigma_pair[:, t], left=False) # sigma_pair[t] @ torch.linalg.inv(sigma[t+1])
            sample = (tmp @ sample.unsqueeze(-1)).squeeze(-1) + \
                (cholesky(sigma[:, t] - tmp @ sigma_pair[:, t].mT) @ base[:, :, t].unsqueeze(-1)).squeeze(-1)
            sample_list.append(sample)

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=-2) + mu # (num_samples, batch_size, T, D)

        # Constrain samples and compute log_abs_det_jacobian
        samples = self.transform.inv(unconstrained_samples) # (num_samples, batch_size, T, D)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (num_samples, batch_size, T, D)

        # Return (samples, log_abs_det_jacobian) of shape (num_samples, batch_size, T, state_dim), (num_samples, batch_size)
        return samples, log_abs_det_jacobian.sum((-1, -2))

    def forward(self, batch_size):
        nat_params = self.nat_params()                       # (batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)
        mean_params, mean_params1, entropy = self.expectations(nat_params) # ((batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)), (batch_size, )
        samples, log_abs_det_jacobian = self.rsample((mean_params, mean_params1), batch_size) # (num_sampls, batch_size, T, D), (num_samples, batch_size)
        if samples is None:
            mean_params = log_abs_det_jacobian
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy

    def backward(self, loss, nat_params, mean_params, nat_grad=False, create_graph=False, retain_graph=False):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params
        mu, e_x_sq, e_x_pair = mean_params

        if nat_grad:
            mu_grad = torch.autograd.grad(loss, mu, create_graph=create_graph, retain_graph=True)[0]
            e_x_sq_grad = torch.autograd.grad(loss, e_x_sq, create_graph=create_graph, retain_graph=True)[0]
            e_x_pair_grad = torch.autograd.grad(loss, e_x_pair, create_graph=create_graph, retain_graph=retain_graph)[0]
        
            # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
            info_grad = mu_grad + eta #(commented out bc entropy is computed as a fn of mu)
            
            # for the constrained parameter, run a forward mode step with ntou (the inverse of uton)
            with fwAD.dual_level():
                # remember to add neg_half_Lambda to the grad from the entropy term
                # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
                dual_lambda_diag = fwAD.make_dual(neg_half_lambda_diag, e_x_sq_grad + neg_half_lambda_diag)
                dual_lambda_off = fwAD.make_dual(neg_half_lambda_off, e_x_pair_grad + neg_half_lambda_off)
                dual_chol_diag, dual_chol_off = self.nat_to_unc(dual_lambda_diag, dual_lambda_off, neg_half=True)
                chol_diag_grad = fwAD.unpack_dual(dual_chol_diag).tangent
                chol_off_grad = fwAD.unpack_dual(dual_chol_off).tangent

        else:
            info_grad = torch.autograd.grad(loss, info, create_graph=create_graph, retain_graph=True)[0]
            chol_diag_grad = torch.autograd.grad(loss, chol_diag, create_graph=create_graph, retain_graph=True)[0]
            chol_off_grad = torch.autograd.grad(loss, chol_off, create_graph=create_graph, retain_graph=retain_graph)[0]

        return info_grad, chol_diag_grad, chol_off_grad

    def step(self, lr, g):
        info_grad, chol_diag_grad, chol_off_grad = g
        self.info = self.info - lr * info_grad
        self.chol_diag = self.chol_diag - lr * chol_diag_grad
        self.chol_off = self.chol_off - lr * chol_off_grad

class GaussMarkovCholeskyLC(ADVI):
    def __init__(self, T, state_dim, init_loc=0, init_chol_diag=1, init_chol_off=1, transform=None,
                 net_arch=None, net_init=None):
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T, self.state_dim = T, state_dim
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        #print(net_arch, net_init)

        # Encode model parameters theta
        if 'net_init' in net_init['net_prior']:
            self.net_prior = net_init['net_prior']['net_init']
        else:
            kwargs = {**net_arch['net_prior'], **net_init['net_prior']}
            self.net_prior = MultiLayerPerceptron(**kwargs)
        if 'net_init' in net_init['loc_prior']:
            self.loc_prior = net_init['loc_prior']['net_init']
        else:
            self.loc_prior = Dense(net_arch['net_prior']['n_units'], self.state_dim, **net_init['loc_prior'])
        if 'net_init' in net_init['chol_diag_prior_net']:
            self.chol_diag_prior_net = net_init['chol_diag_prior_net']['net_init']
        else:
            raise NotImplementedError
        if 'val_init' in net_init['chol_diag_prior_vals']:
            self.chol_diag_prior_vals = nn.Parameter(net_init['chol_diag_prior_vals']['val_init'])
        else:
            raise NotImplementedError
        if 'val_init' in net_init['chol_off_prior_vals']:
            self.chol_off_prior_vals = nn.Parameter(net_init['chol_off_prior_vals']['val_init'])
        else:
            raise NotImplementedError
        
        # Encode observations y
        if 'net_init' in net_init['net_obs']:
            self.net_obs = net_init['net_obs']['net_init']
        else:
            kwargs = {**net_arch['net_obs'], **net_init['net_obs']}
            self.net_obs = MultiLayerPerceptron(**kwargs)
        if 'net_init' in net_init['loc_obs']:
            self.loc_obs = net_init['loc_obs']['net_init']
        else:
            self.loc_obs = Dense(net_arch['net_obs']['n_units'], self.state_dim, **net_init['loc_obs'])
        if 'net_init' in net_init['chol_diag_obs']:
            self.chol_diag_obs = net_init['chol_diag_obs']['net_init']
        else:
            self.chol_diag_obs = Dense(net_arch['net_obs']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])

        # Fully optimized variational parameters
        self.info = None
        self.chol_diag = None
        self.chol_off = None

    # Maps unconstrained Cholesky of Lambda -> Lambda (or -0.5 Lambda, if neg_half is True) 
    def unc_to_nat(self, chol_diag, chol_off=None, neg_half=False, unc_diag=True):
        # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
        if unc_diag:
            chol_diag = self.arg_transforms['chol_diag'](chol_diag)

        # Calculate Lambda
        if chol_off is None:
            lambda_diag = torch.matmul(chol_diag, chol_diag.mT)
            lambda_off = None #torch.zeros_like(lambda_diag, device=self.device)
        else:
            # chol_diag.shape == (batch_size, T, D, D) or (T, D, D)
            zeros = torch.zeros_like(chol_off[..., 0, :, :], device=self.device).unsqueeze(-3)
            tmp = torch.cat((zeros, torch.matmul(chol_off, chol_off.mT)), dim=-3)
            lambda_diag = torch.matmul(chol_diag, chol_diag.mT) + tmp # (T, state_dim, state_dim)
            lambda_off = torch.matmul(chol_off, chol_diag[..., :-1, :, :].mT) # (T-1, state_dim, state_dim)
        assert torch.all(constraints.positive_definite.check(lambda_diag))

        if neg_half:
            # Calculate -0.5*Lambda (the natural parameter)
            lambda_diag = -0.5 * lambda_diag.tril()
            lambda_off = -0.5 * lambda_off

        return lambda_diag, lambda_off

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    def nat_to_unc(self, lambda_diag, lambda_off, neg_half=False):
        if neg_half:
            # Calculate Lambda from -0.5 Lambda (the natural parameter)
            lambda_diag = -2 * (lambda_diag.tril() + lambda_diag.tril(-1).mT)
            lambda_off = -2 * lambda_off
        
        # Calculate (constrained) chol_diag and chol_off
        # lambda_diag.shape == (batch_size, T, D, D)
        chol_diag = [torch.linalg.cholesky(lambda_diag[:, 0])]
        chol_off = []
        for t in range(1, self.T):
            chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].mT, lambda_off[:, t-1], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
            chol_diag_sq = lambda_diag[:, t] - chol_off_prev @ chol_off_prev.mT
            chol_diag_t = torch.linalg.cholesky((chol_diag_sq + chol_diag_sq.mT)/2.0)
            chol_off.append(chol_off_prev)
            chol_diag.append(chol_diag_t)
        chol_diag = torch.stack(chol_diag, dim=-3) # (batch_size, T, D, D)
        chol_off = torch.stack(chol_off, dim=-3)   # (batch_size, T - 1, D, D)
        assert torch.all(constraints.lower_cholesky.check(chol_diag))
        
        # Transform to unconstrained diagonal entries
        unconstrained_chol_diag = self.arg_transforms['chol_diag'].inv(chol_diag)

        return unconstrained_chol_diag, chol_off

    def weighted_sum(self, weights, vals):
        # Take weighted sum (B, T, K), (K, D, D)
        w = weights.unsqueeze(-1).unsqueeze(-1)        # (B, T, K, 1, 1)
        v = vals                                       # (K, D, D)
        out = (w * v).sum(-3)                          # (B, T, D, D)
        #print('lambda_diag', lambda_diag)

        return out

    def encode_lambda(self, h_theta, h_y, obs_idx):
        # Prior contribution: Cholesky_inv(diag_x, off_x)
        batch_size, num_obs, _ = h_y.shape
        if h_theta is not None:
            # Lambda_x
            lambda_prior_probs = self.chol_diag_prior_net(h_theta).reshape(batch_size, self.T, -1) # (batch_size, T, K)
            #chol_diag_prior_vals = self.arg_transforms['chol_diag'](self.chol_diag_prior_vals)
            #lambda_diag_prior_vals = torch.matmul(chol_diag_prior_vals, chol_diag_prior_vals.mT)                  # (B, D, D)
            lambda_diag_prior_vals, _ = self.unc_to_nat(self.chol_diag_prior_vals, None, unc_diag=True)
            chol_diag_prior_vals = torch.linalg.cholesky(self.weighted_sum(lambda_prior_probs, lambda_diag_prior_vals))     # (B, T, D, D)
            chol_off_prior_vals = self.chol_off_prior_vals * torch.ones(batch_size, 1, 1, 1, device=self.device)   # (B, T, D, D) 
            lambda_diag_prior, lambda_off_prior = self.unc_to_nat(chol_diag_prior_vals, chol_off_prior_vals, unc_diag=False)
        else:
            raise NotImplementedError

        # Obs contribution: Cholesky_inv(diag_y)
        chol_diag_obs_out = self.chol_diag_obs(h_y).reshape(batch_size, -1, self.state_dim, self.state_dim) # (batch_size, num_obs, state_dim, state_dim)
        lambda_diag_obs, _ = self.unc_to_nat(chol_diag_obs_out) # (batch_size, num_obs, state_dim, state_dim)

        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_post = lambda_diag_prior * torch.ones((batch_size, 1, 1, 1), device=self.device) # (batch_size, T, D, D)
        lambda_off_post = lambda_off_prior * torch.ones((batch_size, 1, 1, 1), device=self.device)   # (batch_size, T - 1, D, D)
        row_idx = torch.arange(batch_size, dtype=torch.int, device=self.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device) # (batch_size, num_obs)
        lambda_diag_post[row_idx, obs_idx] += lambda_diag_obs
        assert torch.all(constraints.positive_definite.check(lambda_diag_post))

        return lambda_diag_post, lambda_off_post, (lambda_diag_prior, lambda_off_prior, lambda_diag_obs, row_idx)

    def encode_eta(self, h_theta, h_y, obs_idx, lambda_diag_prior, lambda_off_prior, lambda_diag_obs, row_idx):
        # Prior contribution: Lambda_x mu_x
        batch_size, num_obs, _ = h_y.shape
        if h_theta is not None:
            loc_prior_out = self.loc_prior(h_theta)
        else:
            loc_prior_out = self.loc_prior
        batched_block_trid_matmul = torch.vmap(block_trid_matmul)
        eta_prior = batched_block_trid_matmul(lambda_diag_prior, lambda_off_prior,  loc_prior_out) # (T, D)
        
        # Obs contribution: Lambda_y mu_y
        loc_obs_out = self.loc_obs(h_y) # (batch_size, num_obs, state_dim)
        eta_obs = (lambda_diag_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)
        
        # eta = Lambda_x mu_x + Lambda_y mu_y
        eta_post = eta_prior * torch.ones((batch_size, 1, 1), device=self.device) # (batch_size, T, D)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)

        return eta_post

    def encode(self, data, obs_idx, theta=None):
        # data.shape == (batch_size, num_obs, D)
        # obs_idx.shape == (batch_size, num_obs)
        # theta.shape == (batch_size, T, D+2D^2)
        if theta is not None:
            h_theta = self.net_prior(theta)  # (batch_size, T, num_units)
        h_y = self.net_obs(data)             # (batch_size, num_obs, num_units)

        # Reset precision (inv(covariance)) parameters
        lambda_diag_post, lambda_off_post, lambda_tmp = self.encode_lambda(h_theta, h_y, obs_idx)
        self.chol_diag, self.chol_off = self.nat_to_unc(lambda_diag_post, lambda_off_post)
        self.chol_diag.retain_grad()     # (batch_size, T, D, D)
        self.chol_off.retain_grad()      # (batch_size, T - 1, D, D)

        # Reset information (inv(covariance) * loc) parameters
        self.info = self.encode_eta(h_theta, h_y, obs_idx, *lambda_tmp)
        self.info.retain_grad()          # (batch_size, T, D)

    def nat_params(self):
        lambda_diag, lambda_off = self.unc_to_nat(self.chol_diag, self.chol_off, neg_half=True)
        return self.info, lambda_diag, lambda_off # (batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)

    def expectations(self, nat_params):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params                         # eta.shape == (batch_size, T, D)
        lambda_diag = -2 * (neg_half_lambda_diag.tril() + neg_half_lambda_diag.tril(-1).mT) # (batch_size, T, D, D)
        lambda_off = -2 * neg_half_lambda_off                                               # (batch_size, T - 1, D, D)
        assert torch.all(constraints.positive_definite.check(lambda_diag))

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

        e_x = mu + 0
        e_x_sq = sigma + torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(-2)) # mu @ mu.T
        e_x_sq = e_x_sq.tril() + e_x_sq.triu(1).mT
        e_x_pair = (sigma_pair + torch.matmul(mu[:, :-1].unsqueeze(-1), mu[:, 1:].unsqueeze(-2))).mT * 2 # mu[:-1] @ mu[1:].T

        # Check constraints
        if not torch.all(torch.isfinite(mu)):
            print('expectations: Mu not finite: ', mu[~torch.isfinite(mu)])
        if not torch.all(torch.isfinite(sigma_pair)):
            print('expectations: Sigma off diagonal not finite: ', sigma_pair[~torch.isfinite(sigma_pair)])
        if not torch.all(constraints.positive_definite.check(sigma)):
            eigvals = torch.linalg.eigh(sigma)[0]
            print('expectations: Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(sigma, sigma.mT))

        # Straight-through trick to compute natural gradients
        e_x.retain_grad()
        e_x_sq.retain_grad()
        e_x_pair.retain_grad()

        # Compute entropy
        entropy = big_H + 0.5 * self.state_dim * self.T * (1 + torch.log(2*np.pi*torch.ones([], device=self.device))) # (batch_size, )

        # Return mean_params = (mu, e_x_sq, e_x_pair) and entropy
        return (e_x, e_x_sq, e_x_pair), (mu, sigma, sigma_pair), entropy

    def rsample(self, mean_params, num_samples):
        ((mu, e_x_sq, e_x_pair), (mu1, sigma1, sigma_pair1)) = mean_params # mu.shape == (batch_size, T, D)
        e_x_sq = e_x_sq.diagonal(dim1=-2, dim2=-1).diag_embed() + (e_x_sq.tril(-1) + e_x_sq.tril(-1).mT) / 2
        e_x_pair = e_x_pair.mT / 2
        sigma = e_x_sq - torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(-2)) # (batch_size, T, D, D)
        sigma_pair = e_x_pair - torch.matmul(mu[:, :-1].unsqueeze(-1), mu[:, 1:].unsqueeze(-2)) # (batch_size, T-1, D, D)
        batch_size = mu.shape[0]
        
        try:
            assert torch.allclose(mu, mu1, atol=1e-4), mu1[~torch.isclose(mu, mu1)]
            assert torch.allclose(sigma, sigma1, atol=1e-4), sigma1[~torch.isclose(sigma, sigma1)]
            assert torch.allclose(sigma_pair, sigma_pair1, atol=1e-4), sigma_pair1[~torch.isclose(sigma_pair, sigma_pair1)]
        except:
            print('Mean params unpacked in rsample != mean params in expectation')
            return None, mean_params

        if not torch.all(torch.isfinite(mu)):
            print('rsample mu not finite: ', mu[~torch.isfinite(mu)])
        if not torch.all(torch.isfinite(sigma_pair)):
            print('rsample sigma off diagonal not finite: ', sigma_pair[~torch.isfinite(sigma_pair)])
        if not torch.all(constraints.positive_definite.check(sigma)):
            eigvals = torch.linalg.eigh(sigma)[0]
            print('rsample sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(sigma, sigma.mT))

        dist = self.dist(loc=0.0, scale=torch.ones(batch_size, self.T, self.state_dim, device=self.device)) # _standard_normal
        base = dist.sample((num_samples, )).to(self.device)         # (num_samples, batch_size, T, D)
        sample = (cholesky(sigma[:, -1]) @ base[:, :, -1].unsqueeze(-1)).squeeze(-1) # (num_samples, batch_size, D)
        sample_list = [sample]                      # (T, )
        for t in range(self.T - 2, -1, -1):
            tmp = torch.linalg.solve(sigma[:, t+1], sigma_pair[:, t], left=False) # sigma_pair[t] @ torch.linalg.inv(sigma[t+1])
            sample = (tmp @ sample.unsqueeze(-1)).squeeze(-1) + \
                (cholesky(sigma[:, t] - tmp @ sigma_pair[:, t].mT) @ base[:, :, t].unsqueeze(-1)).squeeze(-1)
            sample_list.append(sample)

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=-2) + mu # (num_samples, batch_size, T, D)

        # Constrain samples and compute log_abs_det_jacobian
        samples = self.transform.inv(unconstrained_samples) # (num_samples, batch_size, T, D)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (num_samples, batch_size, T, D)

        # Return (samples, log_abs_det_jacobian) of shape (num_samples, batch_size, T, state_dim), (num_samples, batch_size)
        return samples, log_abs_det_jacobian.sum((-1, -2))

    def forward(self, batch_size):
        nat_params = self.nat_params()                       # (batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)
        mean_params, mean_params1, entropy = self.expectations(nat_params) # ((batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)), (batch_size, )
        samples, log_abs_det_jacobian = self.rsample((mean_params, mean_params1), batch_size) # (num_sampls, batch_size, T, D), (num_samples, batch_size)
        if samples is None:
            mean_params = log_abs_det_jacobian
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy

    def backward(self, loss, nat_params, mean_params, nat_grad=False, create_graph=False, retain_graph=False):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params
        mu, e_x_sq, e_x_pair = mean_params

        if nat_grad:
            mu_grad = torch.autograd.grad(loss, mu, create_graph=create_graph, retain_graph=True)[0]
            e_x_sq_grad = torch.autograd.grad(loss, e_x_sq, create_graph=create_graph, retain_graph=True)[0]
            e_x_pair_grad = torch.autograd.grad(loss, e_x_pair, create_graph=create_graph, retain_graph=retain_graph)[0]
        
            # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
            info_grad = mu_grad + eta #(commented out bc entropy is computed as a fn of mu)
            
            # for the constrained parameter, run a forward mode step with ntou (the inverse of uton)
            with fwAD.dual_level():
                # remember to add neg_half_Lambda to the grad from the entropy term
                # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
                dual_lambda_diag = fwAD.make_dual(neg_half_lambda_diag, e_x_sq_grad + neg_half_lambda_diag)
                dual_lambda_off = fwAD.make_dual(neg_half_lambda_off, e_x_pair_grad + neg_half_lambda_off)
                dual_chol_diag, dual_chol_off = self.nat_to_unc(dual_lambda_diag, dual_lambda_off, neg_half=True)
                chol_diag_grad = fwAD.unpack_dual(dual_chol_diag).tangent
                chol_off_grad = fwAD.unpack_dual(dual_chol_off).tangent

        else:
            info_grad = torch.autograd.grad(loss, info, create_graph=create_graph, retain_graph=True)[0]
            chol_diag_grad = torch.autograd.grad(loss, chol_diag, create_graph=create_graph, retain_graph=True)[0]
            chol_off_grad = torch.autograd.grad(loss, chol_off, create_graph=create_graph, retain_graph=retain_graph)[0]

        return info_grad, chol_diag_grad, chol_off_grad

    def step(self, lr, g):
        info_grad, chol_diag_grad, chol_off_grad = g
        self.info = self.info - lr * info_grad
        self.chol_diag = self.chol_diag - lr * chol_diag_grad
        self.chol_off = self.chol_off - lr * chol_off_grad

class FullRank(ADVI):
    def __init__(self, init_info=0, init_chol_lambda=1, transform=None):
        # Initialize base dist
        super().__init__(transform)
        self.dist = D.multivariate_normal.MultivariateNormal

        # Validate args
        self.arg_transforms = {'chol_lambda': LowerCholeskyTransform(SoftplusTransform())}
        assert torch.all(constraints.lower_cholesky.check(init_chol_lambda))

        # Encoder
        self.info_init = nn.Parameter(init_info) # (D, )
        unconstrained_chol_lambda = self.arg_transforms['chol_lambda'].inv(init_chol_lambda)
        self.chol_lambda_init = nn.Parameter(unconstrained_chol_lambda) # (D, D)

        # Fully optimized variational parameters
        self.info = None
        self.chol_lambda = None

    # Maps unconstrained Cholesky of Lambda -> Lambda (or -0.5 Lambda, if neg_half is True) 
    def unc_to_nat(self, unconstrained_chol_lambda, neg_half=False):
        # Transform Cholesky(Lambda) to the constrained values (i.e. lower Cholesky)
        chol_lambda = self.arg_transforms['chol_lambda'](unconstrained_chol_lambda)

        # Calculate Lambda
        lambda_dense = torch.matmul(chol_lambda, chol_lambda.mT)

        # Calculate -0.5*Lambda (the natural parameter)
        if neg_half:
            lambda_dense = -0.5 * lambda_dense.tril()

        return lambda_dense

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    def nat_to_unc(self, lambda_dense, neg_half=False):
        # Calculate Lambda from -0.5 Lambda (the natural parameter)
        if neg_half:
            lambda_dense = -2 * (lambda_dense.tril() + lambda_dense.tril(-1).mT)
        
        # Calculate Cholesky(Lambda)
        chol_lambda = torch.linalg.cholesky(lambda_dense)
        assert torch.all(constraints.lower_cholesky.check(chol_lambda))
        
        # Transform to unconstrained diagonal entries
        unconstrained_chol_lambda = self.arg_transforms['chol_lambda'].inv(chol_lambda)

        return unconstrained_chol_lambda

    def reset(self):
        # Reset information parameters
        self.info = 1.0 * self.info_init # (D, )
        self.info.retain_grad()

        # Reset precision parameters
        self.chol_lambda = 1.0 * self.chol_lambda_init # (D, D)?
        self.chol_lambda.retain_grad()

    def nat_params(self):
        lambda_dense = self.unc_to_nat(self.chol_lambda, neg_half=True)
        return self.info, lambda_dense # (D, ), (D, D)

    def expectations(self, nat_params):
        # Return E(X) = mu and E(X^2) = sigma + mu @ mu.T
        eta, neg_half_lambda = nat_params # eta.shape == (D, )
        lambda_dense = -2 * (neg_half_lambda.tril() + neg_half_lambda.tril(-1).mT) # (D, D)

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
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(sigma, sigma.mT))

        # Straight-through trick to compute natural gradients
        e_x.retain_grad()
        e_x_sq.retain_grad()

        # Return mean_params = (mu, e_x_sq)
        return (e_x, e_x_sq)

    def rsample(self, mean_params, batch_size):
        mu, e_x_sq = mean_params # mu.shape == (D, )
        e_x_sq = e_x_sq.diagonal(dim1=-2, dim2=-1).diag_embed() + (e_x_sq.tril(-1) + e_x_sq.tril(-1).mT) / 2
        sigma = e_x_sq - torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(0)) # (D, D)

        # Instantiate current variational distribution
        dist = self.dist(loc=mu, covariance_matrix=sigma)

        # Draw samples, compute log_abs_det_jacobian and entropy
        unconstrained_samples = dist.rsample((batch_size, ))
        samples = self.transform.inv(unconstrained_samples) # (batch_size, D)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, D)
        entropy = dist.entropy() # scalar

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, D), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1), entropy.sum()

    def forward(self, batch_size):
        nat_params = self.nat_params()              # (D, ), (D, D)
        mean_params = self.expectations(nat_params) # (D, ), (D, D)
        samples, log_abs_det_jacobian, entropy = self.rsample(mean_params, batch_size) # (batch_size, D), (batch_size, ), scalar
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy

    def backward(self, loss, nat_params, mean_params, nat_grad=False, create_graph=False, retain_graph=False):
        eta, neg_half_lambda = nat_params
        mu, e_x_sq = mean_params

        if nat_grad:
            mu_grad = torch.autograd.grad(loss, mu, create_graph=create_graph, retain_graph=True)[0]
            e_x_sq_grad = torch.autograd.grad(loss, e_x_sq, create_graph=create_graph, retain_graph=retain_graph)[0]
        
            # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
            info_grad = mu_grad + eta #(commented out bc entropy is computed as a fn of mu)
            
            # for the constrained parameter, run a forward mode step with ntou (the inverse of uton)
            with fwAD.dual_level():
                # remember to add neg_half_Lambda to the grad from the entropy term
                # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
                dual_lambda = fwAD.make_dual(neg_half_lambda, e_x_sq_grad + neg_half_lambda)
                dual_chol_lambda = self.nat_to_unc(dual_lambda, neg_half=True)
                chol_lambda_grad = fwAD.unpack_dual(dual_chol_lambda).tangent
                assert chol_lambda_grad is not None

        else:
            info_grad = torch.autograd.grad(loss, info, create_graph=create_graph, retain_graph=True)[0]
            chol_lambda_grad = torch.autograd.grad(loss, chol_lambda, create_graph=create_graph, retain_graph=retain_graph)[0]

        return info_grad, chol_lambda_grad

    def step(self, lr, g):
        info_grad, chol_lambda_grad = g
        self.info = self.info - lr * info_grad
        self.chol_lambda = self.chol_lambda - lr * chol_lambda_grad

    def update_nat_grad(self, nat_params, mean_params):
        eta, neg_half_lambda = nat_params
        mu, e_x_sq = mean_params

        # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
        self.info_init.grad = mu.grad + eta #(commented out bc entropy is computed as a fn of mu)
        
        # for the constrained parameter, run a forward mode step with ntou (the inverse of uton)
        with fwAD.dual_level():
            # remember to add neg_half_Lambda to the grad from the entropy term
            # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
            dual_lambda = fwAD.make_dual(neg_half_lambda, e_x_sq.grad + neg_half_lambda)
            dual_chol_lambda = self.nat_to_unc(dual_lambda, neg_half=True)
            self.chol_lambda_init.grad = fwAD.unpack_dual(dual_chol_lambda).tangent
            assert self.chol_lambda_init.grad is not None
