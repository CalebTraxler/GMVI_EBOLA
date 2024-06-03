import torch
from torch import distributions as D
from torch.distributions import constraints
from torch import nn
from torch.autograd import forward_ad as fwAD
import numpy as np
from modules import *
from transform import *
from semi_amortized_utils import *
from architectures.ADVI import ADVI

# out of date, needs e.g. scale, marginal samples

class GaussMarkovCholeskyLC(ADVI):
    def __init__(self, T, state_dim, init_loc=0, init_chol_diag=1, init_chol_off=1, transform=None,
                 net_arch=None, net_init=None):
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T, self.state_dim = T, state_dim
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        #[D.transforms.LowerCholeskyTransform()]
        #print(net_arch, net_init)

        if net_init is not None:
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

    def rsample(self, mean_params, num_samples, min_val=None, max_val=None):
        ((mu, e_x_sq, e_x_pair), (mu1, sigma1, sigma_pair1)) = mean_params # mu.shape == (batch_size, T, D)
        e_x_sq = e_x_sq.diagonal(dim1=-2, dim2=-1).diag_embed() + (e_x_sq.tril(-1) + e_x_sq.tril(-1).mT) / 2
        e_x_pair = e_x_pair.mT / 2
        sigma = e_x_sq - torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(-2)) # (batch_size, T, D, D)
        sigma_pair = e_x_pair - torch.matmul(mu[:, :-1].unsqueeze(-1), mu[:, 1:].unsqueeze(-2)) # (batch_size, T-1, D, D)
        batch_size = mu.shape[0]
        
        try:
            assert torch.allclose(mu, mu1, atol=1e-4)
            assert torch.allclose(sigma, sigma1, atol=1e-4)
            assert torch.allclose(sigma_pair, sigma_pair1, atol=1e-4)
        except:
            print('Mean params unpacked in rsample != mean params in expectation')
            if not torch.allclose(mu, mu1, atol=1e-4):
                mask = ~torch.isclose(mu, mu1)
                print('mu', mu[mask], mu1[mask])
            if not torch.allclose(sigma, sigma1, atol=1e-4):
                mask = ~torch.isclose(sigma, sigma1)
                print('sigma', sigma[mask], sigma1[mask])
                print('Is original cov matrix symmetric?', torch.allclose(sigma1, sigma1.mT))
            if not torch.allclose(sigma_pair, sigma_pair1, atol=1e-4):
                mask = ~torch.isclose(sigma_pair, sigma_pair1)
                print('sigma pair', sigma_pair[mask], sigma_pair1[mask])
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
        #samples = self.transform.inv(unconstrained_samples) # (num_samples, batch_size, T, D)
        #log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (num_samples, batch_size, T, D)
        samples, log_abs_det_jacobian = self.transform_log_abs_det_jacobian(unconstrained_samples, min_val, max_val)

        # Return (samples, log_abs_det_jacobian) of shape (num_samples, batch_size, T, state_dim), (num_samples, batch_size)
        return samples, log_abs_det_jacobian.sum((-1, -2))

    def forward(self, batch_size, min_val=None, max_val=None):
        nat_params = self.nat_params()                       # (batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)
        mean_params, mean_params1, entropy = self.expectations(nat_params) # ((batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)), (batch_size, )
        samples, log_abs_det_jacobian = self.rsample((mean_params, mean_params1), batch_size, min_val=min_val, max_val=max_val) # (num_sampls, batch_size, T, D), (num_samples, batch_size)
        if samples is None:
            mean_params = log_abs_det_jacobian
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy

    def backward(self, loss, nat_params, mean_params, nat_grad=False, create_graph=False, retain_graph=False):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params
        mu, e_x_sq, e_x_pair = mean_params

        if nat_grad:
            g = torch.autograd.grad(loss, (mu, e_x_sq, e_x_pair), create_graph=create_graph, retain_graph=retain_graph)
            mu_grad, e_x_sq_grad, e_x_pair_grad = g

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
            g = torch.autograd.grad(loss, (self.info, self.chol_diag, self.chol_off), create_graph=create_graph, retain_graph=retain_graph)
            info_grad, chol_diag_grad, chol_off_grad = g

        return info_grad, chol_diag_grad, chol_off_grad

    def step(self, lr, g):
        info_grad, chol_diag_grad, chol_off_grad = g
        self.info = self.info - lr * info_grad
        self.chol_diag = self.chol_diag - lr * chol_diag_grad
        self.chol_off = self.chol_off - lr * chol_off_grad
