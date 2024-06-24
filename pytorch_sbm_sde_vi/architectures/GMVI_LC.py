import torch
from torch import distributions as D
from torch.distributions import constraints
from torch import nn
from torch.autograd import forward_ad as fwAD
import numpy as np
from modules import *
from transform import *
from semi_amortized_utils import *
from architectures.GMVI_nat import GaussMarkovNatParam

# out of date, needs e.g. scale, marginal samples

class GaussMarkovCholeskyLC(GaussMarkovNatParam):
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

    def step(self, lr, g):
        info_grad, chol_diag_grad, chol_off_grad = g
        self.info = self.info - lr * info_grad
        self.chol_diag = self.chol_diag - lr * chol_diag_grad
        self.chol_off = self.chol_off - lr * chol_off_grad
