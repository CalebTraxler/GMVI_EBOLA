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
from architectures.GMVI_reg import GaussMarkovRegParam
import sys
import os
import dill


def create_GaussMarkovCholeskyAnalytic(optimize_natparams):
    # Choose the appropriate base class
    BaseClass = GaussMarkovNatParam if optimize_natparams else GaussMarkovRegParam

    class GaussMarkovCholeskyAnalytic(BaseClass):
        def __init__(self, T, state_dim, init_loc=0, init_chol_diag=1, 
                        init_chol_off=1, transform=None, 
                        optimize_natparams=True, optimize_mu=False):
            # Initialize base dist eps_t
            super().__init__(transform)
            self.dist = D.normal.Normal
            self.T, self.state_dim = T, state_dim
            #print(net_arch, net_init)
            # Fully optimized variational parameters
            self.info = None
            self.mu = None
            self.chol_diag = None
            self.chol_off = None
            self.optimize_natparams = optimize_natparams
            self.optimize_mu = optimize_mu

        def encode_lambda(self, cov_pair_prior, sigma_obs, weight_obs, obs_idx):
            # cov_pair_prior.shape == (batch_size, T - 1, 2D*2D)
            # sigma_obs.shape == (batch_size, num_obs, obs_dim)
            batch_size, num_obs, obs_dim = sigma_obs.shape

            # Prior contribution: Lambda_x = inv(Cov_x)
            cov_diag_prior = torch.cat((cov_pair_prior[:, :, :self.state_dim, :self.state_dim],
                                        cov_pair_prior[:, -1, self.state_dim:, self.state_dim:
                                            ].unsqueeze(-3)), dim=-3)
            cov_off_prior = cov_pair_prior[:, :, self.state_dim:, :self.state_dim]
            lambda_diag_prior, lambda_off_prior = block_trid_inv(cov_diag_prior, cov_off_prior)

            # Obs contribution: Lambda_y = inv(Cov_y)
            #sigma_obs = sigma_obs.unsqueeze(-1) # (batch_size, num_obs, obs_dim)
            lambda_diag_obs_base = torch.diag_embed(
                torch.ones([], device=self.device) / sigma_obs**2) # (B, num_obs, D, D)
            lambda_diag_obs = weight_obs.swapaxes(-1,-2) @ lambda_diag_obs_base @ weight_obs

            # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
            lambda_diag_post = lambda_diag_prior * torch.ones((batch_size, 1, 1, 1), device=self.device) # (batch_size, T, D, D)
            lambda_off_post = lambda_off_prior * torch.ones((batch_size, 1, 1, 1), device=self.device)   # (batch_size, T - 1, D, D)
            if obs_idx.dtype is torch.bool:
                mask = obs_idx.unsqueeze(-1).unsqueeze(-1)
                lambda_diag_obs = torch.where(mask, lambda_diag_obs, torch.zeros_like(lambda_diag_obs))
                lambda_diag_post = lambda_diag_post + lambda_diag_obs
                row_idx = None
            else:
                row_idx = torch.arange(
                    batch_size, dtype=torch.int, device=self.device
                    ).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device) # (batch_size, num_obs)
                lambda_diag_post[row_idx, obs_idx] += lambda_diag_obs
            assert torch.all(constraints.positive_definite.check(lambda_diag_post))

            return (lambda_diag_post, lambda_off_post, 
                    (lambda_diag_prior, lambda_off_prior, lambda_diag_obs_base, row_idx))

        def encode_eta(self, loc_prior, y, obs_idx, weight_obs, lambda_diag_prior, 
                        lambda_off_prior, lambda_diag_obs, row_idx):
            # loc_prior.shape == (batch_size, T, D)
            # y.shape == (batch_size, num_obs, D)
            batch_size, num_obs, _ = y.shape
            
            # Prior contribution: Lambda_x mu_x
            batched_block_trid_matmul = torch.vmap(block_trid_matmul)
            eta_prior = batched_block_trid_matmul(
                lambda_diag_prior, lambda_off_prior, loc_prior) # (batch_size, T, D)
            
            # Obs contribution: C^T Lambda_y y
            eta_obs = (weight_obs.swapaxes(-1,-2) @ lambda_diag_obs @ y.unsqueeze(-1)
                        ).squeeze(-1) # (batch_size, num_obs, state_dim)
            
            # eta = Lambda_x mu_x + Lambda_y mu_y
            if row_idx is None:
                mask = obs_idx.unsqueeze(-1)
                eta_obs = torch.where(mask, eta_obs, torch.zeros_like(eta_obs))
                eta_post = eta_prior + eta_obs
            else:
                eta_post = eta_prior
                eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)

            return eta_post

        def encode(self, data, obs_idx, theta=None, debug_mode=False):
            # data: (y, sigma_y)
            # obs_idx.shape == (batch_size, num_obs)
            # theta: (mu_x, cov_pair_x)
            loc_prior, cov_pair_prior = theta
            y, sigma_obs, weight_obs = data

            # Reset precision (inv(covariance)) parameters
            lambda_diag_post, lambda_off_post, lambda_tmp = self.encode_lambda(
                cov_pair_prior, sigma_obs, weight_obs, obs_idx)
            unc_chol_diag, unc_chol_off = self.nat_to_unc(lambda_diag_post, lambda_off_post)

            self.chol_diag, self.chol_off = unc_chol_diag, unc_chol_off
            self.chol_diag.requires_grad = True     # (batch_size, T, D, D)
            self.chol_off.requires_grad = True      # (batch_size, T - 1, D, D)

            # Reset information (inv(covariance) * loc) parameters
            info = self.encode_eta(loc_prior, y, obs_idx, weight_obs, *lambda_tmp)
            self.info = info
            
            if not self.optimize_mu:
                self.info.requires_grad = True          # (batch_size, T, D)
            else:
                chol_diag_posdef = self.arg_transforms['chol_diag'](self.chol_diag)
                self.mu = self.mu_from_nat(chol_diag_posdef, self.chol_off, self.info).detach()
                self.mu.requires_grad = True

        def step(self, lr, g, train_mode=False):
            if not self.optimize_mu:
                info_grad, chol_diag_grad, chol_off_grad = g
                self.info = self.info - lr * info_grad
                if not train_mode:
                    self.info = self.info.detach().requires_grad_()
            else:
                mu_grad, chol_diag_grad, chol_off_grad = g
                self.mu = self.mu - lr * mu_grad
                if not train_mode:
                    self.mu = self.mu.detach().requires_grad_()
            if type(lr) is float:
                lr_mat = lr
            else:
                lr_mat = lr.unsqueeze(-1)
            self.chol_diag = self.chol_diag - lr_mat * chol_diag_grad
            self.chol_off = self.chol_off - lr_mat * chol_off_grad
            if not train_mode:
                self.chol_diag = self.chol_diag.detach().requires_grad_()
                self.chol_off = self.chol_off.detach().requires_grad_()

    return GaussMarkovCholeskyAnalytic

def train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                   seed=0, print_every=10, nat_grad=False, optimize_natparams=True, 
                   optimize_mu=False, num_samples_prior=500, debug_mode=False, lr_decay_factor=1.,
                   max_grad_norm=None, init_file=None, automatic=False, normalize_grads=False,
                   test_name=None, run_name=None): 
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    print('device', device)
    sys.stdout.flush()
    
    # Initialize posterior q(x)
    GaussMarkovCholeskyAnalytic = create_GaussMarkovCholeskyAnalytic(optimize_natparams)
    q_x = GaussMarkovCholeskyAnalytic(T, state_dim, transform=model.transform, 
                                      optimize_natparams=optimize_natparams, optimize_mu=optimize_mu)

    if init_file is not None:
        print('Loading init from', init_file)
        q_x_tmp = torch.load(init_file)['q_x']
        q_x.info = q_x_tmp.info * torch.ones([])
        if not optimize_mu:
            q_x.info.grad = torch.zeros_like(q_x.info)
        else:
            q_x.mu = q_x_tmp.mu * torch.ones([])
            q_x.mu.grad = torch.zeros_like(q_x.mu) 
        q_x.chol_diag = q_x_tmp.chol_diag * torch.ones([])
        q_x.chol_off = q_x_tmp.chol_off * torch.ones([])
        q_x.chol_diag.grad = torch.zeros_like(q_x.chol_diag)
        q_x.chol_off.grad = torch.zeros_like(q_x.chol_off)
    
    theta = y_dict['theta']
    y, y_idx = y_dict['y'], y_dict['y_idx']

    skip_encode = init_file is not None
    if automatic:
        loss, loss_hist, seq_losses, q_x_init = \
            infer_torch_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                  nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=False, num_samples_prior=num_samples_prior,
                  print_every=print_every, debug_mode=debug_mode, lr_decay_factor=lr_decay_factor,
                  skip_encode=skip_encode, max_grad_norm=max_grad_norm)
    else:
        loss, loss_hist, seq_losses, q_x_init = \
            infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                  nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=False, num_samples_prior=num_samples_prior,
                  print_every=print_every, debug_mode=debug_mode, 
                  skip_encode=skip_encode, max_grad_norm=max_grad_norm, 
                  lr_decay_factor=lr_decay_factor, normalize_grads=normalize_grads)
    if loss is not None:
        print('Inference successful - final loss:', loss.item())
    else:
        loss_hist, nat_params, mean_params = loss_hist
        print('Inference failed - final loss before breaking:', loss_hist[-1])
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses}

    if loss is None:
        out['nat_params'] = nat_params
        out['mean_params'], out['mean_params1'] = mean_params

    # Save output
    grad_type = 'nat' if optimize_natparams else 'reg'
    optim_param_name = 'mu' if optimize_mu else 'info'

    if test_name is not None:
        save_dir = './results/sim/{}'.format(test_name)
    else:
        save_dir = (f'./results/sim/{model.__class__.__name__}'
                    f'-{model.diffusion_type}/')

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    if run_name is not None:
        out_file = f'{save_dir}/out_{run_name}.pt'
    else:
        out_file = f'{save_dir}/{grad_type}grad_analytical_init_{optim_param_name}.pt'
    torch.save(out, out_file, pickle_module=dill)
    print('Output saved to', out_file)

    return out