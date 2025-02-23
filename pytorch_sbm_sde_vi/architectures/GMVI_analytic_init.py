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
import time


def create_GaussMarkovCholeskyAnalytic(optimize_natparams):
    # Choose the appropriate base class
    BaseClass = GaussMarkovNatParam if optimize_natparams else GaussMarkovRegParam

    class GaussMarkovCholeskyAnalytic(BaseClass):
        def __init__(self, T, state_dim, init_loc=0, init_chol_diag=1, 
                        init_chol_off=1, transform=None, 
                        optimize_natparams=True, optimize_mu=False, optimize_constrained=False):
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
            self.optimize_constrained = optimize_constrained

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

            if self.optimize_mu or debug_mode:
                cov_diag_prior = torch.cat((cov_pair_prior[:, :, :self.state_dim, :self.state_dim],
                                            cov_pair_prior[:, -1, self.state_dim:, self.state_dim:
                                                ].unsqueeze(-3)), dim=-3)
                lambda_diag_prior = torch.linalg.inv(cov_diag_prior/10)
                lambda_off_prior = torch.zeros_like(lambda_diag_prior[:,1:])

                unc_chol_diag, unc_chol_off = self.nat_to_unc(lambda_diag_prior, lambda_off_prior)
                mu = loc_prior

                if hasattr(self, 'optimize_constrained') and self.optimize_constrained:
                    unc_chol_diag, unc_chol_off = self.unc_to_nat(unc_chol_diag, unc_chol_off, neg_half=True)

                if type(self.chol_diag) is torch.nn.parameter.Parameter:
                    self.chol_diag  = torch.nn.Parameter(unc_chol_diag)
                    self.chol_off = torch.nn.Parameter(unc_chol_off)
                else:
                    self.chol_diag = unc_chol_diag.detach().requires_grad_()
                    self.chol_off = unc_chol_off.detach().requires_grad_()

                if self.optimize_mu:
                    if type(self.chol_diag) is torch.nn.parameter.Parameter:
                        self.mu = torch.nn.Parameter(mu)
                    else:
                        self.mu = mu.detach().requires_grad_()
                    return
                else:
                    batched_block_trid_matmul = torch.vmap(block_trid_matmul)
                    eta_prior = batched_block_trid_matmul(lambda_diag_prior, lambda_off_prior, loc_prior) # (batch_size, T, D)
                    if type(self.chol_diag) is torch.nn.parameter.Parameter:
                        self.info = torch.nn.Parameter(eta_prior)
                    else:
                        self.info = eta_prior.detach().requires_grad_()
                    return
            
            # Reset precision (inv(covariance)) parameters
            lambda_diag_post, lambda_off_post, lambda_tmp = self.encode_lambda(
                cov_pair_prior, sigma_obs, weight_obs, obs_idx)
            unc_chol_diag, unc_chol_off = self.nat_to_unc(lambda_diag_post, lambda_off_post)

            if hasattr(self, 'optimize_constrained') and self.optimize_constrained:
                unc_chol_diag, unc_chol_off = self.unc_to_nat(unc_chol_diag, unc_chol_off, neg_half=True)

            if type(self.chol_diag) is torch.nn.parameter.Parameter:
                self.chol_diag, self.chol_off  = torch.nn.Parameter(unc_chol_diag), torch.nn.Parameter(unc_chol_off)
            else:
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
                mu = self.mu_from_nat(chol_diag_posdef, self.chol_off, self.info).detach()
                if type(self.chol_diag) is torch.nn.parameter.Parameter:
                    self.mu = torch.nn.Parameter(mu)
                else:
                    self.mu = mu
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
                   optimize_constrained=False, test_name=None, run_name=None): 
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    print('device', device)
    sys.stdout.flush()
    
    # Initialize posterior q(x)
    GaussMarkovCholeskyAnalytic = create_GaussMarkovCholeskyAnalytic(optimize_natparams)
    q_x = GaussMarkovCholeskyAnalytic(T, state_dim, transform=model.transform, 
                                      optimize_natparams=optimize_natparams, optimize_mu=optimize_mu,
                                      optimize_constrained=optimize_constrained)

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
        loss, loss_hist, seq_losses, q_x_init, times = \
            infer_torch_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                  nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=False, num_samples_prior=num_samples_prior,
                  print_every=print_every, debug_mode=debug_mode, lr_decay_factor=lr_decay_factor,
                  skip_encode=skip_encode, max_grad_norm=max_grad_norm, return_times=True)
    else:
        loss, loss_hist, seq_losses, q_x_init, times = \
            infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                  nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=False, num_samples_prior=num_samples_prior,
                  print_every=print_every, debug_mode=debug_mode, 
                  skip_encode=skip_encode, max_grad_norm=max_grad_norm, 
                  lr_decay_factor=lr_decay_factor, normalize_grads=normalize_grads, return_times=True)
    if loss is not None:
        print('Inference successful - final loss:', loss.item())
    else:
        loss_hist, nat_params, mean_params = loss_hist
        print('Inference failed - final loss before breaking:', loss_hist[-1])
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses,
           'times': times}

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


def infer_theta(model, y, y_idx, num_samples_prior, num_samples, infer_iters, 
                infer_lr, print_every, inner_infer_iters, inner_infer_lr, inner_infer_iters_init = None,
                fix_theta=None, automatic=False, learn_lr=False, nat_grad=True, optimize_natparams=True, 
                optimize_mu=False, normalize_grads=False, lr_decay_factor=1., variational=None, theta_init=None,
                retain_optim=True, max_grad_norm=None, init_file=None, test_name=None, run_name=None):
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt

    if variational == "meanfield":
    # initialize q_theta to p_theta, which we assume is in natgrad form
        if type(model.p_theta.base_dist) is torch.distributions.multivariate_normal.MultivariateNormal:
            prec_transform = SoftplusInvTransform()
            if theta_init is not None:
                mu = theta_init
            else:
                mu = model.p_theta.base_dist.loc
            prec = 10 * 1/model.p_theta.base_dist.covariance_matrix.diag()
            q_theta = (mu * prec, prec_transform(prec))
            p_theta_base = D.normal.Normal(loc=model.p_theta.base_dist.loc, 
                                           scale=model.p_theta.base_dist.covariance_matrix.diag().sqrt())
        else:
            raise NotImplementedError
    elif variational == "fullrank":
        if type(model.p_theta.base_dist) is torch.distributions.multivariate_normal.MultivariateNormal:
            prec_transform = LowerCholeskyTransform(SoftplusTransform())
            if theta_init is not None:
                mu = theta_init
            else:
                mu = model.p_theta.base_dist.loc

            if fix_theta is not None:
                mu = mu[~fix_theta[0]]
                cov = model.p_theta.base_dist.covariance_matrix[~fix_theta[0]][:,~fix_theta[0]]
                prec = 100 * torch.linalg.inv(cov)
                p_theta_base = D.multivariate_normal.MultivariateNormal(loc=mu, 
                                                                        covariance_matrix=cov)
            else:
                prec = 100 * torch.linalg.inv(model.p_theta.base_dist.covariance_matrix)
                p_theta_base = D.multivariate_normal.MultivariateNormal(loc=mu, covariance_matrix=model.p_theta.base_dist.covariance_matrix)
            q_theta = (prec.matmul(mu), prec_transform.inv(torch.linalg.cholesky(prec)))
        else:
            raise NotImplementedError
    elif variational is None:
        theta_p = model.p_theta.base_dist.loc.clone().requires_grad_()
    else:
        raise NotImplementedError

    GaussMarkovCholeskyAnalytic = create_GaussMarkovCholeskyAnalytic(optimize_natparams)
    q_x = GaussMarkovCholeskyAnalytic(T, state_dim, transform=model.transform, 
                                      optimize_natparams=optimize_natparams, optimize_mu=optimize_mu)

    if test_name is not None:
        save_dir = './results/sim/{}'.format(test_name)
    else:
        save_dir = (f'./results/sim/{model.__class__.__name__}'
                    f'-{model.diffusion_type}/')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    loss = np.inf
    loss_hist = []
    seq_losses = []

    starting_lr = infer_lr
    ending_lr = infer_lr * lr_decay_factor

    # Fully-optimized inference loop
    batch_size = y.shape[0]
    pbar = tqdm(total=infer_iters + 1, file=sys.stdout)
    times = []
    start = time.time()

    for jt in range(infer_iters + 1):
        if variational == "meanfield":
            # for natural gradient optimization of theta, compute expected statistics
            q_theta_var = 1/prec_transform.inv(q_theta[1])
            q_theta_frst = (q_theta[0] * q_theta_var).requires_grad_()
            q_theta_scnd = (q_theta_var + q_theta_frst.detach()**2).requires_grad_()

            # sample theta
            q_theta_sd = (q_theta_scnd - q_theta_frst**2).sqrt()
            q_theta_base = D.normal.Normal(loc=q_theta_frst, scale=q_theta_sd)
            theta = D.transformed_distribution.TransformedDistribution(q_theta_base, 
                                                                       model.p_theta.transforms).rsample(y.shape[:1])
            if fix_theta is not None:
                theta[:,fix_theta[0]] = fix_theta[1]

        elif variational == "fullrank":
            # for natural gradient optimization of theta, compute expected statistics
            q_theta_L = prec_transform(q_theta[1])
            q_theta_prec = q_theta_L.matmul(q_theta_L.T) + torch.eye(q_theta[0].shape[-1], device=q_theta[0].device) * 1e-6
            try:
                q_theta_var = torch.linalg.inv(q_theta_prec)
            except:
                return q_theta, q_theta_prec

            q_theta_frst = (q_theta_var.matmul(q_theta[0])).requires_grad_()
            q_theta_scnd = q_theta_var + torch.outer(q_theta_frst.detach(), q_theta_frst.detach())
            q_theta_scnd = (q_theta_scnd.tril() + q_theta_scnd.tril(-1)).requires_grad_()

            # sample theta
            q_theta_var_sample = (q_theta_scnd.tril() + q_theta_scnd.tril().T)/2 - torch.outer(q_theta_frst, q_theta_frst)
            q_theta_base = D.multivariate_normal.MultivariateNormal(loc=q_theta_frst, covariance_matrix=q_theta_var_sample)
            theta = D.transformed_distribution.TransformedDistribution(q_theta_base, 
                                                                       model.p_theta.transforms).rsample(y.shape[:1])
            if fix_theta is not None:
                full_theta = torch.zeros(theta.shape[0], model.p_theta.base_dist.loc.shape[-1], device=theta.device)
                full_theta[:,fix_theta[0]] = fix_theta[1]
                full_theta[:,~fix_theta[0]] = theta
                theta = full_theta
        else:
            theta = torch.tile(model.p_theta.transforms[0](theta_p), (y.shape[0], 1))

        skip_encode = (jt > 0) and retain_optim
        if (jt == 0) and (inner_infer_iters_init is not None):
            num_steps = inner_infer_iters_init
        else:
            num_steps = inner_infer_iters
            
        try:
            if automatic:
                _ = infer_torch_optim(inner_infer_lr, num_steps, num_samples, 
                                         q_x, model, theta.detach(), y, y_idx, nat_grad=nat_grad,
                                         optimize_mu=optimize_mu, seed=None, train_mode=False, no_pbar=True, 
                                         skip_encode=skip_encode, copy_init=False, 
                                         print_every=print_every, debug_mode=False, mean_loss=True,
                                         lr_decay_factor=1., max_grad_norm=max_grad_norm)[:3]
            else:
                _ = infer(inner_infer_lr, num_steps, num_samples,
                             q_x, model, theta.detach(), y, y_idx, nat_grad=nat_grad, optimize_mu=optimize_mu,
                             seed=None, train_mode=False, no_pbar=True, skip_encode=skip_encode, copy_init=False,
                             print_every=print_every, debug_mode=False, learn_lr=learn_lr,
                             mean_loss=True, lr_decay_factor=1., 
                             max_grad_norm=max_grad_norm, normalize_grads=normalize_grads)[:3]

        except ValueError:
            print("Exiting early on iteration {}".format(jt))
            break

        if retain_optim:
            q_x.info = q_x.info.detach().requires_grad_()
            q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
            q_x.chol_off = q_x.chol_off.detach().requires_grad_()

        loss, _, _, seq_loss = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None)
        if variational is not None:
            anneal_steps = 100
            if jt < anneal_steps:
                scaling_factor = 1
            elif jt < 2 * anneal_steps:
                steps_in = jt - anneal_steps
                scaling_factor = (1-steps_in/anneal_steps) + (steps_in/anneal_steps) * y.shape[0] # start at 1, move to batch size
            else:
                scaling_factor = y.shape[0]
            theta_kl_loss = D.kl.kl_divergence(q_theta_base, p_theta_base).sum()/scaling_factor
            loss = loss + theta_kl_loss
        loss_hist.append(loss.item())

        if variational == "meanfield":
            seq_losses.append(q_theta_frst)
        elif variational == "fullrank":
            seq_losses.append(q_theta_frst)    
        else:
            seq_losses.append(theta.detach())

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            pbar.write('Iterative refinement {} loss: {}'.format(jt, loss))

        # update learning rate
        if jt < 1000:
            infer_lr = starting_lr * (1-jt/1000) + ending_lr * (jt/1000)
        else:
            infer_lr = ending_lr

        if jt < infer_iters:
            if variational == "meanfield":
                gs = torch.autograd.grad(loss, (q_theta_frst, q_theta_scnd))
                new_eta = (q_theta[0] - infer_lr * gs[0]).detach().requires_grad_()
                with fwAD.dual_level():
                    dual_neghalf_prec = fwAD.make_dual(-1/2 * prec_transform.inv(q_theta[1]), gs[1])
                    dual_prec_param = prec_transform(-2 * dual_neghalf_prec)
                    prec_param_grad = fwAD.unpack_dual(dual_prec_param).tangent

                new_prec = (q_theta[1] - infer_lr * prec_param_grad).detach().requires_grad_()
                q_theta = (new_eta, new_prec)
            elif variational == "fullrank":
                gs = torch.autograd.grad(loss, (q_theta_frst, q_theta_scnd))
                new_eta = (q_theta[0] - infer_lr * gs[0]).detach().requires_grad_()
                with fwAD.dual_level():
                    dual_neghalf_prec = fwAD.make_dual(-1/2 * q_theta_prec.tril(), gs[1])
                    full_prec = -2 * (dual_neghalf_prec + dual_neghalf_prec.tril(-1).T)
                    dual_prec_param = prec_transform.inv(torch.linalg.cholesky(full_prec))
                    prec_param_grad = fwAD.unpack_dual(dual_prec_param).tangent

                new_prec = (q_theta[1] - infer_lr * prec_param_grad).detach().requires_grad_()
                q_theta = (new_eta, new_prec)
            else:
                gs = torch.autograd.grad(loss, theta_p)
                theta_p = (theta_p - infer_lr * gs[0]).detach().requires_grad_()

        if hasattr(q_x, 'chol_diag_posdef'):
            q_x.chol_diag_posdef = q_x.chol_diag_posdef.detach()

        if jt == 0 and type(q_x.chol_diag) is not torch.nn.parameter.Parameter:
            q_x.info = q_x.info.detach().requires_grad_()
            q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
            q_x.chol_off = q_x.chol_off.detach().requires_grad_()
            q_x_init = copy.deepcopy(q_x)
        elif jt == 0:
            q_x_init = copy.deepcopy(q_x)

        times.append(time.time() - start)
        pbar.update(1)

    print('Inference successful - final loss:', loss.item())
    # allows for deepcopying
    if hasattr(q_x, 'chol_diag_posdef'):
        q_x.chol_diag_posdef = q_x.chol_diag_posdef.detach()

    if type(q_x.chol_diag) is not torch.nn.parameter.Parameter:
        q_x.info = q_x.info.detach().requires_grad_()
        q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
        q_x.chol_off = q_x.chol_off.detach().requires_grad_()

    if variational:
        out = {'q_x': q_x,
               'q_x_init': q_x_init,
               'losses': loss_hist,
               'seq_losses': seq_losses,
               'q_theta': q_theta,
               'times': times}
    else:
        out = {'q_x': q_x,
               'q_x_init': q_x_init,
               'losses': loss_hist,
               'seq_losses': seq_losses,
               'q_theta': theta,
               'times': times}

    # Save output
    grad_type = 'nat' if nat_grad else 'reg'
    optim_param_name = 'info' #'mu' if optimize_mu else 'info'

    if run_name is not None:
        out_file = f'{save_dir}/out_{run_name}.pt'
    else:
        out_file = f'{save_dir}/{grad_type}grad_analytical_init_{optim_param_name}.pt'
    torch.save(out, out_file, pickle_module=dill)
    print('Output saved to', out_file)

    return out

def train_DKS(device, model, infer_lr, infer_iters, y, num_samples,
              seed=0, print_every=10, nat_grad=False, optimize_natparams=True, 
              optimize_mu=False, debug_mode=False, lr_decay_factor=1.,
              max_grad_norm=None, init_file=None, automatic=False, normalize_grads=False,
              worse_init=False, test_name=None, run_name=None): 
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
    else:
        # begin new initialization routine
        batch_size, T, _ = y.shape
        state_dim, num_samples_prior = 16, 100
        x = torch.zeros(num_samples_prior, batch_size, T, state_dim, dtype=y.dtype).to(y.device)
        # draw samples
        for i in range(100):
            eps = torch.randn(*x.shape[1:], dtype=y.dtype).to('cuda')
            x[i] = model(y, eps)[1]

        # compute initialization
        loc_prior = torch.mean(x, 0)                             # (batch_size, T, D)    
        batched_cov = torch.vmap(torch.cov)                      # (batch_size * T, D, num_samples_prior) -> (batch_size * T, D, D)

        if not worse_init:
            x_tmp = torch.cat((x[..., :-1, :], x[..., 1:, :]), dim=-1) # (num_samples_prior, batch_size, T-1, 2D)
            x_tmp = x_tmp.permute((1, 2, 3, 0)).reshape((-1, 2*state_dim, num_samples_prior))
            cov_pair_prior = batched_cov(x_tmp).reshape((batch_size, T-1, 2*state_dim, 2*state_dim)) # (batch_size, T, D, D)    
            cov_diag_prior = torch.cat((cov_pair_prior[:, :, :state_dim, :state_dim],
                                        cov_pair_prior[:, -1, state_dim:, state_dim:].unsqueeze(-3)), dim=-3)
            cov_off_prior = cov_pair_prior[:, :, state_dim:, :state_dim]
            lambda_diag_prior, lambda_off_prior = block_trid_inv(cov_diag_prior, cov_off_prior)
        else:
            x_tmp = x.permute((1, 2, 3, 0)).reshape((-1, state_dim, num_samples_prior)).double()
            cov_diag_prior = batched_cov(x_tmp).reshape((batch_size, T, state_dim, state_dim)) # (batch_size, T, D, D)
            lambda_diag_prior = torch.linalg.inv(2*cov_diag_prior)
            lambda_off_prior = torch.zeros_like(lambda_diag_prior[:,1:])
            
        unc_chol_diag, unc_chol_off = q_x.nat_to_unc(lambda_diag_prior, lambda_off_prior)

        if not optimize_mu:
            batched_block_trid_matmul = torch.vmap(block_trid_matmul)
            eta_prior = batched_block_trid_matmul(lambda_diag_prior, lambda_off_prior, loc_prior) # (batch_size, T, D)
            q_x.info = eta_prior.detach().requires_grad_()
        else:
            q_x.mu = loc_prior.detach().requires_grad_()
            
        q_x.chol_diag = unc_chol_diag.detach().requires_grad_()
        q_x.chol_off = unc_chol_off.detach().requires_grad_()

    if automatic:
        loss, loss_hist, seq_losses, q_x_init, times = \
            infer_torch_optim(infer_lr, infer_iters, num_samples, q_x, model, None, y, y_idx=None,
                  dks=True, nat_grad=nat_grad, optimize_mu=optimize_mu, seed=None, train_mode=False,
                  print_every=print_every, debug_mode=debug_mode, lr_decay_factor=lr_decay_factor,
                  skip_encode=True, max_grad_norm=max_grad_norm, return_times = True)
    else:
        loss, loss_hist, seq_losses, q_x_init, times = \
            infer(infer_lr, infer_iters, num_samples, q_x, model, None, y, y_idx=None,
                  dks=True, nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=False, print_every=print_every, debug_mode=debug_mode, 
                  skip_encode=True, max_grad_norm=max_grad_norm, 
                  lr_decay_factor=lr_decay_factor, normalize_grads=normalize_grads, return_times = True)
    if loss is not None:
        print('Inference successful - final loss:', loss.item())
    else:
        loss_hist, nat_params, mean_params = loss_hist
        print('Inference failed - final loss before breaking:', loss_hist[-1])
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses,
           'times': times}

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
