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
import sys

class GaussMarkovNatParam(ADVI):
    
    def __init__(self, transform):
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        self.optimize_constrained=False
        super().__init__(transform)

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
        for t in range(1, lambda_diag.shape[-3]):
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

    def nat_params(self):
        if hasattr(self, 'optimize_constrained') and self.optimize_constrained:
            return self.info, self.chol_diag, self.chol_off
        lambda_diag, lambda_off = self.unc_to_nat(self.chol_diag, self.chol_off, neg_half=True)
        return self.info, lambda_diag, lambda_off # (batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)

    def expectations(self, nat_params):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params                         # eta.shape == (batch_size, T, D)
        print('[DEBUG] self.T:', self.T)
        print('[DEBUG] eta.shape:', eta.shape)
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
            print('[DEBUG] t:', t)
            if t >= eta.shape[1]:
                print(f'[WARNING] t={t} is out of bounds for eta.shape[1]={eta.shape[1]}. Breaking loop.')
                break
            big_H -= 0.5 * torch.log(torch.linalg.det(big_F))
            # Ensure t-1 does not exceed lambda_off's second dimension (T-1)
            lambda_off_idx = min(t-1, lambda_off.shape[1]-1)
            tmp = torch.linalg.solve(big_F, lambda_off[:, lambda_off_idx], left=False) # lambda_off[t-1] @ torch.linalg.inv(big_F)
            little_f = eta[:, t] - torch.matmul(tmp, little_f.unsqueeze(-1)).squeeze(-1)
            big_F = lambda_diag[:, t] - torch.matmul(tmp, lambda_off[:, lambda_off_idx].mT)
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
            lambda_off_idx = min(t, lambda_off.shape[1]-1)
            big_C = big_M - big_F_list[t+1] + lambda_diag[:, t+1]
            tmp_left = torch.linalg.solve(big_C, lambda_off[:, lambda_off_idx].mT, left=False) # lambda_off[t].T @ torch.linalg.inv(big_C)
            big_M = big_F_list[t] - torch.matmul(tmp_left, lambda_off[:, lambda_off_idx])
            tmp_right = (little_m - little_f_list[t+1] + eta[:, t+1]).unsqueeze(-1)
            little_m = little_f_list[t] - torch.matmul(tmp_left, tmp_right).squeeze(-1)
            try:
                sigma = torch.linalg.inv(big_M)
            except:
                eigvals = torch.linalg.eigh(big_M)[0]
                print(eigvals.shape)
                inds = torch.where(eigvals.min(-1)[0] <= 0)[0]
                print('expectations: Sigma not PD, problem sequences:', inds, torch.allclose(sigma, sigma.mT))
                print(eigvals.min(-1)[0])
                raise ValueError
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
        
        e_x_sq = sigma + torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(-2)) # mu @ mu.T
        e_x_sq = e_x_sq.tril() + e_x_sq.triu(1).mT
        e_x_pair = (sigma_pair + torch.matmul(mu[:, :-1].unsqueeze(-1), mu[:, 1:].unsqueeze(-2))).mT * 2 # mu[:-1] @ mu[1:].T
        e_x = mu + 0

        # Check constraints
        if not torch.all(torch.isfinite(mu)):
            print('expectations: Mu not finite: ', mu[~torch.isfinite(mu)])
            raise ValueError
        if not torch.all(torch.isfinite(sigma_pair)):
            print('expectations: Sigma off diagonal not finite: ', sigma_pair[~torch.isfinite(sigma_pair)])
            raise ValueError
        if not torch.all(constraints.positive_definite.check(sigma)):
            eigvals = torch.linalg.eigh(sigma)[0]
            inds = torch.where(eigvals.min(-1)[0].min(-1)[0] <= 0)[0]
            print('expectations: Sigma not PD, problem sequences:', inds, torch.allclose(sigma, sigma.mT))
            print(eigvals.min(-1)[0].min(-1)[0])
            raise ValueError

        # Straight-through trick to compute natural gradients
        if e_x.requires_grad:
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

        test1 = torch.isclose(sigma, sigma1, atol=1e-4)
        test2 = torch.isclose(sigma_pair, sigma_pair1, atol=1e-4)
        if not test1.all():
            print('Mean params unpacked in rsample != mean params in expectation. Usually due to diverging mu')
            mask = ~test1.all(-1).all(-1).all(-1)
            err = (sigma - sigma1).abs().max(-1)[0].max(-1)[0].max(-1)[0]
            print('sigma', torch.where(mask)[0], err)
            print('Is original cov matrix symmetric?', torch.allclose(sigma1, sigma1.mT))
        if not test2.all():
            print('Mean params unpacked in rsample != mean params in expectation. Usually due to diverging mu')
            mask = ~test2.all(-1).all(-1).all(-1)
            err = (sigma_pair - sigma_pair1).abs().max(-1)[0].max(-1)[0].max(-1)[0]
            print('sigma pair', torch.where(mask)[0], err)
        if (not test1.all()) or (not test2.all()):
            raise ValueError

        if not torch.all(torch.isfinite(mu)):
            print('rsample mu not finite: ', mu[~torch.isfinite(mu)])
            raise ValueError
        if not torch.all(torch.isfinite(sigma_pair)):
            print('rsample sigma off diagonal not finite: ', sigma_pair[~torch.isfinite(sigma_pair)])
            raise ValueError
        if not torch.all(constraints.positive_definite.check(sigma)):
            eigvals = torch.linalg.eigh(sigma)[0]
            print('rsample sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(sigma, sigma.mT))
            raise ValueError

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
        unconstrained_marginal_samples = (cholesky(sigma) @ base.unsqueeze(-1)).squeeze(-1) + mu # (num_samples, batch_size, T, D)
        #print(unconstrained_samples[:, 22, [145, 146, 147]])

        # Constrain samples and compute log_abs_det_jacobian
        #samples = self.transform.inv(unconstrained_samples) # (num_samples, batch_size, T, D)
        #log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (num_samples, batch_size, T, D)
        samples, log_abs_det_jacobian = self.transform_log_abs_det_jacobian(unconstrained_samples, min_val, max_val)
        marginal_samples, _ = self.transform_log_abs_det_jacobian(unconstrained_marginal_samples, min_val, max_val)
        #print(log_abs_det_jacobian.sum((-1, -2)).mean(0)) # torch.Size([50, 2, 151, 2])

        #mask = ~torch.isclose(log_abs_det_jacobian, log_abs_det_jacobian1)
        #print(log_abs_det_jacobian[mask], log_abs_det_jacobian1[mask])
        #print(samples[mask], samples1[mask])

        # Return (samples, log_abs_det_jacobian) of shape (num_samples, batch_size, T, state_dim), (num_samples, batch_size)
        return marginal_samples, samples, log_abs_det_jacobian.sum((-1, -2))

    def forward(self, batch_size, min_val=None, max_val=None):
        nat_params = self.nat_params()                       # (batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)
        if hasattr(self, 'lambda_diag_skip'):
            nat_params = (nat_params[0], self.lambda_diag_skip, self.lambda_off_skip)

        mean_params, mean_params1, entropy = self.expectations(nat_params) # ((batch_size, T, D), (batch_size, T, D, D), (batch_size, T - 1, D, D)), (batch_size, )
        marginal_samples, samples, log_abs_det_jacobian = self.rsample((mean_params, mean_params1), batch_size, min_val=min_val, max_val=max_val) # (num_samples, batch_size, T, D), (num_samples, batch_size)
        if samples is None:
            mean_params = log_abs_det_jacobian
        return nat_params, mean_params, marginal_samples, samples, log_abs_det_jacobian, entropy

    def backward(self, loss, nat_params, mean_params, nat_grad=False, create_graph=False, retain_graph=False, scale=1.0):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params
        mu, e_x_sq, e_x_pair = mean_params

        if nat_grad:
            g = torch.autograd.grad(loss, (mu, e_x_sq, e_x_pair), create_graph=create_graph, retain_graph=retain_graph)
            mu_grad, e_x_sq_grad, e_x_pair_grad = g

            # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
            info_grad = mu_grad + scale * eta #(commented out bc entropy is computed as a fn of mu)

            if hasattr(self, 'optimize_constrained') and self.optimize_constrained:
                chol_diag_grad = e_x_sq_grad + scale * neg_half_lambda_diag
                chol_off_grad = e_x_pair_grad + scale * neg_half_lambda_off
            else:
                # for the constrained parameter, run a forward mode step with ntou (the inverse of uton)
                with fwAD.dual_level():
                    # remember to add neg_half_Lambda to the grad from the entropy term
                    # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
                    dual_lambda_diag = fwAD.make_dual(neg_half_lambda_diag, e_x_sq_grad + scale * neg_half_lambda_diag)
                    dual_lambda_off = fwAD.make_dual(neg_half_lambda_off, e_x_pair_grad + scale * neg_half_lambda_off)
                    dual_chol_diag, dual_chol_off = self.nat_to_unc(dual_lambda_diag, dual_lambda_off, neg_half=True)
                    chol_diag_grad = fwAD.unpack_dual(dual_chol_diag).tangent
                    chol_off_grad = fwAD.unpack_dual(dual_chol_off).tangent
                    

            if not create_graph:
                info_grad = info_grad.detach()
                chol_off_grad = chol_off_grad.detach()
                chol_diag_grad = chol_diag_grad.detach()
        else:
            g = torch.autograd.grad(loss, (self.info, self.chol_diag, self.chol_off), create_graph=create_graph, retain_graph=retain_graph)
            info_grad, chol_diag_grad, chol_off_grad = g
            #print(info_grad.mean((0, 1)))

        return info_grad, chol_diag_grad, chol_off_grad

    def step(self, lr, g):
        info_grad, chol_diag_grad, chol_off_grad = g
        self.info = self.info - lr * info_grad
        self.chol_diag = self.chol_diag - lr * chol_diag_grad
        self.chol_off = self.chol_off - lr * chol_off_grad
