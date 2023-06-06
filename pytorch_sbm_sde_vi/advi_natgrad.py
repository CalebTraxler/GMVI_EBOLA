import torch
from torch import distributions as D
from torch.distributions import constraints
from torch import nn
from torch.nn import functional as F
from torch.autograd import forward_ad as fwAD
import numpy as np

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

class UnivariateGaussMarkovKalman(ADVI):
    def __init__(self, init_info=0, init_precision_s=1, init_precision_r=1, transform=None): # theta, s, r
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T = init_info.shape[0]
        self.arg_constraints = {'precision_s': constraints.positive,
                                'precision_r': constraints.interval(-np.sqrt(0.5), np.sqrt(0.5))}

        # Initialize information (inv(covariance) * loc) parameters
        self.info = nn.Parameter(init_info) # (T, )

        # Initialize precision (inv(covariance)) parameters
        unconstrained_precision_s = D.transform_to(self.arg_constraints['precision_s']).inv(init_precision_s)
        self.unconstrained_precision_s = nn.Parameter(unconstrained_precision_s) # (T, )
        unconstrained_precision_r = D.transform_to(self.arg_constraints['precision_r']).inv(init_precision_r)
        self.unconstrained_precision_r = nn.Parameter(unconstrained_precision_r) # (T, )

    # Maps unconstrained s, r -> -0.5 * Lambda
    def unc_to_nat(self, unconstrained_s, unconstrained_r):
        # Transform s and r to their constrained values
        s = D.transform_to(self.arg_constraints['precision_s'])(unconstrained_s)
        r = D.transform_to(self.arg_constraints['precision_r'])(unconstrained_r)

        # Calculate Lambda from s and r
        lambda_diag = s**2
        lambda_off = r*s[:-1]*s[1:]

        # Calculate -0.5*Lambda (the natural parameter)
        neg_half_lambda_diag = -0.5 * lambda_diag
        neg_half_lambda_off = -0.5 * lambda_off

        return neg_half_lambda_diag, neg_half_lambda_off

    # Maps -0.5 Lambda -> unconstrained s, r
    def nat_to_unc(self, neg_half_lambda_diag, neg_half_lambda_off):
        # Calculate Lambda from -0.5 Lambda (the natural parameter)
        lambda_diag = -2 * neg_half_lambda_diag
        lambda_off = -2 * neg_half_lambda_off
        
        # Calculate (constrained) s and r
        s = torch.sqrt(lambda_diag)      # constrained to be positive
        r = lambda_off / (s[:-1]*s[1:])  # constrained to be within (-sqrt(0.5), sqrt(0.5))

        # Transform to unconstrained s and r
        unconstrained_s = D.transform_to(self.arg_constraints['precision_s']).inv(s)
        unconstrained_r = D.transform_to(self.arg_constraints['precision_r']).inv(r)

        return unconstrained_s, unconstrained_r

    def nat_params(self):
        lambda_diag, lambda_off = self.unc_to_nat(self.unconstrained_precision_s, self.unconstrained_precision_r)
        return self.info, lambda_diag, lambda_off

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
        e_x_pair = sigma_pair + mu[:-1]*mu[1:]
        assert torch.all(torch.isfinite(mu))
        assert torch.all(sigma > 0)
        assert torch.all(torch.isfinite(sigma_pair))

        # Straight-through trick to compute natural gradients
        #mu = mu.detach() + self.info - self.info.detach()
        #e_x_sq = e_x_sq.detach() - 0.5*lambda_diag  + (0.5*lambda_diag).detach()
        #e_x_pair = e_x_pair.detach() - 0.5*lambda_off  + (0.5*lambda_off).detach()
        mu.retain_grad()
        e_x_sq.retain_grad()
        e_x_pair.retain_grad()

        # Compute entropy
        entropy = big_H + 0.5 * self.T * (1 + torch.log(2*np.pi*torch.ones([])))

        # Return mean_params = (mu, e_x_sq, e_x_pair) of shape (T, ) each
        return (mu, e_x_sq, e_x_pair), entropy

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
        sigma = e_x_sq - mu**2
        sigma_pair = e_x_pair - mu[:-1]*mu[1:]

        dist = self.dist(loc=0.0, scale=torch.ones(self.T))
        base = dist.sample((batch_size, ))         # (batch_size, T)
        sample = torch.sqrt(sigma[-1]) * base[:, -1]   # (batch_size, )
        sample_list = [sample]                     # (T, )
        for t in range(self.T - 2, -1, -1):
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

    def forward(self, batch_size):
        nat_params = self.nat_params()              # (T, ), (T, ), (T, )
        mean_params, entropy = self.expectations(nat_params) # (T, ), (T, ), (T, )
        samples, log_abs_det_jacobian = self.rsample(mean_params, batch_size) # (batch_size, T), (batch_size, )
        #entropy = self.entropy(mean_params)         # scalar
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy

    # Must be called after loss.backward(), before optimizer.step()
    def update_nat_grad(self, nat_params, mean_params):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params
        mu, e_x_sq, e_x_pair = mean_params

        # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
        self.info.grad = mu.grad + self.info #(commented out bc entropy is computed as a fn of mu)
        
        # for the constrained parameter, run a forward mode step with ntou (the inverse of uton)
        with fwAD.dual_level():
            # remember to add neg_half_Lambda to the grad from the entropy term
            # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
            dual_lambda_diag = fwAD.make_dual(neg_half_lambda_diag, e_x_sq.grad + neg_half_lambda_diag)
            dual_lambda_off = fwAD.make_dual(neg_half_lambda_off, e_x_pair.grad + neg_half_lambda_off)
            dual_unconstrained_s, dual_unconstrained_r = self.nat_to_unc(dual_lambda_diag, dual_lambda_off)
            self.unconstrained_precision_s.grad = None #fwAD.unpack_dual(dual_unconstrained_s).tangent
            self.unconstrained_precision_r.grad = None #fwAD.unpack_dual(dual_unconstrained_r).tangent

class UnivariateGaussMarkovCholesky(ADVI):
    def __init__(self, init_info=0, init_chol_diag=1, init_chol_off=1, transform=None): # theta, s, r
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T = init_info.shape[0]
        self.arg_constraints = {'chol_diag': constraints.positive}

        # Initialize information (inv(covariance) * loc) parameters
        self.info = nn.Parameter(init_info) # (T, )

        # Initialize precision (inv(covariance)) parameters
        unconstrained_chol_diag = D.transform_to(self.arg_constraints['chol_diag']).inv(init_chol_diag)
        self.chol_diag = nn.Parameter(unconstrained_chol_diag) # (T, )
        self.chol_off = nn.Parameter(init_chol_off) # (T, )

    # Maps unconstrained Cholesky of Lambda -> -0.5 * Lambda
    def unc_to_nat(self, unconstrained_chol_diag, chol_off):
        # Transform diagonal entries to their constrained values
        chol_diag = D.transform_to(self.arg_constraints['chol_diag'])(unconstrained_chol_diag)
        #chol_diag = unc_chol_diag.tril(-1) + torch.nn.functional.softplus(unc_chol_diag.diagonal(dim1=-2, dim2=-1)).diag_embed()
        # Add eps to diag to ensure numerical stability
        #chol_diag += eps * torch.eye(state_dim)

        # Calculate Lambda
        #lambda_diag = torch.cat((chol_diag[0]**2, chol_diag[1:]**2 + chol_off**2))
        lambda_diag = chol_diag**2 + torch.cat((torch.zeros(1), chol_off))**2
        lambda_off = chol_diag[:-1] * chol_off

        # Calculate -0.5*Lambda (the natural parameter)
        neg_half_lambda_diag = -0.5 * lambda_diag
        neg_half_lambda_off = -0.5 * lambda_off

        return neg_half_lambda_diag, neg_half_lambda_off

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    def nat_to_unc(self, neg_half_lambda_diag, neg_half_lambda_off):
        # Calculate Lambda from -0.5 Lambda (the natural parameter)
        lambda_diag = -2 * neg_half_lambda_diag
        lambda_off = -2 * neg_half_lambda_off
        
        # Calculate (constrained) chol_diag and chol_off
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
        unconstrained_chol_diag = D.transform_to(self.arg_constraints['chol_diag']).inv(chol_diag)

        return unconstrained_chol_diag, chol_off

    def nat_params(self):
        lambda_diag, lambda_off = self.unc_to_nat(self.chol_diag, self.chol_off)
        return self.info, lambda_diag, lambda_off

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
        e_x.retain_grad() 
        e_x_sq.retain_grad()
        e_x_pair.retain_grad()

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

        dist = self.dist(loc=0.0, scale=torch.ones(self.T))
        base = dist.sample((batch_size, ))         # (batch_size, T)
        sample = torch.sqrt(sigma[-1]) * base[:, -1]   # (batch_size, )
        sample_list = [sample]                     # (T, )
        for t in range(self.T - 2, -1, -1):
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

    def forward(self, batch_size):
        nat_params = self.nat_params()              # (T, ), (T, ), (T, )
        mean_params, entropy = self.expectations(nat_params) # (T, ), (T, ), (T, )
        samples, log_abs_det_jacobian = self.rsample(mean_params, batch_size) # (batch_size, T), (batch_size, )
        #entropy = self.entropy(mean_params)         # scalar
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy

    # Must be called after loss.backward(), before optimizer.step()
    def update_nat_grad(self, nat_params, mean_params):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params
        mu, e_x_sq, e_x_pair = mean_params

        # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
        self.info.grad = mu.grad + eta #(commented out bc entropy is computed as a fn of mu)
        
        # for the constrained parameter, run a forward mode step with ntou (the inverse of uton)
        with fwAD.dual_level():
            # remember to add neg_half_Lambda to the grad from the entropy term
            # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
            dual_lambda_diag = fwAD.make_dual(neg_half_lambda_diag, e_x_sq.grad + neg_half_lambda_diag)
            dual_lambda_off = fwAD.make_dual(neg_half_lambda_off, e_x_pair.grad + neg_half_lambda_off)
            dual_chol_diag, dual_chol_off = self.nat_to_unc(dual_lambda_diag, dual_lambda_off)
            self.chol_diag.grad = fwAD.unpack_dual(dual_chol_diag).tangent
            self.chol_off.grad = fwAD.unpack_dual(dual_chol_off).tangent

class GaussMarkovCholesky(ADVI):
    def __init__(self, init_info=0, init_chol_diag=1, init_chol_off=1, transform=None): # theta, s, r
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal # or D.multivariate_normal.MultivariateNormal?
        self.T, self.state_dim = init_info.shape
        self.arg_constraints = {'chol_diag': constraints.lower_cholesky}
        # TODO: Validate args
        assert torch.all(constraints.lower_cholesky.check(init_chol_diag))

        # Initialize information (inv(covariance) * loc) parameters
        self.info = nn.Parameter(init_info) # (T, state_dim)

        # Initialize precision (inv(covariance)) parameters
        unconstrained_chol_diag = D.transform_to(self.arg_constraints['chol_diag']).inv(init_chol_diag)
        self.chol_diag = nn.Parameter(unconstrained_chol_diag) # (T, state_dim, state_dim)
        self.chol_off = nn.Parameter(init_chol_off) # (T - 1, state_dim, state_dim)
        #self.chol_diag = torch.tensor(unconstrained_chol_diag, requires_grad=True) # (T, )
        #self.chol_off = torch.tensor(init_chol_off, requires_grad=True) # (T, )

        ### DEBUG ###
        self.eta = None
        self.neg_half_lambda_diag = None
        self.neg_half_lambda_off = None
        self.mu_grad = None
        self.e_x_sq_grad = None
        self.e_x_pair_grad = None

    # Maps unconstrained Cholesky of Lambda -> -0.5 * Lambda
    def unc_to_nat(self, unconstrained_chol_diag, chol_off):
        # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
        chol_diag = D.transform_to(self.arg_constraints['chol_diag'])(unconstrained_chol_diag)

        # Calculate Lambda
        tmp = torch.cat((torch.zeros((1, self.state_dim, self.state_dim)), torch.matmul(chol_off, chol_off.mT)), dim=0)
        lambda_diag = torch.matmul(chol_diag, chol_diag.mT) + tmp # (T, state_dim, state_dim)
        lambda_off = torch.matmul(chol_off, chol_diag[:-1].mT) # (T-1, state_dim, state_dim)

        # Calculate -0.5*Lambda (the natural parameter)
        neg_half_lambda_diag = -0.5 * lambda_diag.tril()
        neg_half_lambda_off = -0.5 * lambda_off

        return neg_half_lambda_diag, neg_half_lambda_off

    # Maps unconstrained Cholesky of Lambda -> -0.5 * Lambda
    #def unc_to_nat(self, unconstrained_chol_diag, chol_off):
    #    # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
    #    #chol_diag = D.transform_to(self.arg_constraints['chol_diag'])(unconstrained_chol_diag)
    #    # unconstrained_chol_diag is (T, # of tril entries)
    #    row, col = torch.tril_indices(self.state_dim, self.state_dim)
    #    chol_diag = torch.zeros(self.T, self.state_dim, self.state_dim)
    #    chol_diag[:, row, col] = unconstrained_chol_diag
    #    chol_diag = chol_diag.tril(-1) + self.softplus(chol_diag.diagonal(dim1=-2, dim2=-1)).diag_embed()
#
    #    # Calculate Lambda
    #    tmp = torch.cat((torch.zeros((1, self.state_dim, self.state_dim)), torch.matmul(chol_off, chol_off.mT)), dim=0)
    #    lambda_diag = torch.matmul(chol_diag, chol_diag.mT) + tmp # (T, state_dim, state_dim)
    #    lambda_off = torch.matmul(chol_off, chol_diag[:-1].mT) # (T-1, state_dim, state_dim)
#
    #    # Calculate -0.5*Lambda (the natural parameter)
    #    neg_half_lambda_diag = -0.5 * lambda_diag
    #    neg_half_lambda_off = -0.5 * lambda_off
#
    #    return neg_half_lambda_diag, neg_half_lambda_off

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    def nat_to_unc(self, neg_half_lambda_diag, neg_half_lambda_off):
        # Calculate Lambda from -0.5 Lambda (the natural parameter)
        lambda_diag = -2 * (neg_half_lambda_diag + neg_half_lambda_diag.tril(-1).mT)
        lambda_off = -2 * neg_half_lambda_off
        
        # Calculate (constrained) chol_diag and chol_off
        chol_diag = [torch.linalg.cholesky(lambda_diag[0])]
        chol_off = []
        for t in range(1, self.T):
            chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].T, lambda_off[t-1], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
            chol_diag_sq = lambda_diag[t] - chol_off_prev @ chol_off_prev.T
            chol_diag_t = torch.linalg.cholesky((chol_diag_sq + chol_diag_sq.T)/2.0)
            chol_off.append(chol_off_prev)
            chol_diag.append(chol_diag_t)
        chol_diag = torch.stack(chol_diag) # (T, state_dim, state_dim)
        chol_off = torch.stack(chol_off)   # (T - 1, state_dim, state_dim)
        assert torch.all(constraints.lower_cholesky.check(chol_diag))
        
        # Transform to unconstrained diagonal entries
        unconstrained_chol_diag = D.transform_to(self.arg_constraints['chol_diag']).inv(chol_diag)

        return unconstrained_chol_diag, chol_off

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    #def nat_to_unc(self, neg_half_lambda_diag, neg_half_lambda_off):
    #    # Calculate Lambda from -0.5 Lambda (the natural parameter)
    #    lambda_diag = -2 * neg_half_lambda_diag
    #    lambda_off = -2 * neg_half_lambda_off
    #    
    #    # Calculate (constrained) chol_diag and chol_off
    #    chol_diag = [torch.linalg.cholesky(lambda_diag[0])]
    #    chol_off = []
    #    for t in range(1, self.T):
    #        chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].T, lambda_off[t-1], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
    #        chol_diag_sq = lambda_diag[t] - chol_off_prev @ chol_off_prev.T
    #        chol_diag_t = torch.linalg.cholesky((chol_diag_sq + chol_diag_sq.T)/2.0)
    #        chol_off.append(chol_off_prev)
    #        chol_diag.append(chol_diag_t)
    #    chol_diag = torch.stack(chol_diag) # (T, state_dim, state_dim)
    #    chol_off = torch.stack(chol_off)   # (T - 1, state_dim, state_dim)
    #    assert torch.all(constraints.lower_cholesky.check(chol_diag))
    #    
    #    # Transform to unconstrained diagonal entries
    #    #unconstrained_chol_diag = D.transform_to(self.arg_constraints['chol_diag']).inv(chol_diag)
    #    unconstrained_chol_diag = chol_diag.tril(-1) + self.softplus_inv(chol_diag.diagonal(dim1=-2, dim2=-1)).diag_embed()
    #    row, col = torch.tril_indices(self.state_dim, self.state_dim)
    #    unconstrained_chol_diag = unconstrained_chol_diag[:, row, col]
#
    #    return unconstrained_chol_diag, chol_off

    def softplus(self, x, threshold=20):
        #lt20 = torch.log(torch.expm1(x)) * (x <= 20)
        #gt20 = x * (x > 20)
        y = torch.log(torch.expm1(x))
        y[x > threshold] = x[x > threshold]
        return y #torch.log(torch.expm1(x)) #torch.log(torch.exp(x) - 1)

    def softplus_inv(self, y, threshold=20): # softplus: y is unconstrained -> x is constrained
        # reverts to identity if input > 20
        return F.softplus(y, threshold=threshold) #torch.log1p(torch.exp(y)) #torch.log(1 + torch.exp(y))

    def nat_params(self):
        lambda_diag, lambda_off = self.unc_to_nat(self.chol_diag, self.chol_off)
        return self.info, lambda_diag, lambda_off # (T, state_dim), (T, state_dim, state_dim), (T - 1, state_dim, state_dim)

    def expectations(self, nat_params):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params # eta.shape == (T, state_dim)
        lambda_diag = -2 * (neg_half_lambda_diag + neg_half_lambda_diag.tril(-1).mT) # (T, state_dim, state_dim)
        lambda_off = -2 * neg_half_lambda_off # (T - 1, state_dim, state_dim)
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
        mu = sigma @ little_m # (state_dim, )
        sigma_list = [sigma]
        mu_list = [mu]
        sigma_pair_list = []
        for t in range(self.T - 2, -1, -1):
            big_C = big_M - big_F_list[t+1] + lambda_diag[t+1]
            tmp = torch.linalg.solve(big_C, lambda_off[t].T, left=False) # lambda_off[t].T @ torch.linalg.inv(big_C)
            big_M = big_F_list[t] - tmp @ lambda_off[t]
            little_m = little_f_list[t] - tmp @ (little_m - little_f_list[t+1] + eta[t+1])
            sigma = torch.linalg.inv(big_M)
            mu = sigma @ little_m
            sigma_pair = -sigma @ tmp # upper off diagonal covariance submatrix
            mu_list.append(mu)
            sigma_list.append(sigma)
            sigma_pair_list.append(sigma_pair)

        # Compute expected statistics
        mu = torch.stack(mu_list[::-1])
        sigma = torch.stack(sigma_list[::-1])
        sigma_pair = torch.stack(sigma_pair_list[::-1])
        e_x_sq = sigma + torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(1)) # mu @ mu.T
        e_x_sq = e_x_sq.tril() + e_x_sq.triu(1).mT
        e_x_pair = (sigma_pair + torch.matmul(mu[:-1].unsqueeze(-1), mu[1:].unsqueeze(1))).mT * 2 # mu[:-1] @ mu[1:].T
        e_x = mu + 0

        # Check constraints
        ###DEBUG###print(sigma)
        try:
            assert torch.all(torch.isfinite(mu))
            assert torch.all(constraints.positive_definite.check(sigma))
            assert torch.all(torch.isfinite(sigma_pair))
        except:
            print(sigma)

        # Straight-through trick to compute natural gradients
        #mu = mu.detach() + self.info - self.info.detach()
        #e_x_sq = e_x_sq.detach() - 0.5*lambda_diag  + (0.5*lambda_diag).detach()
        #e_x_pair = e_x_pair.detach() - 0.5*lambda_off  + (0.5*lambda_off).detach()
        e_x.retain_grad() 
        e_x_sq.retain_grad()
        e_x_pair.retain_grad()

        # Compute entropy
        entropy = big_H + 0.5 * self.state_dim * self.T * (1 + torch.log(2*np.pi*torch.ones([])))

        # Return mean_params = (mu, e_x_sq, e_x_pair) and entropy
        return (e_x, e_x_sq, e_x_pair), entropy

    def entropy(self, mean_params):
        raise NotImplementedError

    def rsample(self, mean_params, batch_size):
        mu, e_x_sq, e_x_pair = mean_params # mu.shape == (T, state_dim)
        e_x_sq = e_x_sq.diagonal(dim1=-2, dim2=-1).diag_embed() + (e_x_sq.tril(-1) + e_x_sq.tril(-1).mT) / 2
        e_x_pair = e_x_pair.mT / 2
        sigma = e_x_sq - torch.matmul(mu.unsqueeze(-1), mu.unsqueeze(1)) # (T, state_dim, state_dim)
        sigma_pair = e_x_pair - torch.matmul(mu[:-1].unsqueeze(-1), mu[1:].unsqueeze(1)) # (T, state_dim, state_dim)

        dist = self.dist(loc=0.0, scale=torch.ones(self.T, self.state_dim)) # _standard_normal
        base = dist.sample((batch_size, ))         # (batch_size, T, state_dim)
        sample = base[:, -1] @ torch.linalg.cholesky(sigma[-1]).T   # (batch_size, state_dim)
        sample_list = [sample]                     # (T, )
        for t in range(self.T - 2, -1, -1):
            tmp = torch.linalg.solve(sigma[t+1], sigma_pair[t], left=False) # sigma_pair[t] @ torch.linalg.inv(sigma[t+1])
            sample = sample @ tmp.T + \
                base[:, t] @ torch.linalg.cholesky(sigma[t] - tmp @ sigma_pair[t].T).T
            sample_list.append(sample)

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=1) + mu # (batch_size, T, state_dim)

        # Constrain samples and compute log_abs_det_jacobian
        samples = self.transform.inv(unconstrained_samples) # (batch_size, T, state_dim)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, T, state_dim)

        # Return (samples, log_abs_det_jacobian) of shape (batch_size, T, state_dim), (batch_size, )
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1)

    def forward(self, batch_size):
        nat_params = self.nat_params()              # (T, state_dim), (T, state_dim, state_dim), (T - 1, state_dim, state_dim)
        mean_params, entropy = self.expectations(nat_params) # ((T, state_dim), (T, state_dim, state_dim), (T - 1, state_dim, state_dim)), scalar
        samples, log_abs_det_jacobian = self.rsample(mean_params, batch_size) # (batch_size, T, state_dim), (batch_size, )
        return nat_params, mean_params, samples, log_abs_det_jacobian, entropy
        #return nat_params, mean_params, None, None, entropy

    # Must be called after loss.backward(), before optimizer.step()
    def update_nat_grad(self, nat_params, mean_params):
        eta, neg_half_lambda_diag, neg_half_lambda_off = nat_params
        mu, e_x_sq, e_x_pair = mean_params

        # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
        self.info.grad = mu.grad + eta #(commented out bc entropy is computed as a fn of mu)
        
        # for the constrained parameter, run a forward mode step with ntou (the inverse of uton)
        with fwAD.dual_level():
            # remember to add neg_half_Lambda to the grad from the entropy term
            # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
            dual_lambda_diag = fwAD.make_dual(neg_half_lambda_diag, e_x_sq.grad + neg_half_lambda_diag)
            dual_lambda_off = fwAD.make_dual(neg_half_lambda_off, e_x_pair.grad + neg_half_lambda_off)
            dual_chol_diag, dual_chol_off = self.nat_to_unc(dual_lambda_diag, dual_lambda_off)
            self.chol_diag.grad = fwAD.unpack_dual(dual_chol_diag).tangent
            self.chol_off.grad = fwAD.unpack_dual(dual_chol_off).tangent

        self.eta = eta
        self.neg_half_lambda_diag = neg_half_lambda_diag
        self.neg_half_lambda_off = neg_half_lambda_off
        self.mu_grad = mu.grad
        self.e_x_sq_grad = e_x_sq.grad
        self.e_x_pair_grad = e_x_pair.grad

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
        try:
            assert torch.all(torch.isfinite(mu))
            assert torch.all(constraints.positive_definite.check(sigma))
        except:
            print('sigma', torch.all(constraints.positive_definite.check(sigma)), sigma)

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

    # Must be called after loss.backward(), before optimizer.step()
    def update_nat_grad(self, nat_params, mean_params):
        eta, neg_half_lambda = nat_params
        mu, e_x_sq = mean_params

        # manually set eta.grad to mu.grad, plus eta (which is the nat grad of the neg entropy)
        self.info.grad = mu.grad + eta
        
        # for the constrained parameter, run a forward mode step with nat_to_unc (the inverse of unc_to_nat)
        with fwAD.dual_level():
            # remember to add neg_half_Lambda to the grad from the entropy term
            # dtheta/deta, eta (consrained -0.5 Lambda) -> theta (unconstrained s, r)
            dual_lambda = fwAD.make_dual(neg_half_lambda, e_x_sq.grad + neg_half_lambda)
            dual_chol_lambda = self.nat_to_unc(dual_lambda)
            assert fwAD.unpack_dual(dual_chol_lambda).tangent is not None
            self.chol_lambda.grad = fwAD.unpack_dual(dual_chol_lambda).tangent

class Transform(nn.Module): # constrained -> unconstrained
    def __init__(self):
        super().__init__()

class IdentityTransform(Transform):
    def forward(self, x):
        return x

    def log_abs_det_jacobian(self, x):
        return torch.zeros_like(x)

    def inv(self, y):
        return y

class SoftplusInvTransform(Transform):
    def forward(self, x, threshold=20):
        #lt20 = torch.log(torch.expm1(x)) * (x <= 20)
        #gt20 = x * (x > 20)
        y = torch.log(torch.expm1(x))
        y[x > threshold] = x[x > threshold]
        return y #torch.log(torch.expm1(x)) #torch.log(torch.exp(x) - 1)

    def log_abs_det_jacobian(self, x):
        # if input > 20, return zero
        # assert torch.expm1(-x)[x > 20] is all -1
        #finfo = torch.finfo(x.dtype)
        #a = LowerBound.apply(-torch.expm1(-x), finfo.tiny)
        return -torch.log(-torch.expm1(-x)) # * (x <= 20), x - torch.log(torch.exp(x) - 1)

    def inv(self, y, threshold=20): # softplus: y is unconstrained -> x is constrained
        # reverts to identity if input > 20
        return F.softplus(y, threshold=threshold) + 1e-4 #torch.log1p(torch.exp(y)) #torch.log(1 + torch.exp(y))

class LogitTransform(Transform):
    def __init__(self, lower=0, upper=1):
        super().__init__()
        self.upper = upper
        self.lower = lower

    def forward(self, x):
        rescaled_x = 1.0 * (x - self.lower) / (self.upper - self.lower)
        return torch.log(rescaled_x) - torch.log1p(-rescaled_x)

    def log_abs_det_jacobian(self, x): # x is constrained
        #finfo = torch.finfo(x.dtype)
        #a = LowerBound.apply(x - self.lower, finfo.tiny)
        #b = LowerBound.apply(self.upper - x, finfo.tiny) 
        return torch.log(self.upper - self.lower) - torch.log(x - self.lower) - torch.log(self.upper - x)

    def inv(self, y): # y is unconstrained -> x is constrained
        x = torch.sigmoid(y) #1/(1+torch.exp(-y))
        x = (self.upper-self.lower)*x + self.lower

        finfo = torch.finfo(x.dtype)
        #x = LowerBound.apply(x, self.lower + finfo.tiny)
        #x = -LowerBound.apply(-x, -self.upper + finfo.tiny)
        x = x.clamp(min=self.lower + finfo.tiny, max=self.upper - finfo.eps)
        return x
