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
        #samples = self.transform.inv(unconstrained_samples) # (batch_size, D)
        #log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, D)
        samples, log_abs_det_jacobian = self.transform_log_abs_det_jacobian(unconstrained_samples, min_val, max_val)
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
            mu_grad, e_x_sq_grad = torch.autograd.grad(loss, (mu, e_x_sq), create_graph=create_graph, retain_graph=retain_graph)
        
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
            info_grad, chol_lambda_grad = torch.autograd.grad(loss, (self.info, self.chol_lambda), create_graph=create_graph, retain_graph=retain_graph)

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
