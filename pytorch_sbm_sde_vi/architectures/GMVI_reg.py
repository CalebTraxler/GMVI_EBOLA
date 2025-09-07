import numpy as np
import torch
from torch.distributions import constraints
from torch.linalg import solve_triangular
from transform import LowerCholeskyTransform, SoftplusTransform
from architectures.ADVI import ADVI

class GaussMarkovRegParam(ADVI):
    
    def __init__(self, transform):
        self.arg_transforms = {
            'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        super().__init__(transform)
        self.dist = torch.distributions.Normal
        self.optimize_mu = True
        self.chol_diag_posdef = None
        self.bs, self.T, self.D = None, None, None


    def nat_to_unc(self, lambda_diag, lambda_off, neg_half=False):
        '''
        From the original code
        Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
        lambda_diag: (bs, T, D, D)
        lambda_off: (bs, T-1, D, D)
        neg_half: bool
        '''
        if neg_half:
            # Calculate Lambda from -0.5 Lambda (the natural parameter)
            lambda_diag = -2 * (lambda_diag.tril() + lambda_diag.tril(-1).mT)
            lambda_off = -2 * lambda_off
        # Calculate (constrained) chol_diag and chol_off
        # lambda_diag.shape == (batch_size, T, D, D)
        chol_diag = [torch.linalg.cholesky(lambda_diag[:, 0])]
        chol_off = []
        for t in range(1, self.T):
            chol_off_prev = solve_triangular(
                chol_diag[t-1].mT, lambda_off[:, t-1], left=False, upper=True
                ) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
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


    def mu_from_nat(self, chol_diag, chol_off, info):
        '''
        Takes in self.chol_diag, self.chol_off, self.info and returns mu
        solves for mu in Lambda.mu = self.info 
        Lambda = R.R_T where R is a block bi-diagonal matrix 
                       represented by self.chol_diag, self.chol_off
        self.chol_diag: (bs, T, D, D)
        self.chol_off: (bs, T-1, D, D)
        self.info: (bs, T, D)
        '''
        R_T_mu = self.forward_solve(chol_diag, chol_off, info).unsqueeze(0) # (bs, T, D)
        mu = self.backward_solve(
            chol_diag.transpose(2,3), chol_off.transpose(2,3), R_T_mu).squeeze(0) # (bs, T, D)
        return mu
    

    def forward_solve(self, L, A, y):
        '''Solves for x in R x = y
        where R is lower block bidiagonal with L as the diagonal and A as the off diagonal.
        L is itself a lower triangular and A is full
        L: (bs, T, D, D)
        A: (bs, T-1, D, D)
        y: (bs, T, D)
        x: (bs, T, D)
        '''
        #ensure lower triangular
        if not(torch.allclose(L, torch.tril(L))):
            print('L must be lower triangular') 
            L = torch.tril(L)
        x = torch.zeros_like(y)
        T = L.shape[1] #replace with self.T
        for t in range(T):
            if t == 0:
                x[:, t] = solve_triangular(
                    L[:, t], y[:, t].unsqueeze(-1), upper=False).squeeze(-1) # (bs, D)
            else:
                x[:, t] = solve_triangular(
                    L[:, t].clone(), 
                    y[:, t].clone().unsqueeze(-1) 
                    - torch.matmul(A[:, t - 1].clone(), x[:, t - 1].unsqueeze(-1).clone()), 
                    upper=False).squeeze(-1)
        return x
        
        
    def backward_solve(self, L_T, A_T, y):
        '''Solves for x in R_T x = y
        where R_T is upper block bidiagonal with L_T as the diagonal and A_T as the off diagonal.
        L_T is itself an upper triangular and A_T is full
        L_T: (bs, T, D, D)
        A_T: (bs, T-1, D, D)
        y: (num_sample, bs, T, D)
        x: (num_sample, bs, T, D)
        '''
        #ensure upper triangular
        if not(torch.allclose(L_T, torch.triu(L_T))):
            print('L_T must be upper triangular\n{L_T}') 
            L_T = torch.triu(L_T)
        num_samples, T = y.shape[0], y.shape[2] #replace with self.T and self.num_samples 
        L_T = L_T.unsqueeze(0).expand(num_samples,-1,-1,-1,-1)
        # Initialize x with the same shape as y
        x = torch.zeros_like(y)
        # Backward substitution to solve R_T x = y
        for t in range(T-1, -1, -1):
            if t == T-1:
                # L_T[T] x[T] = y[T]
                x[:, :, t] = solve_triangular(
                    L_T[:, :, t], y[:, :, t].unsqueeze(-1), upper=True
                    ).squeeze(-1) # (num_samples, bs, D)
            else:
                # L_T[t] x[t] = y[t] - A_T[t] x[t+1]
                y_Ax = y[:, :, t].clone().float() - torch.matmul(
                    A_T[:, t].clone().float().unsqueeze(0), 
                    x[:, :, t + 1].clone().float().unsqueeze(-1)).squeeze(-1) # (num_samples, bs, D)
                x[:, :, t] = solve_triangular(
                    L_T[:, :, t], y_Ax.unsqueeze(-1), upper=True).squeeze(-1)
        return x
    
    
    def rsample(self, num_samples, min_val=None, max_val=None):
        '''
        Samples x ~ Normal(mu, Cholesky(Sigma))
        Solves for x in
        .. math::
            R^T (x - \mu) = \epsilon
        self.chol_diag: (bs, T, D, D)
        self.chol_off: (bs, T-1, D, D)
        self.mu: (bs, T, D)
        num_samples: int
        min_val: float
        max_val: float
        '''
        # Sample base dist from standard_normal
        dist = self.dist(loc=0.0, scale=torch.ones(
            self.bs, self.T, self.D, device=self.device)) 
        base = dist.sample((num_samples, )).to(self.device) # (num_samples, batch_size, T, D)
        # solve for x in R^T (x - \mu) = \epsilon
        x_mu = self.backward_solve(self.chol_diag_posdef.transpose(2,3), self.chol_off.transpose(2,3), base)
        if self.optimize_mu:
            x = x_mu + self.mu # (num_samples, batch_size, T, D)
        else:    
            x = x_mu + self.mu_from_nat(self.chol_diag_posdef, self.chol_off, self.info)
        # Constrain samples and compute log_abs_det_jacobian
        samples, log_abs_det_jacobian = self.transform_log_abs_det_jacobian(x, min_val, max_val)
        return samples, log_abs_det_jacobian.sum((-1, -2))


    def get_entropy(self):
        '''
        This function calculates the entropy of the Gaussian Markov distribution:
        .. math::
            \text{Entropy} = \sum_{t=1}^{T} \frac{D}{2} (1 + \log (2\pi)) + \frac{1}{2} \log \det(\Sigma_t)
        Calculates the log determinant of \Sigma_t using:
        .. math::
            \sum_{t=1}^{T} \log \det(\Sigma_t) = - 2 \sum_{t=1}^{T} \log (\text{det}(L_t))
        where L_t is chol_diagonal (of precision) at time t, and is lower triangular.
        ''' 
        return (0.5 * self.D * self.T * (1 + torch.log(2*np.pi*torch.ones([]))) 
                - torch.log(torch.diagonal(self.chol_diag_posdef, dim1=2, dim2=3)).sum((1, 2)))


    def forward(self, num_samples, min_val=None, max_val=None):
        self.bs, self.T, self.D = self.chol_diag.shape[0:3]  # bs, T, D, D
        # make diagonal elements of chol_diag positive to get positive-definite chol_diag 
        # Also keeps only the lower triangular elements of chol_diag
        self.chol_diag_posdef = self.arg_transforms['chol_diag'](self.chol_diag)
        entropy = self.get_entropy() # bs
        # (num_samples, batch_size, T, D), (num_samples, batch_size)
        samples, log_abs_det_jacobian = self.rsample(
            num_samples=num_samples, min_val=min_val, max_val=max_val)
        out = self.info if not self.optimize_mu else self.mu
        return ((out, self.chol_diag, self.chol_off), 
                None, samples, samples, log_abs_det_jacobian, entropy)
#                 (self.mu, self.chol_diag, self.chol_off), samples, samples, log_abs_det_jacobian, entropy) # dissertation
    
    
    def backward(self, loss, nat_params, mean_params, nat_grad=False,
                 create_graph=False, retain_graph=False, scale=1.0):
        if self.optimize_mu:
            return(
                torch.autograd.grad(loss, (self.mu, self.chol_diag, self.chol_off), 
                                    create_graph=create_graph, retain_graph=retain_graph))
        else:
            return(
                torch.autograd.grad(loss, (self.info, self.chol_diag, self.chol_off), 
                                    create_graph=create_graph, retain_graph=retain_graph))
