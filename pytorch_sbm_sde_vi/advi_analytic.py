import torch
from torch import distributions as D
from torch.distributions import constraints
from torch import nn
from torch.nn import functional as F
from torch.autograd import Function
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

class MeanField(ADVI):
    def __init__(self, init_loc=0, init_scale=1, transform=None):
        # Initialize base dist
        super().__init__(transform)
        self.dist = D.normal.Normal

        # Initialize variational loc parameters
        self.loc = nn.Parameter(init_loc)

        # Initialize variational scale parameters
        unconstrained_scale = D.transform_to(self.dist.arg_constraints['scale']).inv(init_scale)
        self.unconstrained_scale = nn.Parameter(unconstrained_scale)

    def get_dist(self):
        # Transform scale to its constrained values
        scale = D.transform_to(self.dist.arg_constraints['scale'])(self.unconstrained_scale)
        #print('scale', scale)
        
        # Instantiate distribution object using current parameters
        return self.dist(loc=self.loc, scale=scale)

class FullRank(ADVI):
    def __init__(self, init_loc=0, init_scale_tril=1, transform=None):
        # Initialize base dist
        super().__init__(transform)
        self.dist = D.multivariate_normal.MultivariateNormal

        # Initialize variational loc parameters
        self.loc = nn.Parameter(init_loc)

        # Initialize variational scale_tril parameters
        unconstrained_scale_tril = D.transform_to(self.dist.arg_constraints['scale_tril']).inv(init_scale_tril)
        self.unconstrained_scale_tril = nn.Parameter(unconstrained_scale_tril)

    def get_dist(self):
        # Transform scale_tril to its constrained values
        scale_tril = D.transform_to(self.dist.arg_constraints['scale_tril'])(self.unconstrained_scale_tril)
        #print('scale_tril', scale_tril)
        
        # Instantiate distribution object using current parameters
        return self.dist(loc=self.loc, scale_tril=scale_tril)

class UnivariateGaussMarkovFwdBwd(ADVI):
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

    def forward(self, batch_size):
        # Transform s and r to their constrained values
        s = D.transform_to(self.arg_constraints['precision_s'])(self.unconstrained_precision_s)
        r = D.transform_to(self.arg_constraints['precision_r'])(self.unconstrained_precision_r)

        # Forward pass (t = 0, ..., T - 1)
        nu = s[0]
        rho = self.info[0] / nu
        #print(self.info[0], nu, self.info[0] / nu)
        nu_list = [nu]     # (T, )
        rho_list = [rho]   # (T, )
        omega_list = []    # (T - 1, )
        for t in range(1, self.T):
            omega = (r[t-1]*s[t-1]*s[t]) / nu
            nu = torch.sqrt(s[t]**2 - omega**2)
            rho = (self.info[t] - omega * rho) / nu
            omega_list.append(omega)
            nu_list.append(nu)
            rho_list.append(rho)
        #print(torch.stack(nu_list))
        #print(torch.stack(omega_list))
        #print(torch.stack(rho_list))

        # Backward pass (t = T - 1, ..., 0)
        mu = rho / nu
        scale = 1.0 / torch.stack(nu_list)
        assert torch.all(torch.isfinite(scale)) and torch.all(scale > 0)
        #print(s[1:]**2 - torch.stack(omega_list)**2)
        #print(scale)
        dist = self.dist(loc=0.0, scale=scale)
        base = dist.rsample((batch_size, )) # (batch_size, T)
        sample = base[:, -1]                # (batch_size, )
        mu_list = [mu]                      # (T, )
        sample_list = [sample]              # (T, )
        for t in range(self.T - 2, -1, -1):
            mu = (rho_list[t] - omega_list[t] * mu) / nu_list[t] #* scale[t]
            sample = base[:, t] - (sample * omega_list[t]) / nu_list[t] #* scale[t]
            mu_list.append(mu)
            sample_list.append(sample) # (batch_size, )
        #print(torch.stack(mu_list[::-1]))

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=-1) + torch.stack(mu_list[::-1]) # (batch_size, T)

        # Constrain samples, compute log_abs_det_jacobian and entropy
        samples = self.transform.inv(unconstrained_samples) # (batch_size, T)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, T)
        entropy = dist.entropy() # (T, )
        #print((0.5 + 0.5 * np.log(2*np.pi) - torch.log(scale)).sum())

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, T), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.sum(-1), entropy.sum()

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

    def forward(self, batch_size):
        # Transform s and r to their constrained values
        s = D.transform_to(self.arg_constraints['precision_s'])(self.unconstrained_precision_s)
        r = D.transform_to(self.arg_constraints['precision_r'])(self.unconstrained_precision_r)
        lambda_diag = s**2
        lambda_off = r*s[:-1]*s[1:]

        # Forward pass (t = 0, ..., T - 1)
        big_F = lambda_diag[0] # F_0 = lambda_{00}
        little_f = self.info[0] # f_0
        big_H = 0
        big_F_list = [big_F]
        little_f_list = [little_f]
        for t in range(1, self.T):
            big_H -= 0.5 * torch.log(torch.abs(big_F))
            little_f = self.info[t] - lambda_off[t-1] * 1/big_F * little_f # f_t
            big_F = lambda_diag[t] - lambda_off[t-1]**2 * 1/big_F # F_t
            little_f_list.append(little_f)
            big_F_list.append(big_F)
        big_H -= 0.5 * torch.log(torch.abs(big_F))

        # Backward pass (t = T - 1, ..., 0)
        big_M = big_F
        little_m = little_f
        sigma = 1/big_M
        mu = sigma * little_m
        dist = self.dist(loc=0.0, scale=torch.ones(self.T))
        base = dist.sample((batch_size, ))         # (batch_size, T)
        sample = torch.sqrt(sigma) * base[:, -1]   # (batch_size, )

        sigma_list = [sigma]
        mu_list = [mu]
        sigma_pair_list = []
        sample_list = [sample]                     # (T, )
        for t in range(self.T - 2, -1, -1):
            big_C = big_M - big_F_list[t+1] + lambda_diag[t+1]
            big_M = big_F_list[t] - lambda_off[t]**2 * 1/big_C
            little_m = little_f_list[t] - lambda_off[t] * 1/big_C * (little_m - little_f_list[t+1] + self.info[t+1])
            sigma = 1/big_M
            mu = sigma * little_m
            sigma_pair = -sigma * lambda_off[t] * 1/big_C
            sample = sigma_pair / sigma_list[-1] * sample + torch.sqrt(sigma - sigma_pair**2/sigma_list[-1]) * base[:, t]
            mu_list.append(mu)
            sigma_list.append(sigma)
            sigma_pair_list.append(sigma_pair)
            sample_list.append(sample)

        mu = torch.stack(mu_list[::-1])
        sigma = torch.stack(sigma_list[::-1])
        sigma_pair = torch.stack(sigma_pair_list[::-1])
        e_x_pair = sigma_pair + mu[:-1]*mu[1:]
        e_x_sq = sigma + mu**2
        assert torch.all(torch.isfinite(mu))
        assert torch.all(sigma > 0)
        assert torch.all(torch.isfinite(sigma_pair))

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=-1) + mu # (batch_size, T)

        # Compute entropy
        entropy = big_H + 0.5 * self.T * (1 + torch.log(2*np.pi*torch.ones([])))

        # Constrain samples and compute log_abs_det_jacobian
        samples = self.transform.inv(unconstrained_samples) # (batch_size, T)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, T)

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, T), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.sum(-1), entropy

class UnivariateGaussMarkovBwd(ADVI):
    def __init__(self, init_loc=0, init_inv_scale=1, init_omega=1, transform=None):
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal

        # Initialize variational loc parameters
        self.loc = nn.Parameter(init_loc)

        # Initialize variational parameters
        unconstrained_inv_scale = D.transform_to(self.dist.arg_constraints['scale']).inv(init_inv_scale)
        self.unconstrained_inv_scale = nn.Parameter(unconstrained_inv_scale)
        self.omega = nn.Parameter(init_omega) # (T - 1, )
        self.T = init_loc.shape[0]

    def forward(self, batch_size):
        """
        # Sample from zero-mean Gaussian with appropriate covariance
        y_T = eps_t / nu_T
        for t = T-1, ..., 1:
            y_t = (eps_t - omega_t*y_{t+1}) / nu_t    # Fix x_0=0, w_t is Dx1 vector of standard normals
        # Set appropriate mean
        x = y + mu   # Assumes y and mu are vectors/matrices of appropriately aligned size
        """
        # Transform unconstrained_scale to its constrained values (nu)
        #unconstrained_scale = self.unconstrained_scale
        #scale = D.transform_to(self.dist.arg_constraints['scale'])(unconstrained_scale) # nu, (T, )
        #
        ## Sample from zero-mean Gaussian with appropriate covariance
        #dist = self.dist(loc=0.0, scale=1.0) # N(0, 1)
        #base = dist.rsample((batch_size, self.T)) # eps, (batch_size, T)
        ##sample_t = base[:, -1] / scale[-1]
        #sample_list = [base[:, -1] / scale[-1]] # y_T
        #for t in range(self.T - 2, -1, -1):
        #    #sample_t = (base[:, t] - self.omega[t]*sample_t) / scale[t]  # (batch_size, )
        #    sample_list.append((base[:, t] - self.omega[t]*sample_list[-1]) / scale[t])

        ## Set means
        #unconstrained_samples = torch.stack(sample_list[::-1], dim=-1) + self.loc # (batch_size, T)

        ## Constrain samples, compute log_abs_det_jacobian and entropy
        #samples = self.transform.inv(unconstrained_samples) # (batch_size, T)
        #log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, T)
        #entropy = 0.5 + 0.5 * np.log(2*np.pi) - torch.log(scale)

        # Transform scale_tril to its constrained values
        unconstrained_inv_scale = self.unconstrained_inv_scale
        inv_scale = D.transform_to(self.dist.arg_constraints['scale'])(unconstrained_inv_scale)
        scale = 1.0/inv_scale
        #print('scale_tril', scale_tril)
        
        # Sample from zero-mean Gaussian with appropriate covariance
        dist = self.dist(loc=0.0, scale=scale)
        base = dist.rsample((batch_size, )) # (batch_size, T)
        sample_list = [base[:, -1]]
        for t in range(self.T - 2, -1, -1):
            sample_list.append(base[:, t] - sample_list[-1] * self.omega[t] * scale[t]) # (batch_size, )

        # Set means
        unconstrained_samples = torch.stack(sample_list[::-1], dim=-1) + self.loc # (batch_size, T)

        # Constrain samples, compute log_abs_det_jacobian and entropy
        samples = self.transform.inv(unconstrained_samples) # (batch_size, minibatch_size)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, minibatch_size)
        entropy = dist.entropy() # (minibatch_size, )

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, *param_shape), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.sum(-1), entropy.sum()

class UnivariateGaussMarkov(ADVI):
    def __init__(self, init_loc=0, init_scale=1, init_dynamics=1, transform=None):
        # Initialize base dist w_t
        super().__init__(transform)
        self.dist = D.normal.Normal

        # Initialize variational loc parameters
        self.loc = nn.Parameter(init_loc)

        # Initialize variational scale parameters
        unconstrained_scale = D.transform_to(self.dist.arg_constraints['scale']).inv(init_scale)
        self.unconstrained_scale = nn.Parameter(unconstrained_scale)
        self.dynamics = nn.Parameter(init_dynamics) # (T, )
        self.T = init_loc.shape[0]

    """
    def forward(self, batch_size):
        # Transform scale_tril to its constrained values
        scale = D.transform_to(self.dist.arg_constraints['scale'])(self.unconstrained_scale)
        #print('scale_tril', scale_tril)
        
        # Sample from zero-mean Gaussian with appropriate covariance
        dist = self.dist(loc=0.0, scale=scale)
        base = dist.rsample((batch_size, )) # (batch_size, T)
        sample_list = [base[:, 0]]
        for t in range(1, self.T):
            sample_list.append(base[:, t] + sample_list[t-1] * self.dynamics[t]) # (batch_size, )

        # Set means
        unconstrained_samples = torch.stack(sample_list, dim=-1) + self.loc
        #print(unconstrained_samples.shape) # (batch_size, T) = (100, 1000)

        # Constrain samples, compute log_abs_det_jacobian and entropy
        samples = self.transform.inv(unconstrained_samples) # (batch_size, *param_shape)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, *param_shape)
        entropy = dist.entropy() # (T, )

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, *param_shape), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1), entropy.sum()
    """

    def forward(self, batch_size, lidx=0, ridx=None, buffer_size=0):
        """
        # Sample from zero-mean Gaussian with appropriate covariance
        for t = 1,2,...,T:
            x_t = A_t*x_{t-1} + L_t*w_t    # Fix x_0=0, w_t is Dx1 vector of standard normals
        # Set appropriate mean
        x = x + mu   # Assumes x and mu are vectors/matrices of appropriately aligned size
        """
        #print(self.loc)
        #print(self.unconstrained_scale)
        #print(self.dynamics)

        if ridx is None: ridx = self.T
        if lidx - buffer_size < 0:
            buffer_size = lidx

        # Transform scale_tril to its constrained values
        unconstrained_scale = self.unconstrained_scale[lidx-buffer_size:ridx]
        scale = D.transform_to(self.dist.arg_constraints['scale'])(unconstrained_scale)
        #print('scale_tril', scale_tril)
        
        # Sample from zero-mean Gaussian with appropriate covariance
        dist = self.dist(loc=0.0, scale=scale)
        base = dist.rsample((batch_size, )) # (batch_size, minibatch_size + buffer_size)
        sample_list = [base[:, 0]]
        for i, t in enumerate(range(lidx - buffer_size + 1, ridx), 1):
            sample_list.append(base[:, i] + sample_list[i-1] * self.dynamics[t]) # (batch_size, )

        # Set means
        #print(torch.stack(sample_list, dim=-1)[buffer_size:].shape, self.loc[lidx:ridx].shape)
        unconstrained_samples = torch.stack(sample_list, dim=-1)[:, buffer_size:] + self.loc[lidx:ridx] # (batch_size, minibatch_size)
        #print(unconstrained_samples.shape)

        # Constrain samples, compute log_abs_det_jacobian and entropy
        samples = self.transform.inv(unconstrained_samples) # (batch_size, minibatch_size)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, minibatch_size)
        entropy = dist.entropy()[buffer_size:] # (minibatch_size, )

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, *param_shape), (batch_size, ), scalar
        if lidx == 0:
            return samples, log_abs_det_jacobian.sum(-1), entropy.sum()
        else:
            return samples, log_abs_det_jacobian[:, 1:].sum(-1), entropy[1:].sum()

class GaussMarkov(ADVI):
    def __init__(self, init_loc=0, init_scale_tril=1, init_dynamics=1, transform=None):
        # Initialize base dist w_t
        super().__init__(transform)
        self.dist = D.multivariate_normal.MultivariateNormal

        # Initialize variational loc parameters
        self.loc = nn.Parameter(init_loc) # (T, state_dim)

        # Initialize variational parameters
        unconstrained_scale_tril = D.transform_to(self.dist.arg_constraints['scale_tril']).inv(init_scale_tril)
        self.unconstrained_scale_tril = nn.Parameter(unconstrained_scale_tril) # (T, state_dim, state_dim)
        self.dynamics = nn.Parameter(init_dynamics) # (T, state_dim, state_dim)
        self.T, self.state_dim = init_loc.shape

    def forward(self, batch_size):
        """
        # Sample from zero-mean Gaussian with appropriate covariance
        for t = 1,2,...,T:
            x_t = A_t*x_{t-1} + L_t*w_t    # Fix x_0=0, w_t is Dx1 vector of standard normals
        # Set appropriate mean
        x = x + mu   # Assumes x and mu are vectors/matrices of appropriately aligned size
        """
        # Transform scale_tril to its constrained values
        scale_tril = D.transform_to(self.dist.arg_constraints['scale_tril'])(self.unconstrained_scale_tril)
        #print('scale_tril', scale_tril)
        
        # Sample from zero-mean Gaussian with appropriate covariance
        dist = self.dist(loc=torch.zeros(self.state_dim), scale_tril=scale_tril)
        base = dist.rsample((batch_size, )) # (batch_size, T, state_dim)
        sample_list = [base[:, 0, :]]
        for t in range(1, self.T):
            sample_list.append(base[:, t, :] + sample_list[t-1] @ self.dynamics[t]) # (batch_size, state_dim)

        # Set means
        unconstrained_samples = torch.stack(sample_list, dim=1) + self.loc # (batch_size, T, state_dim)

        # Constrain samples, compute log_abs_det_jacobian and entropy
        samples = self.transform.inv(unconstrained_samples) # (batch_size, T, state_dim)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, T, state_dim)
        entropy = dist.entropy() # (T, )

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, T, state_dim), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1), entropy.sum()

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
        x = LowerBound.apply(x, self.lower + finfo.tiny)
        x = -LowerBound.apply(-x, -self.upper + finfo.tiny)
        return x

class LowerBound(Function):
    @staticmethod
    def forward(ctx, inputs, bound):
        b = torch.ones(inputs.size()) * bound
        b = b.to(inputs.device)
        b = b.type(inputs.dtype)
        ctx.save_for_backward(inputs, b)
        return torch.max(inputs, b)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, b = ctx.saved_tensors

        pass_through_1 = inputs >= b
        pass_through_2 = grad_output < 0

        pass_through = pass_through_1 | pass_through_2
        return pass_through.type(grad_output.dtype) * grad_output, None
