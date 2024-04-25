import torch
from torch import distributions as D
from torch.distributions import constraints
from transform import *
from modules import *

class Network(nn.Module):
    def __init__(self, model, net_arch, net_init, prior_samples, transform=None):
        super().__init__()
        print(net_arch)
        self.state_dim = model.state_dim
        self.fix_obs_scale = model.fix_obs_scale
        self.transform = transform
        self.init_prior_dist(prior_samples)
        
        # Shared network
        if 'net_init' in net_init['shared_net']:
            self.network = net_init['shared_net']['net_init']
        else:
            kwargs = {**net_arch, **net_init['shared_net']}
            self.network = MultiLayerPerceptron(**kwargs)
            n_units = net_arch['n_units']
    
        # Initialize information (inv(covariance) * loc) parameters
        if 'net_init' in net_init['loc_obs']:
            self.loc = net_init['loc_obs']['net_init']
        else:
            self.loc = Dense(n_units, self.state_dim, **net_init['loc_obs'])
        
    def encode(self, data):
        #print(data.shape)
        h = self.network(data)
        loc = self.loc(h) # (batch_size, num_obs, state_dim)
        precision = self.precision(h) # (batch_size, num_obs, state_dim, state_dim)
        #print(loc.shape, precision.shape)
        q_base = D.multivariate_normal.MultivariateNormal(loc, precision_matrix=precision)
        if self.transform is not None:
            q = D.transformed_distribution.TransformedDistribution(q_base, self.transform)
        else:
            q = q_base

        return q
        
    def prior_dist(self):
        return D.multivariate_normal.MultivariateNormal(self.prior_loc, covariance_matrix=self.prior_cov)

    def obs_log_prob(self, x, y, theta):
        theta_obs = theta[..., -1].reshape(-1, 1, 1) #* torch.ones((1, T, 1))
        obs_scale = theta_obs if self.fix_obs_scale else x * theta_obs
        #obs_scale = self.obs_scale if self.fix_obs_scale else x * self.obs_scale
        p_y = D.normal.Normal(loc=x, scale=obs_scale)
        #print(p_y.log_prob(y).shape)
        return p_y.log_prob(y).sum(-1) # (num_samples, num_obs)
        
    def loss(self, x, q_x, y, theta):
        # E[log p(y, x) - log q(x)]
        if self.transform is None:
            kl = D.kl.kl_divergence(q_x, self.prior_dist()).mean()
        else:
            log_p_x = self.prior_dist().log_prob(x)
            log_abs_det_jac = self.sum_log_abs_det_jac(x)
            entropy = q_x.base_dist.entropy()
            kl = -log_p_x.mean()  - log_abs_det_jac.mean() - entropy.mean()

        return kl - self.obs_log_prob(x, y, theta).mean()

    def sum_log_abs_det_jac(self, x):
        val = x
        tot = 0
        for t in reversed(self.transform):
            val0 = t.inv(val)
            tot += t.log_abs_det_jacobian(val0, val)
            val = val0

        return tot

class BivariateGaussianNetwork(Network):
    def __init__(self, model, net_arch, net_init, prior_samples, fix_obs_scale=True, transform=None):
        super().__init__(model, net_arch, net_init, prior_samples, fix_obs_scale=fix_obs_scale, transform=transform)
        self.arg_transforms = {'inv_corr': TanhTransform(),
                               'inv_scale': SoftplusTransform()}
        
        # Initialize precision (inv(covariance)) parameters
        self.inv_scale = Dense(net_arch['n_units'], 2, **net_init['inv_scale'])
        self.inv_corr = Dense(net_arch['n_units'], 1, **net_init['inv_corr'])
        self.precision_net = True

        #if 'val_init' in net_init['chol_diag_obs']:
        #    self.chol_lambda = nn.Parameter(net_init['chol_diag_obs']['val_init']) # (state_dim, state_dim)
        
    def init_prior_dist(self, x):
        self.prior_loc = torch.mean(x, 0) # (state_dim, )
        self.prior_cov = torch.tensor(np.cov(x.T, ddof=0), dtype=torch.float64) # (state_dim, state_dim)
        print(self.prior_loc.shape, self.prior_cov.shape) 

    def unc_to_nat(self, unconstrained_inv_scale, unconstrained_inv_corr):
        # Scale must be positive
        inv_scale = self.arg_transforms['inv_scale'](unconstrained_inv_scale) # (num_obs, 2)

        # Correlation must be (-1, 1)
        inv_corr = self.arg_transforms['inv_corr'](unconstrained_inv_corr) # (num_obs, )

        # Calculate Lambda
        lambda_xy = (inv_corr * torch.prod(inv_scale, dim=-1)).reshape(-1, 1, 1) # (num_obs)
        #print('lambda_diag', lambda_diag)

        eye = torch.eye(2).unsqueeze(0)
        return eye * inv_scale.unsqueeze(-1)**2 + (1 - eye) * lambda_xy

    #def nat_to_unc(self, precision):
    #    inv_scale = torch.diagonal(precision, dim1=-2, dim2=-1).sqrt()
    #    unconstrained_inv_scale = self.arg_transforms['inv_scale'].inv(unconstrained_inv_scale)
    #    
    #    inv_corr = precision[0, 1] / torch.prod(inv_scale)
    #    unconstrained_inv_corr = self.arg_transforms['inv_corr'].inv(unconstrained_inv_corr)
#
    #    return unconstrained_inv_scale, unconstrained_inv_corr

    def precision(self, h):
        # Lambda = Cholesky_inv(diag_y)
        if self.precision_net:
            inv_scale = self.inv_scale(h)           # (num_obs, 2)
            inv_corr = self.inv_corr(h).squeeze()   # (num_obs, 1)
        else:
            chol_lambda_out = 1.0 * self.chol_lambda
        lambda_mat = self.unc_to_nat(inv_scale, inv_corr) # (num_obs, 2, 2)
        if not torch.all(constraints.positive_definite.check(lambda_mat)):
            eigvals = torch.linalg.eigh(lambda_mat)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_mat, lambda_mat.mT))
        
        return lambda_mat

class MultivariateGaussianNetwork(Network):
    def __init__(self, model, net_arch, net_init, prior_samples, transform=None):
        super().__init__(model, net_arch, net_init, prior_samples, transform=transform)
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        
        # Initialize precision (inv(covariance)) parameters
        self.precision_net = True
        if 'net_init' in net_init['chol_diag_obs']:
            self.chol_lambda_net = net_init['chol_diag_obs']['net_init']
        else:
            self.chol_lambda_net = Dense(net_arch['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])

        if 'val_init' in net_init['chol_diag_obs']:
            self.chol_lambda = nn.Parameter(net_init['chol_diag_obs']['val_init']) # (state_dim, state_dim)
        
    def init_prior_dist(self, x):
        self.prior_loc = torch.mean(x, 0) # (state_dim, )
        self.prior_cov = torch.tensor(np.cov(x.T, ddof=0), dtype=torch.float64) # (state_dim, state_dim)
        print(self.prior_loc.shape, self.prior_cov.shape) 

    def unc_to_nat(self, unconstrained_chol_diag):
        # Enforce positivity for diagonal entries (i.e. lower Cholesky)
        chol_diag = self.arg_transforms['chol_diag'](unconstrained_chol_diag)
        #print('chol_diag', chol_diag)

        # Calculate Lambda
        lambda_diag = torch.matmul(chol_diag, chol_diag.mT)
        #print('lambda_diag', lambda_diag)

        return lambda_diag

    def nat_to_unc(self, precision):
        chol_lambda = torch.linalg.cholesky(precision)
        return self.arg_transforms['chol_diag'].inv(chol_lambda)

    def precision(self, h):
        # Lambda = Cholesky_inv(diag_y)
        B = h.shape[0]
        if self.precision_net:
            chol_lambda_out = self.chol_lambda_net(h).reshape(B, -1, self.state_dim, self.state_dim) # (num_obs, state_dim, state_dim)
        else:
            chol_lambda_out = 1.0 * self.chol_lambda
        lambda_mat = self.unc_to_nat(chol_lambda_out) # (num_obs, state_dim, state_dim)
        if not torch.all(constraints.positive_definite.check(lambda_mat)):
            eigvals = torch.linalg.eigh(lambda_mat)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_mat, lambda_mat.mT))
        
        return lambda_mat

class DiagonalGaussianNetwork(Network):
    def __init__(self, model, net_arch, net_init, prior_samples, fix_obs_scale=True, transform=None):
        super().__init__(model, net_arch, net_init, prior_samples, fix_obs_scale=fix_obs_scale, transform=transform)
        self.arg_transforms = {'chol_diag': SoftplusTransform()}
        
        # Initialize precision (inv(covariance)) parameters
        self.diag_lambda_net = Dense(net_arch['n_units'], self.state_dim, **net_init['chol_diag_obs'])
        self.precision_net = True

        if 'val_init' in net_init['chol_diag_obs']:
            self.diag_lambda = nn.Parameter(net_init['chol_diag_obs']['val_init'])

    def init_prior_dist(self, x):
        self.prior_loc = torch.mean(x, 0) # (state_dim, )
        self.prior_cov = torch.var(x, 0) * torch.eye(self.state_dim) # (state_dim, )
        print(self.prior_loc.shape, self.prior_cov.shape)

    def unc_to_nat(self, unconstrained_diag_lambda):
        # Enforce positivity
        return self.arg_transforms['chol_diag'](unconstrained_diag_lambda)

    def precision(self, h):
        if self.precision_net:
            unconstrained_diag_lambda = self.diag_lambda_net(h)
        else:
            unconstrained_diag_lambda = 1.0 * self.diag_lambda
        diag_lambda = self.unc_to_nat(unconstrained_diag_lambda) # (num_obs, state_dim)
        return diag_lambda.unsqueeze(-1) * torch.eye(self.state_dim) # (num_obs, state_dim, state_dim)
