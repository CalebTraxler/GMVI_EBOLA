import torch
from torch import distributions as D
from torch.distributions import constraints
from transform import *
from modules import *

class Network(nn.Module):
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None, entropy_scale=1.0):
        super().__init__()
        print(net_arch)
        self.state_dim = model.state_dim
        #self.obs_scale = model.obs_scale
        self.fix_obs_scale = fix_obs_scale
        self.transform = transform
        self.model = model
        self.entropy_scale = entropy_scale
        #self.init_prior_dist(prior_samples)
        
        # Shared network
        if 'net_init' in net_init['net_obs']:
            self.net_obs = net_init['net_obs']['net_init']
        else:
            kwargs = {**net_arch['net_obs'], **net_init['net_obs']}
            self.net_obs = MultiLayerPerceptron(**kwargs)
        n_units_obs = net_arch['net_obs']['n_units']

        kwargs = {**net_arch['net_prior'], **net_init['net_prior']}
        self.net_prior = MultiLayerPerceptron(**kwargs)
        n_units_prior = net_arch['net_prior']['n_units']
    
        # Initialize information (inv(covariance) * loc) parameters
        if 'net_init' in net_init['loc_obs']:
            self.loc_obs = net_init['loc_obs']['net_init']
        else:
            self.loc_obs = Dense(n_units_obs, self.state_dim, **net_init['loc_obs'])
        self.loc_prior = Dense(n_units_prior, self.state_dim, **net_init['loc_prior'])
        
    def encode(self, data, obs_idx, theta):
        h_y = self.net_obs(data)
        h_theta = self.net_prior(theta)

        precision, lambda_tmp, lambda_prior, lambda_obs = self.precision(h_theta, h_y, obs_idx) # (num_obs, state_dim, state_dim)
        loc, loc_prior, loc_obs = self.loc(h_theta, h_y, obs_idx, precision, *lambda_tmp) # (num_obs, state_dim)
        
        q_base = D.multivariate_normal.MultivariateNormal(loc, precision_matrix=precision)
        if self.transform is not None:
            q = D.transformed_distribution.TransformedDistribution(q_base, self.transform)
        else:
            q = q_base

        return q #, loc_prior, lambda_prior, loc_obs, lambda_obs
        
    def prior_dist(self, loc, cov):
        return D.multivariate_normal.MultivariateNormal(loc, covariance_matrix=cov)

    def obs_log_prob(self, theta, x, y, y_idx):
        batch_size, num_obs = y_idx.shape
        batch_idx = torch.arange(batch_size, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int)
        loc = x[..., batch_idx, y_idx, :]

        theta_obs = theta[..., -1].reshape(-1, 1, 1) #* torch.ones((1, T, 1))
        scale = theta_obs if self.fix_obs_scale else x * theta_obs
        p_y = D.normal.Normal(loc=loc, scale=scale)
        
        return p_y.log_prob(y).sum(-1), p_y 

    def loss(self, theta, x, y, q_x, p_x, y_idx):
        # E[log p(y, x) - log q(x)]
        try:
            kl = D.kl.kl_divergence(q_x, p_x) #.mean(-1)
            if self.entropy_scale != 1:
                neg_entropy = -q_x.entropy()
                kl += (self.entropy_scale - 1) * neg_entropy
        except NotImplementedError:
            log_p_x = p_x.log_prob(x)
            neg_entropy = q_x.log_prob(x)
            kl = -log_p_x + neg_entropy

        obs_log_prob, p_y = self.obs_log_prob(theta, x, y, y_idx)
        
        batch_size, T, _ = x.shape
        num_obs = y.shape[1]
        assert kl.shape == (batch_size, T) and obs_log_prob.shape == (batch_size, num_obs)
        #print(log_p_x.mean(), neg_entropy1.mean(), obs_log_prob.mean())

        # Decompose loss
        batch_idx = torch.arange(batch_size, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int)
        kl_obs = kl[batch_idx, y_idx].sum()
        kl_prior = kl.sum() - kl_obs
        #T_obs = len(y_idx[0])
        #T_no_obs = self.model.N - T_obs
        loss = (kl.sum(-1) - obs_log_prob.sum(-1)).mean()
        #loss1 = 1/batch_size * (kl_prior * (batch_size*T_no_obs) + kl_obs * (batch_size*T_obs) - obs_log_prob.mean() * (batch_size*T_obs))
        #assert torch.isclose(obs_log_prob.sum(-1).mean(), obs_log_prob.mean()*(batch_size*T_obs)/batch_size)
        ##print(kl.sum(-1).mean(), (kl_prior * (batch_size*T_no_obs) + kl_obs * (batch_size*T_obs))/batch_size)
        #print(kl_obs, kl.sum(-1).mean())

        return loss, (kl_prior.item(), kl_obs.item(), obs_log_prob.sum().item())
        #return (kl.sum() - obs_log_prob.sum()) / (batch_size * T)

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
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None):
        super().__init__(model, net_arch, net_init, fix_obs_scale=fix_obs_scale, transform=transform)
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        
        # Initialize precision (inv(covariance)) parameters
        self.precision_net = True
        if 'net_init' in net_init['chol_diag_obs']:
            self.chol_lambda_obs = net_init['chol_diag_obs']['net_init']
        else:
            self.chol_lambda_obs = Dense(net_arch['net_obs']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])
        self.chol_lambda_prior = Dense(net_arch['net_prior']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_prior'])
        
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

    def precision(self, h_theta, h_y, obs_idx):
        # Lambda = Cholesky_inv(diag_y)
        if self.precision_net:
            B, T, _ = h_theta.shape
            B, num_obs, _ = h_y.shape
            #chol_lambda_prior_out1 = h_theta[:, :, -4:].reshape((B, T, self.state_dim, self.state_dim))
            chol_lambda_prior_out = self.chol_lambda_prior(h_theta).reshape(B, T, self.state_dim, self.state_dim) # (batch_size, T, state_dim, state_dim)
            chol_lambda_obs_out = self.chol_lambda_obs(h_y).reshape(B, -1, self.state_dim, self.state_dim)         # (batch_size, num_obs, state_dim, state_dim)
            #print(chol_lambda_prior_out.mean(), chol_lambda_obs_out.mean())
            lambda_prior = self.unc_to_nat(chol_lambda_prior_out)
            lambda_obs = self.unc_to_nat(chol_lambda_obs_out)
            #lambda_post = lambda_prior + lambda_obs
            #print(lambda_prior.shape, lambda_obs.shape)
            #print(lambda_prior.mean((0, 1)), torch.linalg.inv(lambda_prior).mean((0, 1)))
            #print(lambda_obs.mean((0, 1)), torch.linalg.inv(lambda_obs).mean((0, 1)))
            lambda_post = lambda_prior * torch.ones((B, 1, 1, 1)) # (batch_size, T, D, D)
            row_idx = torch.arange(B, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int) # (batch_size, num_obs)
            lambda_post[row_idx, obs_idx] += lambda_obs
            #assert torch.allclose(chol_lambda_prior_out1, chol_lambda_prior_out)
        else:
            chol_lambda_out = 1.0 * self.chol_lambda
            lambda_post = self.unc_to_nat(chol_lambda_out) # (num_obs, state_dim, state_dim)
        
        # Verify positive definite
        if not torch.all(constraints.positive_definite.check(lambda_post)):
            eigvals = torch.linalg.eigh(lambda_post)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_post, lambda_post.mT))
        
        return lambda_post, (lambda_prior, lambda_obs, row_idx), lambda_prior, lambda_obs

    def loc(self, h_theta, h_y, obs_idx, lambda_post, lambda_prior, lambda_obs, row_idx):
        batch_size, T, _ = h_theta.shape
        loc_prior_out = self.loc_prior(h_theta)
        eta_prior = (lambda_prior @ loc_prior_out.unsqueeze(-1)).squeeze() # (batch_size, T, D)

        loc_obs_out = self.loc_obs(h_y)
        eta_obs = (lambda_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)

        # eta = Lambda_x mu_x + Lambda_y mu_y
        #eta_post = eta_prior + eta_obs
        eta_post = eta_prior * torch.ones((batch_size, 1, 1)) # (batch_size, T, D)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)
        loc_post = torch.linalg.solve(lambda_post, eta_post)

        return loc_post, loc_prior_out, loc_obs_out

class MultivariateGaussianNetworkScale(Network):
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None):
        super().__init__(model, net_arch, net_init, fix_obs_scale=fix_obs_scale, transform=transform)
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        
        # Initialize precision (inv(covariance)) parameters
        self.precision_net = True
        if 'net_init' in net_init['chol_diag_obs']:
            self.chol_lambda_obs = net_init['chol_diag_obs']['net_init']
        else:
            self.chol_lambda_obs = Dense(net_arch['net_obs']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])
        self.lambda_prior_scale = Dense(net_arch['net_prior']['n_units'], self.state_dim, 'softplus', **net_init['lambda_prior_scale'])
        
    def encode(self, data, obs_idx, theta, lambda_x):
        h_y = self.net_obs(data)
        h_theta = self.net_prior(theta)

        precision, lambda_tmp, lambda_prior, lambda_obs = self.precision(h_theta, h_y, obs_idx, lambda_x) # (num_obs, state_dim, state_dim)
        loc, loc_prior, loc_obs = self.loc(h_theta, h_y, obs_idx, precision, *lambda_tmp) # (num_obs, state_dim)
        
        q_base = D.multivariate_normal.MultivariateNormal(loc, precision_matrix=precision)
        if self.transform is not None:
            q = D.transformed_distribution.TransformedDistribution(q_base, self.transform)
        else:
            q = q_base

        return q #, loc_prior, lambda_prior, loc_obs, lambda_obs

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

    def precision(self, h_theta, h_y, obs_idx, lambda_prior_in):
        B, T, _ = h_theta.shape
        B, num_obs, _ = h_y.shape

        # Lambda_x
        lambda_prior_scale_out = self.lambda_prior_scale(h_theta).reshape(B, T, self.state_dim) # (batch_size, T, state_dim, state_dim)
        lambda_prior_scale_out = torch.clamp(lambda_prior_scale_out, min=1e-6, max=None)
        lambda_prior = torch.diag_embed(lambda_prior_scale_out) @ lambda_prior_in @ torch.diag_embed(lambda_prior_scale_out)
        assert lambda_prior.shape == (B, T, self.state_dim, self.state_dim)

        # Lambda_y
        chol_lambda_obs_out = self.chol_lambda_obs(h_y).reshape(B, -1, self.state_dim, self.state_dim)         # (batch_size, num_obs, state_dim, state_dim)
        lambda_obs = self.unc_to_nat(chol_lambda_obs_out)

        # Lambda = Lambda_x + Lambda_y
        lambda_post = lambda_prior * torch.ones((B, 1, 1, 1)) # (batch_size, T, D, D)
        row_idx = torch.arange(B, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int) # (batch_size, num_obs)
        lambda_post[row_idx, obs_idx] += lambda_obs
        
        # Verify positive definite
        if not torch.all(constraints.positive_definite.check(lambda_post)):
            eigvals = torch.linalg.eigh(lambda_post)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_post, lambda_post.mT))
        
        return lambda_post, (lambda_prior, lambda_obs, row_idx), lambda_prior, lambda_obs

    def loc(self, h_theta, h_y, obs_idx, lambda_post, lambda_prior, lambda_obs, row_idx):
        batch_size, T, _ = h_theta.shape
        loc_prior_out = self.loc_prior(h_theta)
        eta_prior = (lambda_prior @ loc_prior_out.unsqueeze(-1)).squeeze() # (batch_size, T, D)

        loc_obs_out = self.loc_obs(h_y)
        eta_obs = (lambda_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)

        # eta = Lambda_x mu_x + Lambda_y mu_y
        #eta_post = eta_prior + eta_obs
        eta_post = eta_prior * torch.ones((batch_size, 1, 1)) # (batch_size, T, D)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)
        loc_post = torch.linalg.solve(lambda_post, eta_post)

        return loc_post, loc_prior_out, loc_obs_out

class MultivariateGaussianNetworkLC(Network):
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None, entropy_scale=1.0):
        super().__init__(model, net_arch, net_init, fix_obs_scale=fix_obs_scale, transform=transform, entropy_scale=entropy_scale)
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        
        # Initialize precision (inv(covariance)) parameters
        if 'net_init' in net_init['chol_diag_obs']:
            self.chol_lambda_obs = net_init['chol_diag_obs']['net_init']
        else:
            self.chol_lambda_obs = Dense(net_arch['net_obs']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])
        self.chol_lambda_prior_net = Dense(net_arch['net_prior']['n_units'], net_init['chol_diag_prior_vals']['K'], 'softmax', **net_init['chol_diag_prior'])
        self.chol_lambda_prior_vals = nn.Parameter(net_init['chol_diag_prior_vals']['val_init']) # (K, D, D)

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

    def weighted_sum(self, weights, vals):
        # Take weighted sum (B, T, K), (K, D, D)
        w = weights.unsqueeze(-1).unsqueeze(-1)  # (B, T, K, 1, 1)
        v = vals.unsqueeze(0).unsqueeze(0)       # (1, 1, K, D, D)
        out = (w * v).sum(-3)                    # (B, T, D, D)
        #print('lambda_diag', lambda_diag)

        return out

    def nat_to_unc(self, precision):
        chol_lambda = torch.linalg.cholesky(precision)
        return self.arg_transforms['chol_diag'].inv(chol_lambda)

    def precision(self, h_theta, h_y, obs_idx):
        # Lambda = Cholesky_inv(diag_y)
        B, T, _ = h_theta.shape
        B, num_obs, _ = h_y.shape

        # Lambda_x
        lambda_prior_probs = self.chol_lambda_prior_net(h_theta).reshape(B, T, -1) # (batch_size, T, K)
        lambda_prior_vals = self.unc_to_nat(self.chol_lambda_prior_vals)
        lambda_prior = self.weighted_sum(lambda_prior_probs, lambda_prior_vals)
        
        # Lambda_y
        chol_lambda_obs_out = self.chol_lambda_obs(h_y).reshape(B, -1, self.state_dim, self.state_dim)         # (batch_size, num_obs, state_dim, state_dim)
        #print(chol_lambda_prior_out.mean(), chol_lambda_obs_out.mean())
        lambda_obs = self.unc_to_nat(chol_lambda_obs_out)
        #lambda_post = lambda_prior + lambda_obs
        #print(lambda_prior.shape, lambda_obs.shape)
        #print(lambda_prior.mean((0, 1)), torch.linalg.inv(lambda_prior).mean((0, 1)))
        #print(lambda_obs.mean((0, 1)), torch.linalg.inv(lambda_obs).mean((0, 1)))
        
        # Lambda = Lambda_x + Lambda_y
        lambda_post = lambda_prior * torch.ones([]) # (batch_size, T, D, D)
        row_idx = torch.arange(B, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int) # (batch_size, num_obs)
        lambda_post[row_idx, obs_idx] += lambda_obs
        #assert torch.allclose(chol_lambda_prior_out1, chol_lambda_prior_out)
        
        # Verify positive definite
        if not torch.all(constraints.positive_definite.check(lambda_post)):
            eigvals = torch.linalg.eigh(lambda_post)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_post, lambda_post.mT))
        
        return lambda_post, (lambda_prior, lambda_obs, row_idx), lambda_prior, lambda_obs

    def loc(self, h_theta, h_y, obs_idx, lambda_post, lambda_prior, lambda_obs, row_idx):
        batch_size, T, _ = h_theta.shape
        loc_prior_out = self.loc_prior(h_theta)
        eta_prior = (lambda_prior @ loc_prior_out.unsqueeze(-1)).squeeze() # (batch_size, T, D)

        loc_obs_out = self.loc_obs(h_y)
        eta_obs = (lambda_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)

        # eta = Lambda_x mu_x + Lambda_y mu_y
        #eta_post = eta_prior + eta_obs
        eta_post = eta_prior * torch.ones((batch_size, 1, 1)) # (batch_size, T, D)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)
        loc_post = torch.linalg.solve(lambda_post, eta_post)

        return loc_post, loc_prior_out, loc_obs_out

class MultivariateGaussianNetworkAlt(Network):
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None):
        super().__init__(model, net_arch, net_init, fix_obs_scale=fix_obs_scale, transform=transform)
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        
        # Initialize precision (inv(covariance)) parameters
        self.precision_net = True
        if 'net_init' in net_init['chol_diag_obs']:
            self.chol_lambda_obs = net_init['chol_diag_obs']['net_init']
        else:
            self.chol_lambda_obs = Dense(net_arch['net_obs']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_obs'])
        self.chol_lambda_prior_off = Dense(net_arch['net_prior']['n_units'], (self.state_dim * self.state_dim), **net_init['chol_diag_prior_off'])
        self.chol_lambda_prior_diag = Dense(net_arch['net_prior']['n_units'], self.state_dim, **net_init['chol_diag_prior_diag'])
        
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

    def precision(self, h_theta, h_y, obs_idx):
        # Lambda = Cholesky_inv(diag_y)
        if self.precision_net:
            B, T, _ = h_theta.shape
            B, num_obs, _ = h_y.shape
            #chol_lambda_prior_out1 = h_theta[:, :, -4:].reshape((B, T, self.state_dim, self.state_dim))
            off = self.chol_lambda_prior_off(h_theta).reshape(B, T, self.state_dim, self.state_dim).tril(-1) # (batch_size, T, state_dim, state_dim)
            diag = self.chol_lambda_prior_diag(h_theta).reshape(B, T, self.state_dim).diag_embed()
            chol_lambda_prior_out = diag + off
            #print('cholesky(lambda) off', off.mean((0, 1)))
            #print('cholesky(lambda) diag, unconstrained', diag.mean((0, 1)))
            #print('cholesky(lambda), unconstrained', chol_lambda_prior_out.mean((0, 1)))
            chol_lambda_obs_out = self.chol_lambda_obs(h_y).reshape(B, -1, self.state_dim, self.state_dim)        # (batch_size, num_obs, state_dim, state_dim)
            #print(chol_lambda_prior_out.mean(), chol_lambda_obs_out.mean())
            lambda_prior = self.unc_to_nat(chol_lambda_prior_out)
            #print('lambda', lambda_prior.mean((0, 1)), torch.linalg.inv(lambda_prior.mean((0, 1))))
            lambda_obs = self.unc_to_nat(chol_lambda_obs_out)
            #lambda_post = lambda_prior + lambda_obs
            #print(lambda_prior.shape, lambda_obs.shape)
            #print(lambda_prior.mean((0, 1)), torch.linalg.inv(lambda_prior).mean((0, 1)))
            #print(lambda_obs.mean((0, 1)), torch.linalg.inv(lambda_obs).mean((0, 1)))
            lambda_post = lambda_prior * torch.ones((B, 1, 1, 1)) # (batch_size, T, D, D)
            row_idx = torch.arange(B, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int) # (batch_size, num_obs)
            lambda_post[row_idx, obs_idx] += lambda_obs
            #assert torch.allclose(chol_lambda_prior_out1, chol_lambda_prior_out)
        else:
            chol_lambda_out = 1.0 * self.chol_lambda
            lambda_post = self.unc_to_nat(chol_lambda_out) # (num_obs, state_dim, state_dim)
        
        # Verify positive definite
        if not torch.all(constraints.positive_definite.check(lambda_post)):
            eigvals = torch.linalg.eigh(lambda_post)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_post, lambda_post.mT))
        
        return lambda_post, (lambda_prior, lambda_obs, row_idx), lambda_prior, lambda_obs

    def loc(self, h_theta, h_y, obs_idx, lambda_post, lambda_prior, lambda_obs, row_idx):
        batch_size, T, _ = h_theta.shape
        loc_prior_out = self.loc_prior(h_theta)
        eta_prior = (lambda_prior @ loc_prior_out.unsqueeze(-1)).squeeze() # (batch_size, T, D)

        loc_obs_out = self.loc_obs(h_y)
        eta_obs = (lambda_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)

        # eta = Lambda_x mu_x + Lambda_y mu_y
        #eta_post = eta_prior + eta_obs
        eta_post = eta_prior * torch.ones((batch_size, 1, 1)) # (batch_size, T, D)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)
        loc_post = torch.linalg.solve(lambda_post, eta_post)

        return loc_post, loc_prior_out, loc_obs_out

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
