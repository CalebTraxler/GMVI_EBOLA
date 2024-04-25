import torch
from torch import distributions as D
from torch.distributions import constraints
from transform import *
from modules import *

class Network(nn.Module):
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None):
        super().__init__()
        print(net_arch)
        self.state_dim = model.state_dim
        self.fix_obs_scale = fix_obs_scale
        self.transform = transform
        self.model = model
        
        kwargs = {**net_arch, **net_init['net']}
        self.net = NewArchitecture(**kwargs)

        n_units = net_arch['n_units']
        self.out_loc_x = Dense(n_units, self.state_dim, **net_init['out_loc_x'])
        self.out_loc_y = Dense(n_units, self.state_dim, **net_init['out_loc_y'])
        
    def encode(self, prior_features, obs_features, obs_idx):
        h_x, h_y = self.net(prior_features, obs_features, obs_idx)

        precision, lambda_tmp = self.precision(h_x, h_y, obs_idx) # (num_obs, state_dim, state_dim)
        loc = self.loc(h_x, h_y, obs_idx, precision, *lambda_tmp) # (num_obs, state_dim)
        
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
        batch_idx = torch.arange(batch_size, dtype=torch.int, device=self.model.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.model.device)
        loc = x[..., batch_idx, y_idx, :]

        theta_obs = theta[..., -1].reshape(-1, 1, 1) #* torch.ones((1, T, 1))
        scale = theta_obs if self.fix_obs_scale else x * theta_obs
        p_y = D.normal.Normal(loc=loc, scale=scale)
        
        return p_y.log_prob(y).sum(-1), p_y 

    def loss(self, theta, x, y, q_x, p_x, y_idx):
        # E[log p(y, x) - log q(x)]
        try:
            kl = D.kl.kl_divergence(q_x, p_x) #.mean(-1)
        except NotImplementedError:
            log_p_x = p_x.log_prob(x)
            neg_entropy = q_x.log_prob(x)
            kl = -log_p_x + neg_entropy

        obs_log_prob, p_y = self.obs_log_prob(theta, x, y, y_idx)
        
        batch_size, T, _ = x.shape
        num_obs = y.shape[1]
        assert kl.shape == (batch_size, T) and obs_log_prob.shape == (batch_size, num_obs)
        #print(log_p_x.mean(), neg_entropy1.mean(), obs_log_prob.mean())

        return (kl.sum(-1) - obs_log_prob.sum(-1)).mean() #, p_y
        #return (kl.sum() - obs_log_prob.sum()) / (batch_size * T)

    def sum_log_abs_det_jac(self, x):
        val = x
        tot = 0
        for t in reversed(self.transform):
            val0 = t.inv(val)
            tot += t.log_abs_det_jacobian(val0, val)
            val = val0

        return tot

class MultivariateGaussianNetworkLC(Network):
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None):
        super().__init__(model, net_arch, net_init, fix_obs_scale=fix_obs_scale, transform=transform)
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        
        # Initialize precision (inv(covariance)) parameters
        self.out_w_x = Dense(net_arch['n_units'], net_init['chol_lambda_x']['K'], 'softmax', **net_init['out_w_x'])
        self.chol_lambda_x = nn.Parameter(net_init['chol_lambda_x']['val_init']) # (K, D, D)

        #self.out_w_y = Dense(net_arch['n_units'], net_init['chol_lambda_y']['K'], 'softmax', **net_init['out_w_y'])
        #self.chol_lambda_y = nn.Parameter(net_init['chol_lambda_y']['val_init']) # (K, D, D)
        self.out_chol_lambda_y = Dense(net_arch['n_units'], (self.state_dim * self.state_dim), **net_init['out_chol_lambda_y'])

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

    def precision(self, h_x, h_y, obs_idx):
        # Lambda = Cholesky_inv(diag_y)
        B, T, _ = h_x.shape
        B, num_obs, _ = h_y.shape

        # Lambda_x
        lambda_prior_probs = self.out_w_x(h_x).reshape(B, T, -1) # (batch_size, T, K)
        lambda_prior_vals = self.unc_to_nat(self.chol_lambda_x)
        lambda_prior = self.weighted_sum(lambda_prior_probs, lambda_prior_vals)
        
        # Lambda_y
        #lambda_obs_probs = self.out_w_y(h_y).reshape(B, num_obs, -1) # (batch_size, T, K)
        #lambda_obs_vals = self.unc_to_nat(self.chol_lambda_y)
        #lambda_obs = self.weighted_sum(lambda_obs_probs, lambda_obs_vals)
        chol_lambda_obs = self.out_chol_lambda_y(h_y).reshape(B, num_obs, self.state_dim, self.state_dim)         # (batch_size, num_obs, state_dim, state_dim)
        lambda_obs = self.unc_to_nat(chol_lambda_obs)

        # Lambda = Lambda_x + Lambda_y
        lambda_post = lambda_prior * torch.ones([], device=self.model.device) # (batch_size, T, D, D)
        row_idx = torch.arange(B, dtype=torch.int, device=self.model.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.model.device) # (batch_size, num_obs)
        lambda_post[row_idx, obs_idx] += lambda_obs
        #assert torch.allclose(chol_lambda_prior_out1, chol_lambda_prior_out)
        
        # Verify positive definite
        if not torch.all(constraints.positive_definite.check(lambda_post)):
            eigvals = torch.linalg.eigh(lambda_post)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_post, lambda_post.mT))
        
        return lambda_post, (lambda_prior, lambda_obs, row_idx)

    def loc(self, h_x, h_y, obs_idx, lambda_post, lambda_prior, lambda_obs, row_idx):
        B, T, _ = h_x.shape
        loc_prior = self.out_loc_x(h_x)
        eta_prior = (lambda_prior @ loc_prior.unsqueeze(-1)).squeeze() # (B, T, D)

        loc_obs = self.out_loc_y(h_y)
        eta_obs = (lambda_obs @ loc_obs.unsqueeze(-1)).squeeze()       # (B, num_obs, D)

        # eta = Lambda_x mu_x + Lambda_y mu_y
        #eta_post = eta_prior + eta_obs
        eta_post = eta_prior * torch.ones((B, 1, 1), device=self.model.device) # (B, T, D)
        eta_post[row_idx, obs_idx] += eta_obs        # (B, num_obs, D)
        loc_post = torch.linalg.solve(lambda_post, eta_post)

        return loc_post
