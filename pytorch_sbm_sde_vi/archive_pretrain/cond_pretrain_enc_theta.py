import torch
from torch import distributions as D
from torch.distributions import constraints
from transform import *
from modules import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def block_trid_matmul(diag, off, x): # (T, D, D), (T-1, D, D), (T, D) => (T, D)
    # Dense: (TD, TD) x (TD, ) => (TD, )
    _, state_dim = x.shape
    zero_off = torch.cat((torch.zeros((1, state_dim, state_dim), device=device), off), dim=0) # (T, D, D)
    off_zero = torch.cat((off.mT, torch.zeros((1, state_dim, state_dim), device=device)), dim=0) # (T, D, D)
    tmp_left = torch.cat((zero_off, diag, off_zero), dim=-1) # (T, D, 3D)

    zero_x = torch.cat((torch.zeros((1, state_dim), device=device), x[:-1]), dim=0) # (T, D)
    x_zero = torch.cat((x[1:], torch.zeros((1, state_dim), device=device))) # (T, D)
    tmp_right = torch.cat((zero_x, x, x_zero), dim=-1) # (T, 3D)

    return (tmp_left @ tmp_right.unsqueeze(-1)).squeeze()

class Network(nn.Module):
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None):
        super().__init__()
        print(net_arch)
        self.state_dim = model.state_dim
        #self.obs_scale = model.obs_scale
        self.fix_obs_scale = fix_obs_scale
        self.transform = transform
        self.model = model
        #self.init_prior_dist(prior_samples)
        
        # Shared network
        if net_arch is not None:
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
        
    def encode(self, obs_features, obs_idx, theta_features):
        device = self.model.device
        h_y = self.net_obs(obs_features)
        h_x = self.net_prior(theta_features)
        if not torch.all(torch.isfinite(h_x)):
            print('h_x is not all finite; Is theta_features all finite?', torch.all(torch.isfinite(theta_features)))
            check_finite = lambda tmp: torch.all(torch.stack([torch.all(torch.isfinite(p)) for p in tmp.parameters()]))
            print('Is net_prior.initial_skip.parameters() all finite?', check_finite(self.net_prior.initial_skip))
            for i, layer in enumerate(self.net_prior.layers):
                print('Is layer{}.parameters() all finite?'.format(i), check_finite(layer))

        lambda_diag, lambda_off, lambda_tmp = self.encode_precision(h_x, h_y, obs_idx) # (B, T, D, D)
        eta = self.encode_eta(h_x, h_y, obs_idx, *lambda_tmp) # (B, T, D)
        
        # Map to conditional parameters
        lambda1 = torch.cat((torch.ones([], device=device) * lambda_diag[:, :-1], torch.ones([], device=device) * lambda_off.mT), dim=-1) # (B, T-1, D, 2D)
        lambda2 = torch.cat((torch.ones([], device=device) * lambda_off, torch.ones([], device=device) * lambda_diag[:, 1:]), dim=-1)     # (B, T-1, D, 2D)
        lambda_pair = torch.cat((lambda1, lambda2), dim=-2) # (B, T-1, 2D, 2D)
        eta_pair = torch.cat((torch.ones([], device=device) * eta[:, :-1], torch.ones([], device=device) * eta[:, 1:]), dim=-1) # (B, T-1, 2D)
        #print(lambda_pair.shape, eta_pair.shape) # torch.Size([150, 2, 2, 100, 4]) torch.Size([150, 100, 4])
        loc_pair = torch.linalg.solve(lambda_pair, eta_pair) # (B, T, 2D)
        
        self.loc = torch.cat((loc_pair[:, 0, :self.model.state_dim].unsqueeze(-2), loc_pair[:, :, self.model.state_dim:]), dim=-2)
        self.sigma_cond = torch.linalg.inv(lambda_diag)
        self.dynamics = -torch.matmul(self.sigma_cond[:, 1:], lambda_off)

        #q_base = D.multivariate_normal.MultivariateNormal(loc, precision_matrix=precision)
        #if self.transform is not None:
        #    q = D.transformed_distribution.TransformedDistribution(q_base, self.transform)
        #else:
        #    q = q_base
        #
        #return q #, loc_prior, lambda_prior, loc_obs, lambda_obs
        
    def prior_dist(self, loc, cov):
        return D.multivariate_normal.MultivariateNormal(loc, covariance_matrix=cov)

    def obs_log_prob(self, theta, x, y, y_idx):
        batch_size, num_obs = y_idx.shape
        batch_idx = torch.arange(batch_size, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.model.device)
        loc = x[..., batch_idx, y_idx, :]

        theta_obs = theta[..., -1].reshape(-1, 1, 1) #* torch.ones((1, T, 1))
        scale = theta_obs if self.fix_obs_scale else x * theta_obs
        p_y = D.normal.Normal(loc=loc, scale=scale)
        
        return p_y.log_prob(y).sum(-1), p_y 

    def loss(self, theta, x, y, q_x, p_x, y_idx):
        # E[log p(y, x) - log q(x)]
        try:
            kl = D.kl.kl_divergence(q_x, p_x) #.mean(-1)
            #if self.entropy_scale != 1:
            #    neg_entropy = -q_x.entropy()
            #    kl += (self.entropy_scale - 1) * neg_entropy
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
        batch_idx = torch.arange(batch_size, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.model.device)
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

class GaussMarkovCholeskyLC(Network):
    def __init__(self, model, net_arch, net_init, fix_obs_scale=True, transform=None):
        super().__init__(model, net_arch, net_init, fix_obs_scale=fix_obs_scale, transform=transform)
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}
        
        # Initialize observation precision parameters
        if 'net_init' in net_init['chol_lambda_y']:
            self.out_chol_lambda_y = net_init['chol_lambda_y']['net_init']
        else:
            self.out_chol_lambda_y = Dense(net_arch['net_obs']['n_units'], (self.state_dim * self.state_dim), **net_init['out_chol_lambda_y'])
        
        # Initialize prior precision parameters
        self.out_w_diag_x = Dense(net_arch['net_prior']['n_units'], net_init['chol_lambda_diag_x']['K'], 'softmax', **net_init['out_w_diag_x'])
        self.chol_lambda_diag_x = nn.Parameter(net_init['chol_lambda_diag_x']['val_init']) # (K, D, D)
        self.out_w_off_x = Dense(net_arch['net_prior']['n_units'], net_init['chol_lambda_off_x']['K'], 'softmax', **net_init['out_w_off_x'])
        self.chol_lambda_off_x = nn.Parameter(net_init['chol_lambda_off_x']['val_init']) # (K, D, D)

    def nat_to_unc(self, precision):
        chol_lambda = torch.linalg.cholesky(precision)
        return self.arg_transforms['chol_diag'].inv(chol_lambda)

    # Maps unconstrained Cholesky of Lambda -> Lambda (or -0.5 Lambda, if neg_half is True) 
    def unc_to_nat(self, chol_diag, chol_off=None, unc_diag=True):
        # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
        if unc_diag:
            chol_diag = self.arg_transforms['chol_diag'](chol_diag)

        # Calculate Lambda
        if chol_off is None:
            return torch.matmul(chol_diag, chol_diag.mT)            
        else:
            # chol_diag.shape == (batch_size, T, D, D) or (T, D, D)
            zeros = torch.zeros_like(chol_off[..., 0, :, :], device=self.model.device).unsqueeze(-3)
            tmp = torch.cat((zeros, torch.matmul(chol_off, chol_off.mT)), dim=-3)
            lambda_diag = torch.matmul(chol_diag, chol_diag.mT) + tmp # (T, state_dim, state_dim)
            lambda_diag = (lambda_diag + lambda_diag.mT) / 2.0
            lambda_off = torch.matmul(chol_off, chol_diag[..., :-1, :, :].mT) # (T-1, state_dim, state_dim)
            if not torch.all(constraints.positive_definite.check(lambda_diag)):
                eigvals = torch.linalg.eigh(lambda_diag)[0]
                print('lambda_diag not PD, eigvals <= 0:', eigvals[eigvals <= 0], lambda_diag[~torch.isfinite(lambda_diag)], torch.allclose(lambda_diag, lambda_diag.mT))
            assert torch.all(constraints.positive_definite.check(lambda_diag))

            return lambda_diag, lambda_off

    # Maps -0.5 Lambda -> unconstrained Cholesky of Lambda
    #def nat_to_unc(self, lambda_diag, lambda_off, neg_half=False):
    #    if neg_half:
    #        # Calculate Lambda from -0.5 Lambda (the natural parameter)
    #        lambda_diag = -2 * (lambda_diag.tril() + lambda_diag.tril(-1).mT)
    #        lambda_off = -2 * lambda_off
    #    
    #    # Calculate (constrained) chol_diag and chol_off
    #    # lambda_diag.shape == (batch_size, T, D, D)
    #    chol_diag = [torch.linalg.cholesky(lambda_diag[:, 0])]
    #    chol_off = []
    #    for t in range(1, self.T):
    #        chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].mT, lambda_off[:, t-1], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
    #        chol_diag_sq = lambda_diag[:, t] - chol_off_prev @ chol_off_prev.mT
    #        chol_diag_t = torch.linalg.cholesky((chol_diag_sq + chol_diag_sq.mT)/2.0)
    #        chol_off.append(chol_off_prev)
    #        chol_diag.append(chol_diag_t)
    #    chol_diag = torch.stack(chol_diag, dim=-3) # (batch_size, T, D, D)
    #    chol_off = torch.stack(chol_off, dim=-3)   # (batch_size, T - 1, D, D)
    #    assert torch.all(constraints.lower_cholesky.check(chol_diag))
    #    
    #    # Transform to unconstrained diagonal entries
    #    unconstrained_chol_diag = self.arg_transforms['chol_diag'].inv(chol_diag)
    #
    #    return unconstrained_chol_diag, chol_off

    #def unc_to_nat(self, unconstrained_chol_diag):
    #    # Enforce positivity for diagonal entries (i.e. lower Cholesky)
    #    chol_diag = self.arg_transforms['chol_diag'](unconstrained_chol_diag)
    #    #print('chol_diag', chol_diag)
    #
    #    # Calculate Lambda
    #    lambda_diag = torch.matmul(chol_diag, chol_diag.mT)
    #    #print('lambda_diag', lambda_diag)
    #
    #    return lambda_diag

    def weighted_sum(self, weights, vals):
        # Take weighted sum (B, T, K), (K, D, D)
        w = weights.unsqueeze(-1).unsqueeze(-1)  # (B, T, K, 1, 1)
        v = vals.unsqueeze(0).unsqueeze(0)       # (1, 1, K, D, D)
        out = (w * v).sum(-3)                    # (B, T, D, D)
        #print('lambda_diag', lambda_diag)

        return out

    def encode_precision(self, h_x, h_y, obs_idx):
        B, T, _ = h_x.shape
        B, num_obs, _ = h_y.shape

        # Lambda_diag_x
        lambda_diag_prior_probs = self.out_w_diag_x(h_x).reshape(B, T, -1) # (batch_size, T, K)
        lambda_diag_prior_vals = self.unc_to_nat(self.chol_lambda_diag_x, None, unc_diag=True)
        lambda_diag_prior = self.weighted_sum(lambda_diag_prior_probs, lambda_diag_prior_vals)
        chol_lambda_diag_prior = torch.linalg.cholesky(lambda_diag_prior)     # (B, T, D, D)

        # Lambda_off_x
        lambda_off_prior_probs = self.out_w_off_x(h_x).reshape(B, T, -1) # (batch_size, T, K)
        #lambda_off_prior_vals = self.unc_to_nat(self.chol_lambda_off_x)
        chol_lambda_off_prior = self.weighted_sum(lambda_off_prior_probs, self.chol_lambda_off_x)[:, 1:]   # (B, T-1, D, D) 
        #chol_lambda_off_prior = torch.linalg.cholesky(lambda_off_prior)

        # Lambda_x
        #if not torch.all(torch.isfinite(chol_lambda_diag_prior)):
        #    print(torch.all(torch.isfinite(h_x)))
        #    print(torch.all(torch.isfinite(lambda_diag_prior_probs)), torch.all(torch.isfinite(lambda_diag_prior_vals)))
        #if not torch.all(torch.isfinite(chol_lambda_off_prior)):
        #    print(torch.all(torch.isfinite(lambda_off_prior_probs)), torch.all(torch.isfinite(self.chol_lambda_off_x)))
        lambda_diag_prior, lambda_off_prior = self.unc_to_nat(chol_lambda_diag_prior, chol_lambda_off_prior, unc_diag=False)

        # Lambda_y
        chol_lambda_obs = self.out_chol_lambda_y(h_y).reshape(B, num_obs, self.state_dim, self.state_dim)         # (batch_size, num_obs, state_dim, state_dim)
        lambda_obs = self.unc_to_nat(chol_lambda_obs)
        
        # Lambda = Lambda_x + Lambda_y
        lambda_diag_post = lambda_diag_prior * torch.ones([], device=self.model.device) # (batch_size, T, D, D)
        row_idx = torch.arange(B, dtype=torch.int, device=self.model.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.model.device) # (batch_size, num_obs)
        lambda_diag_post[row_idx, obs_idx] += lambda_obs
        lambda_off_post = lambda_off_prior * torch.ones([], device=self.model.device) # (batch_size, T-1, D, D)
        
        # Verify positive definite
        if not torch.all(constraints.positive_definite.check(lambda_diag_post)):
            eigvals = torch.linalg.eigh(lambda_diag_post)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_diag_post, lambda_diag_post.mT))
        
        return lambda_diag_post, lambda_off_post, (lambda_diag_prior, lambda_off_prior, lambda_obs, row_idx)

    def encode_eta(self, h_x, h_y, obs_idx, lambda_diag_prior, lambda_off_prior, lambda_obs, row_idx):
        batch_size, T, _ = h_x.shape
        loc_prior_out = self.loc_prior(h_x)
        batched_block_trid_matmul = torch.vmap(block_trid_matmul)
        eta_prior = batched_block_trid_matmul(lambda_diag_prior, lambda_off_prior,  loc_prior_out) # (batch_size, T, D)
        #eta_prior = (lambda_prior @ loc_prior_out.unsqueeze(-1)).squeeze() # (batch_size, T, D)

        loc_obs_out = self.loc_obs(h_y)
        eta_obs = (lambda_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)

        # eta = Lambda_x mu_x + Lambda_y mu_y
        #eta_post = eta_prior + eta_obs
        eta_post = eta_prior * torch.ones((batch_size, 1, 1), device=self.model.device) # (batch_size, T, D)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)

        return eta_post #, loc_prior_out, loc_obs_out

    def forward(self, batch_size=None): # sample_shape=torch.Size([])
        """
        # Sample from zero-mean Gaussian with appropriate covariance
        for t = 1,2,...,T:
            x_t = A_t*x_{t-1} + L_t*w_t    # Fix x_0=0, w_t is Dx1 vector of standard normals
        # Set appropriate mean
        x = x + mu   # Assumes x and mu are vectors/matrices of appropriately aligned size
        """
        # Sample from zero-mean Gaussian with appropriate covariance
        dist = D.multivariate_normal.MultivariateNormal(loc=torch.zeros(self.state_dim, device=self.model.device), covariance_matrix=self.sigma_cond)
        base = dist.rsample() # (batch_size, T, state_dim)
        sample_list = [base[:, 0, :]]
        for t in range(1, self.model.N):
            sample_t = base[:, t, :] + (self.dynamics[:, t-1] @ sample_list[t-1].unsqueeze(-1)).squeeze(-1)
            sample_list.append(sample_t) # (batch_size, state_dim)

        # Set means
        unconstrained_samples = torch.stack(sample_list, dim=1) + self.loc # (batch_size, T, state_dim)

        # Constrain samples, compute log_abs_det_jacobian and entropy
        #samples1 = self.transform.inv(unconstrained_samples) # (batch_size, T, state_dim)
        #log_abs_det_jacobian1 = -self.transform.log_abs_det_jacobian(samples1) # (batch_size, T, state_dim)
        
        samples, log_abs_det_jacobian = self.transform_log_abs_det_jacobian(unconstrained_samples)
        
        #print(torch.allclose(samples, samples1))
        #print(torch.allclose(log_abs_det_jacobian[:3], log_abs_det_jacobian1[:3]))
        #print(log_abs_det_jacobian.shape, log_abs_det_jacobian1.shape)

        entropy = dist.entropy() # (B, T)

        # Return (samples, log_abs_det_jacobian, entropy) of shape (B, T, D), (B, ), (B, )
        return samples, log_abs_det_jacobian.sum((-1, -2)), entropy.sum(-1)

    def transform_log_abs_det_jacobian(self, x):
        tot = 0
        for transform in self.transform:
            y = transform(x) #+ 1e-6
            tot += transform.log_abs_det_jacobian(x, y)
            x = y

        return y + 1e-6, tot

class PerfectNetwork(Network):
    def __init__(self, model, fix_obs_scale=True, transform=None):
        super().__init__(model, None, None, fix_obs_scale=fix_obs_scale, transform=transform)
        self.arg_transforms = {'chol_diag': LowerCholeskyTransform(SoftplusTransform())}

    def nat_to_unc(self, precision):
        chol_lambda = torch.linalg.cholesky(precision)
        return self.arg_transforms['chol_diag'].inv(chol_lambda)

    # Maps unconstrained Cholesky of Lambda -> Lambda (or -0.5 Lambda, if neg_half is True) 
    def unc_to_nat(self, chol_diag, chol_off=None, unc_diag=True):
        # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
        if unc_diag:
            chol_diag = self.arg_transforms['chol_diag'](chol_diag)

        # Calculate Lambda
        if chol_off is None:
            return torch.matmul(chol_diag, chol_diag.mT)            
        else:
            # chol_diag.shape == (batch_size, T, D, D) or (T, D, D)
            zeros = torch.zeros_like(chol_off[..., 0, :, :], device=self.model.device).unsqueeze(-3)
            tmp = torch.cat((zeros, torch.matmul(chol_off, chol_off.mT)), dim=-3)
            lambda_diag = torch.matmul(chol_diag, chol_diag.mT) + tmp # (T, state_dim, state_dim)
            lambda_diag = (lambda_diag + lambda_diag.mT) / 2.0
            lambda_off = torch.matmul(chol_off, chol_diag[..., :-1, :, :].mT) # (T-1, state_dim, state_dim)
            if not torch.all(constraints.positive_definite.check(lambda_diag)):
                eigvals = torch.linalg.eigh(lambda_diag)[0]
                print('lambda_diag not PD, eigvals <= 0:', eigvals[eigvals <= 0], lambda_diag[~torch.isfinite(lambda_diag)], torch.allclose(lambda_diag, lambda_diag.mT))
            assert torch.all(constraints.positive_definite.check(lambda_diag))

            return lambda_diag, lambda_off

    def encode(self, obs_features, obs_idx, theta_features):
        lambda_diag, lambda_off, lambda_tmp = self.encode_precision(theta_features, obs_features, obs_idx) # (B, T, D, D)
        eta = self.encode_eta(theta_features, obs_features, obs_idx, *lambda_tmp) # (B, T, D)

        # Map to conditional parameters
        lambda1 = torch.cat((torch.ones([], device=device) * lambda_diag[:, :-1], torch.ones([], device=device) * lambda_off.mT), dim=-1) # (B, T-1, D, 2D)
        lambda2 = torch.cat((torch.ones([], device=device) * lambda_off, torch.ones([], device=device) * lambda_diag[:, 1:]), dim=-1)     # (B, T-1, D, 2D)
        lambda_pair = torch.cat((lambda1, lambda2), dim=-2) # (B, T-1, 2D, 2D)
        eta_pair = torch.cat((torch.ones([], device=device) * eta[:, :-1], torch.ones([], device=device) * eta[:, 1:]), dim=-1) # (B, T-1, 2D)
        #print(lambda_pair.shape, eta_pair.shape) # torch.Size([150, 2, 2, 100, 4]) torch.Size([150, 100, 4])
        loc_pair = torch.linalg.solve(lambda_pair, eta_pair) # (B, T, 2D)
        
        self.loc = torch.cat((loc_pair[:, 0, :self.model.state_dim].unsqueeze(-2), loc_pair[:, :, self.model.state_dim:]), dim=-2)
        self.sigma_cond = torch.linalg.inv(lambda_diag)
        self.dynamics = -torch.matmul(self.sigma_cond[:, 1:], lambda_off)

    def encode_precision(self, features_x, features_y, obs_idx):
        B, T, _ = features_x.shape
        B, num_obs, _ = features_y.shape
        state_dim = self.state_dim

        # Lambda_x
        chol_lambda_diag_prior = features_x[:, :, state_dim:state_dim+state_dim**2].reshape(B, T, self.state_dim, self.state_dim)       # (B, T, D, D)
        chol_lambda_off_prior = features_x[:, :, state_dim+state_dim**2:].reshape(B, T, self.state_dim, self.state_dim)[:, 1:]  # (B, T-1, D, D)
        
        lambda_pair_prior = features_x[...]
        lambda_diag_prior, lambda_off_prior = self.unc_to_nat(chol_lambda_diag_prior, chol_lambda_off_prior, unc_diag=True)     # Lambda_(t, t), Lambda_(t, t-1)

        lambda_diag_prior_11 = torch.cat((lambda_pair_prior[..., 0, :state_dim, :state_dim].unsqueeze(-3),
                                          lambda_pair_prior[..., state_dim:, state_dim:]), dim=-3) # (batch_size, T, D, D)
        lambda_diag_prior_00 = torch.cat((lambda_pair_prior[..., :, :state_dim, :state_dim],
                                          lambda_pair_prior[..., -1, state_dim:, state_dim:].unsqueeze(-3)), dim=-3) # (batch_size, T, D, D)
        lambda_diag_prior_avg = (lambda_diag_prior_11 + lambda_diag_prior_00) / 2
        lambda_off_prior = lambda_pair_prior[..., state_dim:, :state_dim]

        # TODO: Undo positivity constraint
        #torch.linalg.

        # Lambda_y
        chol_lambda_obs = torch.diag_embed(torch.ones(2, device=self.model.device) * features_y[:, :, state_dim:]).reshape(B, num_obs, self.state_dim, self.state_dim)
        lambda_obs = self.unc_to_nat(chol_lambda_obs)         # (batch_size, num_obs, state_dim, state_dim)
        
        sigma_obs = features_y[...]
        cov_obs = torch.diag_embed(sigma_obs**2 * torch.ones(2))
        lambda_obs = torch.linalg.inv(cov_obs)

        # Lambda = Lambda_x + Lambda_y
        lambda_diag_post = lambda_diag_prior * torch.ones([], device=self.model.device) # (batch_size, T, D, D)
        row_idx = torch.arange(B, dtype=torch.int, device=self.model.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.model.device) # (batch_size, num_obs)
        lambda_diag_post[row_idx, obs_idx] += lambda_obs
        lambda_off_post = lambda_off_prior * torch.ones([], device=self.model.device) # (batch_size, T-1, D, D)
        
        # Verify positive definite
        if not torch.all(constraints.positive_definite.check(lambda_diag_post)):
            eigvals = torch.linalg.eigh(lambda_diag_post)[0]
            print('Sigma not PD, eigvals <= 0:', eigvals[eigvals <= 0], torch.allclose(lambda_diag_post, lambda_diag_post.mT))
        
        return lambda_diag_post, lambda_off_post, (lambda_pair_prior, lambda_obs, row_idx)

    def encode_eta(self, features_x, features_y, obs_idx, lambda_pair_prior, lambda_obs, row_idx):
        batch_size, T, _ = features_x.shape
        loc_prior = features_x[:, :, :self.state_dim] # (B, T, D)
        batched_block_trid_matmul = torch.vmap(block_trid_matmul)
        eta_prior = batched_block_trid_matmul(lambda_diag_prior, lambda_off_prior,  loc_prior) # (batch_size, T, D)
        #eta_prior = (lambda_prior @ loc_prior_out.unsqueeze(-1)).squeeze() # (batch_size, T, D)

        eta_pair_prior = torch.matmul(lambda_pair_prior, loc_pair_prior.unsqueeze(-1)).squeeze(-1)

        loc_obs = features_y[:, :, :self.state_dim]
        eta_obs = (lambda_obs @ loc_obs.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)

        # eta = Lambda_x mu_x + Lambda_y mu_y
        #eta_post = eta_prior + eta_obs
        eta_post = eta_prior * torch.ones((batch_size, 1, 1), device=self.model.device) # (batch_size, T, D)
        eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)

        return eta_post #, loc_prior_out, loc_obs_out

    def forward(self, batch_size=None):
        """
        # Sample from zero-mean Gaussian with appropriate covariance
        for t = 1,2,...,T:
            x_t = A_t*x_{t-1} + L_t*w_t    # Fix x_0=0, w_t is Dx1 vector of standard normals
        # Set appropriate mean
        x = x + mu   # Assumes x and mu are vectors/matrices of appropriately aligned size
        """
        # Sample from zero-mean Gaussian with appropriate covariance
        dist = D.multivariate_normal.MultivariateNormal(loc=torch.zeros(self.state_dim, device=self.model.device), covariance_matrix=self.sigma_cond)
        base = dist.rsample() # (batch_size, T, state_dim)
        sample_list = [base[:, 0, :]]
        for t in range(1, self.model.N):
            sample_t = base[:, t, :] + (self.dynamics[:, t-1] @ sample_list[t-1].unsqueeze(-1)).squeeze(-1)
            sample_list.append(sample_t) # (batch_size, state_dim)

        # Set means
        unconstrained_samples = torch.stack(sample_list, dim=1) + self.loc # (batch_size, T, state_dim)

        # Constrain samples, compute log_abs_det_jacobian and entropy
        #samples1 = self.transform.inv(unconstrained_samples) # (batch_size, T, state_dim)
        #log_abs_det_jacobian1 = -self.transform.log_abs_det_jacobian(samples1) # (batch_size, T, state_dim)
        
        samples, log_abs_det_jacobian = self.transform_log_abs_det_jacobian(unconstrained_samples)
        
        #print(torch.allclose(samples, samples1))
        #print(torch.allclose(log_abs_det_jacobian[:3], log_abs_det_jacobian1[:3]))
        #print(log_abs_det_jacobian.shape, log_abs_det_jacobian1.shape)

        entropy = dist.entropy() # (B, T)

        # Return (samples, log_abs_det_jacobian, entropy) of shape (B, T, D), (B, ), (B, )
        return samples, log_abs_det_jacobian.sum((-1, -2)), entropy.sum(-1)

    def transform_log_abs_det_jacobian(self, x):
        if self.transform is not None:
            tot = 0
            for transform in self.transform:
                y = transform(x) #+ 1e-6
                tot += transform.log_abs_det_jacobian(x, y)
                x = y

            return y + 1e-6, tot
        else:
            return x, torch.zeros((1, 1), device=device)