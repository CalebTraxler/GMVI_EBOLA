import torch
from torch import nn
from torch import distributions as D

class Model(nn.Module):
    def __init__(self, T, dt, state_dim, obs_dim, transform, p_x0=None, p_theta=None, fix_obs_scale=None):
        super().__init__()
        self.T = T
        self.dt = dt
        self.N = int(T / dt) + 1
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.transform = transform

        self.p_x0 = p_x0
        self.p_theta = p_theta
        self.fix_obs_scale = fix_obs_scale

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        self.weight_obs = torch.eye(self.state_dim).to(self.device)

    # Should load_data and load_theta be one function?
    def load_data(self, files): # self, obs_file, x0_file, init_file, theta_file
        obs_file, theta_file, x0_file, init_params_file = files
        
        # Load observations data
        obs_times, obs_vals, obs_cov = torch.load(obs_file)
        self.obs_times = obs_times
        self.data = obs_vals
        self.obs_idx = (obs_times / self.dt).long()
        self.obs_cov = obs_cov
        self.p_y = D.multivariate_normal.MultivariateNormal(loc=obs_vals, covariance_matrix=self.obs_cov)

        # Load p(x_0) and q(x) init info
        self.p_x0 = torch.load(x0_file)

        # Load q(x) initial variational parameters
        init_x_params = torch.load(init_params_file) if init_params_file is not None else None

        # Load theta
        init_theta_params = torch.load(theta_file)

        return init_x_params, init_theta_params

    def theta_log_prob(self, theta): # theta.shape == (num_samples, num_params)
        return self.p_theta.log_prob(theta)

    def sde_log_prob(self, x, theta):
        # x.shape == (batch_size, T, state_dim), theta.shape == (num_params, )
        alpha = self.alpha(x[..., :-1, :], theta)
        beta = self.beta(x[..., :-1, :], theta)
        loc = x[..., :-1, :] + alpha * self.dt
        cov = beta * self.dt #+ torch.eye(self.state_dim) * 1e-4
        x_base = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov)
        x_dist = D.transformed_distribution.TransformedDistribution(x_base, self.transform)

        # Compute log p(x|theta) = log p(x_1:T|x0, theta) + log p(x0|theta)
        ll = x_dist.log_prob(x[..., 1:, :])     # log p(x_1:T|x0, theta), (num_samples, T - 1)
        x0_dist = D.transformed_distribution.TransformedDistribution(self.p_x0, self.transform)
        ll0 = x0_dist.log_prob(x[..., 0, :])     # log p(x0|theta), (num_samples, )
        if ll0.ndim == ll.ndim:
            ll0 = ll0.sum(-1)

        return ll.sum(-1) + ll0 #, ll_t

    def sde_dist(self, x, theta):
        # x.shape == (batch_size, T, state_dim), theta.shape == (num_params, )
        alpha = self.alpha(x[..., :-1, :], theta)
        loc_x1 = x[..., :-1, :] + alpha * self.dt
        loc_x0 = self.p_x0.loc * torch.ones((loc_x1.shape[0], 1, 1), device=self.device)
        loc = torch.cat((loc_x0, loc_x1), dim=1)

        beta = self.beta(x[..., :-1, :], theta)
        cov_x1 = beta * self.dt
        cov_x0 = self.p_x0.covariance_matrix * torch.ones((cov_x1.shape[0], 1, 1, 1), device=self.device)
        cov = torch.cat((cov_x0, cov_x1), dim=1) #+ torch.eye(self.state_dim) * 1e-4
        
        x_base = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov)
        x_dist = D.transformed_distribution.TransformedDistribution(x_base, self.transform)

        return x_dist

    def obs_log_prob(self, x, theta):
        return self.p_y.log_prob(x[:, self.obs_idx, :]).sum(-1)

    def init_post(self, num_samples, theta):
        print('Drawing prior samples to init q(x)')
        samples = self.sample(num_samples, theta) # samples.shape == (batch_size, T, state_dim)
        marginal_mean = samples.mean(0)
        marginal_std = samples.std(0)
        return marginal_mean, marginal_std / 2.0 # / 10.0 (T, state_dim)

        # Init mean w/ linear interpolation of observations
        #end_times = torch.cat((model.obs_times[1:], torch.tensor([model.N])))
        #obs_every = ((end_times - model.obs_times) / model.dt).long()
        #start = model.data.repeat_interleave(obs_every, dim=1)[:, :self.state_dim]
        #end = torch.cat((model.data[1:, :], model.data[-1, :].unsqueeze(0))).repeat_interleave(obs_every, dim=1)[:, :self.state_dim]
        #weight = torch.cat([torch.tensor(np.linspace(0, 1, t, endpoint=False), dtype=torch.float) for t in obs_every])
        #mean_init = (start + weight * (end - start)).T # (T, state_dim)
        #assert mean_init.shape == (T, state_dim)

        # Init w/ diagonal Gaussian posterior
        #samples = self.sample(num_samples, theta) # samples.shape == (batch_size, T, state_dim)
        #mean_x = samples.mean(0)
        #var_x = samples.var(0)
        #var_y = torch.diag(self.obs_cov)

        ## Precision or covariance
        #tmp = 
        #precision_init = 1.0 / var_x + 1.0 / var_y
        #cov_init = 1.0 / precision_init

        ## Mu or eta
        #tmp = torch.zeros((self.N, self.state_dim))
        #tmp[self.obs_idx] = precision_y * self.data
        #eta_init = lambda_diag_x * mean_x + tmp

        ## Init covariance w/ diagonal Gaussian posterior
        #samples = self.sample(num_samples, theta) # samples.shape == (batch_size, T, state_dim)
        #var_x = samples.var(0)
        #var_y = torch.diag(self.obs_cov)
        #var_init = (var_x * var_y) / (var_x + var_y)
        #
        #return mean_init, var_init # / 10.0 (T, state_dim)

    def sample(self, num_samples, theta, p_x0=None,
               obs_rate=None, obs_times=None, obs_idx=None, fix_obs_scale=None, reject_fn=None):
        if p_x0 is None:
            assert self.p_x0 is not None
        else:
            self.p_x0 = p_x0

        if fix_obs_scale is None:
            assert self.fix_obs_scale is not None
        else:
            self.fix_obs_scale = fix_obs_scale

        all_theta = None
        init_theta = theta
        all_x = torch.zeros((num_samples, self.N, self.state_dim), device=self.device)
        if obs_idx is None:
            all_y_idx = torch.zeros_like(all_x[...,0]).bool()
            y_idx_static = False
        else:
            all_y_idx = obs_idx
            y_idx_static = True
        all_y = torch.zeros_like(all_x)

        rejected = torch.ones(num_samples).to(all_x.device).bool()
        num_samples = rejected.sum()
        if reject_fn is None:
            reject_fn = lambda x: False

        while num_samples > 0:
            if init_theta is None:
                theta = self.p_theta.sample((num_samples, )).to(self.device)
            else:
                theta = init_theta[rejected]

            # Generate latent states
            x = torch.zeros_like(all_x[rejected])
            x_dist = D.transformed_distribution.TransformedDistribution(self.p_x0, self.transform)
            x_prev = x_dist.sample((num_samples, )).to(self.device)
            x[:, 0, :] = x_prev
            for t in range(1, self.N):
                x_prev = x_prev.unsqueeze(1)
                loc = x_prev + self.alpha(x_prev, theta) * self.dt
                cov = self.beta(x_prev, theta) * self.dt
                x_base = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov)
                x_dist = D.transformed_distribution.TransformedDistribution(x_base, self.transform)
                x_prev = x_dist.sample().to(self.device)[:,0]
                x[:, t, :] = x_prev

            y = None
            # Generate observations
            if obs_rate is not None:

                # Generate observation times ~ Poisson
                dist = D.poisson.Poisson(torch.tensor(obs_rate))
                tmp = (dist.sample((num_samples, self.N)) + 1).cumsum(dim=-1).int()

                # initialize masked obsevation tensors
                y_idx = torch.zeros_like(all_y_idx[rejected]).bool()
                y = torch.zeros_like(all_y[rejected])
                tmp_rejected = torch.zeros_like(rejected[rejected]).bool()
                theta_obs = self.get_obs_sd(theta)

                # Construct observation mask and compute observations for each sequence
                for i in range(num_samples):
                    tmp[i][tmp[i] >= self.N] = tmp[i,0] # exclude observations past time horizon
                    y_idx[i][tmp[i]] = True # update observation times
                    
                    if y_idx_static:
                        y_idx = torch.ones_like(y_idx).bool()

                    # Generate y
                    loc = x[i][y_idx[i]]
                    sigma_y = theta_obs[i] if theta_obs.ndim > 0 else theta_obs
                    scale = sigma_y if self.fix_obs_scale else loc * sigma_y
                    p_y_base = D.normal.Normal(loc=loc, scale=scale)
                    p_y = D.transformed_distribution.TransformedDistribution(p_y_base, self.transform)
                    y_sample = p_y.sample().to(self.device) + 1e-6
                    y[i][y_idx[i]] = y_sample

                    # reject if first observation is past time horizon, or if reject_fn is triggererd
                    tmp_rejected[i] = (tmp[i,0] >= self.N) or reject_fn(y[i][y_idx[i]]) or reject_fn(x[i])

#             elif obs_times is not None:
#                 obs_idx = [(row / self.dt).long() for row in obs_times]
#             elif obs_idx is not None:
#                 obs_idx = obs_idx
#             else:
#                 obs_idx = None

#             if obs_idx is not None:
#                 theta_obs = self.get_obs_sd(theta)

#                 # Sample y
#                 y = []
#                 for i, y_idx in enumerate(obs_idx):
#                     loc = x[i, y_idx, :]
#                     sigma_y = theta_obs[i] if theta_obs.ndim > 0 else theta_obs
#                     scale = sigma_y if self.fix_obs_scale else loc * sigma_y
#                     p_y_base = D.normal.Normal(loc=loc, scale=scale)
#                     p_y = D.transformed_distribution.TransformedDistribution(p_y_base, self.transform)
#                     y_sample = p_y.sample().to(self.device) + 1e-6
#                     y.append(y_sample) # (num_obs, obs_dim)
#                 y, y_idx = torch.stack(y), torch.stack(obs_idx)
#                 tmp_rejected = torch.zeros_like(rejected[rejected]).bool()
#                 for i in range(num_samples):
#                     tmp_rejected[i] = reject_fn(y[i]) or reject_fn(x[i])

            if all_theta is None:
                all_theta = theta
            else:
                all_theta[rejected] = theta
            all_x[rejected] = x
            if y is not None:
                all_y_idx[rejected] = y_idx
                all_y[rejected] = y
            else:
                tmp_rejected = torch.zeros_like(rejected[rejected]).bool()
                for i in range(num_samples):
                    tmp_rejected[i] = reject_fn(x[i])

            rejected[rejected.clone()] = tmp_rejected
            num_samples = rejected.sum()
#             print(torch.where(rejected))

        out = []
        if init_theta is None:
            out.append(all_theta)
        out.append(all_x)
        if y is not None:
            out.extend([all_y, all_y_idx])
        return out
