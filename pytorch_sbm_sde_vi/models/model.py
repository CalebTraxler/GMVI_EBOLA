import torch
from torch import distributions as D

class Model:
    def __init__(self, T, dt, state_dim, obs_dim, transform):
        self.T = T
        self.dt = dt
        self.N = int(T / dt) + 1
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.transform = transform

        self.p_x0 = None
        self.init_mean = None
        self.init_stddev = None

    def load_data(self, obs_file, x0_file):
        # Load observations data
        obs_times, obs_vals, obs_cov = torch.load(obs_file)
        self.obs_idx = (obs_times / self.dt).long()
        self.obs_cov = obs_cov
        self.p_y = D.multivariate_normal.MultivariateNormal(loc=obs_vals, covariance_matrix=self.obs_cov)

        # Load p(x_0) info
        self.p_x0, self.init_mean, self.init_stddev = torch.load(x0_file)

    def load_theta(self, theta_file):
        return torch.load(theta_file)

    def sde_log_prob(self, x, theta):
        # x.shape == (batch_size, T, state_dim), theta.shape == (num_params, )
        alpha = self.alpha(x[:, :-1, :], theta)
        beta = self.beta(x[:, :-1, :], theta)
        loc = x[:, :-1, :] + alpha * self.dt
        cov = beta * self.dt
        p_x = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov)

        # Compute log p(x|theta) = log p(x_1:T|x0, theta) + log p(x0|theta)
        ll = p_x.log_prob(x[:, 1:, :]).sum(-1)   # log p(x_1:T|x0, theta)
        ll += self.p_x0.log_prob(x[:, 0, :])     # log p(x0|theta)

        return ll

    def obs_log_prob(self, x, theta):
        #p_y = D.multivariate_normal.MultivariateNormal(loc=x[:, self.obs_idx, :], covariance_matrix=self.obs_cov)
        #return p_y.log_prob(y)
        return self.p_y.log_prob(x[:, self.obs_idx, :]).sum(-1)

    def init_post(self, num_samples, theta):
        samples = self.sample(num_samples, theta) # samples.shape == (batch_size, T, state_dim)
        marginal_mean = samples.mean(0)
        marginal_std = samples.std(0)
        return marginal_mean, marginal_std # / 10.0 (T, state_dim)

    def sample(self, num_samples, theta, obs_idx=None, obs_cov=None, p_x0=None):
        if p_x0 is None:
            assert self.p_x0 is not None
        else:
            self.p_x0 = p_x0

        x = torch.zeros((num_samples, self.N, self.state_dim))
        x_prev = self.p_x0.sample((num_samples, ))
        while torch.any(x_prev <= 0):
            x_prev = self.p_x0.sample((num_samples, ))
        x[:, 0, :] = x_prev
        for t in range(1, self.N):
            loc = x_prev + self.alpha(x_prev, theta) * self.dt
            cov = self.beta(x_prev, theta) * self.dt
            x_prev = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov).sample()
            while torch.any(x_prev <= 0):
                x_prev = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov).sample()
            x[:, t, :] = x_prev

        if obs_idx is not None:
            self.obs_idx = obs_idx
            self.obs_cov = obs_cov if obs_cov is not None else torch.eye(self.state_dim)
            p_y = D.multivariate_normal.MultivariateNormal(loc=x[:, self.obs_idx, :], covariance_matrix=self.obs_cov)
            y = p_y.sample()
            return x, y
        else:
            return x  # (num_samples, T, state_dim)
