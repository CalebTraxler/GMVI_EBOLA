class SIR:
    def __init__(self, T, dt, state_dim, obs_dim, obs_idx):
        self.T = T
        self.dt = dt
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.obs_idx = obs_idx

    def alpha(self, x, theta):
        s, i = x.split(1, dim=-1) # (batch_size, T)
        theta1, theta2 = theta.split(1, dim=-1)
        return torch.stack((-theta1*s*i, theta1*s*i - theta2*i), dim=-1)

    def beta(self, x, theta):
        s, i = x.split(1, dim=-1) # (batch_size, T)
        theta1, theta2 = theta.split(1, dim=-1)
        return torch.stack((torch.stack((theta1*s*i, -theta1*s*i), dim=-1),
                            torch.stack((-theta1*s*i, theta1*s*i + theta2*i), dim=-1)), dim=-2)

    def sde_model(self, x, theta):
        # x.shape == (batch_size, T, state_dim), theta.shape == (batch_size, num_params)
        alpha = self.alpha(x, theta)
        beta = self.beta(x, theta)
        loc = x[:, :-1, :] + alpha * self.dt
        cov = beta * self.dt
        p_x = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov)

        # Compute log p(x|theta) = log p(x_1:T|x0, theta) + log p(x0|theta)
        ll = p_x.log_prob(x[:, 1:, :]).sum(-1)   # log p(x_1:T|x0, theta)
        ll += self.p_x0.log_prob(x[:, 0, :])     # log p(x0|theta)

        return ll

    def obs_model(self, x, theta, y):
        p_y = D.multivariate_normal.MultivariateNormal(loc=x[:, self.obs_idx, :], covariance_matrix=self.obs_cov)
        return p_y.log_prob(y)

    def sample(self, N):
        x = torch.zeros((N, self.T, self.state_dim))
        x_prev = self.p_x0.sample((N, ))
        x[:, 0, :] = x_prev
        for t in range(1, self.T + 1):
            loc = x_prev + self.alpha(x_prev, theta) * self.dt
            cov = self.beta(x_prev, theta) * self.dt
            x_prev = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov).sample()
            x[:, t, :] = x_prev

        p_y = D.multivariate_normal.MultivariateNormal(loc=x[:, self.obs_idx, :], covariance_matrix=self.obs_cov)
        y = p_y.sample()

        return x, y

    def init_post(self, num_samples):
        samples = self.sample(num_samples) # samples.shape == (batch_size, T, state_dim)
        marginal_mean = samples.mean(0)
        marginal_var = samples.var(0)
        return marginal_mean, marginal_var # (T, state_dim)