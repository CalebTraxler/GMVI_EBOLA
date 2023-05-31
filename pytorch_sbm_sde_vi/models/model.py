class Model:
    def __init__(self, T, dt, state_dim, obs_dim, transform):
        self.T = T
        self.dt = dt
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.transform = transform

    def sde_log_prob(self, x, theta):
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

    def init_post(self, num_samples, theta):
        samples = self.sample(num_samples, theta, obs=False) # samples.shape == (batch_size, T, state_dim)
        marginal_mean = samples.mean(0)
        marginal_std = samples.std(0)
        return marginal_mean, marginal_std/10.0 # (T, state_dim)