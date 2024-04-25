import torch
from torch import distributions as D
from models import Model

class ToyMixture(Model):
    def __init__(self, T, dt):
        super().__init__(T, dt, state_dim=2, obs_dim=2, transform=None)
        self.p_x0 = None
        self.fix_obs_scale = False

    def sample(self, num_samples, theta, num_obs=0):
        # Sample theta
        if theta is None:
            theta = self.p_theta.sample((num_samples, ))
            mu_x0 = theta[:, :2]                 # (B, D)
            mu_x1 = theta[:, 2:4]                # (B, D)
            sigma_x0 = torch.eye(self.state_dim) # (D, D)
            sigma_x1 = theta[:, -1].unsqueeze(-1).diag_embed(-1) + torch.eye(self.state_dim)  # (B, D, D)
            theta = [mu_x0, sigma_x0, mu_x1, sigma_x1]

        # Generate latent states
        b = self.p_b.sample((num_samples, self.N, 1))
        x0 = D.multivariate_normal.MultivariateNormal(loc=mu_x0, scale_tril=sigma_x0).sample((self.N, )).permute((1, 0, 2)) # (num_samples, N, D)
        x1 = D.multivariate_normal.MultivariateNormal(loc=mu_x1, scale_tril=sigma_x1).sample((self.N, )).permute((1, 0, 2)) # (num_smaples, N, D)
        x = b * x1 + (1-b) * x0 # (num_samples, N, D)

        # Generate observations
        if num_obs > 0:
            y_idx = torch.multinomial(torch.ones(self.N), num_obs, replacement=False) # (num_obs, )
            x_obs = x[:, y_idx] # (num_samples, num_obs)
            y = D.normal.Normal(loc=x_obs, scale=torch.abs(x_obs) * self.sigma_y).sample() # (num_samples, num_obs)

        return theta, x, y, y_idx

    def prior_log_prob(self, theta, x): # x.shape == (B, T, D)
        mu_x0, sigma_x0, mu_x1, sigma_x1 = theta # (B, D), (D, D), (B, D), (B, D, D)
        log_prob0 = D.multivariate_normal.MultivariateNormal(loc=mu_x0.unsqueeze(-2), scale_tril=sigma_x0).log_prob(x)
        log_prob0 += torch.log(1 - self.p_b.probs)
        log_prob1 = D.multivariate_normal.MultivariateNormal(loc=mu_x1.unsqueeze(-2), scale_tril=sigma_x1.unsqueeze(-3)).log_prob(x)
        log_prob1 += torch.log(self.p_b.probs)
        return torch.logsumexp(torch.stack((log_prob0, log_prob1), dim=0), dim=0)

    def obs_log_prob(self, theta, x, y, y_idx):
        x_obs = x[:, y_idx] # (num_samples, num_obs)
        #loc = x_obs
        #scale = torch.abs(x_obs) * self.sigma_y
        p_y = D.normal.Normal(loc=x_obs, scale=torch.abs(x_obs) * self.sigma_y)
        return p_y.log_prob(y).sum(-1)

    def pretrain_loss(self, theta, x, y, q_x, y_idx):
        # E[log p(x) - log q(x)]
        log_p_x = self.prior_log_prob(theta, x)
        neg_entropy = q_x.log_prob(x)
        kl = -log_p_x + neg_entropy

        # E[log p(y|x)]
        obs_log_prob = self.obs_log_prob(theta, x, y, y_idx)
        
        # Verify shapes
        batch_size, T, _ = x.shape
        num_obs = y.shape[1]
        assert kl.shape == (batch_size, T) and obs_log_prob.shape == (batch_size, num_obs)

        return (kl.sum(-1) - obs_log_prob.sum(-1)).mean()

"""
TODO:
- experiment_toy_pretrain.py
  - obs_features > (y, sigma_y)
  - prior_features > (mu_x0, sigma_x0, mu_x1, sigma_x1)
- self.p_x0, self.p_theta, self.fix_obs_scale
- net.obs_log_prob
"""