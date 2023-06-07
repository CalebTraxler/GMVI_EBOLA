import torch
from torch import distributions as D
from models import Model
from advi_natgrad import SoftplusInvTransform

class SIR(Model):
    def __init__(self, T, dt):
        super().__init__(T, dt, state_dim=2, obs_dim=2, transform=SoftplusInvTransform())

    def load_data(self, files):
        obs_file, theta_file, x0_file, init_file = files

        # Load observations data
        obs_times, obs_vals = torch.load(obs_file)
        self.obs_times = obs_times
        self.data = obs_vals
        self.obs_idx = (obs_times / self.dt).long()

        # Load p(x_0) and q(x) init info
        self.p_x0 = torch.load(x0_file) 
        init_x_params = torch.load(init_file)

        # Load p(theta) and q(theta) init info
        init_theta_params = torch.load(theta_file)
        #loc = init_theta_params['init_loc']
        #scale = init_theta_params['init_scale']
        #self.p_theta = D.normal.Normal(loc=loc, scale=scale)

        return init_x_params, init_theta_params

    def alpha(self, x, theta):
        # sde_log_prob: x.shape == (batch_size, T - 1, state_dim)
        # sample: x.shape == (batch_size, state_dim)
        #s, i = [x_i.squeeze(-1) for x_i in x.split(1, dim=-1)] # (batch_size, T - 1, 1) or (batch_size, 1)
        #theta1, theta2, _ = [theta_i.squeeze(-1).exp() for theta_i in theta.split(1, dim=-1)] # (batch_size, 1)
        s, i = x.split(1, dim=-1) # (batch_size, T - 1, 1)
        theta1, theta2, _ = [theta_i.unsqueeze(-1).exp() + 1e-4 for theta_i in theta.split(1, dim=-1)] # (batch_size, 1, 1)
        return torch.cat((-theta1*s*i, theta1*s*i - theta2*i), dim=-1)

    def beta(self, x, theta):
        # x.shape == (batch_size, T - 1, state_dim) or (batch_size, state_dim)
        # theta.shape == (batch_size, num_params) or (num_params)
        #s, i = [x_i.squeeze(-1) for x_i in x.split(1, dim=-1)]
        #theta1, theta2, _ = [theta_i.squeeze(-1).exp() for theta_i in theta.split(1, dim=-1)] # (batch_size, 1)
        s, i = x.split(1, dim=-1) # (batch_size, T - 1, 1)
        theta1, theta2, _ = [theta_i.unsqueeze(-1).exp() + 1e-4 for theta_i in theta.split(1, dim=-1)] # (batch_size, 1, 1)
        return torch.stack((torch.cat((theta1*s*i, -theta1*s*i), dim=-1),
                            torch.cat((-theta1*s*i, theta1*s*i + theta2*i), dim=-1)), dim=-2)

    def obs_log_prob(self, x, theta):
        # x.shape == (num_samples, T, state_dim); state_dim: (susceptible, infectious)
        # theta.shape == (num_samples, theta_dim); theta_dim: (log(theta1), log(theta2), log(obs_scale))
        _, _, obs_scale = [theta_i.unsqueeze(-1).exp() + 1e-4 for theta_i in theta.split(1, dim=-1)] # (batch_size, 1, 1)
        return D.normal.Normal(loc=x[:, self.obs_idx, 1], scale=obs_scale).log_prob(self.data).sum(-1)
