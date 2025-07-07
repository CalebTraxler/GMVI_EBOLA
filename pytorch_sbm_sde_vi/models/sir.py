import torch
from torch import distributions as D
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
# Add the parent directory (pytorch_sbm_sde_vi) to Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
# Now your imports should work
from models.model import Model  # Note: import from models.model, not just models
from transform import SoftplusInvTransform

class SIR(Model):
    def __init__(self, T, dt, min_val=0.1):
        transform = [D.transforms.AffineTransform(loc=-min_val, scale=1.0), D.transforms.SoftplusTransform(), D.transforms.AffineTransform(loc=min_val, scale=1.0)]
        self.fix_obs_scale=True
        super().__init__(T, dt, state_dim=2, obs_dim=2, transform=transform)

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
        return torch.stack((torch.cat((theta1*s*i + 1e-4, -theta1*s*i), dim=-1),
                            torch.cat((-theta1*s*i, theta1*s*i + theta2*i), dim=-1)), dim=-2)

    
    def get_obs_sd(self, theta):
        return theta[..., -1].exp().sqrt()

    def obs_log_prob(self, x, y, y_idx, theta, scale_obs=None):
        # x.shape == (batch_size, T, D) or (num_samples, batch_size, T, D)
        # y.shape == (batch_size, num_obs, D) or (num_obs, D)
        # y_idx.shape == (batch_size, num_obs) or (num_obs, )
        # theta.shape == (batch_size, num_params) or (num_params, )
        #print(y.mean(-1))

        # Obtain loc parameter
        if y_idx.ndim > 1:
            batch_size, num_obs = y_idx.shape
            batch_idx = torch.arange(batch_size, dtype=torch.int, device=self.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device)
            loc = x[..., batch_idx, y_idx, :]
        else:
            loc = x[..., y_idx, :]
        
        # Obtain scale parameter
        _, _, obs_scale = [theta_i.unsqueeze(-1).exp() + 1e-4 for theta_i in theta.split(1, dim=-1)] # (batch_size, 1, 1)
        
        #print(loc.shape, obs_scale.shape, y.shape)
        p_y_base = D.normal.Normal(loc=loc, scale=obs_scale.sqrt())
        p_y = D.transformed_distribution.TransformedDistribution(p_y_base, self.transform)
        log_p_y_t = p_y.log_prob(y).sum((-1))
        if not torch.all(torch.isfinite(log_p_y_t)):
            print(torch.all(torch.isfinite(loc)), torch.all(torch.isfinite(obs_scale)), torch.all(y > 1))

        return log_p_y_t.sum(-1) #, log_p_y_t

#     def obs_log_prob(self, x, theta):
#         # x.shape == (num_samples, T, state_dim); state_dim: (susceptible, infectious)
#         # theta.shape == (num_samples, theta_dim); theta_dim: (log(theta1), log(theta2), log(obs_scale))
#         _, _, obs_scale = [theta_i.unsqueeze(-1).exp() + 1e-4 for theta_i in theta.split(1, dim=-1)] # (batch_size, 1, 1)
#         return D.normal.Normal(loc=x[:, self.obs_idx, 1], scale=obs_scale).log_prob(self.data).sum(-1)




###########



