import torch
from torch import distributions as D
from models import Model
from transform import SoftplusInvTransform

class LotkaVolterra(Model):
    def __init__(self, T, dt, fix_obs_scale, min_val=1.0):
        transform = [D.transforms.AffineTransform(loc=-min_val, scale=1.0), D.transforms.SoftplusTransform(), D.transforms.AffineTransform(loc=min_val, scale=1.0)]
        super().__init__(T, dt, state_dim=2, obs_dim=2, transform=transform, fix_obs_scale=fix_obs_scale)

    def split(self, x, theta):
        # sde_log_prob: x.shape == (batch_size, T - 1, state_dim)
        # sample: x.shape == (batch_size, state_dim)
        u, v = x.split(1, dim=-1) # (batch_size, T, 1) or (batch_size, 1)
        if x.ndim >= 3 and theta.ndim == 2:
            theta1, theta2, theta3 = [tmp.unsqueeze(1) for tmp in theta[..., :3].split(1, dim=-1)] # (batch_size, 1, 1)
        else:
            theta1, theta2, theta3 = theta[..., :3].split(1, dim=-1) # (batch_size, 1) or (1, )
        return (u, v), (theta1, theta2, theta3)

    def alpha(self, x, theta):
        (u, v), (theta1, theta2, theta3) = self.split(x, theta)
        alpha = torch.cat((theta1 * u - theta2 * u * v, theta2*u*v - theta3*v), dim=-1)
        return alpha

    def beta(self, x, theta):
        (u, v), (theta1, theta2, theta3) = self.split(x, theta)
        beta = torch.stack((torch.cat((theta1*u + theta2*u*v + 1e-4, -theta2*u*v), dim=-1),
                            torch.cat((-theta2*u*v, theta3*v + theta2*u*v + 1e-4), dim=-1)), dim=-2)
        return beta
    
    def get_obs_sd(self, theta):
        return theta[..., -1]

    def obs_log_prob(self, x, y, y_idx, theta):
        # x.shape == (batch_size, T, D) or (num_samples, batch_size, T, D)
        # y.shape == (batch_size, num_obs, D) or (num_obs, D)
        # y_idx.shape == (batch_size, num_obs) or (num_obs, )
        # theta.shape == (batch_size, num_params) or (num_params, )
        #print(y.mean(-1))

        theta_obs = self.get_obs_sd(theta).reshape(-1, 1, 1) # (batch_size, 1, 1)

        # Obtain loc parameter
        if y_idx.dtype is torch.bool:
            theta_obs = (theta_obs * torch.ones_like(y))[y_idx]
            loc = x[:,y_idx]
            y = y[y_idx]
        elif y_idx.ndim > 1:
            batch_size, num_obs = y_idx.shape
            batch_idx = torch.arange(batch_size, dtype=torch.int, device=self.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device)
            loc = x[..., batch_idx, y_idx, :]
        else:
            loc = x[..., y_idx, :]
        
        # Obtain scale parameter
        obs_scale = theta_obs if self.fix_obs_scale else loc * theta_obs
        
        p_y_base = D.normal.Normal(loc=loc, scale=obs_scale)
        p_y = D.transformed_distribution.TransformedDistribution(p_y_base, self.transform)
        log_p_y_t = p_y.log_prob(y).sum(-1)

        if y_idx.dtype is torch.bool:
            out = torch.zeros_like(x[...,0])
            out[:,y_idx] = log_p_y_t
            return out.sum(-1)
        return log_p_y_t.sum(-1) #, log_p_y_t