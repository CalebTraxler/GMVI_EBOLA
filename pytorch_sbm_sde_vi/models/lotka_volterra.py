import torch
from torch import distributions as D
from models import Model
from transform import SoftplusInvTransform

class LotkaVolterra(Model):
    def __init__(self, T, dt, min_val=1.0):
        transform = [D.transforms.AffineTransform(loc=-min_val, scale=1.0), D.transforms.SoftplusTransform(), D.transforms.AffineTransform(loc=min_val, scale=1.0)]
        super().__init__(T, dt, state_dim=2, obs_dim=2, transform=transform)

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
        theta_obs = theta[..., -1].reshape(-1, 1, 1) # (batch_size, 1, 1) or (1, 1)
        #if loc.ndim > theta_obs.ndim > 0:
        #    shape = list(theta_obs.shape) + [1] * (loc.ndim - theta_obs.ndim)
        #    theta_obs = theta_obs.reshape(shape)
        obs_scale = theta_obs if self.fix_obs_scale else loc * theta_obs
        
        #print(loc.shape, obs_scale.shape, y.shape)
        p_y_base = D.normal.Normal(loc=loc, scale=obs_scale)
        p_y = D.transformed_distribution.TransformedDistribution(p_y_base, self.transform)
        log_p_y_t = p_y.log_prob(y).sum((-1))
        if not torch.all(torch.isfinite(log_p_y_t)):
            print(torch.all(torch.isfinite(loc)), torch.all(torch.isfinite(obs_scale)), torch.all(y > 1))

        return log_p_y_t.sum(-1) #, log_p_y_t

    #def sample(self, num_samples, theta, obs_rate=None, obs_times=None, obs_idx=None, obs_scale=None,
    #           p_x0=None, verbose=False, min_x=1.0, fix_obs_scale=True):
    #    gen_obs = (obs_rate is not None) or (obs_times is not None) or (obs_idx is not None)
    #    if gen_obs:
    #        x, y, y_idx = super().sample(num_samples, theta, obs_rate=obs_rate, obs_times=obs_times, obs_idx=obs_idx, obs_scale=obs_scale, p_x0=p_x0, verbose=verbose, fix_obs_scale=fix_obs_scale)
    #    else:
    #        x = super().sample(num_samples, theta, obs_rate=obs_rate, obs_times=obs_times, obs_idx=obs_idx, obs_scale=obs_scale, p_x0=p_x0, verbose=verbose, fix_obs_scale=fix_obs_scale)
    #    # x.shape == (num_samples, T, state_dim)
    #    mask = x.min(-1).values.min(-1).values < min_x
    #    num_bad = mask.sum()
    #    while num_bad > 0:
    #        if gen_obs:
    #            x_tmp, y_tmp, y_idx_tmp = super().sample(num_bad, theta, obs_rate=obs_rate, obs_times=obs_times, obs_idx=obs_idx, obs_scale=obs_scale, p_x0=p_x0, verbose=verbose, fix_obs_scale=fix_obs_scale)
    #        else:
    #            x_tmp = super().sample(num_bad, theta, obs_rate=obs_rate, obs_times=obs_times, obs_idx=obs_idx, obs_scale=obs_scale, p_x0=p_x0, verbose=verbose, fix_obs_scale=fix_obs_scale)
    #        x[mask] = x_tmp
    #        if gen_obs:
    #            y = [y_tmp[i] if m else y[i] for i, m in enumerate(mask)]
    #            y_idx = [y_idx_tmp[i] if m else y_idx[i] for i, m in enumerate(mask)]
    #        mask = x.min(-1).values.min(-1).values < min_x
    #        num_bad = mask.sum()
#
    #    if gen_obs:
    #        return x, y, y_idx
    #    else:
    #        return x
