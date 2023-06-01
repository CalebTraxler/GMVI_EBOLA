import torch
from models import Model
from advi_natgrad import SoftplusInvTransform

class SIR(Model):
    def __init__(self, T, dt):
        super().__init__(T, dt, state_dim=2, obs_dim=2, transform=SoftplusInvTransform())

    def alpha(self, x, theta):
        # sde_log_prob: x.shape == (batch_size, T - 1, state_dim)
        # sample: x.shape == (batch_size, state_dim)
        s, i = x.split(1, dim=-1) # (batch_size, T - 1, 1) or (batch_size, 1)
        theta1, theta2 = theta
        return torch.cat((-theta1*s*i, theta1*s*i - theta2*i), dim=-1)

    def beta(self, x, theta):
        s, i = x.split(1, dim=-1)
        theta1, theta2 = theta #.split(1, dim=-1)
        return torch.stack((torch.cat((theta1*s*i, -theta1*s*i), dim=-1),
                            torch.cat((-theta1*s*i, theta1*s*i + theta2*i), dim=-1)), dim=-2)
