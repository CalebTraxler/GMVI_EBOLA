import torch
from models import Model
from advi_natgrad import SoftplusInvTransform

class LotkaVolterra(Model):
    def __init__(self, T, dt):
        super().__init__(T, dt, state_dim=2, obs_dim=2, transform=SoftplusInvTransform())

    def alpha(self, x, theta):
        # sde_log_prob: x.shape == (batch_size, T - 1, state_dim)
        # sample: x.shape == (batch_size, state_dim)
        u, v = x.split(1, dim=-1) # (batch_size, T, 1) or (batch_size, 1)
        theta1, theta2, theta3 = theta
        alpha = torch.cat((theta1 * u - theta2 * u * v, theta2*u*v - theta3*v), dim=-1)
        return alpha

    def beta(self, x, theta):
        u, v = x.split(1, dim=-1) # (batch_size, T, 1) or (batch_size, 1)
        theta1, theta2, theta3 = theta
        beta = torch.stack((torch.cat((theta1*u + theta2*u*v, -theta2*u*v), dim=-1),
                            torch.cat((-theta2*u*v, theta3*v + theta2*u*v), dim=-1)), dim=-2)
        return beta
