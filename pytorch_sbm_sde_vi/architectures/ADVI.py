import torch
from torch import distributions as D
from torch.distributions import constraints
from torch import nn
from torch.autograd import forward_ad as fwAD
import numpy as np
from modules import *
from transform import *
from semi_amortized_utils import *

#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ADVI(nn.Module):
    def __init__(self, transform=None): # , transform1=None, min_eps=None, max_eps=None
        super().__init__()
        self.transform = transform #IdentityTransform()
        #self.transform1 = transform1
        #self.min_eps, self.max_eps = min_eps, max_eps
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)
    
    def forward(self, batch_size):
        # Instantiate current variational distribution
        dist = self.get_dist()

        # Draw samples, compute log_abs_det_jacobian and entropy
        unconstrained_samples = dist.rsample((batch_size, ))
        samples = self.transform.inv(unconstrained_samples) # (batch_size, *param_shape)
        log_abs_det_jacobian = -self.transform.log_abs_det_jacobian(samples) # (batch_size, *param_shape)
        entropy = dist.entropy() # (*param_shape) if mean-field or (*param_shape[:-1]) if full-rank

        # Return (samples, log_abs_det_jacobian, entropy) of shape (batch_size, *param_shape), (batch_size, ), scalar
        return samples, log_abs_det_jacobian.reshape((batch_size, -1)).sum(-1), entropy.sum()

    def transform_log_abs_det_jacobian(self, x, min_val=None, max_val=None):
        if self.transform is not None:
            tot = 0
            for transform in self.transform:
                y = transform(x) #+ 1e-6
                tot += transform.log_abs_det_jacobian(x, y)
                x = y
    
            if min_val is not None or max_val is not None:
                y = straight_through(torch.clamp, y, min=min_val, max=max_val)
            
            return y, tot
        else:
            return x, torch.zeros_like(x) 
