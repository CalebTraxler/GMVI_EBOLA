import sys, os

import torch
import numpy as np
# torch.cuda.is_available = lambda : False

from torch import distributions as D
from models import SCON
from semi_amortized_utils import *
from architectures.GMVI_analytic_init import train_analytic

# define hyperparameters

T = 365 * 24
dt = 24 * 2
obs_every = 1
obs_CO2 = False    # whether or not to use CO2 obs (True to use CO2, False o/w)
obs_error_scale = 0.05
fix_obs_scale = False
temp_ref = 283
temp_rise = 5     # High estimate of 5 celsius temperature rise by 2100. 
model_type = SCON
diffusion_type = 'SS'

model = model_type(T, dt, temp_ref, temp_rise, diffusion_type, 
                   obs_every, obs_error_scale, fix_obs_scale, obs_CO2=obs_CO2)

print('Using model', model.__class__.__name__, model.diffusion_type)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 1152

# load p(theta) and p(x0)
load_dir = 'data/scon/SCON-SS_T100_high_SOC_noise'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta, model.param_names = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
p_x0 = torch.load(x0_file, map_location=device)
model.p_x0 = D.normal.Normal(loc=p_x0.loc.double(), scale=p_x0.scale.double())
model.p_x0 = D.normal.Normal(model.p_x0.loc, model.p_x0.scale/2)

seed=4747
torch.manual_seed(seed)
np.random.seed(seed)

# sample the generative parameter and fix the observation model
theta = model.sample(1, theta=None)[0]
theta = torch.tile(theta, (batch_size, 1))

theta[:,-3:] = theta[:,-3:] * 1e-2

x, y, y_idx = model.sample(batch_size, theta=theta, obs=True)

train_batch = 1024
torch.save((theta[:train_batch], 
            x[:train_batch], 
            y[:train_batch], 
            y_idx[:train_batch]), '{}/exp03_dense_train.pt'.format(load_dir))

torch.save((theta[train_batch:], 
            x[train_batch:], 
            y[train_batch:], 
            y_idx[train_batch:]), '{}/exp03_dense_test.pt'.format(load_dir))