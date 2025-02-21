import sys, os

import torch
import numpy as np
# torch.cuda.is_available = lambda : False

from torch import distributions as D
from models import SAWB
from semi_amortized_utils import *
from architectures.GMVI_analytic_init import train_analytic

# define hyperparameters

T = 365 * 24 * 10 #100
dt = 24 * 2
obs_every = 30
obs_CO2 = False    # whether or not to use CO2 obs (True to use CO2, False o/w)
obs_error_scale = 0.1
fix_obs_scale = False
temp_ref = 283
temp_rise = 5     # High estimate of 5 celsius temperature rise by 2100. 
model_type = SAWB
diffusion_type = 'SS'

model = model_type(T, dt, temp_ref, temp_rise, diffusion_type, 
                   obs_every, obs_error_scale, fix_obs_scale, obs_CO2=obs_CO2)

print('Using model', model.__class__.__name__, model.diffusion_type)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 128

# # load p(theta) and p(x0)
# load_dir = 'data/scon/SCON-C_T100_high_SOC_noise'

# theta_file = '{}/p_theta.pt'.format(load_dir)
# model.p_theta, model.param_names = torch.load(theta_file, map_location=device)

# x0_file = '{}/p_x0.pt'.format(load_dir)
# p_x0 = torch.load(x0_file, map_location=device)
# model.p_x0 = D.normal.Normal(loc=p_x0.loc.double(), scale=p_x0.scale.double())

seed=4700
torch.manual_seed(seed)
np.random.seed(seed)

param_names = ['u_Q_ref', 'Q', 'a_MSA', 'K_D', 'K_U', 'V_D_ref', 'V_U_ref', 'Ea_D', 'Ea_U', 
               'r_M', 'r_E', 'r_L', 's_SOC', 's_DOC', 's_MBC', 's_EEC']
model.param_names = param_names
theta_vec = torch.tensor([0.2, 0.002, 0.5, 500, 1, 0.5, 0.01, 50, 60, 
                          0.0002, 0.000005, 0.0005, 1e-6, 1e-6, 1e-6, 1e-6]).to(device)
theta_sd_vec = torch.tensor([0.1, 0.001, 0.25, 500, 1, 0.25, 0.005, 25, 30, 
                          0.0001, 0.0000025, 0.00025, 1e-6, 1e-6, 1e-6, 1e-6]).to(device)
theta_vec = theta_vec + theta_sd_vec
mean = torch.tensor([50.,  2.,  0.2, 0.1]).to(device)
scale = mean * 1e-2#torch.tensor([1e-6, 1e-6, 1e-6, 1e-6]).to(device)
model.p_x0 = D.normal.Normal(loc=mean, scale=scale)

batch_size = 128
theta = torch.tile(theta_vec, (batch_size, 1))
x, y, y_idx = model.sample(batch_size, theta=theta, obs=True)

full_y = torch.zeros(x.shape[:-1] + (y.shape[-1],), device=y.device)
full_y[:,::model.obs_every,:] = y
y_idx = torch.zeros_like(x[...,-1]).type(torch.bool)
y_idx[:,::model.obs_every] = True
y_dict = {'theta': theta,
          'y': full_y,
          'y_idx': y_idx}
x.shape, y.shape, full_y.shape

load_dir = 'data'
torch.save((theta, x, full_y, y_idx), '{}/exp05_sawb_train.pt'.format(load_dir))

seed=74
torch.manual_seed(seed)
np.random.seed(seed)

param_names = ['u_Q_ref', 'Q', 'a_MSA', 'K_D', 'K_U', 'V_D_ref', 'V_U_ref', 'Ea_D', 'Ea_U', 
               'r_M', 'r_E', 'r_L', 's_SOC', 's_DOC', 's_MBC', 's_EEC']
model.param_names = param_names
theta_vec = torch.tensor([0.2, 0.002, 0.5, 500, 1, 0.5, 0.01, 50, 60, 
                          0.0002, 0.000005, 0.0005, 1e-6, 1e-6, 1e-6, 1e-6]).to(device)
mean = torch.tensor([50.,  2.,  0.2, 0.1]).to(device)
scale = mean * 1e-2#torch.tensor([1e-6, 1e-6, 1e-6, 1e-6]).to(device)
model.p_x0 = D.normal.Normal(loc=mean, scale=scale)

batch_size = 128
theta = torch.tile(theta_vec, (batch_size, 1))
x, y, y_idx = model.sample(batch_size, theta=theta, obs=True)

full_y = torch.zeros(x.shape[:-1] + (y.shape[-1],), device=y.device)
full_y[:,::model.obs_every,:] = y
y_idx = torch.zeros_like(x[...,-1]).type(torch.bool)
y_idx[:,::model.obs_every] = True
y_dict = {'theta': theta,
          'y': full_y,
          'y_idx': y_idx}
x.shape, y.shape, full_y.shape

torch.save((theta, x, full_y, y_idx), '{}/exp05_sawb_test.pt'.format(load_dir))