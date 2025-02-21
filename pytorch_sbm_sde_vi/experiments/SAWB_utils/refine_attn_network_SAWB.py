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
obs_every = 15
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


param_names = ['u_Q_ref', 'Q', 'a_MSA', 'K_D', 'K_U', 'V_D_ref', 'V_U_ref', 'Ea_D', 'Ea_U', 
               'r_M', 'r_E', 'r_L', 's_SOC', 's_DOC', 's_MBC', 's_EEC']
model.param_names = param_names
mean = torch.tensor([50.,  2.,  0.2, 0.1]).to(device)
scale = mean * 1e-2
model.p_x0 = D.normal.Normal(loc=mean, scale=scale)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
seed = 47
num_samples_prior = 256
infer_iters = 20
print_every = 1
num_samples = 128

load_dir = 'data/sawb'

init_file = None
test_name = 'exp05_SAWB'
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

theta, x, y, y_idx = torch.load('{}/exp05_sawb_test.pt'.format(load_dir))
y_dict = {'theta': theta[:64],
          'y': y[:64],
          'y_idx': y_idx[:64]}
batch_size = theta.shape[0]

import dill 

out_am = torch.load('{}/out_amortized_testattn_train.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

batch_size = 64
theta, x, y, y_idx = theta[:batch_size], x[:batch_size], y[:batch_size], y_idx[:batch_size]

from architectures.GMVI_LC_Attention_v2 import train_refine

prior_features, obs_features = get_encoder_input(model, theta, y,
                                                 num_samples=num_samples_prior,
                                                 return_samples=True)

q_x = out_am['q_x']
q_x.encode(obs_features, y_idx, theta=prior_features)

infer_lr = 1e4
infer_iters= 5000
print_every = 100
out_refined = train_refine(q_x, device, model, infer_lr, infer_iters, y_dict, 
                 num_samples, seed=seed, print_every=print_every, 
                 nat_grad=True, lr_decay_factor=1., normalize_grads=True, 
                 train_mode=False, test_name=test_name, run_name=f'refined_attn_64')