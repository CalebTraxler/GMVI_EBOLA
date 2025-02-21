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
infer_iters = 500
print_every = 50
num_samples = 128

load_dir = 'data'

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

### nat grad
infer_lr = 1e-4 * batch_size
out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         normalize_grads=False, debug_mode=True, test_name=test_name,
                         run_name='natgrad_worseinit')

### nat normalized
infer_lr = 1e5
out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         normalize_grads=True, debug_mode=True, test_name=test_name, run_name='norm_worseinit') # vs 3

infer_lr = 1e-5 * batch_size
out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         normalize_grads=False, optimize_constrained=True, debug_mode=True, 
                         test_name=test_name, run_name='constrained_worseinit') # vs 3


### adam
infer_lr = 1e-3
out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=False,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         normalize_grads=False, automatic=True, test_name=test_name, 
                         debug_mode=True, run_name='adam_worseinit')

# adam + nat
infer_lr = 1e-4
out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         normalize_grads=False, automatic=True, test_name=test_name, 
                         debug_mode=True, run_name='adam_plusnat_worseinit_e4')

