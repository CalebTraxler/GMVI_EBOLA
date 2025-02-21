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
num_samples_prior = 64
infer_iters = 1000
print_every = 50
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

from architectures.GMVI_LC_Attention_v2 import train_amortized
K = 16
infer_lr = 1e-3 # 1e-3 for single seq
infer_iters = 1000
print_every = 10
num_samples_prior = 128

torch.manual_seed(seed)
np.random.seed(seed)

out_am_seq = train_amortized(model, None, None, None, K, num_samples_prior, 
                         num_samples, infer_iters, infer_lr, print_every, 
                         old_param=True, data_file='{}/exp05_sawb_train.pt'.format(load_dir),
                         test_name=test_name, run_name='amortized_testattn_train')

# from architectures.GMVI_LC_Attention_v2 import train_amortized
# K = 16
# infer_lr = 1e-3 # 1e-3 for single seq
# infer_iters = 200
# print_every = 10
# num_samples_prior = 64

# torch.manual_seed(seed)
# np.random.seed(seed)

# out_am_seq = train_amortized(model, theta[:64], y[:64], y_idx[:64], K, num_samples_prior, 
#                          num_samples, infer_iters, infer_lr, print_every, 
#                          old_param=True,
#                          test_name=test_name, run_name='amortized_testattn')
