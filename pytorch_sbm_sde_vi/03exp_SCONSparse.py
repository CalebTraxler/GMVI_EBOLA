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

num_samples_prior = 128
infer_iters = 300
num_samples = 128
print_every = 50
seed = 47

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# load p(theta) and p(x0)
load_dir = 'data/scon/SCON-SS_T100_high_SOC_noise'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta, model.param_names = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
p_x0 = torch.load(x0_file, map_location=device)
model.p_x0 = D.normal.Normal(loc=p_x0.loc.double(), scale=p_x0.scale.double())

# Create directories for running experiments
init_file = None
test_name = 'exp03_SCONSparse'
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# load data
torch.manual_seed(seed)
np.random.seed(seed)
data_file = '{}/exp03_dense_test.pt'.format(load_dir)
theta, x, y, y_idx = torch.load(data_file)
y_dict = {'theta': theta,
          'y': y,
          'y_idx': y_idx}
batch_size = theta.shape[0]


### nat grad
# infer_lr = 1e-2 * batch_size

# out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
#                          seed=seed, print_every=print_every, nat_grad=True,
#                          num_samples_prior=num_samples_prior, init_file=init_file,
#                          test_name=test_name, run_name='natgrad')

# ### nat normalized
# infer_lr = 1e2
# out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
#                          seed=seed, print_every=print_every, nat_grad=True,
#                          num_samples_prior=num_samples_prior, init_file=init_file,
#                          normalize_grads=True, test_name=test_name, run_name='natgrad_normalized')

# ### Bamler & Mandt
# infer_lr = 1e-2
# out_adam_chol_mu = train_analytic(
#     device, model, infer_lr, infer_iters, y_dict, num_samples,
#     seed=seed, print_every=print_every, nat_grad=False, 
#     optimize_natparams=False, optimize_mu=True,
#     num_samples_prior=num_samples_prior, init_file=init_file, automatic=True,
#     test_name=test_name, run_name='adam_chol_mu')

# ### attention amortized
# from architectures.GMVI_LC_Attention_v2 import train_amortized
# K = 16
# infer_lr = 1e-4 # 1e-3 for single seq
# infer_iters = 1000
# num_samples = 128

# out_am_seq = train_amortized(model, None, None, None, K, num_samples_prior, 
#                          num_samples, infer_iters, infer_lr, print_every, 
#                          old_param=True, data_file='{}/exp03_dense_train.pt'.format(load_dir),
#                          test_name=test_name, run_name='amortized_attn')


### Amortized refinement
import dill
out_am = torch.load('{}/out_amortized_attn.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

from architectures.GMVI_LC_Attention_v2 import train_refine

q_x = copy.deepcopy(out_am['q_x'])
prior_features, obs_features = get_encoder_input(model, theta, y,
                                                 num_samples=num_samples_prior,
                                                 return_samples=True)
q_x.encode(obs_features, y_idx, theta=prior_features)

infer_lr = 1e2
out_refined = train_refine(q_x, device, model, infer_lr, infer_iters, y_dict, 
                 num_samples, seed=seed, print_every=print_every, 
                 nat_grad=True, lr_decay_factor=1., normalize_grads=True, 
                 train_mode=False, test_name=test_name, run_name='refined_attn')

### Archer
# from architectures.GMVI_Archer import train_amortized
# infer_lr = 1e-3???
# infer_iters = 8192
# num_samples = 128

# out_am = train_amortized(model, None, None, None, num_samples, infer_iters, 
#                          infer_lr, print_every, lds=False, 
#                          data_file='data/lv/dt0-2/exp02_sparse_train.pt',
#                          test_name=test_name, run_name='archer_non_lds')

# from architectures.GMVI_Archer import train_amortized
# infer_lr = 1e-3???
# infer_iters = 8192
# num_samples = 128

# out_am = train_amortized(model, None, None, None, num_samples, infer_iters, 
#                          infer_lr, print_every, lds=True, 
#                          data_file='data/lv/dt0-2/exp02_sparse_train.pt',
#                          test_name=test_name, run_name='archer_lds')
