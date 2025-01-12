import sys, os
import torch
import numpy as np
from torch import distributions as D
from models import LotkaVolterra

# define hyperparameters
T = 30
dt = 0.2
c = 1.0
fix_obs_scale = False
model = LotkaVolterra(T, dt, fix_obs_scale=fix_obs_scale, min_val=c)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 1024#4096#8192

# load p(theta) and p(x0)
load_dir = 'data/lv/dt0-2'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
model.p_x0 = torch.load(x0_file, map_location=device)

seed=4700
torch.manual_seed(seed)
np.random.seed(seed)
data_file = '{}/exp04_theta_test.pt'.format(load_dir)
theta, x, y, y_idx = torch.load(data_file)
y_dict = {'theta': theta,
          'y': y,
          'y_idx': y_idx}
batch_size = theta.shape[0]

exp_name = '04exp_theta'

init_file = None
test_name = 'exp04_LVTheta'
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

mask = torch.tensor([False, False, False, True])
fix_theta = (mask, theta[0][mask])

from architectures.GMVI_LC_Attention_v2 import infer_theta 
import dill

num_samples_prior = 256
num_samples = 128

infer_iters = 200 # 150, with 50 anneal steps
infer_lr = 1e-1
print_every = 10
inner_infer_iters = 100
inner_infer_lr = 1.

q_x = torch.load(f'{save_dir}/out_amortized_attn.pt', map_location=device, pickle_module=dill)['q_x']

# out_var = infer_theta(q_x, model, y, y_idx, num_samples_prior, num_samples, infer_iters,
#                      infer_lr, print_every, inner_infer_iters, inner_infer_lr,
#                      inner_infer_iters_init=None, lr_decay_factor=1., refine=True,
#                      variational="fullrank", fix_theta=fix_theta,
#                      nat_grad=True, normalize_grads=True,
#                      test_name=test_name, run_name='theta_attn_1x0x100_anneallong_eds128')

batch_size = 128
out_var = infer_theta(q_x, model, y[:batch_size], y_idx[:batch_size], num_samples_prior, 
                      num_samples, infer_iters, infer_lr, print_every, inner_infer_iters, 
                      inner_infer_lr, inner_infer_iters_init=None, lr_decay_factor=1., 
                      refine=True, variational="fullrank", fix_theta=fix_theta, 
                      nat_grad=True, normalize_grads=True, test_name=test_name, 
                      run_name='theta_attn_1x0x100_anneallong_rds128')
