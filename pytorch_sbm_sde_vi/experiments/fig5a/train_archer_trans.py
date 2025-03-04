import sys, os
import time
import torch
import numpy as np
# torch.cuda.is_available = lambda : False

from torch import distributions as D
from models import LotkaVolterra
from semi_amortized_utils import *
from architectures.GMVI_analytic_init import train_analytic

# define hyperparameters

T = 30
dt = 0.2
c = 1.0
fix_obs_scale = False
model = LotkaVolterra(T, dt, fix_obs_scale=fix_obs_scale, min_val=c)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
seed = 47
num_samples_prior = 256
infer_iters = 100 # 500
print_every = 50
num_samples = 128

# load p(theta) and p(x0)
load_dir = 'data/lv/dt0-2'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
model.p_x0 = torch.load(x0_file, map_location=device)

# Create directories for running experiments
init_file = None
test_name = 'exp01_LVDense_wt'
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# load data
torch.manual_seed(seed)
np.random.seed(seed)
data_file = '{}/exp01_dense_test.pt'.format(load_dir)
theta, x, y, y_idx = torch.load(data_file)
y_dict = {'theta': theta,
          'y': y,
          'y_idx': y_idx}
batch_size = theta.shape[0]


from architectures.GMVI_Archer import train_amortized
infer_lr = 1e-4
num_samples = 128
infer_iters = 10000
print_every = 100

out_am = train_amortized(model, None, None, None, num_samples, infer_iters, 
                         infer_lr, print_every, lds=True, transformer=True,
                         data_file='data/lv/dt0-2/exp01_dense_train.pt', 
                         test_name=test_name, run_name='archer_trans')

from architectures.GMVI_Archer import train_amortized
infer_lr = 0.
num_samples = 128
infer_iters = 0
print_every = 100

out_am = train_amortized(model, theta, y, y_idx, num_samples, infer_iters, 
                         infer_lr, print_every, lds=True, transformer=True,
                         init_file = 'results/sim/exp01_LVDense_wt/out_archer_trans.pt',
                         test_name=test_name, run_name='archer_trans_test')