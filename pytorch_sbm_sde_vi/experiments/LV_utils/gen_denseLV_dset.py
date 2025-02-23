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
seed = 47
batch_size = 9216

# load p(theta) and p(x0)
load_dir = 'data/lv/dt0-2'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
model.p_x0 = torch.load(x0_file, map_location=device)

torch.manual_seed(seed)
np.random.seed(seed)

# sample the generative parameter and fix the observation model
theta = model.sample(1, theta=None)[0]
theta[:,-1] = 0.2
theta = torch.tile(theta, (batch_size, 1))

obs_idx = torch.ones((batch_size, model.N), dtype=bool, device=device)
x, y, y_idx = model.sample(batch_size, theta=theta, 
                           obs_rate=1., obs_idx=obs_idx, 
                           reject_fn = lambda x: x.min() < 2.)

train_batch = 8192
torch.save((theta[:train_batch], 
            x[:train_batch], 
            y[:train_batch], 
            y_idx[:train_batch]), '{}/exp01_dense_train.pt'.format(load_dir))

torch.save((theta[train_batch:], 
            x[train_batch:], 
            y[train_batch:], 
            y_idx[train_batch:]), '{}/exp01_dense_test.pt'.format(load_dir))
