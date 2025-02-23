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


print("Generating Test set")
theta = model.sample(1, theta=None)[0]
theta[:,-1] = 0.2
theta = torch.tile(theta, (batch_size, 1))

obs_idx = torch.ones((batch_size, model.N), dtype=bool, device=device)
x, y, y_idx = model.sample(batch_size, theta=theta, obs_rate=5.,
                           reject_fn = lambda x: x.min() < 2.)

torch.save((theta, x, y, y_idx), '{}/exp04_theta_test.pt'.format(load_dir))

print("Generating Train set")
batch_size = 128
num_batches = 64

theta = model.sample(num_batches, theta=None, obs_rate=5., 
                     reject_fn = lambda x: x.min() <  2.)[0]
test_theta = theta.repeat_interleave(batch_size, dim=0)
test_theta[:,-1] = 0.2
x, y, y_idx = model.sample(batch_size * num_batches, theta=test_theta, 
                           obs_rate=5., reject_fn = lambda x: x.min() < 2.)

torch.save((test_theta, x, y, y_idx), '{}/exp04_theta_train.pt'.format(load_dir))
