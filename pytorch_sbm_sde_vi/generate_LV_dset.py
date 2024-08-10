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
batch_size = 8192

# load p(theta) and p(x0)
load_dir = 'data/lv/dt0-2'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
model.p_x0 = torch.load(x0_file, map_location=device)

if not fix_obs_scale:
    loc = torch.tensor([-1., -6., -1., -2.]).to(device)
    covariance_matrix = torch.eye(4).to(device) * 0.1
    base_dist = D.multivariate_normal.MultivariateNormal(loc, covariance_matrix)
    model.p_theta = D.transformed_distribution.TransformedDistribution(base_dist, model.p_theta.transforms)

print("Generating Train set")
torch.manual_seed(seed)
np.random.seed(seed)
theta, x, y, y_idx = model.sample(batch_size, theta=None, obs_rate=20., reject_fn = lambda x: x.min() < 5.)

torch.save((theta, x, y, y_idx), '{}/y_dict_train.pt'.format(load_dir))

print("Generating Test set")
test_batch_size = 16
torch.manual_seed(seed * 101)
np.random.seed(seed * 101)
theta = model.sample(test_batch_size, theta=None, obs_rate=20., reject_fn = lambda x: x.min() < 5.)[0]
test_theta = theta.repeat_interleave(32, dim=0)
x, y, y_idx = model.sample(test_theta.shape[0], theta=test_theta, obs_rate=20., reject_fn = lambda x: x.min() < 5.)

torch.save((test_theta, x, y, y_idx), '{}/y_dict_test.pt'.format(load_dir))
