run_name = '716_test'

import sys, os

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
batch_size = 100
infer_iters = 500
num_samples = 128
print_every = 50
single_seq = False

# load p(theta) and p(x0)
load_dir = 'data/lv/dt0-2'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
model.p_x0 = torch.load(x0_file, map_location=device)

# data_file = '{}/y_dict_test.pt'.format(load_dir)
# y_dict = torch.load(data_file, map_location=device)

# the prior on observation noise is currently mean 10 std 1.
# if we want observation noise to scale with state, we should change that.
# this changes it to mean softplus(-2) which is ~0.1
if not fix_obs_scale:
    loc = torch.tensor([-1., -6., -1., -2.]).to(device)
    covariance_matrix = torch.eye(4).to(device) * 0.1
    base_dist = D.multivariate_normal.MultivariateNormal(loc, covariance_matrix)
    model.p_theta = D.transformed_distribution.TransformedDistribution(base_dist, model.p_theta.transforms)

# # sample theta
torch.manual_seed(seed)
np.random.seed(seed)
theta, x, y, y_idx = model.sample(batch_size, theta=None, obs_rate=30., reject_fn = lambda x: x.min() < 2.)

if single_seq:
    theta = torch.tile(theta[0], (batch_size,1))
    x = torch.tile(x[0], (batch_size,1,1))
    y = torch.tile(y[0], (batch_size,1,1))
    y_idx = torch.tile(y_idx[0], (batch_size,1))

y_dict = {'theta': theta,
          'y': y,
          'y_idx': y_idx}

init_file = None
save_dir = 'results/sim/LV/{}'.format(run_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Natural Gradient Descent
infer_lr = 5e-5 * batch_size

out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file)

out_file = '{}/out_nat.pt'.format(save_dir)
torch.save(out_nat, out_file)
print('Output saved to', out_file)

# Natural Gradient Descent with Normalized Gradients
infer_lr = 1e-7 * batch_size
out_norm = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file, normalize_grads=True)

out_file = '{}/out_nat_normalized.pt'.format(save_dir)
torch.save(out_norm, out_file)
print('Output saved to', out_file)

# Regular Gradient Descent
infer_lr = 1e-10 * batch_size
out_reg = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=False,
                         num_samples_prior=num_samples_prior, init_file=init_file)

out_file = '{}/out_reg.pt'.format(save_dir)
torch.save(out_reg, out_file)
print('Output saved to', out_file)

# Regular Gradient Descent, Adam
infer_lr = 1e-6 * batch_size
out_adam = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=False,
                         num_samples_prior=num_samples_prior, init_file=init_file, automatic=True)

out_file = '{}/out_adam.pt'.format(save_dir)
torch.save(out_adam, out_file)
print('Output saved to', out_file)

plot_file = '{}/losses.png'.format(save_dir)

plt.plot(out_nat['losses'], label="natural gradient")
plt.plot(out_norm['losses'], label="natural gradient + Normalized lr")
plt.plot(out_reg['losses'], label="regular gradient")
plt.plot(out_adam['losses'], label="regular gradient + Adam")
plt.title("LV")
plt.xlabel("Optimization Step")
plt.ylabel("Loss")
plt.legend()
plt.savefig(plot_file)
