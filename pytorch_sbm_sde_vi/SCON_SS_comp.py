test_name = 'SCON-SS/728_test'

import sys, os

import torch
import numpy as np
# torch.cuda.is_available = lambda : False

from torch import distributions as D
from models import SCON
from semi_amortized_utils import *
from architectures.GMVI_analytic_init import train_analytic

# define hyperparameters

T = 100
dt = 1.0
obs_every = 5
obs_CO2 = False    # whether or not to use CO2 obs (True to use CO2, False o/w)
obs_error_scale = 0.02
fix_obs_scale = False
temp_ref = 283
temp_rise = 5     # High estimate of 5 celsius temperature rise by 2100. 
model_type = SCON
diffusion_type = 'SS'

model = model_type(T, dt, temp_ref, temp_rise, diffusion_type, 
                   obs_every, obs_error_scale, fix_obs_scale, obs_CO2=obs_CO2)

print('Using model', model.__class__.__name__, model.diffusion_type)

seed = 47
device = 'cuda' if torch.cuda.is_available() else 'cpu'
num_samples_prior = 10
batch_size = 64
infer_iters = 500
num_samples = 32
print_every = 50

# load p(theta) and p(x0)
load_dir = 'data/scon/SCON-SS_T100_high_SOC_noise'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta, model.param_names = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
p_x0 = torch.load(x0_file, map_location=device)
model.p_x0 = D.normal.Normal(loc=p_x0.loc.double(), scale=p_x0.scale.double())

# sample theta, x and y
torch.manual_seed(seed)
np.random.seed(seed)
theta, x, y, y_idx = model.sample(batch_size, theta=None, obs=True)

y_dict = {'theta': theta,
          'x': x,
          'y': y,
          'y_idx': y_idx}

# Alternatively you can save or load pre-configured samples
# data_file = '{}/y_dict_test.pt'.format(load_dir)
# torch.save(y_dict, data_file)
# y_dict = torch.load(data_file, map_location=device)

init_file = None

# Natural Gradient Descent
infer_lr = 1e-2 * batch_size

out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         test_name=test_name, run_name='nat')

# Natural Gradient Descent with Normalized Gradients
infer_lr = 4. * batch_size
out_norm = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file, normalize_grads=True,
                         lr_decay_factor=1/10., test_name=test_name, run_name='nat_normalized')

# Regular Gradient Descent
infer_lr = 2e-6 * batch_size
out_reg = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=False,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         test_name=test_name, run_name='reg')

# Regular Gradient Descent, Adam
infer_lr = 2e-6 * batch_size
out_adam = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=False,
                         num_samples_prior=num_samples_prior, init_file=init_file, automatic=True,
                         test_name=test_name, run_name='adam')

# Regular Gradient Descent, Adam, Cholesky eta
infer_lr = 2e-6 * batch_size
out_adam_chol_eta = train_analytic(
    device, model, infer_lr, infer_iters, y_dict, num_samples,
    seed=seed, print_every=print_every, nat_grad=False, 
    optimize_natparams=False, optimize_mu=False,
    num_samples_prior=num_samples_prior, init_file=init_file, automatic=True,
    test_name=test_name, run_name='adam_chol_eta')

# Regular Gradient Descent, Adam, Cholesky mu
infer_lr = 5e-5 * batch_size
out_adam_chol_mu = train_analytic(
    device, model, infer_lr, infer_iters, y_dict, num_samples,
    seed=seed, print_every=print_every, nat_grad=False, 
    optimize_natparams=False, optimize_mu=True,
    num_samples_prior=num_samples_prior, init_file=init_file, automatic=True,
    test_name=test_name, run_name='adam_chol_mu')

save_dir = './results/sim/{}'.format(test_name)
plot_file = '{}/losses.png'.format(save_dir)
plt.figure(figsize=(10, 6))
plt.plot(out_nat['losses'], label="natural gradient")
plt.plot(out_norm['losses'], label="natural gradient + Normalized lr")
plt.plot(out_reg['losses'], label="regular gradient")
plt.plot(out_adam['losses'], label="regular gradient + Adam")
plt.plot(out_adam_chol_eta['losses'], label=r"regular gradient + Adam + Cholesky $\eta$")
plt.plot(out_adam_chol_mu['losses'], label=r"regular gradient + Adam + Cholesky $\mu$")
plt.title("SCON-SS")
plt.xlabel("Optimization Step")
plt.ylabel("Loss")
plt.legend()
plt.savefig(plot_file)
