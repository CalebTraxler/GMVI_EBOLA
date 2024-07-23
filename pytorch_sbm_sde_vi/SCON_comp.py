import sys, os
import argparse
import torch
import numpy as np
import dill
# torch.cuda.is_available = lambda : False
import time
from torch import distributions as D
from models import SCON
from semi_amortized_utils import *
from architectures.GMVI_analytic_init import train_analytic

parser = argparse.ArgumentParser(description ='compare methods for SCON model')
parser.add_argument('--diffusion_type', dest ='diffusion_type', 
                    action ='store', choices = {'C', 'SS'},
                    default ='C', 
                    help =('diffusion type (C or SS). Diffusion type C '
                           'corresponds to C or CO2 observations.'))
parser.add_argument('--obs_CO2', dest ='obs_CO2', 
                    action ='store_true', 
                    help ='whether or not to use CO2 obs (True to use CO2, False o/w)'
                    '. Set false if diffusion_type is SS.')
parser.add_argument('--run_name', dest ='run_name', 
                    action ='store', 
                    default ='', 
                    help ='run name for saving results.')
args = parser.parse_args()


if args.diffusion_type == 'SS':
    model_ext = 'SS'
elif args.obs_CO2:
    model_ext = 'CO2'
else:
    model_ext = 'C'
    
run_name = (args.run_name if args.run_name else 
            time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime()))
test_name = os.path.join('SCON-'+model_ext, run_name)

# define hyperparameters
T = 100
dt = 1.0
obs_every = 5
obs_CO2 = args.obs_CO2    # whether or not to use CO2 obs (True to use CO2, False o/w)
obs_error_scale = 0.02
fix_obs_scale = False
temp_ref = 283
temp_rise = 5     # High estimate of 5 celsius temperature rise by 2100. 
model_type = SCON
diffusion_type = args.diffusion_type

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
load_dir = f'data/scon/SCON-{diffusion_type}_T100_high_SOC_noise'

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
# torch.save(y_dict, data_file, pickle_module=dill)
# y_dict = torch.load(data_file, map_location=device)

method_list = ['nat', 'nat_normalized', 'reg', 'adam', 'adam_chol_eta', 'adam_chol_mu']
infer_lr_dict = {
    'C': dict(zip(method_list, np.array([1e-2, 1e-4, 1e-5, 1e-5, 1e-5, 5e-4])*batch_size)), 
    'SS': dict(zip(method_list, np.array([1e-2, 1e-4, 2e-6, 2e-6, 2e-6, 5e-5])*batch_size))
                 }

init_file = None
save_dir = f'results/sim/SCON-{model_ext}/{run_name}'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)
print(f'Saving results to {save_dir}')

# Natural Gradient Descent
infer_lr = infer_lr_dict[diffusion_type]['nat'].item()

out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         test_name=test_name, run_name='nat')

# Natural Gradient Descent with Normalized Gradients
infer_lr = infer_lr_dict[diffusion_type]['nat_normalized'].item()
out_norm = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file, normalize_grads=True,
                         test_name=test_name, run_name='nat_normalized')

# Regular Gradient Descent
infer_lr = infer_lr_dict[diffusion_type]['reg'].item()
out_reg = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=False,
                         num_samples_prior=num_samples_prior, init_file=init_file,
                         test_name=test_name, run_name='reg')

# Regular Gradient Descent, Adam
infer_lr = infer_lr_dict[diffusion_type]['adam'].item()
out_adam = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=False,
                         num_samples_prior=num_samples_prior, init_file=init_file, automatic=True,
                         test_name=test_name, run_name='adam')

# Regular Gradient Descent, Adam, Cholesky eta
infer_lr = infer_lr_dict[diffusion_type]['adam_chol_eta'].item()
out_adam_chol_eta = train_analytic(
    device, model, infer_lr, infer_iters, y_dict, num_samples,
    seed=seed, print_every=print_every, nat_grad=False, 
    optimize_natparams=False, optimize_mu=False,
    num_samples_prior=num_samples_prior, init_file=init_file, automatic=True,
    test_name=test_name, run_name='adam_chol_eta')

# Regular Gradient Descent, Adam, Cholesky mu
infer_lr = infer_lr_dict[diffusion_type]['adam_chol_mu'].item()
out_adam_chol_mu = train_analytic(
    device, model, infer_lr, infer_iters, y_dict, num_samples,
    seed=seed, print_every=print_every, nat_grad=False, 
    optimize_natparams=False, optimize_mu=True,
    num_samples_prior=num_samples_prior, init_file=init_file, automatic=True,
    test_name=test_name, run_name='adam_chol_mu')


plot_file = '{}/losses.png'.format(save_dir)
plt.figure(figsize=(10, 6))
plt.plot(out_nat['losses'], label="natural gradient")
plt.plot(out_norm['losses'], label="natural gradient + Normalized lr")
plt.plot(out_reg['losses'], label="regular gradient")
plt.plot(out_adam['losses'], label="regular gradient + Adam")
plt.plot(out_adam_chol_eta['losses'], label=r"regular gradient + Adam + Cholesky $\eta$")
plt.plot(out_adam_chol_mu['losses'], label=r"regular gradient + Adam + Cholesky $\mu$")
plt.title("SCON-{}".format(model_ext))
plt.xlabel("Optimization Step")
plt.ylabel("Loss")
plt.legend()
plt.savefig(plot_file)

##subplots
plot_file = '{}/losses_subplots.png'.format(save_dir)
fig, ax = plt.subplots(2, 3, figsize=(15, 10))
ax[0,0].plot(out_nat['losses'], label="natural gradient")
ax[0,0].legend(loc='upper right')
ax[0,1].plot(out_norm['losses'], label="natural gradient + Normalized lr")
ax[0,1].legend(loc='upper right')
ax[0,2].plot(out_reg['losses'], label="regular gradient")
ax[0,2].legend(loc='upper right')
ax[1,0].plot(out_adam['losses'], label="regular gradient + Adam")
ax[1,0].legend(loc='upper right')
ax[1,1].plot(out_adam_chol_eta['losses'], 
             label=r"regular gradient + Adam + Cholesky $\eta$")
ax[1,1].legend(loc='upper right')
ax[1,2].plot(out_adam_chol_mu['losses'], 
             label=r"regular gradient + Adam + Cholesky $\mu$")
ax[1,2].legend(loc='upper right')
ax[0,1].set_title("SCON-{}".format(model_ext))
ax[1,0].set_xlabel("Optimization Step")
ax[1,1].set_xlabel("Optimization Step")
ax[1,2].set_xlabel("Optimization Step")
ax[0,0].set_ylabel("Loss")
ax[1,0].set_ylabel("Loss")
plt.savefig(plot_file)
