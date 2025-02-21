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
infer_iters = 10
print_every = 1
num_samples = 128

# load p(theta) and p(x0)
load_dir = 'data/lv/dt0-2'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
model.p_x0 = torch.load(x0_file, map_location=device)

# Create directories for running experiments
init_file = None
test_name = 'exp02_LVSparse_wt'
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# load data
torch.manual_seed(seed)
np.random.seed(seed)
data_file = '{}/exp02_sparse_test.pt'.format(load_dir)
theta, x, y, y_idx = torch.load(data_file)
y_dict = {'theta': theta,
          'y': y,
          'y_idx': y_idx}
batch_size = theta.shape[0]

import dill 

out_nat = torch.load('{}/out_natgrad_2e4_worseinit.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_norm = torch.load('{}/out_natgrad_normalized_worseinit.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_const = torch.load('{}/out_optim_constrained_worseinit.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_degen = torch.load('{}/out_nat_plus_adam_worseinit_e5.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_base = torch.load('{}/out_adam_e4_worseinit_e4.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_am = torch.load('{}/out_refined_attn_vd.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

import matplotlib.pyplot as plt 
nat_losses = torch.stack(out_nat['seq_losses']).T.cpu()
norm_losses = torch.stack(out_norm['seq_losses']).T.cpu()
base_losses = torch.stack(out_base['seq_losses']).T.cpu()
am_losses = torch.stack(out_am['seq_losses']).T.cpu()
degen_losses = torch.stack(out_degen['seq_losses']).T.cpu()
const_losses = torch.stack(out_const['seq_losses']).T.cpu()[:,:501]

opt = torch.min(norm_losses, am_losses).min(1, keepdims=True)[0]

nat_upper = (nat_losses- opt).quantile(0.975, axis=0)
nat_med = (nat_losses - opt).mean(axis=0)
nat_lower = (nat_losses - opt).quantile(0.025, axis=0)

norm_upper = (norm_losses - opt).quantile(0.975, axis=0)
norm_med = (norm_losses - opt).mean(axis=0)
norm_lower = (norm_losses - opt).quantile(0.025, axis=0)

base_upper = (base_losses - opt).quantile(0.975, axis=0)
base_med = (base_losses - opt).mean(axis=0)
base_lower = (base_losses - opt).quantile(0.025, axis=0)

degen_upper = (degen_losses - opt).quantile(0.975, axis=0)
degen_med = (degen_losses - opt).mean(axis=0)
degen_lower = (degen_losses - opt).quantile(0.025, axis=0)

const_upper = (const_losses - opt).quantile(0.975, axis=0)
const_med = (const_losses - opt).mean(axis=0)
const_lower = (const_losses - opt).quantile(0.025, axis=0)


plt.fill_between(x=np.arange(501)+1, y1=base_lower, y2=base_upper, color='gray', alpha=0.1)
plt.fill_between(x=np.arange(501)+1, y1=nat_lower, y2=nat_upper,  color='blue', alpha=0.1)
plt.fill_between(x=np.arange(501)+1, y1=const_lower, y2=const_upper,  color='darkorange', alpha=0.1)
plt.fill_between(x=np.arange(501)+1, y1=degen_lower, y2=degen_upper,  color='cyan', alpha=0.1)
plt.fill_between(x=np.arange(501)+1, y1=norm_lower, y2=norm_upper,  color='darkred', alpha=0.1)
plt.plot(np.arange(501)+1, base_med, color='grey', linewidth=3, label='Regular grads + Adam', alpha=0.9)
plt.plot(np.arange(501)+1, nat_med, color='blue', linewidth=3, label='Nat grads',alpha=0.9)
plt.plot(np.arange(501)+1, const_med, color='darkorange', linewidth=3, label='Nat grads constrained', alpha=0.9)
plt.plot(np.arange(501)+1, degen_med, color='cyan', linewidth=3, label='Nat grads + Adam', alpha=0.9)
plt.plot(np.arange(501)+1, norm_med,  color='darkred', linewidth=3, label='Nat grads + Batch-adaptive', alpha=0.9)

plt.legend(prop={'size': 12}, loc='upper right')
plt.ylabel("Gap from Optimal ELBO", fontsize=12)
plt.xlabel("Iteration", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.title("LV Sparse", fontsize=12)
plt.yscale('log')
plt.ylim(10, 7e4)
plt.savefig("experiments/fig2a/speed_ablate_LVSparse.pdf", format='pdf', dpi=300)

plt.show()