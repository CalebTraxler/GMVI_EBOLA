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

out_norm = torch.load('{}/out_natgrad_normalized.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_base = torch.load('{}/out_adam_chol_mu_e2.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_am = torch.load('{}/out_refined_attn_vd.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_arch = torch.load('{}/out_archer_test.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_arch_trans = torch.load('{}/out_archer_trans_test.pt'.format(save_dir), 
                            map_location=device, pickle_module=dill)

import matplotlib.pyplot as plt 
norm_losses = torch.stack(out_norm['seq_losses']).T.cpu()
base_losses = torch.stack(out_base['seq_losses']).T.cpu()
am_losses = torch.stack(out_am['seq_losses']).T.cpu()

opt = torch.min(norm_losses, am_losses).min(1, keepdims=True)[0]

### ryder_sparse
ryder_sparse_path = 'ryder_results/seq_loss_lvsparse.npy'
ryder_sparse_data = np.load(ryder_sparse_path, allow_pickle=True)
a = ryder_sparse_data[-500:,:,:].reshape(500,1024).T

b = (torch.tensor(-a) -  opt[:1024])
ryder_upper = b.quantile(0.975, axis=0)
ryder_med = b.mean(axis=0)
ryder_lower = b.quantile(0.025, axis=0)
plt.fill_between(x=np.arange(500), y1=ryder_lower, y2=ryder_upper, label='Normalizing Flow', color='purple', alpha=0.4)
plt.plot(np.arange(500), ryder_med, color='purple', linewidth=3, alpha=0.9)

# Archer results
arch_losses = out_arch['seq_losses'][-1].cpu() - opt[...,0]
arch_upper = arch_losses.quantile(0.975).tile(501)
arch_med = arch_losses.mean().tile(501)
arch_lower = arch_losses.quantile(0.025).tile(501)
plt.fill_between(x=np.arange(501), y1=arch_lower, y2=arch_upper, label='VILDS', color='olive', alpha=0.4)
plt.plot(np.arange(501), arch_med, color='olive', linewidth=3, alpha=0.9)

# Archer trans results
arch_t_losses = out_arch_trans['seq_losses'][-1].cpu() - opt[...,0]
arch_t_upper = arch_t_losses.quantile(0.975).tile(501)
arch_t_med = arch_t_losses.mean().tile(501)
arch_t_lower = arch_t_losses.quantile(0.025).tile(501)
plt.fill_between(x=np.arange(501), y1=arch_t_lower, y2=arch_t_upper, label='VILDS + transformer', color='brown', alpha=0.4)
plt.plot(np.arange(501), arch_t_med, color='brown', linewidth=3, alpha=0.9)

norm_upper = (norm_losses - opt).quantile(0.975, axis=0)
norm_med = (norm_losses - opt).mean(axis=0)
norm_lower = (norm_losses - opt).quantile(0.025, axis=0)
am_upper = (am_losses - opt).quantile(0.975, axis=0)
am_med = (am_losses - opt).mean(axis=0)
am_lower = (am_losses - opt).quantile(0.025, axis=0)
base_upper = (base_losses - opt).quantile(0.975, axis=0)
base_med = (base_losses - opt).mean(axis=0)
base_lower = (base_losses - opt).quantile(0.025, axis=0)

plt.fill_between(x=np.arange(501), y1=base_lower, y2=base_upper, label='Gauss-Markov BBVI', color='gray', alpha=0.4)
plt.fill_between(x=np.arange(501), y1=norm_lower, y2=norm_upper, label='GMVI-Nat + junction tree', color='green', alpha=0.4)
plt.fill_between(x=np.arange(501), y1=am_lower, y2=am_upper, label='GMVI-Nat + attention', color='red', alpha=0.4)
plt.plot(np.arange(501), base_med, color='grey', linewidth=3, alpha=0.9)
plt.plot(np.arange(501), norm_med,  color='green', linewidth=3, alpha=0.9)
plt.plot(np.arange(501), am_med, color='red', linewidth=3, alpha=0.9)

plt.legend(prop={'size': 12}, loc='upper right')
plt.ylabel("Gap from Optimal ELBO", fontsize=12)
plt.xlabel("Iteration", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.title("LV Sparse", fontsize=12)
plt.yscale('log')
plt.ylim(0.5, 1e5)
plt.savefig("experiments/fig5b/LVSparse_viter.pdf", format='pdf', dpi=300)
plt.show()
plt.figure()

### ryder_sparse_time
ryder_sparse_data = np.load(ryder_sparse_path, allow_pickle=True)
a = ryder_sparse_data[-500:,:,:].reshape(500,1024).T

b = (torch.tensor(-a) -  opt)
ryder_upper = b.quantile(0.975, axis=0)
ryder_med = b.mean(axis=0)
ryder_lower = b.quantile(0.025, axis=0)

time_path = 'ryder_results/times_lvsparse.npy'
ryder_times = torch.tensor(np.load(time_path))
ryder_times = ryder_times[500:1000,1]
ryder_times_init = ryder_times[0]
ryder_times = ryder_times - ryder_times_init
plt.fill_between(x=ryder_times, y1=ryder_lower, y2=ryder_upper, label='Normalizing Flow', color='purple', alpha=0.4)
plt.plot(ryder_times, ryder_med, color='purple', linewidth=3, alpha=0.9)

plt.fill_between(x=np.arange(501) * 2 + 3.71, y1=arch_lower, y2=arch_upper, label='VILDS', color='olive', alpha=0.4)
plt.plot(np.arange(501) * 2 + 3.71, arch_med, color='olive', linewidth=3, alpha=0.9)

plt.fill_between(x=np.arange(501) * 2 + 3.71, y1=arch_t_lower, y2=arch_t_upper, label='VILDS + transformer', color='brown', alpha=0.4)
plt.plot(np.arange(501) * 2 + 3.71, arch_t_med, color='brown', linewidth=3, alpha=0.9)

plt.fill_between(x=out_base['times'], y1=base_lower, y2=base_upper, label='Gauss-Markov BBVI', color='gray', alpha=0.4)
plt.fill_between(x=out_norm['times'], y1=norm_lower, y2=norm_upper, label='GMVI-Nat + junction tree', color='green', alpha=0.4)
plt.fill_between(x=np.array(out_am['times']) + 3.069, y1=am_lower, y2=am_upper, label='GMVI-Nat + attention', color='red', alpha=0.4)
plt.plot(out_base['times'], base_med, color='grey', linewidth=3, alpha=0.9)
plt.plot(out_norm['times'], norm_med,  color='green', linewidth=3, alpha=0.9)
plt.plot(np.array(out_am['times']) + 3.069, am_med, color='red', linewidth=3, alpha=0.9)

plt.legend(prop={'size': 12}, loc='upper right')
plt.ylabel("Gap from Optimal ELBO", fontsize=12)
plt.xlabel("Time (Seconds)", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.xlim(5,600)
plt.ylim(0.5, 4e6)
plt.yscale('log')
plt.xscale('log')
plt.savefig("experiments/fig5b/LVSparse_vtime.pdf", format='pdf', dpi=300)
plt.show()