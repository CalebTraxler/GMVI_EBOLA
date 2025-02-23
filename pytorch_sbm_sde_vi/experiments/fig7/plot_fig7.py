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

out_am = torch.load('{}/out_refined_attn_vd.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

am_losses = torch.stack(out_am['seq_losses']).T.cpu()

out_semiam = torch.load('{}/out_refined_semiam_attn.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)
semiam_losses = torch.stack(out_semiam['seq_losses']).T.cpu()

out_norm = torch.load('{}/out_natgrad_normalized.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)
norm_losses = torch.stack(out_norm['seq_losses']).T.cpu()

opt = torch.min(norm_losses, am_losses).min(1, keepdims=True)[0]

am_upper = (am_losses - opt).quantile(0.975, axis=0)
am_med = (am_losses - opt).mean(axis=0)
am_lower = (am_losses - opt).quantile(0.025, axis=0)

semiam_upper = (semiam_losses - opt).quantile(0.975, axis=0)
semiam_med = (semiam_losses - opt).mean(axis=0)
semiam_lower = (semiam_losses - opt).quantile(0.025, axis=0)

plt.fill_between(x=np.arange(501), y1=semiam_lower, y2=semiam_upper, label='Refinement from Semi-Amortized Training', color='cyan', alpha=0.4)
plt.fill_between(x=np.arange(501), y1=am_lower, y2=am_upper, label='Refinement from Amortized Training', color='green', alpha=0.4)
plt.plot(np.arange(501), semiam_med, color='cyan', linewidth=3, alpha=0.9)
plt.plot(np.arange(501), am_med,  color='green', linewidth=3, alpha=0.9)

plt.legend(prop={'size': 12})
plt.ylabel("Gap from Optimal ELBO", fontsize=12)
plt.xlabel("Iteration", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.title("LV Sparse", fontsize=12)
plt.yscale('log')
plt.ylim(0.5, 30.)
plt.savefig("experiments/fig7/LVSemiam_viter.pdf", format='pdf', dpi=300)

plt.show()