import sys, os

import torch
import numpy as np
# torch.cuda.is_available = lambda : False

from torch import distributions as D
from models import SAWB
from semi_amortized_utils import *
from architectures.GMVI_analytic_init import train_analytic

# define hyperparameters

T = 365 * 24 * 10 #100
dt = 24 * 2
obs_every = 15
obs_CO2 = False    # whether or not to use CO2 obs (True to use CO2, False o/w)
obs_error_scale = 0.1
fix_obs_scale = False
temp_ref = 283
temp_rise = 5     # High estimate of 5 celsius temperature rise by 2100. 
model_type = SAWB
diffusion_type = 'SS'

model = model_type(T, dt, temp_ref, temp_rise, diffusion_type, 
                   obs_every, obs_error_scale, fix_obs_scale, obs_CO2=obs_CO2)

print('Using model', model.__class__.__name__, model.diffusion_type)


param_names = ['u_Q_ref', 'Q', 'a_MSA', 'K_D', 'K_U', 'V_D_ref', 'V_U_ref', 'Ea_D', 'Ea_U', 
               'r_M', 'r_E', 'r_L', 's_SOC', 's_DOC', 's_MBC', 's_EEC']
model.param_names = param_names
mean = torch.tensor([50.,  2.,  0.2, 0.1]).to(device)
scale = mean * 1e-2
model.p_x0 = D.normal.Normal(loc=mean, scale=scale)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
seed = 47
num_samples_prior = 256
infer_iters = 20
print_every = 1
num_samples = 128

load_dir = 'data'

init_file = None
test_name = 'exp05_SAWB'
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

    
theta, x, y, y_idx = torch.load('{}/exp05_sawb_test.pt'.format(load_dir))
y_dict = {'theta': theta,
          'y': y,
          'y_idx': y_idx}
batch_size = theta.shape[0]

import dill 

out_nat = torch.load('{}/out_natgrad_newdists_64.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_norm = torch.load('{}/out_natgrad_normalized_newdists_64.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_base = torch.load('{}/out_adam_chol_mu_tenth.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_am = torch.load('{}/out_refined_attn_64.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

import matplotlib.pyplot as plt 
nat_losses = torch.stack(out_nat['seq_losses']).T.cpu()
norm_losses = torch.stack(out_norm['seq_losses']).T.cpu()
base_losses = torch.stack(out_base['seq_losses']).T.cpu()
am_losses = torch.stack(out_am['seq_losses']).T.cpu()

opt = torch.min(nat_losses, torch.min(norm_losses, am_losses)).min(1, keepdims=True)[0]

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
plt.fill_between(x=np.arange(501), y1=norm_lower[:501], y2=norm_upper[:501], label='GMVI-Nat + junction tree', color='green', alpha=0.4)
plt.fill_between(x=np.arange(501), y1=am_lower[:501], y2=am_upper[:501], label='GMVI-Nat + attention', color='red', alpha=0.4)
plt.plot(np.arange(501), base_med[:501], color='grey', linewidth=3, alpha=0.9)
plt.plot(np.arange(501), norm_med[:501],  color='green', linewidth=3, alpha=0.9)
plt.plot(np.arange(501), am_med[:501], color='red', linewidth=3, alpha=0.9)

plt.legend(prop={'size': 12})
plt.ylabel("Gap from Optimal ELBO", fontsize=12)
plt.xlabel("Iteration", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.title("SAWB", fontsize=12)
plt.yscale('log')
plt.savefig("experiments/fig5c/SAWB_viter.pdf", format='pdf', dpi=300)

plt.show()
plt.figure()


plt.fill_between(x=out_base['times'], y1=base_lower, y2=base_upper, label='Gauss-Markov BBVI', color='gray', alpha=0.4)
plt.fill_between(x=out_norm['times'], y1=norm_lower, y2=norm_upper, label='GMVI-Nat + junction tree', color='green', alpha=0.4)
plt.fill_between(x=np.array(out_am['times']) + 3.069, y1=am_lower, y2=am_upper, label='GMVI-Nat + attention', color='red', alpha=0.4)
plt.plot(out_base['times'], base_med, color='grey', linewidth=3, alpha=0.9)
plt.plot(out_norm['times'], norm_med,  color='green', linewidth=3, alpha=0.9)
plt.plot(np.array(out_am['times']) + 3.069, am_med, color='red', linewidth=3, alpha=0.9)

plt.legend(prop={'size': 12}, loc='lower left')
plt.ylabel("Gap from Optimal ELBO", fontsize=12)
plt.xlabel("Time (Seconds)", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.xlim(10,40000)
plt.yscale('log')
plt.xscale('log')
plt.savefig("experiments/fig5c/SAWB_vtime.pdf", format='pdf', dpi=300)
plt.show()