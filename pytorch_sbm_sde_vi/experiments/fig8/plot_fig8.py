import sys, os

import torch
import numpy as np
# torch.cuda.is_available = lambda : False

from torch import distributions as D
from models import SCON
from semi_amortized_utils import *
from architectures.GMVI_analytic_init import train_analytic

# define hyperparameters

T = 365 * 24
dt = 24 * 2
obs_every = 1
obs_CO2 = False    # whether or not to use CO2 obs (True to use CO2, False o/w)
obs_error_scale = 0.05
fix_obs_scale = False
temp_ref = 283
temp_rise = 5     # High estimate of 5 celsius temperature rise by 2100. 
model_type = SCON
diffusion_type = 'SS'

model = model_type(T, dt, temp_ref, temp_rise, diffusion_type, 
                   obs_every, obs_error_scale, fix_obs_scale, obs_CO2=obs_CO2)

print('Using model', model.__class__.__name__, model.diffusion_type)

num_samples_prior = 128
infer_iters = 1000
num_samples = 128
print_every = 50
seed = 47

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# load p(theta) and p(x0)
load_dir = 'data/scon/SCON-SS_T100_high_SOC_noise'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta, model.param_names = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
p_x0 = torch.load(x0_file, map_location=device)
model.p_x0 = D.normal.Normal(loc=p_x0.loc.double(), scale=p_x0.scale.double())

# Create directories for running experiments
init_file = None
test_name = 'exp03_SCONSparse'
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# load data
torch.manual_seed(seed)
np.random.seed(seed)
data_file = '{}/exp03_dense_test.pt'.format(load_dir)
theta, x, y, y_idx = torch.load(data_file)
y_dict = {'theta': theta,
          'y': y,
          'y_idx': y_idx}
batch_size = theta.shape[0]

import dill 

out_nat = torch.load('{}/out_natgrad.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_norm = torch.load('{}/out_natgrad_normalized.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_base = torch.load('{}/out_adam_chol_mu_worseinit.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_am = torch.load('{}/out_refined_attn.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_arch = torch.load('{}/out_archer_test.pt'.format(save_dir),
                      map_location=device, pickle_module=dill)

import matplotlib.pyplot as plt 
nat_losses = torch.stack(out_nat['seq_losses']).T.cpu()
norm_losses = torch.stack(out_norm['seq_losses']).T.cpu()
base_losses = torch.stack(out_base['seq_losses']).T.cpu()
am_losses = torch.stack(out_am['seq_losses']).T.cpu()

opt = torch.min(norm_losses, am_losses).min(1, keepdims=True)[0]

arch_losses = out_arch['seq_losses'][-1].cpu() - opt[...,0]
arch_upper = arch_losses.quantile(0.975).tile(301)
arch_med = arch_losses.mean().tile(301)
arch_lower = arch_losses.quantile(0.025).tile(301)
plt.fill_between(x=np.arange(301), y1=arch_lower, y2=arch_upper, label='VILDS', color='olive', alpha=0.4)
plt.plot(np.arange(301), arch_med, color='olive', linewidth=3, alpha=0.9)

nat_upper = (nat_losses- opt).quantile(0.975, axis=0)
nat_med = (nat_losses - opt).mean(axis=0)
nat_lower = (nat_losses - opt).quantile(0.025, axis=0)

norm_upper = (norm_losses - opt).quantile(0.975, axis=0)
norm_med = (norm_losses - opt).mean(axis=0)
norm_lower = (norm_losses - opt).quantile(0.025, axis=0)
am_upper = (am_losses - opt).quantile(0.975, axis=0)
am_med = (am_losses - opt).mean(axis=0)
am_lower = (am_losses - opt).quantile(0.025, axis=0)
base_upper = (base_losses - opt).quantile(0.975, axis=0)
base_med = (base_losses - opt).mean(axis=0)
base_lower = (base_losses - opt).quantile(0.025, axis=0)

plt.fill_between(x=np.arange(301), y1=base_lower, y2=base_upper, label='Gauss-Markov BBVI', color='gray', alpha=0.4)
plt.fill_between(x=np.arange(301), y1=norm_lower, y2=norm_upper, label='GMVI-Nat + junction tree', color='green', alpha=0.4)
plt.fill_between(x=np.arange(301), y1=am_lower, y2=am_upper, label='GMVI-Nat + attention', color='red', alpha=0.4)
plt.plot(np.arange(301), base_med, color='grey', linewidth=3, alpha=0.9)
plt.plot(np.arange(301), norm_med,  color='green', linewidth=3, alpha=0.9)
plt.plot(np.arange(301), am_med, color='red', linewidth=3, alpha=0.9)

plt.legend(prop={'size': 12}, loc='center right')
plt.ylabel("Gap from Optimal ELBO", fontsize=12)
plt.xlabel("Iteration", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.title("SCON", fontsize=12)
plt.ylim(1., 10000.)
plt.yscale('log')
plt.savefig("experiments/fig8/SCONDense_viter.pdf", format='pdf', dpi=300)

plt.show()
plt.figure()

opt = torch.min(nat_losses, torch.min(norm_losses, am_losses)).min(1, keepdims=True)[0]

arch_losses = out_arch['seq_losses'][-1].cpu() - opt[...,0]
arch_upper = arch_losses.quantile(0.975).tile(301)
arch_med = arch_losses.mean().tile(301)
arch_lower = arch_losses.quantile(0.025).tile(301)
plt.fill_between(x=np.arange(301) * 2 + 3.71, y1=arch_lower, y2=arch_upper, label='VILDS', color='olive', alpha=0.4)
plt.plot(np.arange(301) * 2 + 3.71, arch_med, color='olive', linewidth=3, alpha=0.9)

nat_upper = (nat_losses- opt).quantile(0.975, axis=0)
nat_med = (nat_losses - opt).mean(axis=0)
nat_lower = (nat_losses - opt).quantile(0.025, axis=0)

norm_upper = (norm_losses - opt).quantile(0.975, axis=0)
norm_med = (norm_losses - opt).mean(axis=0)
norm_lower = (norm_losses - opt).quantile(0.025, axis=0)
am_upper = (am_losses - opt).quantile(0.975, axis=0)
am_med = (am_losses - opt).mean(axis=0)
am_lower = (am_losses - opt).quantile(0.025, axis=0)
base_upper = (base_losses - opt).quantile(0.975, axis=0)
base_med = (base_losses - opt).mean(axis=0)
base_lower = (base_losses - opt).quantile(0.025, axis=0)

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
plt.xlim(2,200)
plt.ylim(2., 10000.)
plt.yscale('log')
plt.xscale('log')
plt.savefig("experiments/fig8/SCONDense_vtime.pdf", format='pdf', dpi=300)
plt.show()

def plot_states_post(x_list, T, dt, y, t_y, labels=None, alg_list=None,
                     title=None, state_dim=1, colors=None, lidx=0, gt=None, ridx=None,
                     log=False):
    # algs: 0 - Old architecture, 1 - ADVI, 2 - Kalman smoother
    if alg_list is None:
        alg_list = [1] * len(x_list)
    if colors is None:
        colors = [cm.tab10(i+1) for i in range(len(labels))]
        
    times = torch.tensor(np.arange(0, T + dt, dt)).to(y.device)
    fig, axes = plt.subplots(state_dim, figsize=(15, 4 * state_dim), sharex=True)
    axes = np.atleast_1d(axes)
    if ridx is None: ridx = len(times)
    
    #M = int(T / dt) + 1
    for i, ax in enumerate(axes):        
        for x, alg, label, color in zip(x_list, alg_list, labels, colors):
            if alg: # x is a set of samples - old architecture or advi
                left, center, right = torch.quantile(x[:, :, i], torch.tensor([0.025, 0.5, 0.975]).to(y.device), dim=0).detach()
            else: # kalman smoother
                center = x.mu_smooth[:, i]
                sd = x.sigma_smooth[:, i, i].sqrt()
                left, right = center - 2*sd, center + 2*sd
            
            ax.plot(times[lidx:ridx].cpu(), center[lidx:ridx].cpu(), label = label, color=color)
            ax.fill_between(times[lidx:ridx].cpu(), left[lidx:ridx].cpu(), right[lidx:ridx].cpu(),
                            alpha = 0.3, color=color)
            
        obs_every = t_y[1] - t_y[0]
        y_lidx, y_ridx = int(lidx / obs_every), int(ridx / obs_every)
        ax.scatter(t_y.cpu() * dt, y[:, i].cpu(), label=r'observation $y$', color=cm.tab10(0), s=20.)
        if x is not None:
            ax.plot(times.cpu(), gt[:, i].cpu(), linestyle='dashed', label=r'True underlying sequence $x$')
        if log:
            ax.set_yscale('log')
        if i == 0 and title:
            ax.set_title(title)
    ax.set_xlabel('Time Step', fontsize=20)
    axes[0].legend(prop={'size': 20})
    axes[0].set_ylabel("S", fontsize=20)
    axes[1].set_ylabel("D", fontsize=20)
    axes[2].set_ylabel("M", fontsize=20)
    axes[0].set_yticks(ticks=[0,20,40,60],labels=["0","20","40","60"],fontsize=16)
    axes[0].set_xticks(ticks=[50,100,150],labels=["50","100","150"],fontsize=16)

    plt.tight_layout()

import dill 

out_nat_s = torch.load('{}/out_natgrad_short.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_norm_s = torch.load('{}/out_natgrad_normalized_short.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_base_s = torch.load('{}/out_adam_chol_mu_short_worseinit.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_am_s = torch.load('{}/out_refined_attn_short.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

num_samples = 256
x_samples_unam = sample_post(out_norm_s['q_x'], num_samples, batch_size, model)
x_samples_base = sample_post(out_base_s['q_x'], num_samples, batch_size, model)
x_samples_am = sample_post(out_am_s['q_x'], num_samples, batch_size, model)
x_samples_arch = sample_post(out_arch['q_x'], num_samples, batch_size, model)

i = 9

plot_states_post([x_samples_unam[:,i], x_samples_am[:,i]],
                 (model.T-24)/model.dt, 1., y_dict['y'][i], 
                 y_dict['y_idx'][i], state_dim=model.state_dim,
                 gt = x[i], labels=['GMVI-Nat + junction tree posterior', 'GMVI-Nat + attention posterior'], 
                 colors=['green', 'red'])

plt.savefig("experiments/fig8/sconA.pdf", format='pdf', dpi=300)

plot_states_post([x_samples_base[:,i], x_samples_arch[:,i]],
                 (model.T-24)/model.dt, 1., y_dict['y'][i], 
                 y_dict['y_idx'][i], state_dim=model.state_dim,
                 gt = x[i], labels=['Gauss-Markov BBVI posterior', 'VILDS posterior'],
                 colors=['gray', 'olive'])

plt.savefig("experiments/fig8/sconB.pdf", format='pdf', dpi=300)