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


num_samples = 128
x_samples_norm = sample_post(out_norm['q_x'], num_samples, 64, model)
x_samples_base = sample_post(out_base['q_x'], num_samples, 64, model)
x_samples_am = sample_post(out_am['q_x'], num_samples, 64, model)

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
        #ax.plot(t_x, x[i, :], label='latent state')
        for x, alg, label, color in zip(x_list, alg_list, labels, colors):
            if alg: # x is a set of samples - old architecture or advi
                left, center, right = torch.quantile(x[:, :, i], torch.tensor([0.025, 0.5, 0.975]).to(y.device), dim=0).detach()
                #print(left, center, right)
            else: # kalman smoother
                center = x.mu_smooth[:, i]
                sd = x.sigma_smooth[:, i, i].sqrt()
                left, right = center - 2*sd, center + 2*sd
            
            #label_str = 'state {}'.format(label)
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
    axes[3].legend(prop={'size': 20}, loc='upper right')
    axes[0].set_ylabel("S", fontsize=20)
    axes[1].set_ylabel("D", fontsize=20)
    axes[2].set_ylabel("M", fontsize=20)
    axes[3].set_ylabel("E", fontsize=20)

    plt.tight_layout()

    
i = 36

plot_states_post([x_samples_norm[:,i], x_samples_am[:,i], x_samples_base[:,i]],
                 model.T, model.dt, y_dict['y'][i][y_dict['y_idx'][i]], 
                 torch.where(y_dict['y_idx'][i])[0], state_dim=model.state_dim,
                 gt = x[i], labels=['GMVI-Nat + junction tree posterior', 
                                    'GMVI-Nat + attention posterior', 
                                    'Gaus-Markov BBVI posterior'], 
                 colors=['green', 'red', 'gray'], log=True)

plt.savefig("experiments/fig5c/SAWB_viz.pdf", format='pdf', dpi=300)