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

out_norm = torch.load('{}/out_natgrad_normalized_short.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_base = torch.load('{}/out_adam_chol_mu_e2_short.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

out_am = torch.load('{}/out_refined_attn_vd_short.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

x_samples_ryder = torch.tensor(np.load('results/samples_series_0_sparse.npy')).swapaxes(-1,-2)


num_samples = 256
x_samples_unam = sample_post(out_norm['q_x'], num_samples, batch_size, model)
x_samples_base = sample_post(out_base['q_x'], num_samples, batch_size, model)
x_samples_am = sample_post(out_am['q_x'], num_samples, batch_size, model)

def plot_states_post(x_list, T, dt, y, t_y, labels=None, alg_list=None,
                     title=None, state_dim=1, colors=None, lidx=0, gt=None, ridx=None,
                     log=False):
    # algs: 0 - Old architecture, 1 - ADVI, 2 - Kalman smoother
    if alg_list is None:
        alg_list = [1] * len(x_list)
    if colors is None:
        colors = [cm.tab10(i+1) for i in range(len(labels))]
        
    times = torch.tensor(np.arange(0, T + dt, dt)).to(y.device)
    fig, axes = plt.subplots(state_dim, figsize=(15, 4*state_dim), sharex=True)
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
        ax.plot(t_y.cpu() * dt, y[:, i].cpu(), label=r'observation $y$', linestyle='', marker='o', color=cm.tab10(0))
        if x is not None:
            ax.plot(times.cpu(), gt[:, i].cpu(), linestyle='dashed', label=r'True underlying sequence $x$')
        if log:
            ax.set_yscale('log')
        if i == 0 and title:
            ax.set_title(title)
    ax.set_xlabel('Time Step', fontsize=18)
    axes[0].legend(prop={'size': 12})
    axes[0].set_ylabel("Prey Population", fontsize=18)
    axes[1].set_ylabel("Predator Population", fontsize=18)
    axes[1].set_xticks(ticks=[0,50,100,150],labels=["0","50","100","150"],fontsize=14)
    axes[0].set_yticks(ticks=[50,100,150,200,250],labels=["50","100","150","200","250"],fontsize=10)
    axes[1].set_yticks(ticks=[50,100,150,200,250],labels=["50","100","150","200","250"],fontsize=10)

    plt.tight_layout()

i = 0

plot_states_post([x_samples_unam[:,i], x_samples_am[:,i]],
                 model.T * 5, model.dt * 5, y_dict['y'][i][y_dict['y_idx'][i]], 
                 torch.where(y_dict['y_idx'][i])[0], state_dim=model.state_dim,
                 gt = x[i], labels=['GMVI-Nat + junction tree posterior', 'GMVI-Nat + attention posterior'], 
                 colors=['green', 'red'])

plt.savefig("experiments/fig1/fig1.pdf", format='pdf', dpi=300)

i = 0

plot_states_post([x_samples_base[:,i], torch.zeros_like(x_samples_unam[:,i]) + x_samples_ryder.cuda()],
                 model.T * 5, model.dt * 5, y_dict['y'][i][y_dict['y_idx'][i]], 
                 torch.where(y_dict['y_idx'][i])[0], state_dim=model.state_dim,
                 gt = x[i], labels=['Gauss-Markov BBVI posterior', 'Normalizing flow posterior'],
                 colors=['gray', 'purple'])

plt.savefig("experiments/fig1/fig1b.pdf", format='pdf', dpi=300)