import sys, os
import torch
import numpy as np
from torch import distributions as D
from models import LotkaVolterra

# define hyperparameters
T = 30
dt = 0.2
c = 1.0
fix_obs_scale = False
model = LotkaVolterra(T, dt, fix_obs_scale=fix_obs_scale, min_val=c)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size = 1024#4096#8192

# load p(theta) and p(x0)
load_dir = 'data/lv/dt0-2'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
model.p_x0 = torch.load(x0_file, map_location=device)

theta, x, y, y_idx = torch.load('{}/exp04_theta_test.pt'.format(load_dir))

exp_name = '04exp_theta'

init_file = None
# test_name = os.path.join('LotkaVolterra', exp_name)
test_name = 'exp04_LVTheta'
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

mask = torch.tensor([False, False, False, True])
fix_theta = (mask, theta[0][mask])
fix_theta

import dill
out_base = torch.load(f'{save_dir}/out_theta_fullrank_bamler_audit_tenth.pt', map_location=device, pickle_module=dill)

out_unam = torch.load(f'{save_dir}/out_theta_fullrank_1x1x100_anneal_rds128.pt', map_location=device, pickle_module=dill)
out_am = torch.load(f'{save_dir}/out_theta_attn_1x0x100_anneallong_rds128.pt', map_location=device, pickle_module=dill)

# If out_theta_attn_1x0x100_short_anneal.pt doesn't work, let's stick to what we have.
import matplotlib.pyplot as plt

# plt.plot(out_am['losses'], label='amortized upweight kl')
plt.plot(-np.array(out_base['losses']), color='gray', label='Gauss-Markov BBVI')
plt.plot(-np.array(out_unam['losses']), color='green', label='GMVI-Nat + junction tree')
plt.plot(-np.array(out_am['losses']), color='red', label='GMVI-Nat + attention')
plt.legend()
plt.ylabel('ELBO', fontsize=12)
plt.xlabel("iteration", fontsize=12)

plt.savefig("experiments/fig6/theta_inf_loss.pdf", format='pdf', dpi=300)
plt.show()
plt.figure()

import scipy.stats as stats
from transform import *

def plot_transformed_normal(loc, scale, vals, transform):
    return torch.tensor(stats.norm.pdf(transform(vals), loc, scale)) * transform.log_abs_det_jacobian(vals).exp()

q_pdfs = []

for out in [out_am, out_unam, out_base]:
    prior_loc = model.p_theta.base_dist.loc
    prior_sd = model.p_theta.base_dist.covariance_matrix.diag().sqrt()

    target = theta[0]
    top = model.p_theta.transforms[0](model.p_theta.base_dist.loc + 3* model.p_theta.base_dist.covariance_matrix.diag().sqrt())
    bottom = model.p_theta.transforms[0](model.p_theta.base_dist.loc - 3* model.p_theta.base_dist.covariance_matrix.diag().sqrt())

    q_theta = out['q_theta']
    prec_transform = LowerCholeskyTransform(SoftplusTransform())
    q_theta_L = prec_transform(q_theta[1])
    q_theta_prec = q_theta_L.matmul(q_theta_L.T) + torch.eye(q_theta[0].shape[-1], device=q_theta[0].device) * 1e-6
    q_theta_var = torch.linalg.inv(q_theta_prec)
    q_theta_frst = (q_theta_var.matmul(q_theta[0])).requires_grad_()
    q_theta_sd = (q_theta_var).diag().sqrt()
    data_transform = SoftplusInvTransform()

    # handle things! 
    q_theta_frst_full, q_theta_sd_full = torch.zeros_like(theta[0]), torch.zeros_like(theta[0])
    q_theta_frst_full[fix_theta[0]] = model.p_theta.transforms[0].inv(fix_theta[1])
    q_theta_frst_full[~fix_theta[0]] = q_theta_frst

    q_theta_sd_full[fix_theta[0]] = 0.001
    q_theta_sd_full[~fix_theta[0]] = q_theta_sd

    q_theta_frst = q_theta_frst_full
    q_theta_sd = q_theta_sd_full
    
    inner_qpdfs = []

    for i in range(3):
        # let's show start
        x_grid = torch.arange(bottom[i], top[i], (top[i]-bottom[i])/1000)
        prior_pdf = plot_transformed_normal(prior_loc[i].cpu(), prior_sd[i].cpu(), x_grid, SoftplusInvTransform())
        q_pdf = plot_transformed_normal(q_theta_frst[i].detach().cpu(), q_theta_sd[i].detach().cpu(), x_grid, SoftplusInvTransform())

        inner_qpdfs.append(q_pdf)
        
    q_pdfs.append(inner_qpdfs)
    
    
import matplotlib.pyplot as plt 
fig, ax = plt.subplots(3,1, figsize=(14,7))
for i in range(3):
    # let's show start
    x_grid = torch.arange(bottom[i], top[i], (top[i]-bottom[i])/1000)
    prior_pdf = plot_transformed_normal(prior_loc[i].cpu(), prior_sd[i].cpu(), x_grid, SoftplusInvTransform())
    q_pdf = plot_transformed_normal(q_theta_frst[i].detach().cpu(), q_theta_sd[i].detach().cpu(), x_grid, SoftplusInvTransform())
    
    ax[i].plot(x_grid, prior_pdf, color="blue", label="Prior Distribution")
    ax[i].plot(x_grid, q_pdfs[2][i], color="gray", label="Gauss-Markov BBVI")
    ax[i].plot(x_grid, q_pdfs[1][i], color="green", label="GMVI-Nat + junction tree")
    ax[i].plot(x_grid, q_pdfs[0][i], color="red", label="GMVI-Nat + attention")


    ax[i].vlines(target[i].cpu(), ymin=0, ymax=q_pdfs[0][i].max(), label=r'Ground Truth $\theta$', color="black")
    ax[i].set_xlim(bottom[i].cpu(), top[i].cpu())

ax[0].set_ylabel("log density", fontsize=12)
ax[1].set_ylabel("log density", fontsize=12)
ax[2].set_ylabel("log density", fontsize=12)
ax[0].set_xlabel(r'$\theta_1$', fontsize=12)
ax[1].set_xlabel(r'$\theta_2$', fontsize=12)
ax[2].set_xlabel(r'$\theta_3$', fontsize=12)

plt.subplots_adjust(hspace=0.6)

plt.legend()
plt.savefig("experiments/fig6/theta_inf.pdf", format='pdf', dpi=300)
plt.show()