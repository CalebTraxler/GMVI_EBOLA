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

seed=4700
torch.manual_seed(seed)
np.random.seed(seed)

# sample the generative parameter and fix the observation model
theta = model.sample(1, theta=None)[0]
theta[:,-1] = 0.2
theta = torch.tile(theta, (batch_size, 1))

obs_idx = torch.ones((batch_size, model.N), dtype=bool, device=device)
x, y, y_idx = model.sample(batch_size, theta=theta,
                           obs_rate=5.,
                           reject_fn = lambda x: x.min() < 2.)

exp_name = '04exp_theta'

init_file = None
test_name = os.path.join('LotkaVolterra', exp_name)
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)


mask = torch.tensor([False, False, False, True])
fix_theta = (mask, theta[0][mask])
fix_theta

from architectures.GMVI_analytic_init import infer_theta

num_samples_prior = 256
num_samples = 128

infer_iters = 1000
infer_lr = 1e-2
print_every = 5
inner_infer_iters = 10
inner_infer_lr = 1e-1

#out_var = infer_theta(model, y, y_idx, num_samples_prior, num_samples, infer_iters,
#                      infer_lr, print_every, inner_infer_iters, inner_infer_lr,
#                      inner_infer_iters_init=100, lr_decay_factor=1.,
#                      variational="fullrank", fix_theta=fix_theta,
#                      nat_grad=True, normalize_grads=True,
#                      test_name=test_name, run_name='theta_fullrank_2x1')

#infer_lr = 1e-1
#inner_infer_lr = 1e-1
#out_var = infer_theta(model, y, y_idx, num_samples_prior, num_samples, infer_iters,
#                      infer_lr, print_every, inner_infer_iters, inner_infer_lr,
#                      inner_infer_iters_init=100, lr_decay_factor=1.,
#                      variational="fullrank", fix_theta=fix_theta,
#                      nat_grad=True, normalize_grads=True,
#                      test_name=test_name, run_name='theta_fullrank_1x1')


# infer_lr = 1e-2
# inner_infer_lr = 1e-2
# out_var = infer_theta(model, y, y_idx, num_samples_prior, num_samples, infer_iters,
#                       infer_lr, print_every, inner_infer_iters, inner_infer_lr,
#                       inner_infer_iters_init=100, lr_decay_factor=1.,
#                       variational="fullrank", fix_theta=fix_theta,
#                       nat_grad=True, normalize_grads=True,
#                       test_name=test_name, run_name='theta_fullrank_2x2')

# infer_iters = 5000
# infer_lr = 1e-1
# inner_infer_lr = 1e-1 # finally, should check if inner = 1. helps anything

# out_var = infer_theta(model, y, y_idx, num_samples_prior, num_samples, infer_iters,
#                      infer_lr, print_every, inner_infer_iters, inner_infer_lr,
#                      inner_infer_iters_init=100, lr_decay_factor=10.,
#                      variational="fullrank", fix_theta=fix_theta,
#                      nat_grad=True, normalize_grads=True,
#                      test_name=test_name, run_name='theta_fullrank_0x1_long')

infer_iters = 2000
infer_lr = 1e-1
inner_infer_lr = 1e-1 # finally, should check if inner = 1. helps anything

out_var = infer_theta(model, y, y_idx, num_samples_prior, num_samples, infer_iters,
                     infer_lr, print_every, inner_infer_iters, inner_infer_lr,
                     inner_infer_iters_init=100, lr_decay_factor=1.,
                     variational="fullrank", fix_theta=fix_theta,
                     nat_grad=True, normalize_grads=True,
                     test_name=test_name, run_name='theta_fullrank_0x1_annealslower')
