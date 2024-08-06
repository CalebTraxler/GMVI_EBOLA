exp_name = 'am_nonam_comp'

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
batch_size = 100
infer_iters = 500
num_samples = 128
print_every = 50
single_seq = False

# load p(theta) and p(x0)
load_dir = 'data/lv/dt0-2'

theta_file = '{}/p_theta.pt'.format(load_dir)
model.p_theta = torch.load(theta_file, map_location=device)

x0_file = '{}/p_x0.pt'.format(load_dir)
model.p_x0 = torch.load(x0_file, map_location=device)

# data_file = '{}/y_dict_test.pt'.format(load_dir)
# y_dict = torch.load(data_file, map_location=device)

# the prior on observation noise is currently mean 10 std 1.
# if we want observation noise to scale with state, we should change that.
# this changes it to mean softplus(-2) which is ~0.1
if not fix_obs_scale:
    loc = torch.tensor([-1., -6., -1., -2.]).to(device)
    covariance_matrix = torch.eye(4).to(device) * 0.1
    base_dist = D.multivariate_normal.MultivariateNormal(loc, covariance_matrix)
    model.p_theta = D.transformed_distribution.TransformedDistribution(base_dist, model.p_theta.transforms)

# # sample theta
torch.manual_seed(seed)
np.random.seed(seed)
theta, x, y, y_idx = model.sample(batch_size, theta=None, obs_rate=30., reject_fn = lambda x: x.min() < 2.)

if single_seq:
    theta = torch.tile(theta[0], (batch_size,1))
    x = torch.tile(x[0], (batch_size,1,1))
    y = torch.tile(y[0], (batch_size,1,1))
    y_idx = torch.tile(y_idx[0], (batch_size,1))

y_dict = {'theta': theta,
          'y': y,
          'y_idx': y_idx}

init_file = None
run_name = (exp_name if exp_name else 
            time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime()))
test_name = os.path.join('LotkaVolterra', run_name)
save_dir = os.path.join('results', 'sim', test_name)
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# Natural Gradient Descent with Normalized Gradients
infer_lr = 1e-3 * batch_size
out_norm = train_analytic(device, model, infer_lr, 1000, y_dict, num_samples,
                         seed=seed, print_every=print_every, nat_grad=True,
                         num_samples_prior=num_samples_prior, init_file=init_file, normalize_grads=True,
                         lr_decay_factor=10., test_name=test_name, run_name='nat_normalized')

from architectures.GMVI_LC import train_amortized
K = 16
infer_lr = 2e-6 * batch_size # 1e-3 for single seq
infer_iters = 2000
num_samples = 128

out_am = train_amortized(model, theta, y, y_idx, K, num_samples_prior, num_samples, infer_iters, 
                         infer_lr, print_every, test_name=test_name, run_name='amortized')

q_x = copy.deepcopy(out_am['q_x'])

from architectures.GMVI_LC import train_refine
infer_lr = 1e-2 * batch_size
infer_iters=1000
num_samples = 128
out_refined = train_refine(q_x, device, model, infer_lr, infer_iters, y_dict, num_samples,
                   seed=seed, print_every=print_every, nat_grad=True, lr_decay_factor=1.,
                   normalize_grads=True, train_mode=False, test_name=test_name, run_name='amortized_refinement')

from architectures.GMVI_LC import train_semiamortized
infer_iters=1000
num_samples = 128
infer_lr = 2e-6
inner_infer_lr = 1e-2 * batch_size
inner_infer_iters = 5
K = 16
out_sa = train_semiamortized(model, theta, y, y_idx, K, num_samples_prior,
                             num_samples, infer_iters, infer_lr, print_every,
                             inner_infer_iters, inner_infer_lr, automatic=False,
                             nat_grad=True, normalize_grads=True, lr_decay_factor=1., 
                             test_name=test_name, run_name='semiamortized')

infer_iters=1000
num_samples = 128
infer_lr = 2e-6
inner_infer_lr = 1e-2 * batch_size
inner_infer_iters = 10
K = 16
out_sa = train_semiamortized(model, theta, y, y_idx, K, num_samples_prior,
                             num_samples, infer_iters, infer_lr, print_every,
                             inner_infer_iters, inner_infer_lr, automatic=False,
                             nat_grad=True, normalize_grads=True, lr_decay_factor=1., 
                             test_name=test_name, run_name='semiamortized_10step')

infer_iters=1000
num_samples = 128
infer_lr = 2e-6
inner_infer_lr = 1e-3 * batch_size
inner_infer_iters = 10
K = 16
out_sa = train_semiamortized(model, theta, y, y_idx, K, num_samples_prior,
                             num_samples, infer_iters, infer_lr, print_every,
                             inner_infer_iters, inner_infer_lr, automatic=False,
                             nat_grad=True, normalize_grads=True, lr_decay_factor=1., 
                             test_name=test_name, run_name='semiamortized_10step1e-3')
