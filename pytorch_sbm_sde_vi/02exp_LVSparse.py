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
infer_iters = 100 # 500
print_every = 50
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

### nat grad
# infer_lr = 1e-4 * batch_size
# out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
#                          seed=seed, print_every=print_every, nat_grad=True,
#                          num_samples_prior=num_samples_prior, init_file=init_file,
#                          normalize_grads=False, test_name=test_name, run_name='natgrad_short')

# # ### nat normalized
# infer_lr = 1e-1
# out_nat = train_analytic(device, model, infer_lr, infer_iters, y_dict, num_samples,
#                          seed=seed, print_every=print_every, nat_grad=True,
#                          num_samples_prior=num_samples_prior, init_file=init_file,
#                          normalize_grads=True, test_name=test_name, run_name='natgrad_normalized_short')

# # ### Bamler & Mandt
# infer_lr = 1e-2
# out_adam_chol_mu = train_analytic(
#     device, model, infer_lr, infer_iters, y_dict, num_samples,
#     seed=seed, print_every=print_every, nat_grad=False, 
#     optimize_natparams=False, optimize_mu=True,
#     num_samples_prior=num_samples_prior, init_file=init_file, automatic=True,
#     test_name=test_name, run_name='adam_chol_mu_e2_short')

# ### attention amortized
# from architectures.GMVI_LC_Attention_v2 import train_amortized
# K = 16
# infer_lr = 1e-3 # 1e-3 for single seq
# infer_iters = 1000

# out_am_seq = train_amortized(model, None, None, None, K, num_samples_prior, 
#                          num_samples, infer_iters, infer_lr, print_every, 
#                          old_param=True, data_file='{}/exp02_sparse_train.pt'.format(load_dir),
#                          test_name=test_name, run_name='amortized_testattn_lambda_stabler_properscaling')

# Refined
import dill
import time
out_am_seq = torch.load('{}/out_amortized_testattn_lambda_stabler_properscaling.pt'.format(save_dir), 
                    map_location=device, pickle_module=dill)

from architectures.GMVI_LC_Attention_v2 import train_refine

start = time.time()
q_x = copy.deepcopy(out_am_seq['q_x'])
prior_features, obs_features = get_encoder_input(model, theta, y,
                                                 num_samples=num_samples_prior,
                                                 return_samples=True)
q_x.encode(obs_features, y_idx, theta=prior_features)

end = time.time()
print(end-start)

infer_lr = 1.
infer_iters= 100#500
print_every = 50
out_refined = train_refine(q_x, device, model, infer_lr, infer_iters, y_dict, 
                 num_samples, seed=seed, print_every=print_every, 
                 nat_grad=True, lr_decay_factor=1., normalize_grads=True, 
                 train_mode=False, test_name=test_name, run_name=f'refined_attn_vd_short')

print(end-start)
### Archer, ignore for now
# from architectures.GMVI_Archer import train_amortized
# infer_lr = 1e-3???
# infer_iters = 8192
# num_samples = 128

# out_am = train_amortized(model, None, None, None, num_samples, infer_iters, 
#                          infer_lr, print_every, lds=False, 
#                          data_file='data/lv/dt0-2/exp02_sparse_train.pt',
#                          test_name=test_name, run_name='archer_non_lds')

# from architectures.GMVI_Archer import train_amortized
# infer_lr = 1e-3???
# infer_iters = 8192
# num_samples = 128

# out_am = train_amortized(model, None, None, None, num_samples, infer_iters, 
#                          infer_lr, print_every, lds=True, 
#                          data_file='data/lv/dt0-2/exp02_sparse_train.pt',
#                          test_name=test_name, run_name='archer_lds')