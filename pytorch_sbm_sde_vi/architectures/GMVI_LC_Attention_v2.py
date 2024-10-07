import torch
from torch import distributions as D
from torch.distributions import constraints
from torch import nn
from torch.autograd import forward_ad as fwAD
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from modules import *
from transform import *
from semi_amortized_utils import *
from architectures.GMVI_nat import GaussMarkovNatParam
from scipy.cluster.vq import kmeans
from tqdm import tqdm
import os
import sys
import dill

class GaussMarkovCholeskyA(GaussMarkovNatParam):
    def __init__(self, T, state_dim, K=16, timestep_classification=False, transform=None, net_arch=None, net_init={}):
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T, self.K, self.state_dim = T, K, state_dim
        #print(net_arch, net_init)

        self.timestep_classification=timestep_classification
        self.beta = nn.Parameter(torch.zeros(4))

        num_layers = 3
        if 'net_query' in net_init.keys():
            self.net_query = net_init['net_query']
        else:
            self.net_query = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_query']) for i in range(num_layers)])
            self.net_query_lam = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_query']) for i in range(num_layers)])

        if 'net_residual' in net_init.keys():
            self.net_residual = net_init['net_residual']
        else:
            self.net_residual = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_query']) for i in range(num_layers-1)])
            self.net_residual_lam = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_query']) for i in range(num_layers-1)])

        if 'net_key' in net_init.keys():
            self.net_key = net_init['net_key']
        else:
            self.net_key = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_key']) for i in range(num_layers)])
            self.net_key_lam = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_key']) for i in range(num_layers)])

        if 'xattention' in net_init.keys():
            self.xattention = net_init['xattention']
        else:
            self.xattention = nn.ModuleList([XAttention(**net_arch['xattention']) for i in range(num_layers)])
            self.xattention_lam = nn.ModuleList([XAttention(**net_arch['xattention']) for i in range(num_layers)])

        self.to(self.device)

        # Fully optimized variational parameters
        self.info = None
        self.chol_diag = None
        self.chol_off = None

    def encode_mu(self, y, y_idx, prior_samples):
        batch_size, T, D = y.shape
        mask = y_idx.unsqueeze(-1) # B x T x 1
        #print(y.shape) # B x T x D
        #print(prior_samples.shape) # M x T x D

        residual = None
        log_weights = 0.
        for i in range(len(self.net_query)):
            query = self.net_query[i](y) * mask
            if i > 0:
                query = query + self.net_residual[i-1](pred) * mask
            key = self.net_key[i](prior_samples)
            w = self.xattention[i](query, key, prior_samples, obs_idx=y_idx)
            log_weights = log_weights + w
            weights = torch.softmax(log_weights, -1)
            pred = weights.matmul(prior_samples.swapaxes(0,1)).swapaxes(0,1)

        self.mu_weights = weights.detach()
        return pred

    def encode_lam_weights(self, mu, prior_samples):
        batch_size, T, D = mu.shape

        residual = None
        log_weights = 0.
        for i in range(len(self.net_query)):
            query = self.net_query_lam[i](mu)
            if i > 0:
                query = query + self.net_residual_lam[i-1](pred)
            key = self.net_key_lam[i](prior_samples)
            w = self.xattention_lam[i](query, key, prior_samples)
            log_weights = log_weights + w
            weights = torch.softmax(log_weights, -1)
            pred = weights.matmul(prior_samples.swapaxes(0,1)).swapaxes(0,1)

        self.lam_weights = weights.detach()
        return weights # B x M

    def encode_lambda(self, prior_samples, mu, sigma_obs, weight_obs, obs_idx):
        # sigma_obs.shape == (batch_size, num_obs, obs_dim)
        batch_size, num_obs, obs_dim = sigma_obs.shape
        M = prior_samples.shape[0]

        # compute weights
        lam_weights = self.encode_lam_weights(mu, prior_samples) # B x M

        # compute mumuT under those weights
        paired_samples = torch.cat((prior_samples[..., :-1, :], prior_samples[..., 1:, :]), dim=-1) # M x (T-1) x 2D
        paired_mu = lam_weights.matmul(paired_samples.swapaxes(0,1)).swapaxes(0,1).unsqueeze(-1) # B x (T-1) x 2D x 1
        mumuT = paired_mu.matmul(paired_mu.mT) # B x (T-1) x 2D x 2D

        # compute E[xxT] under those weights
        ExxT = paired_samples.unsqueeze(-1).matmul(paired_samples.unsqueeze(-2)) # M x (T-1) x 2D x 2D
        ExxT = lam_weights.matmul(ExxT.swapaxes(0,2)).swapaxes(0,2) # B x (T-1) x 2D x 2D

        # compute covariance
        cov_pair_prior = ExxT - mumuT # B x (T-1) x 2D x 2D
        # end option 4

        # Prior contribution: Lambda_x = inv(Cov_x)
        cov_diag_prior = torch.cat((cov_pair_prior[:, :, :self.state_dim, :self.state_dim],
                                    cov_pair_prior[:, -1, self.state_dim:, self.state_dim:
                                        ].unsqueeze(-3)), dim=-3)
        cov_off_prior = cov_pair_prior[:, :, self.state_dim:, :self.state_dim]
        lambda_diag_prior, lambda_off_prior = block_trid_inv(cov_diag_prior, cov_off_prior)

        # Obs contribution: Lambda_y = inv(Cov_y)
        #sigma_obs = sigma_obs.unsqueeze(-1) # (batch_size, num_obs, obs_dim)
        lambda_diag_obs_base = torch.diag_embed(
            torch.ones([], device=self.device) / sigma_obs**2) # (B, num_obs, D, D)
        lambda_diag_obs = weight_obs.swapaxes(-1,-2) @ lambda_diag_obs_base @ weight_obs

        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_post = lambda_diag_prior * torch.ones((batch_size, 1, 1, 1), device=self.device) # (batch_size, T, D, D)
        lambda_off_post = lambda_off_prior * torch.ones((batch_size, 1, 1, 1), device=self.device)   # (batch_size, T - 1, D, D)
        if obs_idx.dtype is torch.bool:
            mask = obs_idx.unsqueeze(-1).unsqueeze(-1)
            lambda_diag_obs = torch.where(mask, lambda_diag_obs, torch.zeros_like(lambda_diag_obs))
            lambda_diag_post = lambda_diag_post + lambda_diag_obs
            row_idx = None
        else:
            row_idx = torch.arange(
                batch_size, dtype=torch.int, device=self.device
                ).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device) # (batch_size, num_obs)
            lambda_diag_post[row_idx, obs_idx] += lambda_diag_obs
        assert torch.all(constraints.positive_definite.check(lambda_diag_post))

        return lambda_diag_post, lambda_off_post

    def encode(self, data, obs_idx, theta=None):
        # data.shape == (batch_size, num_obs, D)
        # obs_idx.shape == (batch_size, num_obs)
        # theta.shape == (batch_size, T, D+2D^2)

        y, sigma_obs, weight_obs = data
        _, _, prior_samples = theta # (M, T, D)

        # begin new 
        mu = self.encode_mu(y, obs_idx, prior_samples) # B x T x D

        lambda_diag_post, lambda_off_post = self.encode_lambda(prior_samples, mu, sigma_obs, weight_obs, obs_idx)

        batched_block_trid_matmul = torch.vmap(block_trid_matmul)
        self.info = batched_block_trid_matmul(lambda_diag_post, lambda_off_post, mu) # (T, D)
        self.chol_diag, self.chol_off = self.nat_to_unc(lambda_diag_post, lambda_off_post)
        if self.info.requires_grad:
            self.info.retain_grad()          # (batch_size, T, D)
            self.chol_diag.retain_grad()     # (batch_size, T, D, D)
            self.chol_off.retain_grad()      # (batch_size, T - 1, D, D)

    def step(self, lr, g, train_mode=False):
        info_grad, chol_diag_grad, chol_off_grad = g
        self.info = self.info - lr * info_grad
        if not train_mode:
            self.info = self.info.detach().requires_grad_()

        if type(lr) is float:
            lr_mat = lr
        else:
            lr_mat = lr.unsqueeze(-1)

        self.chol_diag = self.chol_diag - lr_mat * chol_diag_grad
        self.chol_off = self.chol_off - lr_mat * chol_off_grad
        if not train_mode:
            self.chol_diag = self.chol_diag.detach().requires_grad_()
            self.chol_off = self.chol_off.detach().requires_grad_()
        
def get_cov_clusters(model, theta, num_samples, K):
    _, cov_pair_prior = get_prior_features(model, theta, num_samples)
    cov_diag_prior = torch.cat((cov_pair_prior[:, :, :model.state_dim, :model.state_dim],
                                cov_pair_prior[:, -1, model.state_dim:, model.state_dim:].unsqueeze(-3)), dim=-3)
    cov_off_prior = cov_pair_prior[:, :, model.state_dim:, :model.state_dim]
    lambda_diag_prior, lambda_off_prior = block_trid_inv(cov_diag_prior, cov_off_prior)

    # get centroids
    data = lambda_diag_prior.reshape(-1, model.state_dim ** 2)
    centroids = kmeans(data.cpu(), K)[0]
    
    # get off-diagonal initialization
    chol_off = GaussMarkovNatParam(None).nat_to_unc(lambda_diag_prior, lambda_off_prior)[1]
    return torch.tensor(centroids.reshape(K, model.state_dim, model.state_dim)).to(theta.device), chol_off.mean(0).mean(0)


def initialize_network(model, theta, num_samples, K, timestep_classification=False, old_param=False):
    centroids, off = get_cov_clusters(model, theta, num_samples, K) # 1000, 16
    centroids = torch.linalg.cholesky(centroids) 
    centroids = LowerCholeskyTransform(SoftplusTransform()).inv(centroids)

#     net_prior_arch = {'n_layers': 3, #3,
#                       'n_in': model.state_dim + model.state_dim**2, #(y_t, )
#                       'n_units': 128, #128,
#                       'connection_type': 'residual',
#                       'activation': 'gelu',
#                       'batch_norm': False,
#                       'layer_norm': True,
#                       'weight_norm': False,
#                       'dropout': False}
    
#     net_obs_arch = {'n_layers': 3,
#                     'n_in': 2 * model.state_dim,
#                     'n_units': 128,
#                     'connection_type': 'residual',
#                     'activation': 'gelu',
#                     'batch_norm': False,
#                     'layer_norm': True,
#                     'weight_norm': False,
#                     'dropout': False}

    # all conv
    net_query_arch = {'n_layers': 3, # was 2 for the previous run 
                    'n_in': model.state_dim,
                    'n_units': 128,
                    'connection_type': 'sequential',
                    'activation': 'gelu',
                    'batch_norm': False,
                    'layer_norm': True, # TRUE
                    'weight_norm': False,
                    'dropout': False}
#                     'conv': True, # was off for other methods. Need to turn off.
#                     'filter_size': 7}

    net_key_arch = {'n_layers': 3, 
                    'n_in': model.state_dim,
                    'n_units': 128,
                    'connection_type': 'sequential',
                    'activation': 'gelu',
                    'batch_norm': False,
                    'layer_norm': True, # TRUE
                    'weight_norm': False,
                    'dropout': False}
#                     'conv': True,
#                     'filter_size': 7}

    net_attn_arch = {'dim': 128,
                    'timestep_classification': False}
    
    net_arch = {'net_query': net_query_arch,
                'net_key': net_key_arch,
                'xattention': net_attn_arch}
#                'net_prior': net_prior_arch,
#                'net_obs': net_obs_arch}

    if old_param:
        chol_off_prior_vals = off/2
    else:
#         chol_off_prior_vals = torch.tensor([-2., -2., -2.])
        chol_off_prior_vals = torch.tensor([-10., -10.])
    net_init = {'chol_diag_prior_vals': centroids,
                'chol_off_prior_vals': chol_off_prior_vals} # arbitrarily reduce the amount of correlation to prevent "not PSD"
    
    return GaussMarkovCholeskyA(model.N, model.state_dim, 
                                  K=K, transform=model.transform, 
                                  timestep_classification=timestep_classification, 
                                  net_arch=net_arch, net_init=net_init)

def train_amortized(model, theta, y, y_idx, K, num_samples_prior, 
                    num_samples, infer_iters, infer_lr, print_every, 
                    timestep_classification=False, learn_clusters=False, 
                    learn_covs=False, init_file=None, old_param=False, 
                    data_file=None, test_name=None, run_name=None, lambda_override=None):

    if data_file is not None:
        dataset = TensorDataset(*torch.load(data_file))
        dataloader = DataLoader(dataset, batch_size=128, shuffle=False)
        theta, _, y, y_idx = next(iter(dataloader))
        iterator = iter(dataloader)
        batches_left = len(iterator)

    prior_features, obs_features = get_encoder_input(model, theta, y,
                                                     num_samples=num_samples_prior,
                                                     return_samples=True)
    if init_file is None:
        q_x = initialize_network(model, theta, num_samples_prior, K, old_param=old_param, 
                                 timestep_classification=timestep_classification)
        optim_state = None
    else:
        loaded = torch.load(init_file)
        q_x = loaded['q_x']
        optim_state = loaded.get('optim')
        if type(q_x.chol_diag_prior_vals) is torch.Tensor:
            q_x.chol_diag_prior_vals = torch.nn.Parameter(q_x.chol_diag_prior_vals)

    q_x.learn_clusters = learn_clusters
    q_x.learn_covs = learn_covs
    if lambda_override is not None:
        q_x.lambda_override = lambda_override

    q_x_init = copy.deepcopy(q_x)
    q_x_init.encode(obs_features, y_idx, theta=prior_features)

    optimizer = optim.Adam(q_x.parameters(), lr=infer_lr)
    if optim_state is not None:
        optimizer.load_state_dict(optim_state)
    loss = np.inf
    loss_hist = []
    seq_losses = []
    
    # Fully-optimized inference loop
    batch_size = y.shape[0]
    pbar = tqdm(total=infer_iters + 1, file=sys.stdout)

    for jt in range(infer_iters + 1):
        optimizer.zero_grad()

        try:
            if data_file is not None:
                if batches_left == 0:
                    iterator = iter(dataloader)
                    batches_left = len(iterator)

                theta, _, y, y_idx = next(iterator)
                batches_left = batches_left - 1
                prior_features, obs_features = get_encoder_input(model, theta, y,
                                                                 num_samples=num_samples_prior,
                                                                 return_samples=True)
            else:
                prior_features, obs_features = get_encoder_input(model, theta, y,
                                                                 num_samples=num_samples_prior,
                                                                 return_samples=True)
            q_x.encode(obs_features, y_idx, theta=prior_features)
            loss, nat_params, mean_params, seq_loss = calc_elbo(num_samples, q_x, model, 
                                                                theta, y, y_idx, seed=None)
        except ValueError:
            print("Exiting early on iteration {}".format(jt))
            break

        loss_hist.append(loss.item())
        seq_losses.append(seq_loss.detach())

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            pbar.write('Iterative refinement {} loss: {}'.format(jt, loss))

        if jt < infer_iters:
            # Backward and step
            loss.backward()
            optimizer.step()

        pbar.update(1)

    print('Inference successful - final loss:', loss.item())
    # allows for deepcopying
    q_x.info = q_x.info.detach().requires_grad_()
    q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
    q_x.chol_off = q_x.chol_off.detach().requires_grad_()

    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses,
           'optim': optimizer.state_dict()}

    # Save output
    grad_type = 'reg'#'nat' if nat_grad else 'reg'
    optim_param_name = 'info' #'mu' if optimize_mu else 'info'

    if test_name is not None:
        save_dir = './results/sim/{}'.format(test_name)
    else:
        save_dir = (f'./results/sim/{model.__class__.__name__}'
                    f'-{model.diffusion_type}/')

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    if run_name is not None:
        out_file = f'{save_dir}/out_{run_name}.pt'
    else:
        out_file = f'{save_dir}/{grad_type}grad_analytical_init_{optim_param_name}.pt'
    torch.save(out, out_file, pickle_module=dill)
    print('Output saved to', out_file)

    return out

def train_refine(q_x, device, model, infer_lr, infer_iters, y_dict, num_samples,
                   seed=0, print_every=10, nat_grad=True, optimize_natparams=True, 
                   optimize_mu=False, num_samples_prior=500, debug_mode=False, lr_decay_factor=1.,
                   max_grad_norm=None, init_file=None, automatic=False, normalize_grads=False,
                   copy_init=True, train_mode=False, test_name=None, run_name=None): 
    torch.manual_seed(seed)
    print('seed', seed)
    print('device', device)
    sys.stdout.flush()

    if copy_init:
        q_x.info = q_x.info.detach().requires_grad_()
        q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
        q_x.chol_off = q_x.chol_off.detach().requires_grad_()

    theta, y, y_idx = y_dict['theta'], y_dict['y'], y_dict['y_idx']
    if automatic:
        loss, loss_hist, seq_losses, q_x_init, times = \
            infer_torch_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                  nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=train_mode, num_samples_prior=num_samples_prior,
                  print_every=print_every, debug_mode=debug_mode, lr_decay_factor=lr_decay_factor,
                  copy_init=copy_init, skip_encode=True, max_grad_norm=max_grad_norm, return_times=True)
    else:
        loss, loss_hist, seq_losses, q_x_init, times = \
            infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                  nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=train_mode, num_samples_prior=num_samples_prior,
                  print_every=print_every, debug_mode=debug_mode, 
                  copy_init=copy_init, skip_encode=True, max_grad_norm=max_grad_norm, 
                  lr_decay_factor=lr_decay_factor, normalize_grads=normalize_grads, return_times=True)
    if loss is not None:
        print('Inference successful - final loss:', loss.item())
    else:
        loss_hist, nat_params, mean_params = loss_hist
        print('Inference failed - final loss before breaking:', loss_hist[-1])
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses,
           'times': times}

    if loss is None:
        out['nat_params'] = nat_params
        out['mean_params'], out['mean_params1'] = mean_params

    # Save output
    grad_type = 'nat' if nat_grad else 'reg'
    optim_param_name = 'info' #'mu' if optimize_mu else 'info'

    if test_name is not None:
        save_dir = './results/sim/{}'.format(test_name)
    else:
        save_dir = (f'./results/sim/{model.__class__.__name__}'
                    f'-{model.diffusion_type}/')

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    if run_name is not None:
        out_file = f'{save_dir}/out_{run_name}.pt'
    else:
        out_file = f'{save_dir}/{grad_type}grad_analytical_init_{optim_param_name}.pt'
    torch.save(out, out_file, pickle_module=dill)
    print('Output saved to', out_file)

    return out

def train_semiamortized(model, theta, y, y_idx, K, num_samples_prior, 
                        num_samples, infer_iters, infer_lr, print_every,
                        inner_infer_iters, inner_infer_lr, automatic=False, learn_lr=False,
                        timestep_classification=False, learn_clusters=False, learn_covs=False,
                        nat_grad=True, normalize_grads=True, lr_decay_factor=1., old_param=True, 
                        max_grad_norm=None, init_file=None, test_name=None, run_name=None, data_file=None):

    if data_file is not None:
        dataset = TensorDataset(*torch.load(data_file))
        dataloader = DataLoader(dataset, batch_size=128, shuffle=False)
        theta, _, y, y_idx = next(iter(dataloader))
        iterator = iter(dataloader)
        batches_left = len(iterator)

    prior_features, obs_features = get_encoder_input(model, theta, y,
                                                     num_samples=num_samples_prior,
                                                     return_samples=True)
    if init_file is None:
        q_x = initialize_network(model, theta, num_samples_prior, K, old_param=old_param, 
                                 timestep_classification=False)
        optim_state = None
    else:
        loaded = torch.load(init_file)
        q_x = loaded['q_x']
        optim_state = loaded.get('optim')
        if type(q_x.chol_diag_prior_vals) is torch.Tensor:
            q_x.chol_diag_prior_vals = torch.nn.Parameter(q_x.chol_diag_prior_vals)

    if test_name is not None:
        save_dir = './results/sim/{}'.format(test_name)
    else:
        save_dir = (f'./results/sim/{model.__class__.__name__}'
                    f'-{model.diffusion_type}/')

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    q_x.learn_clusters = learn_clusters
    q_x.learn_covs = learn_covs

    q_x_init = copy.deepcopy(q_x)
    q_x_init.encode(obs_features, y_idx, theta=prior_features)

    optimizer = optim.Adam(q_x.parameters(), lr=infer_lr)
    if optim_state is not None:
        optimizer.load_state_dict(optim_state)
    loss = np.inf
    loss_hist = []
    seq_losses = []
    
    # Fully-optimized inference loop
    batch_size = y.shape[0]
    pbar = tqdm(total=infer_iters + 1, file=sys.stdout)

    for jt in range(infer_iters + 1):
        optimizer.zero_grad()

        try:
            if data_file is not None:
                if batches_left == 0:
                    iterator = iter(dataloader)
                    batches_left = len(iterator)

                theta, _, y, y_idx = next(iterator)
                batches_left = batches_left - 1
                prior_features, obs_features = get_encoder_input(model, theta, y,
                                                                 num_samples=num_samples_prior,
                                                                 return_samples=True)
            else:
                prior_features, obs_features = get_encoder_input(model, theta, y,
                                                                 num_samples=num_samples_prior,
                                                                 return_samples=True)
            q_x.encode(obs_features, y_idx, theta=prior_features)
            if automatic:
                loss, _, seq_loss = infer_torch_optim(inner_infer_lr, inner_infer_iters, num_samples, 
                                         q_x, model, theta, y, y_idx, nat_grad=nat_grad,
                                         optimize_mu=False, seed=None, train_mode=True, skip_encode=True, 
                                         copy_init=False, print_every=print_every, debug_mode=False, mean_loss=True,
                                         lr_decay_factor=lr_decay_factor, max_grad_norm=max_grad_norm)[:3]
            else:
                loss, _, seq_loss = infer(inner_infer_lr, inner_infer_iters, num_samples,
                             q_x, model, theta, y, y_idx, nat_grad=nat_grad, optimize_mu=False,
                             seed=None, train_mode=True, skip_encode=True, copy_init=False,
                             print_every=print_every, debug_mode=False, learn_lr=learn_lr,
                             mean_loss=True, lr_decay_factor=lr_decay_factor, 
                             max_grad_norm=max_grad_norm, normalize_grads=normalize_grads)[:3]

        except ValueError:
            print("Exiting early on iteration {}".format(jt))
            break

        loss_hist.append(loss.item())
        seq_losses.append(seq_loss[-1].detach())

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            pbar.write('Iterative refinement {} loss: {}'.format(jt, loss))
        
        if jt < infer_iters:
            # Backward and step
            loss.backward()
            optimizer.step()

        if jt == 0:
            q_x.info = q_x.info.detach().requires_grad_()
            q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
            q_x.chol_off = q_x.chol_off.detach().requires_grad_()
            q_x_init = copy.deepcopy(q_x)

        pbar.update(1)

    print('Inference successful - final loss:', loss.item())
    # allows for deepcopying
    q_x.info = q_x.info.detach().requires_grad_()
    q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
    q_x.chol_off = q_x.chol_off.detach().requires_grad_()

    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses,
           'optim': optimizer.state_dict()}

    # Save output
    grad_type = 'nat' if nat_grad else 'reg'
    optim_param_name = 'info' #'mu' if optimize_mu else 'info'

    if run_name is not None:
        out_file = f'{save_dir}/out_{run_name}.pt'
    else:
        out_file = f'{save_dir}/{grad_type}grad_analytical_init_{optim_param_name}.pt'
    torch.save(out, out_file, pickle_module=dill)
    print('Output saved to', out_file)

    return out

def infer_theta(q_x, model, y, y_idx, num_samples_prior, num_samples, infer_iters, 
                infer_lr, print_every, inner_infer_iters, inner_infer_lr, inner_infer_iters_init = None,
                refine=False, fix_theta=None, automatic=False, learn_lr=False, nat_grad=True, optimize_natparams=True, 
                optimize_mu=False, normalize_grads=False, lr_decay_factor=1., variational=None, theta_init=None,
                retain_optim=True, max_grad_norm=None, init_file=None, test_name=None, run_name=None):
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt

    if variational == "meanfield":
    # initialize q_theta to p_theta, which we assume is in natgrad form
        if type(model.p_theta.base_dist) is torch.distributions.multivariate_normal.MultivariateNormal:
            prec_transform = SoftplusInvTransform()
            if theta_init is not None:
                mu = theta_init
            else:
                mu = model.p_theta.base_dist.loc
            prec = 10 * 1/model.p_theta.base_dist.covariance_matrix.diag()
            q_theta = (mu * prec, prec_transform(prec))
            p_theta_base = D.normal.Normal(loc=model.p_theta.base_dist.loc, 
                                           scale=model.p_theta.base_dist.covariance_matrix.diag().sqrt())
        else:
            raise NotImplementedError
    elif variational == "fullrank":
        if type(model.p_theta.base_dist) is torch.distributions.multivariate_normal.MultivariateNormal:
            prec_transform = LowerCholeskyTransform(SoftplusTransform())
            if theta_init is not None:
                mu = theta_init
            else:
                mu = model.p_theta.base_dist.loc

            if fix_theta is not None:
                mu = mu[~fix_theta[0]]
                cov = model.p_theta.base_dist.covariance_matrix[~fix_theta[0]][:,~fix_theta[0]]
                prec = 100 * torch.linalg.inv(cov)
                p_theta_base = D.multivariate_normal.MultivariateNormal(loc=mu, 
                                                                        covariance_matrix=cov)
            else:
                prec = 100 * torch.linalg.inv(model.p_theta.base_dist.covariance_matrix)
                p_theta_base = D.multivariate_normal.MultivariateNormal(loc=mu, covariance_matrix=model.p_theta.base_dist.covariance_matrix)
            q_theta = (prec.matmul(mu), prec_transform.inv(torch.linalg.cholesky(prec)))
        else:
            raise NotImplementedError
    elif variational is None:
        theta_p = model.p_theta.base_dist.loc.clone().requires_grad_()
    else:
        raise NotImplementedError

    if test_name is not None:
        save_dir = './results/sim/{}'.format(test_name)
    else:
        save_dir = (f'./results/sim/{model.__class__.__name__}'
                    f'-{model.diffusion_type}/')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    loss = np.inf
    loss_hist = []
    seq_losses = []

    starting_lr = infer_lr
    ending_lr = infer_lr * lr_decay_factor

    # Fully-optimized inference loop
    batch_size = y.shape[0]
    pbar = tqdm(total=infer_iters + 1, file=sys.stdout)

    for jt in range(infer_iters + 1):
        if variational == "meanfield":
            # for natural gradient optimization of theta, compute expected statistics
            q_theta_var = 1/prec_transform.inv(q_theta[1])
            q_theta_frst = (q_theta[0] * q_theta_var).requires_grad_()
            q_theta_scnd = (q_theta_var + q_theta_frst.detach()**2).requires_grad_()

            # sample theta
            q_theta_sd = (q_theta_scnd - q_theta_frst**2).sqrt()
            q_theta_base = D.normal.Normal(loc=q_theta_frst, scale=q_theta_sd)
            theta = D.transformed_distribution.TransformedDistribution(q_theta_base, 
                                                                       model.p_theta.transforms).rsample(y.shape[:1])
            if fix_theta is not None:
                theta[:,fix_theta[0]] = fix_theta[1]

        elif variational == "fullrank":
            # for natural gradient optimization of theta, compute expected statistics
            q_theta_L = prec_transform(q_theta[1])
            q_theta_prec = q_theta_L.matmul(q_theta_L.T) + torch.eye(q_theta[0].shape[-1], device=q_theta[0].device) * 1e-6
            try:
                q_theta_var = torch.linalg.inv(q_theta_prec)
            except:
                return q_theta, q_theta_prec

            q_theta_frst = (q_theta_var.matmul(q_theta[0])).requires_grad_()
            q_theta_scnd = q_theta_var + torch.outer(q_theta_frst.detach(), q_theta_frst.detach())
            q_theta_scnd = (q_theta_scnd.tril() + q_theta_scnd.tril(-1)).requires_grad_()

            # sample theta
            q_theta_var_sample = (q_theta_scnd.tril() + q_theta_scnd.tril().T)/2 - torch.outer(q_theta_frst, q_theta_frst)
            q_theta_base = D.multivariate_normal.MultivariateNormal(loc=q_theta_frst, covariance_matrix=q_theta_var_sample)
            theta = D.transformed_distribution.TransformedDistribution(q_theta_base, 
                                                                       model.p_theta.transforms).rsample(y.shape[:1])
            if fix_theta is not None:
                full_theta = torch.zeros(theta.shape[0], model.p_theta.base_dist.loc.shape[-1], device=theta.device)
                full_theta[:,fix_theta[0]] = fix_theta[1]
                full_theta[:,~fix_theta[0]] = theta
                theta = full_theta
        else:
            theta = torch.tile(model.p_theta.transforms[0](theta_p), (y.shape[0], 1))

        if (jt == 0) and (inner_infer_iters_init is not None):
            num_steps = inner_infer_iters_init
        else:
            num_steps = inner_infer_iters
            
        try:
            with torch.no_grad():
                prior_features, obs_features = get_encoder_input(model, theta, y,
                                                                 num_samples=num_samples_prior,
                                                                 return_samples=True)
                q_x.encode(obs_features, y_idx, theta=prior_features)
            if refine:
                q_x.info = q_x.info.requires_grad_()
                q_x.chol_diag = q_x.chol_diag.requires_grad_()
                q_x.chol_off = q_x.chol_off.requires_grad_()
                _ = infer(inner_infer_lr, num_steps, num_samples,
                          q_x, model, theta.detach(), y, y_idx, nat_grad=nat_grad, optimize_mu=False,
                          seed=None, train_mode=False, no_pbar=True, skip_encode=True, copy_init=False,
                          print_every=print_every, debug_mode=False, learn_lr=learn_lr,
                          mean_loss=True, lr_decay_factor=1., 
                          max_grad_norm=max_grad_norm, normalize_grads=normalize_grads)
            loss, _, _, seq_loss = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None)
        except ValueError:
            print("Exiting early on iteration {}".format(jt))
            break

        if variational is not None:
            anneal_steps = 50
            if jt < anneal_steps:
                scaling_factor = 1
            elif jt < 2 * anneal_steps:
                steps_in = jt - anneal_steps
                scaling_factor = (1-steps_in/50) + (steps_in/50) * y.shape[0] # start at 1, move to batch size
            else:
                scaling_factor = y.shape[0]
            theta_kl_loss = D.kl.kl_divergence(q_theta_base, p_theta_base).sum()/scaling_factor
            loss = loss + theta_kl_loss
        loss_hist.append(loss.item())

        if variational == "meanfield":
            seq_losses.append(q_theta_frst)
        elif variational == "fullrank":
            seq_losses.append(q_theta_frst)    
        else:
            seq_losses.append(theta.detach())

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            pbar.write('Iterative refinement {} loss: {}'.format(jt, loss))

        # update learning rate
        if jt < 1000:
            infer_lr = starting_lr * (1-jt/1000) + ending_lr * (jt/1000)
        else:
            infer_lr = ending_lr

        if jt < infer_iters:
            if variational == "meanfield":
                gs = torch.autograd.grad(loss, (q_theta_frst, q_theta_scnd))
                new_eta = (q_theta[0] - infer_lr * gs[0]).detach().requires_grad_()
                with fwAD.dual_level():
                    dual_neghalf_prec = fwAD.make_dual(-1/2 * prec_transform.inv(q_theta[1]), gs[1])
                    dual_prec_param = prec_transform(-2 * dual_neghalf_prec)
                    prec_param_grad = fwAD.unpack_dual(dual_prec_param).tangent

                new_prec = (q_theta[1] - infer_lr * prec_param_grad).detach().requires_grad_()
                q_theta = (new_eta, new_prec)
            elif variational == "fullrank":
                gs = torch.autograd.grad(loss, (q_theta_frst, q_theta_scnd))
                new_eta = (q_theta[0] - infer_lr * gs[0]).detach().requires_grad_()
                with fwAD.dual_level():
                    dual_neghalf_prec = fwAD.make_dual(-1/2 * q_theta_prec.tril(), gs[1])
                    full_prec = -2 * (dual_neghalf_prec + dual_neghalf_prec.tril(-1).T)
                    dual_prec_param = prec_transform.inv(torch.linalg.cholesky(full_prec))
                    prec_param_grad = fwAD.unpack_dual(dual_prec_param).tangent

                new_prec = (q_theta[1] - infer_lr * prec_param_grad).detach().requires_grad_()
                q_theta = (new_eta, new_prec)
            else:
                gs = torch.autograd.grad(loss, theta_p)
                theta_p = (theta_p - infer_lr * gs[0]).detach().requires_grad_()

        if jt == 0:
            q_x.info = q_x.info.detach().requires_grad_()
            q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
            q_x.chol_off = q_x.chol_off.detach().requires_grad_()
            q_x_init = copy.deepcopy(q_x)

        pbar.update(1)

    print('Inference successful - final loss:', loss.item())
    # allows for deepcopying
    q_x.info = q_x.info.detach().requires_grad_()
    q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
    q_x.chol_off = q_x.chol_off.detach().requires_grad_()

    if variational:
        out = {'q_x': q_x,
               'q_x_init': q_x_init,
               'losses': loss_hist,
               'seq_losses': seq_losses,
               'q_theta': q_theta}
    else:
        out = {'q_x': q_x,
               'q_x_init': q_x_init,
               'losses': loss_hist,
               'seq_losses': seq_losses,
               'q_theta': theta}

    # Save output
    grad_type = 'nat' if nat_grad else 'reg'
    optim_param_name = 'info' #'mu' if optimize_mu else 'info'

    if run_name is not None:
        out_file = f'{save_dir}/out_{run_name}.pt'
    else:
        out_file = f'{save_dir}/{grad_type}grad_analytical_init_{optim_param_name}.pt'
    torch.save(out, out_file, pickle_module=dill)
    print('Output saved to', out_file)

    return out