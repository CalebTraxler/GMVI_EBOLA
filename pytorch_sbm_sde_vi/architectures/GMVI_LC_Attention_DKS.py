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

class GaussMarkovCholeskyDKS(GaussMarkovNatParam):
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

    def encode_mu(self, y, prior_samples):
        batch_size, T, D = y.shape
        #print(y.shape) # B x T x D
        #print(prior_samples.shape) # M x T x D

        residual = None
        log_weights = 0.
        for i in range(len(self.net_query)):
            query = self.net_query[i](y)
            if i > 0:
                query = query + self.net_residual[i-1](pred)
            key = self.net_key[i](prior_samples)
            w = self.xattention[i](query, key, prior_samples)
            log_weights = log_weights + w
            weights = torch.softmax(log_weights, -1)
            pred = weights.matmul(prior_samples.swapaxes(0,1)).swapaxes(0,1)

#         self.mu_weights = weights.detach()
        return pred, weights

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

    def encode_lambda(self, decoded_samples, prior_samples, decoded_mu, mu):
        # sigma_obs.shape == (batch_size, num_obs, obs_dim)
        batch_size = mu.shape[0]
        M = prior_samples.shape[0]

        # compute weights
        lam_weights = self.encode_lam_weights(decoded_mu, decoded_samples) # B x M

        # compute mumuT under those weights
        paired_samples = torch.cat((prior_samples[..., :-1, :], prior_samples[..., 1:, :]), dim=-1) # M x (T-1) x 2D
        paired_mu = lam_weights.matmul(paired_samples.swapaxes(0,1)).swapaxes(0,1).unsqueeze(-1) # B x (T-1) x 2D x 1
        mumuT = paired_mu.matmul(paired_mu.mT) # B x (T-1) x 2D x 2D

        # compute E[xxT] under those weights
        ExxT = paired_samples.unsqueeze(-1).matmul(paired_samples.unsqueeze(-2)) # M x (T-1) x 2D x 2D
        ExxT = lam_weights.matmul(ExxT.swapaxes(0,2)).swapaxes(0,2) # B x (T-1) x 2D x 2D

        # compute covariance
        cov_pair_prior = ExxT - mumuT # B x (T-1) x 2D x 2D
        assert torch.all(constraints.positive_definite.check(cov_pair_prior))

        # Prior contribution: Lambda_x = inv(Cov_x)
        cov_diag_prior = torch.cat((cov_pair_prior[:, :, :self.state_dim, :self.state_dim],
                                    cov_pair_prior[:, -1, self.state_dim:, self.state_dim:
                                        ].unsqueeze(-3)), dim=-3)
        cov_off_prior = cov_pair_prior[:, :, self.state_dim:, :self.state_dim]
        lambda_diag_prior, lambda_off_prior = block_trid_inv(cov_diag_prior, cov_off_prior)

        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_post = lambda_diag_prior * torch.ones((batch_size, 1, 1, 1), device=self.device) # (batch_size, T, D, D)
        lambda_off_post = lambda_off_prior * torch.ones((batch_size, 1, 1, 1), device=self.device)   # (batch_size, T - 1, D, D)

        assert torch.all(constraints.positive_definite.check(lambda_diag_post))

        return lambda_diag_post, lambda_off_post

    def encode(self, y, prior_samples, decoded_samples):
#         batch_size, T, _ = y.shape
#         x = prior_samples
#         loc_prior = torch.mean(x, 0)                             # (batch_size, T, D)    
#         batched_cov = torch.vmap(torch.cov)                      # (batch_size * T, D, num_samples_prior) -> (batch_size * T, D, D)

#         x_tmp = torch.cat((x[..., :-1, :], x[..., 1:, :]), dim=-1) # (num_samples_prior, batch_size, T-1, 2D)
#         x_tmp = x_tmp.permute((1, 2, 3, 0)).reshape((-1, 2*self.state_dim, prior_samples.shape[0]))
#         cov_pair_prior = batched_cov(x_tmp).reshape((batch_size, T-1, 2*self.state_dim, 2*self.state_dim)) # (batch_size, T, D, D)    
#         cov_diag_prior = torch.cat((cov_pair_prior[:, :, :self.state_dim, :self.state_dim],
#                                     cov_pair_prior[:, -1, self.state_dim:, self.state_dim:].unsqueeze(-3)), dim=-3)
#         cov_off_prior = cov_pair_prior[:, :, self.state_dim:, :self.state_dim]
#         lambda_diag_prior, lambda_off_prior = block_trid_inv(cov_diag_prior, cov_off_prior)
#         batched_block_trid_matmul = torch.vmap(block_trid_matmul)
#         self.info = batched_block_trid_matmul(lambda_diag_prior, lambda_off_prior, loc_prior) # (batch_size, T, D)
#         self.chol_diag, self.chol_off = self.nat_to_unc(lambda_diag_prior, lambda_off_prior)

        decoded_samples = decoded_samples.reshape(-1, *decoded_samples.shape[2:])
        prior_samples = prior_samples.reshape(-1, *prior_samples.shape[2:])


        decoded_mu, mu_weights = self.encode_mu(y, decoded_samples) # B x T x D
        mu = mu_weights.matmul(prior_samples.swapaxes(0,1)).swapaxes(0,1)

        lambda_diag_post, lambda_off_post = self.encode_lambda(decoded_samples, prior_samples, decoded_mu, mu)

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

def initialize_network(model, timestep_classification=False):
    hidden_dim = 128 # 64 for SAWB? 128 for others?
    
    # all conv
    net_query_arch = {'n_layers': 3,
                    'n_in': 84,
                    'n_units': hidden_dim,
                    'connection_type': 'sequential',
                    'activation': 'gelu',
                    'batch_norm': False,
                    'layer_norm': True,
                    'weight_norm': False,
                    'dropout': False}

    net_key_arch = {'n_layers': 3, 
                    'n_in': 84,
                    'n_units': hidden_dim,
                    'connection_type': 'sequential',
                    'activation': 'gelu',
                    'batch_norm': False,
                    'layer_norm': True,
                    'weight_norm': False,
                    'dropout': False}

    net_attn_arch = {'dim': hidden_dim,
                    'timestep_classification': False}
    
    net_arch = {'net_query': net_query_arch,
                'net_key': net_key_arch,
                'xattention': net_attn_arch}

    net_init = {}
    
    return GaussMarkovCholeskyDKS(model.N, model.state_dim, 
                                  transform=model.transform, 
                                  timestep_classification=timestep_classification, 
                                  net_arch=net_arch, net_init=net_init)

def train_amortized(model, y, num_samples_prior, 
                    num_samples, infer_iters, infer_lr, print_every, 
                    timestep_classification=False, learn_clusters=False, 
                    learn_covs=False, init_file=None, old_param=False, 
                    data_file=None, test_name=None, run_name=None, lambda_override=None):

    if data_file is not None:
        dataset = TensorDataset(*torch.load(data_file))
        if hasattr(model, 'param_names'):
            dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
        else:
            dataloader = DataLoader(dataset, batch_size=128, shuffle=False)
        y = next(iter(dataloader))[0]
        iterator = iter(dataloader)
        batches_left = len(iterator)

    if init_file is None:
        q_x = initialize_network(model, timestep_classification=timestep_classification)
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

#         try:
        if data_file is not None:
            if batches_left == 0:
                iterator = iter(dataloader)
                batches_left = len(iterator)

            y = next(iterator)[0]
            batches_left = batches_left - 1
            prior_samples, decoded_samples = model.sample_post(y, num_samples=num_samples_prior)
        else:
            prior_samples, decoded_samples = model.sample_post(y, num_samples=num_samples_prior)

        q_x.encode(y, prior_samples, decoded_samples)
        loss, nat_params, mean_params, seq_loss = calc_elbo_dks(num_samples, q_x, model, y, seed=None)

#         except ValueError:
#             print("Exiting early on iteration {}".format(jt))
#             break

        loss_hist.append(loss.item())
        seq_losses.append(seq_loss.detach())

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            pbar.write('Iterative refinement {} loss: {}'.format(jt, loss))

        if jt < infer_iters:
            loss.backward()
            optimizer.step()

        pbar.update(1)

    print('Inference successful - final loss:', loss.item())
    # allows for deepcopying
#     q_x.info = q_x.info.detach().requires_grad_()
#     q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
#     q_x.chol_off = q_x.chol_off.detach().requires_grad_()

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

# def train_refine(q_x, device, model, infer_lr, infer_iters, y_dict, num_samples,
#                    seed=0, print_every=10, nat_grad=True, optimize_natparams=True, 
#                    optimize_mu=False, num_samples_prior=500, debug_mode=False, lr_decay_factor=1.,
#                    max_grad_norm=None, init_file=None, automatic=False, normalize_grads=False,
#                    copy_init=True, train_mode=False, test_name=None, run_name=None): 
#     torch.manual_seed(seed)
#     print('seed', seed)
#     print('device', device)
#     sys.stdout.flush()

#     if copy_init:
#         q_x.info = q_x.info.detach().requires_grad_()
#         q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
#         q_x.chol_off = q_x.chol_off.detach().requires_grad_()

#     theta, y, y_idx = y_dict['theta'], y_dict['y'], y_dict['y_idx']
#     if automatic:
#         loss, loss_hist, seq_losses, q_x_init, times = \
#             infer_torch_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
#                   nat_grad=nat_grad, optimize_mu=optimize_mu,
#                   seed=None, train_mode=train_mode, num_samples_prior=num_samples_prior,
#                   print_every=print_every, debug_mode=debug_mode, lr_decay_factor=lr_decay_factor,
#                   copy_init=copy_init, skip_encode=True, max_grad_norm=max_grad_norm, return_times=True)
#     else:
#         loss, loss_hist, seq_losses, q_x_init, times = \
#             infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
#                   nat_grad=nat_grad, optimize_mu=optimize_mu,
#                   seed=None, train_mode=train_mode, num_samples_prior=num_samples_prior,
#                   print_every=print_every, debug_mode=debug_mode, 
#                   copy_init=copy_init, skip_encode=True, max_grad_norm=max_grad_norm, 
#                   lr_decay_factor=lr_decay_factor, normalize_grads=normalize_grads, return_times=True)
#     if loss is not None:
#         print('Inference successful - final loss:', loss.item())
#     else:
#         loss_hist, nat_params, mean_params = loss_hist
#         print('Inference failed - final loss before breaking:', loss_hist[-1])
    
#     out = {'q_x': q_x,
#            'q_x_init': q_x_init,
#            'losses': loss_hist,
#            'seq_losses': seq_losses,
#            'times': times}

#     if loss is None:
#         out['nat_params'] = nat_params
#         out['mean_params'], out['mean_params1'] = mean_params

#     # Save output
#     grad_type = 'nat' if nat_grad else 'reg'
#     optim_param_name = 'info' #'mu' if optimize_mu else 'info'

#     if test_name is not None:
#         save_dir = './results/sim/{}'.format(test_name)
#     else:
#         save_dir = (f'./results/sim/{model.__class__.__name__}'
#                     f'-{model.diffusion_type}/')

#     if not os.path.exists(save_dir):
#         os.makedirs(save_dir)

#     if run_name is not None:
#         out_file = f'{save_dir}/out_{run_name}.pt'
#     else:
#         out_file = f'{save_dir}/{grad_type}grad_analytical_init_{optim_param_name}.pt'
#     torch.save(out, out_file, pickle_module=dill)
#     print('Output saved to', out_file)

#     return out