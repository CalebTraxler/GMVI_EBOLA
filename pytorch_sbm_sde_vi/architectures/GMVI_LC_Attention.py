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

class GaussMarkovCholeskyLCA(GaussMarkovNatParam):
    def __init__(self, T, state_dim, K=16, timestep_classification=False, transform=None, net_arch=None, net_init={}):
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T, self.K, self.state_dim = T, K, state_dim
        #print(net_arch, net_init)

        self.timestep_classification=timestep_classification
        self.beta = nn.Parameter(torch.zeros(4))

        # Encode model parameters theta
        if 'net_prior' in net_init.keys():
            self.net_prior = net_init['net_prior']
        else:
            self.net_prior = MultiLayerPerceptron(**net_arch['net_prior'])

        if 'loc_prior' in net_init.keys():
            self.loc_prior = net_init['loc_prior']
        else:
            self.loc_prior = Dense(net_arch['net_prior']['n_units'], self.state_dim)

        if 'chol_diag_prior_net' in net_init.keys():
            self.chol_diag_prior_net = net_init['chol_diag_prior_net']
        else:
            self.chol_diag_prior_net = Dense(net_arch['net_prior']['n_units'], self.K)

        if 'chol_diag_prior_vals' in net_init.keys():
            net_init['chol_diag_prior_vals'].shape == (self.K, self.state_dim, self.state_dim)
            self.chol_diag_prior_vals = nn.Parameter(net_init['chol_diag_prior_vals'])
            self.learn_clusters=False
            self.learn_covs=False
        else:
            raise NotImplementedError

        if 'chol_off_prior_vals' in net_init.keys():
            self.chol_off_prior_vals = nn.Parameter(net_init['chol_off_prior_vals'])
            self.chol_off_transform = LogitTransform(lower=-0.5, upper=0.5)
        else:
            raise NotImplementedError

        # Encode observations y
        if 'net_obs' in net_init.keys():
            self.net_obs = net_init['net_obs']
        else:
            self.net_obs = MultiLayerPerceptron(**net_arch['net_obs'])

        if 'loc_obs' in net_init.keys():
            self.loc_obs = net_init['loc_obs']
        else:
            self.loc_obs = Dense(net_arch['net_obs']['n_units'], self.state_dim)

        if 'chol_diag_obs' in net_init.keys():
            self.chol_diag_obs = net_init['chol_diag_obs']
        else:
            self.chol_diag_obs = Dense(net_arch['net_obs']['n_units'], self.state_dim * self.state_dim)

        # new
#         if 'net_query' in net_init.keys():
#             self.net_query = net_init['net_query']
#         else:
#             self.net_query = MultiLayerPerceptron(**net_arch['net_query'])

#         if 'net_key' in net_init.keys():
#             self.net_key = net_init['net_key']
#         else:
#             self.net_key = MultiLayerPerceptron(**net_arch['net_key'])

#         if 'query_out' in net_init.keys():
#             self.query_out = net_init['query_out']
#         else:
#             self.query_out = Dense(net_arch['net_query']['n_units'], net_arch['net_query']['n_units'])

#         if 'key_out' in net_init.keys():
#             self.key_out = net_init['key_out']
#         else:
#             self.key_out = Dense(net_arch['net_key']['n_units'], net_arch['net_key']['n_units'])

        num_layers = 3
        if 'net_query' in net_init.keys():
            self.net_query = net_init['net_query']
        else:
            self.net_query = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_query']) for i in range(num_layers)])

        if 'net_residual' in net_init.keys():
            self.net_residual = net_init['net_residual']
        else:
            self.net_residual = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_query']) for i in range(num_layers-1)])

        if 'net_key' in net_init.keys():
            self.net_key = net_init['net_key']
        else:
            self.net_key = nn.ModuleList([MultiLayerPerceptron(**net_arch['net_key']) for i in range(num_layers)])

        if 'xattention' in net_init.keys():
            self.xattention = net_init['xattention']
        else:
            self.xattention = nn.ModuleList([XAttention(**net_arch['xattention']) for i in range(num_layers)])

        self.to(self.device)

        # Fully optimized variational parameters
        self.info = None
        self.chol_diag = None
        self.chol_off = None

    def weighted_sum(self, weights, vals):
        # Take weighted sum (B, T, K), (K, D, D)
        w = weights.unsqueeze(-1).unsqueeze(-1)        # (B, T, K, 1, 1)
        return (w * vals).sum(-3)                          # (B, T, D, D)

    def encode_lambda(self, h_theta, h_y, obs_idx):
        # Prior contribution: Cholesky_inv(diag_x, off_x)
        batch_size, num_obs, _ = h_y.shape
        
        if self.learn_clusters:
            chol_diag_prior_vals = self.chol_diag_prior_vals
        else:
            with torch.no_grad():
                chol_diag_prior_vals = self.chol_diag_prior_vals + 0.
        
        # Lambda_x
        lambda_prior_probs = torch.softmax(self.chol_diag_prior_net(h_theta),-1) # (batch_size, T, K)
        lambda_diag_prior_vals, _ = self.unc_to_nat(chol_diag_prior_vals, None, unc_diag=True)
        self.lambda_prior_probs = lambda_prior_probs.detach()
        lambda_diag_prior = self.weighted_sum(lambda_prior_probs, lambda_diag_prior_vals)
        chol_diag_prior_vals = torch.linalg.cholesky(lambda_diag_prior)     # (B, T, D, D)
        if self.chol_off_prior_vals.ndim == 2:
            chol_off_prior_vals = self.chol_off_prior_vals * torch.ones(batch_size, lambda_prior_probs.shape[-2]-1, 1, 1, device=self.device)   # (B, T, D, D) 
            lambda_diag_prior, lambda_off_prior = self.unc_to_nat(chol_diag_prior_vals, chol_off_prior_vals, unc_diag=False)
        else:
            if self.learn_covs:
                C = self.chol_off_prior_vals
            else:
                with torch.no_grad():
                    C = self.chol_off_prior_vals
            chol_off_prior_vals = self.chol_off_transform.inv(C).diag_embed() * torch.ones(batch_size, lambda_prior_probs.shape[-2]-1, 1, 1, device=self.device)
            lambda_off_prior = chol_diag_prior_vals[:,1:].matmul(chol_off_prior_vals).matmul(chol_diag_prior_vals[:,:-1].mT)

        self.lambda_diag_prior, self.lambda_off_prior = lambda_diag_prior.detach(), lambda_off_prior.detach()
        # Obs contribution: Cholesky_inv(diag_y)
        chol_diag_obs_out = self.chol_diag_obs(h_y).reshape(batch_size, -1, self.state_dim, self.state_dim).tril() # (batch_size, num_obs, state_dim, state_dim)
        lambda_diag_obs = self.unc_to_nat(chol_diag_obs_out)[0] # (batch_size, num_obs, state_dim, state_dim)
        self.lambda_diag_obs = lambda_diag_obs.detach()
        self.chol_diag_obs_out = chol_diag_obs_out.detach()
        
        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_post = lambda_diag_prior.clone()
        lambda_off_post = lambda_off_prior.clone()
        if obs_idx.dtype is torch.bool:
            mask = obs_idx.unsqueeze(-1).unsqueeze(-1)
            lambda_diag_obs = torch.where(mask, lambda_diag_obs, torch.zeros_like(lambda_diag_obs))
            lambda_diag_post = lambda_diag_post + lambda_diag_obs
            row_idx = None
        else:
            row_idx = torch.arange(batch_size, dtype=torch.int, device=self.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device) # (batch_size, num_obs)
            lambda_diag_post[row_idx, obs_idx] += lambda_diag_obs
        assert torch.all(constraints.positive_definite.check(lambda_diag_post))
        lambda_diag_obs, row_idx = None, None
        return lambda_diag_post, lambda_off_post, (lambda_diag_prior, lambda_off_prior, lambda_diag_obs, row_idx)

    def encode_eta(self, y, y_idx, prior_samples, lambda_diag_post, lambda_off_post):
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
            pred, w = self.xattention[i](query, key, prior_samples)
            log_weights = log_weights + w

        mu = (torch.softmax(log_weights, -1).unsqueeze(-1).unsqueeze(-1) * prior_samples).sum(-3)

        # optim version
#         losses = [] # TODO remove
    
#         v = prior_samples.detach()
#         weights = torch.zeros(batch_size, v.shape[0]).to(self.device)
#         lr = 1e-1 # 1e-4 when operating on dense
#         for i in range(2000):
#             weights = weights.detach().requires_grad_()
#             probs = torch.softmax(weights, axis=-1).unsqueeze(-1).unsqueeze(-1)
#             pred = (probs * v).sum(-3)
#             loss = ((pred - y)[y_idx]**2).sum()/v.shape[1]/v.shape[2] # /pred
#             loss.backward()
#             losses.append(loss.detach()) # TODO remove
#             weights = weights - lr * weights.grad
#         mu = pred.detach()
#         self.losses = losses # TODO remove

        batched_block_trid_matmul = torch.vmap(block_trid_matmul)
        eta_post = batched_block_trid_matmul(lambda_diag_post, lambda_off_post, mu) # (T, D)

        return eta_post

    def encode(self, data, obs_idx, theta=None):
        # data.shape == (batch_size, num_obs, D)
        # obs_idx.shape == (batch_size, num_obs)
        # theta.shape == (batch_size, T, D+2D^2)

        # theta input
        loc_prior, cov_pair_prior, prior_samples = theta # (B, T, D), (B, T, 2D, 2D), and (M, T, D)
        cov_diag_prior = torch.cat((cov_pair_prior[:, :, :self.state_dim, :self.state_dim],
                                    cov_pair_prior[:, -1, self.state_dim:, self.state_dim:].unsqueeze(-3)), dim=-3)
        theta_input = torch.cat([loc_prior, cov_diag_prior.flatten(-2)], -1) # (B, T, D + D**2)

        h_theta = self.net_prior(theta_input)  # (batch_size, T, num_units)

        obs_input = torch.cat([data[0], data[1]], -1)
        self.y = data[0]
        self.obs_lps = data[1]
        h_y = self.net_obs(obs_input)          # (batch_size, num_obs, num_units)

        # Reset precision (inv(covariance)) parameters
        if hasattr(self, 'lambda_override'):
            lambda_diag_post, lambda_off_post = self.lambda_override
            lambda_diag_post = lambda_diag_post.detach().requires_grad_()
            lambda_off_post = lambda_off_post.detach().requires_grad_()
        else:
            lambda_diag_post, lambda_off_post, _ = self.encode_lambda(h_theta, h_y, obs_idx)
        self.lambda_diag_post, self.lambda_off_post = lambda_diag_post.detach(), lambda_off_post.detach()

        self.chol_diag, self.chol_off = self.nat_to_unc(lambda_diag_post, lambda_off_post)
        self.chol_diag.retain_grad()     # (batch_size, T, D, D)
        self.chol_off.retain_grad()      # (batch_size, T - 1, D, D)

        # Reset information (inv(covariance) * loc) parameters
        self.info = self.encode_eta(data[0], obs_idx, prior_samples, lambda_diag_post, lambda_off_post)
        self.info.retain_grad()          # (batch_size, T, D)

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

    net_prior_arch = {'n_layers': 3, #3,
                      'n_in': model.state_dim + model.state_dim**2, #(y_t, )
                      'n_units': 128, #128,
                      'connection_type': 'residual',
                      'activation': 'gelu',
                      'batch_norm': False,
                      'layer_norm': True,
                      'weight_norm': False,
                      'dropout': False}
    
    net_obs_arch = {'n_layers': 3,
                    'n_in': 2 * model.state_dim,
                    'n_units': 128,
                    'connection_type': 'residual',
                    'activation': 'gelu',
                    'batch_norm': False,
                    'layer_norm': True,
                    'weight_norm': False,
                    'dropout': False}

#     net_query_arch = {'n_layers': 3,
#                     'n_in': model.state_dim,
#                     'n_units': 128,
#                     'connection_type': 'sequential',
#                     'activation': 'gelu',
#                     'batch_norm': False,
#                     'layer_norm': True,
#                     'weight_norm': False,
#                     'dropout': False,
#                     'conv': True,
#                     'filter_size': 5}

#     net_key_arch = {'n_layers': 2, 
#                     'n_in': model.state_dim,
#                     'n_units': 128,
#                     'connection_type': 'residual',
#                     'activation': 'gelu',
#                     'batch_norm': False,
#                     'layer_norm': True,
#                     'weight_norm': False,
#                     'dropout': False}

#     # all dense
#     net_query_arch = {'n_layers': 3,
#                     'n_in': model.state_dim,
#                     'n_units': 128,
#                     'connection_type': 'sequential',
#                     'activation': 'gelu',
#                     'batch_norm': False,
#                     'layer_norm': True,
#                     'weight_norm': False,
#                     'dropout': False}

#     net_key_arch = {'n_layers': 3, 
#                     'n_in': model.state_dim,
#                     'n_units': 128,
#                     'connection_type': 'sequential',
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
                    'dropout': False,
                    'conv': True, # was off for other methods
                    'filter_size': 7}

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
    
    net_arch = {'net_prior': net_prior_arch,
                'net_obs': net_obs_arch,
                'net_query': net_query_arch,
                'net_key': net_key_arch,
                'xattention': net_attn_arch}

    if old_param:
        chol_off_prior_vals = off/2
    else:
#         chol_off_prior_vals = torch.tensor([-2., -2., -2.])
        chol_off_prior_vals = torch.tensor([-10., -10.])
    net_init = {'chol_diag_prior_vals': centroids,
                'chol_off_prior_vals': chol_off_prior_vals} # arbitrarily reduce the amount of correlation to prevent "not PSD"
    
    return GaussMarkovCholeskyLCA(model.N, model.state_dim, 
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
        loss, loss_hist, seq_losses, q_x_init = \
            infer_torch_optim(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                  nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=train_mode, num_samples_prior=num_samples_prior,
                  print_every=print_every, debug_mode=debug_mode, lr_decay_factor=lr_decay_factor,
                  copy_init=copy_init, skip_encode=True, max_grad_norm=max_grad_norm)
    else:
        loss, loss_hist, seq_losses, q_x_init = \
            infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
                  nat_grad=nat_grad, optimize_mu=optimize_mu,
                  seed=None, train_mode=train_mode, num_samples_prior=num_samples_prior,
                  print_every=print_every, debug_mode=debug_mode, 
                  copy_init=copy_init, skip_encode=True, max_grad_norm=max_grad_norm, 
                  lr_decay_factor=lr_decay_factor, normalize_grads=normalize_grads)
    if loss is not None:
        print('Inference successful - final loss:', loss.item())
    else:
        loss_hist, nat_params, mean_params = loss_hist
        print('Inference failed - final loss before breaking:', loss_hist[-1])
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses}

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
                        learn_clusters=False, learn_covs=False, lambda_override=None,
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
            if automatic:
                loss, _, seq_loss = infer_torch_optim(inner_infer_lr, inner_infer_iters, num_samples, 
                                         q_x, model, theta, y, y_idx, nat_grad=nat_grad,
                                         optimize_mu=False, seed=None, train_mode=True, skip_encode=True, 
                                         copy_init=False, print_every=print_every, debug_mode=False, mean_loss=False,
                                         lr_decay_factor=lr_decay_factor, max_grad_norm=max_grad_norm)[:3]
            else:
                loss, _, seq_loss = infer(inner_infer_lr, inner_infer_iters, num_samples,
                             q_x, model, theta, y, y_idx, nat_grad=nat_grad, optimize_mu=False,
                             seed=None, train_mode=True, skip_encode=True, copy_init=False,
                             print_every=print_every, debug_mode=False, learn_lr=learn_lr,
                             mean_loss=False, lr_decay_factor=lr_decay_factor, 
                             max_grad_norm=max_grad_norm, normalize_grads=normalize_grads)[:3]

        except ValueError:
            print("Exiting early on iteration {}".format(jt))
            break

        loss_hist.append(loss.item())
        seq_losses.append(seq_loss[-1].detach())

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            pbar.write('Iterative refinement {} loss: {}'.format(jt, loss))
#             out = {'q_x': q_x,
#                    'q_x_init': q_x_init,
#                    'losses': loss_hist,
#                    'seq_losses': seq_losses}
#             out_file = f'{save_dir}/checkpoint_LC_{jt}.pt'
#             torch.save(out, out_file, pickle_module=dill)
        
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