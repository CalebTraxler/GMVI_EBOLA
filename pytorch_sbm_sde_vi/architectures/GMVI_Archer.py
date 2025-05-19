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
from architectures.GMVI_reg import GaussMarkovRegParam
from scipy.cluster.vq import kmeans
from tqdm import tqdm
import os
import sys
import dill
from scipy import interpolate

class GaussMarkovArcher(GaussMarkovRegParam):
    def __init__(self, T, state_dim, transform=None, lds=True, net_arch=None, net_init={}):
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T, self.state_dim = T, state_dim
        #print(net_arch, net_init)
        self.lds = lds
        self.optimize_mu = True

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

        if lds:
            if 'A' in net_init.keys():
                self.A = nn.Parameter(net_init['A'])
            else:
                raise NotImplementedError

            if 'Q' in net_init.keys():
                self.Q = nn.Parameter(net_init['Q'])
            else:
                raise NotImplementedError
        else:
            if 'net_off' in net_init.keys():
                self.net_off = net_init['net_off']
            else:
                self.net_off = MultiLayerPerceptron(**net_arch['net_off'])

            if 'chol_off' in net_init.keys():
                self.chol_off_layer = net_init['chol_off']
            else:
                self.chol_off_layer = Dense(net_arch['net_off']['n_units'], self.state_dim * self.state_dim)

        self.to(self.device)

        # Fully optimized variational parameters
        self.mu = None
        self.chol_diag = None
        self.chol_off = None

    def encode(self, data):
        # data.shape == (batch_size, T, D)
        batch_size = data.shape[0]

        h_y = self.net_obs(data)  # (batch_size, T, num_units)
        mu = self.loc_obs(h_y)  + data # (batch_size, T, D)
        chol_diag_obs_out = self.chol_diag_obs(h_y).reshape(batch_size, -1, self.state_dim, self.state_dim).tril()
        if self.lds:
            # compute LDS parameters
            Q_chol = self.arg_transforms['chol_diag'](self.Q)
            Q = Q_chol.matmul(Q_chol.T)
            QA = Q.matmul(self.A)
            ATQA = self.A.T.matmul(QA) + Q

            # compute likelihood contribution
            lambda_off = torch.zeros_like(chol_diag_obs_out[...,:-1,:,:]) + QA
            lambda_diag_prior = torch.zeros_like(chol_diag_obs_out) + ATQA

            # add in observation contribution
            lambda_diag_obs = (chol_diag_obs_out).exp().tril().triu()
            self.lambda_diag_obs = lambda_diag_obs.detach()
            
            lambda_diag = lambda_diag_prior + lambda_diag_obs
            chol_diag, chol_off = self.nat_to_unc(lambda_diag, lambda_off)

            batched_block_trid_matmul = torch.vmap(block_trid_matmul)
            eta = batched_block_trid_matmul(lambda_diag_obs, torch.zeros_like(lambda_off), mu)
            new_mu = self.mu_from_nat(self.arg_transforms['chol_diag'](chol_diag), chol_off, eta)
            self.mu, self.chol_diag, self.chol_off = new_mu, chol_diag + 0., chol_off + 0.
        else:
            paired_data = [data[...,:-1,:], data[...,1:,:]]
            paired_data = torch.concatenate(paired_data, axis=-1) # (batch_size, T-1, 2D)
            h_off = self.net_off(paired_data)
            chol_off_obs_out = self.chol_off_layer(h_off).reshape(batch_size, -1, self.state_dim, self.state_dim) 
            chol_diag_obs_out = chol_diag_obs_out + torch.eye(2).to(h_off.device) * 10# temporary fix
            self.mu, self.chol_diag, self.chol_off = mu, chol_diag_obs_out, chol_off_obs_out

        self.chol_diag.retain_grad()     # (batch_size, T, D, D)
        self.chol_off.retain_grad()      # (batch_size, T - 1, D, D)
        self.mu.retain_grad()          # (batch_size, T, D)

    def step(self, lr, g, train_mode=False):
        mu_grad, chol_diag_grad, chol_off_grad = g
        self.mu = self.mu - lr * mu_grad
        if not train_mode:
            self.mu = self.mu.detach().requires_grad_()
        if type(lr) is float:
            lr_mat = lr
        else:
            lr_mat = lr.unsqueeze(-1)
        self.chol_diag = self.chol_diag - lr_mat * chol_diag_grad
        self.chol_off = self.chol_off - lr_mat * chol_off_grad
        if not train_mode:
            self.chol_diag = self.chol_diag.detach().requires_grad_()
            self.chol_off = self.chol_off.detach().requires_grad_()


def initialize_network(model, lds=True, transformer=False):

    net_off_arch = {'n_layers': 3, #3,
                      'n_in': 2 * model.state_dim, #(y_t, )
                      'n_units': 128, #128,
                      'connection_type': 'residual',
                      'activation': 'gelu',
                      'batch_norm': False,
                      'layer_norm': True,
                      'weight_norm': False,
                      'dropout': False,
                      'transformer': transformer}
    
    net_obs_arch = {'n_layers': 3,
                    'n_in': model.state_dim,
                    'n_units': 128,
                    'connection_type': 'residual',
                    'activation': 'gelu',
                    'batch_norm': False,
                    'layer_norm': True,
                    'weight_norm': False,
                    'dropout': False,
                    'transformer': transformer}

    net_arch = {'net_off': net_off_arch,
                'net_obs': net_obs_arch}

    A = torch.eye(model.state_dim)
    Q = torch.eye(model.state_dim)
    net_init = {'A': A,
                'Q': Q}
    
    return GaussMarkovArcher(model.N, model.state_dim,
                             transform=model.transform, lds=lds,
                             net_arch=net_arch, net_init=net_init)


def train_amortized(model, theta, y, y_idx, num_samples, infer_iters, infer_lr, 
                    print_every, lds=True, transformer=False, init_file=None, 
                    data_file=None, test_name=None, run_name=None):

    if data_file is not None:
        dataset = TensorDataset(*torch.load(data_file))
        dataloader = DataLoader(dataset, batch_size=128, shuffle=True)
        theta, _, y, y_idx = next(iter(dataloader))
        iterator = iter(dataloader)
        batches_left = len(iterator)

    if init_file is None:
        q_x = initialize_network(model, lds=lds, transformer=transformer)
        optim_state = None
    else:
        loaded = torch.load(init_file)
        q_x = loaded['q_x']
        optim_state = loaded.get('optim')

    q_x_init = copy.deepcopy(q_x)
    q_x_init.encode(y)

    optimizer = optim.Adam(q_x.parameters(), lr=infer_lr)
    if optim_state is not None:
        optimizer.load_state_dict(optim_state)
    loss = torch.tensor(np.inf)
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

            if not y_idx.all() and y_idx.dtype is torch.bool:
                interpolated_y = y.clone().cpu().numpy()
                for i in range(y_idx.shape[0]):
                    interp_fn = interpolate.interp1d(torch.where(y_idx[i])[0].cpu(), y[i][y_idx[i]].cpu(), 
                                                     axis=0, fill_value="extrapolate", assume_sorted=True)
                    interpolated_y[i] = interp_fn(np.arange(y_idx.shape[1]))

                q_x.encode(torch.tensor(interpolated_y, dtype=y.dtype, device=y.device))
            else:
                q_x.encode(y)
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
    q_x.mu = q_x.mu.detach().requires_grad_()
    q_x.chol_diag = q_x.chol_diag.detach().requires_grad_()
    q_x.chol_off = q_x.chol_off.detach().requires_grad_()

    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses,
#            'seq_losses': mean_params[0], # dissertation figures
           'optim': optimizer.state_dict()}

    # Save output
    grad_type = 'reg'#'nat' if nat_grad else 'reg'
    optim_param_name = 'mu' #'mu' if optimize_mu else 'info'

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


# from tqdm import trange
# new_y = y.clone().cpu().numpy()
# grid = np.arange(y.shape[1])
# for i in trange(y.shape[0]):
#     inds = torch.where(y_idx[i])[0].cpu()
#     new_y[i,:,0] = np.interp(x=grid, xp=inds, fp=new_y[i][inds,0])
#     new_y[i,:,1] = np.interp(x=grid, xp=inds, fp=new_y[i][inds,1])