import torch
from torch import distributions as D
from torch.distributions import constraints
from torch import nn
from torch.autograd import forward_ad as fwAD
import numpy as np
from modules import *
from transform import *
from semi_amortized_utils import *
from architectures.GMVI_nat import GaussMarkovNatParam
from scipy.cluster.vq import kmeans
import sys

class GaussMarkovCholeskyLC(GaussMarkovNatParam):
    def __init__(self, T, state_dim, K=16, transform=None, net_arch=None, net_init={}):
        # Initialize base dist eps_t
        super().__init__(transform)
        self.dist = D.normal.Normal
        self.T, self.K, self.state_dim = T, K, state_dim
        #print(net_arch, net_init)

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
        else:
            raise NotImplementedError

        if 'chol_off_prior_vals' in net_init.keys():
            assert net_init['chol_off_prior_vals'].shape == (self.state_dim, self.state_dim)
            self.chol_off_prior_vals = nn.Parameter(net_init['chol_off_prior_vals'])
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
        
        # Lambda_x
        lambda_prior_probs = torch.softmax(self.chol_diag_prior_net(h_theta),-1) # (batch_size, T, K)
        lambda_diag_prior_vals, _ = self.unc_to_nat(self.chol_diag_prior_vals, None, unc_diag=True)
        chol_diag_prior_vals = torch.linalg.cholesky(self.weighted_sum(lambda_prior_probs, lambda_diag_prior_vals))     # (B, T, D, D)
        chol_off_prior_vals = self.chol_off_prior_vals * torch.ones(batch_size, lambda_prior_probs.shape[-2]-1, 1, 1, device=self.device)   # (B, T, D, D) 
        lambda_diag_prior, lambda_off_prior = self.unc_to_nat(chol_diag_prior_vals, chol_off_prior_vals, unc_diag=False)

        # Obs contribution: Cholesky_inv(diag_y)
        chol_diag_obs_out = self.chol_diag_obs(h_y).reshape(batch_size, -1, self.state_dim, self.state_dim).tril() # (batch_size, num_obs, state_dim, state_dim)
        lambda_diag_obs, _ = self.unc_to_nat(chol_diag_obs_out) # (batch_size, num_obs, state_dim, state_dim)

        # Lambda = Cholesky_inv(diag_x, off_x) + Cholesky_inv(diag_y)
        lambda_diag_post = lambda_diag_prior * torch.ones((batch_size, 1, 1, 1), device=self.device) # (batch_size, T, D, D)
        lambda_off_post = lambda_off_prior * torch.ones((batch_size, 1, 1, 1), device=self.device)   # (batch_size, T - 1, D, D)
        if obs_idx.dtype is torch.bool:
            mask = obs_idx.unsqueeze(-1).unsqueeze(-1)
            lambda_diag_obs = torch.where(mask, lambda_diag_obs, torch.zeros_like(lambda_diag_obs))
            lambda_diag_post = lambda_diag_post + lambda_diag_obs
            row_idx = None
        else:
            row_idx = torch.arange(batch_size, dtype=torch.int, device=self.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device) # (batch_size, num_obs)
            lambda_diag_post[row_idx, obs_idx] += lambda_diag_obs
        assert torch.all(constraints.positive_definite.check(lambda_diag_post))

        return lambda_diag_post, lambda_off_post, (lambda_diag_prior, lambda_off_prior, lambda_diag_obs, row_idx)

    def encode_eta(self, h_theta, h_y, loc_prior, obs, obs_idx, lambda_diag_prior, lambda_off_prior, lambda_diag_obs, row_idx):
        # Prior contribution: Lambda_x mu_x
        batch_size, num_obs, _ = h_y.shape
        if h_theta is not None:
            loc_prior_out = self.loc_prior(h_theta) + loc_prior # manually add in location prior
        else:
            loc_prior_out = self.loc_prior
        batched_block_trid_matmul = torch.vmap(block_trid_matmul)
        eta_prior = batched_block_trid_matmul(lambda_diag_prior, lambda_off_prior,  loc_prior_out) # (T, D)
        
        # Obs contribution: Lambda_y mu_y
        loc_obs_out = self.loc_obs(h_y) + obs# (batch_size, num_obs, state_dim)
        eta_obs = (lambda_diag_obs @ loc_obs_out.unsqueeze(-1)).squeeze() # (batch_size, num_obs, state_dim)
        
        # eta = Lambda_x mu_x + Lambda_y mu_y
        if row_idx is None:
            mask = obs_idx.unsqueeze(-1)
            eta_obs = torch.where(mask, eta_obs, torch.zeros_like(eta_obs))
            eta_post = eta_prior + eta_obs
        else:
            eta_post = eta_prior * torch.ones((batch_size, 1, 1), device=self.device) # (batch_size, T, D)
            eta_post[row_idx, obs_idx] += eta_obs # (batch_size, num_obs, state_dim)

        return eta_post

    def encode(self, data, obs_idx, theta=None):
        # data.shape == (batch_size, num_obs, D)
        # obs_idx.shape == (batch_size, num_obs)
        # theta.shape == (batch_size, T, D+2D^2)

        # theta input
        loc_prior, cov_pair_prior = theta # (B, T, D) and (B, T, 2D, 2D)
        cov_diag_prior = torch.cat((cov_pair_prior[:, :, :self.state_dim, :self.state_dim],
                                    cov_pair_prior[:, -1, self.state_dim:, self.state_dim:].unsqueeze(-3)), dim=-3)
        theta_input = torch.cat([loc_prior, cov_diag_prior.flatten(-2)], -1) # (B, T, D + D**2)

        h_theta = self.net_prior(theta_input)  # (batch_size, T, num_units)

        obs_input = torch.cat([data[0], data[1]], -1)
        h_y = self.net_obs(obs_input)          # (batch_size, num_obs, num_units)

        # Reset precision (inv(covariance)) parameters
        lambda_diag_post, lambda_off_post, lambda_tmp = self.encode_lambda(h_theta, h_y, obs_idx)
        self.chol_diag, self.chol_off = self.nat_to_unc(lambda_diag_post, lambda_off_post)
        self.chol_diag.retain_grad()     # (batch_size, T, D, D)
        self.chol_off.retain_grad()      # (batch_size, T - 1, D, D)

        # Reset information (inv(covariance) * loc) parameters
        self.info = self.encode_eta(h_theta, h_y, loc_prior, data[0], obs_idx, *lambda_tmp)
        self.info.retain_grad()          # (batch_size, T, D)

    def step(self, lr, g):
        info_grad, chol_diag_grad, chol_off_grad = g
        self.info = self.info - lr * info_grad
        self.chol_diag = self.chol_diag - lr * chol_diag_grad
        self.chol_off = self.chol_off - lr * chol_off_grad

        
def get_cov_clusters(model, theta, num_samples, K):
    _, cov_pair_prior = get_prior_features(model, theta, num_samples)
    cov_diag_prior = torch.cat((cov_pair_prior[:, :, :model.state_dim, :model.state_dim],
                                cov_pair_prior[:, -1, model.state_dim:, model.state_dim:].unsqueeze(-3)), dim=-3)
    cov_off_prior = cov_pair_prior[:, :, model.state_dim:, :model.state_dim]
    lambda_diag_prior, lambda_off_prior = block_trid_inv(cov_diag_prior, cov_off_prior)

    # get centroids
    data = lambda_diag_prior.reshape(-1, 4)
    centroids = kmeans(data.cpu(), K)[0]
    
    # get off-diagonal initialization
    chol_off = GaussMarkovNatParam(None).nat_to_unc(lambda_diag_prior, lambda_off_prior)[1]
    return torch.tensor(centroids.reshape(K, 2, 2)).to(theta.device), chol_off.mean(0).mean(0)


def initialize_network(model, theta, num_samples, K):
    centroids, off = get_cov_clusters(model, theta, num_samples, K) # 1000, 16
    centroids = LowerCholeskyTransform(SoftplusTransform()).inv(centroids/10)

    net_prior_arch = {'n_layers': 3,
                      'n_in': model.state_dim + model.state_dim**2, #(y_t, )
                      'n_units': 16,
                      'connection_type': 'residual',
                      'activation': 'relu',
                      'batch_norm': False,
                      'layer_norm': True,
                      'weight_norm': False,
                      'dropout': False}
    
    net_obs_arch = {'n_layers': 3,
                    'n_in': 2 * model.state_dim,
                    'n_units': 16,
                    'connection_type': 'residual',
                    'activation': 'relu',
                    'batch_norm': False,
                    'layer_norm': True,
                    'weight_norm': False,
                    'dropout': False}

    net_arch = {'net_prior': net_prior_arch,
                'net_obs': net_obs_arch}

    net_init = {'chol_diag_prior_vals': centroids,
                'chol_off_prior_vals': off/20} # arbitrarily reduce the amount of correlation to prevent "not PSD"
    
    return GaussMarkovCholeskyLC(model.N, model.state_dim, 
                                 K=K, transform=model.transform, 
                                 net_arch=net_arch, net_init=net_init)

def train_amortized(model, theta, y, y_idx, K, 
                    num_samples_prior, num_samples,
                    infer_iters, infer_lr, print_every):

    prior_features, obs_features = get_encoder_input(model, theta, y,
                                                     num_samples=num_samples_prior)
    q_x = initialize_network(model, theta, num_samples_prior, K)
    q_x_init = copy.deepcopy(q_x)
    q_x_init.encode(obs_features, y_idx, theta=prior_features)

    optimizer = optim.Adam(q_x.parameters(), lr=infer_lr)
    loss = np.inf
    loss_hist = []
    seq_losses = []
    
    # Fully-optimized inference loop
    batch_size = y.shape[0]
    for jt in range(infer_iters + 1):
        optimizer.zero_grad()

        try:
            q_x.encode(obs_features, y_idx, theta=prior_features)
            loss, nat_params, mean_params, seq_loss = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None)
        except ValueError:
            print("Exiting early on iteration {}".format(jt))
            break

        loss_hist.append(loss.item())
        seq_losses.append(seq_loss)

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            print('Iterative refinement {} loss: {}'.format(jt, loss))
        
        if jt < infer_iters:
            # Backward and step
            loss.backward()
            optimizer.step()

    print('Inference successful - final loss:', loss.item())

    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist,
           'seq_losses': seq_losses}

    return out