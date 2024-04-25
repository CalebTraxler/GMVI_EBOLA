import copy, sys, os, time
import torch
from torch import distributions as D
from torch import optim

from models import SCON
from modules import *
from pretrain_enc_theta1 import *
from transform import *
from pretrain_new_arch import *
from LogitNormal import *

torch.set_default_dtype(torch.float64)

def pretrain(model, lr, num_iters, batch_size, net_arch, net_init,
             num_prior_samples=500, print_every=None, seed=0, network=MultivariateGaussianNetworkLC,
             y_test=None, y_test_idx=None, theta_test=None, progress_dir=None):
    torch.manual_seed(seed)

    # Init network
    pretrain_net = network(model, net_arch, net_init, transform=None).to(model.device)
    pretrain_net_init = copy.deepcopy(pretrain_net)

    # Optimizer
    #param_groups = [{'params': pretrain_net.net.parameters()},
    #                {'params': pretrain_net.out_loc_x.parameters()},
    #                {'params': pretrain_net.out_loc_y.parameters()}, # , 'lr': lr*0.1
    #                {'params': pretrain_net.out_w_x.parameters()}, #, 'lr': lr*0.1
    #                {'params': pretrain_net.out_w_y.parameters()},
    #                {'params': pretrain_net.chol_lambda_x},
    #                {'params': pretrain_net.chol_lambda_y}] #, 'lr': lr*0.1
    #print(pretrain_net.parameters().get_device(), pretrain_net.parameters().get_device().dtype)
    optimizer = optim.Adagrad(pretrain_net.parameters(), lr = lr, foreach=False) # Adam
    #scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 500], gamma=0.1)
    #scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)
        
    losses = []
    losses_test = []
    cov_hist = []
    
    for i in range(num_iters + 1):
        # Check test sequence
        #if y_test is not None:
        #    with torch.no_grad():
        #        loss_test, q_x_test = infer(pretrain_net, model, theta_test, y_test, y_test_idx, batch_size, num_prior_samples)
        #        losses_test.append(loss_test.item())
        
        optimizer.zero_grad()
        
        # Draw a new batch of training sequences
        #obs_idx = torch.arange(0, model.N, 2) * torch.ones((batch_size, 1), dtype=int)
        theta, x, y, y_idx = model.sample(batch_size, None, obs=True)
        #y = torch.stack(y)
        assert torch.all(x > 0)
        
        loss, q_x = infer(pretrain_net, model, theta, y, y_idx, batch_size, num_prior_samples)
        losses.append(loss.item())

        # Record cov hist
        base_dist = q_x if pretrain_net.transform is None else q_x.base_dist
        cov_hist.append(base_dist.covariance_matrix.detach().mean(0))
        
        loss.backward()
        optimizer.step()
        #scheduler.step()
        
        if print_every is not None and i % print_every == 0:
            if y_test is not None:
                print('Iteration {} loss: {}, test loss: {}'.format(i, loss.item(), loss_test.item()))
            else:
                print('Iteration {} loss: {}'.format(i, loss.item()))
            print('Cov', cov_hist[-1].mean(0))

            if progress_dir is not None:
                progress_file = '{}/iter{}.pt'.format(progress_dir, i)
                a, b = i - print_every + 1, i + 1
                progress_dict = {'net': pretrain_net,
                                 'losses': losses[a:b]}
                if y_test is not None:
                    progress_dict['losses_test'] = losses_test[a:b] #-1
                
                torch.save(progress_dict, progress_file)
                print('Saved progress to', progress_file)

            print()
            sys.stdout.flush()
        
    out = {'net': pretrain_net,
           'net_init': pretrain_net_init,
           'losses': losses,
           'losses_test': losses_test,
           'cov_hist': cov_hist}

    return out
           
def main():
    # Initialize model
    T = 100
    dt = 1.0
    obs_every = 5
    obs_error_scale = 0.02
    x0_error_scale = 0.1
    temp_ref = 283
    temp_rise = 5 #High estimate of 5 celsius temperature rise by 2100.
    diffusion_type = 'C'
    obs_CO2 = False
    model = SCON(T, dt, obs_error_scale, x0_error_scale, temp_ref, temp_rise, diffusion_type, obs_CO2=obs_CO2)

    K = 16

    # Input files
    in_dir = 'data/sim/SCON-C_T100'
    theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)
    hyperparams_file = '{}/theta_hyperparams.pt'.format(in_dir)
    init_cov_file = '{}/cov_clusters_bregman.pt'.format(in_dir)

    # Output files
    out_dir = 'results/sim/SCON-C_T100/pretrain_SCON-C'
    out_file = '{}/out.pt'.format(out_dir)

    # Create output dir if doesn't yet exist
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    
    # Load model parameters
    p_x0 = torch.load(x0_file)
    p_theta = torch.load(theta_file)
    param_names = list(torch.load(hyperparams_file).keys())
    cov_clusters = torch.load(init_cov_file)

    model.p_x0 = p_x0
    model.p_theta = p_theta
    model.param_names = param_names
    model.obs_every = obs_every
    model.obs_error_scale = obs_error_scale

    # Network architecture
    net_arch = {'n_layers': 3,
                'n_in_x': model.state_dim + model.state_dim**2, #(y_t, )
                'n_in_y': model.obs_dim,
                'n_units': 16,
                'connection_type': 'residual',
                'activation': 'relu',
                'batch_norm': False,
                'layer_norm': True,
                'weight_norm': False,
                'dropout': False}
    
    # Network init
    lambda_clusters = torch.linalg.inv(cov_clusters)
    chol_lambda_init_vals = nat_to_unc(lambda_clusters) # (K, D, D)

    net_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                      'bias_init': nn.init.zeros_} #(lambda x: nn.init.normal_(x, std=0.1))}
    
    # Prior network init
    out_loc_x_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                      'bias_init': nn.init.zeros_} #(lambda x: nn.init.normal_(x, std=0.1))}
    out_w_x_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                    'bias_init': nn.init.zeros_}
    chol_lambda_x_init = {'val_init': chol_lambda_init_vals,
                          'K': K}
    
    # Obs network init (pretrained)
    out_loc_y_init = {'weight_init':  (lambda x: nn.init.normal_(x, std=0.1)),
                      'bias_init': nn.init.zeros_}
    out_chol_lambda_y_init = {'weight_init':  (lambda x: nn.init.normal_(x, std=0.1)),
                              'bias_init': nn.init.zeros_}
    #chol_lambda_y_init = {'val_init': chol_lambda_init_vals,
    #                      'K': 16}

    net_init = {'net': net_prior_init,
                'out_loc_x': out_loc_x_init, 'out_w_x': out_w_x_init, 'chol_lambda_x': chol_lambda_x_init,
                'out_loc_y': out_loc_y_init, 'out_chol_lambda_y': out_chol_lambda_y_init}
    
    seed = 100 # 200, 300
    pretrain_lr = 1e-2
    pretrain_iters = 10000
    batch_size = 100
    print_every = pretrain_iters//10
    
    out = pretrain(model, pretrain_lr, pretrain_iters, batch_size, net_arch, net_init,
                   print_every=print_every, seed=seed, y_test=None, network=MultivariateGaussianNetworkLC, progress_dir=out_dir)
    torch.save(out, out_file)

if __name__ == "__main__":
    main()