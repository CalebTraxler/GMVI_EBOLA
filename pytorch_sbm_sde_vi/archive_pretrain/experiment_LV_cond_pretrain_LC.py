import copy, sys, os, time
import torch
from torch import optim

# Hack to import from a parent directory
from models import LotkaVolterra
from cond_pretrain_enc_theta import *
from cond_pretrain_utils import *

torch.set_default_dtype(torch.float64)

def pretrain(device, model, lr, num_iters, batch_size, net_arch, net_init, obs_rate, num_obs,
             num_prior_samples=500, print_every=None, seed=0, network=GaussMarkovCholeskyLC,
             y_dict_test=None, progress_dir=None, entropy_scale=1.0):
    torch.manual_seed(seed)

    # Init network
    pretrain_q_x = network(model, net_arch, net_init, transform=model.transform).to(device) #transform=SoftplusInvTransform(), 
    pretrain_q_x_init = copy.deepcopy(pretrain_q_x)

    # Optimizer
    #param_groups = [{'params': pretrain_net.net_prior.parameters()},
    #                {'params': pretrain_net.net_obs.parameters()}, #, 'lr': lr*0.1
    #                {'params': pretrain_net.loc_prior.parameters()},
    #                {'params': pretrain_net.loc_obs.parameters()}, # , 'lr': lr*0.1
    #                {'params': pretrain_net.chol_lambda_prior_net.parameters()},
    #                {'params': pretrain_net.chol_lambda_prior_vals},
    #                {'params': pretrain_net.chol_lambda_obs.parameters()}] #, 'lr': lr*0.1
    optimizer = optim.Adagrad(pretrain_q_x.parameters(), lr = lr, foreach=False)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1000], gamma=0.1)
    #scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1)
    
    # Load test sequences
    if y_dict_test is not None:
        theta_test = y_dict_test['theta'].to(device)
        y_test, y_test_idx = y_dict_test['y'].to(device), y_dict_test['y_idx'].to(device)
        assert torch.all(y_test >= 1)

    losses = []
    losses_test = []
    #losses_parts = []
    #cov_hist = []
    
    for i in range(num_iters + 1):
        # Check test sequence
        if y_dict_test is not None:
            with torch.no_grad():
                loss_test = infer(pretrain_q_x, model, theta_test, y_test, y_test_idx, batch_size, num_prior_samples)
                losses_test.append(loss_test.item())
        
        optimizer.zero_grad()
        
        # Draw a new batch of training sequences
        if obs_rate is not None and num_obs is not None:
            #print('Obs rate, num obs:', obs_rate, num_obs)
            obs_idx = sample_obs_idx(model, batch_size, obs_rate, num_obs)
        else:
            obs_idx = torch.arange(0, model.N, 2, device=device) * torch.ones((batch_size, 1), dtype=int, device=device)
        theta, x_true, y, y_idx = model.sample(batch_size, None, obs_idx=obs_idx)
        y = torch.stack(y)
        assert torch.all(y >= 1)
        
        loss = infer(pretrain_q_x, model, theta, y, y_idx, batch_size, num_prior_samples)
        losses.append(loss.item())
        #losses_parts.append(loss_parts)
        #base_dist = q_x if pretrain_net.transform is None else q_x.base_dist
        #cov_hist.append(base_dist.covariance_matrix.mean(0).detach())
        
        if i < num_iters // 10:
            pretrain_q_x.chol_lambda_diag_x.requires_grad = False
        else:
            pretrain_q_x.chol_lambda_diag_x.requires_grad = True

        loss.backward()
        torch.nn.utils.clip_grad_norm_(pretrain_q_x.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        
        if print_every is not None and i % print_every == 0:
            if y_dict_test is not None:
                print('Iteration {} loss: {}, test loss: {}'.format(i, loss.item(), loss_test.item()))
            else:
                print('Iteration {} loss: {}'.format(i, loss.item()))
            #print('Cov', cov_hist[-1].mean(0))
            print('Train chol_lambda_diag vals:', pretrain_q_x.chol_lambda_diag_x.requires_grad)

            if progress_dir is not None:
                progress_file = '{}/iter{}.pt'.format(progress_dir, i)
                a, b = i - print_every + 1, i + 1
                progress_dict = {'net': pretrain_q_x,
                                 'losses': losses[a:b]}
                                 #'losses_parts': losses_parts[a:b]}
                if y_dict_test is not None:
                    progress_dict['losses_test'] = losses_test[a:b] #-1
                
                torch.save(progress_dict, progress_file)
                print('Saved progress to', progress_file)

            print()
            sys.stdout.flush()
        
    out = {'net': pretrain_q_x,
           'net_init': pretrain_q_x_init,
           'losses': losses,
           #'losses_parts': losses_parts,
           'losses_test': losses_test}
           #'cov_hist': cov_hist}

    return out
           
def main():
    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = 30
    dt = 0.2
    model = LotkaVolterra(T, dt).to(device)
    obs_rate = 3.0
    num_obs = 8
    K = 16

    # Input files
    in_dir = 'data/sim/LV_SP_dt0-2_encode_theta'
    data_file = '{}/y_dict_test.pt'.format(in_dir)
    p_theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)
    init_file_obs = '{}/pretrain_obs.pt'.format(in_dir)
    init_file_cov = '{}/cov_clusters_bregman.pt'.format(in_dir)

    # Output files
    out_dir = 'results/sim/LV_SP_dt0-2_encode_theta/cond_pretrain'
    out_file = '{}/out.pt'.format(out_dir)

    # Create output dir if doesn't yet exist
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    
    # Model parameters
    #x0 = torch.tensor([91.0, 99.0])
    #p_x0 = D.multivariate_normal.MultivariateNormal(loc=x0, covariance_matrix=torch.eye(model.state_dim))
    
    #theta_loc = torch.tensor([-1.0, -6.0, -1.0, 10.0])
    #theta_cov = torch.eye(4) * torch.tensor([0.1, 0.1, 0.1, 1])
    #p_theta_base = D.multivariate_normal.MultivariateNormal(theta_loc, covariance_matrix=theta_cov)
    #p_theta = D.transformed_distribution.TransformedDistribution(p_theta_base, D.transforms.SoftplusTransform())
    
    # Load model parameters
    y_dict_test = torch.load(data_file, map_location=device)
    p_x0 = torch.load(x0_file, map_location=device)
    p_theta = torch.load(p_theta_file, map_location=device)
    pretrain_obs = torch.load(init_file_obs, map_location=device)
    cov_clusters = torch.load(init_file_cov, map_location=device)
    model.p_x0 = p_x0
    model.p_theta = p_theta
    model.fix_obs_scale = True
    
    # Network architecture
    net_prior_arch = {'n_layers': 3,
                      'n_in': model.state_dim + 2*model.state_dim**2, #(y_t, )
                      'n_units': 16,
                      'connection_type': 'residual',
                      'activation': 'relu',
                      'batch_norm': False,
                      'layer_norm': True,
                      'weight_norm': False,
                      'dropout': False}
    net_obs_arch = {'n_layers': 3,
                    'n_in': model.state_dim + 1,
                    'n_units': 16,
                    'connection_type': 'residual',
                    'activation': 'relu',
                    'batch_norm': False,
                    'layer_norm': True,
                    'weight_norm': False,
                    'dropout': False}
    net_arch = {'net_prior': net_prior_arch,
                'net_obs': net_obs_arch}
    
    # Prior network init
    lambda_clusters = torch.linalg.inv(cov_clusters)
    chol_diag_vals_init = nat_to_unc(lambda_clusters) #diag_rnd + off_rnd # (K, D, D)
    chol_off_vals_init = torch.zeros(model.state_dim, model.state_dim, device=device) #torch.normal(, 1e-3)

    net_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.01)),
                      'bias_init': nn.init.zeros_}
    loc_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.01)),
                      'bias_init': nn.init.zeros_}
    diag_prior_w_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.01)),
                            'bias_init': nn.init.zeros_}
    off_prior_w_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.01)),
                           'bias_init': nn.init.zeros_}
    chol_diag_prior_vals_init = {'val_init': chol_diag_vals_init,
                                 'K': K}
    chol_off_prior_vals_init = {'val_init': chol_off_vals_init,
                                'K': K}
    
    # Obs network init (pretrained)
    net_obs_init = {'net_init': pretrain_obs.network}
    loc_obs_init = {'net_init': pretrain_obs.loc}
    chol_diag_obs_init = {'net_init': pretrain_obs.chol_lambda_net}

    #net_obs_init = {'weight_init': nn.init.normal_,
    #                  'bias_init': nn.init.normal_}
    #loc_obs_init = {'weight_init': nn.init.normal_,
    #                  'bias_init': nn.init.normal_}
    #chol_diag_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.001)), # custom_init_(x, chol_diag_prior_vals)
    #                        'bias_init': (lambda x: custom_init_(x, chol_diag_bias_init))}
    
    net_init = {'net_prior': net_prior_init, 'loc_prior': loc_prior_init,
                'out_w_diag_x': diag_prior_w_init, 'chol_lambda_diag_x': chol_diag_prior_vals_init,
                'out_w_off_x': off_prior_w_init, 'chol_lambda_off_x': chol_off_prior_vals_init,
                'net_obs': net_obs_init, 'loc_obs': loc_obs_init, 'chol_lambda_y': chol_diag_obs_init}
    
    seed = 100 # 200, 300
    pretrain_lr = 1e-2
    pretrain_iters = 10000
    batch_size = 100
    print_every = pretrain_iters//100
    
    out = pretrain(device, model, pretrain_lr, pretrain_iters, batch_size, net_arch, net_init, obs_rate, num_obs,
                   print_every=print_every, seed=seed, y_dict_test=y_dict_test, network=GaussMarkovCholeskyLC, progress_dir=out_dir)
    torch.save(out, out_file)

if __name__ == "__main__":
    main()
