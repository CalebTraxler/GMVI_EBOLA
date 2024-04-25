import json
import sys
from models import LotkaVolterra
from advi_utils import run_experiments

torch.set_default_dtype(torch.float64)

def train(device, model, amort_lr, amort_iters, batch_size, 
          net_arch=None, net_init=None, obs_rate=5.0, num_obs=10, seed=0, print_every=10,
          y_dict_test=None, progress_dir=None, batch_size_prior=500):
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    print('device', device)
    print('obs rate', obs_rate, 'num obs', num_obs)
    sys.stdout.flush()
    
    # Initialize posterior q(x)
    q_x = GaussMarkovCholeskyLC(model.N, model.state_dim, transform=model.transform,
                                net_arch=net_arch, net_init=net_init)
    
    # Save initial state of q(x)
    q_x_init = copy.deepcopy(q_x)
    
    #Record loss throughout training
    losses = []
    losses_test = []
    times = [0]
    t0 = time.time()
    
    # Initialize amortized optimizer
    #param_groups = [{'params': q_x.net_prior.parameters()},
    #                {'params': q_x.net_obs.parameters()}, #, 'lr': lr*0.1
    #                {'params': q_x.loc_prior.parameters()},
    #                {'params': q_x.loc_obs.parameters()}, # , 'lr': lr*0.1
    #                {'params': q_x.chol_diag_prior.parameters(), 'lr': amort_lr*0.1},
    #                {'params': q_x.chol_off_prior.parameters(), 'lr': amort_lr*0.1},
    #                {'params': q_x.chol_diag_obs.parameters(), 'lr': amort_lr*0.1}]
    amort_optim = optim.Adagrad(q_x.parameters(), lr=amort_lr, foreach=False)
    
    # Load test sequences
    if y_dict_test is not None:
        theta_test = y_dict_test['theta'].to(device)
        y_test, y_test_idx = y_dict_test['y'].to(device), y_dict_test['y_idx'].to(device)
        
    # Create output dir if doesn't yet exist
    if progress_dir is not None and not os.path.exists(progress_dir):
        os.makedirs(progress_dir)
    
    # Semi-amortized inference loop
    for it in range(amort_iters + 1): #tqdm(range(amort_iters + 1)):
        print_info = (it % print_every == 0)
        if print_info:
            print('Iteration', it)

        # Check test loss
        if print_info and y_dict_test is not None:
            test_loss, test_loss_hist = \
                infer(0, 0, 1, q_x, model, theta_test, y_test, y_test_idx,
                      seed=None, train_mode=False, batch_size_prior=batch_size_prior)
            losses_test.append(test_loss_hist)
            print('Test loss: {}'.format(test_loss.item()))
            print_info = False
        
        # Generate training batch
        #if it == 0:
        obs_idx = sample_obs_idx(model, batch_size, obs_rate, num_obs)
        theta, x, y, y_idx = model.sample(batch_size, None, obs_idx=obs_idx)
        y = torch.stack(y)
        
        # Run inference optimization and compute loss
        amort_optim.zero_grad()
        loss, loss_hist = infer(0, 0, 1, q_x, model, theta, y, y_idx,
                                seed=None, batch_size_prior=batch_size_prior)
        if loss is None:
            loss_hist_so_far, nat_params, mean_params = loss_hist
            losses.append(loss_hist_so_far)
            mean_params0, mean_params1 = mean_params
            print('Error! Saving output for debugging')
            out = {'q_x': q_x,
                   'q_x_init': q_x_init,
                   'losses': losses,
                   'losses_test': losses_test,
                   'times': times,
                   'debug': (nat_params, mean_params0, mean_params1)}

            return out

        if print_info:
            print('Train loss:', loss.item())

        losses.append(loss_hist)

        if it % print_every == 0:    
            print('Time elapsed', times[-1])
            
            if progress_dir is not None:
                progress_file = '{}/iter{}.pt'.format(progress_dir, it)
                a, b = it - print_every + 1, it + 1
                progress_dict = {'q_x': q_x,
                                 'losses': losses[a:b],
                                 'times': times[a:b]}
                if y_dict_test is not None:
                    progress_dict['losses_test'] = losses_test[-1]
                
                torch.save(progress_dict, progress_file)
                print('Saved progress to', progress_file)

            print()
            sys.stdout.flush()
        
        if it < amort_iters:
            #q_x.chol_off_prior_vals.requires_grad = False

            # Take gradient step
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            amort_optim.step()
            times.append(time.time() - t0)

    print('Training successful! Saving output')
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': losses,
           'losses_test': losses_test,
           'times': times}

    return out

    
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist}
           #'times': times}

    if loss is None:
        out['nat_params'] = nat_params
        out['mean_params'], out['mean_params1'] = mean_params
        # ((mu, e_x_sq_tmp, e_x_pair), (mu1, sigma1, sigma_pair1)) = mean_params

    return out

def main():
    T = 30
    dt = 0.2
    min_val = 1.0
    model = LotkaVolterra(T, dt, min_val)

    # Training parameters
    seed = 100
    amort_lr = 1e-4
    amort_iters = 2000
    batch_size = 100
    batch_size_prior = 500
    print_every = 20
    K = 16

    # Input files
    in_dir = 'data/sim/LV_SP_dt0-2_encode_theta'
    data_file = '{}/y_dict_test.pt'.format(in_dir)
    p_theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)
    #init_file = '{}/pretrain_lc_bregman_cov_features.pt'.format(in_dir)
    init_file_cov = '{}/cov_clusters_bregman.pt'.format(in_dir)

    # Output files
    out_dir = 'results/sim/LV_SP_dt0-2_encode_theta/pretrain_fully_amortized'
    out_file = '{}/out.pt'.format(out_dir)

    # Load input
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_dict_test = torch.load(data_file)
    obs_rate, num_obs = y_dict_test['obs_rate'], y_dict_test['num_obs']
    p_theta = torch.load(p_theta_file, map_location=device)
    p_x0 = torch.load(x0_file, map_location=device)
    #pretrain = torch.load(init_file)['net'].to(device)
    model.p_theta = p_theta
    model.p_x0 = p_x0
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
    chol_diag_vals_init = nat_to_unc(lambda_clusters) # (K, D, D)

    net_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                      'bias_init': nn.init.zeros_}
    loc_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                      'bias_init': nn.init.zeros_}
    chol_diag_prior_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                            'bias_init': nn.init.zeros_}
    chol_diag_prior_vals_init = {'val_init': chol_diag_vals_init,
                                 'K': K}

    # Observation network init (pretrained)
    net_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                    'bias_init': nn.init.zeros_}
    loc_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.1)),
                    'bias_init': nn.init.zeros_}
    chol_diag_obs_init = {'weight_init': (lambda x: nn.init.normal_(x, std=0.001)),
                          'bias_init': nn.init.zeros_}

    net_init = {'net_prior': net_prior_init, 'loc_prior': loc_prior_init,
                'chol_diag_prior_net': chol_diag_prior_net_init, 'chol_diag_prior_vals': chol_diag_prior_vals_init, 'chol_off_prior_vals': chol_off_prior_vals_init,
                'net_obs': net_obs_init, 'loc_obs': loc_obs_init, 'chol_diag_obs': chol_diag_obs_init}

    # Train
    out = train(device, model, amort_lr, amort_iters, batch_size,
                net_arch=net_arch, net_init=net_init, obs_rate=obs_rate, num_obs=num_obs, seed=seed, print_every=print_every,
                progress_dir=out_dir, y_dict_test=y_dict_test, batch_size_prior=batch_size_prior)

    # Save output
    torch.save(out, out_file)
    print('Output saved to', out_file)

if __name__ == "__main__":
    main()
