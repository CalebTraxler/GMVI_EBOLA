import sys, os, copy, time
import torch
from torch import distributions as D
from models import SCON
from advi_semi_amortized import *
from advi_natgrad import GaussMarkovCholesky as GaussMarkovCholeskyV0
from semi_amortized_utils import *

torch.set_default_dtype(torch.float64)

def infer_v0(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx, max_grad_norm=5.0,
                      nat_grad=False, seed=None, train_mode=True, batch_size_prior=500, print_every=False,
                      debug_mode=False, skip_encode=False, theta_obs=None):
    if not skip_encode:
        prior_features, obs_features = get_encoder_input(model, theta, y, num_samples=batch_size_prior, theta_obs=theta_obs)
        # prior_features: (mu_x, cov_pair_x)
        # obs_features: (y, sigma_y)
        q_x.encode(obs_features, y_idx, theta=prior_features, debug_mode=debug_mode)    
    else:
        print('Skipped encode')

    q_x.info = nn.Parameter(q_x.info)
    q_x.chol_diag = nn.Parameter(q_x.chol_diag)
    q_x.chol_off = nn.Parameter(q_x.chol_off)
    #print('Param shapes', q_x.info.shape, q_x.chol_diag.shape, q_x.chol_off.shape)

    q_x = GaussMarkovCholeskyV0
    # Save initial state of q(x)
    q_x_init = copy.deepcopy(q_x)

    loss_hist = []
    print(infer_lr)
    optimizer = optim.SGD(q_x.parameters(), lr=infer_lr, foreach=False)

    # If eval_mode is on, don't create/retain grad graph at the end of each iteration
    # Otherwise, will cause a memory leak
    create_graph = train_mode
    retain_graph = train_mode
    
    # Fully-optimized inference loop
    for jt in range(infer_iters + 1):
        #print(jt)
        optimizer.zero_grad()

        loss, nat_params, mean_params = calc_elbo(num_samples, q_x, model, theta, y, y_idx, seed=None, theta_obs=theta_obs)
        if loss is None:
            return None, (loss_hist, nat_params, mean_params)
        loss_hist.append(loss.item())

        if print_every > 0 and jt%print_every == 0 and jt < infer_iters:
            print('Iterative refinement {} loss: {}'.format(jt, loss))
        
        if jt < infer_iters:
            # Backward and step
            g = q_x.backward(loss, nat_params, mean_params, nat_grad=nat_grad, create_graph=create_graph, retain_graph=retain_graph)
            q_x.info.grad, q_x.chol_diag.grad, q_x.chol_off.grad = g
            
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(q_x.parameters(), max_grad_norm)
            optimizer.step()
            #q_x.step(infer_lr, g)
            
    return loss, loss_hist


def train(device, model, infer_lr, infer_iters, y_dict, num_samples,
          seed=0, print_every=10, nat_grad=False, batch_size_prior=500, debug_mode=False, init_file=None): #progress_dir=None, 
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    print('device', device)
    sys.stdout.flush()
    
    # Initialize posterior q(x)
    q_x = GaussMarkovCholeskyAnalytic(model.N, model.state_dim, transform=model.transform)

    if init_file is not None:
        print('Loading init from', init_file)
        q_x_tmp = torch.load(init_file)['q_x']

        q_x.info = q_x_tmp.info * torch.ones([])
        q_x.chol_diag = q_x_tmp.chol_diag * torch.ones([])
        q_x.chol_off = q_x_tmp.chol_off * torch.ones([])
        q_x.info.grad = torch.zeros_like(q_x.info)
        q_x.chol_diag.grad = torch.zeros_like(q_x.chol_diag)
        q_x.chol_off.grad = torch.zeros_like(q_x.chol_off)
    
    # Load sequences, run inference
    theta = y_dict['theta'][0]
    y, y_idx = y_dict['y'][0], y_dict['y_idx'][0]
    batch_size, num_obs, obs_dim = y.shape
    scale_y = y_dict['y_scale'][0].unsqueeze(1) * torch.ones_like(y, device=device) # (num_samples, obs_dim) > # (num_samples, num_obs, obs_dim)
    
    skip_encode = init_file is not None
    loss, loss_hist = \
        infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
              nat_grad=nat_grad, seed=None, train_mode=False, batch_size_prior=batch_size_prior,
              print_every=print_every, debug_mode=debug_mode, skip_encode=skip_encode, theta_obs=scale_y, max_grad_norm=100.0)
    if loss is not None:
        print('Inference successful - final loss:', loss.item())
    else:
        loss_hist, nat_params, mean_params = loss_hist
        print('Inference failed - final loss before breaking:', loss_hist[-1])
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': loss_hist}

    if loss is None:
        out['nat_params'] = nat_params
        out['mean_params'], out['mean_params1'] = mean_params
        # ((mu, e_x_sq_tmp, e_x_pair), (mu1, sigma1, sigma_pair1)) = mean_params

    return out

def main():
    T = 100
    dt = 1.0
    obs_every = 5
    obs_CO2 = False    # whether or not to use CO2 obs (True to use CO2, False o/w)
    state_dim = 3     # assumes that obs_ndim = state_ndim + 1, with the last dim being CO2
    obs_error_scale = 0.02
    sigma_x0_scale = 0.1
    temp_ref = 283
    temp_rise = 5     # High estimate of 5 celsius temperature rise by 2100. 
    model_type = SCON
    diffusion_type = 'C'
    model = model_type(T, dt, obs_error_scale, sigma_x0_scale, temp_ref, temp_rise, diffusion_type, obs_CO2=obs_CO2)
    print('Using model', model.__class__.__name__, model.diffusion_type)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Training parameters
    seed = 200
    batch_size_prior = 500
    infer_lr = 0.01
    infer_iters = 100 #500
    num_samples = 100 # 20 is ok now
    print_every = 10
    nat_grad = True
    debug_mode = True

    # Input files
    load_dir = 'data/sim/SCON-C_T100'
    data_file = '{}/y_dict_test.pt'.format(load_dir)
    theta_file = '{}/p_theta.pt'.format(load_dir)
    x0_file = '{}/p_x0.pt'.format(load_dir)
    hyperparams_file = '{}/theta_hyperparams.pt'.format(load_dir)

    # Output file
    save_dir = 'results/sim/SCON-C/natgrad_analytical_init'
    out_file = '{}/out_100samples_nat_grad_man_500iters_lr1e-4_no_trunc.pt'.format(save_dir)

    # Load data
    print('Loading data')
    y_dict = torch.load(data_file, map_location=device)
    p_x0 = torch.load(x0_file, map_location=device)
    model.p_x0 = D.normal.Normal(loc=p_x0.loc.double(), scale=p_x0.scale.double())
    model.p_theta = torch.load(theta_file, map_location=device)
    model.param_names = list(torch.load(hyperparams_file, map_location=device).keys())
    model.obs_every = obs_every
    model.obs_error_scale = obs_error_scale

    # Create output dir if doesn't yet exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Run inference
    out = train(device, model, infer_lr, infer_iters, y_dict, num_samples,
                seed=seed, print_every=print_every, nat_grad=nat_grad,
                batch_size_prior=batch_size_prior, debug_mode=debug_mode,
                init_file=None)

    # Save output
    torch.save(out, out_file)
    print('Output saved to', out_file)

if __name__ == "__main__":
    main()
