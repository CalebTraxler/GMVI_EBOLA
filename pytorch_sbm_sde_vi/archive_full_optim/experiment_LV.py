import sys, os, copy
import time
import torch
import numpy as np
from torch import optim
from torch import distributions as D
from torch._C import _LinAlgError
    
from models import LotkaVolterra
from LogitNormal import *
from advi_natgrad import GaussMarkovCholesky, FullRank, MeanField
from transform import *

torch.set_default_dtype(torch.float64)

def block_chol(lambda_diag, lambda_off, neg_half=False):
    T = lambda_diag.shape[0]
    if neg_half:
        # Calculate Lambda from -0.5 Lambda (the natural parameter)
        lambda_diag = -2 * (lambda_diag.tril() + lambda_diag.tril(-1).mT)
        lambda_off = -2 * lambda_off
    
    chol_diag = [torch.linalg.cholesky(lambda_diag[0])]
    chol_off = []
    for t in range(1, T):
        chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].T, lambda_off[t-1], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
        chol_diag_sq = lambda_diag[t] - chol_off_prev @ chol_off_prev.T
        try:
            chol_diag_t = torch.linalg.cholesky((chol_diag_sq + chol_diag_sq.T)/2.0)
        except _LinAlgError:
            print('Input is not PD, forcing Cholesky decomposition regardless.')
            chol_diag_t = torch.linalg.cholesky_ex((chol_diag_sq + chol_diag_sq.T)/2.0)
            
        chol_off.append(chol_off_prev)
        chol_diag.append(chol_diag_t)
    chol_diag = torch.stack(chol_diag) # (T, state_dim, state_dim)
    chol_off = torch.stack(chol_off)   # (T - 1, state_dim, state_dim)
    assert torch.all(D.constraints.lower_cholesky.check(chol_diag))
    return chol_diag, chol_off

def load_q_theta(post_dist, init_q_theta):
    init_q_theta.reset()
    
    if post_dist == FullRank:
        eta, lambda_dense = init_q_theta.nat_params()
        lambda_dense = -2 * (lambda_dense.tril() + lambda_dense.tril(-1).mT)
        return FullRank(eta, torch.linalg.cholesky(lambda_dense), SoftplusInvTransform())
    else:
        raise NotImplementedError

def load_q_x(post_dist, init_net, y, y_idx): # T, dt, state_dim, obs_model, prior_scale_x, X_POST_DIST
    init_net.encode(y.unsqueeze(0), y_idx.unsqueeze(0))
    nat_params = init_net.nat_params()
    eta, lambda_diag, lambda_off = [p.squeeze() for p in nat_params]
    chol_lambda_diag, chol_lambda_off = block_chol(lambda_diag, lambda_off, neg_half=True)
    
    if post_dist == GaussMarkovCholesky: # forward-backward
        return GaussMarkovCholesky(eta, chol_lambda_diag, chol_lambda_off, ScaledSoftplusInvTransform(loc=1.0))

def parse_train_args(train_args):
    dist_map = {'GaussMarkovCholesky': GaussMarkovCholesky,
        'FullRank': FullRank,
        'MeanField': MeanField}

    lr = train_args['lr']
    num_iters = train_args['num_iters']
    num_samples = train_args['num_samples']
    x_post_dist = dist_map[train_args['x_post_dist']]
    theta_post_dist = dist_map[train_args['theta_post_dist']]
    fix_theta = bool(train_args['fix_theta'])
    nat_grad = bool(train_args['nat_grad'])
    seed = train_args['seed']
    print_every = train_args['print_every']
    save_iters = train_args['save_iters']
    
    return lr, num_iters, num_samples, x_post_dist, theta_post_dist, fix_theta, nat_grad, seed, print_every, save_iters

def train(model, train_args, y, y_idx, q_x_init, q_theta_init=None):
    lr, num_iters, num_samples, x_post_dist, theta_post_dist, fix_theta, nat_grad, seed, print_every, save_iters = parse_train_args(train_args)
    torch.manual_seed(seed)
    T, state_dim, obs_dim = model.N, model.state_dim, model.obs_dim

    # Load fixed theta or initialize posterior q(theta)
    if fix_theta:
        theta = 1.0 * init_theta_params
    else:
        assert q_theta_init is not None
        print('Initializing q(theta)')
        q_theta = load_q_theta(theta_post_dist, q_theta_init)

    # Initialize posterior q(x)
    q_x = load_q_x(x_post_dist, q_x_init, y, y_idx)
    print('Using variational distribution', q_x.__class__.__name__)
    print(q_x.transform)
    sys.stdout.flush()
    
    # Save initial state of q(x)
    q_theta_init = copy.deepcopy(q_theta)
    q_x_init = copy.deepcopy(q_x)

    #Record loss throughout training
    losses = []
    times = [0]
    t0 = time.time()
    q_theta_hist = []
    q_x_hist = []

    #Initialize optimizers
    if fix_theta:
        params = q_x.parameters()
    else:
        params = list(q_x.parameters()) + list(q_theta.parameters())

    if nat_grad:
        optimizer = optim.SGD(params, lr=lr)
    else:
        optimizer = optim.Adagrad(params, lr=lr)
    
    #Training loop
    for it in range(num_iters + 1):
        optimizer.zero_grad()

        if fix_theta:
            log_abs_det_jac_theta, entropy_theta, log_p_theta = torch.zeros(3)
        else:
            # Sample theta ~ q(theta)
            nat_params_theta, mean_params_theta, theta, log_abs_det_jac_theta, entropy_theta = q_theta(num_samples) # theta.shape == (batch_size, num_params)
            assert log_abs_det_jac_theta.shape == (num_samples, )

            # Compute log p(theta)
            log_p_theta = model.theta_log_prob(theta)
            assert log_p_theta.shape == (num_samples, )
        
        # Sample x ~ q(x)
        nat_params_x, mean_params_x, x, log_abs_det_jac_x, entropy_x = q_x(num_samples)
        x = x.reshape((num_samples, T, state_dim))
        assert log_abs_det_jac_x.shape == (num_samples, ) and entropy_x.shape == ()
        
        # Compute conditional log p(x|theta)
        log_p_x = model.sde_log_prob(x, theta)
        assert log_p_x.shape == (num_samples, )
        
        # Compute log p(y|x, theta)
        log_p_y = model.obs_log_prob(x, y, y_idx, theta)
        assert log_p_y.shape == (num_samples, )
    
        # Compute negative ELBO loss
        loss = -log_p_theta.mean() - log_abs_det_jac_theta.mean() - entropy_theta - \
            log_p_x.mean() - log_p_y.mean()  - log_abs_det_jac_x.mean() - entropy_x
        #print(log_p_x.mean(), log_p_y.mean(), log_abs_det_jac_x.mean(), entropy_x)

        # Record (minibatch) loss
        losses.append(loss.item())
        if save_iters is not None and it in save_iters:
            q_x_hist.append(copy.deepcopy(q_x))
            q_theta_hist.append(copy.deepcopy(q_theta))
        
        if it % print_every == 0:
            print('Iteration {} loss: {}'.format(it, losses[-1]))
            print('Elapsed time: {}'.format(times[-1]))
            print()
            sys.stdout.flush()
        
        if it < num_iters:
            # Take gradient step
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            torch.nn.utils.clip_grad_norm_(q_theta.parameters(), 5.0)
            
            # Replace gradient w/ natural gradient
            if nat_grad:
                q_x.update_nat_grad(nat_params_x, mean_params_x)
                if not fix_theta:
                    q_theta.update_nat_grad(nat_params_theta, mean_params_theta)
                
            optimizer.step()
            times.append(time.time() - t0)
            
    print('Total time:', times[-1], 'seconds')

    # Return results
    out_dict = {'losses': losses,
                'times': times,
                
                'model': model,
                'train_args': train_args}
    if save_iters is not None:
        out_dict['q_x_hist'] = q_x_hist
        if not fix_theta:
            out_dict['q_theta_hist'] = q_theta_hist
    
    out_dict['q_x_init'] = q_x_init
    out_dict['q_x'] = q_x
    if not fix_theta:
        out_dict['q_theta'] = q_theta
        out_dict['q_theta_init'] = q_theta_init

    return out_dict

def run_experiments(progress_dir, semi_amortized_iters, model, train_args, y, y_idx):
    out = []
    for i in semi_amortized_iters:
        print('Semi-amortized iteration', i)
        init_dict = torch.load('{}/iter{}.pt'.format(progress_dir, i))
        q_x_init = init_dict['q_x']
        q_theta_init = init_dict['q_theta']
        out.append(train(model, train_args, y, y_idx, q_x_init, q_theta_init))
        print()
        sys.stdout.flush()
    return out


def main(i):
    # Initialize model
    T = 30
    dt = 0.2
    test_idx = 3
    model = LotkaVolterra(T, dt)
    print('Using model', model.__class__.__name__)

    # Load input files
    in_dir = 'data/sim/LV_SP_dt0-2_infer_theta'
    data_file = '{}/data_dict.pt'.format(in_dir)
    p_theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)

    p_theta = torch.load(p_theta_file)
    p_x0 = torch.load(x0_file)
    y_dict_train, y_dict_test = torch.load(data_file)
    x_test, y_test, y_test_idx = y_dict_test['x'], y_dict_test['y'], y_dict_test['y_idx']
    y, y_idx = y_test[test_idx], y_test_idx[test_idx]

    model.p_x0 = p_x0
    model.p_theta = p_theta
    model.fix_obs_scale = True

    # Output files
    out_dir = 'results/sim/LV_SP_dt0-2_infer_theta/infer_theta2'
    out_file = '{}/full_optim_iter{}.pt'.format(out_dir, i)

    # Training hyperparameters
    train_args = {
        "x_post_dist": "GaussMarkovCholesky", 
        "theta_post_dist": "FullRank",
        "nat_grad": 1,
        "lr": 1e-4,
        "num_iters": 5000,
        "num_samples": 100,
        "fix_theta": 0,
        "seed": 0,
        "print_every": 500,
        "save_iters": {0, 20, 100, 1000, 5000}
    }
    init_dict = torch.load('{}/iter{}.pt'.format(out_dir, i))
    q_x_init = init_dict['q_x']
    q_theta_init = init_dict['q_theta']
    out = train(model, train_args, y, y_idx, q_x_init, q_theta_init)

    # Save output
    torch.save(out, out_file)

if __name__ == "__main__":
    main(int(sys.argv[1])) # 0, 10, 100, 1000
