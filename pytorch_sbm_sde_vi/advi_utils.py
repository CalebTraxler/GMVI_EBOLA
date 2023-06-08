import copy
import os
import time
import traceback
import torch
#from tqdm import tqdm
from torch import optim
from torch import distributions as D
from LogitNormal import *
from advi_natgrad import GaussMarkovCholesky
from advi_analytic import GaussMarkov, FullRank, MeanField

def parse_train_args(train_args):
    dist_map = {'GaussMarkovCholesky': GaussMarkovCholesky,
        'GaussMarkov': GaussMarkov,
        'FullRank': FullRank,
        'MeanField': MeanField}

    lr = train_args['lr']
    num_iters = train_args['num_iters']
    num_samples = train_args['num_samples']
    x_post_dist = dist_map[train_args['x_post_dist']]
    theta_post_dist = dist_map[train_args['theta_post_dist']]
    fix_theta = bool(train_args['fix_theta'])
    nat_grad = bool(train_args['nat_grad'])
    init_scale_mult = train_args['init_scale_mult']
    seed = train_args['seed']
    print_every = train_args['print_every']
    return lr, num_iters, num_samples, x_post_dist, theta_post_dist, fix_theta, nat_grad, init_scale_mult, seed, print_every

def init_theta(model, post_dist, init_params):
    return post_dist(**init_params)

def init_x(model, post_dist, init_params, init_scale_mult): # T, dt, state_dim, obs_model, prior_scale_x, X_POST_DIST
    #if init_x_params is not None:
    #    marginal_mean, marginal_stddev = init_x_params[0], init_x_params[1] * init_scale_mult
    #else:
    #    marginal_mean, marginal_stddev = model.init_post(100, theta)
    #if post_dist == GaussMarkovCholesky:
    #    marginal_stddev = torch.tensor([0.4, 0.03, 0.06]) * torch.ones_like(marginal_stddev)
    
    marginal_mean, marginal_stddev = init_params[0], init_params[1] * init_scale_mult
    transform = model.transform
    T, state_dim = marginal_mean.shape
    
    if post_dist == GaussMarkovCholesky: # forward-backward
        chol_lambda_diag = torch.diag_embed(1.0 / marginal_stddev)
        chol_lambda_off = torch.zeros((T - 1, state_dim, state_dim))
        tmp = torch.cat((torch.zeros((1, state_dim, state_dim)), torch.matmul(chol_lambda_off, chol_lambda_off.mT)), dim=0)
        lambda_diag = torch.matmul(chol_lambda_diag, chol_lambda_diag.mT) + tmp
        eta = torch.matmul(lambda_diag, marginal_mean.unsqueeze(-1)).squeeze()
        assert eta.shape == (T, state_dim) and chol_lambda_diag.shape == (T, state_dim, state_dim)
        return eta, chol_lambda_diag, chol_lambda_off, transform
    
    elif post_dist == GaussMarkov: # forward-only
        scale_tril = torch.diag_embed(marginal_stddev) # (T, state_dim, state_dim)
        dynamics = torch.zeros((T, state_dim, state_dim))
        assert scale_tril.shape == (T, state_dim, state_dim)
        return marginal_mean, scale_tril, dynamics, transform
    
    elif post_dist == FullRank:
        mu = marginal_mean.reshape(-1)
        scale_tril = torch.diag(marginal_stddev.reshape(-1))
        assert mu.shape == (T * state_dim, ) and scale_tril.shape == (T * state_dim, T * state_dim)
        return mu, scale_tril, transform

        # TODO: Use natural parameters
        #chol_lambda_diag = torch.diag_embed(1.0 / marginal_stddev)
        #chol_lambda_off = torch.zeros((T - 1, state_dim, state_dim))
        #tmp = torch.cat((torch.zeros((1, state_dim, state_dim)), torch.matmul(chol_lambda_off, chol_lambda_off.mT)), dim=0)
        #lambda_diag = torch.matmul(chol_lambda_diag, chol_lambda_diag.mT) + tmp
        #eta = torch.matmul(lambda_diag, mu.unsqueeze(-1)).reshape(-1)
        #chol_lambda = torch.diag((1.0 / marginal_stddev).reshape(-1))
        #assert eta.shape == (T * state_dim, ) and chol_lambda.shape == (T * state_dim, T * state_dim)
        #return eta, chol_lambda, transform

    elif post_dist == MeanField:
        return marginal_mean, marginal_stddev, transform
    
    else:
        raise NotImplementedError

def run_experiments(train_args, model, in_filenames, save_dir):
    lr, num_iters, num_samples, x_post_dist, theta_post_dist, fix_theta, nat_grad, init_scale_mult_list, seed_list, print_every = parse_train_args(train_args)
    #load_dir, obs_file, theta_file, x0_file = in_filenames

    assert len(init_scale_mult_list) == len(seed_list)
    num_experiments = len(seed_list)
    for i, (init_scale_mult, seed) in enumerate(zip(init_scale_mult_list, seed_list)):
        args = lr, num_iters, num_samples, x_post_dist, theta_post_dist, fix_theta, nat_grad, init_scale_mult, seed, print_every
        print('Running experiment with seed: {}, scale: {} ({} out of {})'.format(seed, init_scale_mult, i + 1, num_experiments))
        try:
            train(args, model, in_filenames, save_dir)
        except Exception as e:
            # Record error log
            print('Error with seed: {}, scale: {} ({})'.format(seed, init_scale_mult, e))
            traceback.print_stack()

def train(args, model, in_filenames, save_dir):
    lr, num_iters, num_samples, x_post_dist, theta_post_dist, fix_theta, nat_grad, init_scale_mult, seed, print_every = args
    #load_dir, obs_file, theta_file, x0_file = in_filenames

    torch.manual_seed(seed)
    T, state_dim, obs_dim = model.N, model.state_dim, model.obs_dim    

    # Load data
    print('Loading data')
    init_x_params, init_theta_params = model.load_data(in_filenames)

    # Load fixed theta or initialize posterior q(theta)
    if fix_theta:
        theta = init_theta_params
    else:
        q_theta = init_theta(model, theta_post_dist, init_theta_params)

    # Initialize posterior q(x)
    q_x = x_post_dist(*init_x(model, x_post_dist, init_x_params, init_scale_mult))
    print('Using variational distribution', q_x.__class__.__name__)
    
    # Save initial state of q(x)
    q_x_init = copy.deepcopy(q_x)

    #Record loss throughout training
    losses = []
    times = [0]
    t0 = time.time()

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
    #with tqdm(total = num_iters, desc = f'Learning SDE and hidden parameters.', position = -1) as tq:
    for it in range(num_iters + 1):
        optimizer.zero_grad()

        if fix_theta:
            log_abs_det_jac_theta, entropy_theta, log_p_theta = torch.zeros(3)
        else:
            # Sample theta ~ q(theta)
            theta, log_abs_det_jac_theta, entropy_theta = q_theta(num_samples) # theta.shape == (batch_size, num_params)
            #theta_dict = {param_names[i]: theta[:, i] for i in range(len(param_names))}
            assert log_abs_det_jac_theta.shape == (num_samples, )

            # Compute log p(theta)
            log_p_theta = model.theta_log_prob(theta)
            assert log_p_theta.shape == (num_samples, )
        
        # Sample x ~ q(x)
        if x_post_dist == GaussMarkovCholesky:
            nat_params_x, mean_params_x, x, log_abs_det_jac_x, entropy_x = q_x(num_samples)
        else:
            x, log_abs_det_jac_x, entropy_x = q_x(num_samples)
        x = x.reshape((num_samples, T, state_dim))
        assert log_abs_det_jac_x.shape == (num_samples, ) and entropy_x.shape == ()
        
        # Compute conditional log p(x|theta)
        log_p_x = model.sde_log_prob(x, theta)
        assert log_p_x.shape == (num_samples, )
        
        # Compute log p(y|x)
        log_p_y = model.obs_log_prob(x, theta)
        assert log_p_y.shape == (num_samples, )
    
        # Compute negative ELBO loss
        loss = -log_p_theta.mean() - log_abs_det_jac_theta.mean() - entropy_theta - \
            log_p_x.mean() - log_p_y.mean()  - log_abs_det_jac_x.mean() - entropy_x

        # Record (minibatch) loss
        losses.append(loss.item())
        
        if it % print_every == 0:
            print('Iteration {} loss: {}'.format(it, losses[-1]))
        
        if it < num_iters:
            # Update learning rate
            #if it > 0 and it % DECAY_STEP_SIZE == 0 and LR_DECAY < 1.0:
            #    optimizer.param_groups[0]['lr'] *= LR_DECAY
            #    print('Dropped learning rate to:', optimizer.param_groups[0]['lr'])
            #elif LR_WARMUP > 0 and it <= WARMUP_STEP_SIZE:
            #    lr = (LR - LR_WARMUP) / WARMUP_STEP_SIZE * it + LR_WARMUP
            #    optimizer.param_groups[0]['lr'] = lr
            #    if it == 0 or it == WARMUP_STEP_SIZE:
            #        print('Set learning rate to:', optimizer.param_groups[0]['lr'])
                    
            # Take gradient step
            loss.backward()
            #torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            #torch.nn.utils.clip_grad_norm_(q_theta.parameters(), 5.0)
            
            # Replace gradient w/ natural gradient
            if nat_grad:
                q_x.update_nat_grad(nat_params_x, mean_params_x)
                
            optimizer.step()
            times.append(time.time() - t0)
            #unconstrained_chol_diag = D.transform_to(q_x.arg_constraints['chol_diag']).inv(init_args[1])
            #q_x.chol_diag = nn.Parameter(unconstrained_chol_diag) # (T, state_dim, state_dim)
            #q_x.chol_off = nn.Parameter(init_args[2])
            #scheduler.step()
            
        #tq.update()
    print('Total time:', times[-1], 'seconds')

    # Save results
    print('Saving output to', save_dir)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    out_dict = {'losses': losses,
                'times': times,
                'q_x_init': q_x_init,
                'q_x': q_x,
                'model': model,
                'train_args': args}
    if not fix_theta:
        out_dict['q_theta': q_theta]

    torch.save(out_dict, '{}/seed{}_init{}.pt'.format(save_dir, seed, init_scale_mult))
    #torch.save(losses, loss_file)
    #torch.save(q_x, q_x_file)
    #torch.save(times, time_file)
    #return q_x, obs_model, SBM_SDE, losses, times
