import sys, os, copy, time
import torch
from torch import optim
from torch import distributions as D
import numpy as np
from tqdm import tqdm
from advi_semi_amortized import GaussMarkovCholesky
from models import LotkaVolterra
from transform import *

torch.set_default_dtype(torch.float64)

"""
Converts block diagonal submatrices (T, state_dim, state_dim)
and block offdiagonal submatrices (T - 1, state_dim, state_dim)
into a dense bi/tridiagonal matrix of size (T*state_dim, T*state_dim)
"""
def vec_to_trid(diag, off, upper=True): # off must be block *lower* off diagonal
    T, state_dim, _ = diag.shape
    trid = torch.zeros((T*state_dim, T*state_dim))
    
    for t in range(T):
        i = t * state_dim
        trid[i:i+state_dim, i:i+state_dim] = diag[t]
        if t > 0:
            trid[i:i+state_dim, i-state_dim:i] = off[t-1]       # lower diagonal
            if upper:
                trid[i-state_dim:i, i:i+state_dim] = off[t-1].T # upper diagonal
            
    return trid

"""
Converts a dense symmetric tridiagonal matrix of size (T*state_dim, T*state_dim)
into a block diagonal submatrices (T, state_dim, state_dim)
and a block offdiagonal submatrices (T - 1, state_dim, state_dim)
"""
def trid_to_vec(trid, state_dim):
    trid_dim, _ = trid.shape
    T = trid_dim // state_dim
    diag = torch.zeros((T, state_dim, state_dim))
    off = torch.zeros((T - 1, state_dim, state_dim))
    
    for t in range(T):
        i = t * state_dim
        diag[t] = trid[i:i+state_dim, i:i+state_dim]
        if t > 0:
            off[t-1] = trid[i:i+state_dim, i-state_dim:i]
        
    return diag, off

def block_trid_inv(sigma_diag, sigma_off, symmetric=True):
    T, state_dim, _ = sigma_diag.shape
    
    # Invert all submatrices along the tridiagonal (i.e. the maximal cliques)
    P_c = []
    for diag1, diag2, off in zip(sigma_diag[:-1], sigma_diag[1:], sigma_off):
        #print(diag1.shape, diag2.shape, off.shape)
        top = torch.cat((diag1, off.T), dim=-1)
        bot = torch.cat((off, diag2), dim=-1)
        clique = torch.cat((top, bot), dim=0)
        assert clique.shape == ((state_dim*2, state_dim*2))
        P_c.append(clique)
    P_c = torch.stack(P_c)
    P_c_inv = torch.linalg.inv(P_c)
    #print(P_c_inv)
        
    # Add to lambda_diag and lambda_off
    lambda_diag = torch.zeros((T, state_dim, state_dim))
    lambda_off = torch.zeros((T-1, state_dim, state_dim))
    for t in range(T - 1):
        #print(t)
        lambda_diag[t] += P_c_inv[t][:state_dim, :state_dim]   # top left
        lambda_diag[t+1] += P_c_inv[t][state_dim:, state_dim:] # bottom right
        lambda_off[t] += P_c_inv[t][state_dim:, :state_dim]    # bottom left
        
    # Invert the separator sets
    P_s_inv = torch.linalg.inv(sigma_diag[1:-1])
        
    # Subtract from lambda_diag
    lambda_diag[1:-1] -= P_s_inv
    
    if symmetric:
        lambda_diag = (lambda_diag + lambda_diag.mT) / 2.0
    
    return lambda_diag, lambda_off

def block_chol(lambda_diag, lambda_off):
    T = lambda_diag.shape[0]
    chol_diag = [cholesky(lambda_diag[0])]
    chol_off = []
    for t in range(1, T):
        chol_off_prev = torch.linalg.solve_triangular(chol_diag[t-1].T, lambda_off[t-1], left=False, upper=True) #lambda_off[t-1] @ torch.linalg.inv(chol_diag[-1].T)
        chol_diag_sq = lambda_diag[t] - chol_off_prev @ chol_off_prev.T
        chol_diag_t = cholesky((chol_diag_sq + chol_diag_sq.T)/2.0)
        chol_off.append(chol_off_prev)
        chol_diag.append(chol_diag_t)
    chol_diag = torch.stack(chol_diag) # (T, state_dim, state_dim)
    chol_off = torch.stack(chol_off)   # (T - 1, state_dim, state_dim)
    #assert torch.all(D.constraints.lower_cholesky.check(chol_diag))
    return chol_diag, chol_off

def cholesky(x):
    x = (x + x.mT) / 2.0
    try:
        return torch.linalg.cholesky(x)
    except _LinAlgError:
        eigvals = torch.linalg.eigh(x)[0]
        print('Input not PD, forcing Cholesky, eigvals <= 0:', eigvals[eigvals <= 0])
        return torch.linalg.cholesky_ex(x)[0]

def init_prior(model, T, dt, theta, num_samples=1000):
    x = model.sample(num_samples, theta) # (num_samples, T, state_dim)
    mean_prior = torch.mean(x, 0) # (T, state_dim)
    #print('actual mean', mean_prior[:5])
    x_dense = x.reshape((num_samples, -1))
    cov_prior_dense = torch.tensor(np.cov(x_dense.T, ddof=0), dtype=torch.float64)
    cov_prior_diag, cov_prior_off = trid_to_vec(cov_prior_dense, model.state_dim)
    precision_prior_diag, precision_prior_off = block_trid_inv(cov_prior_diag, cov_prior_off)
    chol_prior_diag, chol_prior_off = block_chol(precision_prior_diag, precision_prior_off)
    return mean_prior, chol_prior_diag, chol_prior_off

def sample_obs_idx(model, num_samples, obs_rate, num_obs):
    dist = D.poisson.Poisson(torch.tensor(obs_rate))
    obs_times = dist.sample((num_samples, model.T)).cumsum(dim=-1)[:, :num_obs]
    mask = (obs_times > model.T).any(-1)
    while mask.any():
        tmp = dist.sample((mask.sum(), model.T)).cumsum(dim=-1)[:, :num_obs]
        obs_times[mask] = tmp
        mask = (obs_times > model.T).any(-1)
    return (obs_times // model.dt).long()

def train(device, model, theta, amort_lr, infer_lr, amort_iters, infer_iters, batch_size, num_samples, p_x0, obs_scale,
          net_arch=None, net_init=None, pretrain_net=None, obs_rate=5.0, num_obs=10, seed=0, print_every=10,
          y_dict_test=None, nat_grad=False, progress_dir=None):
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    
    # Initialize posterior q(x)
    init_loc, init_chol_precision_diag, init_chol_precision_off = init_prior(model, T, dt, theta)
    q_x = GaussMarkovCholesky(init_loc.clone(), init_chol_precision_diag.clone(), init_chol_precision_off.clone(),
                              ScaledSoftplusInvTransform(loc=1.0), net_arch=net_arch, net_init=net_init, pretrain_net=copy.deepcopy(pretrain_net))
    
    # Save initial state of q(x)
    q_x_init = copy.deepcopy(q_x)
    
    #Record loss throughout training
    losses = []
    losses_test = []
    mean_hist = []
    times = [0]
    t0 = time.time()
    
    # Initialize amortized optimizer
    amort_optim = optim.Adagrad(q_x.parameters(), lr = amort_lr)
    
    # Load test sequences
    if y_dict_test is not None:
        y_test, y_test_idx = y_dict_test['y'], y_dict_test['y_idx']
        
    if progress_dir is not None and not os.path.exists(progress_dir):
        os.makedirs(progress_dir)
    
    # Amortized inference loop
    for it in range(amort_iters + 1): #tqdm(range(amort_iters + 1)):
        # Check test loss
        if it % print_every == 0 and y_dict_test is not None:
            test_loss, test_loss_parts, test_loss_hist = infer(infer_lr, infer_iters, num_samples, q_x, model, y_test, y_test_idx, theta, dt, T, p_x0, nat_grad=nat_grad, seed=None)
            losses_test.append(test_loss.item())
        
        # Generate training batch
        #if it == 0:
        obs_idx = sample_obs_idx(model, batch_size, obs_rate, num_obs)
        x, y, y_idx = model.sample(batch_size, theta, obs_idx=obs_idx)
        y = torch.stack(y)
        
        # Run inference optimization and compute loss
        amort_optim.zero_grad()
        loss, loss_parts, loss_hist = infer(infer_lr, infer_iters, num_samples, q_x, model, y, y_idx, theta, dt, T, p_x0, nat_grad=nat_grad, seed=None)
        if loss is None:
            return q_x, q_x_init, losses, losses_test, times, mean_hist
        losses.append(loss.item())

        if it % print_every == 0:
            print('Iteration', it)
            if y_dict_test is not None:
                print('Test loss: {}'.format(losses_test[-1]))
                print('Test inference loss hist:', test_loss_hist)
            print('Train loss:', loss.item())
            print('Train loss parts:', [tmp.mean() for tmp in loss_parts])
            print()
            if progress_dir is not None:
                progress_file = '{}/iter{}.pt'.format(progress_dir, it)
                a, b = it - print_every + 1, it + 1
                progress_dict = {'q_x': q_x,
                                 'losses': losses[a:b],
                                 'losses_test': losses_test[a:b],
                                 'times': times[a:b],
                                 'means': mean_hist[a:b]}
                torch.save(progress_dict, progress_file)
        
        if it < amort_iters:
            # Take gradient step
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            amort_optim.step()
            times.append(time.time() - t0)

    print('\nAll finished! Now, we need to check outputs to see if things worked...')
    
    #out = {'q_x': q_x,
    #       'q_x_init': q_x_init,
    #       'pretrain_net': pretrain_net,
    #       'losses': losses,
    #       'losses_test': losses_test,
    #       'times': times}
    return q_x, q_x_init, losses, losses_test, times, mean_hist

def infer(infer_lr, infer_iters, num_samples, q_x, model, y, y_idx, theta, dt, T, p_x0, nat_grad=False, seed=None):
    q_x.encode(y, y_idx)
    losses = []
    
    #Initialize inference optimizers
    #var_params = [q_x.info, q_x.chol_diag, q_x.chol_off]
    #infer_optim = optim.SGD(var_params, lr=infer_lr)
    
    # Fully-optimized inference loop
    for jt in range(infer_iters + 1):
        #infer_optim.zero_grad()
        loss, loss_parts, x, nat_params, mean_params, _, _ = calc_elbo(num_samples, q_x, model, y, y_idx, theta, dt, T, p_x0, seed=None)
        losses.append(loss.item())
        if x is None:
            return None, None
        #loss.backward(retain_graph=True)
        #print(q_x.info.grad, q_x.chol_diag.grad, q_x.chol_off.grad)
        
        if jt < infer_iters:
            # Take gradient step
            #torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            #torch.nn.utils.clip_grad_norm_(q_theta.parameters(), 5.0)
            
            # Replace gradient w/ natural gradient
            #if nat_grad:
            #    q_x.update_nat_grad(nat_params, mean_params)
                
            #infer_optim.step()
            g = q_x.backward(loss, nat_params, mean_params, nat_grad=nat_grad)
            q_x.step(infer_lr, g)
            
    return loss, loss_parts, losses

def calc_elbo(num_samples, q_x, model, y, y_idx, theta, dt, T, p_x0, seed=None, c=1.0):
    if seed is not None:
        torch.manual_seed(seed)
    batch_size = y.shape[0]
    
    # Sample x ~ q(x)
    nat_params, mean_params, x, log_abs_det_jac_x, entropy_x = q_x(num_samples)
    if x is None:
        mean_params0, mean_params1 = mean_params
        debug_file = '{}/debug.pt'.format(save_dir)
        torch.save((nat_params, mean_params0, mean_params1), debug_file)
        print('Debug file saved to', debug_file)
        return [None] * 7
    assert (x < c).sum() == 0, x[x < c]
    assert x.shape == (num_samples, batch_size, T, model.state_dim)
    assert log_abs_det_jac_x.shape == (num_samples, batch_size) and entropy_x.shape == (batch_size, )
    
    # Compute conditional log p(x|theta)
    log_p_x, log_p_x_t = model.sde_log_prob(x, theta)
    assert log_p_x.shape == (num_samples, batch_size)
    
    # Compute log p(y|x)
    log_p_y, log_p_y_t = model.obs_log_prob(x, y, y_idx, theta)
    assert log_p_y.shape == (num_samples, batch_size)

    # Compute negative ELBO loss
    loss = - log_p_x.mean() - log_p_y.mean() - log_abs_det_jac_x.mean() - entropy_x.mean() #- \
    loss_parts = (log_p_x.detach(), log_p_y.detach(), log_abs_det_jac_x.detach(), entropy_x.detach())
    #print('log p(x)', loss_parts[0])
    #print('log p(y)', loss_parts[1])
    #print('log abs(det(jac))', loss_parts[2])
    #print('entropy', loss_parts[3])
    
    return loss, loss_parts, x, nat_params, mean_params, log_p_x_t, log_p_y_t

# Maps unconstrained Cholesky of Lambda -> Lambda (NOT -0.5 Lambda)
def unc_to_nat(unconstrained_chol_diag):
    # Transform diagonal blocks to their constrained values (i.e. lower Cholesky)
    chol_diag = LowerCholeskyTransform(SoftplusTransform())(unconstrained_chol_diag)

    # Calculate Lambda
    lambda_diag = torch.matmul(chol_diag, chol_diag.mT)

    return lambda_diag

# Maps Lambda (NOT -0.5 Lambda) -> unconstrained Cholesky of Lambda
def nat_to_unc(lambda_diag):
    # Calculate (constrained) chol_diag and chol_off
    chol_diag = torch.linalg.cholesky(lambda_diag)
    
    # Transform to unconstrained diagonal entries
    unconstrained_chol_diag = LowerCholeskyTransform(SoftplusTransform()).inv(chol_diag)

    return unconstrained_chol_diag

def custom_init_(tensor, vals):
    print('shapes', tensor.shape, vals.shape)
    if tensor.shape != vals.shape:
        tmp = torch.zeros_like(tensor)
        a, b = vals.shape
        tmp[:a, :b] = vals.clone()
        tensor.data = tmp
    else:
        tensor.data = vals.clone()

def main():
    T = 30
    dt = 0.2
    c = 1.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LotkaVolterra(T, dt, c) #to(device)

    # Model parameters
    theta = torch.tensor([0.4, 0.0025, 0.3]).to(device)
    obs_scale = 10.0
    obs_rate = 3.0
    num_obs = 8
    loc_x0 = torch.tensor([91.0, 99.0]).to(device) # torch.tensor([71.0, 79.0])
    cov_x0 = torch.eye(model.state_dim).to(device)
    p_x0 = D.multivariate_normal.MultivariateNormal(loc=loc_x0, covariance_matrix=cov_x0)
    
    model.p_x0 = p_x0
    model.obs_scale = obs_scale
    model.fix_obs_scale = True

    # Training parameters
    seed = 100
    amort_iters = 1000
    batch_size = 100
    infer_iters = 20
    num_samples = 20

    # Input files
    base_dir = 'data/sim/LV_SP_dt0-2'
    pretrain_file = 'data/sim/LV_SP/pretrain3_16.pt'
    test_file = '{}/y_dict_test.pt'.format(base_dir)

    # Load pretrained network and test data
    pretrain_net = torch.load(pretrain_file).to(device)
    x_test, y_dict_test = torch.load(test_file)

    # Output files
    out_dir = '{}/semi_amortized_infer_iters20'.format(base_dir)
    out_file = '{}/out.pt'.format(out_dir)
    
    # Train
    q_x_pretrain3_16, q_x_init_pretrain3_16, losses_pretrain3_16, losses_test_pretrain3_16, times_pretrain3_16, mean_hist3_16 = \
        train(device, model, theta, 1e-4, 1e-3, amort_iters, infer_iters, batch_size, num_samples, p_x0, obs_scale,
              pretrain_net=pretrain_net, obs_rate=obs_rate, num_obs=num_obs, seed=seed, print_every=10,
              nat_grad=True, progress_dir=out_dir, y_dict_test=y_dict_test)

    # Save output
    out = {'q_x': q_x_pretrain3_16,
           'q_x_init': q_x_init_pretrain3_16,
           'losses': losses_pretrain3_16,
           'losses_test': losses_test_pretrain3_16,
           'times': times_pretrain3_16,
           'means': mean_hist3_16}
    torch.save(out, out_file)
    print('Output saved to', out_file)

if __name__ == "__main__":
    main()
