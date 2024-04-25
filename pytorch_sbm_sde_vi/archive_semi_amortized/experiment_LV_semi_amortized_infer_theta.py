import sys, os, copy, time
import torch
from torch import optim
from torch import distributions as D
import numpy as np
#from tqdm import tqdm
from advi_semi_amortized import GaussMarkovCholesky, FullRank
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

def init_q_x(model, theta, net_arch, net_init, pretrain_net, num_samples=1000):
    # Estimate prior mean
    if theta is None:
        theta = torch.tensor([0.4, 0.0025, 0.3, 12.0])
    x = model.sample(num_samples, theta) # (num_samples, T, state_dim)
    mean_prior = torch.mean(x, 0) # (T, state_dim)
    
    # Estimate prior cov
    x_dense = x.reshape((num_samples, -1))
    cov_prior_dense = torch.tensor(np.cov(x_dense.T, ddof=0), dtype=torch.float64)
    cov_prior_diag, cov_prior_off = trid_to_vec(cov_prior_dense, model.state_dim)
    precision_prior_diag, precision_prior_off = block_trid_inv(cov_prior_diag, cov_prior_off)
    chol_prior_diag, chol_prior_off = block_chol(precision_prior_diag, precision_prior_off)
        
    # Initialize variational posterior q(x)
    q_x = GaussMarkovCholesky(mean_prior.clone(), chol_prior_diag.clone(), chol_prior_off.clone(),
                              ScaledSoftplusInvTransform(loc=1.0), net_arch=net_arch, net_init=net_init, pretrain_net=copy.deepcopy(pretrain_net))
    
    return q_x

def init_q_theta(model):
    theta_loc = model.p_theta.base_dist.loc
    theta_lambda = model.p_theta.base_dist.precision_matrix
    theta_eta = theta_lambda @ theta_loc
    q_theta = FullRank(theta_eta, torch.linalg.cholesky(theta_lambda), SoftplusInvTransform())
    
    return q_theta

def train(device, y_dict_train, model, theta, amort_lr, infer_lr, amort_iters, infer_iters, batch_size, num_samples,
          net_arch=None, net_init=None, pretrain_net=None, seed=0, print_every=10, y_dict_test=None,
          nat_grad=False, progress_dir=None, infer_theta=1):
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    print('net_init', net_init)
    print('device', device)
    print('infer_theta_mode', infer_theta)
    
    # Initialize posterior q(theta)
    fix_theta = theta is not None
    if fix_theta:
        assert infer_theta == 0
    q_theta = init_q_theta(model).to(device) if not fix_theta else None
    print('q(theta)', q_theta)
    sys.stdout.flush()
    
    # Initialize posterior q(x)
    q_x = init_q_x(model, theta, net_arch, net_init, pretrain_net).to(device)
    
    # Save initial state of q(theta) and q(x)
    # TODO: Make sure can be loaded to CPU
    if not fix_theta: q_theta_init = copy.deepcopy(q_theta)
    q_x_init = copy.deepcopy(q_x)
    
    #Record loss throughout training
    losses = []
    losses_test = []
    times = [0]
    t0 = time.time()
    
    # Initialize amortized optimizer
    if fix_theta:
        params = q_x.parameters()
    else:
        params = list(q_x.parameters()) + list(q_theta.parameters())
    amort_optim = optim.Adagrad(params, lr = amort_lr)
    
    # Load train sequences
    y_train, y_train_idx = y_dict_train['y'].to(device), y_dict_train['y_idx'].to(device)
    num_train = len(y_train)
    
    # Load test sequences
    if y_dict_test is not None:
        y_test, y_test_idx = y_dict_test['y'].to(device), y_dict_test['y_idx'].to(device)
        num_test = len(y_test)
        
    # Create output dir if doesn't yet exist
    if progress_dir is not None and not os.path.exists(progress_dir):
        os.makedirs(progress_dir)
    
    # Semi-amortized inference loop
    for it in range(amort_iters + 1): #tqdm(range(amort_iters + 1)):
        # Check test loss
        if it % print_every == 0 and y_dict_test is not None:
            test_loss, test_loss_hist, _, _, _, _ = \
                infer(infer_lr, infer_iters, num_samples, q_x, q_theta, model, theta, y_test, y_test_idx,
                      nat_grad=nat_grad, seed=None, N=num_test, infer_theta=infer_theta, train_mode=False)
            losses_test.append(test_loss_hist)
        
        # Draw a batch of training sequences
        rnd = torch.randint(num_train, (batch_size, ))
        y, y_idx = y_train[rnd], y_train_idx[rnd]
        
        # Run inference optimization and compute loss
        amort_optim.zero_grad()
        loss, loss_hist, nat_params_theta, mean_params_theta, _, _ = \
            infer(infer_lr, infer_iters, num_samples, q_x, q_theta, model, theta, y, y_idx,
                  nat_grad=nat_grad, seed=None, N=num_train, infer_theta=infer_theta)
        if loss is None: return None
        losses.append(loss_hist)

        if it % print_every == 0:
            print('Iteration', it)
            if y_dict_test is not None:
                print('Test loss: {}'.format(test_loss.item()))
            print('Train loss:', loss.item())
            print('Time elapsed', times[-1])

            if progress_dir is not None:
                # TODO: Make sure these can be uploaded to CPU
                progress_file = '{}/iter{}.pt'.format(progress_dir, it)
                a, b = it - print_every + 1, it + 1
                progress_dict = {'q_x': q_x,
                                 'losses': losses[a:b],
                                 'times': times[a:b]}
                if y_dict_test is not None:
                    progress_dict['losses_test'] = losses_test[-1]
                if not fix_theta:
                    progress_dict['q_theta'] = q_theta

                torch.save(progress_dict, progress_file)
                print('Saved progress to', progress_file)
            print()
            sys.stdout.flush()
        
        if it < amort_iters:
            # Take gradient step
            loss.backward()
            if infer_theta == 1 and nat_grad:
                q_theta.update_nat_grad(nat_params_theta, mean_params_theta)
            
            torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            if infer_theta == 2 or not nat_grad:
                torch.nn.utils.clip_grad_norm_(q_theta.parameters(), 5.0)
            
            amort_optim.step()
            times.append(time.time() - t0)

    print('\nAll finished! Now, we need to check outputs to see if things worked...')
    
    out = {'q_x': q_x,
           'q_x_init': q_x_init,
           'losses': losses,
           'losses_test': losses_test,
           'times': times}
    if not fix_theta:
        out['q_theta'] = q_theta
        out['q_theta_init'] = q_theta_init

    return out

def infer(infer_lr, infer_iters, num_samples, q_x, q_theta, model, theta, y, y_idx,
          nat_grad=False, seed=None, N=0, infer_theta=1, train_mode=True):
    # Encode q(theta, x|y) = q(theta) q(x|y)
    q_theta.reset()
    q_x.encode(y, y_idx)
    loss_hist = []

    # If eval_mode is on, don't create/retain grad graph at the end of each iteration
    # Otherwise, will cause a memory leak
    create_graph = train_mode
    retain_graph = train_mode
    
    # Fully-optimized inference loop
    for jt in range(infer_iters + 1):
        #infer_optim.zero_grad()
        outer_loss = jt == infer_iters
        loss, nat_params_theta, mean_params_theta, nat_params_x, mean_params_x = \
            calc_elbo(num_samples, q_x, q_theta, model, theta, y, y_idx,
                      seed=None, N=N, outer_loss=outer_loss, infer_theta=infer_theta)
        loss_hist.append(loss.item())

        if jt < infer_iters:
            # Take gradient step
            if infer_theta == 2:
                g_theta = q_theta.backward(loss, nat_params_theta, mean_params_theta, nat_grad=nat_grad,
                                           create_graph=create_graph, retain_graph=True)
            g_x = q_x.backward(loss, nat_params_x, mean_params_x, nat_grad=nat_grad,
                               create_graph=create_graph, retain_graph=retain_graph)
            
            #torch.nn.utils.clip_grad_norm_(q_x.parameters(), 5.0)
            #torch.nn.utils.clip_grad_norm_(q_theta.parameters(), 5.0)
            
            if infer_theta == 2:
                q_theta.step(infer_lr, g_theta)
            q_x.step(infer_lr, g_x)
            
    return loss, loss_hist, nat_params_theta, mean_params_theta, nat_params_x, mean_params_x

def calc_elbo(num_samples, q_x, q_theta, model, theta, y, y_idx,
              seed=None, N=0, outer_loss=True, infer_theta=1):
    if seed is not None:
        torch.manual_seed(seed)
    batch_size = y.shape[0]
    dt, T, p_x0 = model.dt, model.N, model.p_x0
    if N == 0:
        N = batch_size
    min_x = model.transform[-1].loc
    
    # Sample theta ~ q(theta)
    #infer_theta = theta is None
    if infer_theta > 0:
        nat_params_theta, mean_params_theta, theta, log_abs_det_jac_theta, entropy_theta = q_theta(num_samples * batch_size) # theta.shape == (batch_size, num_params)
        theta = theta.reshape((num_samples, batch_size, 1, -1))
        log_abs_det_jac_theta = log_abs_det_jac_theta.reshape((num_samples, batch_size))
        assert log_abs_det_jac_theta.shape == (num_samples, batch_size) and entropy_theta.shape == ()
    
    # Sample x ~ q(x)
    nat_params_x, mean_params_x, x, log_abs_det_jac_x, entropy_x = q_x(num_samples)
    if x is None:
        mean_params0, mean_params1 = mean_params
        debug_file = '{}/debug.pt'.format(save_dir)
        torch.save((nat_params, mean_params0, mean_params1), debug_file)
        print('Debug file saved to', debug_file)
        return [None] * 3
    log_abs_det_jac_x = log_abs_det_jac_x.sum(-1)
    entropy_x = entropy_x.sum(-1)
    assert (x < min_x).sum() == 0, x[x < min_x]
    assert x.shape == (num_samples, batch_size, T, model.state_dim)
    assert log_abs_det_jac_x.shape == (num_samples, ) and entropy_x.shape == ()
    
    # x.shape == (num_samples, batch_size, T, model.state_dim)
    # theta.shape == (num_samples, batch_size, model.param_dim)
    
    # Compute conditional log p(x|theta)
    log_p_x = model.sde_log_prob(x, theta).sum(-1)
    assert log_p_x.shape == (num_samples, )
    
    # Compute log p(y|x, theta)
    log_p_y = model.obs_log_prob(x, y, y_idx, theta).sum(-1)
    assert log_p_y.shape == (num_samples, )

    # Compute negative ELBO loss
    loss = -(log_p_x.mean() + log_p_y.mean() + log_abs_det_jac_x.mean() + entropy_x) / batch_size
    if (infer_theta == 1 and outer_loss) or infer_theta == 2:
        # Compute log p(theta)
        log_p_theta = model.theta_log_prob(theta).reshape((num_samples, batch_size))
        
        # Add theta loss terms
        loss += -(log_p_theta.mean() + log_abs_det_jac_theta.mean() + entropy_theta) / N

    return loss, nat_params_theta, mean_params_theta, nat_params_x, mean_params_x

def main(infer_theta_mode):
    assert infer_theta_mode in [0, 1, 2], 'Unrecognized infer theta choice'

    T = 30
    dt = 0.2
    c = 1.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LotkaVolterra(T, dt, c).to(device)

    # Training parameters
    seed = 200
    amort_iters = 1000
    batch_size = 100
    infer_iters = 20
    num_samples = 20
    
    # Input files
    in_dir = 'data/sim/LV_SP_dt0-2_infer_theta'
    pretrain_file = 'data/sim/LV_SP/pretrain3_16.pt'
    data_file = '{}/data_dict.pt'.format(in_dir)
    p_theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)

    # Output files
    out_dir = 'results/sim/LV_SP_dt0-2_infer_theta/infer_theta{}_1e-3'.format(infer_theta_mode)
    out_file = '{}/out.pt'.format(out_dir)

    # Load input
    pretrain_net = torch.load(pretrain_file).to(device)
    y_dict_train, y_dict_test = torch.load(data_file)
    p_theta = torch.load(p_theta_file)
    p_x0 = torch.load(x0_file)
    model.p_theta = p_theta
    model.p_x0 = p_x0
    model.fix_obs_scale = True
    
    # Train
    out = train(device, y_dict_train, model, None, 1e-3, 1e-4, amort_iters, infer_iters, batch_size, num_samples,
                pretrain_net=pretrain_net, seed=seed, print_every=10, infer_theta=infer_theta_mode,
                y_dict_test=y_dict_test, nat_grad=True, progress_dir=out_dir)

    # Save output
    torch.save(out, out_file)
    print('Output saved to', out_file)

if __name__ == "__main__":
    main(int(sys.argv[1]))
