import sys, os, copy, time
import torch
from advi_semi_amortized import *
from models import LotkaVolterra
from semi_amortized_utils import *
from transform import *

torch.set_default_dtype(torch.float64)

def train(device, model, infer_lr, infer_iters, y_dict, num_samples,
          seed=0, print_every=10, nat_grad=False, batch_size_prior=500, debug_mode=False, init_file=None): #progress_dir=None, 
    T, state_dim, obs_dim, dt = model.N, model.state_dim, model.obs_dim, model.dt
    torch.manual_seed(seed)
    print('seed', seed)
    print('device', device)
    sys.stdout.flush()
    
    # Initialize posterior q(x)
    #transform1 = model.transform
    #transform = ScaledSoftplusInvTransform(loc=1.0)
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

        #self.chol_diag.retain_grad()     # (batch_size, T, D, D)
        #self.chol_off.retain_grad()      # (batch_size, T - 1, D, D)
        #self.info.retain_grad()          # (batch_size, T, D)
    
    #Record loss throughout training
    #losses = []
    #times = [0]
    #t0 = time.time()
    
    # Load sequences, run inference
    #theta = y_dict['theta'][0].unsqueeze(0) #.to(device)
    #y, y_idx = y_dict['y'][0].unsqueeze(0), y_dict['y_idx'][0].unsqueeze(0) #.to(device)
    
    theta = y_dict['theta'] #.to(device)
    y, y_idx = y_dict['y'], y_dict['y_idx'] #.to(device)

    skip_encode = init_file is not None
    loss, loss_hist, q_x_init = \
        infer(infer_lr, infer_iters, num_samples, q_x, model, theta, y, y_idx,
              nat_grad=nat_grad, seed=None, train_mode=False, batch_size_prior=batch_size_prior, print_every=print_every, debug_mode=debug_mode, skip_encode=skip_encode)
    if loss is not None:
        print('Inference successful - final loss:', loss.item() / y.shape[0])
    else:
        loss_hist, nat_params, mean_params = loss_hist
        print('Inference failed - final loss before breaking:', loss_hist[-1])

    #if it % print_every == 0:    
    #    print('Time elapsed', times[-1])
    #    
    #    if progress_dir is not None:
    #        progress_file = '{}/iter{}.pt'.format(progress_dir, it)
    #        a, b = it - print_every + 1, it + 1
    #        progress_dict = {'q_x': q_x,
    #                         'losses': losses[a:b],
    #                         'times': times[a:b]}
    #        if y_dict_test is not None:
    #            progress_dict['losses_test'] = losses_test[-1]
    #        
    #        torch.save(progress_dict, progress_file)
    #        print('Saved progress to', progress_file)
    #
    #    print()
    #    sys.stdout.flush()

    
    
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
    c = 1.0
    model = LotkaVolterra(T, dt, c)

    # Training parameters
    seed = 200
    batch_size_prior = 500
    infer_lr = 0.1
    infer_iters = 100 #500
    num_samples = 50 # 20 is ok now
    print_every = 10 #50
    debug_mode = False

    # Input files
    in_dir = 'data/sim/LV_SP_dt0-2_encode_theta'
    data_file = '{}/y_dict_test.pt'.format(in_dir)
    p_theta_file = '{}/p_theta.pt'.format(in_dir)
    x0_file = '{}/p_x0.pt'.format(in_dir)
    init_file = None #'results/sim/LV_SP_dt0-2_encode_theta/natgrad_analytical_init/out_seq_all_iters4000.pt'

    # Output files
    out_dir = 'results/sim/LV_SP_dt0-2_encode_theta/natgrad_analytical_init'
    if debug_mode:
        out_file = '{}/out_seq2.pt'.format(out_dir)
    else:
        out_file = '{}/out_avg_debug.pt'.format(out_dir)

    # Load input
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_dict = torch.load(data_file, map_location=device)
    p_theta = torch.load(p_theta_file, map_location=device)
    p_x0 = torch.load(x0_file, map_location=device)
    model.p_theta = p_theta
    model.p_x0 = p_x0
    model.fix_obs_scale = True

    # Create output dir if doesn't yet exist
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # Run inference
    out = train(device, model, infer_lr, infer_iters, y_dict, num_samples,
                seed=seed, print_every=print_every, nat_grad=True,
                batch_size_prior=batch_size_prior, debug_mode=debug_mode,
                init_file=init_file) #, progress_dir=out_dir

    # Save output
    torch.save(out, out_file)
    print('Output saved to', out_file)

if __name__ == "__main__":
    main()
