import json
import sys
from models import SCON
from advi_utils import train

def main(train_args):
    T = 100
    dt = 1.0
    obs_CO2 = True    # whether or not to use CO2 obs (True to use CO2, False o/w)
    state_dim = 3     # assumes that obs_ndim = state_ndim + 1, with the last dim being CO2
    obs_error_scale = 0.05
    sigma_x0_scale = 0.1
    temp_ref = 283
    temp_rise = 5     # High estimate of 5 celsius temperature rise by 2100. 

    # Inference parameters
    model_type = SCON
    diffusion_type = 'C'

    # Input files
    load_dir = 'data/sim/SCON-C_T100'
    obs_file = '{}/data.pt'.format(load_dir)
    theta_file = '{}/theta.pt'.format(load_dir)
    x0_file = '{}/p_x0.pt'.format(load_dir)

    # Output file
    #out_filename = '../results/advi_SCON-C_very_short_{}.pt'.format(args.seed)
    #print('Output filename:', out_filename)
    save_dir = train_args['save_dir']
    loss_file = '{}/losses.pt'.format(save_dir)
    q_x_file = '{}/q_x.pt'.format(save_dir)
    init_file = '{}/q_x_init.pt'.format(save_dir)
    time_file = '{}/times.pt'.format(save_dir)

    # Initialize model
    model = model_type(T, dt, obs_error_scale, sigma_x0_scale, temp_ref, temp_rise, diffusion_type)
    print('Using model', model.__class__.__name__, model.diffusion_type)
    #model_params = T, dt, obs_CO2, state_dim, obs_error_scale, sigma_x0_scale, \
    #    temp_ref, temp_rise, model_type, diffusion_type

    in_filenames = load_dir, obs_file, theta_file, x0_file
    out_filenames = save_dir, loss_file, q_x_file, init_file, time_file

    train(train_args, model, in_filenames, out_filenames)

if __name__ == "__main__":
    with open(sys.argv[1], 'r') as f:
        train_args = json.load(f)
    main(train_args)
