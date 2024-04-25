import json
import sys
from models import SIR
from advi_utils import run_experiments

def main(train_args):
    T = 14
    dt = 0.1

    # Initialize model
    model = SIR(T, dt)
    print('Using model', model.__class__.__name__)

    # Input files
    load_dir = 'data/flu'
    obs_file = '{}/data.pt'.format(load_dir)
    theta_file = '{}/theta.pt'.format(load_dir)
    x0_file = '{}/p_x0.pt'.format(load_dir)
    init_file = '{}/init.pt'.format(load_dir)

    # Output files
    save_dir = train_args['save_dir'] # save_dir is the experiment name?
 
    in_filenames = obs_file, theta_file, x0_file, init_file
    #out_filenames = save_dir, loss_file, q_x_file, init_file, time_file

    run_experiments(train_args, model, in_filenames, save_dir)

if __name__ == "__main__":
    with open(sys.argv[1], 'r') as f:
        train_args = json.load(f)
    main(train_args)
