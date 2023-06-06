import json
import sys
from models import LotkaVolterra
from advi_utils import train

def main(train_args):
    T = 40
    dt = 0.1

    # Initialize model
    model = LotkaVolterra(T, dt)
    print('Using model', model.__class__.__name__)

    # Input files
    load_dir = 'data/sim/LV'
    obs_file = '{}/data.pt'.format(load_dir)
    theta_file = '{}/theta.pt'.format(load_dir)
    x0_file = '{}/p_x0.pt'.format(load_dir)

    # Output files
    save_dir = train_args['save_dir']
    loss_file = '{}/losses.pt'.format(save_dir)
    q_x_file = '{}/q_x.pt'.format(save_dir)
    init_file = '{}/q_x_init.pt'.format(save_dir)
    time_file = '{}/times.pt'.format(save_dir)
 
    in_filenames = load_dir, obs_file, theta_file, x0_file
    out_filenames = save_dir, loss_file, q_x_file, init_file, time_file

    train(train_args, model, in_filenames, out_filenames)

if __name__ == "__main__":
    with open(sys.argv[1], 'r') as f:
        train_args = json.load(f)
    main(train_args)
