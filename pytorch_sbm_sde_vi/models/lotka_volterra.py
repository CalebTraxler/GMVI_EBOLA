import torch
from torch import distributions as D
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# Add the parent directory (pytorch_sbm_sde_vi) to Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Now your imports should work
from models.model import Model
from transform import SoftplusInvTransform

class LotkaVolterra(Model):
    def __init__(self, T, dt, fix_obs_scale, min_val=1.0):  # Fixed typo here
        transform = [D.transforms.AffineTransform(loc=-min_val, scale=1.0), 
                    D.transforms.SoftplusTransform(), 
                    D.transforms.AffineTransform(loc=min_val, scale=1.0)]
        super().__init__(T, dt, state_dim=2, obs_dim=2, transform=transform, fix_obs_scale=fix_obs_scale)
    
    def split(self, x, theta):
        # sde_log_prob: x.shape == (batch_size, T - 1, state_dim)
        # sample: x.shape == (batch_size, state_dim)
        u, v = x.split(1, dim=-1) # (batch_size, T, 1) or (batch_size, 1)
        if x.ndim >= 3 and theta.ndim == 2:
            theta1, theta2, theta3 = [tmp.unsqueeze(1) for tmp in theta[..., :3].split(1, dim=-1)] # (batch_size, 1, 1)
        else:
            theta1, theta2, theta3 = theta[..., :3].split(1, dim=-1) # (batch_size, 1) or (1, )
        return (u, v), (theta1, theta2, theta3)
    
    def alpha(self, x, theta):
        (u, v), (theta1, theta2, theta3) = self.split(x, theta)
        alpha = torch.cat((theta1 * u - theta2 * u * v, theta2*u*v - theta3*v), dim=-1)
        return alpha
    
    def beta(self, x, theta):
        (u, v), (theta1, theta2, theta3) = self.split(x, theta)
        beta = torch.stack((torch.cat((theta1*u + theta2*u*v + 1e-4, -theta2*u*v), dim=-1),
                            torch.cat((-theta2*u*v, theta3*v + theta2*u*v + 1e-4), dim=-1)), dim=-2)
        return beta
    
    def get_obs_sd(self, theta):
        return theta[..., -1]
    
    def obs_log_prob(self, x, y, y_idx, theta):
        # x.shape == (batch_size, T, D) or (num_samples, batch_size, T, D)
        # y.shape == (batch_size, num_obs, D) or (num_obs, D)
        # y_idx.shape == (batch_size, num_obs) or (num_obs, )
        # theta.shape == (batch_size, num_params) or (num_params, )
        theta_obs = self.get_obs_sd(theta).reshape(-1, 1, 1) # (batch_size, 1, 1)
        
        # Obtain loc parameter
        if y_idx.dtype is torch.bool:
            theta_obs = (theta_obs * torch.ones_like(y))[y_idx]
            loc = x[:,y_idx]
            y = y[y_idx]
        elif y_idx.ndim > 1:
            batch_size, num_obs = y_idx.shape
            batch_idx = torch.arange(batch_size, dtype=torch.int, device=self.device).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int, device=self.device)
            loc = x[..., batch_idx, y_idx, :]
        else:
            loc = x[..., y_idx, :]
        
        # Obtain scale parameter
        obs_scale = theta_obs if self.fix_obs_scale else loc * theta_obs
        
        p_y_base = D.normal.Normal(loc=loc, scale=obs_scale)
        p_y = D.transformed_distribution.TransformedDistribution(p_y_base, self.transform)
        log_p_y_t = p_y.log_prob(y).sum(-1)
        
        if y_idx.dtype is torch.bool:
            out = torch.zeros_like(x[...,0])
            out[:,y_idx] = log_p_y_t
            return out.sum(-1)
        return log_p_y_t.sum(-1)


def load_existing_lv_data():
    """Load the existing Lotka-Volterra data files"""
    
    data_dir = '../data/lv/dt0-2'
    
    print("Loading existing Lotka-Volterra data...")
    
    try:
        # Load with weights_only=False to handle the torch.distributions objects
        p_theta = torch.load(os.path.join(data_dir, 'p_theta.pt'), weights_only=False)
        p_x0 = torch.load(os.path.join(data_dir, 'p_x0.pt'), weights_only=False)
        
        print(f"✓ Loaded p_theta: {type(p_theta)}")
        print(f"✓ Loaded p_x0: {type(p_x0)}")
        
        return p_theta, p_x0
        
    except Exception as e:
        print(f"Error loading existing data: {e}")
        return None, None


def create_synthetic_lv_observations(T=100, dt=0.2):
    """Create synthetic Lotka-Volterra observations"""
    
    print("Creating synthetic Lotka-Volterra observations...")
    
    # Time setup
    times = torch.arange(0, T, dt)
    
    # True Lotka-Volterra parameters
    true_theta = torch.tensor([0.5, 0.3, 0.4, 0.1])  # [growth, predation, death, obs_noise]
    
    # Initial populations: some prey, fewer predators
    u0, v0 = 8.0, 3.0  # prey, predators
    
    # Simulate predator-prey dynamics
    trajectory = []
    u, v = u0, v0
    
    for t in range(len(times)):
        trajectory.append([u, v])
        
        if t < len(times) - 1:
            # Lotka-Volterra dynamics
            du_dt = true_theta[0] * u - true_theta[1] * u * v  # prey growth - predation
            dv_dt = true_theta[1] * u * v - true_theta[2] * v  # predator growth - death
            
            # Euler step with small noise
            u = u + du_dt * dt + 0.1 * torch.randn(1).item() * dt
            v = v + dv_dt * dt + 0.1 * torch.randn(1).item() * dt
            
            # Keep populations positive
            u = max(0.1, u)
            v = max(0.1, v)
    
    trajectory = torch.tensor(trajectory)
    
    # Create observations (every 5 time steps)
    obs_step = 5
    obs_indices = torch.arange(0, len(times), obs_step)
    obs_times = times[obs_indices]
    
    # Add observation noise
    true_obs = trajectory[obs_indices]
    obs_noise = true_theta[3]
    obs_vals = true_obs + obs_noise * torch.randn_like(true_obs)
    obs_vals = torch.clamp(obs_vals, 0.1, None)  # Keep positive
    
    return trajectory, obs_times, obs_vals, true_theta


def create_lv_data_files():
    """Create complete data files for Lotka-Volterra model"""
    
    trajectory, obs_times, obs_vals, true_theta = create_synthetic_lv_observations()
    
    print("Creating Lotka-Volterra data files...")
    
    # 1. obs_file: (obs_times, obs_vals)
    obs_data = (obs_times, obs_vals)
    torch.save(obs_data, 'lv_obs_data.pt')
    print(f"✓ lv_obs_data.pt: {obs_times.shape[0]} observations")
    
    # 2. theta_file: parameter initialization
    theta_init = {
        'mean': torch.tensor([0.4, 0.25, 0.35, 0.05]),  # Initial guess
        'log_var': torch.tensor([-1.0, -1.0, -1.0, -2.0])  # Initial variance
    }
    torch.save(theta_init, 'lv_theta_init.pt')
    print("✓ lv_theta_init.pt: parameter initialization")
    
    # 3. x0_file: initial state distribution
    p_x0 = D.Normal(
        loc=torch.tensor([8.0, 3.0]),      # Mean populations
        scale=torch.tensor([1.0, 0.5])     # Small variance
    )
    torch.save(p_x0, 'lv_x0_init.pt')
    print("✓ lv_x0_init.pt: initial state distribution")
    
    # 4. init_file: trajectory initialization
    x_init = {
        'mean': trajectory.clone(),
        'log_var': -2.0 * torch.ones_like(trajectory)
    }
    torch.save(x_init, 'lv_x_init.pt')
    print(f"✓ lv_x_init.pt: trajectory initialization {trajectory.shape}")
    
    return ['lv_obs_data.pt', 'lv_theta_init.pt', 'lv_x0_init.pt', 'lv_x_init.pt']


def test_lv_model(data_files=None):
    """Test the Lotka-Volterra model"""
    
    # Create LV model
    T = 100
    dt = 0.2
    lv_model = LotkaVolterra(T=T, dt=dt, fix_obs_scale=True)
    
    if data_files:
        print("\nTesting with data files...")
        try:
            # This would need a load_data method - let's test without for now
            print("Note: LotkaVolterra class doesn't have load_data method like SIR")
        except Exception as e:
            print(f"Error loading data: {e}")
    
    print("\nTesting LV model components...")
    
    # Test with sample data
    batch_size = 2
    x_sample = torch.tensor([[[8.0, 3.0], [7.5, 3.2]], [[9.0, 2.8], [8.2, 3.5]]])  # (batch, time, state)
    theta_sample = torch.tensor([[0.5, 0.3, 0.4, 0.1], [0.4, 0.25, 0.35, 0.08]])  # (batch, params)
    
    # Test alpha (drift) function
    alpha_result = lv_model.alpha(x_sample, theta_sample)
    print(f"✓ Alpha (drift) shape: {alpha_result.shape}")
    print(f"  Sample values: {alpha_result[0, 0]}")
    
    # Test beta (diffusion) function
    beta_result = lv_model.beta(x_sample, theta_sample)
    print(f"✓ Beta (diffusion) shape: {beta_result.shape}")
    
    # Test observation log probability
    y_sample = torch.tensor([[8.1, 3.1], [7.6, 3.3]])  # observations
    y_idx = torch.tensor([0, 1])  # observation indices
    
    obs_log_prob = lv_model.obs_log_prob(x_sample, y_sample, y_idx, theta_sample)
    print(f"✓ Observation log probability: {obs_log_prob}")
    
    return lv_model


def plot_lv_dynamics():
    """Plot Lotka-Volterra predator-prey dynamics"""
    
    trajectory, obs_times, obs_vals, true_theta = create_synthetic_lv_observations()
    
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Time series
    plt.subplot(1, 3, 1)
    times = torch.arange(0, 100, 0.2)
    plt.plot(times, trajectory[:, 0], 'b-', label='Prey (u)', linewidth=2)
    plt.plot(times, trajectory[:, 1], 'r-', label='Predator (v)', linewidth=2)
    plt.plot(obs_times, obs_vals[:, 0], 'bo', markersize=4, alpha=0.7, label='Prey obs')
    plt.plot(obs_times, obs_vals[:, 1], 'ro', markersize=4, alpha=0.7, label='Predator obs')
    plt.xlabel('Time')
    plt.ylabel('Population')
    plt.title('Lotka-Volterra Dynamics')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Phase portrait
    plt.subplot(1, 3, 2)
    plt.plot(trajectory[:, 0], trajectory[:, 1], 'g-', linewidth=2, label='True trajectory')
    plt.plot(obs_vals[:, 0], obs_vals[:, 1], 'ko', markersize=4, alpha=0.7, label='Observations')
    plt.plot(trajectory[0, 0], trajectory[0, 1], 'go', markersize=8, label='Start')
    plt.xlabel('Prey (u)')
    plt.ylabel('Predator (v)')
    plt.title('Phase Portrait')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Parameter values
    plt.subplot(1, 3, 3)
    param_names = ['Growth', 'Predation', 'Death', 'Obs Noise']
    plt.bar(param_names, true_theta, color=['green', 'orange', 'red', 'blue'])
    plt.ylabel('Parameter Value')
    plt.title('True Parameters')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()


