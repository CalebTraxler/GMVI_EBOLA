import torch
import matplotlib.pyplot as plt
import numpy as np

# Import your LotkaVolterra class from the existing file
from lotka_volterra import LotkaVolterra

def plot_lv_dynamics():
    """Plot Lotka-Volterra dynamics using your existing class and data"""
    
    print("Loading data and simulating...")
    
    # Load your real data
    data_dir = '../data/lv/dt0-2'
    p_theta = torch.load(f'{data_dir}/p_theta.pt', weights_only=False)
    p_x0 = torch.load(f'{data_dir}/p_x0.pt', weights_only=False)
    
    # Sample from distributions
    theta = p_theta.sample()
    x0 = p_x0.sample()
    
    print(f"Sampled θ: {theta}")
    print(f"Sampled x₀: {x0}")
    
    # Create model
    lv = LotkaVolterra(T=500, dt=0.1, fix_obs_scale=True)
    
    # Simulate trajectory
    times = torch.arange(0, 50, 0.1)  # 50 time units
    trajectory = [x0]
    current = x0.clone()
    
    for i in range(len(times) - 1):
        # Calculate drift using your LV model
        x_batch = current.unsqueeze(0).unsqueeze(0)  # Shape for alpha function
        theta_batch = theta.unsqueeze(0)
        
        drift = lv.alpha(x_batch, theta_batch)[0, 0]
        
        # Simple Euler step
        current = current + drift * 0.1 + 0.05 * torch.randn(2) * 0.1
        current = torch.clamp(current, min=0.1)  # Keep positive
        
        trajectory.append(current.clone())
    
    trajectory = torch.stack(trajectory)
    
    # Plot
    plt.figure(figsize=(15, 5))
    
    # Time series
    plt.subplot(1, 3, 1)
    plt.plot(times, trajectory[:, 0], 'b-', label='Prey', linewidth=2)
    plt.plot(times, trajectory[:, 1], 'r-', label='Predator', linewidth=2)
    plt.xlabel('Time')
    plt.ylabel('Population')
    plt.title('Lotka-Volterra Dynamics')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Phase portrait
    plt.subplot(1, 3, 2)
    plt.plot(trajectory[:, 0], trajectory[:, 1], 'g-', linewidth=2)
    plt.plot(trajectory[0, 0], trajectory[0, 1], 'go', markersize=8, label='Start')
    plt.xlabel('Prey')
    plt.ylabel('Predator')
    plt.title('Phase Portrait')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Parameters
    plt.subplot(1, 3, 3)
    params = ['θ₁\n(growth)', 'θ₂\n(predation)', 'θ₃\n(death)', 'θ₄\n(noise)']
    plt.bar(params, theta[:4], color=['green', 'orange', 'red', 'blue'])
    plt.title('Parameters')
    plt.ylabel('Value')
    
    plt.tight_layout()
    plt.show()
    
    print(f" Plotted {len(times)} time steps")

if __name__ == "__main__":
    plot_lv_dynamics()