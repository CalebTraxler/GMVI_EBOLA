import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add project path
sys.path.append(os.path.join(os.path.dirname(__file__), 'pytorch_sbm_sde_vi'))
from pytorch_sbm_sde_vi.models.sir import SIR
from pytorch_sbm_sde_vi.models.sir_gmvi import SIR_GMVI

def load_ebola_data():
    """Load Ebola data"""
    data_path = os.path.join(os.path.dirname(__file__), 'pytorch_sbm_sde_vi', 'data', 'sir', 'ebola.csv')
    data = pd.read_csv(data_path)
    
    # Population estimates (2014) - "close" population at risk
    # Much smaller than total country population for realistic Ebola modeling
    population_estimates = {
        'guinea': 2000,    # ~2000 people in affected regions
        'liberia': 800,    # ~800 people in affected regions  
        'sierraleone': 1200   # ~1200 people in affected regions
    }
    
    regions = ['guinea', 'liberia', 'sierraleone']
    region_names = ['Guinea', 'Liberia', 'Sierra Leone']
    
    processed_data = {}
    
    for region, region_name in zip(regions, region_names):
        daily_cases = data[region].values
        times = data['time'].values
        total_pop = population_estimates[region]
        cumulative_cases = np.cumsum(daily_cases)
        
        processed_data[region] = {
            'name': region_name,
            'times': times,
            'daily_cases': daily_cases,
            'cumulative_cases': cumulative_cases,
            'total_pop': total_pop,
            'total_cases': cumulative_cases[-1]
        }
    
    return processed_data

def create_ebola_observations_fixed(cumulative_cases, total_pop):
    """Create observations for Ebola data using professor's approach - FIXED"""
    # Professor's approach: cumulative_cases ≈ (N-S)
    # So: S ≈ N - cumulative_cases
    # For the SIR model, we need [S, I] observations
    
    # Use a more realistic scaling approach
    # Scale so that the final attack rate is reasonable (~50% of population)
    original_total_cases = cumulative_cases[-1]
    target_attack_rate = 0.5  # 50% attack rate
    target_final_cases = total_pop * target_attack_rate
    scale_factor = target_final_cases / original_total_cases
    scaled_cumulative_cases = cumulative_cases * scale_factor
    
    # S observations: S = N - scaled_cumulative_cases
    S_obs = total_pop - scaled_cumulative_cases
    
    # I observations: Estimate from daily cases using sliding window
    infectious_period = 7  # days
    I_obs = np.zeros(len(scaled_cumulative_cases))
    
    for t in range(len(scaled_cumulative_cases)):
        start_idx = max(0, t - infectious_period + 1)
        if start_idx > 0:
            I_obs[t] = scaled_cumulative_cases[t] - scaled_cumulative_cases[start_idx - 1]
        else:
            I_obs[t] = scaled_cumulative_cases[t]
    
    # Ensure valid bounds
    S_obs = np.maximum(S_obs, 0)
    I_obs = np.maximum(I_obs, 0)
    
    # Don't scale down I observations - keep them proportional to S
    # I_obs = I_obs * 0.1  # Remove this scaling
    
    return S_obs, I_obs

def run_ebola_gmvi_fixed(region_data, region_name):
    """Run proper GMVI for Ebola data using existing framework - FIXED"""
    
    print(f"\n{'='*60}")
    print(f"Ebola GMVI Fixed - {region_name}")
    print(f"{'='*60}")
    
    times = region_data['times']
    cumulative_cases = region_data['cumulative_cases']
    total_pop = region_data['total_pop']
    total_cases = region_data['total_cases']
    
    print(f"Data Summary:")
    print(f"  Time points: {len(times)}")
    print(f"  Total population: {total_pop:,}")
    print(f"  Total cases: {total_cases:,}")
    print(f"  Attack rate: {total_cases/total_pop*100:.4f}%")
    
    # Create observations using professor's approach - FIXED
    S_obs, I_obs = create_ebola_observations_fixed(cumulative_cases, total_pop)
    
    # Convert to torch tensors
    times_torch = torch.tensor(times, dtype=torch.float32)
    observations = torch.stack([
        torch.tensor(S_obs, dtype=torch.float32),
        torch.tensor(I_obs, dtype=torch.float32)
    ], dim=1)  # Shape: [T, 2]
    
    print(f"  Observations shape: {observations.shape}")
    print(f"  S range: [{S_obs.min():.0f}, {S_obs.max():.0f}]")
    print(f"  I range: [{I_obs.min():.0f}, {I_obs.max():.0f}]")
    
    # Create SIR model
    T = len(times)
    dt = 1.0  # Daily time steps
    sir_model = SIR(T=T, dt=dt, min_val=1.0)
    
    # Initialize parameters (log scale) - reasonable for Ebola
    beta_init = np.log(0.3)  # Transmission rate
    gamma_init = np.log(0.14)  # Recovery rate
    obs_noise_init = np.log(50.0)  # Observation noise (appropriate for smaller scale)
    
    fixed_theta = torch.tensor([beta_init, gamma_init, obs_noise_init], dtype=torch.float32)
    
    print(f"\n Initial SIR Parameters:")
    print(f"  β (transmission): {np.exp(beta_init):.3f} per day")
    print(f"  γ (recovery): {np.exp(gamma_init):.3f} per day")
    print(f"  R₀ = β/γ = {np.exp(beta_init)/np.exp(gamma_init):.2f}")
    print(f"  Infectious period = {1/np.exp(gamma_init):.1f} days")
    
    # Run GMVI with full-rank
    gmvi = SIR_GMVI(sir_model, times_torch, times_torch, observations, fixed_theta, full_rank=True)
    gmvi.initialize_variational_params()
    
    # Train
    print(f"\n Training full-rank GMVI...")
    elbo_history, var_history = gmvi.train(n_epochs=200, lr=0.01, n_samples=20)
    
    # Get posterior
    mu_post, std_post, theta_mean, theta_std = gmvi.get_posterior()
    
    # Extract parameter estimates
    beta_est = torch.exp(theta_mean[0]).item()
    gamma_est = torch.exp(theta_mean[1]).item()
    obs_noise_est = torch.exp(theta_mean[2]).item()
    R0_est = beta_est / gamma_est
    
    print(f"\n Posterior Parameter Estimates:")
    print(f"  β (transmission): {beta_est:.4f} ± {torch.exp(theta_std[0]).item():.4f}")
    print(f"  γ (recovery): {gamma_est:.4f} ± {torch.exp(theta_std[1]).item():.4f}")
    print(f"  R₀ = β/γ = {R0_est:.2f}")
    print(f"  Infectious period = {1/gamma_est:.1f} days")
    print(f"  Observation noise: {obs_noise_est:.1f}")
    
    # Save results
    results = {
        'region': region_name,
        'mu_post': mu_post,
        'std_post': std_post,
        'theta_mean': theta_mean,
        'theta_std': theta_std,
        'times': times_torch,
        'observations': observations,
        'S_obs': S_obs,
        'I_obs': I_obs,
        'elbo_history': elbo_history,
        'var_history': var_history,
        'beta_est': beta_est,
        'gamma_est': gamma_est,
        'R0_est': R0_est,
        'obs_noise_est': obs_noise_est,
        'total_pop': total_pop,
        'total_cases': total_cases
    }
    
    return results

def plot_ebola_gmvi_fixed_results(results, save_dir='.'):
    """Plot Ebola GMVI results with proper scale handling - FIXED"""
    
    region_name = results['region']
    mu_post = results['mu_post']
    std_post = results['std_post']
    times = results['times']
    observations = results['observations']
    S_obs = results['S_obs']
    I_obs = results['I_obs']
    elbo_history = results['elbo_history']
    var_history = results['var_history']
    beta_est = results['beta_est']
    gamma_est = results['gamma_est']
    R0_est = results['R0_est']
    total_pop = results['total_pop']
    
    # Convert to numpy for plotting
    times_np = times.detach().numpy()
    mu_post_np = mu_post.detach().numpy()
    std_post_np = std_post.detach().numpy()
    observations_np = observations.detach().numpy()
    
    # Create figure with separate S and I plots due to scale differences
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'Ebola GMVI Fixed Results - {region_name}', fontsize=16)
    
    # Plot 1: S(t) posterior (appropriate scale)
    ax1.plot(times_np, mu_post_np[:, 0], 'g-', linewidth=3, label='S(t) mean')
    ax1.fill_between(times_np, 
                     mu_post_np[:, 0] - 2*std_post_np[:, 0],
                     mu_post_np[:, 0] + 2*std_post_np[:, 0], 
                     color='green', alpha=0.2, label='S ±2σ')
    ax1.scatter(times_np, S_obs, color='darkgreen', s=30, alpha=0.7, label='Observations')
    ax1.axhline(y=total_pop, color='k', linestyle='--', alpha=0.5, label=f'Total Pop ({total_pop:,})')
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Susceptible Population')
    ax1.set_title('S(t) Posterior')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Format y-axis appropriately based on population size
    if total_pop >= 1e6:
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    elif total_pop >= 1e3:
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e3:.1f}K'))
    else:
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.0f}'))
    
    # Plot 2: I(t) posterior (low scale - thousands)
    ax2.plot(times_np, mu_post_np[:, 1], 'r-', linewidth=3, label='I(t) mean')
    ax2.fill_between(times_np, 
                     mu_post_np[:, 1] - 2*std_post_np[:, 1],
                     mu_post_np[:, 1] + 2*std_post_np[:, 1], 
                     color='red', alpha=0.2, label='I ±2σ')
    ax2.scatter(times_np, I_obs, color='darkred', s=30, alpha=0.7, label='Observations')
    ax2.set_xlabel('Time (days)')
    ax2.set_ylabel('Infectious Population')
    ax2.set_title('I(t) Posterior')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(save_dir, f'ebola_gmvi_fixed_{region_name.lower().replace(" ", "_")}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {plot_file}")
    
    plt.show()
    
    # Create additional comparison plot
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(16, 6))
    fig2.suptitle(f'Ebola GMVI Fixed Comparison - {region_name}', fontsize=16)
    
    # Plot 3: S vs I trajectory
    ax3.plot(mu_post_np[:, 0], mu_post_np[:, 1], 'b-', linewidth=2, label='S vs I trajectory')
    ax3.set_xlabel('S(t)')
    ax3.set_ylabel('I(t)')
    ax3.set_title('S vs I Trajectory')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Parameters
    ax4.bar(['β', 'γ', 'R₀'], 
            [beta_est, gamma_est, R0_est],
            color=['red', 'blue', 'green'], alpha=0.7)
    ax4.set_ylabel('Value')
    ax4.set_title('Learned Parameters')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'ebola_gmvi_fixed_comparison_{region_name.lower().replace(" ", "_")}.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return plot_file

def main():
    """Run Ebola GMVI for all regions - FIXED"""
    
    print("Ebola GMVI Fixed using Existing Framework")
    print("=" * 60)
    print("Professor's approach: cumulative_cases ≈ (N-S)")
    print("Using existing SIR model and GMVI framework")
    print("Full-rank Gaussian variational inference")
    print("Fixed observation model and scale handling")
    print("=" * 60)
    
    # Load data
    processed_data = load_ebola_data()
    
    # Results storage
    all_results = {}
    
    # Run inference for each region
    for region, region_data in processed_data.items():
        region_name = region_data['name']
        
        try:
            # Run GMVI with full-rank
            results = run_ebola_gmvi_fixed(region_data, region_name)
            
            # Plot results
            plot_file = plot_ebola_gmvi_fixed_results(results)
            
            # Store results
            all_results[region] = results
            
            # Save posterior samples
            torch.save(results, f'ebola_gmvi_fixed_{region}_results.pt')
            print(f"Results saved to ebola_gmvi_fixed_{region}_results.pt")
            
        except Exception as e:
            print(f"Error processing {region_name}: {e}")
            continue
    
    # Summary comparison
    print(f"\n{'='*60}")
    print("EBOLA GMVI FIXED - REGIONAL COMPARISON")
    print(f"{'='*60}")
    
    for region, results in all_results.items():
        region_name = results['region']
        beta_est = results['beta_est']
        gamma_est = results['gamma_est']
        R0_est = results['R0_est']
        total_cases = results['total_cases']
        
        print(f"\n{region_name}:")
        print(f"  β (transmission): {beta_est:.4f}")
        print(f"  γ (recovery): {gamma_est:.4f}")
        print(f"  R₀ = β/γ = {R0_est:.2f}")
        print(f"  Infectious period = {1/gamma_est:.1f} days")
        print(f"  Total cases: {total_cases:,}")
    
    print(f"\n{'='*60}")
    print("EBOLA GMVI FIXED COMPLETE!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 