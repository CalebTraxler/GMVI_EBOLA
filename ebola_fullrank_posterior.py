import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from torch.optim import Adam
from torch.distributions import MultivariateNormal

def load_ebola_data():
    """Load Ebola data"""
    data_path = os.path.join(os.path.dirname(__file__), 'pytorch_sbm_sde_vi', 'data', 'sir', 'ebola.csv')
    data = pd.read_csv(data_path)
    
    # Population estimates (2014)
    population_estimates = {
        'guinea': 12000,   
        'liberia': 4500,        
        'sierraleone': 7000   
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

class FullRankEbolaInference:
    """Full-rank variational inference for Ebola SIR dynamics"""
    
    def __init__(self, times, cumulative_cases, total_pop, device='cpu'):
        self.times = torch.tensor(times, dtype=torch.float32, device=device)
        self.cumulative_cases = torch.tensor(cumulative_cases, dtype=torch.float32, device=device)
        self.total_pop = total_pop
        self.device = device
        self.T = len(times)
        
        # Full-rank parameters: [beta, gamma, log_obs_noise]
        self.theta_mu = torch.nn.Parameter(torch.tensor([0.3, 0.14, np.log(100.0)], dtype=torch.float32, device=device))
        self.theta_chol = torch.nn.Parameter(torch.eye(3, dtype=torch.float32, device=device) * 0.1)
        
        # Full-rank trajectory parameters: [S_1, ..., S_T, I_1, ..., I_T]
        trajectory_dim = 2 * self.T  # S and I for each time point
        self.trajectory_mu = torch.nn.Parameter(torch.zeros(trajectory_dim, dtype=torch.float32, device=device))
        self.trajectory_chol = torch.nn.Parameter(torch.eye(trajectory_dim, dtype=torch.float32, device=device) * 0.1)
        
        # Initialize trajectory means
        S_init = total_pop * 0.999
        I_init = 100.0
        self.trajectory_mu.data[:self.T] = S_init  # S trajectory
        self.trajectory_mu.data[self.T:] = I_init  # I trajectory
    
    def get_theta_covariance(self):
        """Get full-rank covariance for parameters"""
        L = torch.tril(self.theta_chol)
        diag_idx = torch.arange(3)
        L[diag_idx, diag_idx] = torch.nn.functional.softplus(L[diag_idx, diag_idx])
        return L @ L.T + 1e-6 * torch.eye(3, device=self.device)
    
    def get_trajectory_covariance(self):
        """Get full-rank covariance for trajectories"""
        L = torch.tril(self.trajectory_chol)
        diag_idx = torch.arange(2 * self.T)
        L[diag_idx, diag_idx] = torch.nn.functional.softplus(L[diag_idx, diag_idx])
        return L @ L.T + 1e-6 * torch.eye(2 * self.T, device=self.device)
    
    def sample_parameters(self, n_samples=10):
        """Sample parameters from full-rank distribution"""
        cov = self.get_theta_covariance()
        dist = MultivariateNormal(self.theta_mu, covariance_matrix=cov)
        return dist.sample((n_samples,))
    
    def sample_trajectories(self, n_samples=10):
        """Sample trajectories from full-rank distribution"""
        cov = self.get_trajectory_covariance()
        dist = MultivariateNormal(self.trajectory_mu, covariance_matrix=cov)
        samples = dist.sample((n_samples,))
        
        # Split into S and I
        S_samples = samples[:, :self.T]
        I_samples = samples[:, self.T:]
        
        return S_samples, I_samples
    
    def elbo(self, n_samples=20):
        """Compute ELBO with full-rank distributions"""
        # Sample parameters and trajectories
        theta_samples = self.sample_parameters(n_samples)
        S_samples, I_samples = self.sample_trajectories(n_samples)
        
        # Extract parameters
        beta_samples = torch.exp(theta_samples[:, 0])
        gamma_samples = torch.exp(theta_samples[:, 1])
        obs_noise_samples = torch.exp(theta_samples[:, 2])
        
        # Compute likelihood: cumulative_cases ~ Normal(N-S, σ²)
        N_minus_S = self.total_pop - S_samples
        log_likelihood = -0.5 * torch.sum((self.cumulative_cases.unsqueeze(0) - N_minus_S)**2 / obs_noise_samples.unsqueeze(1)**2)
        
        # Compute priors on parameters
        log_prior_beta = -0.5 * torch.sum((theta_samples[:, 0] - np.log(0.3))**2 / 0.5**2)
        log_prior_gamma = -0.5 * torch.sum((theta_samples[:, 1] - np.log(0.14))**2 / 0.3**2)
        log_prior_noise = -0.5 * torch.sum((theta_samples[:, 2] - np.log(100.0))**2 / 1.0**2)
        
        # Compute entropy (log determinant of covariance)
        theta_cov = self.get_theta_covariance()
        trajectory_cov = self.get_trajectory_covariance()
        
        entropy_theta = 0.5 * torch.logdet(theta_cov)
        entropy_trajectory = 0.5 * torch.logdet(trajectory_cov)
        
        elbo = log_likelihood + log_prior_beta + log_prior_gamma + log_prior_noise + entropy_theta + entropy_trajectory
        return elbo / n_samples
    
    def parameters(self):
        """Return model parameters"""
        return [self.theta_mu, self.theta_chol, self.trajectory_mu, self.trajectory_chol]
    
    def train(self, n_epochs=500, lr=0.01):
        """Train the model"""
        optimizer = Adam(self.parameters(), lr=lr)
        
        elbo_history = []
        
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            elbo = self.elbo()
            loss = -elbo
            loss.backward()
            optimizer.step()
            
            elbo_history.append(elbo.item())
            
            if epoch % 50 == 0:
                print(f"Epoch {epoch}: ELBO = {elbo.item():.2f}")
        
        return elbo_history
    
    def get_posterior(self, n_samples=1000):
        """Get posterior estimates"""
        with torch.no_grad():
            # Sample from posterior
            theta_samples = self.sample_parameters(n_samples)
            S_samples, I_samples = self.sample_trajectories(n_samples)
            
            # Extract parameters
            beta_samples = torch.exp(theta_samples[:, 0])
            gamma_samples = torch.exp(theta_samples[:, 1])
            obs_noise_samples = torch.exp(theta_samples[:, 2])
            
            # Compute posterior means and stds
            S_mean = torch.mean(S_samples, dim=0)
            S_std = torch.std(S_samples, dim=0)
            I_mean = torch.mean(I_samples, dim=0)
            I_std = torch.std(I_samples, dim=0)
            
            beta_mean = torch.mean(beta_samples)
            beta_std = torch.std(beta_samples)
            gamma_mean = torch.mean(gamma_samples)
            gamma_std = torch.std(gamma_samples)
            obs_noise_mean = torch.mean(obs_noise_samples)
            
            return {
                'S_mean': S_mean.cpu().numpy(),
                'S_std': S_std.cpu().numpy(),
                'I_mean': I_mean.cpu().numpy(),
                'I_std': I_std.cpu().numpy(),
                'S_samples': S_samples.cpu().numpy(),
                'I_samples': I_samples.cpu().numpy(),
                'beta_mean': beta_mean.item(),
                'beta_std': beta_std.item(),
                'gamma_mean': gamma_mean.item(),
                'gamma_std': gamma_std.item(),
                'obs_noise_mean': obs_noise_mean.item(),
                'R0_mean': (beta_mean / gamma_mean).item()
            }

def run_fullrank_inference(region_data, region_name):
    """Run full-rank inference for a region"""
    
    print(f"\n{'='*60}")
    print(f"Full-Rank Ebola Inference - {region_name}")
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
    
    # Create and train model
    model = FullRankEbolaInference(times, cumulative_cases, total_pop)
    
    print(f"\nTraining full-rank variational inference...")
    elbo_history = model.train(n_epochs=300, lr=0.01)
    
    # Get posterior
    posterior = model.get_posterior()
    
    print(f"\nPosterior Estimates:")
    print(f"  β (transmission): {posterior['beta_mean']:.4f} ± {posterior['beta_std']:.4f}")
    print(f"  γ (recovery): {posterior['gamma_mean']:.4f} ± {posterior['gamma_std']:.4f}")
    print(f"  R₀ = β/γ = {posterior['R0_mean']:.2f}")
    print(f"  Infectious period = {1/posterior['gamma_mean']:.1f} days")
    print(f"  Observation noise: {posterior['obs_noise_mean']:.1f}")
    
    # Plot results
    plot_fullrank_posteriors(times, cumulative_cases, posterior, region_name, total_pop)
    
    return posterior, elbo_history

def plot_fullrank_posteriors(times, cumulative_cases, posterior, region_name, total_pop):
    """Plot full-rank posterior results with separate S and I plots"""
    
    S_mean = posterior['S_mean']
    S_std = posterior['S_std']
    I_mean = posterior['I_mean']
    I_std = posterior['I_std']
    S_samples = posterior['S_samples']
    I_samples = posterior['I_samples']
    
    # Create figure with separate S and I plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'Full-Rank Ebola SIR Posterior - {region_name}', fontsize=16)
    
    # Plot 1: S(t) Posterior (high scale)
    ax1.plot(times, S_mean, 'g-', linewidth=3, label='Posterior Mean S')
    ax1.fill_between(times, 
                     S_mean - 2*S_std,
                     S_mean + 2*S_std, 
                     color='green', alpha=0.2, label='S ±2 std')
    
    # Plot sample trajectories
    for i in range(min(10, len(S_samples))):
        ax1.plot(times, S_samples[i], 'g-', alpha=0.2, linewidth=1)
    
    # Add observations (N-S)
    N_minus_S_obs = total_pop - cumulative_cases
    ax1.plot(times, N_minus_S_obs, 'kx', markersize=6, label='Obs (N-S)', markeredgewidth=2)
    
    ax1.axhline(y=total_pop, color='k', linestyle='--', alpha=0.5, label=f'Total Pop ({total_pop/1e6:.1f}M)')
    ax1.set_xlabel('Time (days)')
    ax1.set_ylabel('Susceptible Population')
    ax1.set_title('S(t) Posterior')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Format y-axis for S (millions)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
    
    # Plot 2: I(t) Posterior (low scale)
    ax2.plot(times, I_mean, 'b-', linewidth=3, label='Posterior Mean I')
    ax2.fill_between(times, 
                     I_mean - 2*I_std,
                     I_mean + 2*I_std, 
                     color='blue', alpha=0.2, label='I ±2 std')
    
    # Plot sample trajectories
    for i in range(min(10, len(I_samples))):
        ax2.plot(times, I_samples[i], 'b-', alpha=0.2, linewidth=1)
    
    # Add estimated I from observations (simple heuristic)
    infectious_period = 7
    I_estimated = np.array([
        np.sum(cumulative_cases[max(0, j-infectious_period+1):j+1] - 
               (max(0, j-infectious_period+1) > 0) * cumulative_cases[max(0, j-infectious_period+1)-1])
        for j in range(len(cumulative_cases))
    ])
    ax2.plot(times, I_estimated, 'rx', markersize=6, label='Est I (obs)', markeredgewidth=2)
    
    ax2.set_xlabel('Time (days)')
    ax2.set_ylabel('Infectious Population')
    ax2.set_title('I(t) Posterior')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'fullrank_ebola_posterior_{region_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create additional comparison plot
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(16, 6))
    fig2.suptitle(f'Full-Rank Ebola SIR Comparison - {region_name}', fontsize=16)
    
    # Plot 3: S vs I trajectory
    ax3.plot(S_mean, I_mean, 'b-', linewidth=2, label='Posterior mean')
    ax3.fill_between(S_mean, 
                     I_mean - 2*I_std,
                     I_mean + 2*I_std, 
                     color='blue', alpha=0.2, label='±2 std')
    ax3.set_xlabel('S(t)')
    ax3.set_ylabel('I(t)')
    ax3.set_title('S vs I Trajectory')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Parameters
    ax4.bar(['β', 'γ', 'R₀'], 
            [posterior['beta_mean'], posterior['gamma_mean'], posterior['R0_mean']],
            color=['red', 'blue', 'green'], alpha=0.7)
    ax4.set_ylabel('Value')
    ax4.set_title('Posterior Parameter Means')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'fullrank_ebola_comparison_{region_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Run full-rank inference for all regions"""
    
    print("Full-Rank Ebola SIR Posterior Inference")
    print("=" * 60)
    print("Professor's approach: cumulative_cases ≈ (N-S)")
    print("Goal: Learn S(t) and I(t) posteriors with full-rank covariance")
    print("=" * 60)
    
    # Load data
    processed_data = load_ebola_data()
    
    # Results storage
    all_results = {}
    
    # Run inference for each region
    for region, region_data in processed_data.items():
        region_name = region_data['name']
        
        try:
            posterior, elbo_history = run_fullrank_inference(region_data, region_name)
            all_results[region] = posterior
            
        except Exception as e:
            print(f"Error processing {region_name}: {e}")
            continue
    
    # Summary comparison
    print(f"\n{'='*60}")
    print("FULL-RANK EBOLA POSTERIOR INFERENCE - REGIONAL COMPARISON")
    print(f"{'='*60}")
    
    for region, posterior in all_results.items():
        print(f"\n{region}:")
        print(f"  β (transmission): {posterior['beta_mean']:.4f} ± {posterior['beta_std']:.4f}")
        print(f"  γ (recovery): {posterior['gamma_mean']:.4f} ± {posterior['gamma_std']:.4f}")
        print(f"  R₀ = β/γ = {posterior['R0_mean']:.2f}")
        print(f"  Infectious period = {1/posterior['gamma_mean']:.1f} days")
        print(f"  Peak I(t): {np.max(posterior['I_mean']):.0f}")
        print(f"  Final S(t): {posterior['S_mean'][-1]:,.0f}")
    
    print(f"\n{'='*60}")
    print("FULL-RANK POSTERIOR INFERENCE COMPLETE!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 