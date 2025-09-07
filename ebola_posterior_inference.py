import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from torch.optim import Adam
from torch.distributions import Normal

def load_ebola_data():
    """Load Ebola data"""
    data_path = os.path.join(os.path.dirname(__file__), 'pytorch_sbm_sde_vi', 'data', 'sir', 'ebola.csv')
    data = pd.read_csv(data_path)
    
    # Population estimates (2014)
    population_estimates = {
        'guinea': 12000000,      # ~12M
        'liberia': 4500000,      # ~4.5M  
        'sierraleone': 7000000   # ~7M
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

class EbolaPosteriorInference:
    """Variational inference for Ebola SIR dynamics"""
    
    def __init__(self, times, cumulative_cases, total_pop, device='cpu'):
        self.times = torch.tensor(times, dtype=torch.float32, device=device)
        self.cumulative_cases = torch.tensor(cumulative_cases, dtype=torch.float32, device=device)
        self.total_pop = total_pop
        self.device = device
        self.T = len(times)
        
        # Initialize variational parameters for SIR parameters
        self.beta_mu = torch.nn.Parameter(torch.tensor(0.3, device=device))
        self.beta_logstd = torch.nn.Parameter(torch.tensor(np.log(0.1), device=device))
        self.gamma_mu = torch.nn.Parameter(torch.tensor(0.14, device=device))
        self.gamma_logstd = torch.nn.Parameter(torch.tensor(np.log(0.05), device=device))
        
        # Initialize variational parameters for S and I trajectories
        # S trajectory (high scale)
        self.S_mu = torch.nn.Parameter(torch.tensor(total_pop * 0.999, device=device).repeat(self.T))
        self.S_logstd = torch.nn.Parameter(torch.tensor(np.log(1000.0), device=device).repeat(self.T))
        
        # I trajectory (low scale)
        self.I_mu = torch.nn.Parameter(torch.tensor(100.0, device=device).repeat(self.T))
        self.I_logstd = torch.nn.Parameter(torch.tensor(np.log(50.0), device=device).repeat(self.T))
        
        # Observation noise
        self.log_obs_noise = torch.nn.Parameter(torch.tensor(np.log(100.0), device=device))
    
    def sample_parameters(self, n_samples=10):
        """Sample SIR parameters from variational distribution"""
        beta_dist = Normal(self.beta_mu, torch.exp(self.beta_logstd))
        gamma_dist = Normal(self.gamma_mu, torch.exp(self.gamma_logstd))
        
        beta_samples = beta_dist.sample((n_samples,))
        gamma_samples = gamma_dist.sample((n_samples,))
        
        return beta_samples, gamma_samples
    
    def sample_trajectories(self, n_samples=10):
        """Sample S and I trajectories from variational distribution"""
        S_dist = Normal(self.S_mu, torch.exp(self.S_logstd))
        I_dist = Normal(self.I_mu, torch.exp(self.I_logstd))
        
        S_samples = S_dist.sample((n_samples,))
        I_samples = I_dist.sample((n_samples,))
        
        return S_samples, I_samples
    
    def forward_sir(self, S0, I0, beta, gamma):
        """Forward SIR dynamics"""
        dt = 1.0
        S = torch.zeros(self.T, device=self.device)
        I = torch.zeros(self.T, device=self.device)
        R = torch.zeros(self.T, device=self.device)
        
        S[0] = S0
        I[0] = I0
        R[0] = self.total_pop - S0 - I0
        
        for t in range(1, self.T):
            # SIR dynamics
            dS = -beta * S[t-1] * I[t-1] / self.total_pop
            dI = beta * S[t-1] * I[t-1] / self.total_pop - gamma * I[t-1]
            dR = gamma * I[t-1]
            
            S_new = S[t-1] + dS * dt
            I_new = I[t-1] + dI * dt
            R_new = R[t-1] + dR * dt
            
            # Ensure non-negative and conservation
            S[t] = torch.clamp(S_new, min=0.0)
            I[t] = torch.clamp(I_new, min=0.0)
            R[t] = torch.clamp(self.total_pop - S[t] - I[t], min=0.0)
        
        return S, I, R
    
    def elbo(self, n_samples=20):
        """Compute ELBO"""
        # Sample parameters and trajectories
        beta_samples, gamma_samples = self.sample_parameters(n_samples)
        S_samples, I_samples = self.sample_trajectories(n_samples)
        
        # Compute likelihood: cumulative_cases ~ Normal(N-S, σ²)
        obs_noise = torch.exp(self.log_obs_noise)
        N_minus_S = self.total_pop - S_samples
        log_likelihood = -0.5 * torch.sum((self.cumulative_cases.unsqueeze(0) - N_minus_S)**2 / obs_noise**2)
        
        # Compute priors
        log_prior_beta = -0.5 * torch.sum((beta_samples - 0.3)**2 / 0.1**2)
        log_prior_gamma = -0.5 * torch.sum((gamma_samples - 0.14)**2 / 0.05**2)
        
        # Compute entropy
        S_std = torch.exp(self.S_logstd)
        I_std = torch.exp(self.I_logstd)
        beta_std = torch.exp(self.beta_logstd)
        gamma_std = torch.exp(self.gamma_logstd)
        
        entropy = torch.sum(torch.log(S_std) + torch.log(I_std) + torch.log(beta_std) + torch.log(gamma_std))
        
        elbo = log_likelihood + log_prior_beta + log_prior_gamma + entropy
        return elbo / n_samples
    
    def parameters(self):
        """Return model parameters"""
        return [self.beta_mu, self.beta_logstd, self.gamma_mu, self.gamma_logstd,
                self.S_mu, self.S_logstd, self.I_mu, self.I_logstd, self.log_obs_noise]
    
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
            S_samples, I_samples = self.sample_trajectories(n_samples)
            beta_samples, gamma_samples = self.sample_parameters(n_samples)
            
            # Compute posterior means and stds
            S_mean = torch.mean(S_samples, dim=0)
            S_std = torch.std(S_samples, dim=0)
            I_mean = torch.mean(I_samples, dim=0)
            I_std = torch.std(I_samples, dim=0)
            
            beta_mean = torch.mean(beta_samples)
            beta_std = torch.std(beta_samples)
            gamma_mean = torch.mean(gamma_samples)
            gamma_std = torch.std(gamma_samples)
            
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
                'R0_mean': (beta_mean / gamma_mean).item()
            }

def run_ebola_posterior_inference(region_data, region_name):
    """Run posterior inference for a region"""
    
    print(f"\n{'='*60}")
    print(f"Ebola Posterior Inference - {region_name}")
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
    model = EbolaPosteriorInference(times, cumulative_cases, total_pop)
    
    print(f"\nTraining variational inference...")
    elbo_history = model.train(n_epochs=300, lr=0.01)
    
    # Get posterior
    posterior = model.get_posterior()
    
    print(f"\nPosterior Estimates:")
    print(f"  β (transmission): {posterior['beta_mean']:.4f} ± {posterior['beta_std']:.4f}")
    print(f"  γ (recovery): {posterior['gamma_mean']:.4f} ± {posterior['gamma_std']:.4f}")
    print(f"  R₀ = β/γ = {posterior['R0_mean']:.2f}")
    print(f"  Infectious period = {1/posterior['gamma_mean']:.1f} days")
    
    # Plot results
    plot_ebola_posteriors(times, cumulative_cases, posterior, region_name, total_pop)
    
    return posterior, elbo_history

def plot_ebola_posteriors(times, cumulative_cases, posterior, region_name, total_pop):
    """Plot Ebola posterior results with separate S and I plots"""
    
    S_mean = posterior['S_mean']
    S_std = posterior['S_std']
    I_mean = posterior['I_mean']
    I_std = posterior['I_std']
    S_samples = posterior['S_samples']
    I_samples = posterior['I_samples']
    
    # Create figure with separate S and I plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'Ebola SIR Posterior Inference - {region_name}', fontsize=16)
    
    # Plot 1: S(t) Posterior (high scale)
    ax1.plot(times, S_mean, 'g-', linewidth=3, label='Posterior Mean S')
    ax1.fill_between(times, 
                     S_mean - 2*S_std,
                     S_mean + 2*S_std, 
                     color='green', alpha=0.2, label='S ±2 std')
    
    # Plot a few sample trajectories
    for i in range(min(5, len(S_samples))):
        ax1.plot(times, S_samples[i], 'g-', alpha=0.3, linewidth=1)
    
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
    
    # Plot a few sample trajectories
    for i in range(min(5, len(I_samples))):
        ax2.plot(times, I_samples[i], 'b-', alpha=0.3, linewidth=1)
    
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
    plt.savefig(f'ebola_posterior_{region_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create additional comparison plot
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(16, 6))
    fig2.suptitle(f'Ebola SIR Posterior Comparison - {region_name}', fontsize=16)
    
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
    plt.savefig(f'ebola_posterior_comparison_{region_name.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Run posterior inference for all regions"""
    
    print("Ebola SIR Posterior Inference")
    print("=" * 60)
    print("Professor's approach: cumulative_cases ≈ (N-S)")
    print("Goal: Learn S(t) and I(t) posteriors with uncertainty")
    print("=" * 60)
    
    # Load data
    processed_data = load_ebola_data()
    
    # Results storage
    all_results = {}
    
    # Run inference for each region
    for region, region_data in processed_data.items():
        region_name = region_data['name']
        
        try:
            posterior, elbo_history = run_ebola_posterior_inference(region_data, region_name)
            all_results[region] = posterior
            
        except Exception as e:
            print(f"Error processing {region_name}: {e}")
            continue
    
    # Summary comparison
    print(f"\n{'='*60}")
    print("EBOLA POSTERIOR INFERENCE - REGIONAL COMPARISON")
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
    print("POSTERIOR INFERENCE COMPLETE!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main() 