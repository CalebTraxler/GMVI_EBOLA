import torch
from torch import distributions as D
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# Import existing SIR model and GMVI infrastructure
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from sir import SIR
from sir_dynamics import load_and_correct_sir_data

class SIR_GMVI:
    """Gauss Markov Variational Inference for SIR - Adapted from LV GMVI"""
    
    def __init__(self, sir_model, times, obs_times, observations, fixed_theta, device='cpu'):
        self.sir_model = sir_model
        self.times = times.float()  # Ensure float32
        self.obs_times = obs_times.float()  # Ensure float32
        self.observations = observations.float()  # Ensure float32
        self.fixed_theta = fixed_theta.float()  # Ensure float32
        self.device = device
        
        self.T = len(times)
        self.state_dim = 2  # S, I
        self.n_obs = len(observations)
        
        # Map observation times to indices
        self.obs_indices = torch.tensor([torch.argmin(torch.abs(times - t)) for t in obs_times], dtype=torch.long)
        
        print(f" SIR GMVI Setup:")
        print(f"  T = {self.T} time points")
        print(f"  {self.n_obs} observations at indices {self.obs_indices.tolist()}")
        print(f"  Fixed θ: β={torch.exp(fixed_theta[0]):.3f}, γ={torch.exp(fixed_theta[1]):.3f}")
        print(f"  Data dtypes: times={self.times.dtype}, obs={self.observations.dtype}, theta={self.fixed_theta.dtype}")
        
    def initialize_variational_params(self, initial_trajectory=None):
        """Initialize variational distribution q(z) = N(μ, Σ)"""
        
        print("\n Initializing variational parameters...")
        
        if initial_trajectory is None:
            # Linear interpolation between observations - ensure float32
            mu_init = torch.zeros(self.T, self.state_dim, dtype=torch.float32)
            
            # Set values at observation points
            mu_init[self.obs_indices] = self.observations.float()
            
            # Linear interpolation for missing points
            for i in range(len(self.obs_indices) - 1):
                start_idx = self.obs_indices[i]
                end_idx = self.obs_indices[i + 1]
                start_val = self.observations[i].float()
                end_val = self.observations[i + 1].float()
                
                # Interpolate
                for j in range(start_idx + 1, end_idx):
                    alpha = (j - start_idx) / (end_idx - start_idx)
                    mu_init[j] = (1 - alpha) * start_val + alpha * end_val
            
            # Extrapolate edges
            if self.obs_indices[0] > 0:
                mu_init[:self.obs_indices[0]] = self.observations[0].float()
            if self.obs_indices[-1] < self.T - 1:
                mu_init[self.obs_indices[-1]:] = self.observations[-1].float()
        else:
            mu_init = initial_trajectory.clone().float()
        
        # Variational parameters - ensure float32
        self.mu = torch.nn.Parameter(mu_init.clone())
        
        # Higher initial variance for epidemic uncertainty
        base_var = 100.0  # Higher than LV due to epidemic scale
        log_var_init = torch.log(torch.ones(self.T, self.state_dim, dtype=torch.float32) * base_var)
        
        # Higher uncertainty between observations
        for i in range(len(self.obs_indices) - 1):
            start_idx = self.obs_indices[i]
            end_idx = self.obs_indices[i + 1]
            mid_idx = (start_idx + end_idx) // 2
            
            # Increase variance between observations
            log_var_init[start_idx+1:end_idx, :] += torch.log(torch.tensor(2.0, dtype=torch.float32))
            log_var_init[mid_idx-1:mid_idx+2, :] += torch.log(torch.tensor(1.5, dtype=torch.float32))
        
        self.log_var = torch.nn.Parameter(log_var_init)
        
        print(f" Initialized μ shape: {self.mu.shape}, dtype: {self.mu.dtype}")
        print(f" Initial variance range: {torch.exp(log_var_init).min():.1f} to {torch.exp(log_var_init).max():.1f}")
    
    def sample_q(self, n_samples=1):
        """Sample from variational distribution q(z)"""
        std = torch.exp(0.5 * self.log_var)
        eps = torch.randn(n_samples, self.T, self.state_dim, dtype=torch.float32)
        return self.mu.unsqueeze(0) + std.unsqueeze(0) * eps
    
    def log_likelihood(self, z_samples):
        """Compute log p(y|z,θ) - observation likelihood"""
        
        # Extract trajectory values at observation times
        z_obs = z_samples[:, self.obs_indices, :]  # (n_samples, n_obs, 2)
        
        # Observation noise from θ₃ (if available) or fixed value
        obs_noise_std = torch.exp(self.fixed_theta[2]) if len(self.fixed_theta) > 2 else torch.tensor(15.0, dtype=torch.float32)
        
        # Likelihood: y ~ N(z_obs, obs_noise_std²)
        log_lik = D.Normal(z_obs, obs_noise_std).log_prob(self.observations.unsqueeze(0))
        return log_lik.sum(dim=[1, 2])
    
    def log_prior(self, z_samples):
        """Compute log p(z|θ) - SIR dynamics prior using proper alpha and beta functions"""
        
        log_prior_val = torch.zeros(z_samples.shape[0], dtype=torch.float32)
        dt = 0.5  # Half-day time steps for extended timeline
        
        for t in range(self.T - 1):
            z_t = z_samples[:, t:t+1, :]  # (n_samples, 1, 2)
            z_next = z_samples[:, t+1, :]  # (n_samples, 2)
            
            # Compute drift using SDE alpha function
            theta_batch = self.fixed_theta.unsqueeze(0).expand(z_samples.shape[0], -1)
            drift = self.sir_model.alpha(z_t, theta_batch)[:, 0, :]  # (n_samples, 2)
            
            # Expected next state
            z_expected = z_samples[:, t, :] + drift * dt
            
            # Compute diffusion using SDE beta function
            beta_matrix = self.sir_model.beta(z_t, theta_batch)[:, 0, :, :]  # (n_samples, 2, 2)
            covariance = beta_matrix * dt
            
            # Use multivariate normal for proper SDE prior
            try:
                # Try to use multivariate normal if covariance is well-conditioned
                mvn = D.MultivariateNormal(z_expected, covariance)
                log_prior_val += mvn.log_prob(z_next)
            except:
                # Fallback to diagonal approximation if covariance is singular
                diag_var = torch.diagonal(covariance, dim1=-2, dim2=-1)  # (n_samples, 2)
                diag_var = torch.clamp(diag_var, min=1e-6)  # Ensure positive variance
                log_prior_val += D.Normal(z_expected, diag_var.sqrt()).log_prob(z_next).sum(dim=1)
        
        return log_prior_val
    
    def elbo(self, n_samples=15):
        """Compute Evidence Lower BOund"""
        
        # Sample from variational distribution
        z_samples = self.sample_q(n_samples)
        
        # Clamp samples to valid SIR ranges
        z_samples = torch.clamp(z_samples, min=1.0, max=800.0)
        
        # Likelihood term: E_q[log p(y|z,θ)]
        log_lik = self.log_likelihood(z_samples)
        
        # Prior term: E_q[log p(z|θ)]  
        log_prior_val = self.log_prior(z_samples)
        
        # Entropy term: H[q(z)] (for diagonal covariance)
        pi_e = torch.tensor(2.0 * torch.pi * torch.e, dtype=torch.float32)
        entropy = 0.5 * self.log_var.sum() + 0.5 * self.T * self.state_dim * torch.log(pi_e)
        
        # ELBO optimized for epidemic data
        elbo_val = log_lik.mean() + log_prior_val.mean() + entropy
        
        # Light variance regularization
        min_log_var = torch.log(torch.tensor(0.5, dtype=torch.float32))
        var_penalty = torch.relu(min_log_var - self.log_var).sum() * 0.005
        elbo_val = elbo_val - var_penalty
        
        return elbo_val, log_lik.mean(), log_prior_val.mean(), entropy
    
    def train(self, n_epochs=400, lr=0.01, n_samples=15):
        """Train GMVI using gradient ascent on ELBO"""
        
        print(f"\n Training SIR GMVI...")
        print(f"  Epochs: {n_epochs}")
        print(f"  Learning rate: {lr}")
        print(f"  Samples per iteration: {n_samples}")
        
        optimizer = torch.optim.Adam([self.mu, self.log_var], lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.8)
        
        elbo_history = []
        var_history = []
        
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            
            elbo_val, log_lik, log_prior_val, entropy = self.elbo(n_samples)
            loss = -elbo_val
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.mu, self.log_var], max_norm=10.0)
            optimizer.step()
            scheduler.step()
            
            # Clamp values for SIR validity
            with torch.no_grad():
                self.mu.data = torch.clamp(self.mu.data, 1.0, 800.0)
                self.log_var.data = torch.clamp(self.log_var.data, -2, 8)
            
            elbo_history.append(elbo_val.item())
            var_history.append(torch.exp(self.log_var).mean().item())
            
            if (epoch + 1) % 100 == 0:
                current_std = torch.exp(0.5 * self.log_var).mean().item()
                print(f"  Epoch {epoch+1}: ELBO = {elbo_val.item():.2f} "
                      f"(lik: {log_lik.item():.2f}, prior: {log_prior_val.item():.2f}, ent: {entropy.item():.2f}) "
                      f"Avg σ: {current_std:.1f}")
        
        print("✓ Training completed!")
        
        # Final uncertainty statistics
        final_std = torch.exp(0.5 * self.log_var)
        print(f" Final uncertainty stats:")
        print(f"  Mean σ: {final_std.mean():.2f}")
        print(f"  Max σ: {final_std.max():.2f}")
        print(f"  Min σ: {final_std.min():.2f}")
        print(f"  σ at observations: {final_std[self.obs_indices].mean():.2f}")
        
        return elbo_history, var_history
    
    def get_posterior(self):
        """Get posterior mean and uncertainty"""
        with torch.no_grad():
            mu_post = self.mu.clone()
            std_post = torch.exp(0.5 * self.log_var)
        return mu_post, std_post

def run_sir_gmvi():
    """Run GMVI on boarding school SIR data"""
    
    print(" SIR GMVI - Boarding School Flu 1978")
    print("=" * 55)
    
    # Load corrected SIR data
    days, sir_data, S, I, R, original_data = load_and_correct_sir_data()
    
    # Ensure all data is float32
    days = days.float()
    sir_data = sir_data.float()
    S = S.float()
    I = I.float()
    R = R.float()
    
    # Create extended time series for better interpolation
    extended_days = torch.arange(1.0, 15.0, 0.5, dtype=torch.float32)  # Every 12 hours for smoother interpolation
    
    # Create SIR model with estimated parameters
    T_extended = len(extended_days)
    sir_model = SIR(T=T_extended, dt=0.5, min_val=1.0)
    
    # Use estimated parameters from corrected data (convert to log scale)
    beta_est = 0.3
    gamma_est = 0.200
    obs_noise_est = 15.0
    
    fixed_theta = torch.tensor([
        torch.log(torch.tensor(beta_est)),
        torch.log(torch.tensor(gamma_est)),
        torch.log(torch.tensor(obs_noise_est))
    ], dtype=torch.float32)
    
    print(f"\n SIR Parameters (log scale):")
    print(f"  log(β): {fixed_theta[0]:.3f} → β = {torch.exp(fixed_theta[0]):.3f}")
    print(f"  log(γ): {fixed_theta[1]:.3f} → γ = {torch.exp(fixed_theta[1]):.3f}")
    print(f"  R₀ = β/γ = {torch.exp(fixed_theta[0])/torch.exp(fixed_theta[1]):.2f}")
    
    # Use original daily observations
    obs_days = days
    observations = sir_data
    
    print(f"\n GMVI Problem Setup:")
    print(f"  Extended timeline: {len(extended_days)} time points (12h resolution)")
    print(f"  Observations: {len(obs_days)} daily measurements")
    print(f"  Observation indices in extended timeline: every ~2 points")
    
    # Run GMVI
    gmvi = SIR_GMVI(sir_model, extended_days, obs_days, observations, fixed_theta)
    gmvi.initialize_variational_params()
    
    # Train
    elbo_history, var_history = gmvi.train(n_epochs=300, lr=0.015, n_samples=20)
    
    # Get results
    mu_post, std_post = gmvi.get_posterior()
    
    # Plot results
    plot_sir_gmvi_results(extended_days, obs_days, observations, mu_post, std_post, 
                         elbo_history, var_history, S, I, R, fixed_theta)
    
    return gmvi, mu_post, std_post

def plot_sir_gmvi_results(times, obs_days, observations, mu_post, std_post, 
                         elbo_history, var_history, true_S, true_I, true_R, theta):
    """Plot SIR GMVI results with enhanced uncertainty visualization"""
    
    # Convert tensors to numpy for plotting
    times_np = times.detach().numpy()
    obs_days_np = obs_days.detach().numpy()
    observations_np = observations.detach().numpy()
    mu_post_np = mu_post.detach().numpy()
    std_post_np = std_post.detach().numpy()
    true_S_np = true_S.detach().numpy()
    true_I_np = true_I.detach().numpy()
    true_R_np = true_R.detach().numpy()
    
    plt.figure(figsize=(18, 12))
    
    # Plot 1: Training progress
    plt.subplot(2, 4, 1)
    plt.plot(elbo_history, 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('ELBO')
    plt.title('SIR GMVI Training Progress')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Variance evolution
    plt.subplot(2, 4, 2)
    plt.plot(var_history, 'purple', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Mean Variance')
    plt.title('Variance During Training')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Posterior mean vs true
    plt.subplot(2, 4, 3)
    # Interpolate true values to extended timeline for comparison
    true_S_interp = np.interp(times_np, obs_days_np, true_S_np)
    true_I_interp = np.interp(times_np, obs_days_np, true_I_np)
    
    plt.plot(times_np, true_S_interp, 'b--', linewidth=2, label='True S', alpha=0.7)
    plt.plot(times_np, true_I_interp, 'r--', linewidth=2, label='True I', alpha=0.7)
    plt.plot(times_np, mu_post_np[:, 0], 'b-', linewidth=2, label='Estimated S')
    plt.plot(times_np, mu_post_np[:, 1], 'r-', linewidth=2, label='Estimated I')
    plt.plot(obs_days_np, observations_np[:, 0], 'bo', markersize=8, label='Obs S')
    plt.plot(obs_days_np, observations_np[:, 1], 'ro', markersize=8, label='Obs I')
    plt.xlabel('Day')
    plt.ylabel('Population')
    plt.title('SIR GMVI Posterior Mean')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Enhanced uncertainty bands
    plt.subplot(2, 4, 4)
    # Plot multiple confidence levels
    for confidence, alpha_val in [(1, 0.15), (1.5, 0.25), (2, 0.35)]:
        plt.fill_between(times_np, mu_post_np[:, 0] - confidence*std_post_np[:, 0], 
                        mu_post_np[:, 0] + confidence*std_post_np[:, 0],
                        alpha=alpha_val, color='blue')
        plt.fill_between(times_np, mu_post_np[:, 1] - confidence*std_post_np[:, 1], 
                        mu_post_np[:, 1] + confidence*std_post_np[:, 1],
                        alpha=alpha_val, color='red')
    
    plt.plot(times_np, mu_post_np[:, 0], 'b-', linewidth=2, label='Mean S')
    plt.plot(times_np, mu_post_np[:, 1], 'r-', linewidth=2, label='Mean I')
    plt.plot(times_np, true_S_interp, 'b:', linewidth=2, alpha=0.7, label='True S')
    plt.plot(times_np, true_I_interp, 'r:', linewidth=2, alpha=0.7, label='True I')
    plt.plot(obs_days_np, observations_np[:, 0], 'bo', markersize=8)
    plt.plot(obs_days_np, observations_np[:, 1], 'ro', markersize=8)
    plt.xlabel('Day')
    plt.ylabel('Population')
    plt.title('Multi-level Confidence Bands')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Uncertainty over time - enhanced
    plt.subplot(2, 4, 5)
    plt.plot(times_np, std_post_np[:, 0], 'b-', linewidth=3, label='S uncertainty')
    plt.plot(times_np, std_post_np[:, 1], 'r-', linewidth=3, label='I uncertainty')
    for obs_day in obs_days_np:
        plt.axvline(obs_day, color='gray', linestyle='--', alpha=0.5)
    
    # Add shaded regions between observations
    for i in range(len(obs_days_np) - 1):
        plt.axvspan(obs_days_np[i], obs_days_np[i+1], alpha=0.1, color='yellow', label='Between obs' if i == 0 else '')
    
    plt.xlabel('Day')
    plt.ylabel('Standard Deviation')
    plt.title('Posterior Uncertainty Pattern')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Phase space comparison
    plt.subplot(2, 4, 6)
    plt.plot(true_S_interp, true_I_interp, 'k--', linewidth=2, label='True trajectory', alpha=0.7)
    plt.plot(mu_post_np[:, 0], mu_post_np[:, 1], 'g-', linewidth=2, label='GMVI estimate')
    plt.plot(observations_np[:, 0], observations_np[:, 1], 'ko', markersize=8, label='Observations')
    
    # Add uncertainty ellipses at a few points
    for i in range(0, len(times_np), 6):
        center = [mu_post_np[i, 0], mu_post_np[i, 1]]
        std_x, std_y = std_post_np[i, 0], std_post_np[i, 1]
        
        # Create ellipse
        theta_ellipse = np.linspace(0, 2*np.pi, 50)
        ellipse_x = center[0] + std_x * np.cos(theta_ellipse)
        ellipse_y = center[1] + std_y * np.sin(theta_ellipse)
        plt.plot(ellipse_x, ellipse_y, 'g-', alpha=0.3, linewidth=1)
    
    plt.xlabel('Susceptible')
    plt.ylabel('Infectious')
    plt.title('SIR Phase Space with Uncertainty')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 7: Residuals
    plt.subplot(2, 4, 7)
    residual_S = np.abs(mu_post_np[:, 0] - true_S_interp)
    residual_I = np.abs(mu_post_np[:, 1] - true_I_interp)
    plt.plot(times_np, residual_S, 'b-', linewidth=2, label='S error')
    plt.plot(times_np, residual_I, 'r-', linewidth=2, label='I error')
    
    # Add uncertainty bands around zero
    plt.fill_between(times_np, -std_post_np[:, 0], std_post_np[:, 0], alpha=0.2, color='blue', label='S 1σ')
    plt.fill_between(times_np, -std_post_np[:, 1], std_post_np[:, 1], alpha=0.2, color='red', label='I 1σ')
    
    plt.xlabel('Day')
    plt.ylabel('Absolute Error')
    plt.title('Estimation Error vs Uncertainty')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 8: Uncertainty statistics
    plt.subplot(2, 4, 8)
    
    # Box plot of uncertainties
    obs_indices = [np.argmin(np.abs(times_np - obs_day)) for obs_day in obs_days_np]
    obs_std = std_post_np[obs_indices]
    non_obs_mask = np.ones(len(times_np), dtype=bool)
    non_obs_mask[obs_indices] = False
    non_obs_std = std_post_np[non_obs_mask]
    
    box_data = [obs_std[:, 0], non_obs_std[:, 0], 
                obs_std[:, 1], non_obs_std[:, 1]]
    box_labels = ['S\n(at obs)', 'S\n(between)', 'I\n(at obs)', 'I\n(between)']
    
    plt.boxplot(box_data, labels=box_labels)
    plt.ylabel('Standard Deviation')
    plt.title('Uncertainty Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Enhanced summary statistics
    print(f"\n Enhanced SIR GMVI Results Summary:")
    print(f"  Final ELBO: {elbo_history[-1]:.2f}")
    print(f"  Mean S error: {residual_S.mean():.2f}")
    print(f"  Mean I error: {residual_I.mean():.2f}")
    print(f"  Max uncertainty (S): {std_post_np[:, 0].max():.2f}")
    print(f"  Max uncertainty (I): {std_post_np[:, 1].max():.2f}")
    print(f"  Uncertainty at observations: {obs_std.mean():.2f}")
    print(f"  Uncertainty between observations: {non_obs_std.mean():.2f}")
    print(f"  Uncertainty ratio (between/at obs): {non_obs_std.mean()/obs_std.mean():.2f}")
    
    # Epidemic-specific metrics
    attack_rate_est = (800 - mu_post_np[:, 0]) / 800 * 100
    print(f"  Peak estimated I: {mu_post_np[:, 1].max():.0f}")
    print(f"  Final attack rate: {attack_rate_est[-1]:.1f}%")
    print(f"  R₀ = β/γ = {np.exp(theta[0].item())/np.exp(theta[1].item()):.2f}")

if __name__ == "__main__":
    gmvi, mu_post, std_post = run_sir_gmvi()
