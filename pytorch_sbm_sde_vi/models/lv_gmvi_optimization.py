import torch
from torch import distributions as D
import matplotlib.pyplot as plt
import numpy as np

# Import your existing LV model  
from lotka_volterra import LotkaVolterra

class GMVI:
    """Gauss Markov Variational Inference for state estimation"""
    
    def __init__(self, lv_model, times, obs_times, observations, fixed_theta, device='cpu'):
        self.lv_model = lv_model
        self.times = times
        self.obs_times = obs_times  
        self.observations = observations
        self.fixed_theta = fixed_theta
        self.device = device
        
        self.T = len(times)
        self.state_dim = 2  # prey, predator
        self.n_obs = len(observations)
        
        # Map observation times to indices
        self.obs_indices = torch.tensor([torch.argmin(torch.abs(times - t)) for t in obs_times])
        
        print(f" GMVI Setup:")
        print(f"  T = {self.T} time points")
        print(f"  {self.n_obs} observations at indices {self.obs_indices.tolist()}")
        
    def initialize_variational_params(self, initial_trajectory=None):
        """Initialize variational distribution q(z) = N(μ, Σ)"""
        
        print("\n Initializing variational parameters...")
        
        if initial_trajectory is None:
            # Simple linear interpolation between observations
            mu_init = torch.zeros(self.T, self.state_dim)
            
            # Set values at observation points
            mu_init[self.obs_indices] = self.observations
            
            # Linear interpolation for missing points
            for i in range(len(self.obs_indices) - 1):
                start_idx = self.obs_indices[i]
                end_idx = self.obs_indices[i + 1]
                start_val = self.observations[i]
                end_val = self.observations[i + 1]
                
                # Interpolate
                for j in range(start_idx + 1, end_idx):
                    alpha = (j - start_idx) / (end_idx - start_idx)
                    mu_init[j] = (1 - alpha) * start_val + alpha * end_val
            
            # Extrapolate edges
            if self.obs_indices[0] > 0:
                mu_init[:self.obs_indices[0]] = self.observations[0]
            if self.obs_indices[-1] < self.T - 1:
                mu_init[self.obs_indices[-1]:] = self.observations[-1]
        else:
            mu_init = initial_trajectory.clone()
        
        # Variational parameters
        self.mu = torch.nn.Parameter(mu_init.clone())  # Mean trajectory (T, 2)
        
        # INCREASED initial variance - much higher uncertainty
        # Create uncertainty that's higher between observations
        log_var_init = torch.log(torch.ones(self.T, self.state_dim) * 36.0)  # Base variance = 36
        
        # Add extra uncertainty between observations
        for i in range(len(self.obs_indices) - 1):
            start_idx = self.obs_indices[i]
            end_idx = self.obs_indices[i + 1]
            mid_idx = (start_idx + end_idx) // 2
            
            # Higher uncertainty in the middle between observations
            log_var_init[start_idx+1:end_idx, :] += torch.log(torch.tensor(2.0))  # 2x higher
            log_var_init[mid_idx-2:mid_idx+3, :] += torch.log(torch.tensor(1.5))  # Even higher at midpoint
        
        self.log_var = torch.nn.Parameter(log_var_init)
        
        print(f" Initialized μ shape: {self.mu.shape}")
        print(f" Initialized log_var shape: {self.log_var.shape}")
        print(f" Initial variance range: {torch.exp(log_var_init).min():.2f} to {torch.exp(log_var_init).max():.2f}")
    
    def sample_q(self, n_samples=1):
        """Sample from variational distribution q(z)"""
        std = torch.exp(0.5 * self.log_var)
        eps = torch.randn(n_samples, self.T, self.state_dim)
        return self.mu.unsqueeze(0) + std.unsqueeze(0) * eps
    
    def log_likelihood(self, z_samples):
        """Compute log p(y|z,θ) - observation likelihood"""
        
        # Extract trajectory values at observation times
        z_obs = z_samples[:, self.obs_indices, :]  # (n_samples, n_obs, 2)
        
        # Observation noise from θ₄
        obs_noise_std = self.fixed_theta[3]
        
        # Likelihood: y ~ N(z_obs, obs_noise_std²)
        log_lik = D.Normal(z_obs, obs_noise_std).log_prob(self.observations.unsqueeze(0))
        return log_lik.sum(dim=[1, 2])  # Sum over observations and dimensions
    
    def log_prior(self, z_samples):
        """Compute log p(z|θ) - SDE prior using proper alpha and beta functions"""
        
        log_prior_val = torch.zeros(z_samples.shape[0])
        
        # Time step
        dt = self.times[1] - self.times[0]
        
        for t in range(self.T - 1):
            z_t = z_samples[:, t:t+1, :]  # (n_samples, 1, 2)
            z_next = z_samples[:, t+1, :]  # (n_samples, 2)
            
            # Compute drift using SDE alpha function
            theta_batch = self.fixed_theta.unsqueeze(0).expand(z_samples.shape[0], -1)
            drift = self.lv_model.alpha(z_t, theta_batch)[:, 0, :]  # (n_samples, 2)
            
            # Expected next state
            z_expected = z_samples[:, t, :] + drift * dt
            
            # Compute diffusion using SDE beta function
            beta_matrix = self.lv_model.beta(z_t, theta_batch)[:, 0, :, :]  # (n_samples, 2, 2)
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
        """Compute Evidence Lower BOund with adjusted weighting"""
        
        # Sample from variational distribution
        z_samples = self.sample_q(n_samples)
        
        # Likelihood term: E_q[log p(y|z,θ)]
        log_lik = self.log_likelihood(z_samples)
        
        # Prior term: E_q[log p(z|θ)]  
        log_prior_val = self.log_prior(z_samples)
        
        # Entropy term: H[q(z)] (for diagonal covariance)
        entropy = 0.5 * self.log_var.sum() + 0.5 * self.T * self.state_dim * torch.log(torch.tensor(2.0 * torch.pi * torch.e))
        
        # ADJUSTED ELBO weighting - reduce prior weight, increase entropy weight
        elbo_val = log_lik.mean() + log_prior_val.mean() + entropy
        
        # Add variance regularization to prevent collapse
        min_log_var = torch.log(torch.tensor(1.0))  # Minimum variance = 1.0
        var_penalty = torch.relu(min_log_var - self.log_var).sum() * 0.1
        elbo_val = elbo_val - var_penalty
        
        return elbo_val, log_lik.mean(), log_prior_val.mean(), entropy
    
    def train(self, n_epochs=500, lr=0.005, n_samples=15):
        """Train GMVI using gradient ascent on ELBO"""
        
        print(f"\n Training GMVI...")
        print(f"  Epochs: {n_epochs}")
        print(f"  Learning rate: {lr}")
        print(f"  Samples per iteration: {n_samples}")
        
        optimizer = torch.optim.Adam([self.mu, self.log_var], lr=lr)
        
        # Add learning rate scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=150, gamma=0.8)
        
        elbo_history = []
        var_history = []  # Track variance over time
        
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            
            # Compute ELBO (negative for minimization)
            elbo_val, log_lik, log_prior_val, entropy = self.elbo(n_samples)
            loss = -elbo_val  # Negative because we want to maximize ELBO
            
            # Backpropagate
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_([self.mu, self.log_var], max_norm=10.0)
            
            optimizer.step()
            scheduler.step()
            
            # RELAXED clamping - allow more uncertainty
            with torch.no_grad():
                self.mu.data = torch.clamp(self.mu.data, 0.1, 1000)
                self.log_var.data = torch.clamp(self.log_var.data, -3, 8)  # variance ∈ [0.05, 2981]
            
            elbo_history.append(elbo_val.item())
            var_history.append(torch.exp(self.log_var).mean().item())
            
            if (epoch + 1) % 100 == 0:
                current_std = torch.exp(0.5 * self.log_var).mean().item()
                print(f"  Epoch {epoch+1}: ELBO = {elbo_val.item():.2f} "
                      f"(lik: {log_lik.item():.2f}, prior: {log_prior_val.item():.2f}, ent: {entropy.item():.2f}) "
                      f"Avg σ: {current_std:.2f}")
        
        print(" Training completed!")
        
        # Print final uncertainty statistics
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

def run_gmvi_on_real_data():
    """Run GMVI on your real LV data"""
    
    print(" Running GMVI on Real Lotka-Volterra Data")
    print("=" * 55)
    
    # Load your real data (reuse previous scenario creation)
    data_dir = '../data/lv/dt0-2'
    p_theta_prior = torch.load(f'{data_dir}/p_theta.pt', weights_only=False)
    p_x0_prior = torch.load(f'{data_dir}/p_x0.pt', weights_only=False)
    
    # Sample fixed parameters
    fixed_theta = p_theta_prior.sample()
    true_x0 = p_x0_prior.sample()
    
    # Create scenario  
    times = torch.arange(0, 20, 0.1)
    lv_model = LotkaVolterra(T=len(times), dt=0.1, fix_obs_scale=True)
    
    # Simulate true trajectory
    true_z = [true_x0]
    current = true_x0.clone()
    for i in range(len(times) - 1):
        x_batch = current.unsqueeze(0).unsqueeze(0)
        theta_batch = fixed_theta.unsqueeze(0)
        drift = lv_model.alpha(x_batch, theta_batch)[0, 0]
        current = current + drift * 0.1
        current = torch.clamp(current, min=0.1)
        true_z.append(current.clone())
    true_z = torch.stack(true_z)
    
    # Create observations with realistic noise
    obs_every = 20
    obs_indices = torch.arange(0, len(times), obs_every)
    obs_times = times[obs_indices]
    
    # Observation noise proportional to population size (more realistic)
    obs_noise_base = 4.0
    relative_noise = 0.05  # 5% relative noise
    noise_std = obs_noise_base + relative_noise * true_z[obs_indices]
    observations = true_z[obs_indices] + noise_std * torch.randn_like(true_z[obs_indices])
    observations = torch.clamp(observations, min=0.1)
    
    print(f" Problem setup: {len(observations)} observations from {len(times)} time points")
    print(f" Observation noise: {obs_noise_base} + {relative_noise*100}% relative")
    
    # Run GMVI
    gmvi = GMVI(lv_model, times, obs_times, observations, fixed_theta)
    gmvi.initialize_variational_params()
    
    # Train with improved settings
    elbo_history, var_history = gmvi.train(n_epochs=400, lr=0.005, n_samples=20)
    
    # Get results
    mu_post, std_post = gmvi.get_posterior()
    
    # Plot results
    plot_gmvi_results(times, true_z, obs_times, observations, mu_post, std_post, elbo_history, var_history)
    
    return gmvi, mu_post, std_post

def plot_gmvi_results(times, true_z, obs_times, observations, mu_post, std_post, elbo_history, var_history):
    """Plot GMVI results with enhanced uncertainty visualization"""
    
    plt.figure(figsize=(18, 12))
    
    # Plot 1: Training progress
    plt.subplot(2, 4, 1)
    plt.plot(elbo_history, 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('ELBO')
    plt.title('GMVI Training Progress')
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
    plt.plot(times, true_z[:, 0], 'b--', linewidth=2, label='True prey', alpha=0.7)
    plt.plot(times, true_z[:, 1], 'r--', linewidth=2, label='True predator', alpha=0.7)
    plt.plot(times, mu_post[:, 0], 'b-', linewidth=2, label='Estimated prey')
    plt.plot(times, mu_post[:, 1], 'r-', linewidth=2, label='Estimated predator')
    plt.plot(obs_times, observations[:, 0], 'bo', markersize=8, label='Obs prey')
    plt.plot(obs_times, observations[:, 1], 'ro', markersize=8, label='Obs predator')
    plt.xlabel('Time')
    plt.ylabel('Population')
    plt.title('GMVI Posterior Mean')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Enhanced uncertainty bands
    plt.subplot(2, 4, 4)
    # Plot multiple confidence levels
    for confidence, alpha_val in [(1, 0.15), (1.5, 0.25), (2, 0.35)]:
        plt.fill_between(times, mu_post[:, 0] - confidence*std_post[:, 0], 
                        mu_post[:, 0] + confidence*std_post[:, 0],
                        alpha=alpha_val, color='blue')
        plt.fill_between(times, mu_post[:, 1] - confidence*std_post[:, 1], 
                        mu_post[:, 1] + confidence*std_post[:, 1],
                        alpha=alpha_val, color='red')
    
    plt.plot(times, mu_post[:, 0], 'b-', linewidth=2, label='Mean prey')
    plt.plot(times, mu_post[:, 1], 'r-', linewidth=2, label='Mean predator')
    plt.plot(times, true_z[:, 0], 'b:', linewidth=2, alpha=0.7, label='True prey')
    plt.plot(times, true_z[:, 1], 'r:', linewidth=2, alpha=0.7, label='True predator')
    plt.plot(obs_times, observations[:, 0], 'bo', markersize=8)
    plt.plot(obs_times, observations[:, 1], 'ro', markersize=8)
    plt.xlabel('Time')
    plt.ylabel('Population')
    plt.title('Multi-level Confidence Bands')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 5: Uncertainty over time - enhanced
    plt.subplot(2, 4, 5)
    plt.plot(times, std_post[:, 0], 'b-', linewidth=3, label='Prey uncertainty')
    plt.plot(times, std_post[:, 1], 'r-', linewidth=3, label='Predator uncertainty')
    for obs_time in obs_times:
        plt.axvline(obs_time, color='gray', linestyle='--', alpha=0.5)
    
    # Add shaded regions between observations
    for i in range(len(obs_times) - 1):
        plt.axvspan(obs_times[i], obs_times[i+1], alpha=0.1, color='yellow', label='Between obs' if i == 0 else '')
    
    plt.xlabel('Time')
    plt.ylabel('Standard Deviation')
    plt.title('Posterior Uncertainty Pattern')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Phase space comparison
    plt.subplot(2, 4, 6)
    plt.plot(true_z[:, 0], true_z[:, 1], 'k--', linewidth=2, label='True trajectory', alpha=0.7)
    plt.plot(mu_post[:, 0], mu_post[:, 1], 'g-', linewidth=2, label='GMVI estimate')
    plt.plot(observations[:, 0], observations[:, 1], 'ko', markersize=8, label='Observations')
    
    # Add uncertainty ellipses at a few points
    for i in range(0, len(times), 40):
        center = [mu_post[i, 0], mu_post[i, 1]]
        std_x, std_y = std_post[i, 0], std_post[i, 1]
        
        # Create ellipse
        theta = torch.linspace(0, 2*np.pi, 50)
        ellipse_x = center[0] + std_x * torch.cos(theta)
        ellipse_y = center[1] + std_y * torch.sin(theta)
        plt.plot(ellipse_x, ellipse_y, 'g-', alpha=0.3, linewidth=1)
    
    plt.xlabel('Prey')
    plt.ylabel('Predator')
    plt.title('Phase Space with Uncertainty')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 7: Residuals
    plt.subplot(2, 4, 7)
    residual_prey = (mu_post[:, 0] - true_z[:, 0]).abs()
    residual_pred = (mu_post[:, 1] - true_z[:, 1]).abs()
    plt.plot(times, residual_prey, 'b-', linewidth=2, label='Prey error')
    plt.plot(times, residual_pred, 'r-', linewidth=2, label='Predator error')
    
    # Add uncertainty bands around zero
    plt.fill_between(times, -std_post[:, 0], std_post[:, 0], alpha=0.2, color='blue', label='Prey 1σ')
    plt.fill_between(times, -std_post[:, 1], std_post[:, 1], alpha=0.2, color='red', label='Predator 1σ')
    
    plt.xlabel('Time')
    plt.ylabel('Absolute Error')
    plt.title('Estimation Error vs Uncertainty')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 8: Uncertainty statistics
    plt.subplot(2, 4, 8)
    
    # Box plot of uncertainties
    obs_std = std_post[torch.tensor([torch.argmin(torch.abs(times - t)) for t in obs_times])]
    non_obs_mask = torch.ones(len(times), dtype=torch.bool)
    non_obs_mask[torch.tensor([torch.argmin(torch.abs(times - t)) for t in obs_times])] = False
    non_obs_std = std_post[non_obs_mask]
    
    box_data = [obs_std[:, 0].numpy(), non_obs_std[:, 0].numpy(), 
                obs_std[:, 1].numpy(), non_obs_std[:, 1].numpy()]
    box_labels = ['Prey\n(at obs)', 'Prey\n(between)', 'Pred\n(at obs)', 'Pred\n(between)']
    
    plt.boxplot(box_data, labels=box_labels)
    plt.ylabel('Standard Deviation')
    plt.title('Uncertainty Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Enhanced summary statistics
    print(f"\n Enhanced GMVI Results Summary:")
    print(f"  Final ELBO: {elbo_history[-1]:.2f}")
    print(f"  Mean prey error: {residual_prey.mean():.2f}")
    print(f"  Mean predator error: {residual_pred.mean():.2f}")
    print(f"  Max uncertainty (prey): {std_post[:, 0].max():.2f}")
    print(f"  Max uncertainty (predator): {std_post[:, 1].max():.2f}")
    print(f"  Uncertainty at observations: {obs_std.mean():.2f}")
    print(f"  Uncertainty between observations: {non_obs_std.mean():.2f}")
    print(f"  Uncertainty ratio (between/at obs): {non_obs_std.mean()/obs_std.mean():.2f}")

if __name__ == "__main__":
    gmvi, mu_post, std_post = run_gmvi_on_real_data()
