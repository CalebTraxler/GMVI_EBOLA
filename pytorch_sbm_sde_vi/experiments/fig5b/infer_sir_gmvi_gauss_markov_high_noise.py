import torch
import matplotlib.pyplot as plt
import os
import sys
import numpy as np

# Ensure import path includes project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from pytorch_sbm_sde_vi.models.sir_dynamics import load_and_correct_sir_data
from pytorch_sbm_sde_vi.models.sir import SIR
from pytorch_sbm_sde_vi.architectures.GMVI_reg import GaussMarkovRegParam
from pytorch_sbm_sde_vi.transform import IdentityTransform

def run_sir_gmvi_gauss_markov_high_noise():
    """Run SIR inference using Gauss-Markov covariance structure with higher noise"""
    
    print(" SIR GMVI with Gauss-Markov Covariance (High Noise) - Boarding School Flu 1978")
    print("=" * 75)
    
    # Load corrected SIR data
    days, sir_data, S, I, R, original_data = load_and_correct_sir_data()
    
    # Ensure all data is float32
    days = days.float()
    sir_data = sir_data.float()
    S = S.float()
    I = I.float()
    R = R.float()
    
    # Use daily observations directly (like full-rank)
    T = len(days)
    sir_model = SIR(T=T, dt=1.0, min_val=1.0)
    
    # Use estimated parameters from corrected data (convert to log scale)
    beta_est = 0.3
    gamma_est = 0.200
    obs_noise_est = 100.0  # Higher noise level (was 15.0, now 100.0)
    
    # Ensure float32 for all
    beta_est = float(beta_est)
    gamma_est = float(gamma_est)
    obs_noise_est = float(obs_noise_est)
    fixed_theta = torch.tensor([
        np.log(beta_est),
        np.log(gamma_est),
        np.log(obs_noise_est)
    ], dtype=torch.float32)
    
    print(f"\n SIR Parameters (log scale):")
    print(f"  log(β): {fixed_theta[0]:.3f} → β = {torch.exp(fixed_theta[0]):.3f}")
    print(f"  log(γ): {fixed_theta[1]:.3f} → γ = {torch.exp(fixed_theta[1]):.3f}")
    print(f"  R₀ = β/γ = {torch.exp(fixed_theta[0])/torch.exp(fixed_theta[1]):.2f}")
    print(f"  Observation noise: {obs_noise_est} (increased from 15.0)")
    
    # Use original daily observations
    obs_days = days.float()
    observations = sir_data.float()
    
    print(f"\n GMVI Problem Setup:")
    print(f"  Timeline: {T} daily time points")
    print(f"  Observations: {len(obs_days)} daily measurements")
    print(f"  State dimension: 2 (S, I)")
    print(f"  Using Gauss-Markov covariance structure with high noise")
    
    # Map observation times to indices (all points are observed in daily data)
    obs_indices = torch.arange(T, dtype=torch.long)
    
    # Initialize Gauss-Markov variational inference
    state_dim = 2
    
    # Initialize Gauss-Markov model
    gmvi = GaussMarkovRegParam(transform=[IdentityTransform()])
    
    # Initialize variational parameters with robust mean (no interpolation, just observed points)
    mu_init = torch.zeros(T, state_dim, dtype=torch.float32)
    mu_init[obs_indices] = observations.float()
    
    # Set variational parameters
    batch_size = 1
    gmvi.mu = torch.nn.Parameter(mu_init.unsqueeze(0))  # (1, T, state_dim)
    
    # Initialize Cholesky factors for diagonal blocks (higher values for more uncertainty)
    chol_diag_init = torch.eye(state_dim, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(batch_size, T, 1, 1)
    # Set diagonal to higher values for more uncertainty
    chol_diag_init[:, :, 0, 0] = 50.0  # Higher uncertainty for S
    chol_diag_init[:, :, 1, 1] = 50.0  # Higher uncertainty for I
    # Set off-diagonal to small values
    chol_diag_init[:, :, 0, 1] = 1e-2
    gmvi.chol_diag = torch.nn.Parameter(chol_diag_init)  # (1, T, state_dim, state_dim)
    
    # Initialize Cholesky factors for off-diagonal blocks (add temporal correlation)
    chol_off_init = torch.zeros(batch_size, T-1, state_dim, state_dim, dtype=torch.float32)
    # Add temporal correlation
    chol_off_init[:, :, 0, 0] = 5.0  # S correlation
    chol_off_init[:, :, 1, 1] = 5.0  # I correlation
    gmvi.chol_off = torch.nn.Parameter(chol_off_init)  # (1, T-1, state_dim, state_dim)
    
    # Initialize info parameter (information vector)
    info_init = torch.zeros(batch_size, T, state_dim, dtype=torch.float32)
    gmvi.info = torch.nn.Parameter(info_init)  # (1, T, state_dim)
    
    print(f"\n Initialized Gauss-Markov variational parameters (high noise):")
    print(f"  mu shape: {gmvi.mu.shape}")
    print(f"  chol_diag shape: {gmvi.chol_diag.shape}")
    print(f"  chol_off shape: {gmvi.chol_off.shape}")
    print(f"  info shape: {gmvi.info.shape}")
    
    # Training parameters (same as before)
    n_epochs = 300
    lr = 0.015
    n_samples = 20
    
    print(f"\n Training Gauss-Markov SIR GMVI (High Noise)...")
    print(f"  Epochs: {n_epochs}")
    print(f"  Learning rate: {lr}")
    print(f"  Samples per iteration: {n_samples}")
    
    # Optimizer
    params = [gmvi.mu, gmvi.chol_diag, gmvi.chol_off, gmvi.info]
    optimizer = torch.optim.Adam(params, lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.8)
    
    elbo_history = []
    
    # Training loop
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        
        # Forward pass to get samples
        nat_params, mean_params, samples, _, log_abs_det_jacobian, entropy = gmvi.forward(n_samples, min_val=1.0, max_val=800.0)
        
        if samples is None:
            print(f"Warning: Sampling failed at epoch {epoch}")
            continue
        
        # Clamp samples to valid SIR ranges
        samples = torch.clamp(samples, min=1.0, max=800.0)
        
        # Compute log likelihood
        z_obs = samples[:, 0, obs_indices, :]  # (n_samples, n_obs, 2)
        obs_noise_std = torch.exp(fixed_theta[2])
        log_lik = torch.distributions.Normal(z_obs, obs_noise_std).log_prob(observations.unsqueeze(0))
        log_lik = log_lik.sum(dim=[1, 2])
        
        # Compute log prior (SDE prior)
        log_prior_val = torch.zeros(n_samples, dtype=torch.float32)
        dt = 1.0  # Daily time step
        for t in range(T - 1):
            z_t = samples[:, 0, t:t+1, :]  # (n_samples, 1, 2)
            z_next = samples[:, 0, t+1, :]  # (n_samples, 2)
            theta_batch = fixed_theta.unsqueeze(0).repeat(n_samples, 1)  # (n_samples, 3)
            drift = sir_model.alpha(z_t, theta_batch)[:, 0, :]  # (n_samples, 2)
            z_expected = samples[:, 0, t, :] + drift * dt
            beta_matrix = sir_model.beta(z_t, theta_batch)[:, 0, :, :]  # (n_samples, 2, 2)
            covariance = beta_matrix * dt
            try:
                mvn = torch.distributions.MultivariateNormal(z_expected, covariance)
                log_prior_val += mvn.log_prob(z_next)
            except:
                diag_var = torch.diagonal(covariance, dim1=-2, dim2=-1)
                diag_var = torch.clamp(diag_var, min=1e-6)
                log_prior_val += torch.distributions.Normal(z_expected, diag_var.sqrt()).log_prob(z_next).sum(dim=1)
        
        # ELBO computation
        elbo_val = log_lik.mean() + log_prior_val.mean() + entropy.mean()
        loss = -elbo_val
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
        optimizer.step()
        scheduler.step()
        
        # Clamp means to valid ranges
        with torch.no_grad():
            gmvi.mu.data = torch.clamp(gmvi.mu.data, 1.0, 800.0)
        
        elbo_history.append(elbo_val.item())
        
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}: ELBO = {elbo_val.item():.2f}")
    
    print(f"\n Training completed!")
    print(f"  Final ELBO: {elbo_history[-1]:.2f}")
    
    # Extract posterior mean and uncertainty
    with torch.no_grad():
        # Get posterior mean
        mu_post = gmvi.mu[0].clone().numpy()  # (T, state_dim)
        
        # Get posterior uncertainty from Cholesky factors
        chol_diag_post = gmvi.arg_transforms['chol_diag'](gmvi.chol_diag[0])  # (T, state_dim, state_dim)
        std_post = torch.diagonal(chol_diag_post, dim1=-2, dim2=-1).sqrt().numpy()  # (T, state_dim)
    
    return elbo_history, gmvi, days, obs_days, observations, S, I, R, mu_post, std_post

# Run the experiment
elbo_history, gmvi, times, obs_days, observations, true_S, true_I, true_R, mu_post, std_post = run_sir_gmvi_gauss_markov_high_noise()

# Save to .pt file
torch.save({'mu_post': torch.tensor(mu_post), 'std_post': torch.tensor(std_post), 'times': times}, os.path.join(os.path.dirname(__file__), 'posterior_trajectories_gauss_markov_high_noise.pt'))

# Plot
plt.figure(figsize=(10, 5))
plt.plot(times, mu_post[:, 0], label='S mean', color='tab:blue')
plt.plot(times, mu_post[:, 1], label='I mean', color='tab:orange')
plt.fill_between(times, mu_post[:, 0] - 2*std_post[:, 0], mu_post[:, 0] + 2*std_post[:, 0], color='tab:blue', alpha=0.2)
plt.fill_between(times, mu_post[:, 1] - 2*std_post[:, 1], mu_post[:, 1] + 2*std_post[:, 1], color='tab:orange', alpha=0.2)
plt.xlabel('Time')
plt.ylabel('Population')
plt.title('Posterior Trajectories of S and I (Gauss-Markov GMVI - High Noise)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'posterior_trajectories_gauss_markov_high_noise.png'))
plt.show() 