import torch
# Ensure all tensors default to float32
torch.set_default_dtype(torch.float32)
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

def run_sir_gmvi_gauss_markov_simple():
    """Run SIR inference using simple Gauss-Markov covariance structure"""
    
    print(" SIR GMVI with Simple Gauss-Markov Covariance - Boarding School Flu 1978")
    print("=" * 70)
    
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
    obs_noise_est = 50.0  # Reasonable noise level
    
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
    
    # Use original daily observations
    obs_days = days.float()
    observations = sir_data.float()
    
    print(f"\n GMVI Problem Setup:")
    print(f"  Timeline: {T} daily time points")
    print(f"  Observations: {len(obs_days)} daily measurements")
    print(f"  State dimension: 2 (S, I)")
    print(f"  Using simple Gauss-Markov covariance structure")
    
    # Map observation times to indices (all points are observed in daily data)
    obs_indices = torch.arange(T, dtype=torch.long)
    
    # Initialize simple Gauss-Markov variational inference
    state_dim = 2
    
    # Initialize Gauss-Markov model
    gmvi = GaussMarkovRegParam(transform=[IdentityTransform()])
    
    # Initialize variational parameters with robust mean (no interpolation, just observed points)
    mu_init = torch.zeros(T, state_dim, dtype=torch.float32)
    mu_init[obs_indices] = observations.float()
    
    # Set variational parameters
    batch_size = 1
    gmvi.mu = torch.nn.Parameter(mu_init.unsqueeze(0))  # (1, T, state_dim)
    
    # Initialize Cholesky factors for diagonal blocks (reasonable values like full-rank)
    chol_diag_init = torch.eye(state_dim, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(batch_size, T, 1, 1)
    # Set diagonal to reasonable values (like full-rank: 10.0)
    chol_diag_init[:, :, 0, 0] = 10.0
    chol_diag_init[:, :, 1, 1] = 10.0
    # Set off-diagonal to small values (like full-rank: 1e-2)
    chol_diag_init[:, :, 0, 1] = 1e-2
    gmvi.chol_diag = torch.nn.Parameter(chol_diag_init)  # (1, T, state_dim, state_dim)
    
    # Initialize Cholesky factors for off-diagonal blocks (add temporal correlation)
    chol_off_init = torch.zeros(batch_size, T-1, state_dim, state_dim, dtype=torch.float32)
    # Add small temporal correlation (like full-rank approach)
    chol_off_init[:, :, 0, 0] = 1e-2  # S correlation
    chol_off_init[:, :, 1, 1] = 1e-2  # I correlation
    gmvi.chol_off = torch.nn.Parameter(chol_off_init)  # (1, T-1, state_dim, state_dim)
    
    # Initialize info parameter (information vector)
    info_init = torch.zeros(batch_size, T, state_dim, dtype=torch.float32)
    gmvi.info = torch.nn.Parameter(info_init)  # (1, T, state_dim)
    
    print(f"\n Initialized simple Gauss-Markov variational parameters:")
    print(f"  mu shape: {gmvi.mu.shape}")
    print(f"  chol_diag shape: {gmvi.chol_diag.shape}")
    print(f"  chol_off shape: {gmvi.chol_off.shape}")
    print(f"  info shape: {gmvi.info.shape}")
    
    # Training parameters
    n_epochs = 300
    lr = 0.01
    n_samples = 20
    
    print(f"\n Training Simple Gauss-Markov SIR GMVI...")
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
elbo_history, gmvi, times, obs_days, observations, true_S, true_I, true_R, mu_post, std_post = run_sir_gmvi_gauss_markov_simple()

# Save results
torch.save({
    'mu_post': torch.tensor(mu_post), 
    'std_post': torch.tensor(std_post), 
    'times': times,
    'elbo_history': torch.tensor(elbo_history)
}, os.path.join(os.path.dirname(__file__), 'posterior_trajectories_gauss_markov_simple.pt'))

# Plot only posterior sample trajectories
plt.figure(figsize=(12, 6))
with torch.no_grad():
    n_samples_plot = 20
    nat_params, mean_params, samples, _, _, _ = gmvi.forward(n_samples_plot, min_val=1.0, max_val=800.0)
    samples = samples[:, 0]  # shape: (n_samples_plot, T, 2)
    for i in range(n_samples_plot):
        plt.plot(times, samples[i, :, 0].cpu().numpy(), color='green', alpha=0.5, linewidth=1, label='S sample' if i == 0 else "")
        plt.plot(times, samples[i, :, 1].cpu().numpy(), color='blue', alpha=0.5, linewidth=1, label='I sample' if i == 0 else "")

# Plot true trajectories for reference
true_days_np = obs_days.numpy()
true_S_np = true_S.numpy()
true_I_np = true_I.numpy()
plt.plot(times, true_S_np, 'g--', linewidth=2, label='True S')
plt.plot(times, true_I_np, 'b--', linewidth=2, label='True I')

plt.xlabel('Time (days)')
plt.ylabel('Population')
plt.title('Posterior Sample Trajectories (Gauss-Markov)')
plt.xlim([1, 14])
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'posterior_samples_only.png'), dpi=300, bbox_inches='tight')
plt.show()

# Plot ELBO convergence
plt.figure(figsize=(10, 4))
plt.plot(elbo_history, 'b-', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('ELBO')
plt.title('ELBO Convergence (Simple Gauss-Markov SIR GMVI)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'elbo_convergence_gauss_markov_simple.png'), dpi=300, bbox_inches='tight')
plt.show()

print(f"\n Results saved:")
print(f"  Posterior trajectories: posterior_trajectories_gauss_markov_simple.pt")
print(f"  Plot: posterior_trajectories_gauss_markov_simple.png")
print(f"  ELBO plot: elbo_convergence_gauss_markov_simple.png") 