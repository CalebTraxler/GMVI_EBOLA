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
from pytorch_sbm_sde_vi.architectures.GMVI_LC_Attention_v2 import initialize_network
from pytorch_sbm_sde_vi.transform import IdentityTransform

# Load SIR data
print(" SIR GMVI with Neural/Attention-Based Variational Family - Boarding School Flu 1978")
print("=" * 70)
days, sir_data, S, I, R, original_data = load_and_correct_sir_data()
days = days.float()
sir_data = sir_data.float()
S = S.float()
I = I.float()
R = R.float()

# Extended time grid
extended_days = torch.arange(1.0, 15.0, 0.5, dtype=torch.float32)
T = len(extended_days)
state_dim = 2

# SIR model
sir_model = SIR(T=T, dt=0.5, min_val=1.0)

# Parameters
beta_est = 0.3
gamma_est = 0.200
obs_noise_est = 15.0
# Ensure float32 for all relevant tensors
fixed_theta = torch.tensor([
    np.log(beta_est),
    np.log(gamma_est),
    np.log(obs_noise_est)
], dtype=torch.float32)

obs_days = days.float()
observations = sir_data.float()
obs_indices = torch.tensor([int(torch.argmin(torch.abs(extended_days - t)).item()) for t in obs_days], dtype=torch.long)
# Prepare data for attention-based VI
batch_size = 1
y = observations.unsqueeze(0).float()  # (1, n_obs, 2)
T = y.shape[1]  # Use number of observations as time points
sir_model = SIR(T=T, dt=0.5, min_val=1.0)
print('[DEBUG] sir_model.T:', sir_model.T)
print('[DEBUG] sir_model.N:', getattr(sir_model, 'N', 'N not present'))

# For prior samples, use random samples (could use SIR simulation for more realism)
num_samples_prior = T  # n_obs = T
prior_samples = torch.rand(num_samples_prior, T, state_dim, dtype=torch.float32) * 800.0  # (M, T, D)

# Initialize neural/attention-based variational family
K = 16  # Number of clusters/heads for attention
q_x = initialize_network(sir_model, fixed_theta, num_samples_prior, K)
print('[DEBUG] q_x.T:', getattr(q_x, 'T', 'T not present'))
# Explicitly cast all parameters to float32
for p in q_x.parameters():
    p.data = p.data.float()

# Ensure all tensors are float32 before encoding
prior_samples = prior_samples.float()
y = y.float()
sigma_obs = torch.ones_like(y).float() * torch.exp(fixed_theta[2])  # (1, n_obs, 2)
weight_obs = torch.ones_like(y).float()  # (1, n_obs, 2)

# Debug prints for indices
print('[DEBUG] obs_indices:', obs_indices)
print('[DEBUG] y_idx:', y_idx)

obs_indices = torch.clamp(obs_indices, max=T-1)
y_idx = obs_indices.unsqueeze(0)  # (1, n_obs)
y_idx = torch.clamp(y_idx, min=0, max=T-1)

# Debug prints for dtype
print("[DEBUG] prior_samples dtype (before encode):", prior_samples.dtype)
print("[DEBUG] y dtype:", y.dtype)
print("[DEBUG] sigma_obs dtype:", sigma_obs.dtype)
print("[DEBUG] weight_obs dtype:", weight_obs.dtype)
print("[DEBUG] fixed_theta dtype:", fixed_theta.dtype)
print("[DEBUG] obs_indices dtype:", obs_indices.dtype)
print("[DEBUG] y_idx dtype:", y_idx.dtype)

# Training loop
n_epochs = 300
lr = 0.01
n_samples = 20
optimizer = torch.optim.Adam(q_x.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.8)
elbo_history = []

for epoch in range(n_epochs):
    optimizer.zero_grad()
    # Ensure prior_samples is float32 right before encode
    prior_samples = prior_samples.float()
    print("[DEBUG] prior_samples dtype (right before encode):", prior_samples.dtype)
    # Encode (neural attention)
    q_x.encode((y, sigma_obs, weight_obs), y_idx, theta=(None, None, prior_samples))
    # Forward pass (draw samples)
    nat_params, mean_params, samples, _, log_abs_det_jacobian, entropy = q_x.forward(n_samples)
    if samples is None:
        print(f"Warning: Sampling failed at epoch {epoch}")
        continue
    samples = torch.clamp(samples, min=1.0, max=800.0)
    # Likelihood
    z_obs = samples[:, 0, obs_indices, :]
    obs_noise_std = torch.exp(fixed_theta[2])
    log_lik = torch.distributions.Normal(z_obs, obs_noise_std).log_prob(observations.unsqueeze(0))
    log_lik = log_lik.sum(dim=[1, 2])
    # Prior (SDE)
    log_prior_val = torch.zeros(n_samples, dtype=torch.float32)
    dt = 0.5
    for t in range(T - 1):
        z_t = samples[:, 0, t:t+1, :]
        z_next = samples[:, 0, t+1, :]
        theta_batch = fixed_theta.unsqueeze(0).repeat(n_samples, 1)
        drift = sir_model.alpha(z_t, theta_batch)[:, 0, :]
        z_expected = samples[:, 0, t, :] + drift * dt
        beta_matrix = sir_model.beta(z_t, theta_batch)[:, 0, :, :] * dt
        try:
            mvn = torch.distributions.MultivariateNormal(z_expected, beta_matrix)
            log_prior_val += mvn.log_prob(z_next)
        except:
            diag_var = torch.diagonal(beta_matrix, dim1=-2, dim2=-1)
            diag_var = torch.clamp(diag_var, min=1e-6)
            log_prior_val += torch.distributions.Normal(z_expected, diag_var.sqrt()).log_prob(z_next).sum(dim=1)
    # ELBO
    elbo_val = log_lik.mean() + log_prior_val.mean() + entropy.mean()
    loss = -elbo_val
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_x.parameters(), max_norm=10.0)
    optimizer.step()
    scheduler.step()
    elbo_history.append(elbo_val.item())
    if (epoch + 1) % 50 == 0:
        print(f"  Epoch {epoch+1}: ELBO = {elbo_val.item():.2f}")
print(f"\n Training completed!")
print(f"  Final ELBO: {elbo_history[-1]:.2f}")

# Plot posterior samples
plt.figure(figsize=(12, 6))
with torch.no_grad():
    n_samples_plot = 20
    q_x.encode((y, sigma_obs, weight_obs), y_idx, theta=(None, None, prior_samples))
    nat_params, mean_params, samples, _, _, _ = q_x.forward(n_samples_plot)
    samples = samples[:, 0]
    for i in range(n_samples_plot):
        plt.plot(extended_days, samples[i, :, 0].cpu().numpy(), color='green', alpha=0.5, linewidth=1, label='S sample' if i == 0 else "")
        plt.plot(extended_days, samples[i, :, 1].cpu().numpy(), color='blue', alpha=0.5, linewidth=1, label='I sample' if i == 0 else "")
true_days_np = obs_days.numpy()
true_S_np = S.numpy()
true_I_np = I.numpy()
true_S_interp = np.interp(extended_days, true_days_np, true_S_np)
true_I_interp = np.interp(extended_days, true_days_np, true_I_np)
plt.plot(extended_days, true_S_interp, 'g--', linewidth=2, label='True S')
plt.plot(extended_days, true_I_interp, 'b--', linewidth=2, label='True I')
plt.xlabel('Time (days)')
plt.ylabel('Population')
plt.title('Posterior Sample Trajectories (Neural/Attention-Based)')
plt.xlim([1, 14])
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'posterior_samples_attention.png'), dpi=300, bbox_inches='tight')
plt.show() 