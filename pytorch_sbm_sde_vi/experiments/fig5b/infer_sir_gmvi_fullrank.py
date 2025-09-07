import torch
import matplotlib.pyplot as plt
import os
import sys

# Ensure import path includes project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from pytorch_sbm_sde_vi.models.sir_gmvi import run_sir_gmvi, SIR_GMVI

# Run full-rank GMVI
elbo_history, var_history, gmvi, times, obs_days, observations, true_S, true_I, true_R = run_sir_gmvi(full_rank=True)

# Extract posterior mean and std for S and I
mu_post, std_post, _, _ = gmvi.get_posterior()  # [T, 2], [T, 2]

# Save to .pt file
torch.save({'mu_post': mu_post, 'std_post': std_post, 'times': times}, os.path.join(os.path.dirname(__file__), 'posterior_trajectories.pt'))

# Plot
plt.figure(figsize=(10, 5))
plt.plot(times, mu_post[:, 0], label='S mean', color='tab:blue')
plt.plot(times, mu_post[:, 1], label='I mean', color='tab:orange')
plt.fill_between(times, mu_post[:, 0] - 2*std_post[:, 0], mu_post[:, 0] + 2*std_post[:, 0], color='tab:blue', alpha=0.2)
plt.fill_between(times, mu_post[:, 1] - 2*std_post[:, 1], mu_post[:, 1] + 2*std_post[:, 1], color='tab:orange', alpha=0.2)
plt.xlabel('Time')
plt.ylabel('Population')
plt.title('Posterior Trajectories of S and I (Full-Rank GMVI)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'posterior_trajectories.png'))
plt.show() 