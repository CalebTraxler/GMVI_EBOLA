import torch
import matplotlib.pyplot as plt
import os
import sys
import numpy as np

# Ensure import path includes project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from pytorch_sbm_sde_vi.models.sir_dynamics import load_and_correct_sir_data

# Load posterior
data = torch.load(os.path.join(os.path.dirname(__file__), 'posterior_trajectories.pt'))
mu_post = data['mu_post']  # [T, 2]
std_post = data['std_post']  # [T, 2]
times = data['times']  # [T]

# Load true S, I trajectories (interpolated to the same time grid)
days, _, true_S, true_I, true_R, _ = load_and_correct_sir_data()
# Interpolate true S, I to the posterior time grid
true_S_interp = torch.from_numpy(np.interp(times.numpy(), days.numpy(), true_S.numpy()))
true_I_interp = torch.from_numpy(np.interp(times.numpy(), days.numpy(), true_I.numpy()))

# Plot
plt.figure(figsize=(10, 5))
# Posterior mean and CI
plt.plot(times, mu_post[:, 0], label='Posterior S mean', color='tab:blue')
plt.plot(times, mu_post[:, 1], label='Posterior I mean', color='tab:orange')
plt.fill_between(times, mu_post[:, 0] - 2*std_post[:, 0], mu_post[:, 0] + 2*std_post[:, 0], color='tab:blue', alpha=0.2)
plt.fill_between(times, mu_post[:, 1] - 2*std_post[:, 1], mu_post[:, 1] + 2*std_post[:, 1], color='tab:orange', alpha=0.2)
# True trajectories
plt.plot(times, true_S_interp, '--', label='True S', color='navy')
plt.plot(times, true_I_interp, '--', label='True I', color='darkred')
plt.xlabel('Time')
plt.ylabel('Population')
plt.title('Posterior vs. True Trajectories (S and I)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(__file__), 'posterior_vs_true.png'))
plt.show() 