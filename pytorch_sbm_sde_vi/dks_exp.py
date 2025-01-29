# Pytorch model
import torch
from torch.distributions.normal import Normal
from torch.distributions.kl import kl_divergence

# Define the model class
class DKS_Pytorch(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.N = 250
        self.state_dim=16
        self.obs_dim=84
        self.dt=1.
        self.transform = None
        
        # encoder params
        self.enc_fc1 = torch.nn.Linear(84, 256)
        self.enc_norm = torch.nn.LayerNorm(256)
        self.activation = torch.nn.GELU()

        self.rev_lstm = torch.nn.LSTM(256, 128, batch_first=True)
        self.enc_fc2 = torch.nn.Linear(128, 128)
        
        # params for q(zt|zt-1)
        self.gt = torch.nn.Linear(16, 128)
        self.ez = torch.nn.Linear(128, 64)
        self.mu = torch.nn.Linear(64, 16)
        self.sigma = torch.nn.Linear(64, 16)
        self.sp = torch.nn.Softplus()
        
        # params for p(zt|zt-1)
        self.nu1 = torch.nn.Linear(16, 128)
        self.nu2 = torch.nn.Linear(128, 16)
        
        self.mun1 = torch.nn.Linear(16, 128)
        self.mun2 = torch.nn.Linear(128, 16)

        self.mul = torch.nn.Linear(16, 16)
        self.sigma_p = torch.nn.Linear(16, 16)
        
        # decoder params
        self.dec_fc1 = torch.nn.Linear(16, 128)
        self.dec_norm1 = torch.nn.LayerNorm(128) 

        self.dec_fc2 = torch.nn.Linear(128, 256)
        self.dec_norm2 = torch.nn.LayerNorm(256) 

        self.dec_out = torch.nn.Linear(256, 84)
        self.dev = torch.nn.Parameter(torch.zeros(84))
        self.to(device)


    def forward(self, x, eps, return_seq_losses=False):
        h = self.enc_fc1(x)
        h = self.activation(h)
        h = self.enc_norm(h)
        h = self.rev_lstm(h.flip(1))[0].flip(1) # flip to run the LSTM in reverse
        g = self.enc_fc2(h)
        
        samples = torch.zeros(*g.shape[:-1], 16, dtype=x.dtype).to(x.device)
        z_sample = torch.zeros(*g.shape[:-2], 16, dtype=x.dtype).to(x.device)
        kl = 0.
        # begin temp
        p_lp = 0.
        q_lp = 0.
        # end temp
        for i in range(g.shape[1]):
                        
            # generative model: compute p(zt|zt-1)
            nu = torch.relu(self.nu1(z_sample))
            nu = torch.sigmoid(self.nu2(nu))
            
            mun = torch.relu(self.mun1(z_sample))
            mun = self.mun2(mun)
            
            mul = self.mul(z_sample)
            p_mu = (1. - nu) * mul + nu * mun
            p_sigma = self.sp(self.sigma_p(torch.relu(mun)))
            pz = Normal(p_mu, p_sigma)
            
            # inference routine: compute q(zt|zt-1)
            h = 1/2 * (torch.tanh(self.gt(z_sample)) + g[:,i])
            gf = torch.tanh(self.ez(h))
            q_mu = self.mu(gf)
            q_sigma = self.sp(self.sigma(gf))
            qz = Normal(q_mu, q_sigma)
            z_sample = q_sigma * eps[:,i,:] + q_mu
            samples[:,i] = z_sample
            kl = kl + kl_divergence(qz, pz)
            # begin temp
            if return_seq_losses:
                p_lp = p_lp - pz.log_prob(z_sample).sum(-1)
                q_lp = q_lp - qz.log_prob(z_sample).sum(-1)
            else:
                p_lp = p_lp - pz.log_prob(z_sample).sum(-1).mean()
                q_lp = q_lp - qz.log_prob(z_sample).sum(-1).mean()
            # end temp

        kl = kl.sum(-1)
        if not return_seq_losses:
            kl = kl.mean()
        
        h = self.dec_fc1(samples)
        h = self.activation(h)
        h = self.dec_norm1(h)
        h = self.dec_fc2(h)
        h = self.activation(h)
        h = self.dec_norm2(h)

        likelihood_mean = self.dec_out(h)
        likelihood_var = self.sp(self.dev)
        likelihood = Normal(likelihood_mean, likelihood_var)
        
        nll = -likelihood.log_prob(x).sum(-1).sum(-1)
        if not return_seq_losses:
            nll = nll.mean()

        return likelihood, samples, nll, kl, (p_lp, q_lp)

    def loss_from_samples(self, samples, x):
        # samples = (num_samples x batch_size x T x D)

        z_samples = torch.concatenate([torch.zeros_like(samples[...,:1,:]), samples], dim=-2)

        prev_z = z_samples[...,:-1,:]
        next_z = z_samples[...,1:,:]

        # generative model: compute p(zt|zt-1)
        nu = torch.relu(self.nu1(prev_z))
        nu = torch.sigmoid(self.nu2(nu))

        mun = torch.relu(self.mun1(prev_z))
        mun = self.mun2(mun)

        mul = self.mul(prev_z)
        p_mu = (1. - nu) * mul + nu * mun
        p_sigma = self.sp(self.sigma_p(torch.relu(mun)))
        pz = Normal(p_mu, p_sigma)
        prior_lp = pz.log_prob(next_z).sum(-1).sum(-1)

        h = self.dec_fc1(samples)
        h = self.activation(h)
        h = self.dec_norm1(h)
        h = self.dec_fc2(h)
        h = self.activation(h)
        h = self.dec_norm2(h)

        likelihood_mean = self.dec_out(h)
        likelihood_var = self.sp(self.dev)
        likelihood = Normal(likelihood_mean, likelihood_var)
        nll = likelihood.log_prob(x).sum(-1).sum(-1)

        return nll, prior_lp

    def sample(self, eps):
        n_seq = eps.shape[0]
        T = eps.shape[1]
        
        samples = torch.zeros(n_seq, T, 16, dtype=eps.dtype).to(eps.device)
        z_sample = torch.zeros(n_seq, 16, dtype=eps.dtype).to(eps.device)

        for i in range(T):
                        
            # generative model: compute p(zt|zt-1)
            nu = torch.relu(self.nu1(z_sample))
            nu = torch.sigmoid(self.nu2(nu))
            
            mun = torch.relu(self.mun1(z_sample))
            mun = self.mun2(mun)
            
            mul = self.mul(z_sample)
            p_mu = (1. - nu) * mul + nu * mun
            p_sigma = self.sp(self.sigma_p(torch.relu(mun)))
            
            z_sample = p_sigma * eps[:,i,:] + p_mu
            samples[:,i] = z_sample
        
        h = self.dec_fc1(samples)
        h = self.activation(h)
        h = self.dec_norm1(h)
        h = self.dec_fc2(h)
        h = self.activation(h)
        h = self.dec_norm2(h)

        likelihood_mean = self.dec_out(h)
        likelihood_var = self.sp(self.dev)
#         likelihood = Normal(likelihood_mean, likelihood_var)
        return likelihood_mean, likelihood_var#likelihood, samples

torch_model = DKS_Pytorch("cuda")
torch_model.load_state_dict(torch.load("DKS_torch"))

batch = torch.load('mocap_batch').to('cuda')

from architectures.GMVI_analytic_init import train_DKS
device='cuda'
infer_lr=1e-1 # 1e3 for norm + nat, 1e-3 for no to both
infer_iters=3000
num_samples=8
seed=47
print_every=50

out = train_DKS(device, torch_model, infer_lr, infer_iters, batch, num_samples,
          seed=seed, print_every=print_every, nat_grad=True, normalize_grads=False,
          test_name="dks", run_name="nat_nonorm") 

# from architectures.GMVI_analytic_init import train_DKS
# device='cuda'
# infer_lr=1e-4 # 1e3 for norm + nat, 1e-3 for no to both
# infer_iters=3000
# num_samples=8
# seed=47
# print_every=50

# out = train_DKS(device, torch_model, infer_lr, infer_iters, batch, num_samples,
#           seed=seed, print_every=print_every, nat_grad=False, normalize_grads=False,
#           optimize_natparams=False, optimize_mu=True, automatic=True,
#           test_name="dks", run_name="bamler_e4_ind_init") 