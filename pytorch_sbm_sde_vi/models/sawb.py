import torch
import numpy as np
import pandas as pd
from torch import distributions as D
from pytorch_sbm_sde_vi.models.model import Model
from pytorch_sbm_sde_vi.semi_amortized_utils import *
#from pytorch_sbm_sde_vi.advi_natgrad import IdentityTransform
from pytorch_sbm_sde_vi.TruncatedNormal import *
from pytorch_sbm_sde_vi.transform import ScaledSoftplusTransform

def arrhenius_temp_dep(parameter, temp, Ea, TEMP_REF) -> torch.Tensor:
    '''
    Arrhenius temperature dependence function.
    Accepts input parameter as torch.Tensor or Python Number type.
    Accepts Ea as torch.Tensor type only.
    0.008314 is the gas constant. Temperatures are in K.
    Returns a tensor of transformed parameter value(s).    
    '''
    decayed_parameter = parameter * torch.exp(-Ea / 0.008314 * (1 / temp - 1 / TEMP_REF))
    return decayed_parameter

class SAWB(Model):
    def __init__(self, T, dt, temp_ref, temp_rise, diffusion_type, obs_every, 
                 obs_error_scale, fix_obs_scale, obs_CO2=True, p_x0=None, p_theta=None):
        self.temp_ref = temp_ref
        self.temp_rise = temp_rise
        self.diffusion_type = diffusion_type
        self.obs_every = obs_every
        self.obs_error_scale = obs_error_scale
        self.obs_CO2 = obs_CO2
        obs_dim = 5 if self.obs_CO2 else 4
#         transform = [D.transforms.ComposeTransform([])] if diffusion_type == 'SS' else [D.transforms.ComposeTransform([])]
        transform = [ScaledSoftplusTransform(1e3)]# if diffusion_type == 'SS' else [D.transforms.ComposeTransform([])]
        super().__init__(T, dt, state_dim=4, obs_dim=obs_dim, transform=transform,
                         p_x0=p_x0, p_theta=p_theta, fix_obs_scale=fix_obs_scale)

        self.times = torch.linspace(0, T, self.N).to(self.device)
        self.i_S = self.calc_i_S().to(self.device)
        self.i_D = self.calc_i_D().to(self.device)
        self.temps = self.calc_temps().to(self.device)

    def calc_temps(self):
        '''
        Temperature function to force soil biogeochemical models.
        Accepts input time(s) t in torch.Tensor type.
        This particular temperature function assumes soil temperatures will increase by TEMP_REF over the next 80 years.    
        Returns a tensor of one or more temperatures in K given t.
        '''
        t = self.times
        temps = self.temp_ref + (self.temp_rise * t) / (80 * 24 * 365) + 10 * torch.sin((2 * np.pi / 24) * t) + 10 * torch.sin((2 * np.pi / (24 * 365)) * t)
        return temps

    def calc_i_S(self) -> torch.Tensor:
        '''
        This is the endogenous SOC litter input function.
        '''
        return 0.001 + 0.0005 * torch.sin((2 * np.pi / (24 * 365)) * self.times)
    
    def calc_i_D(self) -> torch.Tensor:
        '''
        This is the endogenous DOC litter input function.
        '''
        return 0.0001 + 0.00005 * torch.sin((2 * np.pi / (24 * 365)) * self.times)

    def calc_params(self, theta):
        # Apply temperature-dependent transformation to k_*_ref
        V_D = arrhenius_temp_dep(theta['V_D_ref'], self.temps, theta['Ea_D'], self.temp_ref) # (B, N)
        V_U = arrhenius_temp_dep(theta['V_U_ref'], self.temps, theta['Ea_U'], self.temp_ref) # (B, N)
        u_Q = theta['u_Q_ref'] + theta['Q'] * (self.temps - self.temp_ref) # (B, N)
        batch_size = V_D.shape[0]
        #print(k_S.shape)

        # Diffusion params
        if self.diffusion_type == 'C':
            weight_beta = torch.zeros((batch_size, self.N, self.state_dim, self.state_dim), device=self.device)
            bias_beta = torch.cat([theta['c_SOC'],
                                   theta['c_DOC'],
                                   theta['c_MBC'],
                                   theta['c_EEC']], dim=-1).to(self.device)
            bias_beta = bias_beta.unsqueeze(-2) * torch.ones((1, self.N, 1), device=self.device)        # (B, T, 4)
        elif self.diffusion_type == 'SS':
            weight_beta = torch.diag_embed(torch.stack([theta['s_SOC'],
                                                        theta['s_DOC'],
                                                        theta['s_MBC'],
                                                        theta['s_EEC']], dim=-1)).to(self.device)
            weight_beta = weight_beta * torch.ones((1, self.N, 1, 1), device=self.device) # (B, T, 4, 4)
            bias_beta = torch.zeros((batch_size, self.N, self.state_dim), device=self.device)
        else:
            raise ValueError("Unknown diffusion type")
        #print(weight_beta.shape, bias_beta.shape)
        assert weight_beta.shape == (batch_size, self.N, self.state_dim, self.state_dim)
        assert bias_beta.shape == (batch_size, self.N, self.state_dim)

        # Observation params
        num_obs = len(self.times) #T//obs_every + 1
        if self.obs_CO2: # u b c d -> c d u b
            raise NotImplementedError
#             C0 = torch.eye(self.state_dim, device=self.device).unsqueeze(0) * torch.ones((batch_size, num_obs, 1, 1), device=self.device) # (N, 4, 4)
#             C1 = torch.stack([(1 - theta['a_SD']) * k_S,
#                               (1 - theta['a_DS']) * k_D,
#                               (1 - theta['a_M']) * k_M], axis=-1).unsqueeze(-2) # (B, N, 1, 3) 
#             self.weight_obs = torch.cat((C0, C1), dim=-2) # (B, num_obs, 4, 3)

        return (V_D.unsqueeze(-1), V_U.unsqueeze(-1), u_Q.unsqueeze(-1)), weight_beta, bias_beta

    def calc_drift(self, x, theta, V_D, V_U, u_Q, i_S, i_D): # alpha == (B, T-1, D, D)
        # x.shape == (num_samples, B, T, D) or (num_samples, B, D)
        # theta.shape == (num_samples, B, 1) or (num_samples, B, 1, 1)
        # V.shape == (B, T, 1) or (B, 1)
        # i_S.shape == (T, 1) or (1,)
        S, D, M, E = x.split(1, -1) # num_samples, B, (T), 1

#         alpha_0 = i_S + theta['a_MSA'] * theta['r_M'] * M -  (V_D * E * S)/(theta['K_D'] + S)
#         alpha_1 = i_D + (1-theta['a_MSA']) * theta['r_M'] * M + (V_D * E * S)/(theta['K_D'] + S) + theta['r_L'] * E - (V_U * M * D)/(theta['K_U'] + D) # +D or +M???
#         alpha_2 = u_Q * (V_U * M * D)/(theta['K_U'] + D) - (theta['r_M'] + theta['r_E']) * M
#         alpha_3 = theta['r_E'] * M - theta['r_L'] * E
        alpha_0 = i_S + theta['a_MSA'] * theta['r_M'] * M -  (V_D * E * S)/(theta['K_D'] + E + S)
        alpha_1 = i_D + (1-theta['a_MSA']) * theta['r_M'] * M + (V_D * E * S)/(theta['K_D'] + E + S) + theta['r_L'] * E - (V_U * M * D)/(theta['K_U'] + M + D)
        alpha_2 = u_Q * (V_U * M * D)/(theta['K_U'] + M + D) - (theta['r_M'] + theta['r_E']) * M
        alpha_3 = theta['r_E'] * M - theta['r_L'] * E

        return torch.concatenate([alpha_0, alpha_1, alpha_2, alpha_3], -1) # num_samples x B x (T) x D
    
    def calc_diffusion(self, x, weight_beta, bias_beta):
        # weight_beta.shape == (B, T, D, D) or (B, D, D)
        # bias_beta.shape == (B, T, D) or (B, D)
        beta = torch.matmul(weight_beta, x.unsqueeze(-1) ** 2).squeeze(-1) + bias_beta
        return straight_through(torch.clamp, beta, min=1e-14, max=None)

    def get_obs_sd(self, theta):
        return torch.tensor(self.obs_error_scale).to(self.device)

    def sample(self, num_samples, theta=None, obs=False, det=False):
        # Sample theta
        out = []
        if theta is None:
            theta = self.p_theta.sample((num_samples, )).to(self.device) # (num_samples, num_params)
            out.append(theta)

        theta_dict = {self.param_names[i]: theta[:, i].unsqueeze(-1) for i in range(len(self.param_names))}
        V, weight_beta, bias_beta = self.calc_params(theta_dict)

        # Sample x_0
        x = torch.zeros((num_samples, self.N, self.state_dim), device=self.device)
        x_dist = self.p_x0#D.transformed_distribution.TransformedDistribution(self.p_x0, self.transform)
        x_prev = x_dist.sample((num_samples, )).to(self.device)
        x[:, 0, :] = x_prev

        # Sample x_t
        for t in range(1, self.N):
            alpha = self.calc_drift(x_prev, theta_dict, V[0][:,t], V[1][:,t], V[2][:,t], self.i_S[t], self.i_D[t])
            beta = self.calc_diffusion(x_prev, weight_beta[:, t], bias_beta[:, t])
            loc = x_prev + alpha*self.dt
            scale = torch.sqrt(beta*self.dt)
            #print(loc.shape, scale.shape)
            if loc.isnan().any() or scale.isnan().any():
                return None
            x_dist = TruncatedNormal(loc=loc, scale=scale,a=1e-3,b=1e3)
            #print(t)
            if det:
                x_prev = loc
            else:
                x_prev = x_dist.sample().to(self.device)
            x[:, t, :] = x_prev
        out.append(x) # (batch_size, T, state_dim)

        # Sample y
        if obs:
            loc_y = torch.matmul(self.weight_obs, x[:, ::self.obs_every].unsqueeze(-1)).squeeze(-1) # (num_samples, num_obs, obs_dim)
            num_obs = len(self.times[::self.obs_every])
            sigma_y = self.get_obs_sd(theta)
            scale_y = sigma_y if self.fix_obs_scale else loc_y * sigma_y # (batch_size, num_obs, state_dim)
            p_y = D.normal.Normal(loc=loc_y, scale=scale_y) # (num_samples, num_obs, obs_dim)
            y = p_y.sample().to(self.device)
            y_idx = torch.arange(0, self.N, self.obs_every, device=self.device) * torch.ones((num_samples, 1), dtype=int, device=self.device) # (num_samples, num_obs)
            out.extend([y, y_idx])

        return out

    def sde_log_prob(self, x, theta): # log p(x|theta)
        # x.shape == (num_samples, B, T, state_dim), theta.shape == (B, num_params)
        theta_dict = {self.param_names[i]: theta[..., i].unsqueeze(-1) for i in range(len(self.param_names))}
        V, weight_beta, bias_beta = self.calc_params(theta_dict)
        # V == (B, T, 1) for each param
        # weight_beta.shape == (state_dim, state_dim)
        # bias_beta.shape == (B, state_dim)
        # weight_obs.shape == (num_obs, obs_dim, state_dim)
        theta_dict_broadcast = {self.param_names[i]: theta[..., i].unsqueeze(-1).unsqueeze(-1) for i in range(len(self.param_names))}

        alpha = self.calc_drift(x[..., :-1, :], theta_dict_broadcast, 
                                V[0][..., 1:, :], V[1][..., 1:, :], V[2][..., 1:, :], 
                                self.i_S[1:].unsqueeze(-1), self.i_D[1:].unsqueeze(-1))  # (num_samples, B, T-1, state_dim)
        beta = self.calc_diffusion(x[..., :-1, :], weight_beta[..., 1:, :, :], bias_beta[..., 1:, :])                       # (num_samples, B, T-1, state_dim)
        loc = x[..., :-1, :] + alpha * self.dt
        scale = torch.sqrt(beta * self.dt)
        x_base = D.normal.Normal(loc=loc, scale=scale)
        p_x = x_base #D.transformed_distribution.TransformedDistribution(x_base, self.transform)

        # Compute log p(x|theta) = log p(x_1:T|x0, theta) + log p(x0|theta)
        log_prob = p_x.log_prob(x[..., 1:, :]).sum((-1, -2))        # log p(x_1:T|x0, theta) (num_samples, B)
        log_prob += self.p_x0.log_prob(x[..., 0, :]).sum(-1)        # log p(x0|theta) (num_samples, B)

        #print('log p(x)', p_x.log_prob(x[..., 1:, :]).mean((0, 1, 2)))

        return log_prob #, weight_alpha, bias_alpha #, weight_obs # log_obs.shape == scalar

    def obs_log_prob(self, x, y, y_idx, theta): # log p(y|x, theta)
        loc_y = torch.matmul(self.weight_obs, x[..., ::self.obs_every, :].unsqueeze(-1)).squeeze(-1) # (num_obs, obs_dim)

        sigma_y = self.get_obs_sd(theta)
        scale_y = sigma_y if self.fix_obs_scale else loc_y * sigma_y # (batch_size, num_obs, state_dim)

        p_y_base = D.normal.Normal(loc=loc_y, scale=scale_y) # (num_samples, batch_size, num_obs, obs_dim)
        p_y = p_y_base #D.transformed_distribution.TransformedDistribution(p_y_base, self.transform)
#         log_probs = p_y.log_prob(y).sum((-1, -2))
        log_probs = p_y.log_prob(y[...,::self.obs_every,:]).sum((-1, -2))
        #print(p_y.log_prob(y).mean((0, -1)))
        return log_probs # (num_samples, batch_size)

    
# code to transform old style into new:
# full_y = torch.zeros(x.shape[:-1] + (y.shape[-1],), device=y.device)
# full_y[:,::model.obs_every,:] = y
# y_idx = torch.zeros_like(x[...,-1]).type(torch.bool)
# y_idx[:,::model.obs_every] = True
# y_dict = {'theta': theta,
#           'y': full_y,
#           'y_idx': y_idx}
