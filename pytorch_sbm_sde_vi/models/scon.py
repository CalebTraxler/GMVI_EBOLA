import torch
import numpy as np
import pandas as pd
from torch import distributions as D
from pytorch_sbm_sde_vi.models.model import Model
from pytorch_sbm_sde_vi.semi_amortized_utils import *
#from advi_natgrad import IdentityTransform
#from TruncatedNormal import *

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

class SCON(Model):
    def __init__(self, T, dt, temp_ref, temp_rise, diffusion_type, obs_every, 
                 obs_error_scale, fix_obs_scale, obs_CO2=True, p_x0=None, p_theta=None):
        self.temp_ref = temp_ref
        self.temp_rise = temp_rise
        self.diffusion_type = diffusion_type
        self.obs_every = obs_every
        self.obs_error_scale = obs_error_scale
        self.obs_CO2 = obs_CO2
        obs_dim = 4 if self.obs_CO2 else 3
        transform = [D.transforms.SoftplusTransform()] if diffusion_type == 'SS' else [D.transforms.ComposeTransform([])]
        super().__init__(T, dt, state_dim=3, obs_dim=obs_dim, transform=transform,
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

    def load_data(self, obs_file, x0_file): # dim, T, obs_error_scale
        '''
        Takes CSV of labeled biogeochemical data observations and returns three items: 
        1) Numpy array of observation measurement times.
        2) Observations tensor including observations up to desired experiment hour threshold. 
        3) Observation error standard deviation at desired proportion of mean observation values. 
        '''
        #obs_df_full = pd.read_csv(obs_file)
        #obs_df = obs_df_full[obs_df_full['hour'] <= self.T]    
        #obs_times = torch.Tensor(obs_df['hour'])    
        #obs_vals = torch.Tensor(np.array(obs_df.drop(columns = 'hour')))   # (num_obs, obs_dim)
        #obs_scale =  self.obs_error_scale * torch.mean(obs_vals, 0)     # (obs_dim, )
        #
        #self.obs_times = obs_times
        #self.obs_idx = torch.as_tensor((obs_times / self.dt)).long()
        #self.data = obs_vals       # (num_obs, obs_dim)
        #self.obs_scale = obs_scale # (obs_dim, )
        #self.obs_dim = 4
        #self.p_y = D.normal.Normal(loc=self.data, scale=self.obs_scale)
        ##return data

        ## Load p(x_0)
        #loc_x0 = torch.load(x0_file)
        #scale_x0 = self.x0_error_scale * loc_x0
        #assert loc_x0.shape == (self.state_dim, ) and scale_x0.shape == (self.state_dim, )
        #self.p_x0 = TruncatedNormal(loc_x0, scale=scale_x0, a=0, b=1000)

        # Load observations data
        obs_times, obs_vals, obs_scale = torch.load(obs_file)
        self.obs_times = obs_times
        self.data = obs_vals
        self.obs_idx = (obs_times / self.dt).long()
        self.obs_scale = obs_scale
        self.p_y = D.normal.Normal(loc=self.data, scale=self.obs_scale)

        # Load p(x_0) info
        self.p_x0 = torch.load(x0_file)

    def load_theta(self, theta_file):
        return {k: torch.tensor(v) for k, v in torch.load(theta_file).items()}

    def calc_params(self, theta):
        # Apply temperature-dependent transformation to k_*_ref
        k_S = arrhenius_temp_dep(theta['k_S_ref'], self.temps, theta['Ea_S'], self.temp_ref) # (B, N)
        k_D = arrhenius_temp_dep(theta['k_D_ref'], self.temps, theta['Ea_D'], self.temp_ref) # (B, N)
        k_M = arrhenius_temp_dep(theta['k_M_ref'], self.temps, theta['Ea_M'], self.temp_ref) # (B, N)
        batch_size = k_S.shape[0]
        #print(k_S.shape)
        
        # Drift params
        A0 = torch.stack([-k_S, theta['a_DS'] * k_D, theta['a_M'] * theta['a_MSC'] * k_M])
        A1 = torch.stack([theta['a_SD'] * k_S, -(theta['u_M'] + k_D), theta['a_M'] * (1 - theta['a_MSC']) * k_M])
        A2 = torch.stack([torch.zeros((batch_size, self.N), device=self.device), torch.ones(self.N, device=self.device) * theta['u_M'], -k_M])
        weight_alpha = torch.stack([A0, A1, A2]).permute((2, 3, 0, 1)) # (B, N, 3, 3)
        bias_alpha = torch.stack([self.i_S, self.i_D, torch.zeros(self.N, device=self.device)]).T # (N, 3)
        assert weight_alpha.shape == (batch_size, self.N, self.state_dim, self.state_dim)
        assert bias_alpha.shape == (self.N, self.state_dim)

        # Diffusion params
        if self.diffusion_type == 'C':
            weight_beta = torch.zeros((batch_size, self.N, self.state_dim, self.state_dim), device=self.device)
            bias_beta = torch.cat([theta['c_SOC'],
                                   theta['c_DOC'],
                                   theta['c_MBC']], dim=-1).to(self.device)
            bias_beta = bias_beta.unsqueeze(-2) * torch.ones((1, self.N, 1), device=self.device)        # (B, T, 3)
        elif self.diffusion_type == 'SS':
            weight_beta = torch.diag_embed(torch.stack([theta['s_SOC'],
                                                        theta['s_DOC'],
                                                        theta['s_MBC']], dim=-1)).to(self.device)
            weight_beta = weight_beta * torch.ones((1, self.N, 1, 1), device=self.device) # (B, T, 3, 3)
            bias_beta = torch.zeros((batch_size, self.N, self.state_dim), device=self.device)
            
        else:
            raise ValueError("Unknown diffusion type")
        #print(weight_beta.shape, bias_beta.shape)
        assert weight_beta.shape == (batch_size, self.N, self.state_dim, self.state_dim)
        assert bias_beta.shape == (batch_size, self.N, self.state_dim)

        # Observation params
        num_obs = len(self.times) #T//obs_every + 1
        if self.obs_CO2: # u b c d -> c d u b

            C0 = torch.eye(self.state_dim, device=self.device).unsqueeze(0) * torch.ones((batch_size, num_obs, 1, 1), device=self.device) # (N, 3, 3)
            C1 = torch.stack([(1 - theta['a_SD']) * k_S,
                              (1 - theta['a_DS']) * k_D,
                              (1 - theta['a_M']) * k_M], axis=-1).unsqueeze(-2) # (B, N, 1, 3) 
            self.weight_obs = torch.cat((C0, C1), dim=-2) # (B, num_obs, 4, 3)

        return weight_alpha, bias_alpha, weight_beta, bias_beta

    def calc_drift(self, x, weight_alpha, bias_alpha): # alpha == (B, T-1, D, D)
        # x.shape == (num_samples, B, T, D) or (num_samples, B, D)
        # weight_alpha.shape == (B, T, D, D) or (B, D, D)
        # bias_alpha.shape == (T, D) or (D, )
        return torch.matmul(weight_alpha, x.unsqueeze(-1)).squeeze(-1) + bias_alpha # (num_samples, B, T, D)
    
    def calc_diffusion(self, x, weight_beta, bias_beta):
        # weight_beta.shape == (B, T, D, D) or (B, D, D)
        # bias_beta.shape == (B, T, D) or (B, D)
        #print(x.shape, weight_beta.shape, bias_beta.shape)
        beta = torch.matmul(weight_beta, x.unsqueeze(-1)).squeeze(-1) + bias_beta
        #return torch.clamp(beta, min=1e-6, max=None)
        return straight_through(torch.clamp, beta, min=1e-8, max=None)

    def get_obs_sd(self, theta):
        return torch.tensor(self.obs_error_scale).to(self.device)

    def sample(self, num_samples, theta=None, obs=False):
        # Sample theta
        out = []
        if theta is None:
            theta = self.p_theta.sample((num_samples, )).to(self.device) # (num_samples, num_params)
            out.append(theta)

        theta_dict = {self.param_names[i]: theta[:, i].unsqueeze(-1) for i in range(len(self.param_names))}
        weight_alpha, bias_alpha, weight_beta, bias_beta = self.calc_params(theta_dict)

        # Sample x_0
        x = torch.zeros((num_samples, self.N, self.state_dim), device=self.device)
        x_dist = D.transformed_distribution.TransformedDistribution(self.p_x0, self.transform)
        x_prev = x_dist.sample((num_samples, )).to(self.device)
        x[:, 0, :] = x_prev

        # Sample x_t
        for t in range(1, self.N):
            alpha = self.calc_drift(x_prev, weight_alpha[:, t], bias_alpha[t])
            beta = self.calc_diffusion(x_prev, weight_beta[:, t], bias_beta[:, t])
            loc = x_prev + alpha*self.dt
            scale = torch.sqrt(beta*self.dt)
            #print(loc.shape, scale.shape)
            x_base = D.normal.Normal(loc=loc, scale=scale)
            x_dist = D.transformed_distribution.TransformedDistribution(x_base, self.transform)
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
        weight_alpha, bias_alpha, weight_beta, bias_beta = self.calc_params(theta_dict)
        # weight_alpha.shape == (B, T, state_dim, state_dim)
        # bias_alpha.shape == (T, state_dim)
        # weight_beta.shape == (state_dim, state_dim)
        # bias_beta.shape == (B, state_dim)
        # weight_obs.shape == (num_obs, obs_dim, state_dim)

        alpha = self.calc_drift(x[..., :-1, :], weight_alpha[..., 1:, :, :], bias_alpha[1:, :])  # (num_samples, B, T-1, state_dim)
        beta = self.calc_diffusion(x[..., :-1, :], weight_beta[..., 1:, :, :], bias_beta[..., 1:, :])                       # (num_samples, B, T-1, state_dim)
        loc = x[..., :-1, :] + alpha * self.dt
        scale = torch.sqrt(beta * self.dt)
        x_base = D.normal.Normal(loc=loc, scale=scale)
        p_x = D.transformed_distribution.TransformedDistribution(x_base, self.transform)

        # Compute log p(x|theta) = log p(x_1:T|x0, theta) + log p(x0|theta)
        log_prob = p_x.log_prob(x[..., 1:, :]).sum((-1, -2))        # log p(x_1:T|x0, theta) (num_samples, B)
        log_prob += self.p_x0.log_prob(x[..., 0, :]).sum(-1)        # log p(x0|theta) (num_samples, B)

        #print('log p(x)', p_x.log_prob(x[..., 1:, :]).mean((0, 1, 2)))

        return log_prob #, weight_alpha, bias_alpha #, weight_obs # log_obs.shape == scalar

    def obs_log_prob(self, x, y, y_idx, theta): # log p(y|x, theta)
        loc_y = torch.matmul(self.weight_obs[:,::self.obs_every], x[..., ::self.obs_every, :].unsqueeze(-1)).squeeze(-1) # (num_obs, obs_dim)

        sigma_y = self.get_obs_sd(theta)
        scale_y = sigma_y if self.fix_obs_scale else loc_y * sigma_y # (batch_size, num_obs, state_dim)

        p_y_base = D.normal.Normal(loc=loc_y, scale=scale_y) # (num_samples, batch_size, num_obs, obs_dim)
        p_y = D.transformed_distribution.TransformedDistribution(p_y_base, self.transform)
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
