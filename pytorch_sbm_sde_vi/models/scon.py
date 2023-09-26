import torch
import numpy as np
import pandas as pd
from torch import distributions as D
from models import Model
from advi_natgrad import IdentityTransform
from TruncatedNormal import *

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
    def __init__(self, T, dt, obs_error_scale, x0_error_scale, temp_ref, temp_rise, diffusion_type, obs_CO2=True):
        self.obs_error_scale = obs_error_scale
        self.x0_error_scale = x0_error_scale
        self.temp_ref = temp_ref
        self.temp_rise = temp_rise
        self.diffusion_type = diffusion_type
        self.obs_CO2 = obs_CO2
        obs_dim = 4 if self.obs_CO2 else 3
        super().__init__(T, dt, state_dim=3, obs_dim=obs_dim, transform=IdentityTransform()) #SoftplusInvTransform(1.0)

        self.times = torch.linspace(0, T, self.N)
        self.i_S = self.calc_i_S()
        self.i_D = self.calc_i_D()
        self.temps = self.calc_temps()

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

    def sample(self, num_samples, theta, obs_idx=None, obs_every_rate=None, obs_error_scale=None, p_x0=None):
        if p_x0 is None:
            assert self.p_x0 is not None
        else:
            self.p_x0 = p_x0

        k_S, k_D, k_M = self.calc_k(theta, self.temps)

        x = torch.zeros((num_samples, self.N, self.state_dim))
        x_prev = self.p_x0.sample((num_samples, ))
        x[:, 0, :] = x_prev
        for t in range(1, self.N):
            loc = x_prev + self.alpha(x_prev, theta, self.i_S[t], self.i_D[t], k_S[t], k_D[t], k_M[t]) * self.dt
            scale = self.beta(x_prev, theta) * math.sqrt(self.dt)
            x_prev = TruncatedNormal(loc=loc, scale=scale, a=0, b=float('inf')).sample()
            x[:, t, :] = x_prev

        if obs_idx is not None:
            self.obs_idx = obs_idx
        elif obs_every_rate is not None:
            # Generate observation times ~ Poisson
            dist = D.poisson.Poisson(torch.tensor(obs_every_rate))
            tmp = dist.sample((num_samples, self.T)).cumsum(dim=-1)
            self.obs_times = [row[row < self.T].long() for row in tmp]
            self.obs_idx = [(row / self.dt).long() for row in self.obs_times]
        else:
            self.obs_idx = None

        if self.obs_idx is not None:
            if self.obs_CO2:
                CO2 = self.calc_CO2(x, None, theta).unsqueeze(-1) # (num_samples, T, 1)
                x = torch.cat((x, CO2), dim=-1) # (num_samples, T, obs_dim)
            self.obs_scale = obs_error_scale * x.mean((0, 1)) # (obs_dim, )

            # Sample y
            y = []
            for i, y_idx in enumerate(self.obs_idx):
                p_y = D.normal.Normal(loc=x[i, y_idx, :], scale=self.obs_scale)
                y.append(p_y.sample()) # (num_obs, obs_dim)

            return x, y, self.obs_idx
        else:
            return x # (batch_size, T, state_dim)

    def calc_k(self, theta, temps):
        k_S = arrhenius_temp_dep(theta['k_S_ref'], temps, theta['Ea_S'], self.temp_ref) #Apply vectorized temperature-dependent transformation to k_S_ref.
        k_D = arrhenius_temp_dep(theta['k_D_ref'], temps, theta['Ea_D'], self.temp_ref) #Apply vectorized temperature-dependent transformation to k_D_ref.
        k_M = arrhenius_temp_dep(theta['k_M_ref'], temps, theta['Ea_M'], self.temp_ref) #Apply vectorized temperature-dependent transformation to k_M_ref.
        return k_S, k_D, k_M

    def calc_CO2(self, x, y_idx, theta): # a set of x samples associated with a single obs sequence y
        if y_idx is None: y_idx = torch.arange(self.N)
        SOC, DOC, MBC = [tmp.squeeze(-1) for tmp in torch.chunk(x[:, y_idx, :], self.state_dim, -1)]
        k_S, k_D, k_M = self.calc_k(theta, self.temps[y_idx])
        CO2 = (k_S * SOC * (1 - theta['a_SD'])) + (k_D * DOC * (1 - theta['a_DS'])) + (k_M * MBC * (1 - theta['a_M']))
        return CO2 # (num_samples, num_obs)

    def alpha(self, x, theta, i_S, i_D, k_S, k_D, k_M):
        # x.shape == (batch_size, T, state_dim) or (batch_size, T - 1, state_dim) or (batch_size, state_dim)
        SOC, DOC, MBC = [tmp.squeeze(-1) for tmp in torch.chunk(x, self.state_dim, -1)]

        #Drift is calculated.
        drift_SOC = i_S + theta['a_DS'] * k_D * DOC + theta['a_M'] * theta['a_MSC'] * k_M * MBC - k_S * SOC
        drift_DOC = i_D + theta['a_SD'] * k_S * SOC + theta['a_M'] * (1 - theta['a_MSC']) * k_M * MBC - (theta['u_M'] + k_D) * DOC
        drift_MBC = theta['u_M'] * DOC - k_M * MBC
        drift_list = [drift_SOC, drift_DOC, drift_MBC]

        #Compute CO2.
        #CO2 = (k_S_full * SOC_full * (1 - theta['a_SD'])) + (k_D_full * DOC_full * (1 - theta['a_DS'])) + (k_M_full * MBC_full * (1 - theta['a_M']))

        return torch.stack(drift_list, -1) #, CO2 # (batch_size, N-1, state_dim), (batch_size, N, 1)

    def beta(self, x, theta, diffusion_matrix=False):
        if self.diffusion_type == 'C':
            diffusion_SOC = theta['c_SOC']
            diffusion_DOC = theta['c_DOC']
            diffusion_MBC = theta['c_MBC']
        elif self.diffusion_type == 'SS':
            print('SS diffusion')
            SOC, DOC, MBC = torch.chunk(x, self.state_dim, -1)
            diffusion_SOC = SOC * theta['s_SOC']
            diffusion_DOC = DOC * theta['s_DOC']
            diffusion_MBC = MBC * theta['s_MBC']

        diffusion_list = [diffusion_SOC, diffusion_DOC, diffusion_MBC]
        #diffusion_sqrt = torch.sqrt(LowerBound.apply(torch.cat(torch.atleast_1d(diffusion_list), -1), 1e-8))
        diffusion_sqrt = torch.sqrt(torch.cat(torch.atleast_1d(diffusion_list), -1))
    
        if diffusion_matrix:
            return torch.diag_embed(diffusion_sqrt) # (batch_size, 1 or N-1, state_dim, state_dim)
        else:
            return diffusion_sqrt # (batch_size, 1 or N-1, state_dim)

    def sde_log_prob(self, x, theta): # log p(x|theta)
        # x.shape == (batch_size, T, state_dim), theta.shape == (batch_size, num_params)
        k_S, k_D, k_M = self.calc_k(theta, self.temps[1:])

        alpha = self.alpha(x[:, :-1, :], theta, self.i_S[1:], self.i_D[1:], k_S, k_D, k_M)
        beta = self.beta(x[:, :-1, :], theta) # (state_dim, ) if SCON-C
        loc = x[:, :-1, :] + alpha * self.dt
        scale = beta * math.sqrt(self.dt)
        p_x = D.normal.Normal(loc=loc, scale=scale)

        # Compute log p(x|theta) = log p(x_1:T|x0, theta) + log p(x0|theta)
        ll = p_x.log_prob(x[:, 1:, :]).sum((-2, -1))     # log p(x_1:T|x0, theta)
        ll += self.p_x0.log_prob(x[:, 0, :]).sum(-1)     # log p(x0|theta)

        return ll

    def obs_log_prob(self, x, y, y_idx, theta): # log p(y|x, theta)
        if self.obs_CO2:
            CO2 = self.calc_CO2(x, y_idx, theta) # (num_samples, num_obs)
            loc = torch.cat((x[:, y_idx, :], CO2.unsqueeze(-1)), -1) # (num_samples, num_obs, obs_dim)
        else:
            loc = x[:, y_idx, :]
        p_y = D.normal.Normal(loc=loc, scale=self.obs_scale)
        return p_y.log_prob(y).sum((-2, -1)) # y.shape == (num_obs, obs_dim), return (num_samples, )
