import torch
from torch import nn
import numpy as np

class Dense(nn.Module):
    def __init__(self, n_in, n_out, activation=None, batch_norm=False, layer_norm=False, weight_norm=False, dropout=False,
                 weight_init=nn.init.eye_, bias_init=nn.init.zeros_, val_init=None):
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)
        self.bn = None
        self.ln = None
        self.dropout = None

        if batch_norm:
            self.bn = nn.BatchNorm1d(n_out, momentum=0.99)
        if layer_norm:
            self.ln = nn.InstanceNorm1d(n_out)
        if weight_norm:
            raise NotImplementedError

        if activation is None:
            self.activation = None
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'softplus':
            self.activation = nn.Softplus()
        elif activation == 'softmax':
            self.activation = nn.Softmax(dim=-1)
        else:
            raise NotImplementedError

        if dropout:
            raise NotImplementedError

        weight_init(self.linear.weight)
        bias_init(self.linear.bias)
        if batch_norm:
            nn.init.normal_(self.bn.weight)
            nn.init.zeros_(self.bn.bias)

    def forward(self, x): # x.shape == (*, n_in)
        x = self.linear(x)
        if self.activation:
            x = self.activation(x)
        if self.bn:
            x = self.bn(x.permute(0, 2, 1)).permute(0, 2, 1)
        if self.ln:
            x = self.ln(x)
        if self.dropout:
            x = self.dropout(x)
        return x

class Conv(nn.Module):
    def __init__(self, n_in, n_out, filter_size, activation=None, batch_norm=False, layer_norm=False, 
                 weight_norm=False, dropout=False, weight_init=nn.init.eye_, bias_init=nn.init.zeros_):
        super().__init__()
        self.conv = nn.Conv1d(n_in, n_out, filter_size, stride=1, padding=int(np.floor((filter_size - 1)/2)))
        self.bn = None
        self.ln = None
        self.dropout = None

        if batch_norm:
            self.bn = nn.BatchNorm1d(n_out)
        if layer_norm:
            self.ln = nn.InstanceNorm1d(n_out)
        if weight_norm:
            raise NotImplementedError

        if activation is None:
            self.activation = None
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'softplus':
            self.activation = nn.Softplus()
        elif activation == 'softmax':
            self.activation = nn.Softmax(dim=-1)
        else:
            raise NotImplementedError

        if dropout:
            raise NotImplementedError

        weight_init(self.conv.weight)
        bias_init(self.conv.bias)
        if batch_norm:
            nn.init.constant_(self.bn.weight, 1.)
            nn.init.constant_(self.bn.bias, 0.)

    def forward(self, x):
        x = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)
        if self.activation:
            x = self.activation(x)
        if self.bn:
            x = self.bn(x.permute(0, 2, 1)).permute(0, 2, 1)
        if self.ln:
            x = self.ln(x)
        if self.dropout:
            x = self.dropout(x)
        return x


class XAttention(nn.Module):
    def __init__(self, dim, timestep_classification=False):
        super().__init__()
        self.query_mat = nn.Linear(dim, dim, bias=False) # maybe bias = true??
        self.key_mat = nn.Linear(dim, dim, bias=False) # maybe bias = true??
        self.timestep_classification = timestep_classification

    def forward(self, query_in, key_in, value):
        batch_size, T, hidden_dim = query_in.shape
        query = self.query_mat(query_in)
        key = self.key_mat(key_in)

        if self.timestep_classification:
            # we want T x B x hidden_dim and T x M x hidden_dim
            query = query.swapaxes(0,1)
            key = key.swapaxes(0,1)

            weights = query.matmul(key.mT)/torch.sqrt(torch.tensor(hidden_dim, device=query.device)) # T x B x M
            weights = torch.softmax(weights, -1).permute(1,2,0).unsqueeze(-1) # B x M x T x 1
            mu = (weights * prior_samples).sum(-3) # B x T x D
        else:
            query = query.reshape(-1, T * hidden_dim) # B x T
#             query = query.reshape(-1, 1, T * hidden_dim) # B x 1 x T
            key = key.reshape(-1, T * hidden_dim) # M x T
#             weights = -((query - key) **2).mean(-1) # B x M
            weights = query.matmul(key.T)/torch.sqrt(torch.tensor(T * hidden_dim, device=query.device)) # B x M
            mu = (torch.softmax(weights, -1).unsqueeze(-1).unsqueeze(-1) * value).sum(-3) # B x M and M x T x D -> B x T x D
        self.weights = weights.detach()
        self.values = value.detach()
        return mu, weights



class NewArchitecture(nn.Module):
    def __init__(self, n_layers, n_in_x, n_in_y, n_units, connection_type='sequential', activation='elu',
                 batch_norm=False, layer_norm=False, weight_norm=False, dropout=False, weight_init=nn.init.uniform_, bias_init=nn.init.uniform_):
        super().__init__()
        self.layers_x = nn.ModuleList([])
        self.layers_y = nn.ModuleList([])
        self.connection_type = connection_type

        if connection_type == 'residual':
            self.initial_dense_x = Dense(n_in_x, n_units)
            self.initial_dense_y = Dense(n_in_y, n_units)
            n_in_x = n_units
            n_in_y = 2*n_units

        for i in range(n_layers):
            layer_x = Dense(n_in_x, n_units, activation=activation, batch_norm=batch_norm, layer_norm=layer_norm, weight_norm=weight_norm, dropout=dropout,
                            weight_init=weight_init, bias_init=bias_init)
            layer_y = Dense(n_in_y, n_units, activation=activation, batch_norm=batch_norm, layer_norm=layer_norm, weight_norm=weight_norm, dropout=dropout,
                            weight_init=weight_init, bias_init=bias_init)
            self.layers_x.append(layer_x)
            self.layers_y.append(layer_y)

            n_in_x = n_units
            n_in_y = 2*n_units

    def forward(self, x, y, y_idx):
        if self.connection_type == 'residual':
            x = self.initial_dense_x(x) # (B, T, H)
            y = self.initial_dense_y(y) # (B, num_obs, H)

        for i, (layer_x, layer_y) in enumerate(zip(self.layers_x, self.layers_y)):
            # Prior network
            if self.connection_type == 'sequential':
                x = layer_x(x)
            elif self.connection_type == 'residual':
                x = x + layer_x(x)
            else:
                raise NotImplementedError

            # Observation network
            batch_size, num_obs, _ = y.shape
            batch_idx = torch.arange(batch_size, dtype=torch.int).unsqueeze(-1) * torch.ones(num_obs, dtype=torch.int)
            y_cat = torch.cat((x[batch_idx, y_idx], y), dim=-1) # (B, T, 2H)
            if self.connection_type == 'sequential':
                y = layer_y(y_cat)       # (B, T, H)
            elif self.connection_type == 'residual':
                y = y + layer_y(y_cat)

        return x, y

class MultiLayerPerceptron(nn.Module):
    def __init__(self, n_layers, n_in, n_units, connection_type='sequential', activation='elu',
                 batch_norm=False, layer_norm=False, weight_norm=False, dropout=False, filter_size=None,
                 conv=False, weight_init=nn.init.uniform_, bias_init=nn.init.uniform_):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.connection_type = connection_type

        for i in range(n_layers):
            if (i > 0) and conv:
                layer = Conv(n_in, n_units, filter_size, activation=activation, batch_norm=batch_norm, 
                             layer_norm=layer_norm, weight_norm=weight_norm, dropout=dropout,
                             weight_init=weight_init, bias_init=bias_init)
            else:
                layer = Dense(n_in, n_units, activation=activation, batch_norm=batch_norm, 
                              layer_norm=layer_norm, weight_norm=weight_norm, dropout=dropout,
                              weight_init=weight_init, bias_init=bias_init)
            self.layers.append(layer)
            n_in = n_units

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if self.connection_type == 'sequential':
                x = layer(x)
            elif self.connection_type == 'residual':
                if i == 0:
                    x = layer(x)
                else:
                    x = x + layer(x)
            else:
                raise NotImplementedError

        return x

class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Arguments:
            x: Tensor, shape ``[seq_len, batch_size, embedding_dim]``
        """
        return x + self.pe[:x.size(0)]

class MultiLayerAttention(nn.Module):
    def __init__(self, n_layers, n_in, n_units, connection_type='sequential', activation='elu',
                 batch_norm=False, layer_norm=False, weight_norm=False, dropout=False, weight_init=nn.init.uniform_, bias_init=nn.init.uniform_):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.connection_type = connection_type

        # first layer
        layer = Dense(n_in, n_units, activation=activation, batch_norm=batch_norm, layer_norm=layer_norm, weight_norm=weight_norm, dropout=dropout, weight_init=weight_init, bias_init=bias_init)
        self.layers.append(layer)
        n_in = n_units

        self.pe = PositionalEncoding(n_units)

        for i in range(1,n_layers):
            layer = torch.nn.TransformerEncoderLayer(n_units, 4, activation=activation, batch_first=True)
            self.layers.append(layer)
            n_in = n_units

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if self.connection_type == 'sequential':
                x = layer(x)
            elif self.connection_type == 'residual':
                if i == 0:
                    x = layer(x)
                    x = self.pe(x)
                else:
                    x = layer(x)
            else:
                raise NotImplementedError

        return x

class MultiLayerConv(nn.Module):
    def __init__(self, n_layers, n_in, n_units, filter_size, connection_type='sequential', activation='elu',
                 batch_norm=False, layer_norm=False, weight_norm=False, dropout=False):
        super().__init__()
        assert connection_type == 'sequential', "Only 'sequential' connection type is currently supported"

        self.layers = nn.ModuleList([])
        self.connection_type = connection_type

        for _ in range(n_layers):
            layer = Conv(n_in, n_units, filter_size, activation=activation, batch_norm=batch_norm, layer_norm=layer_norm, weight_norm=weight_norm, dropout=dropout)
            self.layers.append(layer)

            if connection_type == 'sequential':
                n_in = n_units
            else:
                raise NotImplementedError

    def forward(self, x):
        for layer in self.layers:
            if self.connection_type == 'sequential':
                x = layer(x)
            else:
                raise NotImplementedError

        return x

class Encoder(nn.Module):
    def __init__(self, n_layers, n_dynamic_features, n_units, state_dim, posterior,
                 features=None, tau=0, filter_size=3, network_type='MultiLayerPerceptron',
                 connection_type='sequential', activation='elu', batch_norm=False, layer_norm=False, weight_norm=False, dropout=False):
        super().__init__()
        print(network_type, tau, filter_size, connection_type, activation, batch_norm, layer_norm, weight_norm, dropout)
        self.tau = tau
        self.features = features # (T, n_static_features) or None
        n_static_features = self.features.shape[-1] if self.features is not None else 0
        n_in = n_static_features + (2*tau+1) * n_dynamic_features # total number of input features
        print(n_in, n_static_features, n_dynamic_features)

        if network_type == 'MultiLayerPerceptron':
            self.network = MultiLayerPerceptron(n_layers, n_in, n_units, connection_type=connection_type, activation=activation, batch_norm=batch_norm, layer_norm=layer_norm, weight_norm=weight_norm, dropout=dropout)
            self.out_loc = Dense(n_units, state_dim)
            self.out_scale = Dense(n_units, state_dim * state_dim)
            self.out_dynamics = Dense(n_units, state_dim * state_dim)
        elif network_type == 'MultiLayerConv':
            self.network = MultiLayerConv(n_layers, n_in, n_units, filter_size, connection_type=connection_type, activation=activation, batch_norm=batch_norm, layer_norm=layer_norm, weight_norm=weight_norm, dropout=dropout)
            self.out_loc = Conv(n_units, state_dim, filter_size)
            self.out_scale = Conv(n_units, state_dim * state_dim, filter_size)
            self.out_dynamics = Conv(n_units, state_dim * state_dim, filter_size)
        else:
            raise NotImplementedError
        self.network_type = network_type
        
        self.posterior = posterior
        self.state_dim = state_dim
        self.univariate = state_dim == 1
    
    def forward(self, idx=None, eps=1e-8):
        x = self.get_encoder_input(idx) # (T, n_features)
        if self.network_type == 'MultiLayerPerceptron':
            h = self.network(x) # (T, n_units)
            loc = self.out_loc(h) # (T, state_dim)
            scale = self.out_scale(h) # (T, state_dim * state_dim)
            dynamics = self.out_dynamics(h) # (T, state_dim * state_dim)
        elif self.network_type == 'MultiLayerConv':
            x = x.T.unsqueeze(0) # (1, n_features, T)
            h = self.network(x) # (1, n_units, T)
            loc = self.out_loc(h).squeeze(0).T # (1, state_dim, T) > (T, state_dim)
            scale = self.out_scale(h).squeeze(0).T # (1, state_dim * state_dim, T) > (T, state_dim * state_dim)
            dynamics = self.out_dynamics(h).squeeze(0).T # (1, state_dim * state_dim, T) > (T, state_dim * state_dim)
        
        #print('h', torch.all(torch.isfinite(h)))
        #print('loc', torch.all(torch.isfinite(loc)))
        #print('scale', torch.all(torch.isfinite(scale)))
        #print('dynamics', torch.all(torch.isfinite(dynamics)))
        
        if self.univariate:
            self.posterior.loc = loc.reshape(-1) # (T, )
            self.posterior.loc.retain_grad()
            
            self.posterior.unconstrained_scale = torch.clamp(scale.reshape(-1), -15., 15.)
            #print(self.posterior.unconstrained_scale)
            self.posterior.unconstrained_scale.retain_grad()
            #self.posterior.scale = scale.reshape(-1) + eps
            #print('update scale (unconstrained)', self.posterior.unconstrained_scale)
            #self.posterior.scale.retain_grad()
            
            self.posterior.dynamics = dynamics.reshape(-1)
            self.posterior.dynamics.retain_grad()
            # Not necessary to call self.posterior.(param).grad.zero_()
            # bc when we update self.posterior.(param) = ..., we clear the grad as well,
            # so calling .zero_() would result in an error: 'NoneType' object has no attribute 'zero_'
        else:
            self.posterior.loc = loc
            self.posterior.loc.retain_grad()
            
            # TODO: Only compute the lower triangular portion of the last two dims
            self.posterior.unconstrained_scale_tril = scale.reshape((-1, self.state_dim, self.state_dim))
            self.posterior.unconstrained_scale_tril.retain_grad()
            
            self.posterior.dynamics = dynamics.reshape((-1, self.state_dim, self.state_dim))
            self.posterior.dynamics.retain_grad()

    def get_encoder_input(self, idx=None):
        if self.univariate:
            # Clip gradients
            nn.utils.clip_grad_norm_(self.state_parameters(), 5.0) #, error_if_nonfinite=True

            # Gradient wrt variational parameters
            grad_loc = self.posterior.loc.grad.detach() # (T, )
            grad_scale = self.posterior.unconstrained_scale.grad.detach() # (T, )
            #grad_scale = self.posterior.scale.grad.detach() # (T, )
            #print('scale (unconstrained) grad', grad_scale)
            grad_dynamics = self.posterior.dynamics.grad.detach() # (T, )

            # Variational parameters
            loc = self.posterior.loc.detach()
            scale = self.posterior.unconstrained_scale.detach()
            #scale = self.posterior.scale.detach()
            dynamics = self.posterior.dynamics.detach()
            
            # Concatenate features for time t
            features = torch.stack((grad_loc, grad_scale, grad_dynamics, loc, scale, dynamics), -1) # (T, n_features)

            # Combine features from time range t-tau:t+tau
            n_features = features.shape[1]
            pad = torch.zeros((self.tau, n_features))
            padded_features = torch.cat((pad, features, pad), 0) # (T+2*tau, n_features)
            tmp = []
            for i in range(2*self.tau + 1):
                tmp.append(padded_features[i:self.posterior.T+i, :]) # (T, n_features) each

            # Add static features (e.g. observations)
            if self.features is not None:
                static_features = self.features[idx] if idx is not None else self.features
                tmp.append(static_features)
            
            expanded_features = torch.cat(tmp, -1) # (T, n_tot_features)
            #print(expanded_features, features)
            #assert expanded_features.shape == features.shape and torch.all(expanded_features == features)

        else:
            raise NotImplementedError
            #self.posterior.unconstrained_scale_tril.grad.detach() # only the tril
            #self.posterior.unconstrained_scale_tril.detach()

        return expanded_features

    def parameters(self):
        parameters = []
        parameters.extend(list(self.network.parameters()))
        parameters.extend(list(self.out_loc.parameters()))
        parameters.extend(list(self.out_scale.parameters()))
        parameters.extend(list(self.out_dynamics.parameters()))
        return parameters

    def state_parameters(self):
        if self.univariate:
            return [self.posterior.loc, self.posterior.unconstrained_scale, self.posterior.dynamics]
        else:
            return [self.posterior.loc, self.posterior.unconstrained_scale_tril, self.posterior.dynamics]

    def set_not_trainable_state(self):
        self.posterior.loc.requires_grad = False
        if self.univariate:
            self.posterior.unconstrained_scale.requires_grad = False
            #self.posterior.scale.requires_grad = False
        else:
            self.posterior.unconstrained_scale_tril.requires_grad = False
        self.posterior.dynamics.requires_grad = False
    