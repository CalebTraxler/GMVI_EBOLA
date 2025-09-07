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

    def forward(self, query_in, key_in, value, obs_idx=None):
        batch_size, T, hidden_dim = query_in.shape
        query = self.query_mat(query_in)
        key = self.key_mat(key_in)

        if self.timestep_classification:
            # we want T x B x hidden_dim and T x M x hidden_dim
            query = query.swapaxes(0,1)
            key = key.swapaxes(0,1)

            weights = query.matmul(key.mT)/torch.sqrt(torch.tensor(hidden_dim, dtype=query.dtype, device=query.device)) # T x B x M
            weights = torch.softmax(weights, -1).permute(1,2,0).unsqueeze(-1) # B x M x T x 1
            mu = (weights * prior_samples).sum(-3) # B x T x D
        else:
            query = query.reshape(-1, T * hidden_dim) # B x T
            key = key.reshape(-1, T * hidden_dim) # M x T
            if obs_idx is not None:
                scaling_factor = T * obs_idx.sum(-1, keepdims=True)
                scaling_factor = scaling_factor.to(dtype=query.dtype)
            else:
                scaling_factor = torch.tensor(T * hidden_dim, dtype=query.dtype, device=query.device)
            weights = query.matmul(key.T)/torch.sqrt(scaling_factor) # B x M
        self.weights = weights.detach()
        self.values = value.detach()
        return weights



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
        return x + self.pe[:x.shape[1]].swapaxes(0,1)

class MultiLayerPerceptron(nn.Module):
    def __init__(self, n_layers, n_in, n_units, connection_type='sequential', activation='elu',
                 batch_norm=False, layer_norm=False, weight_norm=False, dropout=False, filter_size=None,
                 conv=False, transformer=False, weight_init=nn.init.uniform_, bias_init=nn.init.uniform_):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.connection_type = connection_type
        if transformer:
            self.pe = PositionalEncoding(n_units)

        for i in range(n_layers):
            if (i > 0) and transformer:
                layer = torch.nn.TransformerEncoderLayer(n_units, nhead=4, dropout=0.0, 
                                                         activation=activation, batch_first=True)
            elif (i > 0) and conv:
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
                    if hasattr(self, 'pe'):
                        x = self.pe(x)
                else:
                    x = x + layer(x)
            else:
                raise NotImplementedError

        return x