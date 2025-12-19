import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv

class MinMaxNormalizer(nn.Module):
    def __init__(self, min_vals, max_vals):
        super().__init__()
        self.register_buffer('min_vals', torch.tensor(min_vals, dtype=torch.float64))
        self.register_buffer('max_vals', torch.tensor(max_vals, dtype=torch.float64))

    def forward(self, x):
        return 2.0 * (x - self.min_vals) / (self.max_vals - self.min_vals) - 1.0

    def denormalize(self, x_norm):
        return 0.5 * (x_norm + 1.0) * (self.max_vals - self.min_vals) + self.min_vals

class DirichletBCEnforcer(nn.Module):
    def __init__(self, axis, target_value, tol, enforced_displacement):
        super().__init__()
        self.axis = axis
        self.target_value = target_value
        self.tol = tol
        self.enforced_displacement = enforced_displacement

    def forward(self, u_pred, x_coords):
        coord_values = x_coords[:, self.axis]
        raw_mask = ((coord_values >= self.target_value - self.tol) &
                    (coord_values <= self.target_value + self.tol)).unsqueeze(1).double().to(u_pred.device)

        mask = torch.zeros_like(u_pred)
        enforced_tensor = torch.zeros_like(u_pred)

        for i, val in enumerate(self.enforced_displacement):
            if val is not None:
                mask[:, i] = raw_mask[:, 0]
                enforced_tensor[:, i] = val * raw_mask[:, 0]

        inv_mask = 1.0 - mask
        return u_pred * inv_mask + enforced_tensor

class PIGNN_NNConv(nn.Module):
    def __init__(self,
                 in_channels,
                 edge_feat_dim,
                 layer_dims,
                 out_channels=2,
                 activation='tanh',
                 input_min=[0.0, 0.0],
                 input_max=[0.1, 0.02],
                 output_min=[0.0, -2e-5],
                 output_max=[5e-5, 2e-5],
                 bc_enforcer=None):
        super().__init__()

        self.input_norm = MinMaxNormalizer(input_min, input_max)
        self.output_norm = MinMaxNormalizer(output_min, output_max)
        self.bc_enforcer = bc_enforcer

        self.activation_fn = torch.tanh if activation == 'tanh' else F.relu
        activation_module = nn.Tanh() if activation == 'tanh' else nn.ReLU()

        dims = [in_channels] + layer_dims + [out_channels]
        self.convs = nn.ModuleList()

        for i in range(len(dims) - 1):
            d_in = dims[i]
            d_out = dims[i + 1]
            d_out_flat = d_out * d_in  # Correctly compute flattened filter size

            # edge_net = nn.Sequential(
            #     nn.Linear(edge_feat_dim, 64),
            #     activation_module,
            #     nn.Linear(64, 128),
            #     activation_module,
            #     nn.Linear(128, d_out_flat)
            # )
            edge_net = nn.Sequential(
                    nn.Linear(edge_feat_dim, 64),
                    activation_module,
                    nn.Linear(64, 128),
                    activation_module,
                    nn.Linear(128, 256),
                    activation_module,
                    nn.Linear(256, d_out_flat)
                )


            conv = NNConv(d_in, d_out, edge_net, aggr='mean')
            self.convs.append(conv)

    def forward(self, x, edge_index, edge_attr):
        # Normalize x and y coordinates
        x_coords = x[:, :2]
        x_features = x.clone()
        x_features[:, :2] = self.input_norm(x_coords)

        # Apply NNConv layers
        for i, conv in enumerate(self.convs):
            x_features = conv(x_features, edge_index, edge_attr)
            if i < len(self.convs) - 1:
                x_features = self.activation_fn(x_features)

        # Apply tanh at output for normalized range
        x_features = torch.tanh(x_features)

        # Apply Dirichlet BC enforcer in normalized space
        if self.bc_enforcer:
            if isinstance(self.bc_enforcer, list):
                for bc in self.bc_enforcer:
                    x_features = bc(x_features, self.input_norm(x_coords))
            else:
                x_features = self.bc_enforcer(x_features, self.input_norm(x_coords))

        # Finally, denormalize to get physical displacements
        return self.output_norm.denormalize(x_features)
