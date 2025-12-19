import torch
import pandas as pd

def compute_supervised_loss(u_pred_flat, u_true, multiplier=10.0):
    diff = u_pred_flat - u_true
    weights = torch.ones_like(diff)
    weights[1::2] = multiplier # Apply multiplier to u_y components
    weighted_diff = diff * weights
    return torch.norm(weighted_diff, p=2) ** 2


def compute_residual_loss(K, f, u_pred):
    u_flat = u_pred.view(-1, 1)
    f_vec = f.view(-1, 1)

    if torch.isnan(u_flat).any():
        raise ValueError("Model is producing NaNs in displacements")

    if torch.isnan(K).any() or torch.isnan(f_vec).any():
        raise ValueError("K or f contains NaNs")
    residual = torch.matmul(K, u_flat) - f_vec
    weights = torch.ones_like(residual)
    weights[1::2] = 10.0

    weighted_residual = residual * weights
    loss = torch.norm(weighted_residual, p=2)
    return loss
   

def compute_dirichlet_loss(u_pred, bc_targets):
    node_indices, dof_indices, target_values = bc_targets
    predicted_values = u_pred[node_indices, dof_indices]
    return torch.norm(predicted_values - target_values, p=2) ** 2
