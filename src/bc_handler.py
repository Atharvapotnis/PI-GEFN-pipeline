# src/bc_handler.py

import pandas as pd
import torch


def load_dirichlet_bc(csv_path, num_nodes):
    """
    Load Dirichlet boundary conditions and return mask and target values.

    Args:
        csv_path (str): Path to dirichlet_boundary_conditions.csv
        num_nodes (int): Total number of nodes in the mesh

    Returns:
        mask (BoolTensor): Shape [2*num_nodes], True where Dirichlet DOF
        values (Tensor): Shape [2*num_nodes], BC values at Dirichlet DOFs, 0 elsewhere
    """
    bc_df = pd.read_csv(csv_path)
    total_dofs = 2 * num_nodes

    mask = torch.zeros(total_dofs, dtype=torch.bool)
    values = torch.zeros(total_dofs, dtype=torch.float)

    for _, row in bc_df.iterrows():
        node = int(row['node_no'])  # 0-based index expected
        dof = int(row['dof_no'])    # 0 for x, 1 for y
        value = float(row['value'])

        idx = 2 * node + dof
        mask[idx] = True
        values[idx] = value

    return mask, values


def apply_dirichlet_bc(u_pred, dirichlet_mask, dirichlet_values):
    """
    Overwrite the predicted displacement vector with Dirichlet values where needed.

    Args:
        u_pred (Tensor): Shape [num_nodes, 2]
        dirichlet_mask (BoolTensor): Shape [2*num_nodes]
        dirichlet_values (Tensor): Shape [2*num_nodes]

    Returns:
        u_full: Shape [2*num_nodes], prediction with BCs enforced
    """
    num_nodes = u_pred.shape[0]

    # Flatten u_pred: [N, 2] → [2N]
    u_flat = u_pred.reshape(-1).clone()

    # Overwrite DOFs with known values
    u_flat[dirichlet_mask] = dirichlet_values[dirichlet_mask]

    return u_flat
