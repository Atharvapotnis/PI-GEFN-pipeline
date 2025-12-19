import torch
import pandas as pd
import numpy as np
from torch_geometric.data import Data


def mandel_repr(K_block):
    """
    Convert a 2x2 symmetric matrix to Mandel representation [K11, K22, sqrt(2)*K12]
    """
    k11 = K_block[0, 0]
    k22 = K_block[1, 1]
    k12 = K_block[0, 1]
    return torch.tensor([k11, k22, np.sqrt(2) * k12], dtype=torch.float64)


def normalize_vector(vec, min_val, max_val):
    """
    Normalize a vector using global scalar min and max.
    """
    return 2.0 * (vec - min_val) / (max_val - min_val) - 1.0


def build_features_radius(K, f, edge_index, node_coords, k_min, k_max, f_min, f_max, r_norm):
    """
    Node features: [x, y] + f_norm(2) + Kii_norm(3) + r_norm => 8 dims
    """
    N = node_coords.shape[0]
    node_features = []

    for i in range(N):
        x, y = node_coords[i]
        f_raw = torch.tensor([f[2 * i], f[2 * i + 1]], dtype=torch.float64)
        f_norm = normalize_vector(f_raw, f_min, f_max)

        K_ii = K[2 * i:2 * i + 2, 2 * i:2 * i + 2]
        Kii_mandel = mandel_repr(K_ii)
        Kii_norm = normalize_vector(Kii_mandel, k_min, k_max)

        r_feat = torch.tensor([r_norm], dtype=torch.float64)
        node_feat = torch.cat([
            torch.tensor([x, y], dtype=torch.float64),
            f_norm,
            Kii_norm,
            r_feat,
        ])
        node_features.append(node_feat)

    node_features = torch.stack(node_features, dim=0)  # [N, 8]

    edge_attr = []
    for e in range(edge_index.shape[1]):
        i = edge_index[0, e].item()
        j = edge_index[1, e].item()
        if i == j:
            edge_attr.append(torch.zeros(3, dtype=torch.float64))
        else:
            K_ij = K[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            Kij_mandel = mandel_repr(K_ij)
            Kij_norm = normalize_vector(Kij_mandel, k_min, k_max)
            edge_attr.append(Kij_norm)

    edge_attr = torch.stack(edge_attr, dim=0)
    return node_features, edge_attr


def build_features_material(K, f, edge_index, node_coords, k_min, k_max, f_min, f_max, E_norm, nu_norm):
    """
    Node features: [x, y] + f_norm(2) + Kii_norm(3) + E_norm + nu_norm => 9 dims
    """
    N = node_coords.shape[0]
    node_features = []

    for i in range(N):
        x, y = node_coords[i]
        f_raw = torch.tensor([f[2 * i], f[2 * i + 1]], dtype=torch.float64)
        f_norm = normalize_vector(f_raw, f_min, f_max)

        K_ii = K[2 * i:2 * i + 2, 2 * i:2 * i + 2]
        Kii_mandel = mandel_repr(K_ii)
        Kii_norm = normalize_vector(Kii_mandel, k_min, k_max)

        E_feat = torch.tensor([E_norm], dtype=torch.float64)
        nu_feat = torch.tensor([nu_norm], dtype=torch.float64)
        node_feat = torch.cat([
            torch.tensor([x, y], dtype=torch.float64),
            f_norm,
            Kii_norm,
            E_feat,
            nu_feat,
        ])
        node_features.append(node_feat)

    node_features = torch.stack(node_features, dim=0)  # [N, 9]

    edge_attr = []
    for e in range(edge_index.shape[1]):
        i = edge_index[0, e].item()
        j = edge_index[1, e].item()
        if i == j:
            edge_attr.append(torch.zeros(3, dtype=torch.float64))
        else:
            K_ij = K[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            Kij_mandel = mandel_repr(K_ij)
            Kij_norm = normalize_vector(Kij_mandel, k_min, k_max)
            edge_attr.append(Kij_norm)

    edge_attr = torch.stack(edge_attr, dim=0)
    return node_features, edge_attr


def build_features_multi(K, f, edge_index, node_coords, k_min, k_max, f_min, f_max, E_norm, nu_norm, fx_norm):
    """
    Node features: [x, y] + f_norm(2) + Kii_norm(3) + E_norm + nu_norm + fx_norm => 10 dims
    """
    N = node_coords.shape[0]
    node_features = []

    for i in range(N):
        x, y = node_coords[i]
        f_raw = torch.tensor([f[2 * i], f[2 * i + 1]], dtype=torch.float64)
        f_norm = normalize_vector(f_raw, f_min, f_max)

        K_ii = K[2 * i:2 * i + 2, 2 * i:2 * i + 2]
        Kii_mandel = mandel_repr(K_ii)
        Kii_norm = normalize_vector(Kii_mandel, k_min, k_max)

        E_feat = torch.tensor([E_norm], dtype=torch.float64)
        nu_feat = torch.tensor([nu_norm], dtype=torch.float64)
        fx_feat = torch.tensor([fx_norm], dtype=torch.float64)
        node_feat = torch.cat([
            torch.tensor([x, y], dtype=torch.float64),
            f_norm,
            Kii_norm,
            E_feat,
            nu_feat,
            fx_feat,
        ])
        node_features.append(node_feat)

    node_features = torch.stack(node_features, dim=0)  # [N, 10]

    edge_attr = []
    for e in range(edge_index.shape[1]):
        i = edge_index[0, e].item()
        j = edge_index[1, e].item()
        if i == j:
            edge_attr.append(torch.zeros(3, dtype=torch.float64))
        else:
            K_ij = K[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            Kij_mandel = mandel_repr(K_ij)
            Kij_norm = normalize_vector(Kij_mandel, k_min, k_max)
            edge_attr.append(Kij_norm)

    edge_attr = torch.stack(edge_attr, dim=0)
    return node_features, edge_attr


def load_mesh_as_graph(case, node_csv_path, element_csv_path, K, f, k_min, k_max, f_min, f_max, **kwargs):
    """
    Build PyTorch Geometric Data object with normalized node/edge features.
    Selects feature builder based on case: 'radius', 'material', or 'multi'.
    """
    node_df = pd.read_csv(node_csv_path)
    coords = node_df[["x", "y"]].values
    pos = torch.tensor(coords, dtype=torch.float64)

    element_df = pd.read_csv(element_csv_path)
    elements = element_df[["node_A", "node_B", "node_C"]].values

    edge_list = []
    for tri in elements:
        a, b, c = tri
        edge_list += [[a, b], [b, a], [b, c], [c, b], [c, a], [a, c]]
    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    if case == "radius":
        node_features, edge_attr = build_features_radius(
            K, f, edge_index, pos, k_min, k_max, f_min, f_max, kwargs["r_norm"]
        )
    elif case == "material":
        node_features, edge_attr = build_features_material(
            K, f, edge_index, pos, k_min, k_max, f_min, f_max, kwargs["E_norm"], kwargs["nu_norm"]
        )
    elif case == "multi":
        node_features, edge_attr = build_features_multi(
            K, f, edge_index, pos, k_min, k_max, f_min, f_max, kwargs["E_norm"], kwargs["nu_norm"], kwargs["fx_norm"]
        )
    else:
        raise ValueError(f"Unknown feature case: {case}")

    return Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=pos
    )
