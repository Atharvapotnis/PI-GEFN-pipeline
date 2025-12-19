import argparse
import os
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data

from src.meshtoGraph import load_mesh_as_graph
from src import io_paths


def ensure_columns(df, required_cols, name):
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def main():
    parser = argparse.ArgumentParser(description="Build graph dataset from FEM outputs (case-aware).")
    parser.add_argument("--case-config", type=str, required=True, help="Path to case config (e.g., configs/case_radius.py)")
    parser.add_argument("--data-root", type=str, help="Override data root")
    parser.add_argument("--kf-stats", type=str, help="Override kf_minmax file")
    parser.add_argument("--save-path", type=str, help="Override graph dataset output path")
    parser.add_argument("--param-file", type=str, help="Override parameter file path")
    args = parser.parse_args()

    cfg = __import__(args.case_config.replace("/", ".").replace("\\", ".").rstrip(".py"), fromlist=["*"])

    data_root = args.data_root if args.data_root else cfg.DATA_DIR
    io_paths.set_data_root(data_root)

    kf_file = args.kf_stats if args.kf_stats else cfg.KF_MINMAX_FILE
    save_path = args.save_path if args.save_path else cfg.GRAPH_DATASET_FILE
    param_file_override = args.param_file

    kf_stats = np.load(kf_file)
    k_min, k_max = kf_stats["k_min"].item(), kf_stats["k_max"].item()
    f_min, f_max = kf_stats["f_min"].item(), kf_stats["f_max"].item()

    # Parameter ranges
    if cfg.FEATURE_TYPE == "radius":
        param_file = param_file_override if param_file_override else cfg.PARAM_FILE
        r_vals = np.load(param_file)
        r_min, r_max = cfg.R_RANGE
    elif cfg.FEATURE_TYPE == "material":
        param_file = param_file_override if param_file_override else cfg.PARAM_FILE
        material_params = np.load(param_file, allow_pickle=True)
        E_range = cfg.E_RANGE
        nu_range = cfg.NU_RANGE
    elif cfg.FEATURE_TYPE == "multi":
        param_file = param_file_override if param_file_override else cfg.PARAM_FILE
        params_multi = np.load(param_file, allow_pickle=True)
        E_range = cfg.E_RANGE
        nu_range = cfg.NU_RANGE
        fx_range = cfg.FX_RANGE
    else:
        raise ValueError(f"Unknown feature type {cfg.FEATURE_TYPE}")

    # Determine max usable index based on param file length
    if cfg.FEATURE_TYPE == "radius":
        max_idx = len(r_vals)
    elif cfg.FEATURE_TYPE == "material":
        max_idx = len(material_params)
    else:
        max_idx = len(params_multi)

    graph_list = []
    data_folders = sorted([f for f in os.listdir(data_root) if f.isdigit()], key=lambda x: int(x))
    if len(data_folders) > max_idx:
        print(f"Warning: {len(data_folders)} data folders but only {max_idx} parameter samples. Processing first {max_idx}.")
        data_folders = [f for f in data_folders if int(f) < max_idx]

    for folder in data_folders:
        folder_path = os.path.join(data_root, folder)
        idx = int(folder)

        K_numpy = np.load(os.path.join(folder_path, f"K_{idx}.npy"))
        f_numpy = np.load(os.path.join(folder_path, f"f_{idx}.npy"))
        K = torch.tensor(K_numpy, dtype=torch.float64)
        f = torch.tensor(f_numpy, dtype=torch.float64)

        if cfg.FEATURE_TYPE == "radius":
            if idx >= len(r_vals):
                print(f"Skipping folder {idx}: no corresponding radius value (len={len(r_vals)})")
                continue
            r = r_vals[idx]
            r_norm = 2.0 * (r - r_min) / (r_max - r_min) - 1.0
            feature_kwargs = {"r_norm": r_norm}
        elif cfg.FEATURE_TYPE == "material":
            if idx >= len(material_params):
                print(f"Skipping folder {idx}: no corresponding material params (len={len(material_params)})")
                continue
            E, nu = material_params[idx]
            E_norm = 2.0 * (E - E_range[0]) / (E_range[1] - E_range[0]) - 1.0
            nu_norm = 2.0 * (nu - nu_range[0]) / (nu_range[1] - nu_range[0]) - 1.0
            feature_kwargs = {"E_norm": E_norm, "nu_norm": nu_norm}
        elif cfg.FEATURE_TYPE == "multi":
            if idx >= len(params_multi):
                print(f"Skipping folder {idx}: no corresponding param triplet (len={len(params_multi)})")
                continue
            E, nu, fx = params_multi[idx]
            E_norm = 2.0 * (E - E_range[0]) / (E_range[1] - E_range[0]) - 1.0
            nu_norm = 2.0 * (nu - nu_range[0]) / (nu_range[1] - nu_range[0]) - 1.0
            fx_norm = 2.0 * (fx - fx_range[0]) / (fx_range[1] - fx_range[0]) - 1.0
            feature_kwargs = {"E_norm": E_norm, "nu_norm": nu_norm, "fx_norm": fx_norm}

        node_csv = io_paths.node_csv(idx)
        elem_csv = io_paths.elements_csv(idx)

        supervised_df = pd.read_csv(io_paths.supervised_csv(idx))
        validation_df = pd.read_csv(io_paths.validation_csv(idx))
        unknowns_df = pd.read_csv(io_paths.unknowns_csv(idx))

        ensure_columns(supervised_df, ["node_no", "u", "v"], f"supervised_{idx}.csv")
        ensure_columns(validation_df, ["node_no", "u", "v"], f"validation_{idx}.csv")
        ensure_columns(unknowns_df, ["node_no", "x", "y", "u", "v"], f"unknowns_at_nodes_{idx}.csv")

        graph = load_mesh_as_graph(
            cfg.FEATURE_TYPE,
            node_csv,
            elem_csv,
            K,
            f,
            k_min,
            k_max,
            f_min,
            f_max,
            **feature_kwargs,
        )

        graph.K = K
        graph.f = f

        sup_node_ids, sup_dof_ids, sup_values = [], [], []
        for _, row in supervised_df.iterrows():
            node = int(row["node_no"])
            sup_node_ids += [node, node]
            sup_dof_ids += [0, 1]
            sup_values += [row["u"], row["v"]]
        graph.supervised_nodes = torch.tensor(sup_node_ids, dtype=torch.long)
        graph.supervised_dofs = torch.tensor(sup_dof_ids, dtype=torch.long)
        graph.u_true_supervised = torch.tensor(sup_values, dtype=torch.float64)

        val_node_ids, val_dof_ids, val_values = [], [], []
        for _, row in validation_df.iterrows():
            node = int(row["node_no"])
            val_node_ids += [node, node]
            val_dof_ids += [0, 1]
            val_values += [row["u"], row["v"]]
        graph.validation_nodes = torch.tensor(val_node_ids, dtype=torch.long)
        graph.validation_dofs = torch.tensor(val_dof_ids, dtype=torch.long)
        graph.u_true_validation = torch.tensor(val_values, dtype=torch.float64)

        graph.unknowns_full = torch.tensor(
            unknowns_df[["node_no", "x", "y", "u", "v"]].values,
            dtype=torch.float64
        )
        mean_u = np.abs(unknowns_df["u"]).mean()
        mean_v = np.abs(unknowns_df["v"]).mean()

        if mean_u == 0 and mean_v == 0:
            multiplier = 1.0
        elif mean_u == 0:
            multiplier = 0.0
        elif mean_v == 0:
            multiplier = np.inf
        else:
            multiplier = mean_u / mean_v if mean_u > mean_v else mean_v / mean_u
        print(f"Mean multiplier for graph {idx}: {multiplier:.2e}")

        graph.supervised_weight_multiplier = torch.tensor(multiplier, dtype=torch.float64)

        graph_list.append(graph)

    torch.save(graph_list, save_path)
    print(f"Saved {len(graph_list)} graphs to {save_path}")


if __name__ == "__main__":
    main()
