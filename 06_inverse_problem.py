import argparse
import os
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.optimize import minimize
from scipy.spatial import Delaunay
import torch

from tqdm import tqdm
import matplotlib.pyplot as plt

from src.gcn_model import PIGNN_NNConv, DirichletBCEnforcer
from src.utils import get_device
from FEM_solver.main import create_FEM_prerequisite
from dataset_creator import build_graph_dataset


def generate_interpolated_observed_displacement(
    obs_path,
    ref_pred_path,
    save_path,
):
    obs_df = pd.read_csv(obs_path)
    pred_df = pd.read_csv(ref_pred_path)

    interp_u = NearestNDInterpolator(obs_df[["x", "y"]].values, obs_df["u"].values)
    interp_v = NearestNDInterpolator(obs_df[["x", "y"]].values, obs_df["v"].values)

    delaunay = Delaunay(obs_df[["x", "y"]].values)

    pred_coords = pred_df[["x", "y"]].values
    inside_mask = delaunay.find_simplex(pred_coords) >= 0

    x_valid = pred_df["x"].values[inside_mask]
    y_valid = pred_df["y"].values[inside_mask]

    u_obs_interp = interp_u(x_valid, y_valid)
    v_obs_interp = interp_v(x_valid, y_valid)

    df_interp = pd.DataFrame(
        {
            "x": x_valid,
            "y": y_valid,
            "u_obs": u_obs_interp,
            "v_obs": v_obs_interp,
        }
    )

    df_interp.to_csv(save_path, index=False)
    print(f"Saved interpolated observed displacements to {save_path}")


def solve_for_param(cfg, params, graph_dataset_path, best_model_path, predicted_out, cache_graph=True):
    # Create FEM data for the given parameters
    create_FEM_prerequisite([tuple(params)])

    # Build graph dataset (single graph for given parameters); reuse if it exists and cache_graph=True
    if not (cache_graph and os.path.exists(graph_dataset_path)):
        build_graph_dataset(save_path=graph_dataset_path)

    graph_list = torch.load(graph_dataset_path, weights_only=False)
    device = get_device()

    input_min, input_max = cfg.INPUT_MIN, cfg.INPUT_MAX
    output_min, output_max = cfg.OUTPUT_MIN, cfg.OUTPUT_MAX

    if cfg.FEATURE_TYPE in ("radius", "multi"):
        bc_x0 = DirichletBCEnforcer(axis=0, target_value=-1.0, tol=1e-5, enforced_displacement=[-1.0, -1.0])
        bc_y1 = DirichletBCEnforcer(axis=1, target_value=+1.0, tol=1e-5, enforced_displacement=[None, -1.0])
    else:
        bc_x0 = DirichletBCEnforcer(axis=0, target_value=-1.0, tol=1e-5, enforced_displacement=[-1.0, 0.0])
        bc_y1 = DirichletBCEnforcer(axis=1, target_value=0.0, tol=1e-5, enforced_displacement=[None, 0.0])

    layer_dims = [16, 16, 16, 16] if cfg.FEATURE_TYPE in ("radius", "multi") else [16, 16]
    model = PIGNN_NNConv(
        in_channels=cfg.IN_CHANNELS,
        edge_feat_dim=3,
        layer_dims=layer_dims,
        out_channels=2,
        activation="tanh",
        input_min=input_min,
        input_max=input_max,
        output_min=output_min,
        output_max=output_max,
        bc_enforcer=[bc_x0, bc_y1],
    ).to(device)

    model.load_state_dict(torch.load(best_model_path, map_location=device), strict=False)
    model = model.double().to(device)
    model.eval()

    data = graph_list[0].to(device)  # single graph for given parameters
    with torch.no_grad():
        u_pred = model(data.x, data.edge_index, data.edge_attr)  # shape (N, 2)

    coords = data.pos.cpu().numpy()  # shape (N, 2)
    u_pred_np = u_pred.cpu().numpy()  # shape (N, 2)

    x, y = coords[:, 0], coords[:, 1]
    u_vals, v_vals = u_pred_np[:, 0], u_pred_np[:, 1]

    mask = (x > 0.02) & (y > 0.005)

    x_f, y_f = x[mask], y[mask]
    u_f, v_f = u_vals[mask], v_vals[mask]
    output_array = np.stack([x_f, y_f, u_f, v_f], axis=1)

    np.savetxt(predicted_out, output_array, delimiter=",", header="x,y,u,v", comments="")


def compute_loss(pred_df, target_df):
    interp_u = LinearNDInterpolator(pred_df[["x", "y"]].values, pred_df["u"].values)
    interp_v = LinearNDInterpolator(pred_df[["x", "y"]].values, pred_df["v"].values)

    u_pred = pred_df["u"]
    v_pred = pred_df["v"]

    mask = ~np.isnan(u_pred) & ~np.isnan(v_pred)
    u_obs = target_df["u"].values
    v_obs = target_df["v"].values

    u_diff = np.mean((u_obs[mask] - u_pred[mask]) ** 2)
    v_diff = np.mean((v_obs[mask] - v_pred[mask]) ** 2)

    return (np.sum(u_diff) + 100 * np.sum(v_diff)) * 1e12


def optimize_material_params(cfg, target_csv_path, graph_dataset_path, best_model_path, predicted_out, verbose=True, cache_graph=True):
    target_df = pd.read_csv(target_csv_path)

    def loss_fn(norm_params):
        # Map normalized params to physical
        if cfg.FEATURE_TYPE == "radius":
            norm_r = norm_params[0]
            if not (0 <= norm_r <= 1):
                return np.inf
            r = norm_r * (cfg.R_RANGE[1] - cfg.R_RANGE[0]) + cfg.R_RANGE[0]
            params = (r,)
        elif cfg.FEATURE_TYPE == "material":
            norm_E, norm_nu = norm_params
            if not (0 <= norm_E <= 1 and 0 <= norm_nu <= 1):
                return np.inf
            E = norm_E * (cfg.E_RANGE[1] - cfg.E_RANGE[0]) + cfg.E_RANGE[0]
            nu = norm_nu * (cfg.NU_RANGE[1] - cfg.NU_RANGE[0]) + cfg.NU_RANGE[0]
            params = (E, nu)
        else:  # multi
            norm_E, norm_nu, norm_fx = norm_params
            if not (0 <= norm_E <= 1 and 0 <= norm_nu <= 1 and 0 <= norm_fx <= 1):
                return np.inf
            E = norm_E * (cfg.E_RANGE[1] - cfg.E_RANGE[0]) + cfg.E_RANGE[0]
            nu = norm_nu * (cfg.NU_RANGE[1] - cfg.NU_RANGE[0]) + cfg.NU_RANGE[0]
            fx = norm_fx * (cfg.FX_RANGE[1] - cfg.FX_RANGE[0]) + cfg.FX_RANGE[0]
            params = (E, nu, fx)

        solve_for_param(cfg, params, graph_dataset_path, best_model_path, predicted_out, cache_graph=cache_graph)

        if not os.path.exists(predicted_out):
            raise FileNotFoundError("predicted_displacement.csv not found after model inference!")

        pred_df = pd.read_csv(predicted_out)
        loss = compute_loss(pred_df, target_df)
        if verbose:
            if cfg.FEATURE_TYPE == "radius":
                print(f"Tested r={params[0]:.4f} => Loss={loss:.3e}")
            elif cfg.FEATURE_TYPE == "material":
                print(f"Tested E={params[0]:.2e}, nu={params[1]:.4f} => Loss={loss:.3e}")
            else:
                print(f"Tested E={params[0]:.2e}, nu={params[1]:.4f}, fx={params[2]:.2f} => Loss={loss:.3e}")
        return loss

    # Initial guesses and bounds
    if cfg.FEATURE_TYPE == "radius":
        x0 = [0.5]
        bounds = [(0.0, 1.0)]
    elif cfg.FEATURE_TYPE == "material":
        x0 = [0.5, 0.5]
        bounds = [(0.0, 1.0), (0.0, 1.0)]
    else:
        x0 = [0.5, 0.5, 0.5]
        bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]

    result = minimize(
        loss_fn,
        x0=x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"disp": True, "maxiter": 1000},
    )

    # Denormalize optimal params
    if cfg.FEATURE_TYPE == "radius":
        opt_r = result.x[0] * (cfg.R_RANGE[1] - cfg.R_RANGE[0]) + cfg.R_RANGE[0]
        print(f"\nOptimal r = {opt_r:.4f}, Final Loss = {result.fun:.4e}")
        return opt_r, result.fun
    elif cfg.FEATURE_TYPE == "material":
        opt_E = result.x[0] * (cfg.E_RANGE[1] - cfg.E_RANGE[0]) + cfg.E_RANGE[0]
        opt_nu = result.x[1] * (cfg.NU_RANGE[1] - cfg.NU_RANGE[0]) + cfg.NU_RANGE[0]
        print(f"\nOptimal E = {opt_E:.2e}, nu = {opt_nu:.4f}, Final Loss = {result.fun:.4e}")
        return opt_E, opt_nu, result.fun
    else:
        opt_E = result.x[0] * (cfg.E_RANGE[1] - cfg.E_RANGE[0]) + cfg.E_RANGE[0]
        opt_nu = result.x[1] * (cfg.NU_RANGE[1] - cfg.NU_RANGE[0]) + cfg.NU_RANGE[0]
        opt_fx = result.x[2] * (cfg.FX_RANGE[1] - cfg.FX_RANGE[0]) + cfg.FX_RANGE[0]
        print(f"\nOptimal E = {opt_E:.2e}, nu = {opt_nu:.4f}, fx = {opt_fx:.2f}, Final Loss = {result.fun:.4e}")
        return opt_E, opt_nu, opt_fx, result.fun


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inverse problem: estimate parameters from observed displacements.")
    parser.add_argument("--case-config", type=str, required=True, help="Path to case config (e.g., configs/case_radius.py)")
    parser.add_argument("--observed", type=str, required=True, help="Observed displacement CSV.")
    parser.add_argument("--ref-predicted", type=str, required=True, help="Reference predicted displacement CSV (for interpolation target grid).")
    parser.add_argument("--interpolated-out", type=str, default="observed_interpolated_on_predicted.csv", help="Path to save interpolated observed displacements.")
    parser.add_argument("--graph-dataset", type=str, help="Graph dataset path to build/load for inference.")
    parser.add_argument("--best-model", type=str, required=True, help="Trained model checkpoint path.")
    parser.add_argument("--predicted-out", type=str, default="predicted_displacement.csv", help="Path to save predicted displacements.")
    parser.add_argument("--target-csv", type=str, help="Target CSV for optimization loss (defaults to interpolated-out).")
    parser.add_argument("--no-cache-graph", action="store_true", help="Force rebuilding the graph dataset even if it exists.")
    args = parser.parse_args()

    cfg = __import__(args.case_config.replace("/", ".").replace("\\", ".").rstrip(".py"), fromlist=["*"])

    target_csv = args.target_csv if args.target_csv else args.interpolated_out

    generate_interpolated_observed_displacement(
        obs_path=args.observed,
        ref_pred_path=args.ref_predicted,
        save_path=args.interpolated_out,
    )

    optimize_material_params(
        cfg=cfg,
        target_csv_path=target_csv,
        graph_dataset_path=args.graph_dataset if args.graph_dataset else cfg.GRAPH_DATASET_FILE,
        best_model_path=args.best_model,
        predicted_out=args.predicted_out,
        cache_graph=not args.no_cache_graph,
    )
