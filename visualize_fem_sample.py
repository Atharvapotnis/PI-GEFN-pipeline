"""
Visualize a generated FEM sample: mesh, boundary conditions, displacements, and basic stats.

Usage:
    python visualize_fem_sample.py --data-root data --idx 0
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.tri as mtri

import config
from src import io_paths


def load_bc_files():
    """Load Dirichlet/Neumann BCs from preprocessing input_data (shared)."""
    base = Path(__file__).parent / "create_FEM_dataset" / "preprocessing" / "input_data"
    dbc_path = base / "dirichlet_boundary_conditions.csv"
    nbc_path = base / "neumann_boundary_conditions.csv"
    dbc = pd.read_csv(dbc_path) if dbc_path.exists() else pd.DataFrame(columns=["node_no", "dof_no", "value"])
    nbc = pd.read_csv(nbc_path) if nbc_path.exists() else pd.DataFrame(columns=["node_no", "dof_no", "value"])
    return dbc, nbc


def plot_mesh(nodes_df, elems_df, dbc, nbc, save_path):
    coords = nodes_df[["x", "y"]].values
    triangles = elems_df[["node_A", "node_B", "node_C"]].values
    tri = mtri.Triangulation(coords[:, 0], coords[:, 1], triangles)

    plt.figure(figsize=(7, 3))
    plt.triplot(tri, color="lightgray", linewidth=0.5)

    # Dirichlet nodes
    if not dbc.empty:
        dbc_nodes = dbc["node_no"].unique()
        plt.scatter(coords[dbc_nodes, 0], coords[dbc_nodes, 1], s=10, color="blue", label="Dirichlet")

    # Neumann nodes (with arrows if dof=0 or 1)
    if not nbc.empty:
        nbc_nodes = nbc["node_no"].unique()
        plt.scatter(coords[nbc_nodes, 0], coords[nbc_nodes, 1], s=10, color="red", label="Neumann")
        for _, row in nbc.iterrows():
            node = int(row["node_no"])
            dof = int(row["dof_no"])
            val = float(row["value"])
            dx = val * 1e-6 if dof == 0 else 0
            dy = val * 1e-6 if dof == 1 else 0
            plt.arrow(coords[node, 0], coords[node, 1], dx, dy, color="red", head_width=0.0005, length_includes_head=True, alpha=0.7)

    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_displacements(unknowns_df, save_dir, prefix="disp"):
    for comp, col in zip(["u", "v"], ["u", "v"]):
        plt.figure(figsize=(7, 3))
        sc = plt.scatter(unknowns_df["x"], unknowns_df["y"], c=unknowns_df[col], cmap="plasma", s=10)
        plt.colorbar(sc, label=f"{comp} (m)")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.axis("equal")
        plt.tight_layout()
        plt.savefig(Path(save_dir) / f"{prefix}_{comp}.png", dpi=300)
        plt.close()


def plot_histogram(values, title, save_path, bins=50):
    plt.figure(figsize=(6, 3))
    plt.hist(values, bins=bins, color="gray", edgecolor="black")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_supervised_validation(nodes_df, sup_df, val_df, save_path):
    plt.figure(figsize=(7, 3))
    plt.scatter(nodes_df["x"], nodes_df["y"], s=5, color="lightgray", label="All nodes")
    if not sup_df.empty:
        plt.scatter(sup_df["x"], sup_df["y"], s=15, color="green", label="Supervised")
    if not val_df.empty:
        plt.scatter(val_df["x"], val_df["y"], s=15, color="orange", label="Validation")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize a generated FEM sample.")
    parser.add_argument("--data-root", type=str, default=str(config.DATA_DIR), help="Root data directory.")
    parser.add_argument("--idx", type=int, default=0, help="Sample index to visualize.")
    args = parser.parse_args()

    io_paths.set_data_root(args.data_root)
    idx = args.idx
    sample_dir = io_paths.data_folder(idx)
    if not sample_dir.exists():
        available = [p.name for p in Path(args.data_root).iterdir() if p.is_dir() and p.name.isdigit()]
        raise FileNotFoundError(
            f"Sample folder not found: {sample_dir}. "
            f"Available sample ids under {args.data_root}: {available}"
        )

    out_dir = Path(sample_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Support both suffixed and unsuffixed filenames
    def pick_path(primary: Path, fallback_name: str) -> Path:
        if primary.exists():
            return primary
        fallback = sample_dir / fallback_name
        if fallback.exists():
            return fallback
        raise FileNotFoundError(f"Required file not found (tried {primary} and {fallback})")

    node_path = pick_path(io_paths.node_csv(idx), "node_coordinates.csv")
    elem_path = pick_path(io_paths.elements_csv(idx), "elements.csv")
    unknowns_path = pick_path(io_paths.unknowns_csv(idx), "unknowns_at_nodes.csv")

    nodes_df = pd.read_csv(node_path)
    elems_df = pd.read_csv(elem_path)
    unknowns_df = pd.read_csv(unknowns_path)
    sup_path = io_paths.supervised_csv(idx)
    val_path = io_paths.validation_csv(idx)
    sup_df = pd.read_csv(sup_path) if sup_path.exists() else pd.DataFrame()
    val_df = pd.read_csv(val_path) if val_path.exists() else pd.DataFrame()
    K = np.load(io_paths.k_file(idx))
    f = np.load(io_paths.f_file(idx))

    dbc, nbc = load_bc_files()

    # Plots
    plot_mesh(nodes_df, elems_df, dbc, nbc, out_dir / "mesh_bc.png")
    plot_displacements(unknowns_df, out_dir, prefix="disp")
    if not sup_df.empty:
        sup_df = sup_df.rename(columns={"u": "u", "v": "v"})
    if not val_df.empty:
        val_df = val_df.rename(columns={"u": "u", "v": "v"})
    plot_supervised_validation(nodes_df, sup_df, val_df, out_dir / "sup_val_nodes.png")

    print(f"Figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
