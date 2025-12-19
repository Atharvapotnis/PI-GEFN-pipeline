"""
Minimal smoke test for the pipeline:
Sobol sample -> FEM generation -> K/f minmax -> graph build.

This uses the existing CLI scripts with one sample and writes outputs to a
temporary directory so it doesn't touch main data/results.
"""

import subprocess
import sys
from pathlib import Path


def run(cmd, cwd=None):
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=cwd)


def main():
    root = Path(__file__).resolve().parent
    smoke_dir = root / "smoke_artifacts"
    smoke_dir.mkdir(exist_ok=True)
    data_dir = smoke_dir / "data"
    data_dir.mkdir(exist_ok=True)

    material_file = smoke_dir / "r_values.npy"
    kf_file = smoke_dir / "kf_minmax.npz"
    graph_file = smoke_dir / "graph_dataset.pt"
    plot_file = smoke_dir / "r_parameter_distribution.png"

    # 1) Sobol sample (single sample) for radius case
    run([
        sys.executable,
        "01_sobol_radius.py",
        "--n-samples",
        "1",
        "--seed",
        "42",
        "--out",
        str(material_file),
        "--plot",
        str(plot_file),
    ])

    # 2) FEM dataset generation
    run([
        sys.executable,
        "02_create_FEM_dataset.py",
        "--case-config",
        "configs/case_radius.py",
        "--param-file",
        str(material_file),
        "--data-dir",
        str(data_dir),
        "--mesh-size",
        "0.002",
    ])

    # 3) K/f minmax
    run([
        sys.executable,
        "03_find_Kf_minmax.py",
        "--case-config",
        "configs/case_radius.py",
        "--data-dir",
        str(data_dir),
        "--out",
        str(kf_file),
    ])

    # 4) Graph build
    run([
        sys.executable,
        "04_create_training_dataset.py",
        "--case-config",
        "configs/case_radius.py",
        "--data-root",
        str(data_dir),
        "--kf-stats",
        str(kf_file),
        "--save-path",
        str(graph_file),
        "--param-file",
        str(material_file),
    ])

    print("\nSmoke test complete. Artifacts stored in 'smoke_artifacts/'.")


if __name__ == "__main__":
    main()
