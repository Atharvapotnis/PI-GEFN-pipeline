# PI-GEFN Multi-Scenario Pipeline

This repository implements three physics-informed GNN pipelines for linear elasticity, aligned to the PI-GEFN paper. Each scenario has its own parameterization, geometry/BCs, normalization ranges, node feature composition, and data/results locations driven by a case config in `configs/`.

Scenarios:

- **Case 1 (radius-only, half-body)**: vary hole radius.
- **Case 2 (material-only, full body)**: vary E and nu.
- **Case 3 (material + force, half-body)**: vary E, nu, and applied fx.

## Install

```bash
pip install -r requirements.txt
```

## Case Details

### Case 1: Radius-only (half-body)

- Geometry: `generate_bottom_half_plate_with_hole`
- Dirichlet BCs: x=0 dofs [0,1]=0; y=0.01 dof [1]=0
- Neumann: x=0.1 tensile force (fixed)
- Normalization: input [0,0]→[0.1,0.015]; output [0,0]→[9e-5, 3e-5]
- Node features (in_channels=8): [x, y] + f_norm(2) + Kii_mandel_norm(3) + r_norm

### Case 2: Material-only (full body)

- Geometry: `generate_2d_fillet_plate_with_hole`
- Dirichlet BCs: x=0 dofs [0,1]=0; y=0.015 dof [1]=0
- Neumann: x=0.1 tensile force = 6498 N
- Normalization: input [0,0]→[0.1,0.03]; output [0,-8e-6]→[9e-5, 8e-6]
- Node features (in_channels=9): [x, y] + f_norm(2) + Kii_mandel_norm(3) + E_norm + nu_norm

### Case 3: Material + force (half-body)

- Geometry: `generate_2d_bottom_half_fillet_plate_with_hole`
- Dirichlet BCs: x=0 dofs [0,1]=0; y=0.015 dof [1]=0
- Neumann: x=0.1 tensile force fx from Sobol
- Normalization: input [0,0]→[0.1,0.015]; output [0,0]→[9e-5, 8e-6]
- Node features (in_channels=10): [x, y] + f_norm(2) + Kii_mandel_norm(3) + E_norm + nu_norm + fx_norm

## Per-Case Quickstart

Replace the config path with the case you want: `configs/case_radius.py`, `configs/case_material.py`, or `configs/case_multi.py`.

### 1) Sobol sampling

```bash
# Radius
python 01_sobol_radius.py
# Material
python 01_sobol_material.py
# Material + force
python 01_sobol_material_force.py
```

### 2) FEM generation

```bash
python 02_create_FEM_dataset.py --case-config configs/case_radius.py
# or case_material.py / case_multi.py
```

### 3) K/f minmax

```bash
python 03_find_Kf_minmax.py --case-config configs/case_radius.py
```

### 4) Graph dataset build

```bash
python 04_create_training_dataset.py --case-config configs/case_radius.py
```

### 5) Train

```bash
python 05_train_model.py --case-config configs/case_radius.py
```

### 6) Inverse problem

```bash
python 06_inverse_problem.py --case-config configs/case_radius.py \
  --observed observed.csv --ref-predicted ref_pred.csv --best-model path/to/model.pt
```

Adjust observed/ref/predicted paths as needed. For case_material and case_multi, swap the config and model/checkpoint paths.

## Data, Paths, and Configs

- Case configs define `DATA_DIR`, `RESULTS_DIR`, parameter files, kf_minmax files, graph dataset files, geometry/BCs, normalization ranges, feature type/in_channels, and training defaults.
- Outputs per case live under the configured `DATA_DIR` (defaults: `data_radius`, `data_material`, `data_multi`).
- Checkpoints, plots, and validation history are written under the case `RESULTS_DIR`.

## Scripts Overview

- Sobol: `01_sobol_radius.py`, `01_sobol_material.py`, `01_sobol_material_force.py`
- FEM: `02_create_FEM_dataset.py --case-config ...`
- K/f stats: `03_find_Kf_minmax.py --case-config ...`
- Graph build: `04_create_training_dataset.py --case-config ...`
- Train: `05_train_model.py --case-config ...`
- Inverse: `06_inverse_problem.py --case-config ...`
- Visualization: `visualize_fem_sample.py --data-root <dir> --idx <n>`
- Smoke test: `python smoke_test.py` (1-sample pipeline into `smoke_artifacts/`)

## Requirements

```bash
pip install -r requirements.txt
```

See `requirements.txt` for the full list.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Paper (Under Review)

This code accompanies the manuscript:
“PI-GEFN: A Physics-Informed Graph Edge Filter Network inspired by finite element formulation”
A. Potnis, D. Anton, H. Wessels, 2025 (manuscript under review).
Please cite this work if you use the code in academic contexts. A DOI/preprint link will be added once available.

Below are **clean, repo-friendly, generalized** versions of both files, plus a **README section** you can copy-paste. I’ve also added **Gmsh** into the container.


## Running on HPC (Slurm + Singularity/Apptainer)

This project can be executed on an HPC cluster using a container image to ensure a reproducible software environment (CUDA + PyTorch + PyTorch Geometric).

### Container definition
The container recipe is located at:
- `hpc/container.def`

It installs:
- PyTorch (base image `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`)
- Core scientific Python packages
- PyTorch Geometric (+ CUDA extension wheels for torch 2.1.0 + cu121)
- Gmsh (via apt)

### Build the container
From the repo root:

```bash
singularity build --fakeroot --force bayesianmdisc.sif hpc/container.def
````

> Some clusters use `apptainer` instead of `singularity`. In that case, replace `singularity` with `apptainer`.

### Submit a Slurm job

A generic Slurm job script is provided:

* `hpc/run_container.slurm`

Submit it:

```bash
sbatch hpc/run_container.slurm
```

Override defaults (image name, python entrypoint, script args):

```bash
sbatch --export=ALL,IMAGE=bayesianmdisc.sif,PY_SCRIPT=path/to/main.py,PY_ARGS="--config configs/case.yaml" hpc/run_container.slurm
```

### Notes

* You may need to modify `#SBATCH --partition=...` and other resource requests based on your cluster setup.
* For GPU runs, `--nv` is used to enable NVIDIA passthrough.



