from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_multi"
RESULTS_DIR = ROOT / "results_multi"
PARAM_FILE = ROOT / "material_force_params.npy"
KF_MINMAX_FILE = ROOT / "kf_minmax_multi.npz"
GRAPH_DATASET_FILE = ROOT / "graph_dataset_multi.pt"

# Sobol ranges
E_RANGE = (150e9, 258e9)
NU_RANGE = (0.125, 0.3636)
FX_RANGE = (2988.0, 3654.15)

# Geometry/mesh
GEOMETRY_PARAMS = {
    "plate_length": 0.085,
    "plate_width": 0.02,
    "hole_radius": 0.004,
    "rect_width_L": 0.015,
    "rect_height_L": 0.03,
    "fillet_radius_L": 0.025,
}
MESH_DEFAULTS = {
    "mesh_size": 0.002,
    "element_order": 1,
    "incomplete": 0,
    "mesh_type": "tria",
}
GEOMETRY_FN = "generate_2d_bottom_half_fillet_plate_with_hole"

# Boundary conditions
DIRICHLET_CONDITIONS = {
    ("x", 0): {"dofs": [0, 1], "value": 0},
    ("y", 0.015): {"dofs": [1], "value": 0},
}
# Neumann load is parameterized by fx from Sobol (applied at x = 0.1 on dof 0)

# Normalization ranges
INPUT_MIN = [0.0, 0.0]
INPUT_MAX = [0.1, 0.015]
OUTPUT_MIN = [0.0, 0.0]
OUTPUT_MAX = [9e-5, 8e-6]

# Feature spec
FEATURE_TYPE = "multi"  # node features: [x,y] + f_norm(2) + Kii_norm(3) + E_norm + nu_norm + fx_norm
IN_CHANNELS = 10

# Training defaults
TRAINING = {
    "learning_rate": 1e-5,
    "num_epochs": 10_000,
    "val_frequency": 50,
    "val_num_graphs": 100,
    "batch_size": 1,
    "lambda_sup": 1e12,
    "lambda_res": 1.0,
    "lambda_dbc": 0.0,
}
