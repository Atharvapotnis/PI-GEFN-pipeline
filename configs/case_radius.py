from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_radius"
RESULTS_DIR = ROOT / "results_radius"
PARAM_FILE = ROOT / "r_values.npy"
KF_MINMAX_FILE = ROOT / "kf_minmax_radius.npz"
GRAPH_DATASET_FILE = ROOT / "graph_dataset_radius.pt"

# Sobol ranges
R_RANGE = (0.002, 0.006)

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
GEOMETRY_FN = "generate_bottom_half_plate_with_hole"

# Boundary conditions
DIRICHLET_CONDITIONS = {
    ("x", 0): {"dofs": [0, 1], "value": 0},
    ("y", 0.01): {"dofs": [1], "value": 0},
}
NEUMANN_FORCE = 3249.032325  # applied at x = 0.1 on dof 0

# Normalization ranges
INPUT_MIN = [0.0, 0.0]
INPUT_MAX = [0.1, 0.01]
OUTPUT_MIN = [0.0, 0.0]
OUTPUT_MAX = [9e-5, 3e-5]

# Feature spec
FEATURE_TYPE = "radius"  # node features: [x,y] + f_norm(2) + Kii_norm(3) + r_norm
IN_CHANNELS = 8

# Training defaults
TRAINING = {
    "learning_rate": 1e-5,
    "num_epochs": 1,
    "val_frequency": 50,
    "val_num_graphs": 400,
    "batch_size": 1,
    "lambda_sup": 1e12,
    "lambda_res": 1.0,
    "lambda_dbc": 0.0,
}
