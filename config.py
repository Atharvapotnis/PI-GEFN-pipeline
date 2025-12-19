from pathlib import Path

# Base paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

# Core files
MATERIAL_PARAM_FILE = ROOT_DIR / "material_params.npy"
KF_MINMAX_FILE = ROOT_DIR / "kf_minmax.npz"
GRAPH_DATASET_FILE = ROOT_DIR / "graph_dataset_train.pt"

# Material parameter ranges
MATERIAL_E_RANGE = (150e9, 258e9)
MATERIAL_NU_RANGE = (0.125, 0.3636)

# Mesh and geometry defaults
GEOMETRY_PARAMS = {
    "plate_length": 0.085,
    "plate_width": 0.02,
    "hole_radius": 0.004,
    "rect_width_L": 0.015,
    "rect_height_L": 0.03,
    "fillet_radius_L": 0.025,
}

DIRICHLET_CONDITIONS = {
    ("x", 0): {"dofs": [0, 1], "value": 0},
    ("y", 0.015): {"dofs": [1], "value": 0},
}

MESH_DEFAULTS = {
    "mesh_size": 0.002,
    "element_order": 1,
    "incomplete": 0,
    "mesh_type": "tria",
}

# Normalization ranges for model IO
INPUT_MIN = [0.0, 0.0]
INPUT_MAX = [0.1, 0.03]
OUTPUT_MIN = [0.0, -8e-6]
OUTPUT_MAX = [9e-5, 8e-6]

# Training hyperparameters
TRAINING = {
    "learning_rate": 1e-5,
    "num_epochs": 1,
    "lambda_sup": 1e12,
    "lambda_res": 1.0,
    "lambda_dbc": 0.0,
    "val_frequency": 50,
    "val_num_graphs": 400,
    "batch_size": 1,
}

# Checkpoint paths
BEST_MODEL_PATH = RESULTS_DIR / "best_model.pt"
CHECKPOINT_TEMPLATE = RESULTS_DIR / "model_epoch_{epoch}.pt"
FINAL_MODEL_PATH = RESULTS_DIR / "model_final.pt"

# Inference/inverse problem files
PREDICTED_DISPLACEMENT_FILE = ROOT_DIR / "predicted_displacement.csv"
OBSERVED_INTERPOLATED_FILE = ROOT_DIR / "observed_interpolated_on_predicted.csv"
MODIFIED_DISPLACEMENTS_FILE = ROOT_DIR / "modified_displacements.csv"
