from pathlib import Path
import config

_DATA_ROOT = Path(config.DATA_DIR)


def set_data_root(root_path) -> None:
    """Override the data root at runtime (e.g., CLI-provided)."""
    global _DATA_ROOT
    _DATA_ROOT = Path(root_path)


def data_root() -> Path:
    return _DATA_ROOT


def data_folder(idx: int) -> Path:
    return data_root() / f"{idx}"


def node_csv(idx: int) -> Path:
    return data_folder(idx) / f"node_coordinates_{idx}.csv"


def elements_csv(idx: int) -> Path:
    return data_folder(idx) / f"elements_{idx}.csv"


def unknowns_csv(idx: int) -> Path:
    return data_folder(idx) / f"unknowns_at_nodes_{idx}.csv"


def supervised_csv(idx: int) -> Path:
    return data_folder(idx) / f"supervised_{idx}.csv"


def validation_csv(idx: int) -> Path:
    return data_folder(idx) / f"validation_{idx}.csv"


def k_file(idx: int) -> Path:
    return data_folder(idx) / f"K_{idx}.npy"


def f_file(idx: int) -> Path:
    return data_folder(idx) / f"f_{idx}.npy"
