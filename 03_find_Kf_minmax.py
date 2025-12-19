import argparse
import os
import numpy as np
from importlib import import_module


def compute_global_kf_minmax(data_dir):
    k_min, k_max = np.inf, -np.inf
    f_min, f_max = np.inf, -np.inf

    folders = [f for f in os.listdir(data_dir) if f.isdigit()]
    for folder in sorted(folders, key=lambda x: int(x)):
        idx = int(folder)
        K = np.load(os.path.join(data_dir, folder, f"K_{idx}.npy"))
        f = np.load(os.path.join(data_dir, folder, f"f_{idx}.npy"))

        k_min = min(k_min, K.min())
        k_max = max(k_max, K.max())
        f_min = min(f_min, f.min())
        f_max = max(f_max, f.max())

    print("Global K min/max:", k_min, k_max)
    print("Global f min/max:", f_min, f_max)
    return k_min, k_max, f_min, f_max


def main():
    parser = argparse.ArgumentParser(description="Compute global K/f min/max across data folders.")
    parser.add_argument("--case-config", type=str, required=True, help="Path to case config (e.g., configs/case_radius.py)")
    parser.add_argument("--data-dir", type=str, help="Override data root")
    parser.add_argument("--out", type=str, help="Output npz path")
    args = parser.parse_args()

    cfg = import_module(args.case_config.replace("/", ".").replace("\\", ".").rstrip(".py"))

    data_dir = args.data_dir if args.data_dir else cfg.DATA_DIR
    out_path = args.out if args.out else cfg.KF_MINMAX_FILE

    k_min, k_max, f_min, f_max = compute_global_kf_minmax(data_dir)
    np.savez(out_path, k_min=k_min, k_max=k_max, f_min=f_min, f_max=f_max)
    print(f"Saved K/f minmax to {out_path}")


if __name__ == "__main__":
    main()
