# Sobol sequence for hole radius
import argparse
import numpy as np
import matplotlib.pyplot as plt
from torch.quasirandom import SobolEngine
from configs import case_radius as cfg


def generate_r_params_sobol(n_samples=512, r_range=cfg.R_RANGE, seed=42):
    sobol = SobolEngine(dimension=1, scramble=True, seed=seed)
    samples = sobol.draw(n_samples).numpy().flatten()
    r_vals = r_range[0] + samples * (r_range[1] - r_range[0])
    return r_vals


def main():
    parser = argparse.ArgumentParser(description="Generate Sobol samples for radius.")
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(cfg.PARAM_FILE))
    parser.add_argument("--plot", type=str, default="r_parameter_distribution.png")
    args = parser.parse_args()

    r_values = generate_r_params_sobol(n_samples=args.n_samples, seed=args.seed)
    np.save(args.out, r_values)
    print(f"Saved {len(r_values)} r values to '{args.out}'")

    plt.figure(figsize=(8, 4))
    plt.hist(r_values, bins=50, color="skyblue", edgecolor="black")
    plt.xlabel("r value (m)")
    plt.ylabel("Frequency")
    plt.title("Sobol-Sampled r Parameter Distribution")
    plt.tight_layout()
    plt.savefig(args.plot, dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
