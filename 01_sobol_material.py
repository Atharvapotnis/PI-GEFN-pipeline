# Sobol sequence for material parameters (E, nu)
import argparse
import numpy as np
import matplotlib.pyplot as plt
from torch.quasirandom import SobolEngine
from configs import case_material as cfg


def generate_material_params_sobol(n_samples=1024, E_range=cfg.E_RANGE, nu_range=cfg.NU_RANGE, seed=42):
    sobol = SobolEngine(dimension=2, scramble=True, seed=seed)
    samples = sobol.draw(n_samples).numpy()
    E_vals = E_range[0] + samples[:, 0] * (E_range[1] - E_range[0])
    nu_vals = nu_range[0] + samples[:, 1] * (nu_range[1] - nu_range[0])
    return list(zip(E_vals, nu_vals))


def main():
    parser = argparse.ArgumentParser(description="Generate Sobol samples for material parameters.")
    parser.add_argument("--n-samples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(cfg.PARAM_FILE))
    parser.add_argument("--plot", type=str, default="material_parameter_space_coverage.png")
    args = parser.parse_args()

    material_params = generate_material_params_sobol(n_samples=args.n_samples, seed=args.seed)
    np.save(args.out, material_params)
    print(f"Saved {len(material_params)} parameter pairs to '{args.out}'")

    material_params_np = np.array(material_params)
    E_plot, nu_plot = material_params_np[:, 0], material_params_np[:, 1]

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(E_plot * 1e-9, nu_plot, c=nu_plot, cmap="plasma", s=15)
    plt.xlabel("Young's Modulus E (GPa)")
    plt.ylabel("Poisson's Ratio nu")
    plt.title("Sobol-Sampled Material Parameter Space")
    plt.colorbar(sc, label="Poisson's Ratio nu")
    plt.tight_layout()
    plt.savefig(args.plot, dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
