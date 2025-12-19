# Sobol sequence for material parameters + force
import argparse
import numpy as np
import matplotlib.pyplot as plt
from torch.quasirandom import SobolEngine
from configs import case_multi as cfg


def generate_material_force_params_sobol(
    n_samples=4096,
    E_range=cfg.E_RANGE,
    nu_range=cfg.NU_RANGE,
    fx_range=cfg.FX_RANGE,
    seed=42,
):
    sobol = SobolEngine(dimension=3, scramble=True, seed=seed)
    samples = sobol.draw(n_samples).numpy()

    E_vals = E_range[0] + samples[:, 0] * (E_range[1] - E_range[0])
    nu_vals = nu_range[0] + samples[:, 1] * (nu_range[1] - nu_range[0])
    fx_vals = fx_range[0] + samples[:, 2] * (fx_range[1] - fx_range[0])

    return list(zip(E_vals, nu_vals, fx_vals))


def main():
    parser = argparse.ArgumentParser(description="Generate Sobol samples for material + force parameters.")
    parser.add_argument("--n-samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default=str(cfg.PARAM_FILE))
    parser.add_argument("--plot", type=str, default="parameter_space_coverage.png")
    args = parser.parse_args()

    params = generate_material_force_params_sobol(
        n_samples=args.n_samples,
        seed=args.seed,
    )
    np.save(args.out, params)
    print(f"Saved {len(params)} parameter triplets to '{args.out}'")

    params_np = np.array(params)
    E_plot, nu_plot, fx_plot = params_np[:, 0], params_np[:, 1], params_np[:, 2]

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(E_plot * 1e-9, nu_plot, fx_plot, c=fx_plot, cmap="viridis", s=15)
    ax.set_xlabel("Young's Modulus E (GPa)")
    ax.set_ylabel("Poisson's Ratio nu")
    ax.set_zlabel("Force f_x")
    plt.title("Sobol-Sampled Parameter Space")
    plt.colorbar(sc, label="f_x")
    plt.tight_layout()
    plt.savefig(args.plot, dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
