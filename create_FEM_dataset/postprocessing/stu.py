import pandas as pd
import matplotlib.pyplot as plt


def create_edge_emphasized_validation_csv(
    input_csv_path,
    output_csv_path,
    percentage=0.2,  # Fraction of total data to take (e.g., 0.2 for 20%)
    num_rows=None,  # Optionally override total validation size (percentage takes precedence)
    seed=42,
):
    """
    Selects validation nodes biased toward edges and right-hand side,
    with number of nodes set as a percentage of total nodes.

    Args:
        input_csv_path (str): Path to the full FEM output CSV (must have columns x,y,u,v)
        output_csv_path (str): Path to save validation CSV
        percentage (float): Fraction (0-1) of the data to use as validation (default 0.2)
        num_rows (int or None): If given, total number of validation nodes (ignored if percentage is set)
        seed (int): Seed for reproducibility
    """
    df = pd.read_csv(input_csv_path)

    # Calculate num_rows using percentage if provided
    if percentage is not None:
        num_rows = int(len(df) * percentage)
    elif num_rows is None:
        raise ValueError("Either percentage or num_rows must be specified.")

    # Get bounds
    x_max = df["x"].max()
    y_max = df["y"].max()

    # Tolerances
    tol_y = 0.001
    tol_x = 0.01

    # Define masks
    mask_top = df["y"] > y_max - tol_y
    mask_bottom = df["y"] < tol_y
    mask_right = df["x"] > x_max - tol_x

    # Priority zones
    top_right = df[mask_top & mask_right]
    bottom_right = df[mask_bottom & mask_right]
    top = df[mask_top & ~mask_right]
    bottom = df[mask_bottom & ~mask_right]

    # Random fallback
    remaining = df[~(mask_top | mask_bottom)]

    # Sampling distribution
    n_top_right = int(0.25 * num_rows)
    n_bottom_right = int(0.25 * num_rows)
    n_top = int(0.15 * num_rows)
    n_bottom = int(0.15 * num_rows)
    n_remaining = num_rows - (n_top_right + n_bottom_right + n_top + n_bottom)

    # Sample with reproducibility
    df_sampled = pd.concat(
        [
            top_right.sample(n=min(n_top_right, len(top_right)), random_state=seed),
            bottom_right.sample(n=min(n_bottom_right, len(bottom_right)), random_state=seed + 1),
            top.sample(n=min(n_top, len(top)), random_state=seed + 2),
            bottom.sample(n=min(n_bottom, len(bottom)), random_state=seed + 3),
            remaining.sample(n=n_remaining, random_state=seed + 4),
        ],
        ignore_index=True,
    )

    df_sampled.to_csv(output_csv_path, index=False)
    print(f"Validation file saved to {output_csv_path} with {df_sampled.shape[0]} rows (percentage={percentage*100:.1f}%).")


def plot_validation_nodes(full_node_csv, validation_csv, figsize=(8, 4), save_path=None):
    """
    Visualizes the selected validation nodes on the full mesh.

    Args:
        full_node_csv (str): Path to original CSV with all node positions (e.g. unknowns_at_nodes.csv)
        validation_csv (str): Path to sampled validation nodes CSV
        figsize (tuple): Size of the plot
        save_path (str or None): If set, saves figure to this path
    """
    df_all = pd.read_csv(full_node_csv)
    df_val = pd.read_csv(validation_csv)

    plt.figure(figsize=figsize)
    plt.scatter(df_all["x"], df_all["y"], s=5, color="lightgray", label="All nodes")
    plt.scatter(df_val["x"], df_val["y"], s=20, color="red", label="Validation nodes")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Validation Node Locations")
    plt.legend()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        print(f"Saved validation node plot to {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    plot_validation_nodes(
        "postprocessing/unknowns_at_nodes.csv",
        "postprocessing/validation.csv",
        save_path="postprocessing/validation_visualization.png",
    )
