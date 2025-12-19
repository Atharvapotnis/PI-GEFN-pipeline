# src/utils.py
import torch
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata
import os
import matplotlib as mpl
import pandas as pd
import matplotlib.tri as mtri
import config
from src import io_paths


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model):
    print(model)
    print(f"\nTotal trainable parameters: {count_parameters(model)}")


def set_color_map(min, max):
    # Get color map 'viridis' and set color for out of bounds values
    color_map = mpl.colormaps["viridis"]
    color_map.set_over("black")
    color_map.set_under("black")

    # if difference between min and max is too small add +-1
    if max - min < 1e-6:
        min = np.around(min - 1, 2)
        max = np.around(max + 1, 2)
    color_limits = (min, max)

    return color_map, color_limits


def set_color_bar_ticks(ticks, limits):
    # Get the difference between min and max limit
    diff = limits[1] - limits[0]

    # Get the differences between min and max values of the color map and the color bar ticks
    min_diff = abs(limits[0] - ticks[0])
    max_diff = abs(limits[1] - ticks[-1])

    # if differences are considerable replace tick values for exact color map limits
    if min_diff > 1e-5 * diff:
        if min_diff < 0.5 * (ticks[1] - ticks[0]):
            ticks = np.insert(ticks[1:], 0, limits[0])
        else:
            ticks = np.insert(ticks[2:], 0, limits[0])
    if max_diff > 1e-5 * diff:
        if max_diff < 0.5 * (ticks[-1] - ticks[-2]):
            ticks = np.append(ticks[:-1], limits[1])
        else:
            ticks = np.append(ticks[:-2], limits[1])

    return ticks


def plot_dofs_in_tris_linear(v_system, node_coordinates, connectivities, dof_names, show_figure, plot_element_bounds, color_limits):
    """
    Creates a matplotlib figure for each kind of degree of freedom separately.
    The degree of freedom is plotted onto the undeformed 2D geometry of the system applying Gouraud shading for smooth (linear)
    interpolation inside a triangular element and using the nodal unknowns of the system, the node coordinates and the connectivity matrix.
    This function is suitable for 2D elements which have three nodes (triangles) and constant or linear shape functions.

    Args:
        v_system (np.array):                        nodal unknowns (dofs) of the system for which the system was solved for
        node_coordinates (list of tuple of float):  coordinates of all nodes
        connectivities (list of tuple of int):      global node numbers corresponding to the nodes of each element
        dof_names (int):                            names of degrees of freedom per node of the element class
        show_figure (bool):                         if True then all figures are shown when directly after having been created
        plot_element_bounds (bool):                 if True then all element boundaries are plotted
        color_limits (tuple):                       if given then those limits are used for color map

    Returns:
        figures (list of matplotlib.figure):        list containing all figures that have been created using matplotlib
    """
    # Line width of the grid line. Set to zero to plot dof without outlining the mesh.
    plot_grid_lw = 0.5

    # Initialize list of figures that are created
    figures = []

    # number of degrees of freedom per node
    n_dofs_per_node = len(dof_names)

    for dof_no, dof_name in enumerate(dof_names):
        # Create plot
        fig, ax = plt.subplots()

        x_per_element = []
        y_per_element = []
        v_per_element = []

        # Get x, y coordinate and data information for each element separately
        for node_no_a, node_no_b, node_no_c in connectivities:
            # Get node coordinates for element
            coord_a = node_coordinates[node_no_a]
            coord_b = node_coordinates[node_no_b]
            coord_c = node_coordinates[node_no_c]
            x_per_element.append(np.array([coord_a[0], coord_b[0], coord_c[0]]))
            y_per_element.append(np.array([coord_a[1], coord_b[1], coord_c[1]]))

            # Get dof data for element
            v_a = v_system[node_no_a * n_dofs_per_node + dof_no][0]
            v_b = v_system[node_no_b * n_dofs_per_node + dof_no][0]
            v_c = v_system[node_no_c * n_dofs_per_node + dof_no][0]
            v_per_element.append(np.array([v_a, v_b, v_c]))

        # Set color map and its limits according to min and max values of the dof's values or user-defined
        c_limit_min = color_limits[0] if color_limits else np.min(v_per_element)
        c_limit_max = color_limits[1] if color_limits else np.max(v_per_element)
        c_map, c_limits = set_color_map(min=c_limit_min, max=c_limit_max)

        # Plot all elements
        for x, y, v in zip(x_per_element, y_per_element, v_per_element):
            tris = mtri.Triangulation(x, y, [[0, 1, 2]])
            plt.tripcolor(tris, v, shading="gouraud", cmap=c_map, clim=c_limits)
            if plot_element_bounds:
                plt.triplot(tris, "k-", linewidth=plot_grid_lw)

        # Format plot
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_xlim((np.min(x_per_element) - 0.002, np.max(x_per_element) + 0.002))
        ax.set_ylim((np.min(y_per_element) - 0.002, np.max(y_per_element) + 0.002))
        ax.set_aspect("equal", "box")
        cbar = plt.colorbar()
        cbar.set_ticks(set_color_bar_ticks(cbar.get_ticks(), c_limits))
        cbar.ax.set_ylabel(dof_name)

        fig.tight_layout()
        if show_figure:
            plt.show(block=False)
        figures.append(fig)

    return figures


def plot_displacement_component(
    u_pred,
    graph_number,
    data_root=None,
    save_dir="parameterized_2d_plate_with_hole_dogbone_material_param/results/interpolated",
    title=None,
):
    """
    Plots u_x and u_y components on the mesh for a given graph_number using predicted displacements.

    Args:
        u_pred (torch.Tensor): Predicted displacements, shape [N, 2] (u_x, u_y per node)
        graph_number (int): Index of the graph (folder and file names)
        data_root (str): Root folder where graph folders are stored
        save_dir (str): Directory to save output plots
        title (str, optional): Custom title for the plot (added on each figure)
    """
    # ---------------------------
    # 1) Load mesh data
    # ---------------------------
    if data_root is None:
        data_root = config.DATA_DIR
    io_paths.set_data_root(data_root)
    folder_path = os.path.join(data_root, str(graph_number))

    node_file = io_paths.node_csv(graph_number)
    elem_file = io_paths.elements_csv(graph_number)

    # Fallback to unsuffixed names if needed
    if not node_file.exists():
        alt_node = io_paths.data_folder(graph_number) / "node_coordinates.csv"
        node_file = alt_node if alt_node.exists() else node_file
    if not elem_file.exists():
        alt_elem = io_paths.data_folder(graph_number) / "elements.csv"
        elem_file = alt_elem if alt_elem.exists() else elem_file

    df_nodes = pd.read_csv(node_file)
    node_coordinates = [tuple(row[["x", "y"]]) for _, row in df_nodes.iterrows()]

    df_elems = pd.read_csv(elem_file, usecols=["node_A", "node_B", "node_C"])
    connectivities = [tuple(int(v) for v in row) for row in df_elems.values]

    # ---------------------------
    # 2) Convert u_pred to v_system
    # ---------------------------
    u_pred_np = u_pred.cpu().numpy()
    N = u_pred_np.shape[0]
    v_system = np.empty((2 * N, 1))
    v_system[0::2, 0] = u_pred_np[:, 0]
    v_system[1::2, 0] = u_pred_np[:, 1]

    # ---------------------------
    # 3) Plot
    # ---------------------------
    dof_names = ["u_x", "u_y"]
    figures = plot_dofs_in_tris_linear(
        v_system,
        node_coordinates,
        connectivities,
        dof_names,
        show_figure=False,
        plot_element_bounds=True,
        color_limits=None,
    )

    # Add title if provided
    if title:
        for fig, name in zip(figures, dof_names):
            ax = fig.gca()
            ax.set_title(f"{title} - {name}")

    # ---------------------------
    # 4) Save
    # ---------------------------
    os.makedirs(save_dir, exist_ok=True)
    for fig, name in zip(figures, dof_names):
        save_path = os.path.join(save_dir, f"{name}_graph{graph_number}.png")
        fig.savefig(save_path)
        plt.close(fig)
        print(f"Saved {save_path}")

    return figures


def get_device():
    """Return cuda if available, else cpu"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_displacement_errors_from_graph(u_pred, graph, save_dir="parameterized_2d_plate/results/interpolated"):
    """
    Plots absolute error in u_x and u_y using ground truth from graph.unknowns_full.

    Args:
        u_pred: [N, 2] predicted displacement
        graph: PyG Data object containing .pos and .unknowns_full
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)

    # Ground truth displacements [N, 2]
    u_true = graph.unknowns_full[:, 3:5]  # columns u, v

    # Compute absolute error
    error = torch.abs(u_pred.cpu() - u_true.cpu())
    pos = graph.pos.cpu().numpy()

    for i, comp in enumerate(["ux", "uy"]):
        plt.figure(figsize=(6, 4))
        plt.scatter(pos[:, 0], pos[:, 1], c=error[:, i], cmap="plasma", s=20)
        plt.colorbar(label=f"Absolute Error in {comp}")
        plt.title(f"{comp} Prediction Error")
        plt.axis("equal")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.tight_layout()
        file_path = f"{save_dir}/{comp}_error.png"
        plt.savefig(file_path, dpi=300)
        plt.close()
        print(f"Saved {comp} error plot to {file_path}")


def convert_graph_to_double(graph):
    for key in graph.keys():
        item = graph[key]
        if isinstance(item, torch.Tensor) and item.dtype.is_floating_point:
            graph[key] = item.to(torch.float64)
    return graph
