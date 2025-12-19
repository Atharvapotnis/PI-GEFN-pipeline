import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

def plot_2d4n_mesh(node_coordinates, connectivities, show_figure=True, plot_grid_lw=0.5):
    """
    Plots the 2D quadrilateral mesh without any resultants.

    Args:
        node_coordinates (list of tuple of float): Coordinates of all nodes.
        connectivities (list of tuple of int): Global node numbers corresponding to the nodes of each element.
        show_figure (bool): If True, shows the figure after creation.
        plot_grid_lw (float): Line width of the element boundaries.

    Returns:
        figure (matplotlib.figure): Figure containing the mesh plot.
    """
    fig, ax = plt.subplots()

    # Loop through all elements and plot their boundaries
    for ele_no, connectivity in enumerate(connectivities):
        node_no_a, node_no_b, node_no_c, node_no_d = connectivity
        
        # Get node coordinates for element
        coord_a = node_coordinates[node_no_a]
        coord_b = node_coordinates[node_no_b]
        coord_c = node_coordinates[node_no_c]
        coord_d = node_coordinates[node_no_d]
        
        # Define element boundary
        xy_contour = [coord_a, coord_b, coord_c, coord_d, coord_a]
        
        # Plot element boundary
        plt.plot([x for x, y in xy_contour], [y for x, y in xy_contour], 'k-', linewidth=plot_grid_lw)

    # Format plot
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')
    ax.set_aspect('equal', 'box')

    fig.tight_layout()
    if show_figure: 
        plt.show(block=False)

    return fig


def plot_2d3n_mesh(node_coordinates, connectivities, show_figure=True, plot_grid_lw=0.5):
    """
    Plots the 2D triangular (3-node) mesh without any resultants.

    Args:
        node_coordinates (list of tuple of float): Coordinates of all nodes.
        connectivities (list of tuple of int): Global node numbers corresponding to the nodes of each element.
        show_figure (bool): If True, shows the figure after creation.
        plot_grid_lw (float): Line width of the element boundaries.

    Returns:
        figure (matplotlib.figure): Figure containing the mesh plot.
    """
    fig, ax = plt.subplots()

    # Extract X and Y coordinates
    x_all = [coord[0] for coord in node_coordinates]
    y_all = [coord[1] for coord in node_coordinates]

    # Create a triangulation object using Matplotlib's Triangulation
    triangles = np.array(connectivities)
    triangulation = mtri.Triangulation(x_all, y_all, triangles)

    # Plot the mesh
    ax.triplot(triangulation, 'k-', linewidth=plot_grid_lw)

    # Format plot
    ax.set_xlabel(r'$x$')
    ax.set_ylabel(r'$y$')
    ax.set_aspect('equal', 'box')

    fig.tight_layout()
    if show_figure:
        plt.show(block=False)

    return fig


def plot_2d6n_mesh(node_coordinates, connectivities, show_figure=True, plot_grid_lw=0.5):
    """
    Plots the 2D quadratic triangular (6-node) mesh without any resultants.

    Args:
        node_coordinates (list of tuple of float): Coordinates of all nodes.
        connectivities (list of tuple of int): Global node numbers corresponding to the nodes of each element.
        show_figure (bool): If True, shows the figure after creation.
        plot_grid_lw (float): Line width of the element boundaries.

    Returns:
        figure (matplotlib.figure): Figure containing the mesh plot.
    """
    fig, ax = plt.subplots()

    # Extract X and Y coordinates
    x_all = [coord[0] for coord in node_coordinates]
    y_all = [coord[1] for coord in node_coordinates]

    # Prepare element edges
    for ele_no, connectivity in enumerate(connectivities):
        node_no_a, node_no_b, node_no_c, node_no_ab, node_no_bc, node_no_ca = connectivity

        # Get coordinates for the 6-node triangular element
        coord_a = node_coordinates[node_no_a]
        coord_b = node_coordinates[node_no_b]
        coord_c = node_coordinates[node_no_c]
        coord_ab = node_coordinates[node_no_ab]  # Midpoint (A-B)
        coord_bc = node_coordinates[node_no_bc]  # Midpoint (B-C)
        coord_ca = node_coordinates[node_no_ca]  # Midpoint (C-A)

        # Define element boundary lines
        triangle_edges = [
            (coord_a, coord_ab), (coord_ab, coord_b),
            (coord_b, coord_bc), (coord_bc, coord_c),
            (coord_c, coord_ca), (coord_ca, coord_a)
        ]

        # Plot element edges
        for edge in triangle_edges:
            x_vals, y_vals = zip(*edge)
            ax.plot(x_vals, y_vals, 'k-', linewidth=plot_grid_lw)

    # Format plot
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")

    fig.tight_layout()
    if show_figure:
        plt.show(block=False)

    return fig


def plot_2d8n_mesh(node_coordinates, connectivities, show_figure=True, plot_grid_lw=0.5):
    """
    Plots the 2D quadratic quadrilateral (8-node) mesh without any resultants.

    Args:
        node_coordinates (list of tuple of float): Coordinates of all nodes.
        connectivities (list of tuple of int): Global node numbers corresponding to the nodes of each element.
        show_figure (bool): If True, shows the figure after creation.
        plot_grid_lw (float): Line width of the element boundaries.

    Returns:
        figure (matplotlib.figure): Figure containing the mesh plot.
    """
    fig, ax = plt.subplots()

    # Loop through all elements
    for ele_no, connectivity in enumerate(connectivities):
        node_no_a, node_no_b, node_no_c, node_no_d, node_no_ab, node_no_bc, node_no_cd, node_no_da = connectivity

        # Get coordinates for the 8-node quadratic quadrilateral element
        coord_a = node_coordinates[node_no_a]   # Bottom-left
        coord_b = node_coordinates[node_no_b]   # Bottom-right
        coord_c = node_coordinates[node_no_c]   # Top-right
        coord_d = node_coordinates[node_no_d]   # Top-left
        coord_ab = node_coordinates[node_no_ab] # Midpoint (A-B)
        coord_bc = node_coordinates[node_no_bc] # Midpoint (B-C)
        coord_cd = node_coordinates[node_no_cd] # Midpoint (C-D)
        coord_da = node_coordinates[node_no_da] # Midpoint (D-A)

        # Define element boundary lines
        quadrilateral_edges = [
            (coord_a, coord_ab), (coord_ab, coord_b),
            (coord_b, coord_bc), (coord_bc, coord_c),
            (coord_c, coord_cd), (coord_cd, coord_d),
            (coord_d, coord_da), (coord_da, coord_a)
        ]

        # Plot element edges
        for edge in quadrilateral_edges:
            x_vals, y_vals = zip(*edge)
            ax.plot(x_vals, y_vals, 'k-', linewidth=plot_grid_lw)

    # Format plot
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")

    fig.tight_layout()
    if show_figure:
        plt.show(block=False)

    return fig


def plot_2d9n_mesh(node_coordinates, connectivities, show_figure=True, plot_grid_lw=0.5):
    """
    Plots the 2D quadratic quadrilateral (9-node) mesh without any resultants.

    Args:
        node_coordinates (list of tuple of float): Coordinates of all nodes.
        connectivities (list of tuple of int): Global node numbers corresponding to the nodes of each element.
        show_figure (bool): If True, shows the figure after creation.
        plot_grid_lw (float): Line width of the element boundaries.

    Returns:
        figure (matplotlib.figure): Figure containing the mesh plot.
    """
    fig, ax = plt.subplots()

    # Loop through all elements
    for ele_no, connectivity in enumerate(connectivities):
        node_no_a, node_no_b, node_no_c, node_no_d, node_no_ab, node_no_bc, node_no_cd, node_no_da, node_no_m = connectivity

        # Get coordinates for the 9-node quadratic quadrilateral element
        coord_a = node_coordinates[node_no_a]   # Bottom-left
        coord_b = node_coordinates[node_no_b]   # Bottom-right
        coord_c = node_coordinates[node_no_c]   # Top-right
        coord_d = node_coordinates[node_no_d]   # Top-left
        coord_ab = node_coordinates[node_no_ab] # Midpoint (A-B)
        coord_bc = node_coordinates[node_no_bc] # Midpoint (B-C)
        coord_cd = node_coordinates[node_no_cd] # Midpoint (C-D)
        coord_da = node_coordinates[node_no_da] # Midpoint (D-A)
        coord_m = node_coordinates[node_no_m]   # Center node

        # Define element boundary lines
        quadrilateral_edges = [
            (coord_a, coord_ab), (coord_ab, coord_b),
            (coord_b, coord_bc), (coord_bc, coord_c),
            (coord_c, coord_cd), (coord_cd, coord_d),
            (coord_d, coord_da), (coord_da, coord_a)
        ]

        # Plot element edges
        for edge in quadrilateral_edges:
            x_vals, y_vals = zip(*edge)
            ax.plot(x_vals, y_vals, 'k-', linewidth=plot_grid_lw)

    # Format plot
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_aspect("equal")

    fig.tight_layout()
    if show_figure:
        plt.show(block=False)

    return fig
