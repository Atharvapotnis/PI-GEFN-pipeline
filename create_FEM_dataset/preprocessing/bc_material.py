import os
import csv
import pandas as pd
from pathlib import Path
import numpy as np

# Base directory for input data
base_dir = os.path.dirname(os.path.abspath(__file__))


def apply_dirichlet_boundary_conditions(conditions):
    """
    Apply Dirichlet boundary conditions based on x or y coordinate values and DOFs.

    The `conditions` dictionary can use either "x" or "y" as keys:
        {
            ("x", 0): {"dofs": [0, 1], "value": 0},  # Apply at x = 0
            ("y", 10): {"dofs": [0], "value": 15}    # Apply at y = 10
        }

    Output:
    - Writes a CSV file with columns: node_no, dof_no, value
    """
    input_data_dir = os.path.join(base_dir, "input_data")
    os.makedirs(input_data_dir, exist_ok=True)

    node_csv = os.path.join(input_data_dir, "node_coordinates.csv")

    # Read node coordinates
    with open(node_csv, "r") as f:
        reader = csv.DictReader(f)
        nodes = [
            {"node_no": int(row["node_no"]), "x": float(row["x"]), "y": float(row["y"])}
            for row in reader
        ]

    # Apply Dirichlet conditions
    dirichlet_rows = []
    for (axis, coord_value), condition in conditions.items():
        dofs = condition["dofs"]
        value = condition["value"]

        for node in nodes:
            node_coord = node[axis]  # node["x"] or node["y"]
            if abs(node_coord - coord_value) < 1e-6:
                for dof in dofs:
                    dirichlet_rows.append([node["node_no"], dof, value])

    # Write to file
    dirichlet_file = os.path.join(input_data_dir, "dirichlet_boundary_conditions.csv")
    with open(dirichlet_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_no", "dof_no", "value"])
        writer.writerows(dirichlet_rows)

    print("Dirichlet boundary conditions applied.")
    print(f"File written to: {dirichlet_file}")


def apply_neumann_boundary_conditions(force):
    """
    Apply Neumann boundary conditions based on x-coordinate values and divide the load
    across the nodes correctly.
    """
    x_value = 0.1  # x-coordinate where the force is applied
    total_force = force
    dof = 0  # Degree of freedom to which the force is applied
    input_data_dir = os.path.join(base_dir, "input_data")
    os.makedirs(input_data_dir, exist_ok=True)

    node_csv = os.path.join(input_data_dir, "node_coordinates.csv")
    with open(node_csv, "r") as f:
        reader = csv.DictReader(f)
        nodes = [
            {"node_no": int(row["node_no"]), "x": float(row["x"]), "y": float(row["y"])}
            for row in reader
        ]

    nodes_at_x = [node for node in nodes if abs(node["x"] - x_value) < 1e-6]
    if len(nodes_at_x) < 2:
        raise ValueError(f"Insufficient nodes found at x = {x_value} to apply the load.")

    nodes_at_x = sorted(nodes_at_x, key=lambda n: n["y"])
    n = len(nodes_at_x)
    unit_load = total_force / (2 * (n - 2) + 2)

    neumann_rows = []
    for i, node in enumerate(nodes_at_x):
        load = unit_load if i == 0 or i == len(nodes_at_x) - 1 else 2 * unit_load
        neumann_rows.append([node["node_no"], dof, load])

    neumann_file = os.path.join(input_data_dir, "neumann_boundary_conditions.csv")
    with open(neumann_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_no", "dof_no", "value"])
        writer.writerows(neumann_rows)

    print("Neumann boundary conditions applied.")
    print(f"File written to: {neumann_file}")


def apply_element_type(type="PlaneStress_2D3N"):
    input_data_dir = os.path.join(base_dir, "input_data")
    os.makedirs(input_data_dir, exist_ok=True)

    file_path = os.path.join(input_data_dir, "fe_settings.csv")

    df = pd.DataFrame({"element_type": [type]})
    df.to_csv(file_path, index=False)


def apply_material_parameters(E=210e9, nu=0.3, thickness=0.001):
    input_data_dir = os.path.join(base_dir, "input_data")
    os.makedirs(input_data_dir, exist_ok=True)

    df_material = pd.DataFrame({
        "material_id": [0],
        "e_modulus": [E],
        "poisson_ratio": [nu],
        "thickness": [thickness]
    })

    material_file = os.path.join(input_data_dir, "material_parameters.csv")
    df_material.to_csv(material_file, index=False)
