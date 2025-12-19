import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve
from scipy.sparse import csc_matrix
import os

from create_FEM_dataset.preprocessing.i_d import processing
from create_FEM_dataset.preprocessing.assembly_utils import (
    build_system_matrix,
    build_load_vector,
    apply_neumann_boundary_conditions_v2,
    apply_dirichlet_boundary_conditions_v2,
)
from create_FEM_dataset.postprocessing.csv_export import export_primary_u
from src import io_paths



def fem_run(id_number=1):
    
    # Read and process data files
    data = processing()

    # Extract and calculate relevant variables from input data
    n_dofs_per_node = len(data["settings"]["element_type"].dof_names)       # number of nodal unknowns (dof) per node (e.g. displacements or temperature)
    n_nodes_in_system = len(data["node_coordinates"])                       # total number of nodes in the system
    n_dofs_in_system = n_dofs_per_node * n_nodes_in_system                  # total number of unknowns, which is the total number of degrees of freedom (dof)


    # Build the system matrix K_system by inserting all element matrices at the correct position using the connectivity matrix
    K_system = build_system_matrix(data["elements"], data["connectivities"], n_dofs_in_system, n_dofs_per_node)

    # Build the system load vector f_system by inserting all element load vectors at the correct position using the connectivity matrix
    f_system = build_load_vector(data["elements"], data["connectivities"], n_dofs_in_system, n_dofs_per_node, data["element_loads"])


    # Add all Neumann boundary conditions to the load vector (e.g force at a node)
    f_system = apply_neumann_boundary_conditions_v2(f_system, data["neumann_boundary_conditions"], n_dofs_per_node)

    # Apply nodal Dirichlet boundary conditions by modifying system matrix and load vector (e.g. support at a node)
    K_system, f_system = apply_dirichlet_boundary_conditions_v2(K_system, f_system, data["dirichlet_boundary_conditions"], n_dofs_per_node)
    # Assuming id_number, K_system, and f_system are already defined
    folder_path = io_paths.data_folder(id_number)

    # Create the folder if it doesn't exist
    os.makedirs(folder_path, exist_ok=True)

    # Save the files
    np.save(folder_path / f"K_{id_number}.npy", K_system) #required 1
    np.save(folder_path / f"f_{id_number}.npy", f_system) #required 2
    K_sparse = csc_matrix(K_system)
    v_system = spsolve(K_sparse, f_system)
    v_system = v_system.reshape(-1, 1)  # Convert to explicit column vector
    export_primary_u(v_system, data["node_coordinates"], data["settings"]["element_type"], folder_path / f"unknowns_at_nodes_{id_number}") 
