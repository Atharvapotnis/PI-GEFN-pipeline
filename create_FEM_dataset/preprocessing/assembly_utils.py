import numpy as np


def build_system_matrix(elements, connectivities, n_dofs_in_system, n_dofs_per_node):
    """
    Builds the system matrix K_system by inserting all element matrices at the correct position using the connectivity matrix.
    Iterates over all elements and calls their "build_element_stiffness_matrix" method.
    """
    print("[FE_FUNCTIONS] Building system matrix ... ", end="")

    K_system = np.zeros((n_dofs_in_system, n_dofs_in_system))

    for ele in elements:
        K_element = ele.build_element_stiffness_matrix()
        node_numbers = connectivities[ele.ele_no]

        for i_ele, i_sys in enumerate(node_numbers):
            for j_ele, j_sys in enumerate(node_numbers):
                i_slice_ele = slice(i_ele * n_dofs_per_node, (i_ele + 1) * n_dofs_per_node)
                j_slice_ele = slice(j_ele * n_dofs_per_node, (j_ele + 1) * n_dofs_per_node)

                i_slice_sys = slice(i_sys * n_dofs_per_node, (i_sys + 1) * n_dofs_per_node)
                j_slice_sys = slice(j_sys * n_dofs_per_node, (j_sys + 1) * n_dofs_per_node)

                K_system[i_slice_sys, j_slice_sys] += K_element[i_slice_ele, j_slice_ele]

    print("DONE")
    return K_system


def build_load_vector(elements, connectivities, n_dofs_in_system, n_dofs_per_node, element_loads):
    """
    Builds the system load vector f_system by inserting all element load vectors at the correct position using the connectivity matrix.
    """
    print("[FE_FUNCTIONS] Building load vector ... ", end="")

    f_system = np.zeros((n_dofs_in_system, 1))

    for ele in elements:
        load_dof_numbers = []
        load_values = []
        for ele_load in element_loads:
            if ele_load["ele_no"] == ele.ele_no:
                load_dof_numbers.append(ele_load["dof_no"])
                load_values.append(ele_load["value"])

        f_element = ele.build_element_load_vector(load_dof_numbers, load_values)
        node_numbers = connectivities[ele.ele_no]

        for i_ele, i_sys in enumerate(node_numbers):
            i_slice_ele = slice(i_ele * n_dofs_per_node, (i_ele + 1) * n_dofs_per_node)
            i_slice_sys = slice(i_sys * n_dofs_per_node, (i_sys + 1) * n_dofs_per_node)
            f_system[i_slice_sys] += f_element[i_slice_ele]

    print("DONE")
    return f_system


def apply_neumann_boundary_conditions_v2(f_system, neumann_boundary_conditions, n_dof_per_node):
    """
    Add all nodal loads to the load vector f_system.
    """
    print("[FE_FUNCTIONS] Applying Neumann boundary conditions ... ", end="")

    for n_bc in neumann_boundary_conditions:
        i_position_sys = n_bc["node_no"] * n_dof_per_node + n_bc["dof_no"]
        f_system[i_position_sys] += n_bc["value"]

    print("DONE")
    return f_system


def apply_dirichlet_boundary_conditions_v2(K_system, f_system, dirichlet_boundary_conditions, n_dofs_per_node):
    """
    Apply nodal Dirichlet boundary conditions by modifying system matrix and load vector.
    """
    print("[FE_FUNCTIONS] Applying Dirichlet boundary conditions ... ", end="")

    for d_bc in dirichlet_boundary_conditions:
        i_position_sys = d_bc["node_no"] * n_dofs_per_node + d_bc["dof_no"]
        j_position_sys = i_position_sys

        i_slice_sys = slice(i_position_sys, i_position_sys + 1)
        j_slice_sys = i_slice_sys

        f_system -= K_system[:, j_slice_sys] * d_bc["value"]
        K_system[i_slice_sys, :] *= 0
        K_system[:, j_slice_sys] *= 0

        K_system[i_position_sys][j_position_sys] = 1
        f_system[i_position_sys] = d_bc["value"]

    print("DONE")
    return K_system, f_system


def calculate_resultants(v_system, elements, element_type, connectivities):
    print("[CALCULATE_RESULTANTS] Calculating resultants for each element ... ", end="")
    n_dofs_per_node = len(element_type.dof_names)

    resultants_per_element = []

    for ele in elements:
        node_numbers = connectivities[ele.ele_no]
        v_element = np.zeros((element_type.n_dofs_per_element, 1))

        for i_ele, i_sys in enumerate(node_numbers):
            i_slice_ele = slice(i_ele * n_dofs_per_node, (i_ele + 1) * n_dofs_per_node)
            i_slice_sys = slice(i_sys * n_dofs_per_node, (i_sys + 1) * n_dofs_per_node)
            v_element[i_slice_ele] += v_system[i_slice_sys]

        resultants_per_element.append(ele.calculate_element_resultants(v_element))

    print("DONE")
    return resultants_per_element
