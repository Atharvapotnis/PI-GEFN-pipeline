import pandas as pd
import numpy as np

import os, sys
path_file_dir = os.path.dirname(os.path.abspath(__file__))

def export_primary_u(v_system, node_coordinates, element_type, path, node_numbers=False):
    """
    Export primary unknowns at nodes to a CSV file with the given file name in the following format:
    <"node_no", "x", "y", "dof1", "dof2", ... ">
    A list of node numbers can be given to only export values at the given nodes.
    Otherwise the values for the unknowns are exported for all nodes of the system.

    Args:
        v_system (np.array):                    nodal unknowns (dofs) of the system for which the system was solved for
        node_coordinates (list):                list of tuples representing the coordinates of nodes (x, y)
        element_type (type):                    type of the class of the system's elements
                                                    provides access to element class variables
        file_name (str):                        name of the output CSV file
        node_numbers (list, optional):          list of node numbers to include in the export
                                                    defaults to False, in which case all node numbers are included

    Raises:
        KeyError:                               error if a node number provided in `node_numbers` does not exist
    """

    # Get number of dofs per element along with their names
    try:
        dof_names = element_type.dof_names
    # TODO: remove when PlaneStress2D4N is implemented
    except:
        dof_names = ["u_x", "u_y"]
    n_dofs_per_node = len(dof_names)
    
    # Convert v_system into a list of number of dofs where each list entry contains a list of the dof's value at each node
    nodal_values_per_dof = v_system.reshape(-1, n_dofs_per_node)

    # Convert node_coordinates list of tuples to a 2D array
    node_coords = np.array(node_coordinates)

    # Create DataFrame of dofs (variable number of headers)
    df_nodal_values_per_dof = pd.DataFrame(nodal_values_per_dof, columns=dof_names)

    # Create DataFrame of node_no, x and y coordinates (fixed number of headers)
    df_nodes = pd.DataFrame({"node_no":[node_no for node_no in range(len(node_coordinates))], "x":node_coords[:,0], "y":node_coords[:,1]})

    # Concatenate all DataFrame objects and format node numbers as integer
    df_concat = pd.concat([df_nodes, df_nodal_values_per_dof], axis=1)
    df_concat["node_no"] = df_concat["node_no"].values.astype(int)

    # If node numbers are given, keep only the values corresponding to the required nodes in given order
    if node_numbers:
        try:
            df_concat = df_concat.loc[node_numbers]
        except KeyError as key_error:
            print("\n\nError: [EXPORT_VALUES_TO_CSV] Node number " + str(key_error.args[0].split()[0][1]) + " was not found. Check if the given node number exists!\n\n")
            sys.exit(1)  # Stops further execution due to the above error.

    # Convert the DataFrame to CSV with the file_name provided by the user
    out_path = str(path)
    if not out_path.endswith(".csv"):
        out_path = f"{out_path}.csv"
    df_concat.to_csv(out_path, sep=',', index=False)

