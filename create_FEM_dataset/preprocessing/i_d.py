import pandas as pd
import numpy as np

import os

from create_FEM_dataset.preprocessing.element_details import PS_2D3N

def processing():
    # Set path to input files
    path_file_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_data")
    ele_types = {'PlaneStress_2D3N':PS_2D3N}
    df_settings = pd.read_csv(os.path.join(path_file_dir, "fe_settings.csv"), header=0)
    settings = df_settings.to_dict(orient='records')[0]
    if settings['element_type'] in ele_types:
        ele_type = ele_types[settings['element_type']]
        settings['element_type'] = ele_type
    # Read node_coordinates.csv to a pandas DataFrame object
    df_coords = pd.read_csv(os.path.join(path_file_dir, "node_coordinates.csv"), header=0)
    df_coords.pop(df_coords.columns[0])
    node_coordinates = [tuple(coords) for coords in df_coords.values.tolist()]

    df_elements = pd.read_csv(os.path.join(path_file_dir, "elements.csv"), header=0)
    material_id_per_element = df_elements['material_id'].tolist()
    df_elements.pop(df_elements.columns[0])
    df_elements = df_elements.drop('material_id', axis=1)
    connectivities = [tuple(connect) for connect in df_elements.values.tolist()]

    df_material = pd.read_csv(os.path.join(path_file_dir, "material_parameters.csv"), header=0, dtype={'material_id': str})
    df_material = df_material.set_index('material_id')
    material_ids = df_material.to_dict(orient='index')

    df_loads = pd.read_csv(os.path.join(path_file_dir, "element_loads.csv"), header=0)
    ele_loads = df_loads.to_dict(orient='records')

    df_neumann_bc = pd.read_csv(os.path.join(path_file_dir, "neumann_boundary_conditions.csv"), header=0)
    neumann_boundary_conditions = df_neumann_bc.to_dict(orient='records')

    df_dirichlet_bc = pd.read_csv(os.path.join(path_file_dir, "dirichlet_boundary_conditions.csv"), header=0)
    dirichlet_boundary_conditions = df_dirichlet_bc.to_dict(orient='records')

    elements = []
    for ele_no, connect in enumerate(connectivities):
        coords = []
        # Get node coordinates for all global node numbers "node_no" of the nodes of the element stored in "connect"
        for node_no in connect:
            # if node number can not be converted to integer it is "nan" and will be ignored
            try:
                node_no = int(node_no)
                try:
                    coords.append( node_coordinates[node_no] )
                except:
                    raise IndexError("\n\nError: [INPUT_DATA] Node No. " + str(node_no) + " that was given for element No. " + str(ele_no) + " does not exist in node coordinates. Please check elements.csv.")
            except:
                print("\nWarning: [INPUT_DATA] No valid node number given for connectivity of element No. " + str(ele_no) + ". Please check elements.csv.")
        ele_material_id = material_id_per_element[ele_no]
        try:
            ele_material_params = material_ids[str(ele_material_id)]
        except:
            raise IndexError("\n\nError: [INPUT_DATA] Material ID '" + str(ele_material_id) + "' that was given for element No. " + str(ele_no) + " does not exist in material_parameters.csv.")
        elements.append( ele_type(ele_no, coords, ele_material_params) )

    # Create data dictionary
    data = {"settings":settings, "node_coordinates":node_coordinates, "connectivities":connectivities, "elements":elements,
            "element_loads":ele_loads, "neumann_boundary_conditions":neumann_boundary_conditions, "dirichlet_boundary_conditions":dirichlet_boundary_conditions}
    return data
