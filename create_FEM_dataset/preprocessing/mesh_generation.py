import gmsh
import os
import json
import csv
import pandas as pd
from pathlib import Path
import shutil
import numpy as np

from src import io_paths

base_dir = os.path.dirname(os.path.abspath(__file__))


def swap_and_sort_node_numbers():
    """
    Swap node numbers in node_coordinates.csv and elements.csv files, and ensure sorted output.
    """
    node1 = 0
    node2 = 1
    input_data_dir = os.path.join(base_dir, "input_data")
    os.makedirs(input_data_dir, exist_ok=True)

    node_file = os.path.join(input_data_dir, "node_coordinates.csv")
    element_file = os.path.join(input_data_dir, "elements.csv")

    nodes = []
    with open(node_file, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            node_no = int(row[0])
            if node_no == node1:
                row[0] = node2
            elif node_no == node2:
                row[0] = node1
            nodes.append(row)

    nodes.sort(key=lambda x: int(x[0]))
    with open(node_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(nodes)

    elements = []
    with open(element_file, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        elements.append(header)
        for row in reader:
            elements.append([
                row[0],
                row[1],
                *[node2 if int(n) == node1 else node1 if int(n) == node2 else n for n in row[2:]],
            ])

    with open(element_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(elements)

    print(f"Node numbers {node1} and {node2} swapped and sorted in CSV files.")


def swapping(id_number):
    copy_to_dir = io_paths.data_root() / str(id_number)
    input_data_dir = os.path.join(base_dir, "input_data")
    node_file = os.path.join(input_data_dir, "node_coordinates.csv")
    element_file = os.path.join(input_data_dir, "elements.csv")
    os.makedirs(copy_to_dir, exist_ok=True)
    shutil.copy(node_file, copy_to_dir / f"node_coordinates_{id_number}.csv")
    shutil.copy(element_file, copy_to_dir / f"elements_{id_number}.csv")
    print(f"Copied node_coordinates.csv and elements.csv to {copy_to_dir}")



def generate_2d_bottom_half_fillet_plate_with_hole(
    output_dir=None,
    mesh_type="tria",
    geometry_params=None,
    mesh_size=0.5,
    element_order=2,
    incomplete=0,
    id_number=0,
):
    gmsh.initialize()
    gmsh.model.add("Fillet_Plate_With_Hole_2D")

    if geometry_params is None:
        geometry_params = {
            "plate_length": 0.085,
            "plate_width": 0.02,
            "hole_radius": 0.004,
            "rect_width_L": 0.015,
            "rect_height_L": 0.03,
            "fillet_radius_L": 0.025,
        }

    plate_length = geometry_params["plate_length"]
    plate_width = geometry_params["plate_width"]
    hole_radius = geometry_params["hole_radius"]
    rect_width_L = geometry_params["rect_width_L"]
    rect_height_L = geometry_params["rect_height_L"]
    fillet_radius_L = geometry_params["fillet_radius_L"]

    if output_dir is None:
        output_dir = os.path.join(base_dir, "preprocessing")
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "geometry_params.json"), "w") as json_file:
        json.dump(geometry_params, json_file)

    plate_x = 0.015
    plate_y = 0.005
    rectangle = gmsh.model.occ.addRectangle(plate_x, plate_y, 0, plate_length, plate_width)
    hole_center_x = 0.06
    hole_center_y = (plate_width / 2) + plate_y
    hole = gmsh.model.occ.addDisk(hole_center_x, hole_center_y, 0, hole_radius, hole_radius)

    plate_with_hole = gmsh.model.occ.cut([(2, rectangle)], [(2, hole)])
    gmsh.model.occ.synchronize()

    rect_x_L = 0.0
    rect_y_L = 0.0
    rectangle_left = gmsh.model.occ.addRectangle(rect_x_L, rect_y_L, 0, rect_width_L, rect_height_L)

    fillet_top = gmsh.model.occ.addDisk(rect_x_L + rect_width_L, rect_y_L + rect_height_L + 0.020, 0, fillet_radius_L, fillet_radius_L)
    fillet_bottom = gmsh.model.occ.addDisk(rect_x_L + rect_width_L, rect_y_L - 0.020, 0, fillet_radius_L, fillet_radius_L)

    filleted_region = gmsh.model.occ.cut([(2, rectangle_left)], [(2, fillet_top), (2, fillet_bottom)])
    gmsh.model.occ.synchronize()

    combined_geometry = gmsh.model.occ.fuse(plate_with_hole[0], filleted_region[0])
    gmsh.model.occ.synchronize()

    cut_y_limit = 0.015
    bounding_rect = gmsh.model.occ.addRectangle(0.0, 0.0, 0, plate_length + rect_width_L, cut_y_limit)
    cut_geometry = gmsh.model.occ.intersect(combined_geometry[0], [(2, bounding_rect)])
    gmsh.model.occ.synchronize()

    final_geometry = cut_geometry if cut_geometry[0] else combined_geometry

    gmsh.model.addPhysicalGroup(2, [entity[1] for entity in final_geometry[0]], tag=1)
    gmsh.model.setPhysicalName(2, 1, "Bottom_Half_Plate")

    hole_curves = gmsh.model.getEntitiesInBoundingBox(
        hole_center_x - hole_radius * 1.1,
        hole_center_y - hole_radius * 1.1,
        -1e-3,
        hole_center_x + hole_radius * 1.1,
        hole_center_y + hole_radius * 1.1,
        1e-3,
        dim=1,
    )
    hole_curve_tags = [tag for (dim, tag) in hole_curves if dim == 1]

    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "EdgesList", hole_curve_tags)

    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", mesh_size / 2)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", mesh_size * 2)
    gmsh.model.mesh.field.setNumber(2, "DistMin", hole_radius * 1.5)
    gmsh.model.mesh.field.setNumber(2, "DistMax", hole_radius * 5)
    gmsh.model.mesh.field.setAsBackgroundMesh(2)

    gmsh.option.setNumber("Mesh.Algorithm", 8 if mesh_type == "quad" else 6)
    gmsh.option.setNumber("Mesh.ElementOrder", element_order)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", incomplete)
    gmsh.option.setNumber("Mesh.RecombineAll", 1 if mesh_type == "quad" else 0)

    gmsh.model.mesh.setSize(
        gmsh.model.getBoundary([(2, final_geometry[0][0][1])], recursive=True),
        mesh_size
    )

    gmsh.model.mesh.generate(2)
    gmsh.write(os.path.join(output_dir, "mesh.msh"))
    print(f"Mesh generated and saved to {output_dir}/mesh.msh")

    nodes = gmsh.model.mesh.getNodes()
    input_data_dir = os.path.join(base_dir, "input_data")
    os.makedirs(input_data_dir, exist_ok=True)
    node_file = os.path.join(input_data_dir, "node_coordinates.csv")
    os.makedirs(os.path.dirname(node_file), exist_ok=True)
    with open(node_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["node_no", "x", "y"])
        for i, node_id in enumerate(nodes[0]):
            x, y, z = nodes[1][i * 3:(i + 1) * 3]
            writer.writerow([int(node_id - 1), x, y])

    elements = gmsh.model.mesh.getElements()
    element_file = os.path.join(input_data_dir, "elements.csv")
    with open(element_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        for ele_type, ele_tags, ele_nodes in zip(elements[0], elements[1], elements[2]):
            if element_order == 1:
                if ele_type == 3:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "node_D"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i*4:(i+1)*4]]])
                elif ele_type == 2:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i*3:(i+1)*3]]])
            elif element_order == 2:
                if ele_type == 16:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "node_D", "mid_AB", "mid_BC", "mid_CD", "mid_DA"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n-1) for n in ele_nodes[i*8:(i+1)*8]]])
                elif ele_type == 9:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "mid_AB", "mid_BC", "mid_CA"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n-1) for n in ele_nodes[i*6:(i+1)*6]]])
                elif ele_type == 10:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "node_D", "mid_AB", "mid_BC", "mid_CD", "mid_DA", "mid"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n-1) for n in ele_nodes[i*9:(i+1)*9]]])
    swap_and_sort_node_numbers()
    copy_to_dir = io_paths.data_root() / str(id_number)

    os.makedirs(copy_to_dir, exist_ok=True)
    shutil.copy(node_file, copy_to_dir / f"node_coordinates_{id_number}.csv")
    shutil.copy(element_file, copy_to_dir / f"elements_{id_number}.csv")
    print(f"Copied node_coordinates.csv and elements.csv to {copy_to_dir}")

    gmsh.finalize()


def generate_2d_fillet_plate_with_hole(
    output_dir="preprocessing",
    mesh_type="tria",
    geometry_params=None,
    mesh_size=0.5,
    element_order=2,
    incomplete=0,
    id_number=0,
):
    gmsh.initialize()
    gmsh.model.add("Fillet_Plate_With_Hole_2D")

    if geometry_params is None:
        geometry_params = {
            "plate_length": 0.085,
            "plate_width": 0.02,
            "hole_radius": 0.004,
            "rect_width_L": 0.015,
            "rect_height_L": 0.03,
            "fillet_radius_L": 0.025,
        }

    plate_length = geometry_params["plate_length"]
    plate_width = geometry_params["plate_width"]
    hole_radius = geometry_params["hole_radius"]
    rect_width_L = geometry_params["rect_width_L"]
    rect_height_L = geometry_params["rect_height_L"]
    fillet_radius_L = geometry_params["fillet_radius_L"]

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "geometry_params.json"), "w") as json_file:
        json.dump(geometry_params, json_file)

    plate_x = 0.015
    plate_y = 0.005
    rectangle = gmsh.model.occ.addRectangle(plate_x, plate_y, 0, plate_length, plate_width)

    hole_center_x = 0.06
    hole_center_y = (plate_width / 2) + plate_y
    hole = gmsh.model.occ.addDisk(hole_center_x, hole_center_y, 0, hole_radius, hole_radius)

    plate_with_hole = gmsh.model.occ.cut([(2, rectangle)], [(2, hole)])
    gmsh.model.occ.synchronize()

    rect_x_L = 0.0
    rect_y_L = 0.0
    rectangle_left = gmsh.model.occ.addRectangle(rect_x_L, rect_y_L, 0, rect_width_L, rect_height_L)

    circle_center_x_L = rect_x_L + rect_width_L
    circle_center_y_top_L = rect_y_L + rect_height_L + 0.020
    circle_center_y_bottom_L = rect_y_L - 0.020

    fillet_top = gmsh.model.occ.addDisk(circle_center_x_L, circle_center_y_top_L, 0, fillet_radius_L, fillet_radius_L)
    fillet_bottom = gmsh.model.occ.addDisk(circle_center_x_L, circle_center_y_bottom_L, 0, fillet_radius_L, fillet_radius_L)

    filleted_region = gmsh.model.occ.cut([(2, rectangle_left)], [(2, fillet_top), (2, fillet_bottom)])
    gmsh.model.occ.synchronize()

    combined_geometry = gmsh.model.occ.fuse(plate_with_hole[0], filleted_region[0])
    gmsh.model.occ.synchronize()

    if not combined_geometry[0]:
        print("Fusing failed; using original geometries instead.")
        combined_geometry = plate_with_hole

    gmsh.model.addPhysicalGroup(2, [entity[1] for entity in combined_geometry[0]], tag=1)
    gmsh.model.setPhysicalName(2, 1, "Plate_with_Hole")

    gmsh.option.setNumber("Mesh.Algorithm", 8 if mesh_type == "quad" else 6)
    gmsh.option.setNumber("Mesh.ElementOrder", element_order)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", incomplete)
    gmsh.option.setNumber("Mesh.RecombineAll", 1 if mesh_type == "quad" else 0)
    gmsh.model.mesh.setSize(gmsh.model.getBoundary([(2, combined_geometry[0][0][1])], recursive=True), mesh_size)
    gmsh.model.mesh.generate(2)
    gmsh.write(os.path.join(output_dir, "mesh.msh"))
    print(f"Mesh generated and saved to {output_dir}/mesh.msh")

    nodes = gmsh.model.mesh.getNodes()
    elements = gmsh.model.mesh.getElements()

    input_data_dir = os.path.join(base_dir, "input_data")
    os.makedirs(input_data_dir, exist_ok=True)
    node_file = os.path.join(input_data_dir, "node_coordinates.csv")
    with open(node_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["node_no", "x", "y"])
        node_tags = nodes[0]
        node_coords = nodes[1]
        for i, node_id in enumerate(node_tags):
            x, y, z = node_coords[i * 3:(i + 1) * 3]
            writer.writerow([int(node_id - 1), x, y])

    element_file = os.path.join(input_data_dir, "elements.csv")
    with open(element_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        for ele_type, ele_tags, ele_nodes in zip(elements[0], elements[1], elements[2]):
            if element_order == 1:
                if ele_type == 3:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "node_D"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 4:(i + 1) * 4]]])
                elif ele_type == 2:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 3:(i + 1) * 3]]])
            elif element_order == 2:
                if ele_type == 16:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "node_D", "mid_AB", "mid_BC", "mid_CD", "mid_DA"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 8:(i + 1) * 8]]])
                elif ele_type == 9:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "mid_AB", "mid_BC", "mid_CA"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 6:(i + 1) * 6]]])


    swap_and_sort_node_numbers()
    copy_to_dir = io_paths.data_root() / str(id_number)

    os.makedirs(copy_to_dir, exist_ok=True)
    shutil.copy(node_file, copy_to_dir / f"node_coordinates_{id_number}.csv")
    shutil.copy(element_file, copy_to_dir / f"elements_{id_number}.csv")
    print(f"Copied node_coordinates.csv and elements.csv to {copy_to_dir}")
    gmsh.finalize()


def generate_bottom_half_plate_with_hole(
    output_dir=None,
    mesh_type="tria",
    mesh_size=0.5,
    element_order=1,
    geometry_params=None,# Will not be used in this function but placed for consistency
    incomplete=0,
    plate_length=0.1,
    full_plate_width=0.02,
    hole_radius=0.004,
    id_number=0,
):
    gmsh.initialize()
    gmsh.model.add("Bottom_Half_Plate_With_Hole_2D")

    half_plate_width = full_plate_width / 2
    output_dir = os.path.join(base_dir, "preprocessing")
    os.makedirs(output_dir, exist_ok=True)
    geometry_params = {
        "plate_length": plate_length,
        "plate_width": half_plate_width,
        "hole_radius": hole_radius,
    }
    with open(os.path.join(output_dir, "bottom_half_geometry_params.json"), "w") as json_file:
        json.dump(geometry_params, json_file)

    rectangle = gmsh.model.occ.addRectangle(0, 0, 0, plate_length, half_plate_width)
    hole_center_x = plate_length / 2
    hole_center_y = full_plate_width / 2
    circle = gmsh.model.occ.addDisk(hole_center_x, hole_center_y, 0, hole_radius, hole_radius)

    cut = gmsh.model.occ.cut([(2, rectangle)], [(2, circle)])
    gmsh.model.occ.synchronize()

    circle_curves = gmsh.model.getEntitiesInBoundingBox(
        hole_center_x - hole_radius * 1.1,
        hole_center_y - hole_radius * 1.1,
        -1e-3,
        hole_center_x + hole_radius * 1.1,
        hole_center_y + hole_radius * 1.1,
        1e-3,
        dim=1,
    )
    hole_curve_tags = [tag for (dim, tag) in circle_curves if dim == 1]

    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "EdgesList", hole_curve_tags)

    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", mesh_size / 2)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", mesh_size * 2)
    gmsh.model.mesh.field.setNumber(2, "DistMin", hole_radius * 1.5)
    gmsh.model.mesh.field.setNumber(2, "DistMax", hole_radius * 5)

    gmsh.model.mesh.field.setAsBackgroundMesh(2)

    gmsh.model.addPhysicalGroup(2, [entity[1] for entity in cut[0]], tag=1)
    gmsh.model.setPhysicalName(2, 1, "Bottom_Half_Plate_with_Hole")

    gmsh.option.setNumber("Mesh.Algorithm", 8 if mesh_type == "quad" else 6)
    gmsh.option.setNumber("Mesh.ElementOrder", element_order)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", incomplete)
    gmsh.option.setNumber("Mesh.RecombineAll", 1 if mesh_type == "quad" else 0)

    gmsh.model.mesh.generate(2)
    gmsh.write(os.path.join(output_dir, "bottom_half_mesh.msh"))
    print(f"Bottom half mesh saved to {output_dir}/bottom_half_mesh.msh")

    nodes = gmsh.model.mesh.getNodes()
    elements = gmsh.model.mesh.getElements()
    input_data_dir = os.path.join(base_dir, "input_data")
    os.makedirs(input_data_dir, exist_ok=True)
    node_file = os.path.join(input_data_dir, "node_coordinates.csv")

    Path(os.path.dirname(node_file)).mkdir(parents=True, exist_ok=True)
    with open(node_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["node_no", "x", "y"])
        for i, node_id in enumerate(nodes[0]):
            x, y, z = nodes[1][i * 3:(i + 1) * 3]
            writer.writerow([int(node_id - 1), x, y])

    element_file = os.path.join(input_data_dir, "elements.csv")
    with open(element_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        for ele_type, ele_tags, ele_nodes in zip(elements[0], elements[1], elements[2]):
            if element_order == 1:
                if ele_type == 3:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "node_D"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 4:(i + 1) * 4]]])
                elif ele_type == 2:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 3:(i + 1) * 3]]])
            elif element_order == 2:
                if ele_type == 16:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "node_D", "mid_AB", "mid_BC", "mid_CD", "mid_DA"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 8:(i + 1) * 8]]])
                elif ele_type == 9:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "mid_AB", "mid_BC", "mid_CA"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 6:(i + 1) * 6]]])
                elif ele_type == 10:
                    writer.writerow(["ele_no", "material_id", "node_A", "node_B", "node_C", "node_D", "mid_AB", "mid_BC", "mid_CD", "mid_DA", "mid"])
                    for i, ele in enumerate(ele_tags):
                        writer.writerow([ele - 1, 0, *[int(n - 1) for n in ele_nodes[i * 9:(i + 1) * 9]]])

    copy_to_dir = io_paths.data_root() / str(id_number)

    os.makedirs(copy_to_dir, exist_ok=True)
    shutil.copy(node_file, copy_to_dir / f"node_coordinates_{id_number}.csv")
    shutil.copy(element_file, copy_to_dir / f"elements_{id_number}.csv")
    print(f"Copied node_coordinates.csv and elements.csv to {copy_to_dir}")

    gmsh.finalize()
