import argparse
from importlib import import_module
from pathlib import Path
import numpy as np
from src import io_paths

from create_FEM_dataset.preprocessing.mesh_generation import (
    generate_bottom_half_plate_with_hole,
    generate_2d_bottom_half_fillet_plate_with_hole,
    generate_2d_fillet_plate_with_hole,
)
from create_FEM_dataset.preprocessing.bc_material import (
    apply_dirichlet_boundary_conditions,
    apply_neumann_boundary_conditions,
    apply_element_type,
    apply_material_parameters,
)


def main():
    parser = argparse.ArgumentParser(description="Generate FEM datasets for a given case.")
    parser.add_argument("--case-config", type=str, required=True, help="Path to case config (e.g., configs/case_radius.py)")
    parser.add_argument("--param-file", type=str, help="Override parameter file")
    parser.add_argument("--data-dir", type=str, help="Override data root")
    parser.add_argument("--mesh-size", type=float, help="Override mesh size for gmsh.")
    parser.add_argument("--element-order", type=int, choices=[1, 2], help="Override element order.")
    parser.add_argument("--mesh-type", type=str, choices=["tria", "quad"], help="Override mesh type.")
    parser.add_argument("--incomplete", type=int, help="Override second order incomplete flag.")
    parser.add_argument("--thickness", type=float, default=0.00305, help="Material thickness.")
    args = parser.parse_args()

    cfg = import_module(args.case_config.replace("/", ".").replace("\\", ".").rstrip(".py"))

    param_file = Path(args.param_file) if args.param_file else cfg.PARAM_FILE
    data_dir = Path(args.data_dir) if args.data_dir else cfg.DATA_DIR
    io_paths.set_data_root(data_dir)

    mesh_size = args.mesh_size if args.mesh_size is not None else cfg.MESH_DEFAULTS["mesh_size"]
    element_order = args.element_order if args.element_order is not None else cfg.MESH_DEFAULTS["element_order"]
    mesh_type = args.mesh_type if args.mesh_type is not None else cfg.MESH_DEFAULTS["mesh_type"]
    incomplete = args.incomplete if args.incomplete is not None else cfg.MESH_DEFAULTS["incomplete"]

    if cfg.GEOMETRY_FN == "generate_bottom_half_plate_with_hole":
        geometry_fn = generate_bottom_half_plate_with_hole
    elif cfg.GEOMETRY_FN == "generate_2d_bottom_half_fillet_plate_with_hole":
        geometry_fn = generate_2d_bottom_half_fillet_plate_with_hole
    elif cfg.GEOMETRY_FN == "generate_2d_fillet_plate_with_hole":
        geometry_fn = generate_2d_fillet_plate_with_hole
    else:
        raise ValueError(f"Unknown geometry function {cfg.GEOMETRY_FN}")

    params = np.load(param_file, allow_pickle=True)
    for i, parameters in enumerate(params):
        index_number = i
        from create_FEM_dataset.runner import fem_run
        from create_FEM_dataset.postprocessing.stu import create_edge_emphasized_validation_csv

        geometry_params = cfg.GEOMETRY_PARAMS

        geometry_fn(
            geometry_params=geometry_params,
            mesh_size=mesh_size,
            element_order=element_order,
            incomplete=incomplete,
            mesh_type=mesh_type,
            id_number=index_number,
        )
        apply_dirichlet_boundary_conditions(cfg.DIRICHLET_CONDITIONS)

        # Determine Neumann force and material params
        if cfg.FEATURE_TYPE == "multi":
            fx = parameters[2]
            apply_neumann_boundary_conditions(fx)
            E_given, nu_given = parameters[0], parameters[1]
        elif cfg.FEATURE_TYPE == "material":
            apply_neumann_boundary_conditions(cfg.NEUMANN_FORCE)
            E_given, nu_given = parameters[0], parameters[1]
        else:  # radius
            apply_neumann_boundary_conditions(cfg.NEUMANN_FORCE)
            E_given, nu_given = 210e9, 0.3  # fixed material for radius case

        apply_element_type("PlaneStress_2D3N")
        apply_material_parameters(E=E_given, nu=nu_given, thickness=args.thickness)
        fem_run(index_number)

        unknowns_path = io_paths.unknowns_csv(index_number)
        val_path = io_paths.validation_csv(index_number)
        sup_path = io_paths.supervised_csv(index_number)
        create_edge_emphasized_validation_csv(str(unknowns_path), str(val_path), percentage=0.6)
        create_edge_emphasized_validation_csv(str(unknowns_path), str(sup_path), seed=10, percentage=0.2)


if __name__ == "__main__":
    main()
