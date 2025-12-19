"""
Compatibility shim to expose preprocessing utilities.

Functions are split into focused modules:
 - mesh_generation.py: mesh creation helpers and file copy utilities
 - bc_material.py: boundary condition and material writers
 - assembly_utils.py: system assembly helpers
"""

from .mesh_generation import (
    swap_and_sort_node_numbers,
    swapping,
    generate_bottom_half_plate_with_hole,
    generate_2d_bottom_half_fillet_plate_with_hole,
    generate_2d_fillet_plate_with_hole,
)
from .bc_material import (
    apply_dirichlet_boundary_conditions,
    apply_neumann_boundary_conditions,
    apply_element_type,
    apply_material_parameters,
)
from .assembly_utils import (
    build_system_matrix,
    build_load_vector,
    apply_neumann_boundary_conditions_v2,
    apply_dirichlet_boundary_conditions_v2,
    calculate_resultants,
)

__all__ = [
    # mesh generation
    "swap_and_sort_node_numbers",
    "swapping",
    "generate_bottom_half_plate_with_hole",
    "generate_2d_bottom_half_fillet_plate_with_hole",
    "generate_2d_fillet_plate_with_hole",
    # bc/material
    "apply_dirichlet_boundary_conditions",
    "apply_neumann_boundary_conditions",
    "apply_element_type",
    "apply_material_parameters",
    # assembly
    "build_system_matrix",
    "build_load_vector",
    "apply_neumann_boundary_conditions_v2",
    "apply_dirichlet_boundary_conditions_v2",
    "calculate_resultants",
]
