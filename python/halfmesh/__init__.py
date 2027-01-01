"""halfmesh — fast, compact half-edge triangle mesh processing.

Python bindings over the C++20 halfmesh library. All array-taking functions
accept float32 [N,3] vertices and uint32 [M,3] faces (numpy) and return NEW
arrays. Non-manifold input is repaired before half-edge operations without
moving or welding a vertex, keeping order and appending split copies; the
operations may still renumber elements, so use return_maps (return_info in
simplify, decimate_piece and finish_seam) to follow indices.
"""

from ._halfmesh import (
    GpuArray,
    Mesh,
    close_holes,
    compute_volume,
    decimate_piece,
    estimate_square_texture_size,
    finish_seam,
    gpu_available,
    is_watertight,
    pack_footprints,
    pack_rectangles,
    remesh,
    remove_long_edge_faces,
    remove_long_edge_faces_capped,
    remove_long_edge_faces_local,
    remove_small_components,
    remove_spikes,
    remove_spurious_components,
    remove_vertices_and_fill,
    repair,
    sample_points,
    simplify,
    smooth,
    sub_mesh,
    subdivide_faces,
    unwrap,
    version,
)

__version__ = version()
__all__ = [
    "GpuArray",
    "Mesh",
    "close_holes",
    "compute_volume",
    "decimate_piece",
    "estimate_square_texture_size",
    "finish_seam",
    "gpu_available",
    "is_watertight",
    "pack_footprints",
    "pack_rectangles",
    "remesh",
    "remove_long_edge_faces",
    "remove_long_edge_faces_capped",
    "remove_long_edge_faces_local",
    "remove_small_components",
    "remove_spikes",
    "remove_spurious_components",
    "remove_vertices_and_fill",
    "repair",
    "sample_points",
    "simplify",
    "smooth",
    "sub_mesh",
    "subdivide_faces",
    "unwrap",
    "version",
    "__version__",
]
