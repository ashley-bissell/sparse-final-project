"""Adaptive polar cell centers and original-triangle containment."""

import numpy as np
from matplotlib.tri import Triangulation

from .common import POLAR


def candidate_grid(center=None, radius=None, n_radial=None):
    center = np.asarray(POLAR["center"] if center is None else center, dtype=np.float64)
    radius = POLAR["radius"] if radius is None else radius
    n_radial = POLAR["n_radial"] if n_radial is None else n_radial
    edges = np.linspace(0, radius, n_radial + 1)
    middle = (edges[1:] + edges[:-1]) / 2
    counts = np.maximum(1, np.rint(2 * np.pi * middle / (radius / n_radial)).astype(int))
    ring = np.repeat(np.arange(n_radial), counts)
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    angle = (2 * np.pi / counts[ring]) * (np.arange(len(ring)) - offsets[ring] + 0.5)
    return {
        "center": center, "radius": radius, "n_radial": n_radial, "angular_counts": counts,
        "ring_ids": ring, "sample_x": center[0] + middle[ring] * np.cos(angle),
        "sample_y": center[1] + middle[ring] * np.sin(angle),
        "cell_areas": np.repeat(np.pi * (edges[1:] ** 2 - edges[:-1] ** 2) / counts, counts),
    }


def map_geometry(reference, grid):
    # Use exactly the original triangles, including the topology of the mesh boundary.
    xy = reference["coordinates"][:, :2]
    triangles = np.searchsorted(reference["node_ids"], reference["grain_nodes"])
    used, local = np.unique(triangles, return_inverse=True)
    xy = xy[used]
    triangles = local.reshape(triangles.shape)
    # Matplotlib's finder needs unique points and counterclockwise triangles.
    xy, indices = np.unique(xy, axis=0, return_inverse=True)
    triangles = indices[triangles]
    v1 = xy[triangles[:, 1]] - xy[triangles[:, 0]]
    v2 = xy[triangles[:, 2]] - xy[triangles[:, 0]]
    clockwise = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0] < 0
    triangles[clockwise] = triangles[clockwise][:, [0, 2, 1]]
    mesh = Triangulation(xy[:, 0], xy[:, 1], triangles=triangles)
    finder = mesh.get_trifinder()
    indices = finder(grid["sample_x"], grid["sample_y"])
    validate_mapping(indices, indices >= 0, len(grid["cell_areas"]), len(reference["grain_ids"]))
    return indices


def validate_mapping(indices, valid, n_cells, n_grains):
    if (indices.shape != (n_cells,) or indices.dtype.kind not in "iu" or valid.dtype.kind != "b"
            or not np.array_equal(indices >= 0, valid) or (indices < -1).any()
            or (indices >= n_grains).any() or not valid.any()):
        raise ValueError("Invalid polar mapping")


def mapping_diagnostics(indices, grid, volume):
    valid = indices >= 0
    sampled = np.unique(indices[valid])
    return {
        "candidate_cells": int(valid.size), "valid_cells": int(valid.sum()),
        "valid_sector_area": float(grid["cell_areas"][valid].sum()),
        "sampled_grains": int(sampled.size), "grain_coverage": float(sampled.size / volume.size),
        "grain_area_coverage": float(volume[sampled].sum() / volume.sum()),
    }
