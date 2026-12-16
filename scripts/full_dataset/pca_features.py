"""Joint PCA on disk-backed area-weighted mineral fields."""

import logging
import os
import shutil
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA

from .common import KEY, VERSION, atomic_path, checkpoint, file_stamp, fingerprint, lock, write_frame, write_json
from .polar_mapping import candidate_grid, validate_mapping
from .preprocess import load_fields
from .run_geometry import matches_stamp, save_npz

GIB = 1024 ** 3
PCA_VARIANCE_LIMIT = 1 + 1e-6


def common_mask(geometries):
    grid = candidate_grid()
    areas = grid["cell_areas"]
    masks, indices = {}, {}
    for dyn, geometry in geometries.items():
        with np.load(geometry["mapping"]["file"]["name"], allow_pickle=False) as mapping:
            for key in ("center", "radius", "n_radial", "angular_counts", "ring_ids",
                        "sample_x", "sample_y", "cell_areas"):
                if not np.array_equal(mapping[key], grid[key]):
                    raise ValueError(f"dyn{dyn} has a different polar candidate grid ({key})")
            indices[dyn] = mapping["sample_grain_indices"]
            masks[dyn] = mapping["valid_mask"]
        validate_mapping(indices[dyn], masks[dyn], len(areas), geometry["reference"]["n_grains"])
    valid = np.logical_and.reduce(list(masks.values()))
    union = np.logical_or.reduce(list(masks.values()))
    if not valid.any():
        raise RuntimeError("Included mesh geometries have no common polar cells")
    retained = areas[valid]
    fractions = retained / retained.sum()
    info = {
        "geometries": sorted(geometries), "candidate_cells": len(areas),
        "common_cells": int(valid.sum()), "union_cells": int(union.sum()),
        "candidate_area": float(areas.sum()), "common_area": float(retained.sum()),
        "excluded_candidate_area": float(areas[~valid].sum()),
        "excluded_within_mesh_union_area": float(areas[union & ~valid].sum()),
        "per_geometry_area_excluded": {str(dyn): float(areas[mask & ~valid].sum())
                                       for dyn, mask in masks.items()},
    }
    return valid, fractions, {dyn: index[valid] for dyn, index in indices.items()}, info


def pca_resources(shape, count, itemsize=4):
    samples, features = shape
    matrix_bytes = samples * features * itemsize
    subspace_bytes = max(samples, features) * min(samples, features, count + 10) * itemsize
    # Centered copy, full-size buffers/file pages, and randomized solver workspace.
    memory = 3 * matrix_bytes + 8 * subspace_bytes + 4 * GIB
    return {
        "shape": list(shape), "components": count, "matrix_bytes": matrix_bytes,
        "estimated_peak_bytes": memory, "estimated_model_bytes": (count + 1) * features * itemsize,
    }


def raster_matrix(path, rows, grain_ids, indices, area_weights, shape):
    progress_path = path.with_suffix(".json")
    progress = checkpoint(progress_path)
    if path.is_file() and progress.get("shape") == list(shape):
        try:
            matrix = np.load(path, mmap_mode="r+", allow_pickle=False)
            done = progress["rows_complete"]
            if (matrix.dtype != np.float32 or matrix.shape != shape or not 0 <= done <= len(rows)
                    or (done == len(rows) and not matches_stamp(path, progress.get("file")))):
                done = -1
        except (OSError, ValueError, KeyError):
            done = -1
    else:
        done = -1
    if done < 0:
        if shutil.disk_usage(path.parent).free < np.prod(shape, dtype=np.int64) * 4:
            raise RuntimeError(f"Insufficient disk for PCA raster input at {path.parent}")
        with atomic_path(path) as temp:
            new_matrix = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=shape)
            new_matrix.flush()
            del new_matrix
            # Reset the row count before the blank matrix replaces a previous input.
            write_json(progress_path, {"shape": list(shape), "rows_complete": 0})
        matrix = np.load(path, mmap_mode="r+", allow_pickle=False)
        done = 0
    length = len(area_weights)
    for i in range(done, len(rows)):
        row = rows[i]
        dyn = row["dyn"]
        path_fields = Path(row["minerals"]["name"])
        a, e = load_fields(path_fields, grain_ids[dyn])
        np.multiply(a[indices[dyn]], area_weights, out=matrix[i, :length], casting="unsafe")
        np.multiply(e[indices[dyn]], area_weights, out=matrix[i, length:], casting="unsafe")
        if (i + 1) % 8 == 0 or i + 1 == len(rows):
            matrix.flush()
            write_json(progress_path, {"shape": list(shape), "rows_complete": i + 1, "file": file_stamp(path)})
        if (i + 1) % 80 == 0 or i + 1 == len(rows):
            logging.info("Rasterized %d/%d rows", i + 1, len(rows))
    del matrix
    return np.load(path, mmap_mode="r", allow_pickle=False)


def cached_pca(root, minimum, n_rows):
    for path in sorted(root.glob("fit_*"), reverse=True):
        record = checkpoint(path / "fit.json")
        if record.get("components", 0) < minimum or not all(
            matches_stamp(path / name, record.get("files", {}).get(name))
            for name in ("scores.npy", "model.joblib", "explained_variance.csv")
        ):
            continue
        try:
            scores = np.load(path / "scores.npy", allow_pickle=False)
            explained = pd.read_csv(path / "explained_variance.csv")
            if (scores.shape == (n_rows, record["components"]) and np.isfinite(scores).all()
                    and len(explained) == record["components"]
                    and np.isfinite(explained.to_numpy()).all()
                    and explained["explained_variance_ratio"].ge(0).all()
                    and explained["cumulative_explained_variance_ratio"].iloc[-1] <= PCA_VARIANCE_LIMIT):
                return path, scores, explained
        except (OSError, ValueError, KeyError):
            logging.warning("Rebuilding unreadable PCA checkpoint %s", path)
    return None


def joint_pca(cfg, rows, geometries, grain_ids):
    n_rows = len(rows)
    count = max(cfg["pca_components"])
    if count >= n_rows:
        raise ValueError(f"PCA{count} needs more than {count} included simulations; found {n_rows}")
    identity = fingerprint({
        "version": VERSION, "scikit_learn": sklearn.__version__, "rows": [row["minerals"] for row in rows],
        "mappings": [geometries[dyn]["mapping"]["file"] for dyn in sorted(geometries)],
        "sqrt_area_dtype": "float32",
    })
    root = Path(cfg["output_dir"]) / "pca" / identity
    scratch = Path(cfg["scratch_dir"]) / "pca" / identity
    with lock(root / ".lock"):
        existing = cached_pca(root, count, n_rows)
        mask_stamp = checkpoint(root / "mask_files.json")
        if existing is not None and all(matches_stamp(root / name, mask_stamp.get(name)) for name in
                                        ("common_mask.json", "common_mask.npz", "case_order.csv")):
            logging.info("Reusing PCA fit %s", existing[0])
            return (*existing, root)

        valid, fractions, indices, info = common_mask(geometries)
        write_json(root / "common_mask.json", info)
        save_npz(root / "common_mask.npz", valid_mask=valid, normalized_areas=fractions)
        logging.info("Common polar cells %d/%d; excluded %.3f area within the mesh union",
                     info["common_cells"], info["candidate_cells"], info["excluded_within_mesh_union_area"])
        case_order = [{key: row[key] for key in (*KEY, "case_name")} for row in rows]
        write_frame(root / "case_order.csv", pd.DataFrame(case_order))
        write_json(root / "mask_files.json", {name: file_stamp(root / name) for name in
                                             ("common_mask.json", "common_mask.npz", "case_order.csv")})
        shape = (n_rows, 2 * len(fractions))
        if count > shape[1]:
            raise ValueError(f"PCA{count} needs at least {count} raster features; found {shape[1]}")
        estimate = pca_resources(shape, count)
        fit = root / f"fit_{count:03d}"
        write_json(fit / "resources.json", estimate)
        logging.info("PCA input %.1f GiB, estimated peak %.1f GiB, model %.1f GiB",
                     estimate["matrix_bytes"] / GIB, estimate["estimated_peak_bytes"] / GIB,
                     estimate["estimated_model_bytes"] / GIB)
        allocated = os.environ.get("SLURM_MEM_PER_NODE")
        if allocated and 0 < int(allocated) * 1024 ** 2 < estimate["estimated_peak_bytes"]:
            raise RuntimeError(f"PCA estimate exceeds Slurm memory allocation: {allocated} MiB")
        if shutil.disk_usage(fit).free < estimate["estimated_model_bytes"]:
            raise RuntimeError(f"Insufficient disk for fitted PCA model at {fit}")
        scratch.mkdir(parents=True, exist_ok=True)
        matrix = raster_matrix(scratch / "matrix.npy", rows, grain_ids, indices,
                               np.sqrt(fractions).astype(np.float32), shape)
        started = perf_counter()
        model = PCA(n_components=count, svd_solver="randomized", whiten=False, random_state=42)
        scores = model.fit_transform(matrix)
        precision = "float32"
        ratio_sum = model.explained_variance_ratio_.sum(dtype=np.float64)
        if ratio_sum > PCA_VARIANCE_LIMIT:
            # Keep the original float32 memmap and center one private float64 copy in place.
            # This preserves the solver and the variance bound on very wide, low-rank populations.
            fallback = pca_resources(shape, count, itemsize=8)
            estimate |= {
                "float64_work_copy_bytes": fallback["matrix_bytes"],
                "estimated_peak_bytes": fallback["estimated_peak_bytes"],
                "estimated_model_bytes": fallback["estimated_model_bytes"],
            }
            write_json(fit / "resources.json", estimate)
            logging.warning("Float32 PCA explains %.9f of the variance; retrying in float64 (peak estimate %.1f GiB)",
                            ratio_sum, estimate["estimated_peak_bytes"] / GIB)
            if allocated and 0 < int(allocated) * 1024 ** 2 < estimate["estimated_peak_bytes"]:
                raise RuntimeError(f"Float64 PCA retry exceeds Slurm memory allocation: {allocated} MiB")
            if shutil.disk_usage(fit).free < estimate["estimated_model_bytes"]:
                raise RuntimeError(f"Insufficient disk for float64 PCA model at {fit}")
            del model, scores
            working = np.array(matrix, dtype=np.float64, copy=True)
            model = PCA(n_components=count, svd_solver="randomized", whiten=False, random_state=42,
                        copy=False)
            scores = model.fit_transform(working)
            model.set_params(copy=True)
            precision = "float64"
            del working
        del matrix
        ratios = model.explained_variance_ratio_
        cumulative = np.cumsum(ratios, dtype=np.float64)
        explained = pd.DataFrame({
            "component": np.arange(1, count + 1),
            "explained_variance": model.explained_variance_,
            "explained_variance_ratio": ratios,
            "cumulative_explained_variance_ratio": cumulative,
        })
        if (scores.shape != (n_rows, count) or not np.isfinite(scores).all()
                or not np.isfinite(explained.to_numpy()).all() or (ratios < 0).any()
                or cumulative[-1] > PCA_VARIANCE_LIMIT):
            raise RuntimeError(f"Invalid PCA scores or explained variance for shape {scores.shape}; "
                               f"cumulative ratio {cumulative[-1]:.9f}")
        with atomic_path(fit / "scores.npy") as temp:
            np.save(temp, scores)
        with atomic_path(fit / "model.joblib") as temp:
            joblib.dump(model, temp)
        write_frame(fit / "explained_variance.csv", explained)
        write_json(fit / "fit.json", {
            "components": count, "seconds": perf_counter() - started, "resources": estimate,
            "scikit_learn": sklearn.__version__, "svd_solver": "randomized", "whiten": False,
            "random_state": 42, "centering": True,
            "fit_precision": precision, "initial_float32_variance_ratio": float(ratio_sum),
            "files": {name: file_stamp(fit / name)
                      for name in ("scores.npy", "model.joblib", "explained_variance.csv")},
        })
        return fit, scores, explained, root
