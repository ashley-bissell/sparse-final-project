"""Sparse weighted Laplacians, validated eigensolves, and legacy spectrum reuse."""

import csv
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackError, eigsh

from .common import KEY, REPRESENTATIONS, SPECTRAL_SETTINGS, Exclusion, case_key, read_json
from .preprocess import graph_from_edges, load_fields

LEGACY_DIRS = {
    "unnormalized": "spectral_features_100",
    "normalized": "spectral_features_normalized_100",
}


def weights(a, e, i, j):
    settings = SPECTRAL_SETTINGS
    m = a - e
    p = np.clip(1 - a - e, 0, 1)
    arrays = (
        np.exp(-(m[i] - m[j]) ** 2 / (2 * settings["sigma_m"] ** 2)),
        np.exp(-(p[i] - p[j]) ** 2 / (2 * settings["sigma_p"] ** 2)),
        (e[i] + e[j]) / 2,
        (p[i] + p[j]) / 2,
    )
    return dict(zip(REPRESENTATIONS, (np.maximum(w, settings["weight_floor"]) for w in arrays)))


def laplacian(edge_i, edge_j, w, size, mode):
    if not np.isfinite(w).all() or (w <= 0).any():
        raise Exclusion("numerical_failure", "Invalid regularized edge weights")
    rows, cols = np.r_[edge_i, edge_j], np.r_[edge_j, edge_i]
    adjacency = sparse.csr_matrix((np.r_[w, w], (rows, cols)), shape=(size, size))
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    matrix = sparse.diags(degrees, format="csr") - adjacency
    trace = float(degrees.sum())
    if mode == "normalized":
        if (degrees <= 0).any():
            raise Exclusion("disconnected_graph", "Zero weighted degree")
        inv_sqrt = sparse.diags(1 / np.sqrt(degrees), format="csr")
        matrix = inv_sqrt @ matrix @ inv_sqrt
        null = np.sqrt(degrees)
        null /= np.linalg.norm(null)
        null_error = np.linalg.norm(matrix @ null)
        diag_error = np.max(np.abs(matrix.diagonal() - 1))
        if diag_error >= 1e-12:
            raise Exclusion("numerical_failure", f"Normalized diagonal error {diag_error}")
    else:
        null = np.full(size, 1 / np.sqrt(size))
        null_error = np.max(np.abs(np.asarray(matrix.sum(axis=1))))
    asymmetry = float(np.abs((matrix - matrix.T).data).max(initial=0))
    if not np.isfinite(null_error) or null_error >= 1e-10 or asymmetry >= 1e-12:
        raise Exclusion("numerical_failure", f"Invalid Laplacian symmetry or null residual: {asymmetry}, {null_error}")
    return matrix, null, {
        "trace": float(matrix.diagonal().sum()), "unnormalized_trace": trace,
        "mean_edge_weight": float(w.mean()), "matrix_asymmetry": asymmetry,
        "matrix_null_error": float(null_error),
    }


def validate_spectrum(record, mode, count):
    vals = np.asarray(record["eigenvalues"], dtype=float)
    if (vals.ndim != 1 or len(vals) < count + 1 or not np.isfinite(vals).all()
            or abs(vals[0]) >= 1e-10 or not (vals[1:] > 0).all()
            or not (np.diff(vals) >= 0).all()
            or (mode == "normalized" and vals[-1] > 2 + 1e-10)):
        raise Exclusion("numerical_failure", "Invalid eigenvalue ordering, count, or bounds")
    r, o, alignment = (float(record[key]) for key in
                       ("max_residual", "orthogonality_error", "null_alignment"))
    if not (0 <= r < 1e-8 and 0 <= o < 1e-8 and 0.99999 < alignment <= 1 + 1e-8
            and r / vals[1] < 1e-3):
        raise Exclusion("numerical_failure", f"Invalid eigenpair diagnostics: {r}, {o}, {alignment}")
    return vals


def solve(matrix, null, mode, count):
    if count + 1 >= matrix.shape[0]:
        raise Exclusion("graph_too_small", f"Need more than {count + 1} vertices")
    start = perf_counter()
    try:
        vals, vecs = eigsh(matrix, k=count + 1, sigma=SPECTRAL_SETTINGS["eigen_shift"],
                          which="LM", tol=SPECTRAL_SETTINGS["eigen_tolerance"])
    except (ArpackError, RuntimeError) as error:
        raise Exclusion("numerical_failure", f"Shift-invert eigensolve: {error}") from error
    seconds = perf_counter() - start
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    result = {
        "eigenvalues": vals.tolist(), "seconds": seconds,
        "max_residual": float(np.linalg.norm(matrix @ vecs - vecs * vals, axis=0).max()),
        "orthogonality_error": float(np.linalg.norm(vecs.T @ vecs - np.eye(len(vals)), ord="fro")),
        "null_alignment": float(abs(null @ vecs[:, 0])),
    }
    validate_spectrum(result, mode, count)
    return result


def legacy_spectra(root, reference, modes):
    """Validate saved configurations, case grids, spectra, and matrix index ordering."""
    if root is None:
        return {}
    root = Path(root)
    result = {}
    try:
        with np.load(root / "reference_geometry.npz", allow_pickle=False) as old:
            ids, volume = old["grain_ids"], old["V0"]
            if not np.array_equal(ids, reference["grain_ids"]) or not np.allclose(
                volume, reference["V0"], rtol=1e-12, atol=1e-12
            ):
                raise ValueError("Reference grain IDs or capacities differ")
        adjacency = sparse.load_npz(root / "adjacency.npz").tocsr()
        if "edge_i" in reference:
            expected = graph_from_edges(len(ids), reference["edge_i"], reference["edge_j"])
            if adjacency.shape != expected.shape or (adjacency != expected).nnz:
                raise ValueError("Adjacency ordering differs")
        with (root / "case_manifest.csv").open(newline="", encoding="utf-8") as handle:
            manifest = list(csv.DictReader(handle))
        identities = {}
        for row in manifest:
            name = row["case_name"]
            key = (*(float(row[k]) for k in KEY[:3]), 20)
            if case_key(name) != key or name in identities or key in identities.values():
                raise ValueError("Legacy case manifest has inconsistent or duplicate identities")
            identities[name] = key
    except (OSError, ValueError, KeyError) as error:
        logging.warning("Skipping legacy dyn20 reuse: %s", error)
        return {}

    for mode in modes:
        directory = root / LEGACY_DIRS[mode]
        try:
            configuration = read_json(directory / "configuration.json")
            wanted = SPECTRAL_SETTINGS | {
                "geometry": "dyn20", "laplacian": mode if mode == "unnormalized" else "symmetric_normalized",
                "n_vertices": len(ids), "n_edges": adjacency.nnz // 2,
                "n_simulations": len(identities), "n_nontrivial_eigenvalues": 100,
                "representations": list(REPRESENTATIONS.values()),
            }
            if any(configuration.get(key) != value for key, value in wanted.items()):
                raise ValueError("Saved parameter settings or representation order differ")
            names = {name: code for code, name in REPRESENTATIONS.items()}
            rows = {}
            path = directory / "spectra.csv"
            with path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    name = row["case_name"]
                    code = names[row["representation"]]
                    key = (*(float(row[k]) for k in KEY[:3]), 20)
                    if key != identities.get(name) or (name, code) in rows:
                        raise ValueError("Saved spectrum identifiers disagree")
                    stats = ("trace", "mean_edge_weight", "seconds", "max_residual",
                             "orthogonality_error", "null_alignment")
                    record = {field: float(row[field]) for field in stats}
                    record["eigenvalues"] = [float(row[f"eig_{i:02d}"]) for i in range(1, 102)]
                    validate_spectrum(record, mode, 100)
                    if not all(np.isfinite(record[key]) and record[key] > 0
                               for key in ("trace", "mean_edge_weight", "seconds")):
                        raise ValueError("Invalid saved trace, mean weight, or runtime")
                    if mode == "normalized" and not np.isclose(record["trace"], len(ids), rtol=0, atol=1e-8):
                        raise ValueError("Invalid saved normalized trace")
                    rows[name, code] = record | {"source": str(path)}
            if len(rows) != len(identities) * len(REPRESENTATIONS):
                raise ValueError("Incomplete legacy spectrum coverage")
            result[mode] = rows
            logging.info("Verified %d saved dyn20 spectra for %s", len(rows), mode)
        except (OSError, ValueError, KeyError) as error:
            logging.warning("Skipping legacy %s spectra: %s", mode, error)
    return result


def legacy_fields_match(root, name, ids, a, e):
    try:
        old_a, old_e = load_fields(Path(root) / f"{name}.npz", ids)
    except (OSError, ValueError, KeyError) as error:
        logging.warning("Skipping legacy dyn20 spectrum for %s: %s", name, error)
        return False
    return (np.allclose(a, old_a, rtol=1e-12, atol=1e-12)
            and np.allclose(e, old_e, rtol=1e-12, atol=1e-12))


