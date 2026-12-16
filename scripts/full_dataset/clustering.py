"""Notebook 03/05/06/07 joint feature transforms and K-means."""

import logging
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .common import LAPLACIANS, REPRESENTATIONS, SPECTRAL_SETTINGS, atomic_path, checkpoint, file_stamp, read_json, write_json
from .run_geometry import matches_stamp
from .spectral_features import validate_spectrum
from .statistical_features import DESCRIPTORS, PHASES


def features(cfg, rows, pca_scores, output, *, legacy_spectra=None):
    for baseline in cfg["baselines"]:
        names = [f"{baseline}_{field}_{stat}" for field in PHASES for stat in DESCRIPTORS]
        values = np.asarray([[row["statistics"][name] for name in names] for row in rows])
        yield baseline, standardize(values, output / f"{baseline}.joblib")
    largest = max(cfg["eigenvalues"])
    for mode in cfg["laplacians"]:
        spectra = []
        for row in rows:
            pieces = []
            for code in REPRESENTATIONS:
                if legacy_spectra is not None and row["dyn"] == 20:
                    record = legacy_spectra[mode][row["case_name"], code]
                else:
                    path = Path(row["spectra"][mode][code]["name"])
                    record = read_json(path)
                    if record.get("spectral_settings") != SPECTRAL_SETTINGS:
                        raise ValueError(f"Inconsistent spectral settings in {path}")
                    if record.get("status") != "success" or record.get("field_file") != row["minerals"]:
                        raise ValueError(f"Spectrum is not tied to the included mineral checkpoint: {path}")
                values = validate_spectrum(record, mode, largest)
                pieces.append(values[1:largest + 1])
            spectra.append(pieces)
        spectra = np.asarray(spectra)
        for count in cfg["eigenvalues"]:
            label = f"{LAPLACIANS[mode]}_E{count:03d}"
            values = np.log10(spectra[:, :, :count]).reshape(len(rows), -1)
            yield label, standardize(values, output / f"{label}.joblib")
    if pca_scores is not None:
        for count in cfg["pca_components"]:
            yield f"PCA{count}", pca_scores[:, :count]


def standardize(values, path):
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid input to scaler {path}")
    scaler = StandardScaler().fit(values)
    with atomic_path(path) as temp:
        joblib.dump(scaler, temp)
    return scaler.transform(values)


def cluster(matrix, k, label, root):
    name = f"{label}_K{k:02d}"
    directory = root / name
    checkpoint_path = directory / "fit.json"
    result_path, model_path = directory / "membership.npz", directory / "model.joblib"
    saved = checkpoint(checkpoint_path)
    if matches_stamp(result_path, saved.get("membership")) and matches_stamp(model_path, saved.get("model")):
        try:
            with np.load(result_path, allow_pickle=False) as data:
                labels, distances = data["labels"], data["distance_to_center"]
            if (labels.shape == distances.shape == (len(matrix),) and labels.dtype.kind in "iu"
                    and (labels >= 0).all() and (labels < k).all()
                    and np.isfinite(distances).all() and (distances >= 0).all()):
                return labels, distances, saved["metrics"]
        except (OSError, ValueError, KeyError):
            logging.warning("Rebuilding invalid clustering checkpoint for %s", name)

    if not 2 <= k < len(matrix):
        raise ValueError(f"{name} needs more than {k} included cases, found {len(matrix)}")
    start = perf_counter()
    model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(matrix)
    labels = model.labels_
    distances = np.linalg.norm(matrix - model.cluster_centers_[labels], axis=1)
    actual = np.unique(labels).size
    valid = 2 <= actual < len(matrix)
    if actual != k:
        logging.warning("%s contains %d distinct clusters of %d requested", name, actual, k)
    metrics = {
        "experiment_id": name, "representation": label, "requested_k": k, "n_clusters": int(actual),
        "n_simulations": len(matrix), "inertia": float(model.inertia_),
        "silhouette": float(silhouette_score(matrix, labels)) if valid else None,
        "davies_bouldin": float(davies_bouldin_score(matrix, labels)) if valid else None,
        "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)) if valid else None,
        "seconds": perf_counter() - start,
    }
    with atomic_path(model_path) as temp:
        joblib.dump(model, temp)
    with atomic_path(result_path) as temp:
        np.savez(temp, labels=labels, distance_to_center=distances)
    write_json(checkpoint_path, {"model": file_stamp(model_path), "membership": file_stamp(result_path),
                                 "metrics": metrics})
    logging.info("Fitted %s in %.2fs", name, metrics["seconds"])
    return labels, distances, metrics
