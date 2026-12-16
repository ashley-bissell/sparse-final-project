"""Compose contact sheets of the original dyn20 N3_E050 partitions and morphology fields."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from .common import PARAMETERS, REPRESENTATIONS, case_key, configure_logging, file_stamp, lock, write_json
from .contact_sheets import LABELS, build_bundle, read_rows
from .render_spectral_galleries import ThumbnailRenderer, image_is_valid
from .run_geometry import read_npz
from .spectral_features import legacy_spectra, validate_spectrum

THUMBNAIL = 576
COLUMNS = 13
EXPECTED = 189
PREFIX = "dyn20_N3_E050"


def indexed(rows, key):
    index = {row[key]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate {key} in saved dyn20 input")
    return index


def original_order(legacy, reference):
    saved_manifest = legacy / "case_manifest.csv"
    saved_assignments = legacy / "normalized_clustering_results" / "cluster_assignments.csv"
    saved_metrics = legacy / "normalized_clustering_results" / "clustering_metrics.csv"
    spectral_table = legacy / "spectral_features_normalized_100" / "spectra.csv"
    sources = [row | {"dyn": "20"} for row in read_rows(saved_manifest)]
    cohort = indexed(sources, "case_name")
    assignments = indexed(read_rows(saved_assignments), "case_name")
    metrics = indexed(read_rows(saved_metrics), "experiment_id")
    if len(cohort) != EXPECTED or cohort.keys() != assignments.keys():
        raise ValueError("Original dyn20 manifest and assignments do not have the same 189 cases")
    for name, row in cohort.items():
        physical_key = tuple(float(row[key]) for key in PARAMETERS)
        if (*physical_key, 20) != case_key(name) or physical_key != tuple(
            float(assignments[name][key]) for key in PARAMETERS
        ):
            raise ValueError(f"Parameter mismatch for {name}")

    spectra = legacy_spectra(legacy, reference, ["normalized"])["normalized"]
    values = np.asarray([
        np.concatenate([validate_spectrum(spectra[name, code], "normalized", 50)[1:51]
                        for code in REPRESENTATIONS]) for name in cohort
    ])
    if values.shape != (EXPECTED, 200):
        raise ValueError("The original N3_E050 descriptors must have shape 189 × 200")
    features = StandardScaler().fit_transform(np.log10(values))
    rows, diagnostics = [], {}
    for exp in LABELS:
        k = int(exp[-2:])
        labels = np.array([int(assignments[name][exp]) for name in cohort])
        counts = np.bincount(labels, minlength=k)
        expected_counts = json.loads(metrics[exp]["cluster_sizes"])
        if counts.tolist() != expected_counts or len(counts) != k or not counts.all():
            raise ValueError(f"Original cluster membership differs from saved metrics for {exp}")
        # The original notebook saved labels and inertia. Recover the centroids
        # as the means of their saved members in the original standardized space.
        centers = np.vstack([features[labels == i].mean(axis=0) for i in range(k)])
        distances = np.linalg.norm(features - centers[labels], axis=1)
        inertia = float(distances @ distances)
        saved_inertia = float(metrics[exp]["inertia"])
        np.testing.assert_allclose(inertia, saved_inertia, atol=1e-8, rtol=1e-10,
                                   err_msg=f"Reconstructed centroids do not reproduce saved inertia for {exp}")
        diagnostics[exp] = {"original_inertia": saved_inertia, "reconstructed_inertia": inertia,
                            "cluster_counts": counts.tolist()}
        for name, label, distance in zip(cohort, labels, distances):
            rows.append(cohort[name] | {"experiment_id": exp, "cluster": str(label),
                                       "distance_to_center": repr(float(distance))})
        logging.info("Verified %s original cluster counts and reconstructed inertia %.12g", exp, inertia)
    provenance = {
        "population": "Original dyn20, 189 cases",
        "sources": [file_stamp(p) for p in (saved_manifest, saved_assignments, saved_metrics, spectral_table)],
        "distance_method": "Euclidean distance to the mean of each original saved cluster on the original dyn20 log10-standardized features",
        "representations": list(REPRESENTATIONS), "nontrivial_eigenvalues_per_representation": 50,
        "assignment_source": str(saved_assignments), "cluster_diagnostics": diagnostics,
    }
    return sources, rows, provenance


def build(legacy, output):
    if output == legacy or output in legacy.parents or legacy in output.parents:
        raise ValueError("Choose a separate output directory outside the original results")
    reference_path = legacy / "reference_geometry.npz"
    with lock(output / ".dyn20_prepare.lock"):
        reference = read_npz(reference_path)
        sources, rows, provenance = original_order(legacy, reference)
        paths = {row["case_name"]: output / "thumbnail_cache" / f"{row['case_name']}.jpg" for row in sources}
        renderer = None
        rendered = 0
        for name, path in paths.items():
            if image_is_valid(path, size=(THUMBNAIL, THUMBNAIL)):
                continue
            if renderer is None:
                renderer = ThumbnailRenderer(reference, size=THUMBNAIL)
            renderer.save(legacy / f"{name}.npz", path)
            rendered += 1
        del renderer
        logging.info("Prepared %d native %d-pixel dyn20 morphologies (%d newly rendered)", len(paths), THUMBNAIL, rendered)
        lineage = output / f"{PREFIX}_provenance.json"
        write_json(lineage, provenance)
        build_bundle(output, sources, rows, paths, {20: reference_path},
                     expected_cases=EXPECTED, thumbnail_size=THUMBNAIL, columns=COLUMNS,
                     caption="Original dyn20 study  |  Saved cluster IDs", prefix=PREFIX,
                     new_morphologies=rendered, supplemental_files=(lineage,))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_logging()
    build(args.legacy.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
