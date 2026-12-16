"""Stage 2. Fit joint PCA, cluster shared cases, and evaluate and render results."""

import logging
import os
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .clustering import cluster, features
from .common import (
    KEY, REPRESENTATIONS, SPECTRAL_SETTINGS, VERSION, checkpoint, config_parser, configure_logging,
    file_stamp, fingerprint, load_config, lock, read_json, write_frame, write_json, write_summary,
)
from .evaluation import consistency, physical_evaluation, read_outcomes
from .pca_features import joint_pca
from .run_geometry import geometry_locations, matches_stamp
from .visualization import create_figures, package_review


def load_geometry(cfg, dyn, stack):
    root, manifest_path, selection, expected, _ = geometry_locations(cfg, dyn)
    stack.enter_context(lock(root / ".lock", shared=True))
    manifest = checkpoint(manifest_path)
    if manifest.get("status") != "complete" or manifest.get("selection") != selection:
        raise RuntimeError(f"dyn{dyn} is missing a compatible completed Stage 1 manifest: {manifest_path}")
    records = manifest["cases"]
    cols = [*KEY, "case_name"]
    if [[row[key] for key in cols] for row in records] != [[row[key] for key in cols] for row in expected]:
        raise RuntimeError(f"dyn{dyn}: Stage 1 did not reconcile the expected case grid")
    success = [row for row in records if row["status"] == "success"]
    if not success or len(success) != manifest["included_count"]:
        raise RuntimeError(f"dyn{dyn}: inconsistent Stage 1 completion counts")
    for stamp in (manifest["mapping"]["file"], manifest["reference"]["file"]):
        if not matches_stamp(Path(stamp["name"]), stamp):
            raise RuntimeError(f"Stage 1 artifact changed or missing: {stamp['name']}")
    for row in success:
        spectra = row["spectra"]
        artifacts = [row["minerals"]]
        for mode in cfg["laplacians"]:
            artifacts.extend(spectra[mode][code] for code in REPRESENTATIONS)
        if any(not matches_stamp(Path(stamp["name"]), stamp) for stamp in artifacts):
            raise RuntimeError(f"Run Stage 1 again for dyn{dyn}: a checkpoint changed for {row['case_name']}")
    return manifest, success


def run_combined(cfg):
    started = perf_counter()
    threads = cfg["combined_threads"]
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated and threads > int(allocated):
        raise RuntimeError(f"Need {threads} Slurm CPUs per task, got {allocated}")
    outcome_path = Path(cfg["outcomes"])
    outcome_file = file_stamp(outcome_path)
    outcome_data = read_outcomes(outcome_path)
    if not matches_stamp(outcome_path, outcome_file):
        raise RuntimeError("Outcome data changed while reading")
    with ExitStack() as stack, threadpool_limits(limits=threads):
        geometries, rows, references, excluded = {}, [], {}, []
        for dyn in cfg["geometries"]:
            manifest, included = load_geometry(cfg, dyn, stack)
            geometries[dyn] = manifest
            path = manifest["reference"]["file"]["name"]
            with np.load(path, allow_pickle=False) as reference:
                references[dyn] = {key: reference[key] for key in ("grain_ids", "triangles")}
            rows.extend(included)
            excluded.extend(row for row in manifest["cases"] if row["status"] != "success")
        rows.sort(key=lambda row: tuple(row[key] for key in KEY))
        if len(rows) <= max(cfg["cluster_counts"]):
            raise RuntimeError(f"Only {len(rows)} complete cases for requested K={cfg['cluster_counts']}")
        pca_fit, scores, explained, pca_root = joint_pca(
            cfg, rows, geometries, {dyn: ref["grain_ids"] for dyn, ref in references.items()}
        )
        settings = {key: cfg[key] for key in (
            "baselines", "laplacians", "eigenvalues", "pca_components", "cluster_counts", "geometries",
            "simulation_limit", "gallery",
        )}
        core = {
            "version": VERSION, "scikit_learn": sklearn.__version__, "settings": settings,
            "pca_score_file": file_stamp(pca_fit / "scores.npy"), "outcome_file": outcome_file,
            "spectra": [row["spectra"] for row in rows], "excluded": [
                [row["case_name"], row["reason"], row.get("detail"), row.get("spectral_failures")]
                for row in excluded
            ],
        }
        root = Path(cfg["output_dir"]) / "combined" / fingerprint(core)
        with lock(root / ".lock"):
            (root / "manifest.json").unlink(missing_ok=True)
            finish_analysis(cfg, geometries, rows, excluded, outcome_data, pca_fit, pca_root,
                            scores, explained, references, root, started)


def finish_analysis(cfg, geometries, rows, excluded, outcomes, pca_fit, pca_root,
                    scores, explained, references, root, started):
    tables = root / "tables"
    case_frame = pd.DataFrame([
        {key: row[key] for key in (*KEY, "case_name", "n_grains", "n_edges")}
        | {"mineral_file": row["minerals"]["name"]} for row in rows
    ])
    membership, metric_rows, labels = [], [], {}
    for label, matrix in features(cfg, rows, scores, root / "scalers"):
        for k in cfg["cluster_counts"]:
            assigned, distance, metrics = cluster(matrix, k, label, root / "models")
            name = metrics["experiment_id"]
            membership.append(case_frame.assign(experiment_id=name, cluster=assigned, distance_to_center=distance))
            metric_rows.append(metrics)
            labels[name] = assigned
    assignments = pd.concat(membership, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    cluster_sizes = pd.DataFrame([
        {"experiment_id": row.experiment_id, "cluster": cluster_id, "n_cases": int(size)}
        for row in metrics.itertuples()
        for cluster_id, size in enumerate(np.bincount(labels[row.experiment_id], minlength=row.requested_k))
    ])
    agreement = pd.DataFrame([
        {"experiment_a": first, "experiment_b": second,
         "adjusted_rand_index": adjusted_rand_score(labels[first], labels[second])}
        for first, second in combinations(labels, 2)
    ], columns=["experiment_a", "experiment_b", "adjusted_rand_index"])
    joined, physical, distributions = physical_evaluation(assignments, outcomes)
    by_parameters, stability, by_geometry = consistency(assignments, cfg["geometries"])
    excluded_rows = pd.DataFrame([
        {key: row.get(key) for key in (*KEY, "case_name", "reason", "detail")}
        | {"spectral_failures": row.get("spectral_failures")} for row in excluded
    ], columns=[*KEY, "case_name", "reason", "detail", "spectral_failures"])

    graphs = pd.DataFrame([
        {"dyn": dyn, "included": manifest["included_count"],
         "reference_case": manifest["reference"]["case_name"],
         "n_grains": manifest["reference"]["n_grains"], "n_edges": manifest["reference"]["n_edges"],
         **{key: manifest["mapping"][key] for key in (
             "candidate_cells", "valid_cells", "sampled_grains", "grain_coverage", "grain_area_coverage"
         )}} for dyn, manifest in geometries.items()
    ])
    compact_tables = {
        "clustering_metrics": metrics, "cluster_sizes": cluster_sizes, "adjusted_rand_indices": agreement,
        "physical_evaluation": physical, "cluster_physical_statistics": distributions,
        "cross_realization_summary": stability, "geometry_cluster_membership": by_geometry,
        "geometry_coverage_and_graph_sizes": graphs, "pca_explained_variance": explained,
        "exclusion_counts": excluded_rows.groupby(["dyn", "reason"]).size().rename("n_cases").reset_index(),
    }
    all_tables = compact_tables | {
        "assignments": assignments.drop(columns="mineral_file"), "matched_simulation_outcomes": joined.drop(columns="mineral_file"),
        "cross_realization_by_parameter": by_parameters, "excluded_cases": excluded_rows,
        "included_simulations": case_frame.drop(columns="mineral_file"),
    }
    for name, frame in all_tables.items():
        write_frame(tables / f"{name}.csv", frame)

    common = read_json(pca_root / "common_mask.json")
    write_summary(tables / "common_mask_area.json", common)
    package_files = [tables / f"{name}.csv" for name in compact_tables]
    package_files.append(tables / "common_mask_area.json")
    package_files.extend(create_figures(
        root, cfg, explained, metrics, physical, joined, stability, by_geometry, assignments, references
    ))
    package = package_review(root, package_files)
    write_json(root / "manifest.json", {
        "status": "complete", "configuration": cfg, "spectral_settings": SPECTRAL_SETTINGS,
        "scikit_learn": sklearn.__version__, "kmeans": {"n_init": 20, "random_state": 42},
        "pca_fit": str(pca_fit),
        "pca_model": str(pca_fit / "model.joblib"), "common_mask": str(pca_root / "common_mask.npz"),
        "case_order": str(pca_root / "case_order.csv"), "n_included": len(rows),
        "n_excluded": len(excluded), "presentation_package": str(package),
        "seconds": perf_counter() - started,
    })
    logging.info("Combined analysis complete for %d simulations in %.2fs: %s", len(rows),
                 perf_counter() - started, root)


def main():
    parser = config_parser(__doc__)
    args = parser.parse_args()
    configure_logging()
    run_combined(load_config(args.config))


if __name__ == "__main__":
    main()
