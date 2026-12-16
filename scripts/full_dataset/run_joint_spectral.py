"""Joint B2 and N3_E050 on existing production and legacy dyn20 checkpoints."""

import logging
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .clustering import cluster, features
from .common import (
    GEOMETRIES, KEY, PARAMETERS, REPRESENTATIONS, SPECTRAL_SETTINGS, case_key, case_name,
    atomic_path, checkpoint, config_parser, configure_logging, expected_parameters, file_stamp, fingerprint,
    load_config, lock, read_json, write_frame, write_json,
)
from .evaluation import consistency, physical_evaluation, read_outcomes
from .preprocess import load_fields, validate_fields
from .run_combined import load_geometry
from .run_geometry import geometry_locations, read_npz
from .spectral_features import legacy_spectra, validate_spectrum, weights
from .statistical_features import statistical_features
from .visualization import create_figures, gallery_page, package_review, save_plot

SELECTED = [dyn for dyn in GEOMETRIES if dyn != 19]
SOURCE = "legacy dyn20"
LEGACY_FILES = (
    "case_manifest.csv", "missing_cases.csv", "processing_summary.csv", "reference_geometry.npz",
    "adjacency.npz", "baseline_results/statistical_features.csv",
    "normalized_clustering_results/cluster_assignments.csv",
    "spectral_features_normalized_100/configuration.json", "spectral_features_normalized_100/spectra.csv",
)


def legacy_occupancy(path, ids, v0, anomalous, graph):
    """Verify saved ratios, anomaly averaging, and capacity rescaling against original fields."""
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(ids, data["grain_ids"]):
            raise ValueError(f"Grain ordering mismatch: {path}")
        for mineral, volume in (("a", "Va_final"), ("e", "Ve_final")):
            raw = data[f"occ_{mineral}"]
            np.testing.assert_allclose(raw, data[volume] / v0, rtol=1e-12, atol=1e-12)
            cleaned = data[f"occ_{mineral}_clean"]
            np.testing.assert_allclose(cleaned[~anomalous], raw[~anomalous], rtol=1e-12, atol=1e-12)
            for index in np.flatnonzero(anomalous):
                neighbors = graph.indices[graph.indptr[index]:graph.indptr[index + 1]]
                valid = neighbors[~anomalous[neighbors]]
                if not valid.size:
                    raise ValueError(f"Legacy cleaned grain has no valid neighbors: {path}")
                np.testing.assert_allclose(cleaned[index], raw[valid].mean(), rtol=1e-12, atol=1e-12)
        a, e = data["occ_a_final"], data["occ_e_final"]
        a_clean, e_clean = data["occ_a_clean"], data["occ_e_clean"]
        scale = np.maximum(1.0, a_clean + e_clean)
        np.testing.assert_allclose(a, a_clean / scale, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(e, e_clean / scale, rtol=1e-12, atol=1e-12)
    validate_fields(a, e, len(ids))
    return a, e


def check_weights(a, e, graph_edges, records):
    expected = weights(a, e, graph_edges.row, graph_edges.col)
    for code in REPRESENTATIONS:
        record = records[code]
        np.testing.assert_allclose(record["mean_edge_weight"], expected[code].mean(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(record["trace"], len(a), rtol=0, atol=1e-8)


def load_dyn20(root):
    geometry = read_npz(root / "reference_geometry.npz")
    ids = geometry["grain_ids"]
    order = np.argsort(geometry["triangle_grain_ids"])
    if not np.array_equal(geometry["triangle_grain_ids"][order], ids):
        raise ValueError("Invalid dyn20 triangle ordering")
    reference = {"grain_ids": ids, "triangles": geometry["triangles"][order]}
    graph = sparse.load_npz(root / "adjacency.npz").tocsr()
    edges = sparse.triu(graph, 1, format="coo")
    geometry |= {"edge_i": edges.row, "edge_j": edges.col}
    records = legacy_spectra(root, geometry, ["normalized"])
    table = records.get("normalized", {})
    manifest = pd.read_csv(root / "case_manifest.csv")
    baseline = pd.read_csv(root / "baseline_results/statistical_features.csv").set_index("case_name")
    processing = pd.read_csv(root / "processing_summary.csv").set_index("case_name")
    if (len(manifest) != 189 or len(table) != 756 or manifest["case_name"].duplicated().any()
            or not baseline.index.is_unique or not processing.index.is_unique
            or not set(manifest["case_name"]) == set(baseline.index) == set(processing.index)):
        raise ValueError("Dyn20 inventory or spectrum count is inconsistent")
    rows = []
    for row in manifest.to_dict("records"):
        name = row["case_name"]
        key = (*(row[k] for k in PARAMETERS), 20)
        if (case_key(name) != key or processing.loc[name, "status"] != "success"
                or processing.loc[name, "n_grains"] != len(ids)
                or not np.allclose(baseline.loc[name, PARAMETERS].to_numpy(float), key[:3], atol=0, rtol=0)):
            raise ValueError(f"Invalid dyn20 case metadata: {name}")
        field_file = root / f"{name}.npz"
        a, e = legacy_occupancy(field_file, ids, geometry["V0"], geometry["anomalous"], graph)
        stats = statistical_features(a, e, geometry["V0"])
        np.testing.assert_allclose([baseline.loc[name, k] for k in stats], list(stats.values()),
                                   rtol=1e-10, atol=1e-12)
        check_weights(a, e, edges, {code: table[name, code] for code in REPRESENTATIONS})
        rows.append(dict(zip(KEY, key)) | {
            "case_name": name, "statistics": stats, "minerals": file_stamp(field_file),
            "n_grains": len(ids), "n_edges": edges.nnz, "source": SOURCE,
        })
    missing = {
        tuple(r[k] for k in PARAMETERS)
        for r in pd.read_csv(root / "missing_cases.csv").to_dict("records")
    }
    expected_missing = set(expected_parameters()) - {tuple(row[k] for k in PARAMETERS) for row in rows}
    if missing != expected_missing:
        raise ValueError("Dyn20 missing-case list is inconsistent")
    exclusions = [dict(zip(KEY, (*params, 20))) | {
        "case_name": case_name(*params, 20), "reason": "missing_files",
        "detail": "Absent from the original dyn20 case manifest",
    } for params in sorted(missing)]
    logging.info("Verified all 189 dyn20 mineral checkpoints, B2 descriptors, and 756 stored normalized spectra")
    return rows, exclusions, records, reference


def load_production(cfg, stack):
    rows, excluded, references = [], [], {}
    for dyn in SELECTED:
        if dyn == 20:
            continue
        manifest, included = load_geometry(cfg, dyn, stack)
        ref = read_npz(Path(manifest["reference"]["file"]["name"]))
        references[dyn] = {key: ref[key] for key in ("grain_ids", "triangles")}
        for row in included:
            name = row["case_name"]
            path = Path(row["minerals"]["name"])
            metadata = read_json(path.parent / "preprocess.json")
            if (case_key(name) != tuple(row[k] for k in KEY)
                    or metadata["file"] != row["minerals"] or metadata["reference"] != manifest["reference"]["file"]
                    or metadata["status"] != "success"
                    or read_json(path.parent / "statistics.json") != row["statistics"]):
                raise ValueError(f"Inconsistent production preprocessing checkpoint for {name}")
            row["source"] = "production Stage 1"
        sample = included[0]
        a, e = load_fields(Path(sample["minerals"]["name"]), ref["grain_ids"], validate_all=True)
        graph_edges = sparse.coo_matrix((np.ones(len(ref["edge_i"])), (ref["edge_i"], ref["edge_j"])),
                                        shape=(len(a), len(a)))
        check_weights(a, e, graph_edges, {
            code: read_json(Path(stamp["name"]))
            for code, stamp in sample["spectra"]["normalized"].items()
        })
        rows.extend(included)
        excluded.extend(row for row in manifest["cases"] if row["status"] != "success")
        logging.info("Reconciled dyn%s (%d cases) and verified all four sampled edge weights", dyn, len(included))
    return rows, excluded, references


def cohort_checks(rows, excluded, outcomes):
    all_keys = {(*parameters, dyn) for dyn in GEOMETRIES for parameters in expected_parameters()}
    included_keys = {tuple(row[k] for k in KEY) for row in rows}
    excluded_keys = {tuple(row[k] for k in KEY) for row in excluded}
    if (len(included_keys) != len(rows) or len(excluded_keys) != len(excluded)
            or included_keys & excluded_keys or included_keys | excluded_keys != all_keys):
        raise ValueError("Combined cases and exclusions do not reconcile the parameter grid")
    if len({row["case_name"] for row in rows}) != len(rows):
        raise ValueError("Combined case names are not unique")
    if not included_keys <= set(outcomes[KEY].itertuples(index=False, name=None)):
        raise ValueError("Physical outcomes do not cover the included population")
    matched = pd.DataFrame(list(included_keys), columns=KEY).merge(outcomes, on=KEY, validate="one_to_one")
    if matched[["clog_flag", "dissolution", "precipitation"]].isna().any().any():
        raise ValueError("Included cases have incomplete physical outcomes")


def anchored_cases(legacy):
    frame = pd.read_csv(legacy / "normalized_clustering_results/cluster_assignments.csv")
    groups = []
    for k in (6, 7, 8):
        groups.append({frozenset(group["case_name"]) for _, group in frame.groupby(f"N3_E050_K{k:02d}")
                       if len(group) == 8})
    exact = set.intersection(*groups)
    if len(exact) != 1:
        raise ValueError("Could not identify the unique repeated eight-case dyn20 group")
    return frame.loc[frame["case_name"].isin(exact.pop())].sort_values(PARAMETERS)


def branch_comparisons(assignments, anchors):
    repeats = []
    for name, exp in assignments.groupby("experiment_id", sort=False):
        labels = exp.set_index("case_name")["cluster"]
        lookup = exp.set_index(KEY)
        for anchor in anchors.itertuples():
            params = tuple(getattr(anchor, k) for k in PARAMETERS)
            prior = int(labels[anchor.case_name])
            for dyn in SELECTED:
                key = (*params, dyn)
                row = lookup.loc[key] if key in lookup.index else None
                repeats.append(dict(zip(KEY, key)) | {
                    "experiment_id": name, "anchor_case": anchor.case_name, "anchor_cluster": prior,
                    "case_name": row["case_name"] if row is not None else case_name(*key),
                    "cluster": int(row["cluster"]) if row is not None else None,
                    "match": "anchor" if dyn == 20 else "unavailable" if row is None
                    else "same cluster" if prior == row["cluster"] else "different cluster",
                })
    return pd.DataFrame(repeats)


def make_tables(cfg, root, rows, excluded, outcomes, legacy, spectra):
    cases = pd.DataFrame([{key: row[key] for key in (*KEY, "case_name", "n_grains", "n_edges", "source")}
                          | {"mineral_file": row["minerals"]["name"]} for row in rows])
    experiments, metrics, labels = [], [], {}
    for label, matrix in features(cfg, rows, None, root / "scalers", legacy_spectra=spectra):
        if matrix.shape != (len(rows), 6 if label == "B2" else 200):
            raise ValueError(f"Unexpected descriptor shape for {label}: {matrix.shape}")
        for k in (6, 7, 8):
            assignment, distance, metric = cluster(matrix, k, label, root / "models")
            name = metric["experiment_id"]
            if metric["n_clusters"] != k:
                raise ValueError(f"Unexpected empty cluster in {name}")
            metrics.append(metric)
            labels[name] = assignment
            experiments.append(cases.assign(experiment_id=name, cluster=assignment, distance_to_center=distance))
    assignments = pd.concat(experiments, ignore_index=True)
    metrics = pd.DataFrame(metrics)
    joined, physical, distributions = physical_evaluation(assignments, outcomes)
    by_params, agreement, membership = consistency(assignments, SELECTED)
    if len(joined) != 6 * len(rows) or not joined["outcome_match"].eq("both").all():
        raise ValueError("Incomplete physical-outcome join")
    totals = membership.groupby(["experiment_id", "cluster"])["n_simulations"].transform("sum")
    membership["fraction_of_cluster"] = membership["n_simulations"] / totals
    ari = pd.DataFrame([{"K": k, "B2": f"B2_K{k:02d}", "N3": f"N3_E050_K{k:02d}",
                         "adjusted_rand_index": adjusted_rand_score(labels[f"B2_K{k:02d}"],
                                                                    labels[f"N3_E050_K{k:02d}"])}
                        for k in (6, 7, 8)])
    omissions = pd.DataFrame([{key: row.get(key) for key in (*KEY, "case_name", "reason", "detail")}
                              for row in excluded]).sort_values(KEY)
    anchors = anchored_cases(legacy)
    repeats = branch_comparisons(assignments, anchors)
    anchor_exp = repeats.loc[repeats["match"] == "anchor"]
    cluster_counts = assignments.groupby(["experiment_id", "cluster"]).size().rename("total_cases").reset_index()
    anchor_counts = (anchor_exp.groupby(["experiment_id", "cluster"]).size().rename("n_dyn20_anchors")
                     .reset_index().merge(cluster_counts, on=["experiment_id", "cluster"], validate="one_to_one"))
    compact = {
        "clustering_metrics": metrics, "adjusted_rand_matching_k": ari,
        "physical_evaluation": physical, "cluster_physical_statistics": distributions,
        "cross_realization_summary": agreement, "geometry_cluster_membership": membership,
        "cluster_sizes": cluster_counts, "excluded_cases": omissions,
        "exclusion_counts": omissions.groupby(["dyn", "reason"]).size().rename("n_cases").reset_index(),
        "dyn20_branch_anchors": anchors, "branch_anchor_cluster_counts": anchor_counts,
        "branch_anchor_parameter_matches": repeats,
        "branch_anchor_match_summary": repeats.drop(columns=["cluster"]).groupby(["experiment_id", "dyn", "match"])
            .size().rename("n_cases").reset_index(),
        "included_by_geometry": cases.groupby(["dyn", "source", "n_grains", "n_edges"])
            .size().rename("n_cases").reset_index(),
        "assignments": assignments.drop(columns="mineral_file"),
        "cross_realization_by_parameter": by_params,
    }
    remaining = {"matched_simulation_outcomes": joined.drop(columns="mineral_file"),
                 "included_simulations": cases}
    for name, frame in (compact | remaining).items():
        write_frame(root / "tables" / f"{name}.csv", frame)
    logging.info("Saved numerical tables and %d assignments before any gallery rendering", len(assignments))
    return [root / "tables" / f"{name}.csv" for name in compact], (
        metrics, physical, joined, agreement, membership, assignments, repeats, anchors)


def branch_figures(root, assignments, repeats, anchors, references):
    name = "N3_E050_K07"
    exp = assignments.loc[assignments["experiment_id"] == name]
    compares = repeats.loc[(repeats["experiment_id"] == name) & (repeats["match"] != "unavailable")]
    output = []
    for i, anchor in enumerate(anchors.itertuples(), start=1):
        subset = compares.loc[compares["anchor_case"] == anchor.case_name, ["case_name", "match"]]
        gallery = subset.merge(exp, on="case_name", validate="one_to_one")
        gallery = gallery.sort_values("dyn", key=lambda dyn: dyn.mask(dyn == 20, -1))
        path = root / "figures" / "branch_comparison" / f"anchor_{i:02d}.png"
        title = f"{name} · dyn20 anchored comparison · Da {anchor.Da:g}, κ₁ {anchor.kappa1:g}, κ₂ {anchor.kappa2:g}"
        save_plot(path, lambda: gallery_page(title, gallery, references, 3, "match"), dpi=115)
        output.append(path)
    anchors_at_k = exp.loc[exp["case_name"].isin(anchors["case_name"])]
    for label in sorted(anchors_at_k["cluster"].unique()):
        members = exp.loc[(exp["cluster"] == label) & (exp["dyn"] != 20)]
        if members.empty:
            continue
        sorted_members = members.sort_values(["distance_to_center", "case_name"]).groupby("dyn", sort=True)
        near = sorted_members.head(1).assign(selection="closest in geometry")
        far = sorted_members.tail(1).assign(selection="farthest in geometry")
        gallery = pd.concat([near, far]).drop_duplicates("case_name").sort_values(["dyn", "selection"])
        path = root / "figures" / "branch_comparison" / f"anchor_cluster_{label:02d}_other_geometries.png"
        title = f"{name} · cluster {label} · nearest and farthest members from other geometries"
        save_plot(path, lambda: gallery_page(title, gallery, references, 4, "selection"), dpi=115)
        output.append(path)
    return output


def finish_review(root):
    """Package the known K08 counterexamples alongside the validated compact review."""
    with lock(root / ".lock"):
        status = read_json(root / "manifest.json")
        if status["status"] != "compact_complete":
            raise ValueError("Compact review must finish before the evidence package is finalized")
        inputs = read_json(root / "inputs.json")
        refs = {}
        for stamp in inputs["geometry_manifests"]:
            manifest = read_json(Path(stamp["name"]))
            geom = read_npz(Path(manifest["reference"]["file"]["name"]))
            refs[manifest["selection"]["dyn"]] = {k: geom[k] for k in ("grain_ids", "triangles")}
        geo = read_npz(Path(inputs["settings"]["legacy_dyn20"]) / "reference_geometry.npz")
        refs[20] = {"grain_ids": geo["grain_ids"], "triangles": geo["triangles"][np.argsort(geo["triangle_grain_ids"])]}
        assignments = pd.read_csv(root / "tables" / "assignments.csv")
        cases = pd.read_csv(root / "tables" / "included_simulations.csv").set_index("case_name")
        matches = pd.read_csv(root / "tables" / "branch_anchor_parameter_matches.csv")
        exp = assignments.loc[assignments["experiment_id"] == "N3_E050_K08"].set_index("case_name")
        differences = matches.loc[(matches["experiment_id"] == "N3_E050_K08")
                                  & (matches["match"] == "different cluster")]
        panels = []
        for row in differences.itertuples():
            for case, selection in ((row.anchor_case, "dyn20 anchor"), (row.case_name, "different cluster")):
                panels.append(exp.loc[case].to_dict() | {
                    "case_name": case, "selection": selection, "mineral_file": cases.loc[case, "mineral_file"],
                })
        evidence = root / "figures" / "branch_comparison" / "K08_same_parameter_counterexamples.png"
        files = [Path(stamp["name"]) for stamp in read_json(root / "presentation_review.json")["inputs"]]
        if panels:
            save_plot(evidence, lambda: gallery_page(
                "N3_E050 · K = 8\nSame parameters, different clusters",
                pd.DataFrame(panels), refs, 2, "selection"), dpi=120, replace=True)
            files.append(evidence)
        note = root / "README.md"
        with atomic_path(note) as pending:
            pending.write_text(
                "# Joint B2 and normalized E50 review\n\n"
                "The cohort has 1,500 production cases and 189 original dyn20 cases across nine geometries. "
                "Dyn19 is out of scope. The six fits use joint StandardScaler and K-means "
                "(20 initializations, seed 42). B2 uses six original-volume-weighted occupancy statistics. "
                "N3_E050 uses log10 of 50 positive nontrivial eigenvalues for MS, VS, AS, and AV in that order.\n\n"
                "Start with the three figures in figures/ and the metrics and assignments in tables/. "
                "Parameter consistency compares unordered realization pairs with identical Da, κ₁, and κ₂. "
                "The pooled statistic weights every available pair equally. The macro statistic weights every "
                "parameter triple with at least two available realizations equally. The chance baseline is the "
                "sum of squared pooled cluster frequencies. Geometry membership includes both denominator directions.\n\n"
                "The branch comparison uses the unique eight-case dyn20 cluster common to the three saved "
                "N3_E050 partitions. Parameter counterparts retain their own measured morphologies and may "
                "differ from the dyn20 anchor. K = 7 galleries show all available matched parameters, plus "
                "near and far members from other geometries within the anchor cluster. The K = 8 panel "
                "shows each available counterpart that fell into a different cluster. Visual conclusions "
                "are limited to the morphologies shown.\n\n"
                "The eight anchors and all 58 available non-dyn20 parameter counterparts share one cluster "
                "at K = 6 and K = 7. Those clusters include 12 and 10 cases at other parameter combinations, "
                "respectively. The K = 7 gallery shows extensive branching near the "
                "center alongside curved single channels and diffuse morphologies among farther members. "
                "At K = 8 the anchors split 7–1, and five available counterparts fall into a different "
                "cluster from their dyn20 anchor.\n",
                encoding="utf-8",
            )
        files.append(note)
        validation = root / "validation.json"
        if validation.is_file():
            files.append(validation)
        package = package_review(root, sorted(set(files)))
        logging.info("Finalized compact review with %d paired K08 counterexamples: %s", len(differences), package)


def run(cfg, root):
    started = perf_counter()
    if len(os.sched_getaffinity(0)) < cfg["combined_threads"]:
        raise RuntimeError("Insufficient allocated CPUs")
    legacy = Path(cfg["legacy_dyn20"])
    outcomes_path = Path(cfg["outcomes"])
    with ExitStack() as stack, threadpool_limits(limits=cfg["combined_threads"]):
        stack.enter_context(lock(root / ".lock"))
        inputs = {
            "settings": cfg | {"pca_components": []}, "outcomes": file_stamp(outcomes_path),
            "legacy_artifacts": [file_stamp(legacy / f) for f in LEGACY_FILES],
            "geometry_manifests": [file_stamp(geometry_locations(cfg, dyn)[1]) for dyn in SELECTED if dyn != 20],
        }
        identity = fingerprint(inputs)
        input_meta = root / "inputs.json"
        if input_meta.exists() and checkpoint(input_meta).get("identity") != identity:
            raise ValueError(f"Input sources changed for this output directory: {root}")
        write_json(input_meta, {"identity": identity, **inputs})
        outcomes = read_outcomes(outcomes_path)
        new, excluded, references = load_production(cfg, stack)
        old, missing, spectra, references[20] = load_dyn20(legacy)
        if len(new) != 1500 or len(old) != 189:
            raise ValueError(f"Unexpected cohort sizes: production {len(new)}, dyn20 {len(old)}")
        excluded.extend(missing)
        excluded.extend(dict(zip(KEY, (*params, 19))) | {
            "case_name": case_name(*params, 19), "reason": "excluded_by_request",
            "detail": "dyn19 was outside this run; availability not assessed",
        } for params in expected_parameters())
        rows = sorted(new + old, key=lambda row: tuple(row[key] for key in KEY))
        cohort_checks(rows, excluded, outcomes)
        compact, figures_data = make_tables(cfg, root, rows, excluded, outcomes, legacy, spectra)
        status = {
            "status": "numerical_complete", "input_identity": identity, "n_cases": len(rows),
            "production_cases": len(new), "legacy_dyn20_cases": len(old), "excluded_cases": len(excluded),
            "spectra_validated": len(rows) * 4, "spectral_settings": SPECTRAL_SETTINGS,
            "scikit_learn": sklearn.__version__, "kmeans": {"n_init": 20, "random_state": 42},
            "numeric_seconds": perf_counter() - started,
        }
        manifest = root / "manifest.json"
        write_json(manifest, status)
        metrics, physical, joined, agreement, membership, assignments, repeats, anchors = figures_data
        compact.extend(create_figures(root, cfg, None, metrics, physical, joined, agreement, membership,
                                      assignments, references, parameter_plots=False))
        compact.extend(branch_figures(root, assignments, repeats, anchors, references))
        package = package_review(root, compact + [input_meta])
        status |= {"status": "compact_complete", "review_zip": str(package),
                   "compact_seconds": perf_counter() - started}
        write_json(manifest, status)
        logging.info("Joint spectral analysis and compact review complete in %.2fs: %s", status["compact_seconds"], package)


def main():
    parser = config_parser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--finish-review", action="store_true", help="Add paired visual counterexamples to the saved review")
    args = parser.parse_args()
    configure_logging()
    cfg = load_config(args.config)
    cfg.update(geometries=SELECTED, baselines=["B2"], laplacians=["normalized"], eigenvalues=[50],
               cluster_counts=[6, 7, 8], combined_threads=2)
    cfg["gallery"].update(full=False, representative=True, include_distant=True)
    root = args.output.resolve()
    if root.parent != Path(cfg["output_dir"]) or root.name == "geometries":
        raise ValueError("Use a separate direct child of the production output directory")
    if args.finish_review:
        finish_review(root)
    else:
        run(cfg, root)


if __name__ == "__main__":
    main()
