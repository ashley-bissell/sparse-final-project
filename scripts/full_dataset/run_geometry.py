"""Stage 1. Preprocess and checkpoint one independent geometry."""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter, time
from zipfile import BadZipFile

import numpy as np
from joblib import Parallel, delayed, parallel_config
from scipy import sparse
from threadpoolctl import threadpool_limits

from .common import (
    KEY, POLAR, REPRESENTATIONS, SPECTRAL_SETTINGS, VERSION, Exclusion, atomic_path, checkpoint,
    config_parser, configure_logging, file_stamp, fingerprint, load_config, lock, write_json, write_records,
)
from .polar_mapping import candidate_grid, map_geometry, mapping_diagnostics, validate_mapping
from .preprocess import (
    RAW_FILES, build_reference, clean_case, graph_from_edges, inventory, load_fields,
    raw_exclusion, read_case,
)
from .spectral_features import (
    laplacian, legacy_fields_match, legacy_spectra, solve, validate_spectrum, weights,
)
from .statistical_features import statistical_features

CACHE_ERRORS = (OSError, ValueError, KeyError, EOFError, BadZipFile)


def geometry_locations(cfg, dyn):
    data_id, cases, archives = inventory(cfg["raw_dir"], dyn)
    root = Path(cfg["output_dir"]) / "geometries" / f"dyn{dyn}" / data_id
    selection = {
        "version": VERSION, "data_id": data_id, "polar": POLAR,
        "limit": cfg["simulation_limit"], "laplacians": cfg["laplacians"],
        "eigenvalues": cfg["eigenvalues"], "spectral_settings": SPECTRAL_SETTINGS, "dyn": dyn,
    }
    manifest = root / "runs" / fingerprint(selection) / "manifest.json"
    return root, manifest, selection, cases, archives


def save_npz(path, **arrays):
    with atomic_path(path) as temp:
        np.savez_compressed(temp, **arrays)


def read_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def matches_stamp(path, stamp):
    try:
        return file_stamp(path) == stamp
    except FileNotFoundError:
        return False


def reference_for_cases(root, scratch, cases):
    target, metadata_file = root / "reference_geometry.npz", root / "reference.json"
    adjacency_file = root / "adjacency.npz"
    metadata = checkpoint(metadata_file)
    if (matches_stamp(target, metadata.get("file"))
            and matches_stamp(adjacency_file, metadata.get("adjacency"))):
        try:
            reference = read_npz(target)
            if reference["triangles"].shape == (metadata["n_grains"], 3, 2):
                return reference, metadata
        except CACHE_ERRORS:
            logging.warning("Rebuilding unreadable reference %s", target)
    rejected = []
    for case in cases:
        if raw_exclusion(case):
            continue
        name = case["case_name"]
        try:
            states = read_case(case, scratch / name)
            reference, diagnostics = build_reference(states)
            clean_case(states, reference)
        except (Exclusion, FloatingPointError) as error:
            rejected.append({"case_name": name, "reason": getattr(error, "reason", "numerical_failure"),
                             "detail": str(error)})
            logging.warning("Reference candidate %s rejected: %s", name, error)
            continue
        save_npz(target, **reference)
        n_grains = len(reference["grain_ids"])
        with atomic_path(adjacency_file) as temp:
            sparse.save_npz(temp, graph_from_edges(n_grains, reference["edge_i"], reference["edge_j"]))
        metadata = diagnostics | {
            "case_name": name, "n_grains": n_grains, "n_edges": len(reference["edge_i"]),
            "component_sizes": reference["component_sizes"].tolist(),
            "n_anomalous": int(reference["anomalous"].sum()),
            "inlets_xy": reference["inlets_xy"].tolist(), "file": file_stamp(target),
            "adjacency": file_stamp(adjacency_file), "rejected_candidates": rejected,
        }
        write_json(metadata_file, metadata)
        return reference, metadata
    write_json(root / "reference_failure.json", {"rejected_candidates": rejected,
                                               "message": "No usable reference simulation"})
    raise RuntimeError(f"No usable reference geometry for {root}")


def prepare_mapping(root, reference, reference_file):
    target = root / "polar_mapping.npz"
    record_path = root / "polar_mapping.json"
    record = checkpoint(record_path)
    if record.get("polar") == POLAR and record.get("reference") == reference_file:
        if matches_stamp(target, record.get("file")):
            try:
                with np.load(target, allow_pickle=False) as mapping:
                    validate_mapping(mapping["sample_grain_indices"], mapping["valid_mask"],
                                     record["candidate_cells"], len(reference["grain_ids"]))
                return record
            except CACHE_ERRORS:
                logging.warning("Rebuilding unreadable polar mapping %s", target)
    start = perf_counter()
    grid = candidate_grid()
    indices = map_geometry(reference, grid)
    save_npz(target, **grid, sample_grain_indices=indices, valid_mask=indices >= 0)
    record = mapping_diagnostics(indices, grid, reference["V0"]) | {
        "polar": POLAR, "reference": reference_file, "file": file_stamp(target),
        "seconds": perf_counter() - start,
    }
    write_json(record_path, record)
    logging.info("Polar mapping: %d/%d cells, %.2f%% original grain area", record["valid_cells"],
                 record["candidate_cells"], 100 * record["grain_area_coverage"])
    return record


def read_saved_spectrum(path, mode, count, field_file):
    try:
        record = checkpoint(path)
        if (record.get("field_file") == field_file and record.get("status") == "success"
                and record.get("spectral_settings") == SPECTRAL_SETTINGS):
            validate_spectrum(record, mode, count)
            return record
    except CACHE_ERRORS:
        logging.warning("Invalid spectral checkpoint %s", path)
    return None


def process_case(case, root, scratch, reference, reference_file, modes, count, legacy_root, legacy):
    start = perf_counter()
    name = case["case_name"]
    directory = root / "cases" / name
    path = directory / "minerals.npz"
    record_file = directory / "preprocess.json"
    summary = {key: case[key] for key in (*KEY, "case_name")}
    states_dir = scratch / name
    with lock(directory / ".lock"):
        record = checkpoint(record_file)
        use_cached = (record.get("status") == "success" and record.get("reference") == reference_file
                      and matches_stamp(path, record.get("file")))
        if use_cached:
            try:
                a, e = load_fields(path, reference["grain_ids"], validate_all=True)
            except CACHE_ERRORS:
                use_cached = False
                logging.warning("Rebuilding unreadable mineral fields for %s", name)
        if not use_cached:
            try:
                fields, diagnostics = clean_case(read_case(case, states_dir), reference)
                save_npz(path, **fields)
                a, e = load_fields(path, reference["grain_ids"], validate_all=True)
            except (Exclusion, FloatingPointError) as error:
                summary.update(status="excluded", reason=getattr(error, "reason", "numerical_failure"),
                               detail=str(error), seconds=perf_counter() - start)
                write_json(record_file, summary)
                return summary
            record = summary | diagnostics | {
                "status": "success", "file": file_stamp(path), "reference": reference_file,
                "seconds": perf_counter() - start,
            }
            write_json(record_file, record)
        # The persistent fields and preprocessing record are now both checked.
        for raw_file in RAW_FILES:
            (states_dir / raw_file).unlink(missing_ok=True)
        if states_dir.is_dir() and not any(states_dir.iterdir()):
            states_dir.rmdir()

        baseline = statistical_features(a, e, reference["V0"])
        baseline_file = directory / "statistics.json"
        if checkpoint(baseline_file) != baseline:
            write_json(baseline_file, baseline)
        summary |= {
            "minerals": record["file"], "statistics": baseline, "preprocessing_seconds": record["seconds"],
            "n_grains": len(a), "n_edges": len(reference["edge_i"]), "final_step": record["final_step"],
            "n_anomalous": record["n_anomalous"], "n_rescaled": record["n_rescaled"],
            "spectra": {}, "spectral_failures": {},
        }
        if len(reference["component_sizes"]) != 1:
            # A disconnected graph does not have the single null eigenvalue required by S3/N3.
            return summary | {"status": "excluded", "reason": "disconnected_graph",
                              "detail": f"Component sizes: {reference['component_sizes'].tolist()}",
                              "seconds": perf_counter() - start}

        pending = []
        for mode in modes:
            summary["spectra"][mode] = {}
            for code in REPRESENTATIONS:
                spectral_path = directory / "spectra" / mode / f"{code}.json"
                cached = read_saved_spectrum(spectral_path, mode, count, record["file"])
                if cached is None:
                    pending.append((mode, code, spectral_path))
                else:
                    summary["spectra"][mode][code] = file_stamp(spectral_path)
        i, j = reference["edge_i"], reference["edge_j"]
        edge_weights = weights(a, e, i, j) if pending else {}
        legacy_matches = bool(pending and legacy and legacy_fields_match(
            legacy_root, name, reference["grain_ids"], a, e
        ))
        for mode, code, spectral_path in pending:
            spectrum_start = perf_counter()
            try:
                matrix, null, diagnostics = laplacian(i, j, edge_weights[code], len(a), mode)
                old = legacy.get(mode, {}).get(code) if legacy_matches else None
                reuse = old and all(np.isclose(diagnostics[key], old[key], rtol=1e-10, atol=1e-12)
                                    for key in ("trace", "mean_edge_weight"))
                result = old if reuse else solve(matrix, null, mode, count)
                validate_spectrum(result, mode, count)
                write_json(spectral_path, {
                    "source": "computed", **result, **diagnostics, "status": "success",
                    "field_file": record["file"], "spectral_settings": SPECTRAL_SETTINGS,
                    "elapsed_seconds": perf_counter() - spectrum_start,
                })
                summary["spectra"][mode][code] = file_stamp(spectral_path)
            except (Exclusion, FloatingPointError) as error:
                failure = {"reason": getattr(error, "reason", "numerical_failure"), "detail": str(error)}
                summary["spectral_failures"][f"{mode}/{code}"] = failure
                # Keep any shorter, validated spectrum if this attempt was an upgrade.
                write_json(spectral_path.with_suffix(".failure.json"), failure | {
                    "field_file": record["file"], "requested_nontrivial": count,
                    "elapsed_seconds": perf_counter() - spectrum_start,
                })
            else:
                spectral_path.with_suffix(".failure.json").unlink(missing_ok=True)
    failed = summary["spectral_failures"]
    reasons = {failure["reason"] for failure in failed.values()}
    reason = next(iter(reasons)) if len(reasons) == 1 else "incomplete_spectra"
    return summary | {
        "status": "excluded" if failed else "success",
        "reason": reason if failed else "", "seconds": perf_counter() - start,
    }


def run_geometry(cfg, dyn, stop_at=None, stop_file=None):
    def should_pause():
        return (stop_at is not None and time() >= stop_at) or (
            stop_file is not None and stop_file.exists()
        )

    if should_pause():
        logging.warning("dyn%s paused before starting; deadline or stop file is active", dyn)
        return False
    started = perf_counter()
    root, manifest_path, selection, cases, archives = geometry_locations(cfg, dyn)
    scratch = Path(cfg["scratch_dir"]) / "raw" / f"dyn{dyn}" / selection["data_id"]
    scratch.mkdir(parents=True, exist_ok=True)
    logging.info("Processing dyn%s (%s)", dyn, root)
    with lock(root / ".lock"):
        manifest_path.unlink(missing_ok=True)
        inventory_path = root / "inventory.json"
        inventory_record = {"archives": archives, "cases": cases}
        if checkpoint(inventory_path) != inventory_record:
            write_json(inventory_path, inventory_record)
        eligible = [case for case in cases if not raw_exclusion(case)]
        limit = cfg["simulation_limit"]
        selected = eligible[:limit]
        selected_names = {case["case_name"] for case in selected}
        rows = {}
        for case in cases:
            name = case["case_name"]
            if name not in selected_names:
                reason, detail = raw_exclusion(case) or ("simulation_limit", "Outside selected smoke-test cases")
                rows[name] = {key: case[key] for key in (*KEY, "case_name")} | {
                    "status": "excluded", "reason": reason, "detail": detail,
                }
        run_dir = manifest_path.parent
        write_records(run_dir / "inventory_exclusions.csv", list(rows.values()),
                      [*KEY, "case_name", "status", "reason", "detail"])
        reference, reference_record = reference_for_cases(root, scratch, selected)
        polar = prepare_mapping(root, reference, reference_record["file"])
        modes = cfg["laplacians"]
        legacy = legacy_spectra(cfg["legacy_dyn20"], reference, modes) if dyn == 20 else {}
        workers, threads = cfg["workers"], cfg["threads_per_worker"]
        allocated = os.environ.get("SLURM_CPUS_PER_TASK")
        if allocated and workers * threads > int(allocated):
            raise RuntimeError(f"Need {workers * threads} Slurm CPUs per task, got {allocated}")
        count = max(cfg["eigenvalues"])
        with threadpool_limits(limits=threads), parallel_config(
            backend="loky", inner_max_num_threads=threads, temp_folder=str(scratch),
        ), Parallel(n_jobs=workers, return_as="generator_unordered") as parallel:
            # An allocation deadline requires bounded dispatch. Each group finishes before
            # checking the cutoff, so no queued cases start after a pause decision.
            group_size = workers if stop_at is not None or stop_file is not None else max(1, len(selected))
            index = 0
            for offset in range(0, len(selected), group_size):
                if should_pause():
                    break
                cases_in_group = selected[offset:offset + group_size]
                tasks = (
                    delayed(process_case)(
                        case, root, scratch, reference, reference_record["file"], modes, count,
                        cfg["legacy_dyn20"],
                        {mode: {code: lookup[case["case_name"], code] for code in REPRESENTATIONS
                                if (case["case_name"], code) in lookup} for mode, lookup in legacy.items()
                         if (case["case_name"], "MS") in lookup},
                    )
                    for case in cases_in_group
                )
                for row in parallel(tasks):
                    index += 1
                    rows[row["case_name"]] = row
                    logging.info("dyn%s %d/%d %s %s (%.2fs) %s", dyn, index, len(selected),
                                 row["case_name"], row["status"], row["seconds"], row["reason"])
        if len(rows) != len(cases):
            write_json(run_dir / "partial.json", {
                "status": "paused", "selection": selection,
                "seconds": perf_counter() - started, "cases": list(rows.values()),
                "n_selected_attempted": index, "n_selected_remaining": len(selected) - index,
            })
            logging.warning("dyn%s paused after %d/%d selected cases; restart uses its case checkpoints",
                            dyn, index, len(selected))
            return False
        ordered = [rows[case["case_name"]] for case in cases]
        write_records(run_dir / "preprocessing_and_spectra.csv", [
            {key: json.dumps(value) if isinstance(value, dict) else value
             for key, value in row.items() if key != "statistics"} for row in ordered
        ])
        write_records(run_dir / "statistical_features.csv", [
            {key: row[key] for key in (*KEY, "case_name")} | row["statistics"]
            for row in ordered if "statistics" in row
        ])
        write_json(run_dir / "failures.json", [row for row in ordered if row["status"] != "success"])
        successes = sum(row["status"] == "success" for row in ordered)
        if not successes:
            raise RuntimeError(f"dyn{dyn}: no cases have all required representations; see {run_dir}")
        write_json(manifest_path, {
            "status": "complete", "selection": selection, "configuration": cfg, "reference": reference_record,
            "mapping": polar, "processed_count": len(selected), "included_count": successes,
            "seconds": perf_counter() - started, "cases": ordered,
        })
        (run_dir / "partial.json").unlink(missing_ok=True)
        logging.info("dyn%s reconciled %d/%d complete cases (%.2fs)", dyn, successes, len(cases),
                     perf_counter() - started)
        return True


def main():
    parser = config_parser(__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dyn", type=int)
    mode.add_argument("--list-geometries", action="store_true")
    parser.add_argument("--stop-at", help="Stop dispatching cases at this ISO-8601 timestamp with UTC offset")
    parser.add_argument("--stop-file", type=Path, help="Pause dispatching when this file appears")
    args = parser.parse_args()
    cfg = load_config(args.config)
    deadline = datetime.fromisoformat(args.stop_at) if args.stop_at else None
    if deadline is not None and deadline.tzinfo is None:
        parser.error("--stop-at requires an explicit UTC offset")
    if args.list_geometries:
        print(*cfg["geometries"])
    elif args.dyn not in cfg["geometries"]:
        parser.error(f"dyn{args.dyn} is absent from geometries")
    else:
        configure_logging()
        completed = run_geometry(
            cfg, args.dyn, stop_at=deadline.timestamp() if deadline else None, stop_file=args.stop_file,
        )
        if not completed:
            raise SystemExit(75)


if __name__ == "__main__":
    main()
