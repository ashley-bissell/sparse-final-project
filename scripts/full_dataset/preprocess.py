"""Archive discovery and notebook 01's geometry and mineral preprocessing."""

import csv
import io
import re
import shutil
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .common import (
    DA, KEY, VERSION, Exclusion, atomic_path, case_key, case_name, expected_parameters,
    file_stamp, fingerprint,
)

RAW_FILES = ("net.out", "net_g.out")
STEP_RE = re.compile(rb"#(\d+)\.\s*step of evolution")
COUNTS_RE = re.compile(rb"(NN|NP|NG|Nx|Ny|Ni)\s*=\s*(\d+)")
NEIGHBOR_RE = re.compile(rb"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
GROUP_RE = re.compile(rb"\(([^()]*)\)")
FIELDS = ("Va_final", "Ve_final", "occ_a", "occ_e", "occ_a_clean", "occ_e_clean",
          "occ_a_final", "occ_e_final", "void")


def inventory(raw_dir, dyn):
    """Read ZIP central directories and small summaries, never the raw archive payloads here."""
    expected = {(*params, dyn): case_name(*params, dyn) for params in expected_parameters()}
    cases = {}
    archives = {}
    for da in DA:
        archive = Path(raw_dir) / f"Da_{da:g}_10realizations.zip"
        archives[da] = {"name": str(archive), "state": "missing"}
        if not archive.is_file():
            continue
        archives[da] = file_stamp(archive) | {"state": "present"}
        with ZipFile(archive) as zipped:
            for info in zipped.infolist():
                path = PurePosixPath(info.filename.rstrip("/"))
                if path.name == "summary.csv":
                    with zipped.open(info) as binary, io.TextIOWrapper(binary) as stream:
                        for row in csv.DictReader(stream):
                            name = row["case_name"]
                            if name.endswith(f"-dyn-{dyn}"):
                                key = case_key(name)
                                if key in expected and key[0] == da:
                                    entry = cases.setdefault(key, {"files": {}})
                                    if "archive_summary" in entry:
                                        raise ValueError(f"Duplicate archive summary for {name}")
                                    entry["archive_summary"] = row
                    continue
                name = path.name if info.is_dir() else path.parent.name
                if not name.endswith(f"-dyn-{dyn}"):
                    continue
                key = case_key(name)
                if key not in expected or key[0] != da:
                    raise ValueError(f"Unexpected case {name} in {archive}")
                entry = cases.setdefault(key, {"files": {}})
                if entry.setdefault("case_name", name) != name:
                    raise ValueError(f"Ambiguous case identity {key} in {archive}")
                if path.name in RAW_FILES:
                    if path.name in entry["files"]:
                        raise ValueError(f"Ambiguous raw file {path} in {archive}")
                    entry["files"][path.name] = {
                        "member": info.filename, "crc": info.CRC, "bytes": info.file_size,
                    }

    records = []
    for key, name in expected.items():
        found = cases.get(key, {})
        archive = archives[key[0]]
        if found.get("case_name") and found.get("archive_summary"):
            if found["case_name"] != found["archive_summary"]["case_name"]:
                raise ValueError(f"Archive summary names disagree with ZIP directory for {key}")
        record = dict(zip(KEY, key)) | {
            "case_name": name, "archive": archive["name"], "files": {},
            "archive_found": archive["state"] == "present",
        } | found
        if "archive_summary" in found:
            record["case_name"] = found["archive_summary"]["case_name"]
        records.append(record)
    archive_list = list(archives.values())
    identity = fingerprint({"version": VERSION, "cases": records, "archives": archive_list})
    return identity, records, archive_list


def raw_exclusion(case):
    files = case["files"]
    if all(files.get(name, {}).get("bytes", 0) > 0 for name in RAW_FILES):
        return None
    if not case["archive_found"]:
        return "missing_archive", case["archive"]
    missing = [name for name in RAW_FILES if not files.get(name, {}).get("bytes", 0)]
    summary = case.get("archive_summary", {})
    detail = f"Missing or empty {', '.join(missing)}"
    if summary.get("error"):
        detail += f"; archive summary: {summary['error']}"
    return "missing_files", detail


def extract_case(case, directory):
    issue = raw_exclusion(case)
    if issue:
        raise Exclusion(*issue)
    try:
        with ZipFile(case["archive"]) as zipped:
            for name, source in case["files"].items():
                info = zipped.getinfo(source["member"])
                if (info.CRC, info.file_size) != (source["crc"], source["bytes"]):
                    raise RuntimeError(f"Archive changed after inventory: {case['archive']}")
                target = directory / name
                if target.is_file() and target.stat().st_size == info.file_size:
                    continue
                with atomic_path(target) as temp, zipped.open(info) as raw, temp.open("wb") as out:
                    shutil.copyfileobj(raw, out)
    except BadZipFile as error:
        raise Exclusion("archive_member_error", str(error)) from error


def terminal_snapshots(path):
    """Retain only the initial and terminal raw blocks, checking ordered step markers."""
    first = None
    step = None
    counts = {}
    rows = []
    with path.open("rb") as handle:
        for line in handle:
            if b"step of evolution" in line:
                marker = STEP_RE.match(line.strip())
                if marker is None:
                    raise Exclusion("parsing_failure", f"{path.name}: malformed timestep")
                new_step = int(marker[1])
                if step is not None:
                    if new_step <= step:
                        raise Exclusion("parsing_failure", f"{path.name}: unordered timesteps")
                    if first is None:
                        first = (step, counts, rows)
                step, counts, rows = new_step, {}, []
                continue
            line = line.strip()
            if not line:
                continue
            if line[:1].isdigit():
                if step is None:
                    raise Exclusion("missing_timesteps", f"{path.name}: data without a timestep")
                rows.append(line)
            elif match := COUNTS_RE.fullmatch(line):
                counts[match[1]] = int(match[2])
    if first is None or first[0] != 0 or not first[2] or not rows:
        raise Exclusion("missing_timesteps", f"{path.name}: requires nonempty initial step 0 and final step")
    return first, (step, counts, rows)


def parse_nodes(snapshot):
    _, header, rows = snapshot
    ids, coords, types, edges = [], [], [], set()
    if header.get(b"NN") != len(rows):
        raise Exclusion("parsing_failure", "Node records do not match NN header")
    for row in rows:
        node, x, y, z, kind, n_neighbors = row.split(b"(", 1)[0].split()
        node = int(node)
        neighbors = NEIGHBOR_RE.findall(row)
        if len(neighbors) != int(n_neighbors):
            raise Exclusion("parsing_failure", f"Neighbor count mismatch for node {node}")
        for neighbor, pore in neighbors:
            neighbor = int(neighbor)
            edges.add((min(node, neighbor), max(node, neighbor), int(pore)))
        ids.append(node)
        coords.append((float(x), float(y), float(z)))
        types.append(int(kind))
    order = np.argsort(ids)
    ids = np.asarray(ids, dtype=np.int64)[order]
    coords = np.asarray(coords)[order]
    edges = np.asarray(sorted(edges), dtype=np.int64).reshape(-1, 3)
    if (np.any(np.diff(ids) == 0) or not np.isfinite(coords).all()
            or not np.isin(edges[:, :2], ids).all() or np.any(edges[:, 0] == edges[:, 1])):
        raise Exclusion("geometry_inconsistent", "Invalid node identities, coordinates, or edges")
    return {"node_ids": ids, "coordinates": coords, "pore_edges": edges,
            "inlets_xy": coords[np.asarray(types)[order] == 1, :2]}


def parse_grains(snapshot, *, initial):
    _, header, rows = snapshot
    if header.get(b"NG") != len(rows):
        raise Exclusion("parsing_failure", "Grain records do not match NG header")
    ids, nodes, minerals, pores = [], [], [], []
    for row in rows:
        grain, va, ve, _, bn, bp = row.split(b"(", 1)[0].split()
        node_group, pore_group = GROUP_RE.findall(row)
        vertices = tuple(map(int, node_group.split()))
        if int(bn) != 3 or len(vertices) != 3 or len(set(vertices)) != 3:
            raise Exclusion("geometry_inconsistent", f"Grain {grain.decode()} has no valid triangle")
        ids.append(int(grain))
        nodes.append(vertices)
        minerals.append((float(va), float(ve)))
        if initial:
            pores.append((int(bp), b"".join(pore_group.split())))
    order = np.argsort(ids)
    ids = np.asarray(ids, dtype=np.int64)[order]
    minerals = np.asarray(minerals)[order]
    if np.any(np.diff(ids) == 0):
        raise Exclusion("geometry_inconsistent", "Duplicate grain IDs")
    if not np.isfinite(minerals).all():
        raise Exclusion("numerical_failure", "Nonfinite raw mineral volumes")
    return {"grain_ids": ids, "grain_nodes": np.asarray(nodes, dtype=np.int64)[order],
            "minerals": minerals, "pores": [pores[i] for i in order] if initial else []}


def read_case(case, directory):
    extract_case(case, directory)
    n0, n1 = terminal_snapshots(directory / RAW_FILES[0])
    g0, g1 = terminal_snapshots(directory / RAW_FILES[1])
    declared = case.get("archive_summary", {}).get("final_step")
    if n1[0] != g1[0] or (declared and str(g1[0]) != str(declared)):
        raise Exclusion("missing_timesteps", f"Inconsistent final steps: {n1[0]}, {g1[0]}, summary={declared}")
    try:
        return (parse_nodes(n0), parse_nodes(n1), parse_grains(g0, initial=True),
                parse_grains(g1, initial=False), g1[0])
    except Exclusion:
        raise
    except (ValueError, IndexError) as error:
        raise Exclusion("parsing_failure", str(error)) from error


def graph_from_edges(n_grains, edge_i, edge_j):
    rows = np.r_[edge_i, edge_j]
    cols = np.r_[edge_j, edge_i]
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_grains, n_grains))


def build_reference(states):
    nodes, _, grains, _, _ = states
    grain_nodes = grains["grain_nodes"]
    if not np.isin(grain_nodes, nodes["node_ids"]).all():
        raise Exclusion("geometry_inconsistent", "Grain references an unknown node")
    triangles = nodes["coordinates"][np.searchsorted(nodes["node_ids"], grain_nodes), :2]
    v1, v2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    volume = 0.5 * np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])  # thickness = 1
    if not np.isfinite(volume).all() or (volume <= 0).any():
        raise Exclusion("geometry_inconsistent", "Nonpositive or invalid triangle area")
    lookup = {(i, j): int(pore) for i, j, pore in nodes["pore_edges"]}
    if len(lookup) != len(nodes["pore_edges"]) or len(set(lookup.values())) != len(lookup):
        raise Exclusion("geometry_inconsistent", "Nonunique pore IDs or pore endpoint pairs")
    pore_to_grains = defaultdict(list)
    for index, (vertices, (count, raw)) in enumerate(zip(grain_nodes, grains["pores"])):
        pairs = combinations(sorted(vertices), 2)
        pores = [lookup[pair] for pair in pairs if pair in lookup]
        if len(pores) != count or not any(
            "".join(map(str, perm)).encode() == raw for perm in permutations(pores)
        ):
            raise Exclusion("geometry_inconsistent", f"Invalid pore record for grain {grains['grain_ids'][index]}")
        for pore in pores:
            pore_to_grains[pore].append(index)
    if any(len(indices) > 2 for indices in pore_to_grains.values()):
        raise Exclusion("geometry_inconsistent", "More than two grains share a pore")
    boundary_pores = sum(len(indices) == 1 for indices in pore_to_grains.values())
    edges = sorted({tuple(indices) for indices in pore_to_grains.values() if len(indices) == 2})
    edge_i, edge_j = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
    graph = graph_from_edges(len(volume), edge_i, edge_j)
    _, labels = connected_components(graph, directed=False)
    reference = nodes | {
        "grain_ids": grains["grain_ids"], "grain_nodes": np.sort(grain_nodes, axis=1),
        "triangles": triangles, "centroids": triangles.mean(axis=1),
        "V0": volume, "initial_minerals": grains["minerals"],
        "anomalous": grains["minerals"][:, 0] > volume,
        "edge_i": edge_i, "edge_j": edge_j, "component_sizes": np.bincount(labels),
    }
    return reference, {"boundary_pores": boundary_pores, "unassociated_pores": len(lookup) - len(pore_to_grains)}


def clean_case(states, reference):
    initial_nodes, final_nodes, initial, final, step = states
    for nodes in (initial_nodes, final_nodes):
        for key in ("node_ids", "coordinates", "pore_edges"):
            if not np.array_equal(nodes[key], reference[key]):
                raise Exclusion("geometry_inconsistent", f"Node snapshot differs in {key}")
    for grains in (initial, final):
        if not np.array_equal(grains["grain_ids"], reference["grain_ids"]):
            raise Exclusion("geometry_inconsistent", "Grain IDs differ from reference")
        if not np.array_equal(np.sort(grains["grain_nodes"], axis=1), reference["grain_nodes"]):
            raise Exclusion("geometry_inconsistent", "Grain-node associations differ from reference")
    if not np.allclose(initial["minerals"], reference["initial_minerals"], rtol=1e-8, atol=0):
        raise Exclusion("geometry_inconsistent", "Initial mineral volumes differ from reference")
    anomalous = reference["anomalous"]
    graph = graph_from_edges(len(anomalous), reference["edge_i"], reference["edge_j"])
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        occupancy = final["minerals"] / reference["V0"][:, None]
        clean = occupancy.copy()
        for index in np.flatnonzero(anomalous):
            neighbors = graph.indices[graph.indptr[index]:graph.indptr[index + 1]]
            valid = neighbors[~anomalous[neighbors]]
            if not valid.size:
                raise Exclusion("numerical_failure", f"Anomalous grain {reference['grain_ids'][index]} has no valid neighbors")
            clean[index] = occupancy[valid].mean(axis=0)
        totals = clean.sum(axis=1)
        a, e = (clean / np.maximum(1.0, totals)[:, None]).T
    validate_fields(a, e, len(anomalous))
    diagnostics = {
        "final_step": step, "n_grains": len(anomalous), "n_anomalous": int(anomalous.sum()),
        "n_rescaled": int((totals > 1).sum()), "max_total_before_rescale": float(totals.max()),
        "mean_host": float(a.mean()), "std_host": float(a.std(ddof=1)) if len(a) > 1 else None,
        "mean_secondary": float(e.mean()), "std_secondary": float(e.std(ddof=1)) if len(e) > 1 else None,
    }
    return {
        "grain_ids": reference["grain_ids"], "Va_final": final["minerals"][:, 0],
        "Ve_final": final["minerals"][:, 1], "occ_a": occupancy[:, 0], "occ_e": occupancy[:, 1],
        "occ_a_clean": clean[:, 0], "occ_e_clean": clean[:, 1], "occ_a_final": a,
        "occ_e_final": e, "void": np.clip(1 - a - e, 0, 1),
    }, diagnostics


def validate_fields(a, e, size):
    if (a.shape != (size,) or e.shape != (size,) or not np.isfinite(a).all()
            or not np.isfinite(e).all() or (a < 0).any() or (e < 0).any()
            or (a + e > 1 + 1e-12).any()):
        raise Exclusion("numerical_failure", "Invalid final mineral occupancy")


def load_fields(path, grain_ids, *, validate_all=False):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["grain_ids"], grain_ids):
            raise Exclusion("geometry_inconsistent", f"Grain ordering differs in {path}")
        a, e = data["occ_a_final"], data["occ_e_final"]
        if validate_all:
            for key in FIELDS:
                field = data[key]
                if field.shape != grain_ids.shape or not np.isfinite(field).all():
                    raise Exclusion("numerical_failure", f"Invalid saved field {key} in {path}")
            if not np.array_equal(data["void"], np.clip(1 - a - e, 0, 1)):
                raise Exclusion("numerical_failure", f"Inconsistent saved void in {path}")
    validate_fields(a, e, len(grain_ids))
    return a, e
