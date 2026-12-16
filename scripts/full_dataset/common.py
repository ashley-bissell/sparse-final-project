"""Shared configuration, case identifiers, and checkpoint I/O."""

import argparse
import csv
import fcntl
import filecmp
import hashlib
import json
import logging
import os
import re
import tempfile
from contextlib import contextmanager
from itertools import product
from pathlib import Path


HERE = Path(__file__).resolve().parent
VERSION = 1  # Bump when a change invalidates scientific checkpoints.
DA = (0.01, 0.02, 0.03, 0.06, 0.1, 0.2, 0.5)
KAPPA1 = (0.01, 0.1, 1, 10, 20, 50)
KAPPA2 = (0, 0.01, 0.1, 1, 10)
GEOMETRIES = (12, 13, 14, 15, 16, 17, 18, 19, 20, 107)
KEY = ["Da", "kappa1", "kappa2", "dyn"]
PARAMETERS = KEY[:3]
REPRESENTATIONS = {
    "MS": "Mineral balance similarity",
    "VS": "Void fraction similarity",
    "AS": "Absolute secondary mineral",
    "AV": "Absolute void fraction",
}
LAPLACIANS = {"unnormalized": "S3", "normalized": "N3"}
# Literal values from both saved dyn20 configuration.json files.
SPECTRAL_SETTINGS = {
    "sigma_m": 0.348819, "sigma_p": 0.142263, "weight_floor": 1e-4,
    "weight_regularization": "maximum", "eigen_shift": -1e-6, "eigen_tolerance": 1e-8,
}
POLAR = {"center": [100.0, 100.0], "radius": 100.0, "n_radial": 810}
CASE_PATTERN = re.compile(
    r"Da-(?P<Da>[\d.]+)-d0-0\.1-gamma-1\.05-kappa-(?P<kappa1>[\d.]+)"
    r"-cut_factor-(?P<kappa2>[\d.]+)-dyn-(?P<dyn>\d+)"
)


class Exclusion(ValueError):
    """A case-level data or numerical failure that can be reported and skipped."""

    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


def expected_parameters():
    return product(DA, KAPPA1, KAPPA2)


def case_name(da, kappa1, kappa2, dyn):
    return f"Da-{da:g}-d0-0.1-gamma-1.05-kappa-{kappa1:g}-cut_factor-{kappa2:g}-dyn-{dyn}"


def case_key(name):
    match = CASE_PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"Unrecognized case identifier {name!r}")
    return (*(float(match[k]) for k in PARAMETERS), int(match["dyn"]))


def config_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=HERE / "config.json",
                        help="JSON overrides for the production configuration")
    return parser


def load_config(path):
    cfg = read_json(HERE / "config.json")
    overrides = read_json(path)
    unknown = overrides.keys() - cfg.keys()
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    gallery = cfg["gallery"]
    if "gallery" in overrides:
        if overrides["gallery"].keys() - gallery.keys():
            raise ValueError("Unknown gallery options")
        gallery.update(overrides["gallery"])
    cfg.update(overrides)
    cfg["gallery"] = gallery
    allowed = {
        "geometries": GEOMETRIES, "baselines": ("B1", "B2"), "laplacians": LAPLACIANS,
        "eigenvalues": (20, 50, 100), "pca_components": (20, 50, 100),
    }
    for key, choices in allowed.items():
        values = cfg[key]
        if (not isinstance(values, list) or not values or len(values) != len(set(values))
                or any(v not in choices for v in values)):
            raise ValueError(f"{key} must contain distinct selections from {list(choices)}")
    for key in ("geometries", "eigenvalues", "pca_components"):
        cfg[key] = sorted(cfg[key])
    for key in ("baselines", "laplacians"):
        cfg[key] = [value for value in allowed[key] if value in cfg[key]]
    for setting in ("workers", "threads_per_worker", "combined_threads"):
        if type(cfg[setting]) is not int or cfg[setting] < 1:
            raise ValueError(f"{setting} must be a positive integer")
    limit = cfg["simulation_limit"]
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("simulation_limit must be null or a positive integer")
    ks = cfg["cluster_counts"]
    if not isinstance(ks, list) or not ks or any(type(k) is not int or k < 2 for k in ks):
        raise ValueError("cluster_counts must contain integers of at least 2")
    cfg["cluster_counts"] = sorted(set(ks))
    for key in ("full", "representative", "include_distant"):
        if type(gallery[key]) is not bool:
            raise ValueError(f"gallery.{key} must be a boolean")
    for key in ("page_size", "dpi"):
        if type(gallery[key]) is not int or gallery[key] < 1:
            raise ValueError(f"gallery.{key} must be a positive integer")
    for key in ("raw_dir", "legacy_dyn20", "outcomes", "output_dir", "scratch_dir"):
        if key == "legacy_dyn20" and cfg[key] is None:
            continue
        target = Path(cfg[key]).expanduser()
        cfg[key] = str((path.resolve().parent / target).resolve())
    sources = [Path(cfg[k]) for k in ("raw_dir", "legacy_dyn20", "outcomes") if cfg[k]]
    for key in ("output_dir", "scratch_dir"):
        target = Path(cfg[key])
        if any(target == source or source in target.parents or target in source.parents
               for source in sources):
            raise ValueError(f"{key} must be separate from input data: {target}")
    if cfg["output_dir"] == cfg["scratch_dir"]:
        raise ValueError("output_dir and scratch_dir must differ")
    return cfg


def fingerprint(value):
    normalized = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(normalized.encode()).hexdigest()[:24]


def file_stamp(path):
    stat = path.stat()
    return {"name": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def checkpoint(path):
    try:
        return read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        yield Path(name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_json(path, record):
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_summary(path, record):
    if not path.is_file() or checkpoint(path) != record:
        write_json(path, record)


def write_records(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with atomic_path(path) as temp, temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_frame(path, frame):
    if not path.is_file():
        with atomic_path(path) as temp:
            frame.to_csv(temp, index=False)
        return
    # Keep the input stamps of unchanged presentation tables stable across restarts.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / path.name
        frame.to_csv(temp, index=False)
        if not filecmp.cmp(path, temp, shallow=False):
            os.replace(temp, path)


@contextmanager
def lock(path, *, shared=False):
    """Release automatically if Slurm kills the process."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


def configure_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
