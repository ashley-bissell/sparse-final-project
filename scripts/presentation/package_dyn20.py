"""Build a self-contained presentation source ZIP without editing source artifacts."""

import argparse
import csv
import io
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from PIL import Image

from .dyn20_figures import FIGURES, RAW_CASE, build_figures

REPO = Path(__file__).resolve().parents[2]
USER_ROOT = REPO.parents[1]
DATA = USER_ROOT / "data/pore_network/processed/dyn20"
SIM = REPO.parent / "karst-3.0-fracture-redissolution"
NOTEBOOKS = {
    "01": "Raw output, grain geometry, shared pores, cleaning and preprocessing",
    "02": "Physical weights, sparse Laplacians and validated E20 eigensolves",
    "03": "Spectral preprocessing, clustering and RGB morphology interpretation",
    "04": "Extended E100 unnormalized spectral features and numerical validation",
    "05": "Clustering with extended spectra, ARI and morphology review",
    "06": "Symmetric normalized spectra, validation and clustering",
    "07": "Statistical baselines, connectivity, polar PCA and physical outcomes",
}
DATA_SECTIONS = {
    "baseline_results": ("B1/B2 features, assignments, metrics and ARI", "07"),
    "clustering_results": ("Exploratory E20 clustering assignments, metrics and settings", "03"),
    "extended_clustering_results": ("Primary unnormalized E20/E50/E100 assignments, metrics and ARI", "05"),
    "normalized_clustering_results": ("Primary normalized E20/E50/E100 assignments, metrics and ARI", "06"),
    "parameter_connectivity": ("Parameter-space connected components and cluster-size adjustments", "07"),
    "pca_results": ("Saved area-weighted PCA scores, variance, assignments and metrics", "07"),
    "physical_outcome_evaluation": ("Case matches, clogging AMI, eta squared and cluster distributions", "07"),
    "polar_features": ("Case ordering of the saved adaptive polar raster", "07"),
    "spectral_features": ("E20 spectra, per-graph numerical diagnostics and settings", "02"),
    "spectral_features_100": ("E100 unnormalized spectra, per-graph numerical diagnostics and settings", "04"),
    "spectral_features_normalized_100": ("E100 symmetric normalized spectra, per-graph diagnostics and settings", "06"),
}
DATA_FILES = {
    "adjacency.npz": "Original sparse, shared-pore grain adjacency",
    "case_manifest.csv": "Original identities of 189 usable dyn20 simulations",
    "laplacian_unweighted.npz": "Original sparse unweighted D − A",
    "missing_cases.csv": "21 absent combinations in the 210-case grid",
    "processing_log.jsonl": "Per-case preprocessing status, diagnostics and time",
    "processing_summary.csv": "Saved statistics and preprocessing diagnostics for each case",
    "reference_geometry.npz": "Original grain IDs, triangles, centroids, capacity and anomaly flags",
}
GALLERIES = {
    "B1_K07": ("cluster_00.png", "07"),
    "B2_K07": ("cluster_00.png", "07"),
    "S3_E050_K07": ("cluster_00.png", "05"),
    "S3_E100_K07": ("cluster_01.png", "05"),
    "N3_E050_K07": ("cluster_00.png", "06"),
    "PCA_E020_K07": ("cluster_00.png", "07"),
    "S3_MS+VS+AS+AV_K06": ("cluster_00.png", "03"),
}
PRIMARY = {
    "baseline_results": ("statistical_cluster_assignments.csv", "statistical_clustering_metrics.csv"),
    "extended_clustering_results": ("cluster_assignments.csv", "clustering_metrics.csv"),
    "normalized_clustering_results": ("cluster_assignments.csv", "clustering_metrics.csv"),
    "pca_results": ("cluster_assignments.csv", "clustering_metrics.csv"),
}
EXCLUDED_DATA = {"pca_model.joblib", "weighted_polar_features.npy", "polar_mapping.npz"}


def notebook_names(numbers):
    return "; ".join(next(REPO.glob(f"notebooks/{number}_*.ipynb")).name for number in numbers.split())


def make_primary_tables(out):
    metadata = ["case_name", "Da", "kappa1", "kappa2"]
    manifest = pd.read_csv(DATA / "case_manifest.csv")[metadata]
    assignments = manifest.copy()
    assignments["dyn"] = 20
    metrics = []
    for section, (labels, scores) in PRIMARY.items():
        source = pd.read_csv(DATA / section / labels)
        columns = [key for key in source if "_K" in key]
        assignments = assignments.merge(
            source[[*metadata, *columns]], on=metadata, how="left", validate="one_to_one",
        )
        metrics.append(pd.read_csv(DATA / section / scores))
    physical = pd.read_csv(DATA / "physical_outcome_evaluation/physical_evaluation_summary.csv")
    internal = pd.concat(metrics, ignore_index=True)
    groups = [key for key in assignments if "_K" in key]
    assert len(assignments) == 189 and len(groups) == 33 and assignments[groups].notna().all().all()
    assert set(groups) == set(internal["experiment_id"]) == set(physical["experiment_id"])
    assert len(internal) == len(physical) == 33
    merged = internal.merge(physical, on=["experiment_id", "n_clusters"], validate="one_to_one")
    assert len(merged) == len(groups)
    assignments.to_csv(out / "primary_assignments_33.csv", index=False)
    merged.to_csv(out / "primary_metrics_33.csv", index=False)


def plot_source(path):
    key = path.stem
    if path.parent.name == "parameter_connectivity":
        return "Connectivity of assigned physical parameter combinations within a cluster", "07"
    if path.parent.name in ("parameter_space", "parameter_surfaces"):
        return "Cluster labels in physical parameter space, slices or interactive cluster surfaces", "07"
    if path.parent.name == "gallery_batch":
        return "Batch gallery experiment metadata, assignments or rendering log", "03 05 06 07"
    if path.parent.name == "pca_analysis":
        return "Cumulative variance explained by area-weighted polar PCA", "07"
    if "candidate_weight" in key:
        return "Physical fields and candidate weighted-edge maps", "02"
    if "eigenvalue" in key:
        return "Stored spectra or geometric-mean comparisons of weighted graph eigenvalues", "03 04"
    if "spectral" in key or "silhouette" in key:
        return "Preprocessing or clustering comparisons across spectral representations", "03"
    return "Initial geometry, mineral fields or preprocessing diagnostic visualization", "01"


def add_file(archive, entries, target, source, meaning, notebooks, *, preview=False, origin=None):
    stat = source.stat()
    original = str(source) if origin is None else origin
    treatment = "Original file"
    if preview and source.suffix.lower() == ".png" and stat.st_size > 650_000:
        is_gallery = "morphology_galleries" in source.parts
        limit = 2200 if is_gallery else 2800
        with Image.open(source) as image:
            image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
            rgb = Image.new("RGB", image.size, "white")
            rgba = image.convert("RGBA")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            encoded = io.BytesIO()
            rgb.save(encoded, format="JPEG", quality=92 if is_gallery else 94, subsampling=0, optimize=True)
        if encoded.tell() < stat.st_size:
            target = str(Path(target).with_suffix(".jpg"))
            archive.writestr(target, encoded.getvalue())
            treatment = f"Presentation copy at {image.width}×{image.height}; original filename in origin"
        else:
            archive.write(source, arcname=target)
    else:
        archive.write(source, arcname=target)
    info = archive.getinfo(target)
    entries.append({"artifact": target, "origin": original, "scientific_meaning": meaning,
                    "notebooks": notebook_names(notebooks), "treatment": treatment,
                    "encoded_bytes": info.file_size, "crc32": f"{info.CRC:08x}"})


def populate_archive(archive, entries, generated):
    for number, meaning in NOTEBOOKS.items():
        path, = REPO.glob(f"notebooks/{number}_*.ipynb")
        with path.open(encoding="utf-8") as handle:
            notebook = json.load(handle)
        n_saved = sum(bool(c.get("outputs")) for c in notebook["cells"])
        del notebook
        add_file(archive, entries, f"notebooks/{path.name}", path,
                 f"{meaning}; {n_saved} cells with saved outputs", number)
    for path in sorted((REPO / "outputs").rglob("*")):
        if not path.is_file() or "morphology_galleries" in path.parts:
            continue
        meaning, notebook = plot_source(path)
        add_file(archive, entries, path.relative_to(REPO).as_posix(), path, meaning, notebook, preview=True)
    for experiment, (filename, notebook) in GALLERIES.items():
        directory = REPO / "outputs/morphology_galleries" / experiment
        path = directory / filename
        if not path.is_file():
            path = sorted(directory.glob("*.png"))[0]
        add_file(archive, entries, path.relative_to(REPO).as_posix(), path,
                 f"Selected original morphology gallery for {experiment} in blue/red/white", notebook, preview=True)
    for name, meaning in DATA_FILES.items():
        add_file(archive, entries, f"dyn20/{name}", DATA / name, meaning, "01")
    for directory, (meaning, notebook) in DATA_SECTIONS.items():
        for path in sorted((DATA / directory).iterdir()):
            if path.is_file() and path.name not in EXCLUDED_DATA:
                add_file(archive, entries, f"dyn20/{directory}/{path.name}", path, meaning, notebook)
    figures_notebooks = ("01", "01", "01", "01 02", "02 04 06", "07", "04 06", "03 07")
    for (name, meaning), notebooks in zip(FIGURES.items(), figures_notebooks):
        source = generated / name
        with Image.open(source) as image:
            image.verify()
        add_file(archive, entries, f"presentation_figures/{name}", source, meaning, notebooks,
                 origin=f"Generated by scripts/presentation/dyn20_figures.py from {DATA}")
    for name, meaning, notebooks in (
        ("primary_assignments_33.csv", "189 cases by 33 primary assignments; joined on exact case keys", "03 05 06 07"),
        ("primary_metrics_33.csv", "Matched internal and physical outcome scores for all 33 configurations", "03 05 06 07"),
        ("eigenpair_validation_summary.csv", "Worst saved E100 validation values and spectral bounds", "04 06"),
        ("polar_grid_ring_summary.csv", "Radius and angular sector count for each stored dyn20 polar ring", "07"),
    ):
        add_file(archive, entries, f"summary_tables/{name}", generated / name, meaning, notebooks,
                 origin=f"Derived from saved results under {DATA}")
    for name in ("net.out", "net_g.out"):
        add_file(archive, entries, f"raw_excerpts/{name}.excerpt.txt", generated / f"{name}.excerpt.txt",
                 "Annotated excerpts with selected original simulation data records", "01",
                 origin=f"Da_0.01_10realizations.zip/{RAW_CASE}/{name}; exact member in excerpt")
    for path in (SIM / "README.md", *(SIM / "src" / name for name in
                  ("network_generation.cc", "printing_net.cc", "grain.cc"))):
        add_file(archive, entries, f"source/simulation/{path.relative_to(SIM)}", path,
                 "Simulation source documentation, radial network generation, raw output, or grain volumes", "01")
    for directory in ("scripts/full_dataset", "scripts/presentation", "slurm"):
        for path in sorted((REPO / directory).glob("*")):
            if path.is_file() and path.suffix in (".py", ".json", ".md", ".sbatch", ".sh"):
                add_file(archive, entries, f"source/{path.relative_to(REPO)}", path,
                         "Analysis source, run configuration or reproducibility instructions", "01 02 07")


def archive_readme():
    return """# Dyn20 presentation source package

The saved dyn20 investigation has 189 usable simulations on one fixed geometry.
The seven notebooks are preserved byte for byte with their saved cell outputs.
Start with the eight figures in presentation_figures/ and the two primary tables
in summary_tables/. MANIFEST.csv records the origin and scientific meaning of
each entry, together with the related notebook and any image conversion.

All standalone repository plots are represented. Large raster originals are
included as downsampled presentation copies, and the gallery directory contains
selected pages. The parameter-surface HTML can be opened with a web browser.
The full raw archives, the full PCA model and raster feature matrix, the full
polar lookup array, and the rest of the galleries are available in their
original research locations. The annotated excerpts use real simulation rows.

The new figures use original nodes, triangles, sparse matrices, mineral values,
or saved spectrum diagnostics. The full-disk polar illustration displays a
deterministic subset for readability. Its zooms show every candidate in their
windows. Mineral morphology uses blue for host, red for secondary and white
for void, mixed by fractional occupancy. The separate graph-weight color scale
represents edge weights. Physical outcomes are supplementary measurements.
"""


def build_package(target, scratch):
    manifest = target.with_suffix(".manifest.csv")
    if target.exists() or manifest.exists():
        raise FileExistsError(f"Presentation ZIP or manifest already exists: {target}")
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="dyn20-presentation-") as location:
        work = Path(location)
        generated = work / "generated"
        build_figures(DATA, generated, work / "raw_case")
        make_primary_tables(generated)
        entries = []
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".dyn20-presentation-") as private:
            pending = Path(private) / target.name
            manifest_pending = Path(private) / manifest.name
            with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
                populate_archive(archive, entries, generated)
                intro = generated / "README.md"
                intro.write_text(archive_readme(), encoding="utf-8")
                add_file(archive, entries, "README.md", intro,
                         "Package navigation, coverage and visual encoding", "01 02 07",
                         origin="Generated by scripts/presentation/package_dyn20.py")
                with manifest_pending.open("w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
                    writer.writeheader()
                    writer.writerows(entries)
                archive.write(manifest_pending, arcname="MANIFEST.csv")
            with ZipFile(pending) as archive:
                assert archive.testzip() is None
                assert len(archive.namelist()) == len(entries) + 1
                assert len(archive.namelist()) == len(set(archive.namelist()))
            os.link(pending, target)
            os.link(manifest_pending, manifest)
    print(f"ZIP {target} ({target.stat().st_size:,} bytes), {len(entries) + 1} entries")
    print(f"Manifest {manifest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    build_package(args.output.resolve(), args.scratch.resolve())


if __name__ == "__main__":
    main()
