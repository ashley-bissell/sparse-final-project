"""Batch plots and restartable, paginated morphology galleries."""

import logging
from math import ceil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from .common import DA, KAPPA1, KAPPA2, atomic_path, checkpoint, file_stamp, write_json
from .preprocess import load_fields
from .run_geometry import matches_stamp


def valid_png(path):
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or min(image.size) <= 0:
                return False
            image.verify()
        return True
    except (OSError, SyntaxError, ValueError):
        return False


def save_plot(path, make_figure, dpi=145, *, replace=False):
    if not replace and valid_png(path):
        return
    fig = make_figure()
    try:
        with atomic_path(path) as temp:
            fig.savefig(temp, dpi=dpi, facecolor="white")
            if not valid_png(temp):
                raise IOError(f"Invalid figure {path}")
    finally:
        plt.close(fig)


def pca_plot(explained):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(explained["component"], explained["cumulative_explained_variance_ratio"], color="#185a7d")
    ax.set(xlabel="Principal components", ylabel="Cumulative explained variance", ylim=(0, 1))
    ax.grid(alpha=0.3)
    return fig


def comparisons(frame, columns):
    fig, axes = plt.subplots(len(columns), 1, figsize=(max(8, len(frame) * 0.48), 2.5 * len(columns)),
                            sharex=True, layout="constrained")
    for ax, (key, label) in zip(np.atleast_1d(axes), columns):
        ax.bar(np.arange(len(frame)), frame[key].astype(float), color="#356889")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)
    np.atleast_1d(axes)[-1].set_xticks(np.arange(len(frame)), frame["experiment_id"], rotation=60, ha="right")
    return fig


def consistency_plot(frame):
    fig, ax = plt.subplots(figsize=(max(8, len(frame) * 0.6), 5), layout="constrained")
    x = np.arange(len(frame))
    specs = [
        ("majority_macro_multi", "Mean majority fraction (≥2 realizations)"),
        ("pairwise_agreement_macro", "Mean within-parameter pair agreement"),
        ("pairwise_agreement_pooled", "Pooled pair agreement"),
        ("chance_iid_cluster_frequencies", "Chance under pooled cluster frequencies"),
    ]
    for i, (key, label) in enumerate(specs):
        ax.plot(x, frame[key], marker=("o", "s", "D", "x")[i], linestyle="none", label=label)
    ax.set_xticks(x, frame["experiment_id"], rotation=60, ha="right")
    ax.set(ylabel="Agreement or majority fraction", ylim=(-0.03, 1.03))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    return fig


def physical_plot(name, frame):
    groups = list(frame.groupby("cluster"))
    labels = [str(cluster) for cluster, _ in groups]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    axes[0].bar(labels, [group["clog_flag"].mean() for _, group in groups])
    axes[0].set(ylabel="Clogging fraction", ylim=(0, 1))
    for ax, field in zip(axes[1:], ("dissolution", "precipitation")):
        ax.boxplot([group[field].dropna().to_numpy() for _, group in groups])
        ax.set_xticklabels(labels)
        ax.set_ylabel(field.capitalize())
    for ax in axes:
        ax.set_xlabel("Cluster")
    fig.suptitle(name)
    return fig


def geometry_distribution(name, frame):
    table = frame.pivot(index="dyn", columns="cluster", values="fraction").fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bottom = np.zeros(len(table))
    for label in table:
        ax.bar(table.index.astype(str), table[label], bottom=bottom, label=str(label),
               color=plt.get_cmap("tab20")(int(label) % 20))
        bottom += table[label].to_numpy()
    totals = frame.groupby("dyn")["geometry_total"].first().reindex(table.index)
    ax.set_xticks(np.arange(len(table)), [f"{dyn}\n(n={totals[dyn]})" for dyn in table.index])
    ax.set(xlabel="Geometry (dyn)", ylabel="Cluster fraction", title=name, ylim=(0, 1))
    ax.legend(title="Cluster", frameon=False, ncol=min(len(table.columns), 8))
    return fig


def parameter_slices(name, dyn, frame, k):
    cmap = ListedColormap([plt.get_cmap("tab20")(i % 20) for i in range(k)])
    cmap.set_bad("#e6e6e6")
    norm = BoundaryNorm(np.arange(-0.5, k + 0.5), k)
    fig, axes = plt.subplots(1, len(KAPPA2), figsize=(14, 4), sharex=True, sharey=True, layout="constrained")
    for ax, value in zip(axes, KAPPA2):
        table = frame.loc[frame["kappa2"] == value].pivot(index="kappa1", columns="Da", values="cluster")
        values = table.reindex(index=KAPPA1, columns=DA).to_numpy(dtype=float)
        ax.imshow(values, cmap=cmap, norm=norm, interpolation="none", origin="lower", aspect="auto")
        ax.set(xticks=np.arange(len(DA)), yticks=np.arange(len(KAPPA1)), xlabel="Da", title=f"κ₂ = {value:g}")
        ax.set_xticklabels([f"{v:g}" for v in DA], rotation=60)
        ax.set_yticklabels([f"{v:g}" for v in KAPPA1])
    axes[0].set_ylabel("κ₁")
    handles = [Patch(facecolor=cmap(i), label=f"Cluster {i}") for i in range(k)]
    handles.append(Patch(facecolor="#e6e6e6", label="Unavailable"))
    fig.legend(handles=handles, loc="outside lower center", ncol=min(9, len(handles)), frameon=False)
    fig.suptitle(f"{name} · dyn{dyn}")
    return fig


def plot_morphology(ax, row, reference):
    a, e = load_fields(Path(row.mineral_file), reference["grain_ids"])
    p = np.clip(1 - a - e, 0, 1)
    colors = np.clip(np.column_stack((e + p, p, a + p)), 0, 1)
    triangles = reference["triangles"]
    ax.add_collection(PolyCollection(triangles, facecolors=colors, edgecolors="none",
                                     antialiased=False, rasterized=True))
    ax.set_xlim(triangles[:, :, 0].min(), triangles[:, :, 0].max())
    ax.set_ylim(triangles[:, :, 1].min(), triangles[:, :, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Da {row.Da:g}   κ₁ {row.kappa1:g}   κ₂ {row.kappa2:g}   dyn{row.dyn}", fontsize=8)


def gallery_page(title, rows, references, ncols, subtitle=None):
    nrows = ceil(len(rows) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.65, nrows * 2.65 + 0.65),
                             squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows.itertuples()):
        plot_morphology(ax, row, references[row.dyn])
        if subtitle:
            ax.text(0.5, -0.05, f"Cluster {row.cluster} · {getattr(row, subtitle)}",
                    ha="center", va="top", transform=ax.transAxes, fontsize=8)
    fig.suptitle(title, fontsize=13)
    fig.legend(handles=[Patch(facecolor="blue", label="Host mineral"),
                        Patch(facecolor="red", label="Secondary mineral"),
                        Patch(facecolor="white", edgecolor="#aaaaaa", label="Void")],
               loc="outside lower center", ncol=3, frameon=False)
    return fig


def create_figures(root, cfg, explained, metrics, physical, joined, consistency, memberships, assignments, references,
                   *, parameter_plots=True):
    figures = root / "figures"
    package_files = [figures / name for name in (
        "clustering_metrics.png", "physical_outcome_comparison.png", "cross_realization_consistency.png",
    )]
    save_plot(package_files[0], lambda: comparisons(metrics, (
        ("silhouette", "Silhouette"), ("davies_bouldin", "Davies–Bouldin"),
        ("calinski_harabasz", "Calinski–Harabasz"), ("inertia", "Inertia"),
    )))
    save_plot(package_files[1], lambda: comparisons(physical, (
        ("clogging_AMI", "Clogging AMI"), ("dissolution_eta2", "Dissolution η²"),
        ("precipitation_eta2", "Precipitation η²"),
    )))
    save_plot(package_files[2], lambda: consistency_plot(consistency))
    if explained is not None:
        pca_file = figures / "pca_cumulative_variance.png"
        save_plot(pca_file, lambda: pca_plot(explained))
        package_files.append(pca_file)
    options = cfg["gallery"]
    for metric in metrics.itertuples():
        name = metric.experiment_id
        exp = assignments.loc[assignments["experiment_id"] == name].copy()
        directory = figures / name
        physical_file = directory / "physical_distributions.png"
        geometry_file = directory / "geometry_membership.png"
        save_plot(physical_file, lambda: physical_plot(name, joined.loc[joined["experiment_id"] == name]))
        save_plot(geometry_file, lambda: geometry_distribution(
            name, memberships.loc[memberships["experiment_id"] == name]
        ))
        package_files.extend([physical_file, geometry_file])
        if parameter_plots:
            for dyn in cfg["geometries"]:
                save_plot(directory / f"parameter_slices_dyn{dyn}.png", lambda: parameter_slices(
                    name, dyn, exp.loc[exp["dyn"] == dyn], metric.requested_k
                ))
        groups = list(exp.sort_values(["distance_to_center", "case_name"]).groupby("cluster"))
        if options["representative"]:
            closest = pd.concat([group.iloc[:1] for _, group in groups]).assign(selection="closest")
            distant_groups = [group.iloc[-1:] for _, group in groups if len(group) > 1]
            examples = closest
            if options["include_distant"] and distant_groups:
                distant = pd.concat(distant_groups).assign(selection="farthest")
                examples = pd.concat([closest, distant], ignore_index=True)
            examples = examples.sort_values(["cluster", "selection"])
            file = directory / "representative_morphologies.png"
            save_plot(file, lambda: gallery_page(
                f"{name} · distance to fitted cluster center", examples, references,
                min(4, len(examples)), "selection",
            ), options["dpi"])
            package_files.append(file)
        if options["full"]:
            for cluster, group in groups:
                pages = ceil(len(group) / options["page_size"])
                for index in range(pages):
                    start = index * options["page_size"]
                    page = group.iloc[start:start + options["page_size"]]
                    path = root / "galleries" / name / f"cluster_{cluster:02d}" / f"page_{index + 1:03d}.png"
                    save_plot(path, lambda: gallery_page(
                        f"{name} · cluster {cluster} · page {index + 1}/{pages} · center-distance order",
                        page, references, min(4, len(page)),
                    ), options["dpi"])
        logging.info("Validated figures and requested galleries for %s", name)
    return package_files


def package_review(root, files):
    target = root / "presentation_review.zip"
    record_path = root / "presentation_review.json"
    record = checkpoint(record_path)
    stamps = [file_stamp(path) for path in sorted(files)]
    if record.get("inputs") == stamps and matches_stamp(target, record.get("file")):
        return target
    with atomic_path(target) as temp:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for path in sorted(files):
                archive.write(path, arcname=str(path.relative_to(root)))
        with ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise IOError("Presentation package failed ZIP validation")
    write_json(record_path, {"file": file_stamp(target), "inputs": stamps})
    return target
