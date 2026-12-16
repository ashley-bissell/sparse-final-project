"""Presentation figures from one real dyn20 case and saved numerical results."""

import csv

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LogNorm
from scipy import sparse

from scripts.full_dataset.preprocess import extract_case, terminal_snapshots
from scripts.full_dataset.spectral_features import weights

RAW_CASE = "Da-0.01-d0-0.1-gamma-1.05-kappa-1-cut_factor-0-dyn-20"
ZOOM = (95.5, 104.5, 95.5, 104.5)

FIGURES = {
    "01_initial_geometry.png": "Actual initial pore nodes with raw inlet and outlet node types and the shared zoom extent.",
    "02_triangle_mesh.png": "The selected subsection of the original dyn20 triangular grains.",
    "03_grain_adjacency.png": "The same triangles with grain centroids and shared-pore grain adjacency edges.",
    "04_laplacian_sparsity.png": "Nonzero pattern of the saved sparse unweighted grain Laplacian in feature order.",
    "05_weighted_graphs.png": "MS, VS, AS and AV on the same real final state and local grain graph.",
    "06_adaptive_polar_grid.png": "Actual candidate centers, two equal-size zooms and angular sector counts by radius.",
    "07_eigenpair_validation.png": "Worst saved E100 eigenpair diagnostics by weight family and formulation.",
    "08_representative_morphologies.png": "Three original dyn20 cases illustrating median host, high secondary and low host occupancy.",
}


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def save(fig, out, name):
    fig.savefig(out / name, dpi=145, facecolor="white")
    plt.close(fig)


def case_inventory(data, name):
    from zipfile import ZipFile

    with (data / "case_manifest.csv").open(newline="") as handle:
        row = next(record for record in csv.DictReader(handle) if record["case_name"] == name)
    raw = {}
    with ZipFile(row["archive"]) as archive:
        for filename in ("net.out", "net_g.out"):
            member = f"{row['case_path']}/{filename}"
            info = archive.getinfo(member)
            raw[filename] = {"member": member, "crc": info.CRC, "bytes": info.file_size}
    return row | {"files": raw}


def raw_nodes(rows):
    fields = [row.split(b"(", 1)[0].split() for row in rows]
    ids = np.asarray([int(row[0]) for row in fields])
    xy = np.asarray([(float(row[1]), float(row[2])) for row in fields])
    kinds = np.asarray([int(row[4]) for row in fields])
    return ids, xy, kinds


def write_excerpts(out, raw, raw_dir):
    nodes, _ = terminal_snapshots(raw_dir / "net.out")
    grains, grains_final = terminal_snapshots(raw_dir / "net_g.out")
    ids, xy, kinds = raw_nodes(nodes[2])
    inlet = np.flatnonzero(kinds == 1)
    outlet = np.flatnonzero(kinds == -1)
    known = {int(row.split()[0]): row.decode() for row in grains_final[2]}
    with (out / "net.out.excerpt.txt").open("w", encoding="utf-8") as text:
        print(f"Source {raw['archive']}\nMember {raw['files']['net.out']['member']}", file=text)
        print(f"Initial step {nodes[0]}. {len(ids):,} nodes, {len(inlet)} inlet, {len(outlet):,} outlets.\n"
              "Fields: node ID, x y z, node type, neighbor count, (neighbor ID, pore ID) pairs.\n"
              "Type +1 is inlet, −1 outlet, and 0 interior. Original records are shown with leading spaces trimmed.\n", file=text)
        for label, indices in (("Inlet", inlet[:1]), ("Outlet examples", outlet[:3]),
                               ("Interior examples", np.flatnonzero(kinds == 0)[:3])):
            print(label, file=text)
            for index in indices:
                print(nodes[2][index].decode(), file=text)
            print(file=text)
    with (out / "net_g.out.excerpt.txt").open("w", encoding="utf-8") as text:
        print(f"Source {raw['archive']}\nMember {raw['files']['net_g.out']['member']}", file=text)
        print("Fields: grain ID, host volume Va, secondary volume Ve, unused field here, node count, pore count,\n"
              "triangle node IDs, and pore IDs concatenated without delimiters. Pores are reconstructed from\n"
              "the three node pairs in net.out. Below are the same grain IDs at the initial and final steps.\n", file=text)
        for row in grains[2][:4]:
            print(f"Step {grains[0]}: {row.decode()}\nStep {grains_final[0]}: {known[int(row.split()[0])]}\n", file=text)
    return xy, kinds


def panel(ax, bounds=ZOOM):
    ax.set(xlim=bounds[:2], ylim=bounds[2:], aspect="equal", xlabel="Simulation x", ylabel="Simulation y")


def geometry_figures(out, geo, nodes, types, edge_i, edge_j, a, e):
    from matplotlib.patches import Rectangle

    triangles, centroids = geo["triangles"], geo["centroids"]
    x0, x1, y0, y1 = ZOOM
    local = ((triangles[:, :, 0].max(axis=1) >= x0) & (triangles[:, :, 0].min(axis=1) <= x1)
             & (triangles[:, :, 1].max(axis=1) >= y0) & (triangles[:, :, 1].min(axis=1) <= y1))
    local_edges = local[edge_i] & local[edge_j]
    i, j = edge_i[local_edges], edge_j[local_edges]
    segments = np.stack((centroids[i], centroids[j]), axis=1)
    fig, ax = plt.subplots(figsize=(6.7, 6.0), layout="constrained")
    interior = types == 0
    ax.scatter(*nodes[interior].T, s=0.32, color="#637487", alpha=0.55, label=f"Interior ({interior.sum():,})")
    for kind, color, label in [(-1, "#994701", "Outlet"), (1, "#117761", "Inlet")]:
        group = nodes[types == kind]
        ax.scatter(*group.T, s=10 if kind == -1 else 85, color=color, marker="o" if kind == -1 else "*",
                   label=f"{label} ({len(group):,})")
    inlet = nodes[types == 1][0]
    ax.annotate(f"Inlet ({inlet[0]:.3f}, {inlet[1]:.3f})", xy=inlet, xytext=(122, 74),
                arrowprops={"arrowstyle": "-", "color": "#117761"}, color="#117761")
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#222222", ls="--", lw=1.0))
    panel(ax, (0, 200, 0, 200))
    ax.set_title("Dyn20 initial pore-network geometry")
    ax.legend(loc="upper right", fontsize=8, frameon=True, markerscale=1.0)
    save(fig, out, "01_initial_geometry.png")

    for show_graph, name in ((False, "02_triangle_mesh.png"), (True, "03_grain_adjacency.png")):
        fig, ax = plt.subplots(figsize=(6.3, 6), layout="constrained")
        ax.add_collection(PolyCollection(triangles[local], facecolors="#f2f5f6",
                                         edgecolors="#9ba8ad" if show_graph else "#4c6174", linewidths=0.55))
        if show_graph:
            ax.add_collection(LineCollection(segments, colors="#315482", linewidths=1.1))
            ax.scatter(*centroids[local].T, s=9, color="#a73539", zorder=4, label="Grain centroids")
            ax.plot([], [], color="#315482", label="Shared-pore adjacency")
            ax.legend(loc="upper right", fontsize=8)
        panel(ax)
        ax.set_title("Grain adjacency and centroids" if show_graph else "Original triangular grain mesh")
        save(fig, out, name)

    names = ("MS · mineral-balance similarity", "VS · void-fraction similarity",
             "AS · absolute secondary mineral", "AV · absolute void fraction")
    norm = LogNorm(vmin=1e-4, vmax=1)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.3), sharex=True, sharey=True, layout="constrained")
    for ax, name, values in zip(axes.flat, names, weights(a, e, i, j).values()):
        ax.add_collection(PolyCollection(triangles[local], facecolors="#f4f4f4",
                                         edgecolors="#c8cdd0", linewidths=0.35))
        lines = LineCollection(segments, array=values, cmap="viridis", norm=norm, linewidths=1.7)
        ax.add_collection(lines)
        panel(ax)
        ax.set_title(name)
    fig.colorbar(lines, ax=axes, label="Regularized edge weight (log scale)", shrink=0.84)
    fig.suptitle("Four weights on the same dyn20 final morphology\nDa 0.01 · κ₁ 1 · κ₂ 0")
    save(fig, out, "05_weighted_graphs.png")


def sparsity_plot(data, out):
    lap = sparse.load_npz(data / "laplacian_unweighted.npz")
    nz = lap.tocoo()
    fig, ax = plt.subplots(figsize=(6.6, 5.9), layout="constrained")
    ax.scatter(nz.col, nz.row, s=0.1, color="#173c64", marker=".", linewidths=0, alpha=0.56)
    ax.set(xlim=(0, lap.shape[0]), ylim=(lap.shape[0], 0), aspect="equal",
           xlabel="Column (sorted grain index)", ylabel="Row (sorted grain index)",
           title=f"Dyn20 unweighted Laplacian\n{lap.shape[0]:,} × {lap.shape[1]:,} · {lap.nnz:,} nonzeros")
    save(fig, out, "04_laplacian_sparsity.png")


def polar_plot(data, out):
    raster = read_npz(data / "polar_features/polar_mapping.npz")
    x, y, valid = (raster[key] for key in ("sample_x", "sample_y", "valid_mask"))
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8), layout="constrained")
    boxes = [((0, 200, 0, 200), "Disk · every 80th candidate", 80),
             ((99, 101, 99, 101), "2 × 2 zoom at disk center", 1),
             ((194, 196, 99, 101), "2 × 2 zoom near mesh boundary", 1)]
    for ax, (bounds, title, stride) in zip(axes.flat, boxes):
        keep = ((x >= bounds[0]) & (x <= bounds[1]) & (y >= bounds[2]) & (y <= bounds[3]))
        indices = np.flatnonzero(keep)[::stride]
        points = valid[indices]
        ax.scatter(x[indices[~points]], y[indices[~points]], s=2 if stride > 1 else 10,
                   color="#b2b8be", label="Outside mesh")
        ax.scatter(x[indices[points]], y[indices[points]], s=2 if stride > 1 else 10,
                   color="#286685", label="Inside mesh")
        panel(ax, bounds)
        ax.set_title(title)
    axes[0, 0].legend(fontsize=8)
    counts = raster["angular_counts"]
    radius = float(raster["radius"])
    radii = (np.arange(len(counts)) + 0.5) * radius / len(counts)
    pd.DataFrame({"ring_id": np.arange(len(counts)), "midpoint_radius": radii,
                  "n_angular_sectors": counts}).to_csv(out / "polar_grid_ring_summary.csv", index=False)
    axes[1, 1].plot(radii, counts, color="#286685")
    axes[1, 1].set(xlabel="Ring midpoint radius", ylabel="Angular sectors per ring", title="Sectors increase with radius")
    axes[1, 1].grid(alpha=0.25)
    fig.suptitle("Adaptive polar rasterization of dyn20\nMore cells per outer ring maintain roughly equal spatial spacing")
    save(fig, out, "06_adaptive_polar_grid.png")


def eigenpair_validation(data, out):
    paths = {"S3 unnormalized": "spectral_features_100", "N3 normalized": "spectral_features_normalized_100"}
    keys = ["max_residual", "orthogonality_error", "relative_residual", "null_misalignment"]
    long_names = ["Mineral balance similarity", "Void fraction similarity",
                  "Absolute secondary mineral", "Absolute void fraction"]
    specs = [
        ("Maximum eigenpair residual", 1e-8), ("Orthogonality error", 1e-8),
        ("Residual ÷ smallest nontrivial eigenvalue", 1e-3), ("Null-vector misalignment |1 − alignment|", 1e-5),
    ]
    rows = []
    for mode, directory in paths.items():
        frame = pd.read_csv(data / directory / "spectra.csv")
        frame["relative_residual"] = frame["max_residual"] / frame["eig_02"]
        frame["null_misalignment"] = (1 - frame["null_alignment"]).abs()
        for label, code in zip(long_names, ("MS", "VS", "AS", "AV")):
            group = frame.loc[frame["representation"] == label]
            rows.append({"formulation": mode, "representation": code, "n_spectra": len(group),
                         "max_abs_trivial": group["eig_01"].abs().max(),
                         "min_nontrivial": group["eig_02"].min(),
                         "max_retained_eigenvalue": group["eig_101"].max(),
                         **{key: group[key].max() for key in keys}})
    table = pd.DataFrame(rows)
    table.to_csv(out / "eigenpair_validation_summary.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6), layout="constrained")
    for ax, key, (title, threshold) in zip(axes.flat, keys, specs):
        x = np.arange(4)
        for offset, color, (mode, group) in zip((-0.12, 0.12), ("#23678b", "#b54b3d"),
                                                table.groupby("formulation", sort=False)):
            ax.scatter(x + offset, group[key], label=mode, color=color, s=30, zorder=4)
        ax.axhline(threshold, color="#555555", lw=1, ls="--", label="Acceptance threshold")
        ax.set(yscale="log", xticks=x, xticklabels=["MS", "VS", "AS", "AV"], title=title)
        ax.grid(axis="y", alpha=0.23)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Numerical validation of stored dyn20 E100 spectra\n189 cases per weight and Laplacian formulation")
    save(fig, out, "07_eigenpair_validation.png")


def morphologies(data, out, geo):
    summary = pd.read_csv(data / "processing_summary.csv").query("status == 'success'")
    typical = (summary["mean_host"] - summary["mean_host"].median()).abs().idxmin()
    cases = [
        ("Median host occupancy", summary.loc[typical]),
        ("Highest mean secondary occupancy", summary.loc[summary["mean_secondary"].idxmax()]),
        ("Lowest mean host occupancy", summary.loc[summary["mean_host"].idxmin()]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.0), layout="constrained")
    from matplotlib.patches import Patch

    for ax, (label, row) in zip(axes, cases):
        with np.load(data / f"{row.case_name}.npz") as minerals:
            assert np.array_equal(minerals["grain_ids"], geo["grain_ids"])
            a, e = minerals["occ_a_final"], minerals["occ_e_final"]
        p = np.clip(1 - a - e, 0, 1)
        rgb = np.clip(np.column_stack([e + p, p, a + p]), 0, 1)
        ax.add_collection(PolyCollection(geo["triangles"], facecolors=rgb, edgecolors="none",
                                         antialiased=False, rasterized=True))
        ax.set(xlim=(0, 200), ylim=(0, 200), aspect="equal")
        ax.axis("off")
        ax.set_title(f"{label}\nDa {row.Da:g} · κ₁ {row.kappa1:g} · κ₂ {row.kappa2:g} · dyn20", fontsize=9)
    fig.legend(handles=[Patch(facecolor="blue", label="Host mineral"),
                        Patch(facecolor="red", label="Secondary mineral"),
                        Patch(facecolor="white", edgecolor="#999999", label="Void")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Representative original dyn20 morphologies")
    save(fig, out, "08_representative_morphologies.png")


def build_figures(data, out, raw_dir):
    out.mkdir(parents=True, exist_ok=True)
    geo = read_npz(data / "reference_geometry.npz")
    triangles = geo["triangles"][np.argsort(geo["triangle_grain_ids"])]
    geo["triangles"], geo["centroids"] = triangles, triangles.mean(axis=1)
    graph = sparse.triu(sparse.load_npz(data / "adjacency.npz"), k=1, format="coo")
    minerals = read_npz(data / f"{RAW_CASE}.npz")
    assert np.array_equal(minerals["grain_ids"], geo["grain_ids"])
    raw = case_inventory(data, RAW_CASE)
    extract_case(raw, raw_dir)
    xy, kinds = write_excerpts(out, raw, raw_dir)
    geometry_figures(out, geo, xy, kinds, graph.row, graph.col,
                     minerals["occ_a_final"], minerals["occ_e_final"])
    sparsity_plot(data, out)
    polar_plot(data, out)
    eigenpair_validation(data, out)
    morphologies(data, out, geo)
