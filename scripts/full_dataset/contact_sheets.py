"""Compose three native-resolution morphology contact sheets from saved N3 outputs."""

import argparse
import csv
import logging
import math
import re
import shutil
import subprocess
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageColor, ImageDraw, ImageFont

from .common import KEY, atomic_path, configure_logging, lock, read_json, write_json, write_records

SIZE = 288
COLS = 42
GAP = 2
MARGIN = 34
INSET = 14
TOP = 230
BAND_TITLE = 88
BAND_GAP = 12
DPI = 300
LABELS = ("N3_E050_K06", "N3_E050_K07", "N3_E050_K08")
EXPECTED_CASES = 1689
CLUSTER_COLORS = ("#206287", "#855535", "#427567", "#786487",
                  "#787433", "#6e6b79", "#426c9c", "#a46277")


@dataclass
class Panel:
    case: dict
    row: int
    column: int
    rank: int
    x: int
    y: int


@dataclass
class Region:
    label: int
    top: int
    bottom: int
    panels: list[Panel]


@dataclass
class Page:
    experiment: str
    number: int
    width: int
    height: int
    thumbnail_size: int
    caption: str
    regions: list[Region]

    @property
    def cases(self):
        return sum(len(region.panels) for region in self.regions)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def assignment_pages(sources, assignments, thumbnail_size, columns, expected_cases, caption):
    cohort = {row["case_name"]: tuple(float(row[key]) for key in KEY) for row in sources}
    if (len(sources) != len(cohort) or len(cohort) != expected_cases
            or len(set(cohort.values())) != expected_cases):
        raise ValueError(f"The saved population must contain {expected_cases} unique simulation identifiers")
    grouped = defaultdict(list)
    for row in assignments:
        if row["experiment_id"] in LABELS:
            grouped[row["experiment_id"]].append(row)
    pages = []
    width = 2 * (MARGIN + INSET) + columns * thumbnail_size + (columns - 1) * GAP
    for number, name in enumerate(LABELS, start=1):
        assignments = grouped[name]
        ids = [row["case_name"] for row in assignments]
        if len(ids) != expected_cases or set(ids) != set(cohort):
            raise ValueError(f"{name}: duplicate or missing assignments")
        clusters = defaultdict(list)
        for row in assignments:
            if tuple(float(row[k]) for k in KEY) != cohort[row["case_name"]]:
                raise ValueError(f"{name}: parameters disagree on {row['case_name']}")
            distance = float(row["distance_to_center"])
            if not math.isfinite(distance) or distance < 0:
                raise ValueError(f"Invalid centroid distance in {name}")
            clusters[int(row["cluster"])].append(row)
        if set(clusters) != set(range(int(name[-2:]))):
            raise ValueError(f"Cluster IDs differ from the saved experiment configuration: {name}")
        regions = []
        top = TOP
        for label, rows in sorted(clusters.items()):
            panels = []
            ordered = sorted(rows, key=lambda row: (float(row["distance_to_center"]), row["case_name"]))
            for i, case in enumerate(ordered):
                row, col = divmod(i, columns)
                panels.append(Panel(case, row + 1, col + 1, i + 1,
                                    MARGIN + INSET + col * (thumbnail_size + GAP),
                                    top + BAND_TITLE + row * (thumbnail_size + GAP)))
            bottom = panels[-1].y + thumbnail_size + INSET
            regions.append(Region(label, top, bottom, panels))
            top = bottom + BAND_GAP
        page = Page(name, number, width, regions[-1].bottom + MARGIN, thumbnail_size, caption, regions)
        if not 10000 <= max(page.width, page.height) <= 14000:
            raise ValueError(f"{name}: unexpected page dimensions")
        pages.append(page)
    return pages, grouped


def joint_references(root):
    inputs = read_json(root / "inputs.json")
    references = {20: Path(inputs["settings"]["legacy_dyn20"]) / "reference_geometry.npz"}
    for info in inputs["geometry_manifests"]:
        manifest = read_json(Path(info["name"]))
        references[manifest["selection"]["dyn"]] = Path(manifest["reference"]["file"]["name"])
    return references


def image_extents(references, sources, thumbnail_size):
    """Map the original cached equal-aspect thumbnails to a single square in simulation units."""
    if set(references) != {int(row["dyn"]) for row in sources}:
        raise ValueError("The included geometries and thumbnail references differ")
    extents = {}
    for geometry, path in references.items():
        with np.load(path, allow_pickle=False) as reference:
            triangles = reference["triangles"]
        lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
        cx, cy = (lo + hi) / 2
        side = float(max(hi - lo))
        extents[geometry] = (float(cx - side / 2), float(cy + side / 2), side)
    left = min(x for x, _, _ in extents.values())
    right = max(x + side for x, _, side in extents.values())
    top = max(y for _, y, _ in extents.values())
    bottom = min(y - side for _, y, side in extents.values())
    side = max(right - left, top - bottom)
    left -= (side - (right - left)) / 2
    top += (side - (top - bottom)) / 2
    positions = {geometry: ((x - left) / side * thumbnail_size, (top - y) / side * thumbnail_size,
                            span / side * thumbnail_size)
                 for geometry, (x, y, span) in extents.items()}
    return positions, {"min_x": left, "max_y": top, "side": side}


def align_thumbnails(paths, sources, positions, thumbnail_size):
    cache = {}
    for case in sources:
        name = case["case_name"]
        with Image.open(paths[name]) as source:
            if source.format != "JPEG" or source.mode != "RGB" or source.size != (thumbnail_size, thumbnail_size):
                raise ValueError(f"Unexpected native morphology cache format: {paths[name]}")
            x, y, w = positions[int(case["dyn"])]
            factor = thumbnail_size / w
            cache[name] = source.transform(
                (thumbnail_size, thumbnail_size), Image.Transform.AFFINE, (factor, 0, -x * factor, 0, factor, -y * factor),
                resample=Image.Resampling.BICUBIC, fillcolor="white",
            )
    return cache


def page_annotations(page, text, box):
    text(MARGIN, 20, page.experiment.replace("_K", "  |  K = "), 88, True, "#102639")
    text(MARGIN, 122, f"{page.cases:,} simulations  |  {page.caption}", 47, True, "#253953")
    text(MARGIN, 176, "Within each cluster: left to right, then top to bottom, in increasing distance to centroid",
         41, False, "#425469")
    x = page.width - 2650
    text(x, 53, "MINERAL OCCUPANCY", 42, True, "#253953")
    for label, color, offset in (("Host mineral", "#0000ff", 0), ("Secondary mineral", "#ff0000", 730),
                                 ("Void", "#ffffff", 1770)):
        box(x + offset, 112, x + offset + 55, 167, color, "#a7b0bc", 2)
        text(x + offset + 71, 113, label, 44, False, "#253953")
    for region in page.regions:
        x, y = MARGIN, region.top
        box(x, y, page.width - MARGIN, region.bottom, None, "#8496ab", 3)
        box(x + 2, y + 2, page.width - MARGIN - 2, y + BAND_TITLE - 10, "#edf2f7", None, 0)
        box(x + 2, y + 2, x + 22, y + BAND_TITLE - 10, CLUSTER_COLORS[region.label], None, 0)
        text(x + 40, y + 11, f"Cluster {region.label}  |  {len(region.panels)} simulations",
             55, True, "#132939")


def save_png(page, cache, path, fonts):
    with Image.new("RGB", (page.width, page.height), "white") as image:
        draw = ImageDraw.Draw(image)

        def text(x, y, value, size, bold, color):
            draw.text((x, y), value, font=fonts[size, bold], fill=color, anchor="lt")

        def box(x0, y0, x1, y1, fill, stroke, width):
            draw.rectangle((x0, y0, x1, y1), fill=fill, outline=stroke, width=width)

        page_annotations(page, text, box)
        for region in page.regions:
            for panel in region.panels:
                image.paste(cache[panel.case["case_name"]], (panel.x, panel.y))
        with atomic_path(path) as temp:
            image.save(temp, format="PNG", compress_level=3, dpi=(DPI, DPI))
    with Image.open(path) as saved:
        if saved.size != (page.width, page.height) or saved.mode != "RGB":
            raise ValueError(f"Invalid PNG shape: {path}")
        saved.verify()


def pdf_color(color):
    return " ".join(f"{value / 255:.5f}" for value in ImageColor.getrgb(color))


def pdf_stream(page, xobjects, positions):
    scale = 72 / DPI
    draw = []

    def text(x, y, value, size, bold, color):
        safe = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        draw.append(f"BT /F{2 if bold else 1} {size*scale:.3f} Tf {pdf_color(color)} rg "
                    f"1 0 0 1 {x*scale:.4f} {(page.height-y-0.82*size)*scale:.4f} Tm ({safe}) Tj ET")

    def box(x0, y0, x1, y1, fill, stroke, width):
        if fill:
            draw.append(f"{pdf_color(fill)} rg")
        if stroke:
            draw.append(f"{pdf_color(stroke)} RG {width*scale:.3f} w")
        op = "B" if stroke and fill else ("S" if stroke else "f")
        draw.append(f"{x0*scale:.4f} {(page.height-y1)*scale:.4f} "
                    f"{(x1-x0)*scale:.4f} {(y1-y0)*scale:.4f} re {op}")

    box(0, 0, page.width, page.height, "#ffffff", None, 0)
    page_annotations(page, text, box)
    placed = []
    for region in page.regions:
        for panel in region.panels:
            x, y, side = positions[int(panel.case["dyn"])]
            token = xobjects[panel.case["case_name"]]
            draw.append(f"q {side*scale:.4f} 0 0 {side*scale:.4f} {(panel.x+x)*scale:.4f} "
                        f"{(page.height-panel.y-y-side)*scale:.4f} cm /M{token} Do Q")
            placed.append(token)
    if len(placed) != page.cases or len(set(placed)) != page.cases:
        raise ValueError("PDF placement differs from the case grid")
    return zlib.compress(("\n".join(draw) + "\n").encode("ascii"), level=4)


def save_pdf(pages, paths, positions, output):
    """Write native JPEG image objects once, with shared resources for all three PDF pages."""
    page_ids = [6 + 2 * i for i in range(len(pages))]
    first_image = 6 + 2 * len(pages)
    size = pages[0].thumbnail_size
    xobjects = {name: first_image + i for i, name in enumerate(sorted(paths))}
    with atomic_path(output) as temp, temp.open("wb") as handle:
        offsets = [0]
        handle.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

        def obj(index, body, data=None):
            if index != len(offsets):
                raise RuntimeError("Nonsequential PDF object numbers")
            offsets.append(handle.tell())
            handle.write(f"{index} 0 obj\n{body}\n".encode("ascii"))
            if data is not None:
                handle.write(b"stream\n")
                handle.write(data)
                handle.write(b"\nendstream\n")
            handle.write(b"endobj\n")

        obj(1, "<< /Type /Catalog /Pages 2 0 R >>")
        children = " ".join(f"{i} 0 R" for i in page_ids)
        obj(2, f"<< /Type /Pages /Count {len(pages)} /Kids [{children}] >>")
        obj(3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        obj(4, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        images = " ".join(f"/M{i} {i} 0 R" for i in xobjects.values())
        obj(5, f"<< /Font << /F1 3 0 R /F2 4 0 R >> /XObject << {images} >> >>")
        for page, index in zip(pages, page_ids):
            content = pdf_stream(page, xobjects, positions)
            w, h = page.width * 72 / DPI, page.height * 72 / DPI
            obj(index, f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.4f} {h:.4f}] "
                       f"/Resources 5 0 R /Contents {index+1} 0 R >>")
            obj(index + 1, f"<< /Length {len(content)} /Filter /FlateDecode >>", content)
        for name, index in xobjects.items():
            data = paths[name].read_bytes()
            obj(index, f"<< /Type /XObject /Subtype /Image /Width {size} /Height {size} "
                       f"/BitsPerComponent 8 /ColorSpace /DeviceRGB /Filter /DCTDecode /Length {len(data)} >>", data)
        start = handle.tell()
        handle.write(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
        handle.write("".join(f"{offset:010d} 00000 n \n" for offset in offsets[1:]).encode("ascii"))
        handle.write(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode("ascii"))


def save_mapping(pages, assignments, path):
    rows = []
    for page in pages:
        for region in page.regions:
            for panel in region.panels:
                rows.append({
                    "page": page.number, "experiment_id": page.experiment, "cluster": region.label,
                    "cluster_row": panel.row, "cluster_column": panel.column, "distance_order": panel.rank,
                    **{key: panel.case[key] for key in ("case_name", *KEY, "distance_to_center")},
                    "x_px": panel.x, "y_px": panel.y, "thumbnail_size_px": page.thumbnail_size,
                })
    write_records(path, rows)
    saved = read_rows(path)
    for page in pages:
        desired = {row["case_name"]: row for row in assignments[page.experiment]}
        mapped = [row for row in saved if row["page"] == str(page.number)]
        by_case = {row["case_name"]: row for row in mapped}
        if len(mapped) != page.cases or len(by_case) != page.cases or by_case.keys() != desired.keys():
            raise ValueError(f"CSV does not enumerate the exact page population for {page.experiment}")
        for case, row in by_case.items():
            if any(row[key] != desired[case][key] for key in (*KEY, "cluster", "distance_to_center")):
                raise ValueError(f"CSV does not match the persisted assignment for {case}")
        locations = {(row["cluster"], row["cluster_row"], row["cluster_column"]) for row in mapped}
        if len(locations) != page.cases:
            raise ValueError(f"Duplicate physical placement for {page.experiment}")
        for region in page.regions:
            data = [row for row in mapped if row["cluster"] == str(region.label)]
            if len(data) != len(region.panels):
                raise ValueError(f"Incorrect member count for {page.experiment}, cluster {region.label}")
            for i, (row, panel) in enumerate(zip(data, region.panels), start=1):
                if (int(row["distance_order"]) != i or int(row["cluster_row"]) != panel.row
                        or int(row["cluster_column"]) != panel.column or row["case_name"] != panel.case["case_name"]):
                    raise ValueError("CSV ordering does not match raster ordering")
            scores = [float(row["distance_to_center"]) for row in data]
            if any(a > b for a, b in zip(scores, scores[1:])):
                raise ValueError("CSV is not sorted by increasing centroid distance")
    if len(saved) != sum(page.cases for page in pages):
        raise ValueError("Unexpected extra CSV rows")


def build_bundle(out, sources, rows, paths, references, *, expected_cases, thumbnail_size, columns, caption,
                 prefix="N3_E050", new_morphologies=0, supplemental_files=()):
    start = perf_counter()
    with lock(out / ".lock"):
        pages, assignments = assignment_pages(sources, rows, thumbnail_size, columns, expected_cases, caption)
        if set(paths) != {row["case_name"] for row in sources}:
            raise ValueError("Thumbnail paths do not match the included cases")
        positions, domain = image_extents(references, sources, thumbnail_size)
        mapping = out / f"{prefix}_thumbnail_mapping.csv"
        save_mapping(pages, assignments, mapping)
        files = [mapping, *supplemental_files]
        font_dir = Path(get_data_path()) / "fonts" / "ttf"
        fonts = {(size, bold): ImageFont.truetype(str(font_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)
                 for size, bold in ((88, True), (47, True), (41, False), (42, True), (44, False), (55, True))}
        cache = align_thumbnails(paths, sources, positions, thumbnail_size)
        logging.info("Loaded %d cached morphologies once; common spatial side %.6g", len(cache), domain["side"])
        Image.MAX_IMAGE_PIXELS = 190_000_000
        for page in pages:
            path = out / f"{page.experiment.replace('N3_E050', prefix, 1)}.png"
            save_png(page, cache, path, fonts)
            logging.info("Saved %s at %d × %d, %d bytes", path.name, page.width, page.height, path.stat().st_size)
            files.append(path)
        del cache
        pdf = out / f"{prefix}_contact_sheets.pdf"
        save_pdf(pages, paths, positions, pdf)
        gs = shutil.which("gs")
        if gs is None:
            raise RuntimeError("Ghostscript is required to independently validate the finished PDF")
        result = subprocess.run([gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=nullpage", str(pdf)],
                                capture_output=True, text=True, check=True, timeout=180)
        if re.findall(r"^Page (\d+)$", result.stdout, flags=re.MULTILINE) != ["1", "2", "3"]:
            raise ValueError(f"Ghostscript could not verify three pages: {result.stdout}")
        files.append(pdf)
        bundle = out / f"{prefix}_contact_sheets.zip"
        with atomic_path(bundle) as temp:
            with ZipFile(temp, "w", allowZip64=True) as archive:
                for path in files:
                    archive.write(path, arcname=path.name,
                                  compress_type=ZIP_DEFLATED if path.suffix == ".csv" else ZIP_STORED)
            with ZipFile(temp) as archive:
                if archive.testzip() is not None or set(archive.namelist()) != {path.name for path in files}:
                    raise ValueError("ZIP verification failed")
        report = {
            "status": "complete", "seconds": perf_counter() - start,
            "existing_morphologies_reused": len(sources) - new_morphologies,
            "new_morphologies_rendered": new_morphologies,
            "source_thumbnail_dimensions": [thumbnail_size, thumbnail_size], "print_dpi": DPI, "spatial_window": domain,
            "pages": [{"experiment": page.experiment, "pixels": [page.width, page.height],
                       "cases": sum(len(region.panels) for region in page.regions),
                       "cluster_counts": {region.label: len(region.panels) for region in page.regions}}
                      for page in pages],
            "mapping_rows": sum(page.cases for page in pages), "verified_pdf_pages": len(pages),
            "bytes": {path.name: path.stat().st_size for path in files + [bundle]},
        }
        write_json(out / "validation.json", report)
        logging.info("Verified three %d-case pages, %d CSV rows, PNGs, PDF and ZIP in %.2fs",
                     expected_cases, report["mapping_rows"], report["seconds"])


def build(root):
    sources = read_rows(root / "tables" / "included_simulations.csv")
    rows = read_rows(root / "tables" / "assignments.csv")
    paths = {row["case_name"]: root / "morphology_thumbnails" / f"{row['case_name']}.jpg" for row in sources}
    build_bundle(root / "contact_sheets_N3_E050", sources, rows, paths, joint_references(root),
                 expected_cases=EXPECTED_CASES, thumbnail_size=SIZE, columns=COLS,
                 caption="Cluster IDs match saved assignments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()
    configure_logging()
    build(args.input.resolve())


if __name__ == "__main__":
    main()
