"""Render full galleries from saved joint spectral assignments and original triangle fields."""

import argparse
import logging
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

from .common import KEY, atomic_path, configure_logging, lock, read_json, write_frame, write_json
from .preprocess import load_fields
from .run_geometry import read_npz

THUMB = 288
PAGE_SIZE = 16
COLS = 4


def image_is_valid(path, *, size=None):
    try:
        with Image.open(path) as image:
            if size is not None and image.size != size:
                return False
            image.verify()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


class ThumbnailRenderer:
    def __init__(self, reference, size=THUMB):
        self.ids = reference["grain_ids"]
        triangles = reference["triangles"]
        if "triangle_grain_ids" in reference:
            ids = reference["triangle_grain_ids"]
            order = np.argsort(ids)
            if not np.array_equal(ids[order], self.ids):
                raise ValueError("Invalid original triangle-to-grain ordering")
            triangles = triangles[order]
        dpi = THUMB // 3
        figure = Figure(figsize=(size / dpi, size / dpi), dpi=dpi, facecolor="white")
        self.canvas = FigureCanvasAgg(figure)
        axis = figure.add_axes([0, 0, 1, 1])
        axis.set(xlim=(triangles[:, :, 0].min(), triangles[:, :, 0].max()),
                 ylim=(triangles[:, :, 1].min(), triangles[:, :, 1].max()), aspect="equal")
        axis.set_axis_off()
        self.grains = PolyCollection(triangles, edgecolors="none", antialiased=False)
        axis.add_collection(self.grains)

    def save(self, case_file, output):
        a, e = load_fields(Path(case_file), self.ids)
        p = np.clip(1 - a - e, 0, 1)
        self.grains.set_facecolors(np.clip(np.column_stack((e + p, p, a + p)), 0, 1))
        self.canvas.draw()
        image = Image.fromarray(np.asarray(self.canvas.buffer_rgba())).convert("RGB")
        with atomic_path(output) as temp:
            image.save(temp, format="JPEG", quality=91, subsampling=0)


def thumbnail_paths(root, cases, references):
    directory = root / "morphology_thumbnails"
    for dyn, group in cases.groupby("dyn"):
        renderer = None
        for row in group.itertuples():
            output = directory / f"{row.case_name}.jpg"
            if image_is_valid(output, size=(THUMB, THUMB)):
                continue
            if renderer is None:
                renderer = ThumbnailRenderer(read_npz(references[dyn]))
            renderer.save(row.mineral_file, output)
        logging.info("Prepared %d original-triangle gallery previews for dyn%s", len(group), dyn)
    return directory


def text_at(draw, xy, text, font, fill="#172337"):
    draw.text(xy, text, font=font, fill=fill, anchor="mm")


def page_image(title, rows, thumbnails, output, font_dir):
    rows_high = ceil(len(rows) / COLS)
    col_size, row_size = THUMB + 14, THUMB + 30
    width = COLS * col_size + 24
    top, bottom = 52, 37
    height = top + rows_high * row_size + bottom
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 14)
    header = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 19)
    text_at(draw, (width // 2, 24), title, header)
    for index, row in enumerate(rows.itertuples()):
        r, c = divmod(index, COLS)
        x = 12 + c * col_size + 7
        y = top + r * row_size + 20
        with Image.open(thumbnails / f"{row.case_name}.jpg") as tile:
            image.paste(tile, (x, y))
        label = f"Da {row.Da:g}  ·  κ₁ {row.kappa1:g}  ·  κ₂ {row.kappa2:g}  ·  dyn{row.dyn}"
        text_at(draw, (x + THUMB // 2, y - 9), label, font)
    for index, (label, color) in enumerate((("Host mineral", "blue"), ("Secondary mineral", "red"), ("Void", "white"))):
        x = width // 2 - 200 + index * 145
        y = height - 20
        draw.rectangle((x, y - 5, x + 10, y + 5), fill=color, outline="#a3aebc")
        draw.text((x + 16, y), label, font=font, fill="#172337", anchor="lm")
    with atomic_path(output) as temp:
        image.save(temp, format="JPEG", quality=92, subsampling=0)


def render(root, stop_file):
    from matplotlib import get_data_path

    started = perf_counter()
    with lock(root / ".full_galleries.lock"):
        out = root / "full_galleries"
        summary = read_json(root / "manifest.json")
        if summary["status"] != "compact_complete":
            raise ValueError("The compact review must be complete before full gallery rendering")
        inputs = read_json(root / "inputs.json")
        if inputs["identity"] != summary["input_identity"]:
            raise ValueError("Input signature mismatch")
        refs = {20: Path(inputs["settings"]["legacy_dyn20"]) / "reference_geometry.npz"}
        for stamp in inputs["geometry_manifests"]:
            manifest = read_json(Path(stamp["name"]))
            refs[manifest["selection"]["dyn"]] = Path(manifest["reference"]["file"]["name"])
        cases = pd.read_csv(root / "tables" / "included_simulations.csv")
        assignments = pd.read_csv(root / "tables" / "assignments.csv")
        if len(cases) != summary["n_cases"] or len(assignments) != 6 * len(cases):
            raise ValueError("Incomplete gallery population")
        thumbnails = thumbnail_paths(root, cases, refs)
        font_dir = Path(get_data_path()) / "fonts/ttf"
        index_rows = []
        pages_saved = 0
        for exp, experiment in assignments.groupby("experiment_id", sort=True):
            for label, members in experiment.groupby("cluster", sort=True):
                members = members.sort_values(["distance_to_center", "case_name"])
                total = ceil(len(members) / PAGE_SIZE)
                directory = out / exp / f"cluster_{label:02d}"
                for i in range(total):
                    if stop_file and stop_file.exists():
                        logging.warning("Gallery pause requested after %d verified pages", pages_saved)
                        return
                    page = members.iloc[i * PAGE_SIZE:(i + 1) * PAGE_SIZE]
                    path = directory / f"page_{i + 1:03d}.jpg"
                    if not image_is_valid(path):
                        title = f"{exp} · cluster {label} · page {i + 1}/{total} · ordered by distance to center"
                        page_image(title, page, thumbnails, path, font_dir)
                    pages_saved += 1
                    for position, row in enumerate(page.to_dict("records"), start=1):
                        index_rows.append({k: row[k] for k in (*KEY, "case_name", "experiment_id", "cluster")}
                                          | {"page": path.relative_to(root).as_posix(), "position": position})
            logging.info("Completed full galleries for %s", exp)
        write_frame(out / "gallery_index.csv", pd.DataFrame(index_rows))
        write_json(out / "manifest.json", {"status": "complete", "pages": pages_saved,
                                          "panels": len(index_rows), "seconds": perf_counter() - started})
        logging.info("Saved %d full-gallery pages and %d panels", pages_saved, len(index_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    configure_logging()
    render(args.output.resolve(), args.stop_file)


if __name__ == "__main__":
    main()
