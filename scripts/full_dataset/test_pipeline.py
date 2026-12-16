"""Small synthetic integration case for the actual two-stage entry points."""

import csv
import json
import os
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .common import KEY, POLAR, case_name, expected_parameters, load_config, read_json
from .run_combined import run_combined
from .run_geometry import geometry_locations, run_geometry


def mesh(shift):
    coordinates = [(98 + x + shift, 98 + y) for y in range(5) for x in range(5)]
    triangles = []
    for y in range(4):
        for x in range(4):
            top = 5 * y + x
            triangles.extend([(top, top + 1, top + 5), (top + 1, top + 6, top + 5)])
    pairs = sorted({tuple(sorted(pair)) for triangle in triangles for pair in combinations(triangle, 2)})
    pores = {pair: i for i, pair in enumerate(pairs, start=1)}
    neighbors = [[] for _ in coordinates]
    for (i, j), pore in pores.items():
        neighbors[i].append((j, pore))
        neighbors[j].append((i, pore))
    node_rows = []
    for i, ((x, y), links) in enumerate(zip(coordinates, neighbors)):
        pairs_text = " ".join(f"({j},{pore})" for j, pore in links)
        node_rows.append(f"{i} {x} {y} 0 {int(i == 12)} {len(links)} {pairs_text}\n")
    header = f"NN = {len(coordinates)}\nNP = {len(pores)}\nNG = {len(triangles)}\nNx = 200\nNy = 200\nNi = 1\n"
    return triangles, pores, header, "".join(node_rows)


def synthetic_case(index, shift, missing_last=False):
    triangles, pores, header, nodes = mesh(shift)
    initial, final = [], []
    for i, tri in enumerate(triangles):
        pore_ids = "".join(str(pores[tuple(sorted(pair))]) for pair in combinations(tri, 2))
        tail = f"0 3 3 ({' '.join(map(str, tri))}) ({pore_ids})\n"
        initial.append(f"{i} {0.6 if i == 0 else 0.4} 0 {tail}")
        a = (0.07 * index + 0.13 * i) % 0.6
        e = (0.16 * index + 0.08 * i + shift) % 0.3
        final.append(f"{i} {a:.7f} {e:.7f} {tail}")
    first = f"#0. step of evolution: T_tot = 0\n{header}"
    last = f"#12. step of evolution: T_tot = 1\n{header}"
    grain_data = first + "".join(initial)
    if not missing_last:
        grain_data += last + "".join(final)
    return first + nodes + last + nodes, grain_data


class EndToEndTest(unittest.TestCase):
    def test_shared_population_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(POLAR, radius=3.0, n_radial=18):
            root = Path(folder)
            raw = root / "raw"
            raw.mkdir()
            outcomes = root / "outcomes.csv"
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "raw_dir": str(raw), "legacy_dyn20": None, "outcomes": str(outcomes),
                "output_dir": str(root / "results"), "scratch_dir": str(root / "work"),
                "geometries": [12, 13], "simulation_limit": 12, "workers": 2, "combined_threads": 1,
                "eigenvalues": [20], "laplacians": ["unnormalized", "normalized"],
                "baselines": ["B1", "B2"], "cluster_counts": [6],
                "gallery": {"page_size": 3, "dpi": 50},
            }))
            cfg = load_config(config_path)
            with ZipFile(raw / "Da_0.01_10realizations.zip", "w") as archive, outcomes.open("w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow([*KEY, "clog_flag", "dissolution", "precipitation"])
                for dyn, shift in ((12, 0.0), (13, 0.19)):
                    for i, params in zip(range(12), expected_parameters()):
                        prefix = "Da_0.01_10realizations/" + case_name(*params, dyn)
                        nodes, grains = synthetic_case(i, shift, missing_last=(dyn == 12 and i == 3))
                        archive.writestr(prefix + "/net.out", nodes)
                        archive.writestr(prefix + "/net_g.out", grains)
                        writer.writerow([*params, dyn, (i + dyn) % 2, 0.1 * i + shift, i ** 2 / 120])
            with patch.dict(os.environ, {"MPLCONFIGDIR": folder}):
                for dyn in cfg["geometries"]:
                    run_geometry(cfg, dyn)
                _, manifest_path, _, _, _ = geometry_locations(cfg, 12)
                manifest = read_json(manifest_path)
                self.assertEqual(manifest["included_count"], 11)
                self.assertEqual(manifest["reference"]["n_grains"], 32)
                self.assertEqual(manifest["cases"][3]["reason"], "missing_timesteps")
                self.assertEqual(manifest["cases"][12]["reason"], "missing_files")
                self.assertEqual(manifest["cases"][30]["reason"], "missing_archive")
                first = manifest["cases"][0]
                spec = first["spectra"]["normalized"]["MS"]
                self.assertEqual(len(read_json(Path(spec["name"]))["eigenvalues"]), 21)
                self.assertEqual(first["n_anomalous"], 1)
                self.assertGreater(first["n_rescaled"], 0)
                run_geometry(cfg, 12)
                self.assertEqual(read_json(manifest_path)["cases"][0]["spectra"]["normalized"]["MS"], spec)
                run_combined(cfg)
                paths = list((root / "results" / "combined").glob("*/manifest.json"))
                self.assertEqual(len(paths), 1)
                combined = read_json(paths[0])
                self.assertEqual(combined["n_included"], 23)
                tables = paths[0].parent / "tables"
                assignments = pd.read_csv(tables / "assignments.csv")
                self.assertTrue((assignments.groupby("experiment_id").size() == 23).all())
                self.assertEqual(assignments["experiment_id"].nunique(), 5)
                self.assertTrue(np.all(pd.read_csv(tables / "physical_evaluation.csv")["n_outcome_matches"] == 23))
                self.assertTrue(np.all(pd.read_csv(tables / "cross_realization_summary.csv")["n_pairs"] == 11))
                with np.load(combined["common_mask"]) as intersection:
                    self.assertAlmostEqual(intersection["normalized_areas"].sum(), 1.0)
                    for dyn in cfg["geometries"]:
                        _, path, _, _, _ = geometry_locations(cfg, dyn)
                        with np.load(read_json(path)["mapping"]["file"]["name"]) as mapping:
                            self.assertTrue(mapping["valid_mask"][intersection["valid_mask"]].all())
                review = Path(combined["presentation_package"])
                with ZipFile(review) as zip_file:
                    self.assertIsNone(zip_file.testzip())
                    self.assertIn("figures/PCA20_K06/representative_morphologies.png", zip_file.namelist())
                    self.assertTrue(all(name.endswith((".csv", ".json", ".png")) for name in zip_file.namelist()))
                self.assertTrue(list((paths[0].parent / "galleries").glob("*/*/page_*.png")))
                package_stamp = review.stat().st_mtime_ns
                scores_stamp = (Path(combined["pca_fit"]) / "scores.npy").stat().st_mtime_ns
                run_combined(cfg)
                self.assertEqual(review.stat().st_mtime_ns, package_stamp)
                self.assertEqual((Path(combined["pca_fit"]) / "scores.npy").stat().st_mtime_ns, scores_stamp)


if __name__ == "__main__":
    unittest.main()
