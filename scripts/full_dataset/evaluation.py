"""Physical outcome and cross-realization evaluation."""

import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score

from .common import GEOMETRIES, KEY, PARAMETERS, expected_parameters

OUTCOMES = ["clog_flag", "dissolution", "precipitation"]


def read_outcomes(path):
    frame = pd.read_csv(path, usecols=[*KEY, *OUTCOMES])
    for name in (*KEY, *OUTCOMES):
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    if (not np.isfinite(frame[KEY].to_numpy()).all() or (frame["dyn"] % 1 != 0).any()
            or frame.duplicated(KEY).any()):
        raise ValueError("Physical outcomes must have valid, unique (Da, kappa1, kappa2, dyn) identifiers")
    if not frame["clog_flag"].dropna().isin([0, 1]).all():
        raise ValueError("clog_flag must be 0, 1 or missing")
    if np.isinf(frame[OUTCOMES].to_numpy()).any():
        raise ValueError("Infinite physical outcomes")
    frame["dyn"] = frame["dyn"].astype(int)
    return frame


def eta_squared(frame, column):
    valid = frame.dropna(subset=[column])
    if len(valid) < 2:
        return np.nan
    values = valid[column]
    grand_mean = values.mean()
    total = ((values - grand_mean) ** 2).sum()
    groups = valid.groupby("cluster")[column].agg(["size", "mean"])
    between = (groups["size"] * (groups["mean"] - grand_mean) ** 2).sum()
    if total == 0:
        return np.nan
    result = between / total
    if not -1e-10 <= result <= 1 + 1e-10:
        raise ValueError(f"Invalid eta squared for {column}: {result}")
    return result


def physical_evaluation(assignments, outcomes):
    joined = assignments.merge(outcomes, on=KEY, how="left", validate="many_to_one", indicator="outcome_match")
    metrics, distributions = [], []
    for name, experiment in joined.groupby("experiment_id", sort=False):
        clogging = experiment.dropna(subset=["clog_flag"])
        metrics.append({
            "experiment_id": name, "n_outcome_matches": int((experiment["outcome_match"] == "both").sum()),
            "n_outcome_missing": int((experiment["outcome_match"] == "left_only").sum()),
            "n_clogging": len(clogging), "n_dissolution": int(experiment["dissolution"].count()),
            "n_precipitation": int(experiment["precipitation"].count()),
            "clogging_AMI": adjusted_mutual_info_score(clogging["clog_flag"], clogging["cluster"])
            if len(clogging) >= 2 else np.nan,
            "dissolution_eta2": eta_squared(experiment, "dissolution"),
            "precipitation_eta2": eta_squared(experiment, "precipitation"),
        })
        for cluster_id, group in experiment.groupby("cluster"):
            flags = group["clog_flag"]
            stats = {
                "experiment_id": name, "cluster": cluster_id, "n_simulations": len(group),
                "n_clogging": int(flags.count()), "n_clogged": int(flags.sum()),
                "clogging_fraction": flags.mean(),
            }
            for col in ("dissolution", "precipitation"):
                values = group[col]
                stats.update({f"{col}_{key}": value for key, value in values.agg(
                    ["count", "mean", "median", "min", "max"]
                ).items()})
                stats[f"{col}_std"] = values.std(ddof=0)
                for label, q in (("q1", 0.25), ("q3", 0.75)):
                    stats[f"{col}_{label}"] = values.quantile(q)
            distributions.append(stats)
    return joined, pd.DataFrame(metrics), pd.DataFrame(distributions)


def consistency(assignments, selected_geometries):
    rows, summaries, memberships = [], [], []
    grid = list(expected_parameters())
    selected = set(selected_geometries)
    for name, experiment in assignments.groupby("experiment_id", sort=False):
        grouped = dict(tuple(experiment.groupby(PARAMETERS, sort=False)))
        experiment_rows = []
        for params in grid:
            group = grouped.get(params)
            counts = Counter() if group is None else Counter(map(int, group["cluster"]))
            observed = set() if group is None else set(map(int, group["dyn"]))
            n = sum(counts.values())
            if len(observed) != n:
                raise ValueError(f"{name}: duplicate realizations for {params}")
            pairs = n * (n - 1) // 2
            same = sum(c * (c - 1) // 2 for c in counts.values())
            row = dict(zip(PARAMETERS, params)) | {
                "experiment_id": name, "n_realizations": n,
                "available_realizations": " ".join(map(str, sorted(observed))),
                "missing_selected_realizations": " ".join(map(str, sorted(selected - observed))),
                "missing_realizations": " ".join(map(str, sorted(set(GEOMETRIES) - observed))),
                "cluster_counts": json.dumps(dict(sorted(counts.items()))),
                "cluster_fractions": json.dumps({c: value / n for c, value in sorted(counts.items())}),
                "majority_clusters": " ".join(str(c) for c in sorted(counts) if counts[c] == max(counts.values())),
                "majority_cluster_fraction": max(counts.values()) / n if n else np.nan,
                "n_pairs": pairs, "agreeing_pairs": same,
                "pairwise_agreement": same / pairs if pairs else np.nan,
            }
            experiment_rows.append(row)
        rows.extend(experiment_rows)
        frame = pd.DataFrame(experiment_rows)
        count = frame["n_pairs"].sum()
        chance = (experiment["cluster"].value_counts(normalize=True) ** 2).sum()
        pooled = frame["agreeing_pairs"].sum() / count if count else np.nan
        summaries.append({
            "experiment_id": name, "parameter_combinations_expected": len(grid),
            "parameter_combinations_observed": int((frame["n_realizations"] > 0).sum()),
            "parameter_combinations_with_pairs": int((frame["n_pairs"] > 0).sum()),
            "n_pairs": count, "majority_macro_observed": frame["majority_cluster_fraction"].mean(),
            "majority_macro_multi": frame.loc[frame["n_pairs"] > 0, "majority_cluster_fraction"].mean(),
            "pairwise_agreement_macro": frame["pairwise_agreement"].mean(),
            "pairwise_agreement_pooled": pooled, "chance_iid_cluster_frequencies": chance,
            "chance_adjusted_pooled_agreement": (pooled - chance) / (1 - chance) if chance < 1 else np.nan,
        })
        clusters = sorted(experiment["cluster"].unique())
        table = pd.crosstab(experiment["dyn"], experiment["cluster"]).reindex(
            index=selected_geometries, columns=clusters, fill_value=0
        )
        for dyn, size in table.iterrows():
            n = size.sum()
            for cluster, frequency in size.items():
                memberships.append({
                    "experiment_id": name, "dyn": dyn, "cluster": cluster,
                    "n_simulations": frequency, "geometry_total": n, "fraction": frequency / n if n else np.nan,
                })
    return pd.DataFrame(rows), pd.DataFrame(summaries), pd.DataFrame(memberships)
