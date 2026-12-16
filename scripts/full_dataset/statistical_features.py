"""Notebook 07's unstandardized statistical baselines."""

import numpy as np

PHASES = ("host", "secondary", "void")
DESCRIPTORS = ("mean", "std")


def statistical_features(a, e, volume):
    p = np.clip(1 - a - e, 0, 1)
    w = volume / volume.sum()
    result = {}
    for name, values in zip(PHASES, (a, e, p)):
        mean = np.sum(w * values)
        result.update({
            f"B1_{name}_mean": float(values.mean()),
            f"B1_{name}_std": float(values.std()),
            f"B2_{name}_mean": float(mean),
            f"B2_{name}_std": float(np.sqrt(np.sum(w * (values - mean) ** 2))),
        })
    return result
