"""Calibrate Hill beta diversity against known spatial differentiation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diversity_decomp.core import _permutation_calibration, hill_partition


OUT = ROOT / "revision_outputs"
AREA = 1000.0
GLOBAL_A_FRACTIONS = (0.10, 0.25, 0.50)
TOTAL_CELLS = (200, 600, 1800)
QUADRAT_SIZES = (50.0, 100.0, 150.0)
SPATIAL_STRENGTHS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
N_REPLICATES = 30
N_PERMUTATIONS = 49


def one_pattern(
    global_a: float,
    total_cells: int,
    quadrat_size: float,
    strength: float,
    seed: int,
) -> dict[str, float] | None:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, AREA, total_cells)
    y = rng.uniform(0, AREA, total_cells)
    delta = min(global_a, 1.0 - global_a)
    p_a = global_a + np.where(x < AREA / 2, 1.0, -1.0) * strength * delta
    labels_a = rng.binomial(1, np.clip(p_a, 0.0, 1.0)).astype(np.int8)
    if labels_a.sum() == 0 or labels_a.sum() == total_cells:
        return None
    qx = np.floor(x / quadrat_size).astype(int)
    qy = np.floor(y / quadrat_size).astype(int)
    _, codes = np.unique(np.column_stack([qx, qy]), axis=0, return_inverse=True)
    a = np.bincount(codes, weights=labels_a)
    total = np.bincount(codes)
    b = total - a
    keep = total >= 3
    if keep.sum() < 8:
        return None
    remap = np.full(len(total), -1, dtype=int)
    remap[np.flatnonzero(keep)] = np.arange(keep.sum())
    included = keep[codes]
    retained_codes = remap[codes[included]]
    retained_labels = labels_a[included]
    a, b = a[keep], b[keep]
    partition = hill_partition(a, b)
    calibration = _permutation_calibration(
        retained_codes,
        int(retained_labels.sum()),
        int(len(retained_labels) - retained_labels.sum()),
        partition["hill_beta_diversity"],
        N_PERMUTATIONS,
        seed + 900000,
    )
    return {
        **partition,
        **calibration,
        "realized_a_fraction": float(retained_labels.mean()),
        "retained_cells": int(len(retained_labels)),
        "retained_quadrats": int(keep.sum()),
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = []
    combination = 0
    for global_a in GLOBAL_A_FRACTIONS:
        for total_cells in TOTAL_CELLS:
            for quadrat_size in QUADRAT_SIZES:
                for strength in SPATIAL_STRENGTHS:
                    for replicate in range(N_REPLICATES):
                        combination += 1
                        metrics = one_pattern(
                            global_a,
                            total_cells,
                            quadrat_size,
                            strength,
                            seed=810000 + combination,
                        )
                        if metrics is not None:
                            rows.append(
                                {
                                    "target_a_fraction": global_a,
                                    "total_cells": total_cells,
                                    "quadrat_size": quadrat_size,
                                    "spatial_strength": strength,
                                    "replicate": replicate,
                                    **metrics,
                                }
                            )
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "metric_calibration_replicates.csv", index=False)
    summary = (
        results.groupby(
            ["target_a_fraction", "total_cells", "quadrat_size", "spatial_strength"],
            as_index=False,
        )
        .agg(
            n=("replicate", "size"),
            beta_mean=("hill_beta_diversity", "mean"),
            beta_sd=("hill_beta_diversity", "std"),
            excess_mean=("hill_beta_excess", "mean"),
            excess_sd=("hill_beta_excess", "std"),
            z_mean=("hill_beta_z", "mean"),
            permutation_rejection=("hill_beta_permutation_p", lambda x: float((x < 0.05).mean())),
            realized_a_fraction=("realized_a_fraction", "mean"),
            retained_quadrats=("retained_quadrats", "mean"),
        )
    )
    summary.to_csv(OUT / "metric_calibration_summary.csv", index=False)
    print(f"Calibration replicates: {len(results):,}")
    print(
        summary.loc[summary.spatial_strength.isin([0.0, 1.0])]
        .groupby("spatial_strength")[["beta_mean", "excess_mean", "permutation_rejection"]]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    main()

