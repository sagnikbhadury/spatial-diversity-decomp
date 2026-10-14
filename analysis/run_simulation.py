"""Point-process validation for pair-specific quadrat diversity decomposition."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diversity_decomp import build_pair_table, fit_decomposition


OUT = ROOT / "revision_outputs"
N_REPLICATES = 100
N_IMAGES_PER_GROUP = 30
AREA = 1000.0
QUADRAT_SIZE = 100.0


def _coordinates(rng: np.random.Generator, n: int, pattern: str) -> tuple[np.ndarray, np.ndarray]:
    if pattern == "uniform":
        return rng.uniform(0, AREA, n), rng.uniform(0, AREA, n)
    if pattern == "left_half":
        return rng.uniform(0, AREA / 2, n), rng.uniform(0, AREA, n)
    raise ValueError(pattern)


def simulate_dataset(scenario: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pathology in (0, 1):
        for patient in range(N_IMAGES_PER_GROUP):
            n_a = int(rng.poisson(300))
            n_b = int(rng.poisson(300))
            b_pattern = "uniform"
            if pathology == 1 and scenario in {"abundance", "mixed"}:
                n_b = int(rng.poisson(600))
            if pathology == 1 and scenario in {"organization", "mixed"}:
                b_pattern = "left_half"
            ax, ay = _coordinates(rng, n_a, "uniform")
            bx, by = _coordinates(rng, n_b, b_pattern)
            patient_id = f"g{pathology}_p{patient}"
            image_id = f"{patient_id}_i"
            rows.extend(
                {"pathology": pathology, "patient": patient_id, "img": image_id, "X": x, "Y": y, "type": "A"}
                for x, y in zip(ax, ay)
            )
            rows.extend(
                {"pathology": pathology, "patient": patient_id, "img": image_id, "X": x, "Y": y, "type": "B"}
                for x, y in zip(bx, by)
            )
    return pd.DataFrame(rows)


def run_replicate(scenario: str, replicate: int) -> dict[str, object]:
    cells = simulate_dataset(scenario, seed=100000 + replicate + 1000 * ("null abundance organization mixed".split().index(scenario)))
    table = build_pair_table(
        cells,
        "A",
        "B",
        quadrat_size=QUADRAT_SIZE,
        min_cells_each=10,
        min_cells_per_quadrat=3,
        min_quadrats=8,
        n_label_permutations=99,
        permutation_seed=300000 + replicate,
    )
    result = fit_decomposition(table, outcome="hill_beta_diversity", n_boot=199, seed=500000 + replicate)
    calibrated = fit_decomposition(table, outcome="hill_beta_excess", n_boot=199, seed=700000 + replicate)
    return {
        "scenario": scenario,
        "replicate": replicate,
        **result,
        "calibrated_total_effect": calibrated["total_effect"],
        "calibrated_total_p": calibrated["total_p"],
        "calibrated_abundance_component": calibrated["abundance_component"],
        "calibrated_abundance_p": calibrated["abundance_p"],
        "calibrated_adjusted_residual": calibrated["adjusted_residual"],
        "calibrated_residual_p": calibrated["residual_p"],
        "mean_diversity_group_0": table.loc[table.pathology == 0, "mean_local_diversity"].mean(),
        "mean_diversity_group_1": table.loc[table.pathology == 1, "mean_local_diversity"].mean(),
        "heterogeneity_group_0": table.loc[table.pathology == 0, "sd_local_diversity"].mean(),
        "heterogeneity_group_1": table.loc[table.pathology == 1, "sd_local_diversity"].mean(),
    }


def illustrative_nonidentifiability() -> pd.DataFrame:
    """Two patterns can have similar heterogeneity but different mean diversity."""
    records = []
    patterns = {
        "uniform segregation": [(10, 0)] * 50,
        "uniform mixing": [(5, 5)] * 50,
        "patchy mixture": [(10, 0)] * 25 + [(5, 5)] * 25,
    }
    from diversity_decomp import normalized_binary_shannon

    for label, counts in patterns.items():
        a = np.array([x[0] for x in counts])
        b = np.array([x[1] for x in counts])
        h = normalized_binary_shannon(a, b)
        records.append(
            {
                "pattern": label,
                "mean_local_diversity": h.mean(),
                "sd_local_diversity": h.std(ddof=1),
                "fraction_mixed_quadrats": (h > 0).mean(),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    records = []
    for scenario in ("null", "abundance", "organization", "mixed"):
        print(f"Simulation scenario: {scenario}")
        for replicate in range(N_REPLICATES):
            records.append(run_replicate(scenario, replicate))
    results = pd.DataFrame(records)
    results.to_csv(OUT / "simulation_replicates.csv", index=False)
    summary = (
        results.groupby("scenario")
        .agg(
            total_mean=("total_effect", "mean"),
            abundance_mean=("abundance_component", "mean"),
            residual_mean=("adjusted_residual", "mean"),
            total_detection=("total_p", lambda x: float((x < 0.05).mean())),
            abundance_detection=("abundance_p", lambda x: float((x < 0.05).mean())),
            residual_detection=("residual_p", lambda x: float((x < 0.05).mean())),
            calibrated_total_mean=("calibrated_total_effect", "mean"),
            calibrated_total_detection=("calibrated_total_p", lambda x: float((x < 0.05).mean())),
            calibrated_abundance_detection=("calibrated_abundance_p", lambda x: float((x < 0.05).mean())),
            calibrated_residual_detection=("calibrated_residual_p", lambda x: float((x < 0.05).mean())),
            reconstruction_error_max=("reconstruction_error", lambda x: float(np.max(np.abs(x)))),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "simulation_summary.csv", index=False)
    illustrative_nonidentifiability().to_csv(OUT / "simulation_metric_limit.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
