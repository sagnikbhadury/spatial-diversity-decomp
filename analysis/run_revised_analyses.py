"""Run revised CRC and pancreatic pair-specific diversity analyses."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diversity_decomp import add_by_qvalues, build_all_pair_tables, fit_decomposition
from diversity_decomp.core import encode_pathology


DATA = ROOT / "data"
OUT = ROOT / "revision_outputs"
PRIMARY_SIZE = 100.0
SENSITIVITY_SIZES = (50.0, 75.0, 100.0, 125.0, 150.0)
PRIMARY_BOOT = 999
SENSITIVITY_BOOT = 399
PRIMARY_LABEL_PERMUTATIONS = 99
MIN_CELLS_EACH = 10
MIN_CELLS_PER_QUADRAT = 3
MIN_QUADRATS = 8
MIN_IMAGES_PER_GROUP = 10


def load_cells(path: Path) -> pd.DataFrame:
    cells = pd.read_csv(path)
    cells = cells.dropna(subset=["pathology", "patient", "img", "X", "Y", "type"]).copy()
    cells["X"] = pd.to_numeric(cells["X"])
    cells["Y"] = pd.to_numeric(cells["Y"])
    return encode_pathology(cells)


def fit_family(pair_rows: pd.DataFrame, outcome: str, n_boot: int, seed: int) -> pd.DataFrame:
    results = []
    for index, (_, table) in enumerate(pair_rows.groupby("cell_pair", sort=True)):
        results.append(fit_decomposition(table, outcome=outcome, n_boot=n_boot, seed=seed + 1009 * index))
    if not results:
        return pd.DataFrame()
    return add_by_qvalues(pd.DataFrame(results))


def run_primary(cells: pd.DataFrame, cohort: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pair_rows, support = build_all_pair_tables(
        cells,
        quadrat_size=PRIMARY_SIZE,
        min_cells_each=MIN_CELLS_EACH,
        min_cells_per_quadrat=MIN_CELLS_PER_QUADRAT,
        min_quadrats=MIN_QUADRATS,
        min_images_per_group=MIN_IMAGES_PER_GROUP,
        n_label_permutations=PRIMARY_LABEL_PERMUTATIONS,
        permutation_seed=14001 if cohort == "crc" else 24001,
    )
    pair_rows.to_csv(OUT / f"{cohort}_primary_pair_table.csv", index=False)
    support.to_csv(OUT / f"{cohort}_pair_support.csv", index=False)
    results = fit_family(pair_rows, "hill_beta_diversity", PRIMARY_BOOT, 15001 if cohort == "crc" else 25001)
    results.insert(0, "cohort", cohort.upper())
    results.insert(1, "quadrat_size", PRIMARY_SIZE)
    results.to_csv(OUT / f"{cohort}_primary_decomposition.csv", index=False)
    calibrated = fit_family(pair_rows, "hill_beta_excess", PRIMARY_BOOT, 17001 if cohort == "crc" else 27001)
    calibrated.insert(0, "cohort", cohort.upper())
    calibrated.insert(1, "quadrat_size", PRIMARY_SIZE)
    calibrated.to_csv(OUT / f"{cohort}_calibrated_excess_decomposition.csv", index=False)
    return pair_rows, support, results


def run_metric_comparison(pair_rows: pd.DataFrame, cohort: str) -> pd.DataFrame:
    metrics = (
        "hill_beta_diversity",
        "hill_beta_excess",
        "hill_turnover_fraction",
        "sd_local_diversity",
        "mean_local_diversity",
        "cv_local_diversity",
        "iqr_local_diversity",
    )
    all_results = []
    for metric_index, metric in enumerate(metrics):
        result = fit_family(pair_rows, metric, 399, 31001 + metric_index * 10000)
        result.insert(0, "metric", metric)
        all_results.append(result)
    combined = pd.concat(all_results, ignore_index=True)
    combined.insert(0, "cohort", cohort.upper())
    combined.to_csv(OUT / f"{cohort}_metric_comparison.csv", index=False)
    return combined


def run_scale_sensitivity(cells: pd.DataFrame, cohort: str) -> pd.DataFrame:
    all_results = []
    for size_index, size in enumerate(SENSITIVITY_SIZES):
        pair_rows, support = build_all_pair_tables(
            cells,
            quadrat_size=size,
            min_cells_each=MIN_CELLS_EACH,
            min_cells_per_quadrat=MIN_CELLS_PER_QUADRAT,
            min_quadrats=MIN_QUADRATS,
            min_images_per_group=MIN_IMAGES_PER_GROUP,
        )
        support.insert(0, "quadrat_size", size)
        support.to_csv(OUT / f"{cohort}_support_{int(size)}um.csv", index=False)
        if pair_rows.empty:
            continue
        result = fit_family(pair_rows, "hill_beta_diversity", SENSITIVITY_BOOT, 51001 + size_index * 10000)
        result.insert(0, "cohort", cohort.upper())
        result.insert(1, "quadrat_size", size)
        all_results.append(result)
    combined = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    combined.to_csv(OUT / f"{cohort}_scale_sensitivity.csv", index=False)
    return combined


def run_grid_origin_sensitivity(cells: pd.DataFrame, cohort: str) -> pd.DataFrame:
    all_results = []
    for index, offset in enumerate((0.0, 0.5)):
        rows, _ = build_all_pair_tables(
            cells,
            quadrat_size=PRIMARY_SIZE,
            min_cells_each=MIN_CELLS_EACH,
            min_cells_per_quadrat=MIN_CELLS_PER_QUADRAT,
            min_quadrats=MIN_QUADRATS,
            min_images_per_group=MIN_IMAGES_PER_GROUP,
            grid_offset_fraction=offset,
        )
        result = fit_family(rows, "hill_beta_diversity", SENSITIVITY_BOOT, 71001 + index * 10000)
        result.insert(0, "cohort", cohort.upper())
        result.insert(1, "grid_offset_fraction", offset)
        all_results.append(result)
    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(OUT / f"{cohort}_grid_origin_sensitivity.csv", index=False)
    return combined


def summarize(
    cells: pd.DataFrame,
    support: pd.DataFrame,
    primary: pd.DataFrame,
    scale: pd.DataFrame,
    cohort: str,
) -> dict[str, object]:
    return {
        "cohort": cohort.upper(),
        "cells": int(len(cells)),
        "patients": int(cells["patient"].nunique()),
        "images": int(cells["img"].nunique()),
        "cell_types": sorted(cells["type"].unique().tolist()),
        "possible_pairs": int(len(support)),
        "primary_eligible_pairs": int(support["eligible"].sum()),
        "primary_total_discoveries": int((primary["total_q_by"] < 0.05).sum()),
        "primary_abundance_discoveries": int((primary["abundance_q_by"] < 0.05).sum()),
        "primary_residual_discoveries": int((primary["residual_q_by"] < 0.05).sum()),
        "sensitivity_sizes": list(SENSITIVITY_SIZES),
        "eligible_pairs_by_size": {
            str(int(size)): int((scale["quadrat_size"] == size).sum())
            for size in SENSITIVITY_SIZES
        },
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    summaries = []
    for cohort, filename in (
        ("crc", "CRC_data_cleaned_corrected.csv"),
        ("panc", "IPMN1_PDAC2_data_cleaned.csv"),
    ):
        print(f"Loading {cohort.upper()}...")
        cells = load_cells(DATA / filename)
        print(f"Running {cohort.upper()} primary analysis...")
        rows, support, primary = run_primary(cells, cohort)
        print(f"Running {cohort.upper()} outcome-metric comparison...")
        run_metric_comparison(rows, cohort)
        print(f"Running {cohort.upper()} scale sensitivity...")
        scale = run_scale_sensitivity(cells, cohort)
        print(f"Running {cohort.upper()} grid-origin sensitivity...")
        run_grid_origin_sensitivity(cells, cohort)
        summaries.append(summarize(cells, support, primary, scale, cohort))

    with (OUT / "analysis_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "primary_quadrat_size_um": PRIMARY_SIZE,
                "min_cells_each_per_image": MIN_CELLS_EACH,
                "min_cells_per_occupied_quadrat": MIN_CELLS_PER_QUADRAT,
                "min_eligible_quadrats": MIN_QUADRATS,
                "min_images_per_group": MIN_IMAGES_PER_GROUP,
                "primary_bootstrap_replicates": PRIMARY_BOOT,
                "primary_label_permutations_per_image": PRIMARY_LABEL_PERMUTATIONS,
                "cohorts": summaries,
            },
            handle,
            indent=2,
        )
    print("Revised cohort analyses complete.")


if __name__ == "__main__":
    main()
