"""Scale and grid-origin sensitivity for the calibrated outcome (excess Hill beta).

The original sensitivity analyses (run_revised_analyses.py) were fitted on raw
Hill beta without label permutations. This script repeats them for calibrated
excess beta: pair tables are rebuilt with 99 fixed-position label permutations
per image at quadrat sides 50, 75, 100, 125 and 150 um and at the half-quadrat
grid shift, and the decomposition is fitted with 399 patient-bootstrap resamples.

Outputs (revision_outputs/):
  <cohort>_calibrated_scale_sensitivity.csv
  <cohort>_calibrated_grid_origin_sensitivity.csv
Usage: python analysis/run_calibrated_sensitivity.py [crc|panc ...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diversity_decomp import add_by_qvalues, build_all_pair_tables, fit_decomposition  # noqa: E402
from diversity_decomp.core import encode_pathology  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "revision_outputs"
PRIMARY_SIZE = 100.0
SENSITIVITY_SIZES = (50.0, 75.0, 100.0, 125.0, 150.0)
SENSITIVITY_BOOT = 399
LABEL_PERMUTATIONS = 99
MIN_CELLS_EACH = 10
MIN_CELLS_PER_QUADRAT = 3
MIN_QUADRATS = 8
MIN_IMAGES_PER_GROUP = 10
SOURCES = {"crc": "CRC_data_cleaned_corrected.csv", "panc": "IPMN1_PDAC2_data_cleaned.csv"}


def fit_family(pair_rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    results = []
    for index, (_, table) in enumerate(pair_rows.groupby("cell_pair", sort=True)):
        results.append(fit_decomposition(table, outcome="hill_beta_excess", n_boot=n_boot, seed=seed + 1009 * index))
    if not results:
        return pd.DataFrame()
    return add_by_qvalues(pd.DataFrame(results))


def build(cells: pd.DataFrame, size: float, offset: float, seed: int) -> pd.DataFrame:
    rows, _ = build_all_pair_tables(
        cells,
        quadrat_size=size,
        min_cells_each=MIN_CELLS_EACH,
        min_cells_per_quadrat=MIN_CELLS_PER_QUADRAT,
        min_quadrats=MIN_QUADRATS,
        min_images_per_group=MIN_IMAGES_PER_GROUP,
        grid_offset_fraction=offset,
        n_label_permutations=LABEL_PERMUTATIONS,
        permutation_seed=seed,
    )
    return rows


def main() -> None:
    cohorts = sys.argv[1:] or ["panc", "crc"]
    for cohort in cohorts:
        cells = encode_pathology(pd.read_csv(DATA / SOURCES[cohort]).dropna(subset=["type"]))
        base = 34001 if cohort == "crc" else 44001
        t0 = time.time()
        scale = []
        for k, size in enumerate(SENSITIVITY_SIZES):
            rows = build(cells, size, 0.0, base + 100 * k)
            if rows.empty:
                continue
            res = fit_family(rows, SENSITIVITY_BOOT, 61001 + k * 10000)
            res.insert(0, "cohort", cohort.upper())
            res.insert(1, "quadrat_size", size)
            scale.append(res)
            print(f"{cohort}: scale {size:.0f} um done ({len(rows)} rows, {time.time() - t0:.0f} s)", flush=True)
        pd.concat(scale, ignore_index=True).to_csv(OUT / f"{cohort}_calibrated_scale_sensitivity.csv", index=False)
        grid = []
        for k, offset in enumerate((0.0, 0.5)):
            rows = build(cells, PRIMARY_SIZE, offset, base + 1000 + 100 * k)
            res = fit_family(rows, SENSITIVITY_BOOT, 81001 + k * 10000)
            res.insert(0, "cohort", cohort.upper())
            res.insert(1, "grid_offset_fraction", offset)
            grid.append(res)
            print(f"{cohort}: grid offset {offset} done ({time.time() - t0:.0f} s)", flush=True)
        pd.concat(grid, ignore_index=True).to_csv(OUT / f"{cohort}_calibrated_grid_origin_sensitivity.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
