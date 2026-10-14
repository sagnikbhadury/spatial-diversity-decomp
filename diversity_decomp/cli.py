"""Command-line interface: one command from a cell table to calibrated results.

    diversity-decomp analyze --cells cells.csv --out results/

reads a cell table (columns pathology, patient, img, X, Y, type), builds the
pair-specific quadrat tables with fixed-position label calibration, applies the
support rules, fits the parallel-mediator decomposition for raw and calibrated
Hill beta diversity with patient-level bootstrap intervals, adds
Benjamini--Yekutieli q-values by hypothesis family, and writes the result files
described in the README.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .core import add_by_qvalues, build_all_pair_tables, encode_pathology, fit_decomposition


def _parse_pairs(text: str | None) -> list[tuple[str, str]] | None:
    if not text:
        return None
    pairs = []
    for item in text.split(";"):
        a, b = [s.strip() for s in item.split(",")]
        pairs.append((a, b))
    return pairs


def analyze(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(args.cells)
    cells = cells.dropna(subset=["pathology", "patient", "img", "X", "Y", "type"]).copy()
    cells["X"] = pd.to_numeric(cells["X"])
    cells["Y"] = pd.to_numeric(cells["Y"])
    cells = encode_pathology(cells)
    groups = sorted(cells["pathology_source"].unique().tolist())

    rows, support = build_all_pair_tables(
        cells,
        quadrat_size=args.quadrat,
        min_cells_each=args.min_cells_each,
        min_cells_per_quadrat=args.min_cells_per_quadrat,
        min_quadrats=args.min_quadrats,
        min_images_per_group=args.min_images_per_group,
        grid_offset_fraction=args.grid_offset,
        pairs=_parse_pairs(args.pairs),
        n_label_permutations=args.permutations,
        permutation_seed=args.seed,
    )
    support.to_csv(out / "pair_support.csv", index=False)
    if rows.empty:
        print("No pair met the support rules; see pair_support.csv")
        return
    rows.to_csv(out / "pair_tables.csv", index=False)

    results = {}
    for outcome, name in (("hill_beta_diversity", "raw"), ("hill_beta_excess", "calibrated")):
        fits = []
        for index, (_, table) in enumerate(rows.groupby("cell_pair", sort=True)):
            fits.append(fit_decomposition(table, outcome=outcome, n_boot=args.bootstraps, seed=args.seed + 1009 * index))
        res = add_by_qvalues(pd.DataFrame(fits))
        res.to_csv(out / f"decomposition_{name}.csv", index=False)
        results[name] = res

    settings = {
        "cells": str(args.cells),
        "groups": {"0": groups[0], "1": groups[1]},
        "quadrat_size": args.quadrat,
        "min_cells_each": args.min_cells_each,
        "min_cells_per_quadrat": args.min_cells_per_quadrat,
        "min_quadrats": args.min_quadrats,
        "min_images_per_group": args.min_images_per_group,
        "grid_offset_fraction": args.grid_offset,
        "label_permutations": args.permutations,
        "bootstraps": args.bootstraps,
        "seed": args.seed,
        "supported_pairs": int(support["eligible"].sum()),
        "candidate_pairs": int(len(support)),
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2))

    cal = results["calibrated"]
    cols = ["cell_pair", "n_images", "n_patients", "total_effect", "total_ci_low", "total_ci_high", "total_q_by",
            "abundance_component", "abundance_q_by", "adjusted_residual", "residual_q_by"]
    print(f"Groups: 0 = {groups[0]}, 1 = {groups[1]}; contrasts are group 1 minus group 0")
    print(f"{settings['supported_pairs']} of {settings['candidate_pairs']} pairs met the support rules")
    print("Calibrated excess Hill beta, sorted by total q-value:")
    print(cal.sort_values("total_q_by")[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="diversity-decomp", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("analyze", help="run the full pairwise analysis on a cell table")
    p.add_argument("--cells", required=True, help="CSV with columns pathology, patient, img, X, Y, type")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--quadrat", type=float, default=100.0, help="quadrat side length in coordinate units (default 100)")
    p.add_argument("--min-cells-each", type=int, default=10, help="minimum cells of each pair member per image (default 10)")
    p.add_argument("--min-cells-per-quadrat", type=int, default=3, help="minimum pair cells for a quadrat to count (default 3)")
    p.add_argument("--min-quadrats", type=int, default=8, help="minimum occupied quadrats per image (default 8)")
    p.add_argument("--min-images-per-group", type=int, default=10, help="minimum eligible images per group per pair (default 10)")
    p.add_argument("--grid-offset", type=float, default=0.0, help="grid origin shift as a fraction of the quadrat side (default 0)")
    p.add_argument("--permutations", type=int, default=99, help="fixed-position label permutations per image (default 99)")
    p.add_argument("--bootstraps", type=int, default=999, help="patient-level bootstrap resamples (default 999)")
    p.add_argument("--pairs", default=None, help='restrict to pairs, e.g. "CD4 T cell,CD8 T cell;CD163 macrophage,CD8 T cell"')
    p.add_argument("--seed", type=int, default=20260811)
    p.set_defaults(func=analyze)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
