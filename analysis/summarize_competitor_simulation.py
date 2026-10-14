"""Stage 3 of the competitor simulation: common two-group test and summary.

Every per-image outcome (our calibrated and raw Hill beta, squidpy z-scores,
SPIAT grid summaries) is put through the same patient-cluster-robust model and
parallel-mediator decomposition as the primary analysis. spicyR is end to end
and contributes its own p-value. Writes

  revision_outputs/competitor_simulation_replicates.csv
  revision_outputs/competitor_simulation_summary.csv
  revision_outputs/figures/figure_9_competitor_simulation.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diversity_decomp import fit_decomposition  # noqa: E402

OUT = ROOT / "revision_outputs"
FIG = OUT / "figures"
SCENARIOS = ["null", "abundance", "organization", "mixed", "shared_organization"]
SCENARIO_LABEL = {
    "null": "Null",
    "abundance": "Abundance only",
    "organization": "Organization only",
    "mixed": "Mixed",
    "shared_organization": "Abundance shift,\nshared organization",
}
# outcome column -> display name
SPIAT_MAX_REP = 40
OUTCOMES = {
    "hill_beta_excess": "Calibrated excess Hill beta (proposed)",
    "hill_beta_diversity": "Raw Hill beta",
    "sq_z_r30": "squidpy nhood z-score, r = 30 um",
    "sq_z_r100": "squidpy nhood z-score, r = 100 um",
    "spiat_prevalence": "SPIAT grid entropy prevalence",
    "spiat_moran": "SPIAT grid entropy Moran's I",
    "spiat_mean_entropy": "SPIAT mean grid entropy",
}
# Which scenarios contain an organizational group difference (target = detect)
HAS_ORGANIZATION = {"null": False, "abundance": False, "organization": True, "mixed": True, "shared_organization": False}


def rate(p: pd.Series) -> float:
    """Share of non-missing p-values below 0.05."""
    p = p.dropna()
    return float((p < 0.05).mean()) if len(p) else float("nan")


def main() -> None:
    # keep_default_na=False: the scenario name "null" must not be parsed as missing
    per_image = pd.read_csv(OUT / "competitor_per_image.csv", keep_default_na=False, na_values=[""])
    r_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    spiat = pd.concat(
        [pd.read_csv(f, keep_default_na=False, na_values=["", "NA"]) for f in sorted(r_dir.glob("spiat_per_image_shard*.csv"))],
        ignore_index=True,
    )
    spicy = pd.concat(
        [pd.read_csv(f, keep_default_na=False, na_values=["", "NA"]) for f in sorted(r_dir.glob("spicyr_per_replicate_shard*.csv"))],
        ignore_index=True,
    )
    # SPIAT (the slow stage) was run for replicates below SPIAT_MAX_REP in every scenario;
    # keep that common set so its detection rates are comparable across scenarios.
    spiat = spiat[spiat.replicate < SPIAT_MAX_REP].reset_index(drop=True)
    spiat.to_csv(OUT / "spiat_per_image.csv", index=False)
    spicy.to_csv(OUT / "spicyr_per_replicate.csv", index=False)
    per_image = per_image.merge(spiat, on=["scenario", "replicate", "img"], how="left")

    records = []
    for (scenario, replicate), table in per_image.groupby(["scenario", "replicate"], sort=True):
        row: dict[str, object] = {"scenario": scenario, "replicate": int(replicate), "n_images": len(table)}
        for k, outcome in enumerate(OUTCOMES):
            if outcome not in table or table[outcome].notna().sum() < 10:
                continue
            fit = fit_decomposition(table, outcome=outcome, n_boot=199, seed=800000 + 17 * int(replicate) + k)
            row[f"{outcome}__total"] = fit["total_effect"]
            row[f"{outcome}__total_p"] = fit["total_p"]
            row[f"{outcome}__abundance_p"] = fit["abundance_p"]
            row[f"{outcome}__residual_p"] = fit["residual_p"]
            row[f"{outcome}__proportion_abundance"] = fit["proportion_abundance"]
        records.append(row)
    rep = pd.DataFrame(records).merge(spicy, on=["scenario", "replicate"], how="left")
    rep.to_csv(OUT / "competitor_simulation_replicates.csv", index=False)

    rows = []
    for outcome, label in OUTCOMES.items():
        for scenario in SCENARIOS:
            s = rep[rep.scenario == scenario]
            col = f"{outcome}__total_p"
            if col not in s:
                continue
            rows.append(
                {
                    "method": label,
                    "outcome": outcome,
                    "scenario": scenario,
                    "n": int(s[col].notna().sum()),
                    "total_detection": rate(s[col]),
                    "abundance_detection": rate(s[f"{outcome}__abundance_p"]),
                    "residual_detection": rate(s[f"{outcome}__residual_p"]),
                    "mean_total": float(s[f"{outcome}__total"].mean()),
                }
            )
    for scenario in SCENARIOS:
        s = rep[rep.scenario == scenario]
        rows.append(
            {
                "method": "spicyR (end to end)",
                "outcome": "spicyr",
                "scenario": scenario,
                "n": int(s["spicy_p"].notna().sum()),
                "total_detection": rate(s["spicy_p"]),
                "abundance_detection": np.nan,
                "residual_detection": np.nan,
                "mean_total": float(s["spicy_coef"].mean()),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "competitor_simulation_summary.csv", index=False)
    wide = summary.pivot(index="method", columns="scenario", values="total_detection")[SCENARIOS]
    order = list(OUTCOMES.values()) + ["spicyR (end to end)"]
    wide = wide.loc[[m for m in order if m in wide.index]]
    print(wide.round(2).to_string())
    make_figure(wide)


# Replicates the manuscript-wide palette defined in analysis/make_revision_figures.py.
COLORS = {
    "raw": "#BDBDBD", "cal": "#1B7F5E", "count": "#E69F00", "resid": "#0072B2",
    "group0": "#FFFFFF", "group1": "#4D4D4D", "A": "#2B2B2B", "B": "#E69F00", "edge": "#000000",
}


def make_figure(wide: pd.DataFrame) -> None:
    """Method x scenario matrix of detection rates: grey level = rate (white 0, dark 1)."""
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300})
    methods = list(wide.index)
    short = {
        "Calibrated excess Hill beta (proposed)": "Calibrated excess Hill beta (proposed)",
        "Raw Hill beta": "Raw Hill beta",
        "squidpy nhood z-score, r = 30 um": "squidpy neighbourhood z, r = 30 µm",
        "squidpy nhood z-score, r = 100 um": "squidpy neighbourhood z, r = 100 µm",
        "SPIAT grid entropy prevalence": "SPIAT grid-entropy prevalence",
        "SPIAT grid entropy Moran's I": "SPIAT grid-entropy Moran's I",
        "SPIAT mean grid entropy": "SPIAT mean grid entropy",
        "spicyR (end to end)": "spicyR (end to end)",
    }
    values = wide.loc[methods, SCENARIOS].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6.3, 3.2), constrained_layout=True)
    ax.imshow(values, cmap="Greys", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    n_rows, n_cols = values.shape
    for i in range(n_rows):
        for j in range(n_cols):
            v = values[i, j]
            if np.isnan(v):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=8, color="0.3")
            else:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.5 else "black")
    # white cell borders so adjacent dark cells stay distinguishable
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True); ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
    column_label = {
        "null": "Null",
        "abundance": "Abundance\nonly",
        "organization": "Organization\nonly",
        "mixed": "Mixed",
        "shared_organization": "Abundance shift,\nshared\norganization",
    }
    headers = [f"{column_label[s]}\ntarget {1 if HAS_ORGANIZATION[s] else 0.05}" for s in SCENARIOS]
    ax.set_xticks(np.arange(n_cols), headers); ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0)
    ax.set_yticks(np.arange(n_rows), [short.get(m, m) for m in methods]); ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Detection rate of the group contrast (share of replicates with p < 0.05)\ncell shade: white = 0, black = 1", fontsize=8)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "figure_9_competitor_simulation.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
