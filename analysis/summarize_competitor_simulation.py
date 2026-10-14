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


def make_figure(wide: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    methods = list(wide.index)
    short = {
        "Calibrated excess Hill beta (proposed)": "Calibrated excess beta (proposed)",
        "Raw Hill beta": "Raw Hill beta",
        "squidpy nhood z-score, r = 30 um": "squidpy z, 30 µm",
        "squidpy nhood z-score, r = 100 um": "squidpy z, 100 µm",
        "SPIAT grid entropy prevalence": "SPIAT prevalence",
        "SPIAT grid entropy Moran's I": "SPIAT Moran's I",
        "SPIAT mean grid entropy": "SPIAT mean entropy",
        "spicyR (end to end)": "spicyR",
    }
    colors = {
        "Calibrated excess Hill beta (proposed)": "#2a9d8f",
        "Raw Hill beta": "#7f7f7f",
        "squidpy nhood z-score, r = 30 um": "#1f77b4",
        "squidpy nhood z-score, r = 100 um": "#6baed6",
        "SPIAT grid entropy prevalence": "#e69f00",
        "SPIAT grid entropy Moran's I": "#f4c35b",
        "SPIAT mean grid entropy": "#b08000",
        "spicyR (end to end)": "#9467bd",
    }
    fig, ax = plt.subplots(figsize=(12, 5.0))
    n_m = len(methods)
    width = 0.8 / n_m
    x = np.arange(len(SCENARIOS))
    for i, m in enumerate(methods):
        ax.bar(x + (i - (n_m - 1) / 2) * width, wide.loc[m, SCENARIOS].to_numpy(), width,
               label=short.get(m, m), color=colors.get(m, "#333333"))
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x, [SCENARIO_LABEL[s] for s in SCENARIOS])
    ax.set_ylabel("Detection rate of the group contrast")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    fig.suptitle("Group-contrast detection by method across simulation scenarios", fontsize=13, fontweight="bold")
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "figure_9_competitor_simulation.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
