"""Mediator path coefficients, mediator overlap by group, and a bootstrap interval
for the proportion mediated, for the pancreatic CD4 T cell x CD8 T cell pair.

Reproduces the patient bootstrap of diversity_decomp.fit_decomposition with the
same seeds as the primary analysis (27001 calibrated, 25001 raw; 999 resamples)
and adds what the primary tables do not report:
  a1, a2  group -> mediator coefficients (M1 = log(1 + N_A + N_B), M2 = log((N_A + 0.5)/(N_B + 0.5)))
  b1, b2  mediator -> outcome coefficients in the full model, with cluster-robust SEs
  R^2 of each mediator on the group indicator, mediator means and quantiles by group
  percentile bootstrap interval for proportion_abundance = (a1 b1 + a2 b2) / c

Outputs: revision_outputs/panc_mediator_paths.csv, revision_outputs/panc_mediator_distribution.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diversity_decomp.core import _cluster_fit, _coef  # noqa: E402

OUT = ROOT / "revision_outputs"
PAIR = "CD4 T cell × CD8 T cell"
SEEDS = {"hill_beta_excess": 27001, "hill_beta_diversity": 25001}
N_BOOT = 999


def paths(d: pd.DataFrame, outcome: str, seed: int) -> dict[str, float]:
    y = d[outcome].to_numpy(float)
    x = d["pathology"].to_numpy(float)
    m = d[["log_pair_cells", "log_count_ratio"]].to_numpy(float)
    clusters = d["patient"].astype(str).to_numpy()
    total_fit = _cluster_fit(y, x[:, None], clusters)
    full_fit = _cluster_fit(y, np.column_stack([x, m]), clusters)
    a1_fit = _cluster_fit(m[:, 0], x[:, None], clusters)
    a2_fit = _cluster_fit(m[:, 1], x[:, None], clusters)
    r2 = {}
    for j, name in enumerate(("M1", "M2")):
        resid = m[:, j] - _cluster_fit(m[:, j], x[:, None], clusters).fittedvalues
        r2[name] = 1.0 - float(np.var(resid) / np.var(m[:, j]))
    c = float(total_fit.params[1])
    via = float(a1_fit.params[1] * full_fit.params[2] + a2_fit.params[1] * full_fit.params[3])

    rng = np.random.default_rng(seed)
    patients = pd.unique(clusters)
    index = {p: np.flatnonzero(clusters == p) for p in patients}
    prop, b_tot, b_via, b_dir = [], [], [], []
    for _ in range(N_BOOT):
        drawn = rng.choice(patients, size=len(patients), replace=True)
        idx = np.concatenate([index[p] for p in drawn])
        if len(np.unique(x[idx])) < 2:
            continue
        try:
            ct = _coef(y[idx], x[idx, None])[1]
            full = _coef(y[idx], np.column_stack([x[idx], m[idx]]))
            aa = _coef(m[idx, 0], x[idx, None])[1]
            ab = _coef(m[idx, 1], x[idx, None])[1]
            v = aa * full[2] + ab * full[3]
            b_tot.append(ct); b_via.append(v); b_dir.append(full[1])
            if abs(ct) > 1e-10:
                prop.append(v / ct)
        except np.linalg.LinAlgError:
            continue
    q = lambda a: (float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975)))  # noqa: E731
    pl, ph = q(prop)
    return {
        "outcome": outcome,
        "n_images": len(d), "n_patients": int(d["patient"].nunique()),
        "a1": float(a1_fit.params[1]), "a1_se": float(a1_fit.bse[1]), "a1_p": float(a1_fit.pvalues[1]),
        "a2": float(a2_fit.params[1]), "a2_se": float(a2_fit.bse[1]), "a2_p": float(a2_fit.pvalues[1]),
        "b1": float(full_fit.params[2]), "b1_se": float(full_fit.bse[2]), "b1_p": float(full_fit.pvalues[2]),
        "b2": float(full_fit.params[3]), "b2_se": float(full_fit.bse[3]), "b2_p": float(full_fit.pvalues[3]),
        "c_prime": float(full_fit.params[1]), "c_prime_se": float(full_fit.bse[1]),
        "c": c, "a1b1": float(a1_fit.params[1] * full_fit.params[2]), "a2b2": float(a2_fit.params[1] * full_fit.params[3]),
        "abundance_component": via, "proportion_abundance": via / c,
        "proportion_ci_low": pl, "proportion_ci_high": ph,
        "proportion_boot_median": float(np.median(prop)),
        "share_boot_proportion_below_0.5": float(np.mean(np.asarray(prop) < 0.5)),
        "r2_M1_on_group": r2["M1"], "r2_M2_on_group": r2["M2"],
        "bootstrap_successes": len(b_via),
    }


def main() -> None:
    table = pd.read_csv(OUT / "panc_primary_pair_table.csv")
    d = table[table.cell_pair == PAIR].dropna(subset=["hill_beta_excess", "hill_beta_diversity"]).copy()
    rows = [paths(d, outcome, seed) for outcome, seed in SEEDS.items()]
    pd.DataFrame(rows).to_csv(OUT / "panc_mediator_paths.csv", index=False)
    dist = []
    for g, name in ((0, "IPMN"), (1, "PDAC")):
        s = d[d.pathology == g]
        for col, label in (("log_pair_cells", "M1 log(1+N_A+N_B)"), ("log_count_ratio", "M2 log((N_A+0.5)/(N_B+0.5))"),
                           ("count_a", "N_A (CD4)"), ("count_b", "N_B (CD8)"), ("n_pair_cells", "N_A+N_B"),
                           ("hill_beta_excess", "excess beta"), ("hill_beta_diversity", "raw beta"),
                           ("fraction_mixed_quadrats", "share of mixed quadrats"), ("mean_local_diversity", "mean local diversity"),
                           ("n_quadrats", "retained quadrats")):
            v = s[col]
            dist.append({"group": name, "variable": label, "n": len(v), "mean": v.mean(), "sd": v.std(ddof=1),
                         "q10": v.quantile(0.10), "q25": v.quantile(0.25), "median": v.median(), "q75": v.quantile(0.75), "q90": v.quantile(0.90)})
    pd.DataFrame(dist).to_csv(OUT / "panc_mediator_distribution.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).T)
    print(pd.DataFrame(dist).round(3).to_string())


if __name__ == "__main__":
    main()
