# diversity-decomp

Permutation-calibrated Hill beta diversity and mediation decomposition for
pairwise spatial heterogeneity in multiplexed tissue images.

For two cell types in an image, the package partitions the image into quadrats,
computes order-1 Hill alpha, gamma and beta diversity of the pair across
quadrats (beta is the effective number of compositionally distinct local
regions), calibrates beta against a fixed-position random-label null that keeps
every cell where it is and only shuffles the two labels, and then decomposes a
pathology contrast in the calibrated summary into an abundance-mediated
compositional pathway and an organization-associated pathway. Inference is at
the patient level (cluster-robust coefficients, patient bootstrap intervals) with
Benjamini--Yekutieli control across cell-type pairs.

The method and its validation are described in Bhadury, Frankel and Rao, *A
permutation-calibrated mediation framework identifies compositional and
organizational pathways in spatial cellular heterogeneity* (2026, in
preparation). This repository holds the package, the scripts that produce every
number and figure in that manuscript, and the saved result tables.

## Contents

```
diversity_decomp/   the package: core.py (estimands and inference), cli.py (command line)
analysis/           scripts that reproduce the manuscript (see analysis/README.md)
tests/              unit tests (pytest)
revision_outputs/   saved result tables and figures from the manuscript runs
references/         literature memo behind the calibrated estimand
data/               input location; no cell tables are distributed (see data/README.md)
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/sagnikbhadury/spatial-diversity-decomp.git
cd spatial-diversity-decomp
pip install -e .                      # package and command line only
pip install -e ".[figures,dev]"       # plus matplotlib/seaborn and pytest
pip install -e ".[competitors]"       # plus squidpy, for the competitor simulation
pytest                                # four tests, a few seconds
```

The R competitor stage (optional, only for the simulation comparison) needs R
with `spicyR`, `SPIAT`, `SpatialExperiment` and `elsa`.

## Input format

One CSV with one row per segmented cell and these columns:

| Column | Meaning |
|---|---|
| `pathology` | the two-group label (any two values; the smaller sorted value is coded 0, the larger 1, and contrasts are group 1 minus group 0) |
| `patient` | patient identifier; images from one patient are resampled together |
| `img` | image identifier |
| `X`, `Y` | cell centroid coordinates, in the same units as the quadrat side (micrometres in the manuscript) |
| `type` | cell-type label; marker-expression states should not be listed as separate types alongside their parent lineage |

Extra columns are ignored. Rows with a missing value in any required column
are dropped.

## Quick start: command line

```bash
diversity-decomp analyze --cells data/IPMN1_PDAC2_data_cleaned.csv --out results/panc
```

This runs the complete analysis with the manuscript's prespecified rules:
100-unit quadrats, at least 10 cells of each member per image, at least 8
occupied quadrats with 3 or more pair cells, at least 10 eligible images per
group per pair, 99 label permutations per image, 999 patient bootstrap
resamples. Every rule is a flag (`diversity-decomp analyze --help`). To look at
a few pairs only:

```bash
diversity-decomp analyze --cells cells.csv --out results/pairs \
    --pairs "CD4 T cell,CD8 T cell;CD163 macrophage,CD8 T cell" --quadrat 75
```

Output directory:

| File | Content |
|---|---|
| `pair_support.csv` | every candidate pair with eligible images per group, patients, and whether it met the support rule; unsupported pairs are reported, not silently dropped |
| `pair_tables.csv` | one row per eligible image and pair: counts, log mediators, number of quadrats, local-diversity summaries, Hill alpha/gamma/beta, permutation mean and SD, excess beta, z-score, Monte Carlo p |
| `decomposition_calibrated.csv` | per pair: total contrast in excess beta with 95% interval and BY q; abundance-mediated pathway (and its two parts, pair total and balance) with interval and q; organization-associated pathway with interval and q; proportion mediated; suppression flag; reconstruction error |
| `decomposition_raw.csv` | the same for uncalibrated Hill beta (descriptive secondary outcome) |
| `settings.json` | every rule used, the group coding, and the pair counts |

The console prints the calibrated results sorted by total q-value.

## Quick start: Python

```python
import pandas as pd
from diversity_decomp import build_all_pair_tables, fit_decomposition, add_by_qvalues
from diversity_decomp.core import encode_pathology

cells = encode_pathology(pd.read_csv("data/IPMN1_PDAC2_data_cleaned.csv"))

# per-image, pair-specific outcomes with fixed-position calibration
rows, support = build_all_pair_tables(
    cells, quadrat_size=100.0, min_cells_each=10, min_cells_per_quadrat=3,
    min_quadrats=8, min_images_per_group=10, n_label_permutations=99,
)

# one decomposition per supported pair, then BY q-values by hypothesis family
fits = [fit_decomposition(t, outcome="hill_beta_excess", n_boot=999, seed=k)
        for k, (_, t) in enumerate(rows.groupby("cell_pair"))]
results = add_by_qvalues(pd.DataFrame(fits))
print(results[["cell_pair", "total_effect", "total_ci_low", "total_ci_high", "total_q_by",
               "abundance_component", "abundance_q_by", "adjusted_residual", "residual_q_by"]])
```

`build_pair_table(cells, "A", "B", ...)` does the same for one pair, and
`hill_partition(count_a, count_b)` returns alpha, gamma, beta and the turnover
fraction from two vectors of quadrat counts.

## What the numbers mean

- `hill_beta_diversity` ranges from 1 (every quadrat looks like the whole
  image) to 2 (quadrats are homogeneous). Homogeneous occupied quadrats are
  kept with entropy zero; empty quadrats do not count.
- `hill_beta_excess` is observed beta minus the mean beta over label
  permutations at the same positions and counts. Zero means "as differentiated
  as random labels at this abundance", positive means more, negative means less.
- `total_effect` is the group-1-minus-group-0 difference in the outcome from a
  patient-cluster-robust linear fit. `abundance_component` is
  `a1*b1 + a2*b2` through the two mediators, log(1 + N_A + N_B) and
  log((N_A + 0.5)/(N_B + 0.5)); `adjusted_residual` is the pathology coefficient
  at fixed mediators. They sum to `total_effect` exactly (`reconstruction_error`).
- `proportion_abundance` is `abundance_component / total_effect`; when the two
  components have opposite signs (`suppression = True`) it is negative or above
  one, and the components should be read instead.
- Three q-value families (`total_q_by`, `abundance_q_by`, `residual_q_by`) are
  corrected separately with Benjamini--Yekutieli, which is valid under the
  dependence created by overlapping pairs and shared patients.

What the numbers do not mean: excess beta is not a measure of cell-to-cell
contact or attraction (it is blind to arrangement inside a quadrat), and the
decomposition is mediation evidence under stated assumptions (no unmeasured
confounding of the mediator--outcome relation, linearity, no exposure--mediator
interaction), not a causal result on its own.

## Sensitivity analyses

Scale and grid origin are part of the estimand. Rerun with `--quadrat 50 75 100
125 150` in turn and with `--grid-offset 0.5`, and report whether the sign and
the q-value of the primary contrast persist. The manuscript does this in
`analysis/run_revised_analyses.py`.

## Reproducing the manuscript

`analysis/README.md` lists the seven scripts in order with what each writes.
The simulation and calibration experiments need no data; the cohort analyses
need the two cell tables in `data/`. The competitor study (squidpy, SPIAT,
spicyR on the same simulated images) has a Python stage, a sharded R stage and
a summary stage. Its result tables are in
`revision_outputs/competitor_simulation_{replicates,summary}.csv` and the
figure in `revision_outputs/figures/figure_9_competitor_simulation.png`.
Detection rate of the group contrast (p < 0.05) by scenario:

| Per-image statistic | Null | Abundance only | Organization only | Mixed | Abundance shift, shared organization |
|---|---|---|---|---|---|
| Calibrated excess beta (this package) | 0.06 | 0.06 | 1.00 | 1.00 | 0.19 |
| Raw Hill beta | 0.08 | 1.00 | 1.00 | 1.00 | 0.93 |
| squidpy enrichment z, 30 um | 0.05 | 0.03 | 1.00 | 1.00 | 1.00 |
| squidpy enrichment z, 100 um | 0.06 | 0.06 | 1.00 | 1.00 | 1.00 |
| SPIAT entropy prevalence (40 reps) | 0.05 | 1.00 | 1.00 | 1.00 | 1.00 |
| SPIAT entropy Moran's I (40 reps) | 0.08 | 0.05 | 1.00 | 1.00 | 1.00 |
| SPIAT mean entropy (40 reps) | 0.05 | 1.00 | 1.00 | 1.00 | 1.00 |
| spicyR (end to end) | 0.07 | 0.06 | 0.25 | 0.31 | 0.09 |

The null, abundance-only and shared-organization scenarios contain no
organizational difference (target 0.05); the other two contain one (target 1).
The 0.19 rate of the calibrated statistic in the shared-organization scenario is
above nominal: the mean group coefficient there is 0.006, about 3% of the 0.187
produced by a true organizational change, and reflects a small dependence of
excess beta on pair composition under a fixed placement rule.

## Citation

See `CITATION.cff`.

## License

MIT; see `LICENSE`.
