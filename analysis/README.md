# Analysis scripts

These scripts reproduce every number and figure in the manuscript. All paths
are relative to the repository root; run them from there with the project
Python environment (`pip install -e ".[figures,competitors]"`).

| Order | Script | What it produces |
|---|---|---|
| 1 | `run_metric_calibration.py` | `revision_outputs/metric_calibration_{replicates,summary}.csv`: null centering, rejection and monotonicity of excess Hill beta over composition, cell count, quadrat size and differentiation strength (27 design cells x 30 replicates, 49 permutations). |
| 2 | `run_simulation.py` | `revision_outputs/simulation_{replicates,summary}.csv`: the four-scenario two-group simulation (null, abundance only, organization only, mixed; 100 replicates, 30 images per group). |
| 3 | `run_revised_analyses.py` | All CRC and pancreatic results: primary decompositions (raw and calibrated), pair support, scale sensitivity (50 to 150 um), half-grid-origin sensitivity, and the alternative-summary comparison. Needs the two cell tables in `data/`. |
| 4 | `make_revision_figures.py` | `revision_outputs/figures/figure_*.png` (main and supplementary figures). |
| 5 | `run_competitor_simulation.py --cells-dir <scratch> --workers 12` | Python stage of the competitor study: regenerates the simulated datasets (same seeds as step 2 plus the "shared organization" scenario), computes our outcomes and squidpy neighbourhood-enrichment z-scores, writes one CSV per dataset to `<scratch>` and `revision_outputs/competitor_per_image.csv`. |
| 6 | `Rscript run_competitor_r.R <scratch> <r_out> 100 <shard> <n_shards> [spiat_max_rep] [tag]` | R stage: SPIAT grid-entropy summaries per image (about 8 s per image, so optionally limited to replicates below `spiat_max_rep`) and spicyR end-to-end tests per dataset (fast, all replicates). Run several shards in parallel as separate processes (about 1.4 GB RAM each; 8 at once on a 32 GB machine). Resumable: datasets present in any spicyR shard file are skipped. |
| 7 | `summarize_competitor_simulation.py <r_out>` | Common two-group test for every per-image outcome, `revision_outputs/competitor_simulation_{replicates,summary}.csv` and `figures/figure_9_competitor_simulation.png`. |

R requirements for step 6: R >= 4.3 with Bioconductor packages `spicyR`,
`SPIAT`, `SpatialExperiment` and CRAN package `elsa`
(`BiocManager::install(c("spicyR", "SPIAT")); install.packages("elsa")`).

Steps 1, 2, 5 and 7 need no data. Step 3 needs the cell tables described in
`data/README.md`.
