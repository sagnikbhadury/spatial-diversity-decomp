# Literature basis for diversity-heterogeneity calibration

Search performed: 2026-08-11

## Decision

The revised primary spatial heterogeneity measure should be order-1 Hill beta
diversity across quadrats, not the coefficient of variation or standard
deviation of raw Shannon entropies. For each image and cell pair:

1. calculate abundance-weighted local Shannon entropy in each occupied quadrat;
2. exponentiate the weighted mean local entropy to obtain Hill alpha diversity;
3. exponentiate pooled entropy to obtain Hill gamma diversity;
4. calculate multiplicative beta diversity as `gamma / alpha`;
5. calibrate beta diversity by permuting A/B labels over the fixed pair-cell
   positions while preserving the image-specific counts;
6. report observed beta, the permutation expectation, excess beta, and the
   standardized permutation score.

For two lineages, beta is bounded between 1 and 2 and is interpretable as the
effective number of distinct quadrat communities. Excess beta is zero under the
image-specific random-label reference, positive for greater-than-expected
spatial differentiation, and negative for greater-than-expected local mixing.

## Primary methodological sources

- Jost L. *Entropy and diversity*. Oikos. 2006;113:363--375.
  https://doi.org/10.1111/j.2006.0030-1299.14714.x
  Raw entropy is not itself a diversity; exponentiating Shannon entropy gives an
  effective number with an interpretable scale.
- Jost L. *Partitioning diversity into independent alpha and beta components*.
  Ecology. 2007;88:2427--2439. https://doi.org/10.1890/06-1736.1
  Multiplicative Hill partitioning yields `alpha * beta = gamma`, and beta is the
  effective number of distinct communities.
- Chao A, Jost L. *Coverage-based rarefaction and extrapolation: standardizing
  samples by completeness rather than size*. Ecology. 2012;93:2533--2547.
  https://doi.org/10.1890/11-1952.1
  Diversity comparisons require attention to unequal sampling completeness.
  In this project, minimum pair counts and occupied-quadrat rules address severe
  undersampling, while fixed-count permutations calibrate remaining finite-count
  effects.
- Levy-Jurgenson A, Tekpli X, Yakhini Z. *Assessing heterogeneity in spatial data
  using the HTA index with applications to spatial transcriptomics and imaging*.
  Bioinformatics. 2021;37:3796--3804.
  https://doi.org/10.1093/bioinformatics/btab569
  This provides direct precedent for normalized Shannon-derived local
  heterogeneity summaries in spatial molecular data, while also motivating an
  explicit distinction between local and whole-sample heterogeneity.
- Myllymaki M, Mrkvicka T, Grabarnik P, Seijo H, Hahn U. *Global envelope tests
  for spatial processes*. JRSS B. 2017;79:381--404.
  https://doi.org/10.1111/rssb.12172
  Monte Carlo reference patterns and rank/envelope ideas provide the spatial
  null-model foundation. This project uses a scalar fixed-position random-label
  calibration rather than a functional global envelope.
- Heikkila EJ, Hu L. *Adjusting spatial-entropy measures for scale and resolution
  effects*. Environment and Planning B. 2006;33:399--412.
  https://doi.org/10.1068/b31126
  Spatial entropy depends on resolution, supporting prespecified scale and
  multiscale sensitivity rather than selecting the scale with most discoveries.

## Consequences for interpretation

- Raw beta diversity remains dependent on the pooled A:B balance and finite
  number of cells. It is not called a count-independent architectural effect.
- Fixed-label permutation conditions on observed pair locations and counts but
  tests random labeling; it does not establish a biological mechanism.
- A single quadrat size cannot identify a unique biological scale. Results are
  shown over a prespecified grid of sizes and under a half-cell grid shift.
- Calibration must be evaluated across global A:B ratios, total cell counts,
  spatial differentiation strengths, and quadrat sizes. The script
  `analysis/run_metric_calibration.py` performs this experiment.
- Mean local diversity, alpha, gamma, beta, and calibrated excess are retained
  in output tables so no single summary hides the underlying diversity pattern.

