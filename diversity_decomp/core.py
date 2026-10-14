"""Core estimands and inference for spatial diversity heterogeneity.

The decomposition implemented here is descriptive.  It partitions the fitted
pathology coefficient into a component associated with fitted changes in two
log cell counts and the pathology coefficient remaining after count adjustment.
It does not identify natural direct or indirect causal effects.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable
import zlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


REQUIRED_COLUMNS = {"pathology", "patient", "img", "X", "Y", "type"}


def validate_cells(cells: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(cells.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if cells[["X", "Y"]].isna().any().any():
        raise ValueError("Coordinates contain missing values")


def encode_pathology(cells: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with pathology encoded 0/1 in sorted source order."""
    validate_cells(cells)
    out = cells.copy()
    values = sorted(out["pathology"].dropna().unique().tolist())
    if len(values) != 2:
        raise ValueError("Exactly two pathology groups are required")
    mapping = {values[0]: 0, values[1]: 1}
    out["pathology_source"] = out["pathology"]
    out["pathology"] = out["pathology"].map(mapping).astype(int)
    return out


def normalized_binary_shannon(count_a: np.ndarray, count_b: np.ndarray) -> np.ndarray:
    """Binary Shannon diversity divided by log(2), with pure quadrats equal 0."""
    a = np.asarray(count_a, dtype=float)
    b = np.asarray(count_b, dtype=float)
    total = a + b
    out = np.zeros_like(total, dtype=float)
    valid = total > 0
    for count in (a, b):
        p = np.divide(count, total, out=np.zeros_like(total), where=valid)
        positive = p > 0
        out[positive] -= p[positive] * np.log(p[positive]) / np.log(2.0)
    return out


def hill_partition(count_a: np.ndarray, count_b: np.ndarray) -> dict[str, float]:
    """Order-1 Hill alpha, gamma, and multiplicative beta diversity.

    Quadrat weights are proportional to their pair-cell totals.  Beta is the
    effective number of distinct quadrat communities and satisfies
    ``alpha * beta = gamma``.
    """
    a = np.asarray(count_a, dtype=float)
    b = np.asarray(count_b, dtype=float)
    totals = a + b
    if totals.sum() <= 0:
        raise ValueError("At least one pair cell is required")
    weights = totals / totals.sum()
    h_normalized = normalized_binary_shannon(a, b)
    h_local = h_normalized * np.log(2.0)
    alpha = float(np.exp(np.sum(weights * h_local)))
    pooled = np.array([a.sum(), b.sum()], dtype=float)
    pooled_p = pooled / pooled.sum()
    positive = pooled_p > 0
    gamma = float(np.exp(-np.sum(pooled_p[positive] * np.log(pooled_p[positive]))))
    beta = float(gamma / alpha)
    turnover = float((beta - 1.0) / (gamma - 1.0)) if gamma > 1.0 + 1e-10 else np.nan
    return {
        "hill_alpha_diversity": alpha,
        "hill_gamma_diversity": gamma,
        "hill_beta_diversity": beta,
        "hill_turnover_fraction": turnover,
    }


def _permutation_calibration(
    quadrat_codes: np.ndarray,
    n_a: int,
    n_b: int,
    observed_beta: float,
    n_permutations: int,
    seed: int,
) -> dict[str, float]:
    if n_permutations <= 0:
        return {
            "permutation_beta_mean": np.nan,
            "permutation_beta_sd": np.nan,
            "hill_beta_excess": np.nan,
            "hill_beta_z": np.nan,
            "hill_beta_permutation_p": np.nan,
        }
    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.ones(n_a, dtype=np.int8), np.zeros(n_b, dtype=np.int8)])
    n_quadrats = int(quadrat_codes.max()) + 1
    null = np.empty(n_permutations, dtype=float)
    for index in range(n_permutations):
        rng.shuffle(labels)
        a = np.bincount(quadrat_codes, weights=labels, minlength=n_quadrats)
        total = np.bincount(quadrat_codes, minlength=n_quadrats)
        b = total - a
        null[index] = hill_partition(a, b)["hill_beta_diversity"]
    null_mean = float(null.mean())
    null_sd = float(null.std(ddof=1)) if n_permutations > 1 else np.nan
    excess = float(observed_beta - null_mean)
    z_score = float(excess / null_sd) if null_sd > 1e-12 else np.nan
    tail = (np.sum(np.abs(null - null_mean) >= abs(excess)) + 1) / (n_permutations + 1)
    return {
        "permutation_beta_mean": null_mean,
        "permutation_beta_sd": null_sd,
        "hill_beta_excess": excess,
        "hill_beta_z": z_score,
        "hill_beta_permutation_p": float(tail),
    }


def _pair_metrics_for_image(
    image: pd.DataFrame,
    cell_a: str,
    cell_b: str,
    quadrat_size: float,
    min_cells_per_quadrat: int,
    grid_offset_fraction: float,
    n_label_permutations: int,
    permutation_seed: int,
) -> dict[str, float] | None:
    pair = image.loc[image["type"].isin([cell_a, cell_b]), ["X", "Y", "type"]].copy()
    if pair.empty:
        return None
    count_a = int((pair["type"] == cell_a).sum())
    count_b = int((pair["type"] == cell_b).sum())
    if count_a == 0 or count_b == 0:
        return None

    offset = quadrat_size * grid_offset_fraction
    pair["qx"] = np.floor((pair["X"].astype(float) - offset) / quadrat_size).astype(int)
    pair["qy"] = np.floor((pair["Y"].astype(float) - offset) / quadrat_size).astype(int)
    quadrat_index = pd.MultiIndex.from_arrays([pair["qx"], pair["qy"]])
    pair["quadrat_code"] = pd.factorize(quadrat_index)[0]
    counts = pair.groupby(["quadrat_code", "type"], observed=True).size().unstack(fill_value=0)
    a = counts[cell_a].to_numpy() if cell_a in counts else np.zeros(len(counts))
    b = counts[cell_b].to_numpy() if cell_b in counts else np.zeros(len(counts))
    keep = (a + b) >= min_cells_per_quadrat
    kept_codes = np.flatnonzero(keep)
    code_map = np.full(len(counts), -1, dtype=int)
    code_map[kept_codes] = np.arange(len(kept_codes))
    pair_codes = code_map[pair["quadrat_code"].to_numpy()]
    included_cells = pair_codes >= 0
    pair_codes = pair_codes[included_cells]
    included_types = pair.loc[included_cells, "type"].to_numpy()
    a, b = a[keep], b[keep]
    if len(a) < 2:
        return None
    h = normalized_binary_shannon(a, b)
    q25, q75 = np.quantile(h, [0.25, 0.75])
    mean_h = float(h.mean())
    sd_h = float(h.std(ddof=1))
    hill = hill_partition(a, b)
    calibration = _permutation_calibration(
        pair_codes,
        int((included_types == cell_a).sum()),
        int((included_types == cell_b).sum()),
        hill["hill_beta_diversity"],
        n_label_permutations,
        permutation_seed,
    )
    return {
        "count_a": count_a,
        "count_b": count_b,
        "log_count_a": float(np.log1p(count_a)),
        "log_count_b": float(np.log1p(count_b)),
        "n_pair_cells": count_a + count_b,
        "log_pair_cells": float(np.log1p(count_a + count_b)),
        "log_count_ratio": float(np.log((count_a + 0.5) / (count_b + 0.5))),
        "n_quadrats": int(len(h)),
        "n_mixed_quadrats": int((h > 0).sum()),
        "fraction_mixed_quadrats": float((h > 0).mean()),
        "mean_local_diversity": mean_h,
        "sd_local_diversity": sd_h,
        "cv_local_diversity": float(sd_h / mean_h) if mean_h > 1e-8 else np.nan,
        "iqr_local_diversity": float(q75 - q25),
        "range_local_diversity": float(h.max() - h.min()),
        **hill,
        **calibration,
    }


def build_pair_table(
    cells: pd.DataFrame,
    cell_a: str,
    cell_b: str,
    quadrat_size: float = 100.0,
    min_cells_each: int = 10,
    min_cells_per_quadrat: int = 3,
    min_quadrats: int = 8,
    grid_offset_fraction: float = 0.0,
    n_label_permutations: int = 0,
    permutation_seed: int = 20260811,
) -> pd.DataFrame:
    """Create one pair-specific outcome row per eligible image."""
    validate_cells(cells)
    records: list[dict[str, object]] = []
    for (patient, image_id), image in cells.groupby(["patient", "img"], sort=False):
        image_seed = (
            permutation_seed
            + zlib.crc32(f"{patient}|{image_id}|{cell_a}|{cell_b}|{quadrat_size}|{grid_offset_fraction}".encode("utf-8"))
        ) % (2**32 - 1)
        metrics = _pair_metrics_for_image(
            image, cell_a, cell_b, quadrat_size, min_cells_per_quadrat,
            grid_offset_fraction, n_label_permutations, image_seed,
        )
        if metrics is None:
            continue
        if metrics["count_a"] < min_cells_each or metrics["count_b"] < min_cells_each:
            continue
        if metrics["n_quadrats"] < min_quadrats:
            continue
        records.append(
            {
                "patient": patient,
                "img": image_id,
                "pathology": int(image["pathology"].iloc[0]),
                "cell_a": cell_a,
                "cell_b": cell_b,
                "cell_pair": f"{cell_a} × {cell_b}",
                "quadrat_size": float(quadrat_size),
                "grid_offset_fraction": float(grid_offset_fraction),
                **metrics,
            }
        )
    return pd.DataFrame.from_records(records)


def build_all_pair_tables(
    cells: pd.DataFrame,
    quadrat_size: float = 100.0,
    min_cells_each: int = 10,
    min_cells_per_quadrat: int = 3,
    min_quadrats: int = 8,
    min_images_per_group: int = 10,
    grid_offset_fraction: float = 0.0,
    pairs: Iterable[tuple[str, str]] | None = None,
    n_label_permutations: int = 0,
    permutation_seed: int = 20260811,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build tables and return both eligible rows and a complete support audit."""
    cell_types = sorted(cells["type"].dropna().unique().tolist())
    selected_pairs = list(pairs) if pairs is not None else list(combinations(cell_types, 2))
    tables: list[pd.DataFrame] = []
    support: list[dict[str, object]] = []
    for a, b in selected_pairs:
        tab = build_pair_table(
            cells, a, b, quadrat_size, min_cells_each, min_cells_per_quadrat,
            min_quadrats, grid_offset_fraction, n_label_permutations,
            permutation_seed,
        )
        n0 = int((tab["pathology"] == 0).sum()) if not tab.empty else 0
        n1 = int((tab["pathology"] == 1).sum()) if not tab.empty else 0
        patients = int(tab["patient"].nunique()) if not tab.empty else 0
        eligible = n0 >= min_images_per_group and n1 >= min_images_per_group
        support.append(
            {
                "cell_a": a,
                "cell_b": b,
                "cell_pair": f"{a} × {b}",
                "n_group_0": n0,
                "n_group_1": n1,
                "n_images": len(tab),
                "n_patients": patients,
                "eligible": eligible,
            }
        )
        if eligible:
            tables.append(tab)
    rows = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return rows, pd.DataFrame.from_records(support)


def _cluster_fit(y: np.ndarray, x: np.ndarray, clusters: np.ndarray):
    model = sm.OLS(y, sm.add_constant(x, has_constant="add"))
    if len(np.unique(clusters)) >= 2:
        return model.fit(cov_type="cluster", cov_kwds={"groups": clusters})
    return model.fit()


def _coef(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(x)), x])
    return np.linalg.lstsq(design, y, rcond=None)[0]


def _bootstrap_p(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    positive = (np.sum(values >= 0) + 1) / (len(values) + 1)
    negative = (np.sum(values <= 0) + 1) / (len(values) + 1)
    return float(min(1.0, 2.0 * min(positive, negative)))


def fit_decomposition(
    table: pd.DataFrame,
    outcome: str = "sd_local_diversity",
    n_boot: int = 999,
    seed: int = 20260811,
) -> dict[str, object]:
    """Fit the descriptive count decomposition with a patient bootstrap."""
    needed = {outcome, "pathology", "log_pair_cells", "log_count_ratio", "patient"}
    missing = needed.difference(table.columns)
    if missing:
        raise ValueError(f"Pair table missing {sorted(missing)}")
    d = table.dropna(subset=list(needed)).copy()
    y = d[outcome].to_numpy(float)
    pathology = d["pathology"].to_numpy(float)
    # Pair total and log count ratio encode the same two abundance dimensions as
    # separate counts while reducing their otherwise severe collinearity.
    m = d[["log_pair_cells", "log_count_ratio"]].to_numpy(float)
    clusters = d["patient"].astype(str).to_numpy()

    total_fit = _cluster_fit(y, pathology[:, None], clusters)
    full_x = np.column_stack([pathology, m])
    full_fit = _cluster_fit(y, full_x, clusters)
    alpha_a = _coef(m[:, 0], pathology[:, None])[1]
    alpha_b = _coef(m[:, 1], pathology[:, None])[1]
    beta_a, beta_b = full_fit.params[2], full_fit.params[3]
    total = float(total_fit.params[1])
    residual = float(full_fit.params[1])
    abundance_total_count = float(alpha_a * beta_a)
    abundance_balance = float(alpha_b * beta_b)
    abundance = abundance_total_count + abundance_balance

    rng = np.random.default_rng(seed)
    patient_values = pd.unique(clusters)
    boot_total: list[float] = []
    boot_residual: list[float] = []
    boot_abundance: list[float] = []
    patient_indices = {p: np.flatnonzero(clusters == p) for p in patient_values}
    for _ in range(n_boot):
        drawn = rng.choice(patient_values, size=len(patient_values), replace=True)
        idx = np.concatenate([patient_indices[p] for p in drawn])
        if len(np.unique(pathology[idx])) < 2:
            continue
        try:
            c = _coef(y[idx], pathology[idx, None])[1]
            full = _coef(y[idx], np.column_stack([pathology[idx], m[idx]]))
            aa = _coef(m[idx, 0], pathology[idx, None])[1]
            ab = _coef(m[idx, 1], pathology[idx, None])[1]
            direct = full[1]
            via = aa * full[2] + ab * full[3]
            boot_total.append(float(c))
            boot_residual.append(float(direct))
            boot_abundance.append(float(via))
        except np.linalg.LinAlgError:
            continue

    def interval(values: list[float]) -> tuple[float, float]:
        arr = np.asarray(values, dtype=float)
        return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

    abundance_ci = interval(boot_abundance)
    total_ci = interval(boot_total)
    residual_ci = interval(boot_residual)
    return {
        "cell_pair": d["cell_pair"].iloc[0] if "cell_pair" in d else "",
        "outcome": outcome,
        "n_images": len(d),
        "n_patients": int(d["patient"].nunique()),
        "n_group_0": int((d["pathology"] == 0).sum()),
        "n_group_1": int((d["pathology"] == 1).sum()),
        "median_count_a": float(d["count_a"].median()),
        "median_count_b": float(d["count_b"].median()),
        "total_effect": total,
        "total_se": float(total_fit.bse[1]),
        "total_p": float(total_fit.pvalues[1]),
        "total_ci_low": total_ci[0],
        "total_ci_high": total_ci[1],
        "abundance_component_total_count": abundance_total_count,
        "abundance_component_count_balance": abundance_balance,
        "abundance_component": abundance,
        "abundance_p": _bootstrap_p(np.asarray(boot_abundance)),
        "abundance_ci_low": abundance_ci[0],
        "abundance_ci_high": abundance_ci[1],
        "adjusted_residual": residual,
        "residual_se": float(full_fit.bse[1]),
        "residual_p": float(full_fit.pvalues[1]),
        "residual_ci_low": residual_ci[0],
        "residual_ci_high": residual_ci[1],
        "reconstruction_error": float(total - abundance - residual),
        "suppression": bool(np.sign(abundance) != np.sign(residual) and abs(abundance) > 1e-12 and abs(residual) > 1e-12),
        "proportion_abundance": float(abundance / total) if abs(total) > 1e-10 else np.nan,
        "bootstrap_successes": len(boot_abundance),
    }


def add_by_qvalues(results: pd.DataFrame) -> pd.DataFrame:
    """Add Benjamini--Yekutieli q values independently by hypothesis family."""
    out = results.copy()
    for prefix, p_col in (
        ("total", "total_p"),
        ("abundance", "abundance_p"),
        ("residual", "residual_p"),
    ):
        p = out[p_col].astype(float).fillna(1.0).to_numpy()
        out[f"{prefix}_q_by"] = multipletests(p, method="fdr_by")[1]
    return out
