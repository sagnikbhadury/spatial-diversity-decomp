import numpy as np
import pandas as pd

from diversity_decomp.core import (
    build_pair_table,
    fit_decomposition,
    hill_partition,
    normalized_binary_shannon,
)


def test_normalized_binary_shannon_keeps_pure_quadrats_at_zero():
    got = normalized_binary_shannon(np.array([5, 5, 0]), np.array([0, 5, 5]))
    assert np.allclose(got, [0.0, 1.0, 0.0])


def test_hill_beta_has_effective_community_interpretation():
    uniformly_mixed = hill_partition(np.array([5, 5]), np.array([5, 5]))
    segregated = hill_partition(np.array([10, 0]), np.array([0, 10]))
    assert np.isclose(uniformly_mixed["hill_beta_diversity"], 1.0)
    assert np.isclose(segregated["hill_beta_diversity"], 2.0)
    assert np.isclose(segregated["hill_alpha_diversity"] * segregated["hill_beta_diversity"], segregated["hill_gamma_diversity"])


def test_pair_table_is_pair_specific_and_includes_homogeneous_quadrats():
    rows = []
    for qx, types in enumerate((["A"] * 4, ["A", "A", "B", "B"], ["B"] * 4)):
        for j, cell_type in enumerate(types):
            rows.append({"pathology": 0, "patient": "p1", "img": "i1", "X": qx * 100 + j, "Y": 1, "type": cell_type})
    cells = pd.DataFrame(rows)
    tab = build_pair_table(cells, "A", "B", quadrat_size=100, min_cells_each=1, min_cells_per_quadrat=3, min_quadrats=3)
    assert len(tab) == 1
    assert tab.loc[0, "n_quadrats"] == 3
    assert np.isclose(tab.loc[0, "mean_local_diversity"], 1 / 3)
    assert tab.loc[0, "sd_local_diversity"] > 0


def test_fitted_identity_reconstructs_total_effect():
    rng = np.random.default_rng(4)
    rows = []
    for pathology in (0, 1):
        for patient in range(20):
            m1 = rng.normal(pathology, 0.5)
            m2 = rng.normal(-0.5 * pathology, 0.5)
            y = 0.3 * pathology + 0.2 * m1 - 0.1 * m2 + rng.normal(0, 0.1)
            rows.append({"cell_pair": "A × B", "patient": f"{pathology}_{patient}", "pathology": pathology, "log_pair_cells": m1, "log_count_ratio": m2, "count_a": 10, "count_b": 10, "sd_local_diversity": y})
    result = fit_decomposition(pd.DataFrame(rows), n_boot=49, seed=2)
    assert abs(result["reconstruction_error"]) < 1e-10
