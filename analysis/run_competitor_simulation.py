"""Competitor simulation: our calibrated Hill beta versus squidpy, SPIAT and spicyR.

Stage 1 (this script, Python): regenerate the simulated datasets with the same
seeds as ``run_simulation.py`` (four original scenarios) plus one new scenario,
compute our per-image outcomes and the squidpy neighbourhood-enrichment z-score
for the A--B pair, write each dataset to CSV for the R competitors, and write
``revision_outputs/competitor_per_image.csv``.

Stage 2 (``run_competitor_r.R``): SPIAT grid entropy summaries per image and
spicyR end-to-end tests per dataset.

Stage 3 (``summarize_competitor_simulation.py``): merge, fit the same
patient-cluster-robust two-group model to every per-image outcome, and tabulate
detection rates by scenario.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diversity_decomp import build_pair_table  # noqa: E402

OUT = ROOT / "revision_outputs"
SCENARIOS = ("null", "abundance", "organization", "mixed", "shared_organization")
N_REPLICATES = 100
N_IMAGES_PER_GROUP = 30
AREA = 1000.0
QUADRAT_SIZE = 100.0
SQUIDPY_RADII = (30.0, 100.0)
SQUIDPY_PERMS = 199


def _coordinates(rng: np.random.Generator, n: int, pattern: str) -> tuple[np.ndarray, np.ndarray]:
    if pattern == "uniform":
        return rng.uniform(0, AREA, n), rng.uniform(0, AREA, n)
    if pattern == "left_half":
        return rng.uniform(0, AREA / 2, n), rng.uniform(0, AREA, n)
    raise ValueError(pattern)


def simulate_dataset(scenario: str, seed: int) -> pd.DataFrame:
    """Identical to run_simulation.simulate_dataset for the four original scenarios.

    ``shared_organization``: type B is confined to the left half of the field in
    both groups (same organization), and the second group has twice as many B
    cells (abundance shift only).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for pathology in (0, 1):
        for patient in range(N_IMAGES_PER_GROUP):
            n_a = int(rng.poisson(300))
            n_b = int(rng.poisson(300))
            b_pattern = "uniform"
            if pathology == 1 and scenario in {"abundance", "mixed", "shared_organization"}:
                n_b = int(rng.poisson(600))
            if pathology == 1 and scenario in {"organization", "mixed"}:
                b_pattern = "left_half"
            if scenario == "shared_organization":
                b_pattern = "left_half"
            ax, ay = _coordinates(rng, n_a, "uniform")
            bx, by = _coordinates(rng, n_b, b_pattern)
            patient_id = f"g{pathology}_p{patient}"
            image_id = f"{patient_id}_i"
            rows.extend(
                {"pathology": pathology, "patient": patient_id, "img": image_id, "X": x, "Y": y, "type": "A"}
                for x, y in zip(ax, ay)
            )
            rows.extend(
                {"pathology": pathology, "patient": patient_id, "img": image_id, "X": x, "Y": y, "type": "B"}
                for x, y in zip(bx, by)
            )
    return pd.DataFrame(rows)


def squidpy_pair_zscores(image: pd.DataFrame, seed: int) -> dict[str, float]:
    """Neighbourhood-enrichment z-score of the A--B pair at each radius."""
    import logging

    import anndata as ad
    import squidpy as sq

    warnings.filterwarnings("ignore")
    logging.getLogger("squidpy").setLevel(logging.ERROR)
    xy = image[["X", "Y"]].to_numpy(float)
    labels = pd.Categorical(image["type"].to_numpy(), categories=["A", "B"])
    out: dict[str, float] = {}
    for radius in SQUIDPY_RADII:
        adata = ad.AnnData(X=np.zeros((len(image), 1)), obs=pd.DataFrame({"ct": labels}), obsm={"spatial": xy})
        sq.gr.spatial_neighbors(adata, coord_type="generic", radius=float(radius), delaunay=False)
        sq.gr.nhood_enrichment(
            adata, cluster_key="ct", n_perms=SQUIDPY_PERMS, seed=seed, show_progress_bar=False, numba_parallel=False
        )
        z = np.asarray(adata.uns["ct_nhood_enrichment"]["zscore"])
        count = np.asarray(adata.uns["ct_nhood_enrichment"]["count"])
        tag = f"r{int(radius)}"
        out[f"sq_z_{tag}"] = float(z[0, 1])
        out[f"sq_count_{tag}"] = float(count[0, 1])
    return out


def run_replicate(scenario: str, replicate: int, cells_dir: Path) -> pd.DataFrame:
    seed = 100000 + replicate + 1000 * SCENARIOS.index(scenario)
    cells = simulate_dataset(scenario, seed=seed)
    cells_path = cells_dir / f"{scenario}_{replicate:03d}.csv"
    cells.to_csv(cells_path, index=False)
    table = build_pair_table(
        cells,
        "A",
        "B",
        quadrat_size=QUADRAT_SIZE,
        min_cells_each=10,
        min_cells_per_quadrat=3,
        min_quadrats=8,
        n_label_permutations=99,
        permutation_seed=300000 + replicate,
    )
    extra = []
    for k, (img, image) in enumerate(cells.groupby("img", sort=False)):
        extra.append({"img": img, **squidpy_pair_zscores(image, seed=900000 + 100 * replicate + k)})
    table = table.merge(pd.DataFrame(extra), on="img", how="left")
    table.insert(0, "replicate", replicate)
    table.insert(0, "scenario", scenario)
    return table


def _worker(args: tuple[str, int, str]) -> pd.DataFrame:
    scenario, replicate, cells_dir = args
    return run_replicate(scenario, replicate, Path(cells_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells-dir", required=True, help="Directory for per-dataset CSVs read by the R stage")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    parser.add_argument("--replicates", type=int, default=N_REPLICATES)
    args = parser.parse_args()
    cells_dir = Path(args.cells_dir)
    cells_dir.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)

    jobs = [(s, r, str(cells_dir)) for s in SCENARIOS for r in range(args.replicates)]
    tables: list[pd.DataFrame] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for fut in as_completed(futures):
            tables.append(fut.result())
            done += 1
            if done % 25 == 0:
                print(f"{done}/{len(jobs)} replicates done", flush=True)
    per_image = pd.concat(tables, ignore_index=True).sort_values(["scenario", "replicate", "img"])
    per_image.to_csv(OUT / "competitor_per_image.csv", index=False)
    print(f"wrote {len(per_image):,} image rows to competitor_per_image.csv")


if __name__ == "__main__":
    main()
