"""Generate readable main and appendix figures for the revised manuscript."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diversity_decomp import normalized_binary_shannon
from diversity_decomp.core import encode_pathology


OUT = ROOT / "revision_outputs"
FIG = OUT / "figures"
DATA = ROOT / "data"
COLORS = {"A": "#2F6B9A", "B": "#D95F4C", "raw": "#7A7A7A", "cal": "#2D8C73", "count": "#E69F00", "resid": "#386CB0"}


def setup() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_metric_definition() -> None:
    rng = np.random.default_rng(8)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), constrained_layout=True)
    configs = [
        ("Locally mixed", lambda n: rng.integers(0, 2, n), "beta near 1"),
        ("Spatially differentiated", lambda n: np.repeat([0, 1], n // 2), "beta toward 2"),
        ("Random-label reference", lambda n: rng.permutation(np.repeat([0, 1], n // 2)), "excess beta = observed - null mean"),
    ]
    grid = 10
    for ax, (title, label_fn, subtitle) in zip(axes, configs):
        labels = label_fn(grid * grid)
        x, y = np.meshgrid(np.arange(grid), np.arange(grid))
        ax.scatter(x.ravel()[labels == 0], y.ravel()[labels == 0], s=28, color=COLORS["A"], label="Type A")
        ax.scatter(x.ravel()[labels == 1], y.ravel()[labels == 1], s=28, color=COLORS["B"], label="Type B")
        for k in range(0, grid + 1, 2):
            ax.axhline(k - 0.5, color="0.75", lw=0.7)
            ax.axvline(k - 0.5, color="0.75", lw=0.7)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(subtitle)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Hill partition and fixed-position calibration", y=1.14, fontsize=14, fontweight="bold")
    save(fig, "figure_1_metric_definition.png")


def figure_calibration() -> None:
    d = pd.read_csv(OUT / "metric_calibration_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ratio, group in d.groupby("target_a_fraction"):
        curve = group.groupby("spatial_strength")["excess_mean"].mean()
        axes[0].plot(curve.index, curve.values, marker="o", label=f"A fraction {ratio:.2f}")
    axes[0].set(title="A  Global count balance", xlabel="Known differentiation strength", ylabel="Mean excess Hill beta")
    axes[0].legend(frameon=False)
    for count, group in d.groupby("total_cells"):
        curve = group.groupby("spatial_strength")["excess_mean"].mean()
        axes[1].plot(curve.index, curve.values, marker="o", label=f"{count} cells")
    axes[1].set(title="B  Pair-cell abundance", xlabel="Known differentiation strength", ylabel="Mean excess Hill beta")
    axes[1].legend(frameon=False)
    for size, group in d.groupby("quadrat_size"):
        curve = group.groupby("spatial_strength")["permutation_rejection"].mean()
        axes[2].plot(curve.index, curve.values, marker="o", label=f"{int(size)} µm")
    axes[2].axhline(0.05, color="0.3", ls="--", lw=1, label="Nominal 0.05")
    axes[2].set(title="C  Detection calibration", xlabel="Known differentiation strength", ylabel="Permutation rejection rate", ylim=(-0.02, 1.02))
    axes[2].legend(frameon=False)
    fig.suptitle("Calibration across composition, sampling depth, and spatial scale", fontsize=14, fontweight="bold")
    save(fig, "figure_2_metric_calibration.png")


def figure_simulation() -> None:
    d = pd.read_csv(OUT / "simulation_summary.csv", keep_default_na=False).set_index("scenario").loc[["null", "abundance", "organization", "mixed"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    x = np.arange(len(d)); width = 0.34
    axes[0].bar(x - width / 2, d.total_detection, width, color=COLORS["raw"], label="Raw Hill beta")
    axes[0].bar(x + width / 2, d.calibrated_total_detection, width, color=COLORS["cal"], label="Calibrated excess beta")
    axes[0].axhline(0.05, color="0.2", ls="--", lw=1)
    axes[0].set(title="A  Detection of group contrast", ylabel="Detection rate", xticks=x, xticklabels=d.index, ylim=(0, 1.05))
    axes[0].legend(frameon=False)
    axes[1].bar(x - width / 2, d.calibrated_abundance_detection, width, color=COLORS["count"], label="Abundance-mediated pathway")
    axes[1].bar(x + width / 2, d.calibrated_residual_detection, width, color=COLORS["resid"], label="Organization-associated pathway")
    axes[1].axhline(0.05, color="0.2", ls="--", lw=1)
    axes[1].set(title="B  Calibrated decomposition", ylabel="Detection rate", xticks=x, xticklabels=d.index, ylim=(0, 1.05))
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.tick_params(axis="x", rotation=18)
    fig.suptitle("Point-process validation under known abundance and spatial changes", fontsize=14, fontweight="bold")
    save(fig, "figure_3_simulation_validation.png")


def _representative_rows(table: pd.DataFrame) -> pd.DataFrame:
    chosen = []
    for group, d in table.groupby("pathology"):
        median = d.hill_beta_excess.median()
        chosen.append(d.iloc[(d.hill_beta_excess - median).abs().argmin()])
    return pd.DataFrame(chosen)


def _spatial_panels(cohort: str, pair: str, filename: str, group_names: dict[int, str]) -> None:
    table = pd.read_csv(OUT / f"{cohort}_primary_pair_table.csv")
    table = table[table.cell_pair == pair]
    chosen = _representative_rows(table)
    source = "CRC_data_cleaned_corrected.csv" if cohort == "crc" else "IPMN1_PDAC2_data_cleaned.csv"
    cells = encode_pathology(pd.read_csv(DATA / source).dropna(subset=["type"]))
    a, b = pair.split(" × ")
    # Both panels share the cohort's full image frame and an equal aspect ratio,
    # so the two fields are drawn at the same size and the same scale.
    x_max = float(cells.X.max()); y_max = float(cells.Y.max())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1), constrained_layout=True, sharex=True, sharey=True)
    for ax, (_, row) in zip(axes, chosen.iterrows()):
        image = cells[(cells.patient.astype(str) == str(row.patient)) & (cells.img.astype(str) == str(row.img)) & cells.type.isin([a, b])]
        for cell_type, color, marker in ((a, COLORS["A"], "o"), (b, COLORS["B"], "^")):
            q = image[image.type == cell_type]
            ax.scatter(q.X, q.Y, s=10, alpha=0.70, color=color, marker=marker, label=cell_type, edgecolors="none")
        ax.set_title(f"{group_names[int(row.pathology)]}: {row.img}\nbeta={row.hill_beta_diversity:.3f}; excess={row.hill_beta_excess:.3f}", loc="left", fontweight="bold")
        ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
        ax.set_xlim(0, x_max); ax.set_ylim(y_max, 0); ax.set_aspect("equal", adjustable="box")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(f"Representative {pair} fields at the primary 100-µm scale", y=1.10, fontsize=14, fontweight="bold")
    save(fig, filename)


def figure_crc_forest() -> None:
    d = pd.read_csv(OUT / "crc_calibrated_excess_decomposition.csv").sort_values("total_q_by").head(12).sort_values("total_effect")
    fig, ax = plt.subplots(figsize=(9, 6.2), constrained_layout=True)
    y = np.arange(len(d))
    ax.errorbar(d.total_effect, y, xerr=[d.total_effect - d.total_ci_low, d.total_ci_high - d.total_effect], fmt="o", color=COLORS["cal"], capsize=3)
    ax.axvline(0, color="0.3", ls="--", lw=1)
    ax.set_yticks(y, d.cell_pair)
    ax.set_xlabel("DII minus CLR difference in excess Hill beta")
    ax.set_title("CRC calibrated pathology contrasts\n12 smallest BY-adjusted q values", loc="left", fontweight="bold")
    for yi, (_, row) in enumerate(d.iterrows()):
        ax.text(ax.get_xlim()[1], yi, f"q={row.total_q_by:.3g}", va="center", ha="right", fontsize=8)
    save(fig, "figure_5_crc_calibrated_forest.png")


def figure_panc_decomposition() -> None:
    raw = pd.read_csv(OUT / "panc_primary_decomposition.csv").iloc[0]
    cal = pd.read_csv(OUT / "panc_calibrated_excess_decomposition.csv").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
    for ax, row, title in ((axes[0], raw, "A  Raw Hill beta"), (axes[1], cal, "B  Calibrated excess beta")):
        labels = ["Total", "Abundance-mediated", "Organization-associated"]
        values = [row.total_effect, row.abundance_component, row.adjusted_residual]
        lows = [row.total_ci_low, row.abundance_ci_low, row.residual_ci_low]
        highs = [row.total_ci_high, row.abundance_ci_high, row.residual_ci_high]
        colors = ["black", COLORS["count"], COLORS["resid"]]
        y = np.arange(3)
        for yi, (value, low, high, color) in enumerate(zip(values, lows, highs, colors)):
            ax.errorbar(value, yi, xerr=[[value - low], [high - value]], fmt="o", color=color, capsize=4, lw=2, markersize=6)
        ax.axvline(0, color="0.3", ls="--", lw=1)
        ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("PDAC minus IPMN difference")
        qs = [row.total_q_by, row.abundance_q_by, row.residual_q_by]
        for yi, q in enumerate(qs):
            ax.text(1.02, yi, f"q={q:.3g}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8, clip_on=False)
    fig.suptitle("Pancreatic CD4–CD8 heterogeneity contrast", fontsize=14, fontweight="bold")
    save(fig, "figure_7_panc_decomposition.png")


def figure_scale_sensitivity() -> None:
    crc = pd.read_csv(OUT / "crc_scale_sensitivity.csv")
    panc = pd.read_csv(OUT / "panc_scale_sensitivity.csv")
    crc_pair = "CD163+ macros × CD4+ T cells"
    crc = crc[crc.cell_pair == crc_pair]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
    for ax, d, title in ((axes[0], crc, "A  CRC CD163+ macrophage–CD4"), (axes[1], panc, "B  Pancreatic CD4–CD8")):
        ax.plot(d.quadrat_size, d.total_effect, marker="o", color="black", label="Total")
        ax.plot(d.quadrat_size, d.abundance_component, marker="o", color=COLORS["count"], label="Abundance pathway")
        ax.plot(d.quadrat_size, d.adjusted_residual, marker="o", color=COLORS["resid"], label="Organization pathway")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set(title=title, xlabel="Quadrat size (µm)", ylabel="Group difference in raw Hill beta")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Scale sensitivity is reported, not optimized", y=1.14, fontsize=14, fontweight="bold")
    save(fig, "figure_8_scale_sensitivity.png")


def figure_support() -> None:
    crc = pd.read_csv(OUT / "crc_pair_support.csv")
    panc = pd.read_csv(OUT / "panc_pair_support.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    axes[0].hist(np.minimum(crc.n_group_0, crc.n_group_1), bins=np.arange(0, 75, 5), color="#7A7A7A", edgecolor="white")
    axes[0].axvline(10, color="#B22222", ls="--")
    axes[0].set(title="A  CRC pair support", xlabel="Minimum eligible images in either group", ylabel="Number of pairs")
    p = panc.sort_values("n_images")
    y = np.arange(len(p))
    axes[1].barh(y - 0.18, p.n_group_0, height=0.34, color="#4C78A8", label="IPMN")
    axes[1].barh(y + 0.18, p.n_group_1, height=0.34, color="#E45756", label="PDAC")
    axes[1].axvline(10, color="#B22222", ls="--")
    axes[1].set_yticks(y, p.cell_pair); axes[1].set_xlabel("Eligible images"); axes[1].set_title("B  Pancreatic pair support")
    axes[1].legend(frameon=False)
    save(fig, "figure_s1_pair_support.png")


def figure_grid_sensitivity() -> None:
    crc = pd.read_csv(OUT / "crc_grid_origin_sensitivity.csv")
    panc = pd.read_csv(OUT / "panc_grid_origin_sensitivity.csv")
    pair = "CD163+ macros × CD4+ T cells"
    crc = crc[crc.cell_pair == pair]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), constrained_layout=True)
    for ax, d, title in ((axes[0], crc, "CRC raw beta"), (axes[1], panc, "Pancreatic raw beta")):
        x = np.arange(len(d))
        ax.bar(x, d.total_effect, color=["#7A7A7A", "#4C78A8"])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, ["Origin", "Half-grid shift"])
        ax.set_ylabel("Pathology contrast"); ax.set_title(title, fontweight="bold")
        for xi, (_, row) in enumerate(d.iterrows()):
            ax.text(xi, row.total_effect, f"q={row.total_q_by:.3g}", ha="center", va="bottom" if row.total_effect >= 0 else "top", fontsize=8)
    save(fig, "figure_s2_grid_origin_sensitivity.png")


def figure_metric_comparison() -> None:
    frames = []
    for cohort in ("crc", "panc"):
        d = pd.read_csv(OUT / f"{cohort}_metric_comparison.csv")
        s = d.groupby("metric").agg(total=("total_q_by", lambda x: int((x < 0.05).sum())), abundance=("abundance_q_by", lambda x: int((x < 0.05).sum())), residual=("residual_q_by", lambda x: int((x < 0.05).sum()))).reset_index()
        s["cohort"] = cohort.upper()
        frames.append(s)
    d = pd.concat(frames)
    metrics = list(dict.fromkeys(d.metric))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, cohort in zip(axes, ("CRC", "PANC")):
        use = d[d.cohort == cohort].set_index("metric").reindex(metrics)
        y = np.arange(len(metrics)); width = 0.24
        ax.barh(y - width, use.total, height=width, color="black", label="Total")
        ax.barh(y, use.abundance, height=width, color=COLORS["count"], label="Abundance pathway")
        ax.barh(y + width, use.residual, height=width, color=COLORS["resid"], label="Organization pathway")
        ax.set_yticks(y, [m.replace("_", " ") for m in metrics]); ax.set_xlabel("BY-adjusted discoveries"); ax.set_title(cohort, fontweight="bold")
    axes[1].legend(frameon=False, loc="lower right")
    save(fig, "figure_s3_metric_comparison.png")


def main() -> None:
    setup()
    figure_metric_definition()
    figure_calibration()
    figure_simulation()
    _spatial_panels("crc", "CD163+ macros × CD4+ T cells", "figure_4_crc_spatial_examples.png", {0: "CLR", 1: "DII"})
    figure_crc_forest()
    _spatial_panels("panc", "CD4 T cell × CD8 T cell", "figure_6_panc_spatial_examples.png", {0: "IPMN", 1: "PDAC"})
    figure_panc_decomposition()
    figure_scale_sensitivity()
    figure_support()
    figure_grid_sensitivity()
    figure_metric_comparison()
    print(f"Wrote {len(list(FIG.glob('*.png')))} figures to {FIG}")


if __name__ == "__main__":
    main()
