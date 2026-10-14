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

from diversity_decomp.core import _permutation_calibration, encode_pathology, hill_partition


OUT = ROOT / "revision_outputs"
FIG = OUT / "figures"
DATA = ROOT / "data"

# One palette for every figure (safe in greyscale).  summarize_competitor_simulation.py
# replicates this dict so that figure 9 uses the same colours.
COLORS = {
    "raw": "#BDBDBD",      # raw Hill beta: light grey, hatched "//"
    "cal": "#1B7F5E",      # calibrated excess beta: dark green
    "count": "#E69F00",    # abundance pathway: orange
    "resid": "#0072B2",    # organization pathway: blue
    "group0": "#FFFFFF",   # group 0 (CLR, IPMN): white fill, black edge
    "group1": "#4D4D4D",   # group 1 (DII, PDAC): dark grey fill
    "A": "#2B2B2B",        # cell type A: filled dark circles
    "B": "#E69F00",        # cell type B: orange triangles, black edge 0.4
    "edge": "#000000",
}
RAW_HATCH = "//"
WIDTH = 6.3  # figure width in inches (0.96 of the 6.5 in text width)

# Code names used in the data tables -> names used in the manuscript.
CELL_NAMES = {
    "CD163+ macros": "CD163+ macrophages",
    "CD68+ macros": "CD68+ macrophages",
    "memory CD4+ T": "memory CD4+ T cells",
    "Tregs": "regulatory T cells (Tregs)",
    "generic immune": "generic immune cells",
    "CD4 T cell": "CD4 T cells",
    "CD8 T cell": "CD8 T cells",
    "CD163 macrophage": "CD163 macrophages",
    "Epithelial": "epithelial cells",
}


def cell_name(code: str) -> str:
    return CELL_NAMES.get(code, code)


def pair_name(pair: str) -> str:
    a, b = pair.split(" × ")
    return f"{cell_name(a)}–{cell_name(b)}"


def fmt_q(q: float) -> str:
    """Two significant figures in fixed notation: 0.070, 0.0012, 1.0."""
    if not np.isfinite(q):
        return "n/a"
    if q >= 1:
        return "1.0"
    if q < 1e-4:
        return f"{q:.1e}"
    decimals = 1 - int(np.floor(np.log10(q)))
    return f"{q:.{decimals}f}"


def panel_letter(ax: plt.Axes, letter: str, title: str | None = None, dx: float = 0.0) -> None:
    """Bold panel letter at the top-left corner, with an optional 9-pt title after it."""
    # With a multi-line title the letter sits on the title's first line.
    extra_lines = title.count("\n") if title else 0
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, 3 + 11.5 * extra_lines), textcoords="offset points",
                fontsize=10, fontweight="bold", ha="left", va="bottom", annotation_clip=False)
    if title:
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(dx + 11, 3), textcoords="offset points",
                    fontsize=9, ha="left", va="bottom", annotation_clip=False)


def setup() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.handlelength": 1.6,
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "hatch.linewidth": 0.5,
    })


def save(fig: plt.Figure, name: str) -> None:
    # constrained_layout keeps every artist inside the 6.3 in canvas; no tight bbox,
    # so the PNG width is exactly the figsize width and the fonts print at their size.
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)


def _scatter_types(ax: plt.Axes, x_a, y_a, x_b, y_b, s: float, alpha: float = 1.0, labels=("Type A", "Type B"), a_edge: float = 0.0, b_edge: float = 0.4, a_last: bool = False):
    """Draw cell type A (filled dark circles) and B (orange triangles, black edge)."""
    draw_a = dict(x=x_a, y=y_a, s=s, alpha=alpha, marker="o", facecolors=COLORS["A"], edgecolors=COLORS["edge"] if a_edge else "none", linewidths=a_edge, label=labels[0])
    draw_b = dict(x=x_b, y=y_b, s=s, alpha=alpha, marker="^", facecolors=COLORS["B"], edgecolors=COLORS["edge"], linewidths=b_edge, label=labels[1])
    order = (draw_b, draw_a) if a_last else (draw_a, draw_b)
    drawn = {id(kw): ax.scatter(**kw) for kw in order}
    return [drawn[id(draw_a)], drawn[id(draw_b)]]  # always (A, B) regardless of draw order


def figure_metric_definition() -> None:
    rng = np.random.default_rng(8)
    grid, block = 10, 2  # 10 x 10 cells, quadrats of 2 x 2 cells
    x, y = np.meshgrid(np.arange(grid), np.arange(grid))
    x, y = x.ravel(), y.ravel()
    quadrat = (x // block) + (grid // block) * (y // block)
    differentiated = np.repeat([0, 1], grid * grid // 2)
    configs = [
        ("A", "Random mixing", rng.integers(0, 2, grid * grid)),
        ("B", "Spatially differentiated", differentiated),
        ("C", "Label shuffle of B", rng.permutation(differentiated)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.4), constrained_layout=True)
    for ax, (letter, title, labels) in zip(axes, configs):
        a = np.bincount(quadrat, weights=(labels == 0), minlength=quadrat.max() + 1)
        b = np.bincount(quadrat, weights=(labels == 1), minlength=quadrat.max() + 1)
        beta = hill_partition(a, b)["hill_beta_diversity"]
        text = f"beta = {beta:.2f}"
        if letter == "C":
            null = _permutation_calibration(quadrat, int((differentiated == 0).sum()), int((differentiated == 1).sum()), beta, 999, 8)
            text += f"\npermutation mean = {null['permutation_beta_mean']:.2f}"
        _scatter_types(ax, x[labels == 0], y[labels == 0], x[labels == 1], y[labels == 1], s=16)
        for k in range(0, grid + 1, block):
            ax.axhline(k - 0.5, color="0.75", lw=0.5, zorder=0)
            ax.axvline(k - 0.5, color="0.75", lw=0.5, zorder=0)
        panel_letter(ax, letter, title)
        ax.set_xlabel(text, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        ax.set_xlim(-0.5, grid - 0.5); ax.set_ylim(-0.5, grid - 0.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    save(fig, "figure_1_metric_definition.png")


def figure_calibration() -> None:
    # Each point pools every replicate with that factor level and strength; the error
    # bar is the Monte Carlo standard error of that mean (SD / sqrt(n), or the binomial
    # SE for the rejection rate).
    d = pd.read_csv(OUT / "metric_calibration_replicates.csv")
    d["reject"] = (d.hill_beta_permutation_p < 0.05).astype(float)
    okabe = ["#E69F00", "#56B4E9", "#009E73"]
    markers = ["o", "s", "^"]
    styles = ["-", "--", "-."]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), constrained_layout=True)
    panels = (
        (axes[0], "A", "target_a_fraction", "hill_beta_excess", lambda v: f"A fraction {v:.2f}", "Mean excess Hill beta\n(bars: Monte Carlo SE)"),
        (axes[1], "B", "total_cells", "hill_beta_excess", lambda v: f"{int(v)} cells", "Mean excess Hill beta\n(bars: Monte Carlo SE)"),
        (axes[2], "C", "quadrat_size", "reject", lambda v: f"{int(v)} µm", "Permutation rejection rate\n(bars: Monte Carlo SE)"),
    )
    for ax, letter, factor, outcome, name, ylabel in panels:
        for k, (level, group) in enumerate(d.groupby(factor)):
            g = group.groupby("spatial_strength")[outcome].agg(["mean", "std", "count"])
            se = g["std"] / np.sqrt(g["count"]) if outcome != "reject" else np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"])
            ax.errorbar(g.index, g["mean"], yerr=se, marker=markers[k], ls=styles[k], color=okabe[k], ms=4, lw=1,
                        capsize=2, elinewidth=0.8, mec=COLORS["edge"], mew=0.4, label=name(level))
        panel_letter(ax, letter)
        ax.set_xlabel("Differentiation strength")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[2].axhline(0.05, color="0.3", ls=":", lw=0.8)
    axes[2].text(0.33, 0.075, "nominal 0.05", fontsize=8, color="0.3", ha="left", va="bottom")
    axes[2].set_ylim(-0.03, 1.03)
    lo = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0]); hi = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    axes[0].set_ylim(lo, hi); axes[1].set_ylim(lo, hi)
    for ax, title, loc, anchor in zip(axes, (None, None, "Quadrat side"), ("upper left", "upper left", "lower right"), (None, None, (1.0, 0.12))):
        ax.legend(frameon=False, loc=loc, bbox_to_anchor=anchor, handlelength=2.2, borderaxespad=0.1, labelspacing=0.25, handletextpad=0.5,
                  title=title, title_fontsize=8, alignment="right" if title else "left")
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
    save(fig, "figure_3_simulation_validation.png")


def _representative_rows(table: pd.DataFrame) -> pd.DataFrame:
    """One image per group: among images whose pair-cell count lies in the group's
    interquartile range, the one whose excess beta is closest to the group median."""
    chosen = []
    for group, d in table.groupby("pathology"):
        q25, q75 = d.n_pair_cells.quantile([0.25, 0.75])
        median = d.hill_beta_excess.median()
        pool = d[(d.n_pair_cells >= q25) & (d.n_pair_cells <= q75)]
        if pool.empty:
            pool = d
        chosen.append(pool.iloc[(pool.hill_beta_excess - median).abs().argmin()])
    return pd.DataFrame(chosen)


QUADRAT = 100.0          # primary quadrat side (um)
MIN_PAIR_CELLS = 3       # minimum pair cells for a quadrat to enter the partition


def _draw_quadrat_grid(ax: plt.Axes, image: pd.DataFrame, x_max: float, y_max: float) -> None:
    """100-um grid from the origin over the cohort frame; quadrats with fewer than
    MIN_PAIR_CELLS pair cells are lightly shaded."""
    nx, ny = int(np.ceil(x_max / QUADRAT)), int(np.ceil(y_max / QUADRAT))
    qx = np.floor(image.X.astype(float) / QUADRAT).astype(int)
    qy = np.floor(image.Y.astype(float) / QUADRAT).astype(int)
    counts = pd.Series(1, index=pd.MultiIndex.from_arrays([qx, qy])).groupby(level=[0, 1]).sum()
    for i in range(nx):
        for j in range(ny):
            if counts.get((i, j), 0) < MIN_PAIR_CELLS:
                ax.add_patch(Rectangle((i * QUADRAT, j * QUADRAT), QUADRAT, QUADRAT, facecolor="#D9D9D9", alpha=0.5, edgecolor="none", zorder=0))
    for k in np.arange(0, max(x_max, y_max) + QUADRAT, QUADRAT):
        ax.axvline(k, color="0.8", lw=0.4, zorder=1)
        ax.axhline(k, color="0.8", lw=0.4, zorder=1)


def figure_spatial_examples() -> list[dict[str, object]]:
    """2 x 2: CRC (CLR, DII) on top, pancreatic (IPMN, PDAC) below. Returns the chosen rows."""
    rows_spec = (
        ("crc", "CD163+ macros × CD4+ T cells", "CRC_data_cleaned_corrected.csv", {0: "CLR", 1: "DII"}),
        ("panc", "CD4 T cell × CD8 T cell", "IPMN1_PDAC2_data_cleaned.csv", {0: "IPMN", 1: "PDAC"}),
    )
    # The cohort frames are about 4:3, so two rows of equal-aspect panels fill
    # about 6.1 in at this width; 7.6 in would leave two inches of blank space.
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 6.1), constrained_layout=True)
    letters = iter("ABCD")
    record = []
    legend_handles = []
    for (cohort, pair, source, group_names), ax_row in zip(rows_spec, axes):
        table = pd.read_csv(OUT / f"{cohort}_primary_pair_table.csv")
        table = table[table.cell_pair == pair]
        chosen = _representative_rows(table)
        cells = encode_pathology(pd.read_csv(DATA / source).dropna(subset=["type"]))
        a, b = pair.split(" × ")
        # Both panels of a cohort share its full image frame and an equal aspect ratio.
        x_max = float(cells.X.max()); y_max = float(cells.Y.max())
        for ax, (_, row) in zip(ax_row, chosen.iterrows()):
            image = cells[(cells.patient.astype(str) == str(row.patient)) & (cells.img.astype(str) == str(row.img)) & cells.type.isin([a, b])]
            _draw_quadrat_grid(ax, image, x_max, y_max)
            qa, qb = image[image.type == a], image[image.type == b]
            a_rarer = len(qa) < len(qb)
            handles = _scatter_types(ax, qa.X, qa.Y, qb.X, qb.Y, s=18, alpha=0.9, labels=(cell_name(a), cell_name(b)),
                                     a_edge=0.4 if a_rarer else 0.0, b_edge=0.4, a_last=a_rarer)
            if len(legend_handles) in (0, 2) and ax is ax_row[0]:
                legend_handles += handles
            group = group_names[int(row.pathology)]
            panel_letter(ax, next(letters), f"{group}: $N_A$ = {int(row.count_a)}, $N_B$ = {int(row.count_b)}\nbeta = {row.hill_beta_diversity:.2f}, excess = {row.hill_beta_excess:.2f}")
            ax.set_xlabel("x (µm)"); ax.set_ylabel("y (µm)")
            ax.set_xlim(0, x_max); ax.set_ylim(y_max, 0); ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(np.arange(0, x_max + 1, 500)); ax.set_yticks(np.arange(0, y_max + 1, 500))
            ax.tick_params(length=2)
            record.append({"cohort": cohort, "group": group, "patient": row.patient, "img": row.img, "N_A": int(row.count_a), "N_B": int(row.count_b),
                           "beta": round(float(row.hill_beta_diversity), 3), "excess": round(float(row.hill_beta_excess), 3), "n_pair_cells": int(row.n_pair_cells)})
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    crc_a, crc_b, panc_a, panc_b = legend_handles
    proxies = [
        Line2D([], [], marker="o", ls="none", ms=5, mfc=COLORS["A"], mec="none", label=f"Type A: {crc_a.get_label()} (CRC), {panc_a.get_label()} (pancreatic)"),
        Line2D([], [], marker="^", ls="none", ms=5, mfc=COLORS["B"], mec=COLORS["edge"], mew=0.4, label=f"Type B: {crc_b.get_label()} (CRC), {panc_b.get_label()} (pancreatic)"),
        Patch(facecolor="#D9D9D9", alpha=0.5, edgecolor="0.8", lw=0.4, label=f"100 µm quadrats with fewer than {MIN_PAIR_CELLS} pair cells (excluded)"),
    ]
    fig.legend(handles=proxies, loc="outside lower center", ncol=1, frameon=False)
    save(fig, "figure_4_spatial_examples.png")
    return record


def figure_crc_forest() -> None:
    d = pd.read_csv(OUT / "crc_calibrated_excess_decomposition.csv")
    d = d.sort_values(["total_q_by", "total_p"]).head(12).sort_values("total_p").reset_index(drop=True)
    # Explicit margins: the two text columns sit outside the axes on the right.
    fig, ax = plt.subplots(figsize=(WIDTH, 4.2))
    fig.subplots_adjust(left=0.36, right=0.78, bottom=0.15, top=0.92)
    y = np.arange(len(d))
    ax.errorbar(d.total_effect, y, xerr=[d.total_effect - d.total_ci_low, d.total_ci_high - d.total_effect], fmt="o",
                color=COLORS["cal"], ms=4.5, capsize=2.5, elinewidth=1, lw=1)
    ax.axvline(0, color="0.3", ls="--", lw=0.8)
    ax.set_yticks(y, [pair_name(p) for p in d.cell_pair])
    ax.invert_yaxis()
    ax.set_xlabel("DII minus CLR difference in calibrated excess Hill beta\n(points: estimate; bars: 95% interval from 999 patient-level bootstrap resamples)")
    trans = ax.get_yaxis_transform()
    header_kw = dict(transform=ax.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold", clip_on=False)
    ax.text(1.03, 1.0, "q (BY)", **header_kw)
    ax.text(1.27, 1.0, "images\nCLR / DII", **header_kw)
    for yi, (_, row) in enumerate(d.iterrows()):
        ax.text(1.03, yi, f"q = {fmt_q(row.total_q_by)}", transform=trans, ha="left", va="center", fontsize=8, clip_on=False)
        ax.text(1.27, yi, f"{int(row.n_group_0)} / {int(row.n_group_1)}", transform=trans, ha="left", va="center", fontsize=8, clip_on=False)
    save(fig, "figure_5_crc_calibrated_forest.png")


def figure_panc_decomposition() -> None:
    raw = pd.read_csv(OUT / "panc_primary_decomposition.csv").iloc[0]
    cal = pd.read_csv(OUT / "panc_calibrated_excess_decomposition.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    fig.subplots_adjust(left=0.445, right=0.86, bottom=0.36, top=0.97)
    terms = (("Total", "total", COLORS["A"]), ("Abundance pathway", "abundance", COLORS["count"]), ("Organization pathway", "residual", COLORS["resid"]))
    value_col = {"total": "total_effect", "abundance": "abundance_component", "residual": "adjusted_residual"}
    labels, yi = [], 0
    for row, kind in ((raw, "raw"), (cal, "calibrated")):
        for label, key, color in terms:
            value, low, high, q = row[value_col[key]], row[f"{key}_ci_low"], row[f"{key}_ci_high"], row[f"{key}_q_by"]
            filled = kind == "calibrated"
            ax.errorbar(value, yi, xerr=[[value - low], [high - value]], fmt="o", color=color, mfc=color if filled else "white",
                        mec=color, mew=1.2, ms=5.5, capsize=2.5, elinewidth=1.2, lw=1.2)
            ax.text(1.02, yi, f"q = {fmt_q(q)}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8, clip_on=False)
            labels.append(f"{label} ({'raw Hill beta' if kind == 'raw' else 'calibrated excess beta'})")
            yi += 1
    ax.axhline(2.5, color="0.85", lw=0.6)
    ax.axvline(0, color="0.3", ls="--", lw=0.8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5))
    ax.set_yticks(np.arange(yi), labels)
    ax.invert_yaxis()
    ax.set_xlabel("PDAC minus IPMN difference\n(bars: 95% interval, 999 patient-level bootstrap resamples)")
    from matplotlib.lines import Line2D
    proxies = [Line2D([], [], marker="o", ls="none", ms=5.5, mfc="white", mec="0.2", mew=1.2, label="open: raw Hill beta"),
               Line2D([], [], marker="o", ls="none", ms=5.5, mfc="0.2", mec="0.2", mew=1.2, label="filled: calibrated excess beta")]
    fig.legend(handles=proxies, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    save(fig, "figure_7_panc_decomposition.png")


def figure_scale_sensitivity() -> dict[str, object]:
    """Points with 95% patient-bootstrap intervals by quadrat size. The calibrated
    series are read from {cohort}_calibrated_scale_sensitivity.csv when that file
    exists, so a later run picks them up automatically."""
    crc_pair = "CD163+ macros × CD4+ T cells"
    sizes = [50, 75, 100, 125, 150]
    info: dict[str, object] = {}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), constrained_layout=True)
    specs = (
        (axes[0], "A", "crc", f"CRC {pair_name(crc_pair)}", "DII minus CLR difference"),
        (axes[1], "B", "panc", "Pancreatic CD4–CD8 T cells", "PDAC minus IPMN difference"),
    )
    series = (  # (file kind, value column, low, high, label, colour, marker, filled, dodge)
        ("raw", "total_effect", "total_ci_low", "total_ci_high", "Raw Hill beta: total contrast", "0.45", "o", False, -4.0),
        ("cal", "total_effect", "total_ci_low", "total_ci_high", "Calibrated excess beta: total contrast", COLORS["cal"], "o", True, 0.0),
        ("cal", "adjusted_residual", "residual_ci_low", "residual_ci_high", "Calibrated excess beta: organization pathway", COLORS["resid"], "s", True, 4.0),
    )
    handles: dict[str, object] = {}
    for ax, letter, cohort, title, ylabel in specs:
        tables = {"raw": pd.read_csv(OUT / f"{cohort}_scale_sensitivity.csv")}
        cal_file = OUT / f"{cohort}_calibrated_scale_sensitivity.csv"
        if cal_file.exists():
            tables["cal"] = pd.read_csv(cal_file)
        info[f"{cohort}_calibrated_file_found"] = cal_file.exists()
        if cohort == "crc":
            tables = {k: t[t.cell_pair == crc_pair] for k, t in tables.items()}
        for kind, value, low, high, label, color, marker, filled, dodge in series:
            if kind not in tables:
                continue
            d = tables[kind].sort_values("quadrat_size")
            h = ax.errorbar(d.quadrat_size + dodge, d[value], yerr=[d[value] - d[low], d[high] - d[value]], fmt=marker, ls="none",
                            color=color, mfc=color if filled else "white", mec=color, mew=1.1, ms=4.5, capsize=2, elinewidth=1, label=label)
            handles[label] = h
        present = set(tables["raw"].quadrat_size.astype(int))
        for size in sizes:
            if size not in present:
                ax.plot(size, 0, marker="x", color="0.2", ms=6, mew=1.2, ls="none")
                ax.annotate("not eligible", (size, 0), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=8, color="0.2")
        ax.axhline(0, color="0.3", ls="--", lw=0.8)
        panel_letter(ax, letter, title)
        ax.set_xticks(sizes)
        ax.set_xlim(28, 172)
        ax.set_xlabel("Quadrat side (µm)")
        ax.set_ylabel(ylabel)
        info[f"{cohort}_ylim"] = tuple(round(v, 3) for v in ax.get_ylim())
    fig.legend(list(handles.values()), list(handles.keys()), loc="outside lower center", ncol=2, frameon=False,
               title="points: estimate; bars: 95% interval from 399 patient-level bootstrap resamples", title_fontsize=8)
    save(fig, "figure_8_scale_sensitivity.png")
    return info


def figure_support() -> None:
    crc = pd.read_csv(OUT / "crc_pair_support.csv")
    panc = pd.read_csv(OUT / "panc_pair_support.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), constrained_layout=True, width_ratios=[1, 1.25])
    axes[0].hist(np.minimum(crc.n_group_0, crc.n_group_1), bins=np.arange(0, 75, 5), color=COLORS["raw"], edgecolor=COLORS["edge"], lw=0.5)
    axes[0].axvline(10, color="0.2", ls="--", lw=0.8)
    axes[0].text(11, axes[0].get_ylim()[1] * 0.97, "support rule:\n10 images per group", ha="left", va="top", fontsize=8)
    panel_letter(axes[0], "A", "CRC pair support")
    axes[0].set(xlabel="Eligible images in the smaller group", ylabel="Number of cell-type pairs")
    p = panc.sort_values("n_images", ascending=False)
    y = np.arange(len(p)); h = 0.36
    axes[1].barh(y - h / 2, p.n_group_0, height=h, facecolor=COLORS["group0"], edgecolor=COLORS["edge"], lw=0.6, label="IPMN")
    axes[1].barh(y + h / 2, p.n_group_1, height=h, facecolor=COLORS["group1"], edgecolor=COLORS["edge"], lw=0.6, label="PDAC")
    for yi, (n0, n1) in enumerate(zip(p.n_group_0, p.n_group_1)):
        axes[1].text(n0 + 0.6, yi - h / 2, str(int(n0)), va="center", ha="left", fontsize=8)
        axes[1].text(n1 + 0.6, yi + h / 2, str(int(n1)), va="center", ha="left", fontsize=8)
    axes[1].axvline(10, color="0.2", ls="--", lw=0.8)
    axes[1].set_yticks(y, [pair_name(c) for c in p.cell_pair]); axes[1].invert_yaxis()
    axes[1].set_xlabel("Eligible images"); axes[1].set_xlim(0, max(p.n_group_1.max(), p.n_group_0.max()) * 1.12)
    panel_letter(axes[1], "B", "Pancreatic pair support")
    axes[1].legend(frameon=False, loc="lower right")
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
        s["cohort"] = cohort
        frames.append(s)
    d = pd.concat(frames)
    metric_names = {
        "hill_beta_diversity": "Hill beta",
        "hill_beta_excess": "Excess Hill beta",
        "hill_turnover_fraction": "Hill turnover fraction",
        "mean_local_diversity": "Mean local diversity",
        "sd_local_diversity": "SD of local diversity",
        "iqr_local_diversity": "IQR of local diversity",
        "cv_local_diversity": "CV of local diversity",
    }
    metrics = [m for m in metric_names if m in set(d.metric)] + [m for m in dict.fromkeys(d.metric) if m not in metric_names]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), constrained_layout=True, sharey=True)
    for ax, letter, cohort, title in zip(axes, "AB", ("crc", "panc"), ("CRC (74 supported pairs)", "Pancreatic (1 supported pair)")):
        use = d[d.cohort == cohort].set_index("metric").reindex(metrics)
        y = np.arange(len(metrics)); height = 0.25
        ax.barh(y - height, use.total, height=height, color=COLORS["A"], label="Total contrast")
        ax.barh(y, use.abundance, height=height, color=COLORS["count"], label="Abundance pathway")
        ax.barh(y + height, use.residual, height=height, color=COLORS["resid"], label="Organization pathway")
        ax.set_yticks(y, [metric_names.get(m, m.replace("_", " ")) for m in metrics]); ax.invert_yaxis()
        ax.set_xlabel("Discoveries (BY-adjusted q < 0.05)")
        x_max = int(np.nanmax(use[["total", "abundance", "residual"]].to_numpy()))
        ax.set_xticks(np.arange(0, x_max + 1)); ax.set_xlim(0, x_max + 0.4)
        panel_letter(ax, letter, title)
    axes[0].legend(frameon=False, loc="upper right")
    save(fig, "figure_s3_metric_comparison.png")


def main() -> None:
    setup()
    figure_metric_definition()
    figure_calibration()
    # figure_simulation() and figure_grid_sensitivity() are kept for reference but no
    # longer used by the manuscript, so they are not regenerated.
    chosen = figure_spatial_examples()
    figure_crc_forest()
    figure_panc_decomposition()
    scale_info = figure_scale_sensitivity()
    figure_support()
    figure_metric_comparison()
    print("Representative fields (figure 4):")
    print(pd.DataFrame(chosen).to_string(index=False))
    print("Scale sensitivity (figure 8):", scale_info)
    print(f"Wrote figures to {FIG}")


if __name__ == "__main__":
    main()
