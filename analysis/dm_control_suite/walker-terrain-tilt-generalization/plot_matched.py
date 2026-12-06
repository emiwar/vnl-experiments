"""Figures for the matched-training-reward section of walker-terrain-tilt-generalization.

Reads only ``matched/data.csv``, ``matched/cells.csv`` and ``matched/effects.csv``.
As in plot.py, every reward axis is absolute episode return and differences are drawn as
two dots on that axis, never as a number on an axis. Figures are named
``reward_matched_*`` so they are not confused with ``matched_pairs.png`` (seed-matched
pairs at a fixed budget).

    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot_matched.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from vnl_experiments.wandb_utils.style import apply_style, provenance, write_figure_manifest

HERE = Path(__file__).resolve().parent
OUT = HERE / "matched"
FIG = HERE / "figures"
DATA, CELLS, EFFECTS = OUT / "data.csv", OUT / "cells.csv", OUT / "effects.csv"
FACTORS = ["forward_model", "sensor", "efference", "servo"]
LABEL = {"forward_model": "Forward model", "sensor": "Block sensor",
         "efference": "Efference copy", "servo": "Servo actuators"}
ON, OFF = "#257de0", "#8c8c8c"     # palette slot 1; neutral gray
POOLED = "5-30"
_manifest: dict[str, str] = {}


def save(fig, name: str, *inputs: Path) -> None:
    FIG.mkdir(exist_ok=True)
    _manifest[name] = provenance(fig, HERE, *inputs)
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def short(cell: str) -> str:
    """Cell name without the always-on privileged critic."""
    s = "+".join(p for p in cell.split("+") if p != "priv")
    return s or "(none)"


def run_means(d: pd.DataFrame) -> pd.DataFrame:
    return (d.groupby(["level", "wandb_id", "cell", "ckpt_step", "tilt_deg"])
             [["return", "distance_m"]].mean().reset_index())


# --------------------------------------------------------------------------------------
# 1. every combination across the tilt sweep, at matched reward 800
# --------------------------------------------------------------------------------------

def fig_grid(run: pd.DataFrame, level: int) -> None:
    run = run[run.level == level]
    tilts = sorted(run.tilt_deg.unique())
    everyone = run.groupby("tilt_deg")["return"].mean()
    rows = [("", ""), ("", "fm"), ("eff", ""), ("eff", "fm")]
    cols = [("", ""), ("", "sensor"), ("servo", ""), ("servo", "sensor")]
    fig, axes = plt.subplots(4, 4, figsize=(11, 9.6), sharex=True, sharey=True)
    for i, (e, f) in enumerate(rows):
        for j, (sv, sn) in enumerate(cols):
            ax = axes[i, j]
            cell = "+".join(x for x in (e, f, sv, sn, "priv") if x)
            g = run[run.cell == cell]
            ax.plot(everyone.index, everyone.values, color=OFF, lw=1.6, ls="--", zorder=2)
            for _, r in g.groupby("wandb_id"):
                r = r.sort_values("tilt_deg")
                ax.plot(r.tilt_deg, r["return"], color=ON, lw=0.7, alpha=0.35, zorder=1)
            n = g.wandb_id.nunique()
            if n:
                m = g.groupby("tilt_deg")["return"].mean()
                ax.plot(m.index, m.values, color=ON, lw=2.2, marker="o", ms=4, zorder=3)
                step = g.ckpt_step.median() / 1e6
                ax.set_title(f"{short(cell)}\n{n} run{'s' * (n > 1)}, reached at ~{step:.0f} M",
                             fontsize=9)
            else:
                ax.set_title(f"{short(cell)}\nno run reached {level}", fontsize=9,
                             color="0.5")
            ax.set_ylim(250, 950)
            ax.set_xticks(tilts)
            ax.grid(color="0.94", lw=0.6)
            if j == 0:
                ax.set_ylabel("Episode return")
            if i == 3:
                ax.set_xlabel("Block tilt (°)")
    handles = [Line2D([], [], color=ON, lw=2.2, marker="o", ms=4, label="mean of the combination's runs"),
               Line2D([], [], color=ON, lw=0.7, alpha=0.5, label="one run (3 episodes)"),
               Line2D([], [], color=OFF, lw=1.6, ls="--", label=f"mean of all {run.wandb_id.nunique()} runs")]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.99, 0.955))
    fig.suptitle(f"Every factor combination read at the checkpoint where its training reward "
                 f"first reached {level} (all with privileged critic)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    save(fig, f"reward_matched_cells_{level}.png", DATA)


# --------------------------------------------------------------------------------------
# 2. ranking: untilted vs mean tilted return per combination, both levels
# --------------------------------------------------------------------------------------

def fig_ranking(cells: pd.DataFrame, run: pd.DataFrame) -> None:
    tilted = (run[run.tilt_deg > 0].groupby(["level", "wandb_id", "cell"])["return"]
              .mean().reset_index())
    order = (cells[(cells.level == 800) & (cells.tilt == POOLED)]
             .sort_values("ret_mean").cell.tolist())
    order += sorted(set(cells.cell) - set(order))
    y = {c: k for k, c in enumerate(order)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, sharex=True)
    for ax, lv in zip(axes, (800, 850)):
        c = cells[cells.level == lv].set_index(["cell", "tilt"])
        for cell in order:
            if (cell, "0") not in c.index:
                continue
            a, b = c.at[(cell, "0"), "ret_mean"], c.at[(cell, POOLED), "ret_mean"]
            yy = y[cell]
            ax.hlines(yy, b, a, color="0.8", lw=2, zorder=1)
            ax.scatter([a], [yy], s=46, facecolor="white", edgecolor=OFF, lw=1.6, zorder=3)
            ax.scatter([b], [yy], s=46, color=ON, zorder=3)
            ax.text(1.005, yy, f"n={int(c.at[(cell, '0'), 'n'])}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8, color="0.35")
        t = tilted[tilted.level == lv]
        ax.scatter(t["return"], t.cell.map(y) + 0.22, s=9, color=ON, alpha=0.35, lw=0,
                   zorder=2)
        allm = t["return"].mean()
        ax.axvline(allm, color=ON, lw=0.8, ls=":", zorder=0)
        ax.set_title(f"Training reward matched at {lv}", fontsize=10)
        ax.set_xlabel("Episode return")
        ax.grid(axis="x", color="0.94", lw=0.6)
    axes[0].set_yticks(range(len(order)), [short(c) for c in order])
    axes[0].set_xlim(450, 900)
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=OFF, mew=1.6, ms=7,
                      label="untilted (0°), combination mean"),
               Line2D([], [], marker="o", ls="", color=ON, ms=7,
                      label="tilted (mean over 5–30°), combination mean"),
               Line2D([], [], marker="o", ls="", color=ON, alpha=0.4, ms=4,
                      label="tilted, one run"),
               Line2D([], [], color=ON, lw=0.8, ls=":", label="tilted, all runs")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.99, 0.965))
    fig.suptitle("Equally good on flat-topped blocks; how good on tilted ones?\n"
                 "(sorted by tilted return at 800; all with privileged critic)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.01, 0.97, 0.93))
    save(fig, "reward_matched_ranking.png", CELLS, DATA)


# --------------------------------------------------------------------------------------
# 3. factor effects: fixed budget vs matched reward
# --------------------------------------------------------------------------------------

BASES = [("budget_480M", "480 M steps"), ("reward_800", "reward 800"),
         ("reward_850", "reward 850")]


def fig_effects(eff: pd.DataFrame) -> None:
    tilts = [("0", "0°"), (POOLED, "5–30°")]
    ylabels, keys = [], []
    for b, bl in BASES:
        for t, tl in tilts:
            keys.append((b, t))
            ylabels.append(f"{bl}, {tl}")
    fig, axes = plt.subplots(2, len(FACTORS), figsize=(13, 6.4), sharey=True)
    for row, (metric, xl) in enumerate([("return", "Episode return"),
                                        ("distance_m", "Distance walked in 25 s (m)")]):
        sub = eff[eff.metric == metric]
        lo = min(sub.mean_off_lo.min(), sub.mean_on_lo.min())
        hi = max(sub.mean_off_hi.max(), sub.mean_on_hi.max())
        for col, f in enumerate(FACTORS):
            ax = axes[row, col]
            g = sub[sub.factor == f].set_index(["basis", "tilt"]).loc[keys]
            # one blank row between bases
            yy = np.array([k + k // 2 for k in range(len(keys))], dtype=float)
            ax.hlines(yy, g.mean_off, g.mean_on, color="0.75", lw=2, zorder=1)
            ax.errorbar(g.mean_off, yy - 0.15, xerr=[g.mean_off - g.mean_off_lo,
                                                     g.mean_off_hi - g.mean_off],
                        fmt="o", mfc="white", mec=OFF, ecolor=OFF, ms=6.5, mew=1.6,
                        elinewidth=1, capsize=0, zorder=3)
            ax.errorbar(g.mean_on, yy + 0.15, xerr=[g.mean_on - g.mean_on_lo,
                                                    g.mean_on_hi - g.mean_on],
                        fmt="o", color=ON, ms=6.5, elinewidth=1, capsize=0, zorder=3)
            ax.set_yticks(yy, ylabels, fontsize=8.5)
            pad = 0.05 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
            ax.grid(axis="x", color="0.92", lw=0.6)
            if row == 0:
                n = {b: f"{int(g.loc[(b, '0'), 'n_off'])}/{int(g.loc[(b, '0'), 'n_on'])}"
                     for b, _ in BASES}
                ax.set_title(f"{LABEL[f]}\nruns off/on: " + ", ".join(n.values()),
                             fontsize=9.5)
            ax.set_xlabel(xl if col == 1 else "", fontsize=9)
    axes[0, 0].invert_yaxis()
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=OFF, mew=1.6, ms=7,
                      label="factor off"),
               Line2D([], [], marker="o", ls="", color=ON, ms=7, label="factor on")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.99, 0.965))
    fig.suptitle("Read at a fixed budget, the forward model and sensor help on tilted blocks; "
                 "read at equal training reward, nothing does.\nAdjusted means (main effects "
                 "+ seed fixed effects, 95% CI), privileged-critic runs only",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.01, 1, 0.94))
    save(fig, "reward_matched_vs_budget.png", EFFECTS)


def main() -> None:
    apply_style()
    d = pd.read_csv(DATA)
    cells = pd.read_csv(CELLS, dtype={"tilt": str})
    eff = pd.read_csv(EFFECTS, dtype={"tilt": str})
    run = run_means(d)
    fig_grid(run, 800)
    fig_ranking(cells, run)
    fig_effects(eff)
    # plot.py owns the rest of the manifest; merge rather than overwrite.
    path = FIG / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    write_figure_manifest(HERE, {**old, **_manifest})


if __name__ == "__main__":
    main()
