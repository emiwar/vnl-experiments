"""Figures from the 256-course ``eval_dmc`` scores (``dmc_*.png``).

Reads only ``dmc/*.csv`` (extract_dmc.py, stats_dmc.py) and, for the measurement figure,
the 3-course fixed-course ``data.csv`` / ``matched/data.csv``. As in plot.py, every reward
axis is absolute episode return, and effects are two dots (factor off, on) on that axis,
never a difference on an axis.

    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot_dmc.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from vnl_experiments.wandb_utils.style import apply_style, provenance, write_figure_manifest

HERE = Path(__file__).resolve().parent
OUT = HERE / "dmc"
FIG = HERE / "figures"
DATA, EFFECTS, CELLS = OUT / "data.csv", OUT / "effects.csv", OUT / "cells.csv"
FIXED, FIXED_M = HERE / "data.csv", HERE / "matched" / "data.csv"
F5 = ["forward_model", "sensor", "privileged_critic", "efference", "servo"]
F4 = ["forward_model", "sensor", "efference", "servo"]
LABEL = {"forward_model": "Forward model", "sensor": "Block sensor",
         "privileged_critic": "Privileged critic", "efference": "Efference copy",
         "servo": "Servo actuators"}
RET = "Episode return, mean of 256 courses"
ON, OFF = "#257de0", "#8c8c8c"     # palette slot 1; neutral gray
POOLED = "5-30"
_manifest: dict[str, str] = {}


def save(fig, name: str, *inputs: Path) -> None:
    FIG.mkdir(exist_ok=True)
    _manifest[name] = provenance(fig, HERE, *inputs)
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def short(cell: str) -> str:
    s = "+".join(p for p in cell.split("+") if p != "priv")
    return s or "(none)"


def with_pooled(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    d = d.assign(tilt=d.tilt_deg.astype(str))
    p = d[d.tilt_deg > 0].groupby(keys)["return"].mean().reset_index().assign(tilt=POOLED)
    return pd.concat([d, p], ignore_index=True)


def offon(ax, g: pd.DataFrame, y: np.ndarray, ms: float = 6.5) -> None:
    ax.hlines(y, g.mean_off, g.mean_on, color="0.75", lw=2, zorder=1)
    ax.errorbar(g.mean_off, y - 0.14, xerr=[g.mean_off - g.mean_off_lo, g.mean_off_hi - g.mean_off],
                fmt="o", mfc="white", mec=OFF, ecolor=OFF, ms=ms, mew=1.6, elinewidth=1,
                capsize=0, zorder=3)
    ax.errorbar(g.mean_on, y + 0.14, xerr=[g.mean_on - g.mean_on_lo, g.mean_on_hi - g.mean_on],
                fmt="o", color=ON, ms=ms, elinewidth=1, capsize=0, zorder=3)


OFFON_HANDLES = [Line2D([], [], marker="o", ls="", mfc="white", mec=OFF, mew=1.6, ms=7,
                        label="factor off"),
                 Line2D([], [], marker="o", ls="", color=ON, ms=7, label="factor on")]


# --------------------------------------------------------------------------------------
# 1. why a new eval: 3 fixed courses vs 256 random ones, per run
# --------------------------------------------------------------------------------------

def fig_measurement(d: pd.DataFrame) -> None:
    fx = pd.concat([pd.read_csv(FIXED).assign(basis="budget_480M"),
                    pd.read_csv(FIXED_M).assign(basis=lambda x: "reward_" + x.level.astype(str))])
    fx = fx.groupby(["basis", "wandb_id", "tilt_deg"])["return"].mean().reset_index()
    fx = with_pooled(fx, ["basis", "wandb_id"]).set_index(["basis", "wandb_id", "tilt"])["return"]
    dm = with_pooled(d[d.cohort == "factors"], ["basis", "wandb_id"])
    dm = dm.set_index(["basis", "wandb_id", "tilt"])["return"]
    j = pd.concat([fx.rename("fixed"), dm.rename("dmc")], axis=1, join="inner").reset_index()
    panels = [("budget_480M", "0", "480 M steps, untilted (0°)"),
              ("budget_480M", "30", "480 M steps, 30° tilt"),
              ("reward_800", POOLED, "Matched at reward 800, mean over 5–30°")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    for ax, (b, t, title) in zip(axes, panels):
        g = j[(j.basis == b) & (j.tilt == t)]
        lo = min(g.fixed.min(), g.dmc.min()) - 20
        hi = max(g.fixed.max(), g.dmc.max()) + 20
        ax.plot([lo, hi], [lo, hi], color="0.8", lw=1, zorder=0)
        ax.scatter(g.fixed, g.dmc, s=16, color=ON, alpha=0.7, lw=0)
        r = np.corrcoef(g.fixed, g.dmc)[0, 1]
        ax.set_title(f"{title}\n{len(g)} runs, r = {r:.2f}", fontsize=9.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("Episode return, mean of 3 fixed courses")
        ax.grid(color="0.94", lw=0.6)
    axes[0].set_ylabel(RET)
    fig.suptitle("The same checkpoints scored two ways: 3 fixed courses (activations_dmc) "
                 "vs 256 random courses (eval_dmc)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, "dmc_measurement.png", DATA, FIXED, FIXED_M)


# --------------------------------------------------------------------------------------
# 2. fixed budget: adjusted means per factor and tilt
# --------------------------------------------------------------------------------------

def fig_effects_by_tilt(eff: pd.DataFrame) -> None:
    e = eff[(eff.basis == "budget_480M") & (eff.model == "main")]
    tilts = [str(t) for t in range(0, 35, 5)]
    fig, axes = plt.subplots(2, len(F5), figsize=(13, 5.8), sharey=True)
    for row, (metric, xl) in enumerate([("return", RET),
                                        ("distance_m", "Distance walked in 25 s (m)")]):
        sub = e[e.metric == metric]
        lo = min(sub.mean_off_lo.min(), sub.mean_on_lo.min())
        hi = max(sub.mean_off_hi.max(), sub.mean_on_hi.max())
        pad = 0.05 * (hi - lo)
        for col, f in enumerate(F5):
            ax = axes[row, col]
            g = sub[sub.factor == f].set_index("tilt").loc[tilts]
            y = np.arange(len(tilts), dtype=float)
            offon(ax, g, y)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_yticks(y, [f"{t}°" for t in tilts])
            ax.grid(axis="x", color="0.92", lw=0.6)
            if row == 0:
                ax.set_title(f"{LABEL[f]}\n{int(g.n_off.iloc[0])} runs off / "
                             f"{int(g.n_on.iloc[0])} on", fontsize=10)
            if col == 0:
                ax.set_ylabel("Block tilt")
            ax.set_xlabel(xl if col == 2 else "", fontsize=9)
    axes[0, 0].invert_yaxis()
    fig.legend(handles=OFFON_HANDLES, loc="upper right", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.99, 0.975))
    fig.suptitle("All 84 runs at 480 M steps: adjusted means with each factor off / on "
                 "(main effects + seed fixed effects, 95% CI)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    save(fig, "dmc_effects_by_tilt.png", EFFECTS)


# --------------------------------------------------------------------------------------
# 3. fixed budget vs equal flat-block skill
# --------------------------------------------------------------------------------------

ROWS = [("budget_480M_priv", "main", "0", "480 M, 0°"),
        ("budget_480M_priv", "main", POOLED, "480 M, 5–30°"),
        ("budget_480M_priv", "main", "30", "480 M, 30°"),
        ("budget_480M_priv", "equal_0deg", POOLED, "480 M at equal 0°, 5–30°"),
        ("budget_480M_priv", "equal_0deg", "30", "480 M at equal 0°, 30°"),
        ("reward_800", "main", "0", "reward 800, 0°"),
        ("reward_800", "main", POOLED, "reward 800, 5–30°"),
        ("reward_800", "main", "30", "reward 800, 30°"),
        ("reward_850", "main", "0", "reward 850, 0°"),
        ("reward_850", "main", POOLED, "reward 850, 5–30°"),
        ("reward_850", "main", "30", "reward 850, 30°")]
GROUP = [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3]


def fig_effects_matched(eff: pd.DataFrame) -> None:
    e = eff[eff.metric == "return"].set_index(["basis", "model", "tilt", "factor"])
    y = np.array([k + 0.7 * g for k, g in enumerate(GROUP)], dtype=float)
    fig, axes = plt.subplots(1, len(F4), figsize=(13, 6.2), sharey=True, sharex=True)
    for ax, f in zip(axes, F4):
        g = pd.DataFrame([e.loc[(b, m, t, f)] for b, m, t, _ in ROWS])
        offon(ax, g, y)
        ax.set_yticks(y, [r[3] for r in ROWS], fontsize=8.5)
        ax.grid(axis="x", color="0.92", lw=0.6)
        n = [f"{int(e.loc[(b, 'main', '0', f), 'n_off'])}/{int(e.loc[(b, 'main', '0', f), 'n_on'])}"
             for b in ("budget_480M_priv", "reward_800", "reward_850")]
        ax.set_title(f"{LABEL[f]}\nruns off/on: " + ", ".join(n), fontsize=9.5)
        ax.set_xlabel(RET if f == "sensor" else "", fontsize=9)
    axes[0].invert_yaxis()
    fig.legend(handles=OFFON_HANDLES, loc="upper right", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.99, 0.975))
    fig.suptitle("At equal flat-block skill the forward model's tilted-block advantage "
                 "vanishes; servo costs, sensor and efference help a little.\n"
                 "Adjusted means (main effects + seed fixed effects, 95% CI), "
                 "privileged-critic runs only", fontsize=10, x=0.01, ha="left")
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.09, top=0.84, wspace=0.08)
    save(fig, "dmc_effects_matched.png", EFFECTS)


# --------------------------------------------------------------------------------------
# 4. every combination at matched reward
# --------------------------------------------------------------------------------------

def fig_ranking(cells: pd.DataFrame, d: pd.DataFrame) -> None:
    runs = with_pooled(d[(d.cohort == "factors") & d.basis.str.startswith("reward")],
                       ["basis", "wandb_id", "cell"])
    runs = runs[runs.tilt == POOLED]
    order = (cells[(cells.basis == "reward_800") & (cells.tilt == POOLED)]
             .sort_values("ret_mean").cell.tolist())
    order += sorted(set(cells[cells.basis != "budget_480M_priv"].cell) - set(order))
    y = {c: k for k, c in enumerate(order)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, sharex=True)
    for ax, b in zip(axes, ("reward_800", "reward_850")):
        c = cells[cells.basis == b].set_index(["cell", "tilt"])
        for cell in order:
            if (cell, "0") not in c.index:
                continue
            a, p, t30 = (c.at[(cell, t), "ret_mean"] for t in ("0", POOLED, "30"))
            yy = y[cell]
            ax.hlines(yy, t30, a, color="0.85", lw=2, zorder=1)
            ax.scatter([a], [yy], s=46, facecolor="white", edgecolor=OFF, lw=1.6, zorder=3)
            ax.scatter([p], [yy], s=46, color=ON, zorder=3)
            ax.scatter([t30], [yy], s=40, marker="D", facecolor="white", edgecolor=ON,
                       lw=1.4, zorder=3)
            ax.text(1.005, yy, f"n={int(c.at[(cell, '0'), 'n'])}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="0.35")
        r = runs[runs.basis == b]
        ax.scatter(r["return"], r.cell.map(y) + 0.25, s=9, color=ON, alpha=0.45, lw=0, zorder=2)
        ax.axvline(r["return"].mean(), color=ON, lw=0.8, ls=":", zorder=0)
        ax.set_title(f"Training reward matched at {b.split('_')[1]}", fontsize=10)
        ax.set_xlabel(RET)
        ax.grid(axis="x", color="0.94", lw=0.6)
    axes[0].set_yticks(range(len(order)), [short(c) for c in order])
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=OFF, mew=1.6, ms=7,
                      label="untilted (0°)"),
               Line2D([], [], marker="o", ls="", color=ON, ms=7,
                      label="mean over 5–30°"),
               Line2D([], [], marker="D", ls="", mfc="white", mec=ON, mew=1.4, ms=6,
                      label="30°"),
               Line2D([], [], marker="o", ls="", color=ON, alpha=0.5, ms=4,
                      label="5–30°, one run"),
               Line2D([], [], color=ON, lw=0.8, ls=":", label="5–30°, all runs")]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.99, 0.97))
    fig.suptitle("Equally good on flat-topped blocks; how good on tilted ones?\n"
                 "(combination means, sorted by 5–30° at 800; all with privileged critic)",
                 fontsize=10, x=0.01, ha="left")
    fig.subplots_adjust(left=0.15, right=0.95, bottom=0.1, top=0.85, wspace=0.12)
    save(fig, "dmc_matched_ranking.png", CELLS, DATA)


def main() -> None:
    apply_style()
    d = pd.read_csv(DATA)
    eff = pd.read_csv(EFFECTS, dtype={"tilt": str})
    cells = pd.read_csv(CELLS, dtype={"tilt": str})
    fig_measurement(d)
    fig_effects_by_tilt(eff)
    fig_effects_matched(eff)
    fig_ranking(cells, d)
    path = FIG / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    write_figure_manifest(HERE, {**old, **_manifest})


if __name__ == "__main__":
    main()
