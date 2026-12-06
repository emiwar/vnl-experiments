"""Figures for walker-terrain-tilt-generalization.

Reads only the CSVs in this folder (``data.csv`` from extract.py; ``effects.csv``,
``pairs.csv`` from stats.py). No WandB, no artifact store.

Every reward axis is **absolute** episode return (0..1000). Reward is not linear in
competence -- it saturates at 1 m/s and multiplies a stand term by a move term -- so a
"+100 reward" means different things at 450 and at 850. Differences are therefore never
put on an axis: a factor's effect is drawn as two dots (off, on) joined by a line on the
absolute scale, so the reader sees *where* on the scale the gap sits. Distance walked
(metres in 25 s) is the second, more linear, competence axis.

    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot.py
    VNL_NO_FOOTER=1 ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from vnl_experiments.wandb_utils.style import apply_style, provenance, write_figure_manifest

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
DATA, EFFECTS, PAIRS = HERE / "data.csv", HERE / "effects.csv", HERE / "pairs.csv"

#: Panel order: by the size of the effect at the steepest tilt (stats.py prints it).
FACTORS = ["forward_model", "sensor", "privileged_critic", "efference", "servo"]
LABEL = {"forward_model": "Forward model", "sensor": "Block sensor",
         "privileged_critic": "Privileged critic", "efference": "Efference copy",
         "servo": "Servo actuators"}
METRIC_LABEL = {"return": "Episode return (unscaled, 1000 steps)",
                "distance_m": "Distance walked in 25 s (m)"}
ON, OFF = "#257de0", "#8c8c8c"          # palette slot 1; neutral gray
MLP_C, FM_C = "#f47230", "#257de0"      # palette slots 2 and 1
_manifest: dict[str, str] = {}


def save(fig, name: str, *inputs: Path) -> None:
    FIG.mkdir(exist_ok=True)
    _manifest[name] = provenance(fig, HERE, *inputs)
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 1. adjusted means, off vs on, at each tilt: the headline
# --------------------------------------------------------------------------------------

def fig_effects(eff: pd.DataFrame) -> None:
    tilts = sorted(eff.tilt_deg.unique())
    fig, axes = plt.subplots(2, len(FACTORS), figsize=(13, 5.6), sharey=True)
    for row, metric in enumerate(["return", "distance_m"]):
        sub = eff[eff.metric == metric]
        lo = min(sub.mean_off_lo.min(), sub.mean_on_lo.min())
        hi = max(sub.mean_off_hi.max(), sub.mean_on_hi.max())
        pad = 0.05 * (hi - lo)
        for col, f in enumerate(FACTORS):
            ax = axes[row, col]
            g = sub[sub.factor == f].set_index("tilt_deg").loc[tilts]
            y = np.arange(len(tilts))
            ax.hlines(y, g.mean_off, g.mean_on, color="0.75", lw=2, zorder=1)
            ax.errorbar(g.mean_off, y - 0.12, xerr=[g.mean_off - g.mean_off_lo,
                                                     g.mean_off_hi - g.mean_off],
                        fmt="o", mfc="white", mec=OFF, ecolor=OFF, ms=7, mew=1.6,
                        elinewidth=1, capsize=0, zorder=3)
            ax.errorbar(g.mean_on, y + 0.12, xerr=[g.mean_on - g.mean_on_lo,
                                                   g.mean_on_hi - g.mean_on],
                        fmt="o", color=ON, ms=7, elinewidth=1, capsize=0, zorder=3)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_yticks(y, [f"{t}°" for t in tilts])
            ax.invert_yaxis() if col == 0 and row == 0 else None
            ax.grid(axis="x", color="0.92", lw=0.6)
            if row == 0:
                n_on, n_off = int(g.n_on.iloc[0]), int(g.n_off.iloc[0])
                ax.set_title(f"{LABEL[f]}\n{n_off} runs off / {n_on} on", fontsize=10)
            if col == 0:
                ax.set_ylabel("Block tilt")
            ax.set_xlabel(METRIC_LABEL[metric] if col == 2 else "", fontsize=9)
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=OFF, mew=1.6, ms=7,
                      label="factor off"),
               Line2D([], [], marker="o", ls="", color=ON, ms=7, label="factor on")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Which additions keep helping on tilted blocks? Adjusted means "
                 "(main-effects OLS + seed fixed effects, 95% CI), run = 3 episodes",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.01, 1, 0.95))
    save(fig, "effects_by_tilt.png", EFFECTS)


# --------------------------------------------------------------------------------------
# 2. matched pairs: no model
# --------------------------------------------------------------------------------------

def fig_pairs(pairs: pd.DataFrame, tilts: list[int]) -> None:
    show = [tilts[0], tilts[-1]]
    fig, axes = plt.subplots(len(show), len(FACTORS), figsize=(13, 6.2), sharey=True)
    for col, f in enumerate(FACTORS):
        g = pairs[pairs.factor == f]
        for row, t in enumerate(show):
            ax = axes[row, col]
            off, on = g[f"return_{t}_off"].to_numpy(), g[f"return_{t}_on"].to_numpy()
            win = on > off
            for a, b, w in zip(off, on, win):
                ax.plot([0, 1], [a, b], color=ON if w else OFF, lw=1.1,
                        alpha=0.75 if w else 0.6, zorder=2)
            ax.scatter(np.zeros_like(off), off, s=14, facecolor="white", edgecolor=OFF,
                       lw=1, zorder=3)
            ax.scatter(np.ones_like(on), on, s=14, color=ON, zorder=3)
            for x, v, c in ((0, np.median(off), OFF), (1, np.median(on), ON)):
                ax.hlines(v, x - 0.18, x + 0.18, color=c, lw=3, zorder=4)
            ax.set_xlim(-0.4, 1.4)
            ax.set_xticks([0, 1], ["off", "on"])
            ax.grid(axis="y", color="0.92", lw=0.6)
            head = f"{LABEL[f]}\n" if row == 0 else ""
            ax.set_title(f"{head}on higher in {win.sum()}/{len(win)} pairs",
                         fontsize=10 if row == 0 else 8.5)
            if col == 0:
                ax.set_ylabel(f"{t}° tilt\nEpisode return (unscaled)")
    handles = [Line2D([], [], color=ON, lw=1.2, label="pair where 'on' is higher"),
               Line2D([], [], color=OFF, lw=1.2, label="pair where 'off' is higher"),
               Line2D([], [], color="0.3", lw=3, label="median")]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.99, 0.955))
    fig.suptitle("Matched pairs: same seed and same other four factors, differing only in "
                 "the named one (run mean of 3 episodes)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.01, 1, 0.92))
    save(fig, "matched_pairs.png", PAIRS)


# --------------------------------------------------------------------------------------
# 3. tilted vs untilted, per run: generalization beyond in-distribution skill
# --------------------------------------------------------------------------------------

def run_means(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["sensor"] = ~d["blind"]
    return (d.groupby(["wandb_id", "seed_pair", "tilt_deg", "network_class", *FACTORS])
             [["return", "distance_m"]].mean().reset_index())


def ancova_curves(w: pd.DataFrame, tilt: int, xs: np.ndarray) -> dict:
    """The stats.py robustness model (tilted ~ base + base^2 + factors + seed), refit
    here from data.csv: predicted tilted return vs untilted return, per factor off/on,
    with the other factors and seeds at their sample means."""
    x0 = w[0]
    sq = lambda x: (x - x0.mean()) ** 2 / x0.std()  # noqa: E731
    seeds = pd.get_dummies(w["seed_pair"], drop_first=True, dtype=float)
    X = pd.concat([pd.Series(1.0, index=w.index, name="const"), x0.rename("base"),
                   sq(x0).rename("base_sq"), w[FACTORS].astype(float), seeds], axis=1)
    beta, *_ = np.linalg.lstsq(X.to_numpy(), w[tilt].to_numpy(), rcond=None)
    beta = pd.Series(beta, index=X.columns)
    mean = X.mean()
    out = {}
    for f in FACTORS:
        for state in (0.0, 1.0):
            row = mean.copy()
            row[f] = state
            fixed = float(row.drop(["base", "base_sq"]) @ beta.drop(["base", "base_sq"]))
            out[f, bool(state)] = fixed + beta["base"] * xs + beta["base_sq"] * sq(xs)
    return out


def fig_vs_untilted(run: pd.DataFrame, tilt: int) -> None:
    w = run.pivot_table(index=["wandb_id", "seed_pair", *FACTORS], columns="tilt_deg",
                        values="return").reset_index()
    lo, hi = 0, 1000
    fig, axes = plt.subplots(1, len(FACTORS), figsize=(14, 3.6), sharex=True, sharey=True)
    xs = np.linspace(np.percentile(w[0], 5), w[0].max(), 50)
    curves = ancova_curves(w, tilt, xs)
    for ax, f in zip(axes, FACTORS):
        ax.plot([lo, hi], [lo, hi], color="0.85", lw=1, ls="--", zorder=0)
        for state, c in ((False, OFF), (True, ON)):
            g = w[w[f] == state]
            ax.scatter(g[0], g[tilt], s=16, color=c if state else "white", edgecolor=c,
                       lw=1, zorder=3 if state else 2)
            ax.plot(xs, curves[f, state], color=c, lw=2.2, zorder=4)
        ax.set_title(LABEL[f], fontsize=10)
        ax.set_xlabel("Return, untilted (0°)", fontsize=9)
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 1000)
        ax.set_aspect("equal")
        ax.grid(color="0.94", lw=0.6)
    axes[0].set_ylabel(f"Return at {tilt}° tilt")
    handles = [Line2D([], [], marker="o", ls="-", mfc="white", mec=OFF, color=OFF,
                      label="factor off (dot = run; line = adjusted fit, see caption)"),
               Line2D([], [], marker="o", ls="-", color=ON, label="factor on"),
               Line2D([], [], ls="--", color="0.75", label="no loss")]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(f"Same untilted skill, different tilted outcome? Each run at 0° (x) and "
                 f"{tilt}° (y)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    save(fig, f"tilted_vs_untilted_{tilt}.png", DATA)


# --------------------------------------------------------------------------------------
# 4. overview: every run across tilt
# --------------------------------------------------------------------------------------

def fig_overview(run: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric in zip(axes, ["return", "distance_m"]):
        for net, c in (("DelayedMLP", MLP_C), ("FlatForwardModel", FM_C)):
            g = run[run.network_class == net]
            for _, r in g.groupby("wandb_id"):
                r = r.sort_values("tilt_deg")
                ax.plot(r.tilt_deg, r[metric], color=c, lw=0.6, alpha=0.3)
            med = g.groupby("tilt_deg")[metric].median()
            ax.plot(med.index, med.values, color=c, lw=2.4, marker="o", ms=6,
                    label=f"{net} (n={g.wandb_id.nunique()}, median bold)")
        ax.set_xlabel("Block tilt (degrees)")
        ax.set_ylabel(METRIC_LABEL[metric])
        ax.set_xticks(sorted(run.tilt_deg.unique()))
        ax.grid(color="0.94", lw=0.6)
        if metric == "return":
            ax.set_ylim(0, 1000)
        else:
            ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Every run degrades with tilt; one thin line per run (mean of 3 episodes)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    save(fig, "overview.png", DATA)


def main() -> None:
    apply_style()
    d = pd.read_csv(DATA)
    eff = pd.read_csv(EFFECTS)
    pairs = pd.read_csv(PAIRS)
    run = run_means(d)
    tilts = sorted(run.tilt_deg.unique())
    fig_overview(run)
    fig_effects(eff)
    fig_pairs(pairs, tilts)
    fig_vs_untilted(run, tilts[-1])
    write_figure_manifest(HERE, _manifest)


if __name__ == "__main__":
    main()
