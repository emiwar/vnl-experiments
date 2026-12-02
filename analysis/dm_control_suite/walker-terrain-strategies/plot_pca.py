"""Figures for the activity-geometry strand (``pca.py``).

    ../../../../.venv/bin/python plot_pca.py

Reads ``pca_runs.csv``, ``pca_pairs.csv`` and ``pca_traj.npz``; writes
``figures/pca_trajectories.png``, ``pca_geometry.png``, ``pca_similarity.png`` and
``pca_neighbours.csv`` (the nearest-neighbour table behind the last panel).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import plot as P
from vnl_experiments.wandb_utils.style import apply_style

HERE = Path(__file__).resolve().parent
LAYER_ORDER = ["proprio", "obs", "act0", "act1", "act2", "act3"]
ACT = ["act0", "act1", "act2", "act3"]
NN_FACTORS = ["efference", "forward_model", "servo", "sensor", "privileged_critic"]


def load():
    runs = pd.read_csv(HERE / "pca_runs.csv")
    pairs = pd.read_csv(HERE / "pca_pairs.csv")
    meta = runs.drop_duplicates("wandb_id").set_index("wandb_id")
    meta["actor_arch"] = (meta.forward_model.map({True: "FM", False: "MLP"}) + "/"
                          + meta.efference.map({True: "eff", False: "noeff"}) + "/"
                          + meta.sensor.map({True: "sensor", False: "blind"}))
    pairs["same_actor_arch"] = (meta.actor_arch.loc[pairs.a].values
                                == meta.actor_arch.loc[pairs.b].values)
    pairs["same_seed"] = pairs.relation.isin(["replicate", "same seed"])
    return runs, pairs, meta


def pair_category(p):
    if p.relation == "replicate":
        return "replicate"
    if not p.same_actor_arch:
        return "other actor arch."
    if p.relation == "same condition":
        return "same condition,\nother seed"
    return "same arch., 1+ factor,\n" + ("same seed" if p.same_seed else "other seed")


def distance_matrix(pairs, ids, col, layer):
    idx = {w: i for i, w in enumerate(ids)}
    q = pairs[pairs.layer == layer]
    D = np.zeros((len(ids), len(ids)))
    for a, b, c in zip(q.a, q.b, q[col]):
        D[idx[a], idx[b]] = D[idx[b], idx[a]] = 1 - c
    return D


def neighbour_agreement(pairs, meta, col, layer):
    ids = list(meta.index)
    D = distance_matrix(pairs, ids, col, layer) + np.eye(len(ids)) * 9
    j = D.argmin(1)
    return {f: float((meta[f].values == meta[f].values[j]).mean())
            for f in NN_FACTORS + ["condition"]}


def mds(D, k=2):
    n = len(D)
    J = np.eye(n) - 1 / n
    B = -0.5 * J @ (D ** 2) @ J
    lam, V = np.linalg.eigh(B)
    order = np.argsort(lam)[::-1][:k]
    return V[:, order] * np.sqrt(lam[order].clip(0))


# --------------------------------------------------------------------------------------

def fig_trajectories(meta):
    z = np.load(HERE / "pca_traj.npz")
    traj = dict(zip(z["keys"], z["traj"]))
    order = (meta.assign(n=meta.groupby("condition").condition.transform("size"))
             .sort_values(["servo", "forward_model", "efference", "sensor", "privileged_critic"])
             .condition.drop_duplicates().tolist())
    fig, axs = plt.subplots(4, 6, figsize=(12, 8.4))
    for ax, cond in zip(axs.flat, order):
        ws = meta.index[meta.condition == cond]
        for w in ws:
            t = traj[f"{w}/act3"][:, :2]
            t = t / np.sqrt((t ** 2).sum(1).mean())
            t = np.r_[t, t[:1]]
            ax.plot(t[:, 0], t[:, 1], lw=1.1, alpha=0.85,
                    color=P.ON if meta.servo[w] else P.OFF)
            ax.plot(*t[0], "o", ms=3, color="k")
        ax.set_title(f"{cond} (n={len(ws)})", fontsize=7.5)
        ax.set_aspect("equal")
        ax.set_xlim(-2.2, 2.2)
        ax.set_ylim(-2.2, 2.2)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axs.flat[len(order):]:
        ax.axis("off")
    fig.legend([Line2D([], [], color=P.OFF), Line2D([], [], color=P.ON),
                Line2D([], [], ls="", marker="o", color="k", ms=3)],
               ["torque", "servo", "right-foot touchdown"], loc="lower right",
               fontsize=8, frameon=False)
    fig.suptitle("Stride-averaged actor layer 3 activity on flat ground, each run in its own "
                 "PC1 (x) / PC2 (y), scaled to unit RMS radius", fontsize=10)
    fig.tight_layout()
    P.save(fig, "pca_trajectories.png", HERE / "pca_traj.npz")


def fig_geometry(runs):
    w = runs.pivot_table(index="wandb_id", columns="layer",
                         values=["pr_all", "phase_frac", "align_terrain", "cka_init_own"])
    meta = runs.drop_duplicates("wandb_id").set_index("wandb_id").loc[w.index]
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.7))

    ax = axs[0]
    for s in (False, True):
        m = meta.servo.values == s
        ax.scatter(w.pr_all.obs[m], w.pr_all.act3[m], s=16, lw=0, alpha=0.85,
                   color=P.ON if s else P.OFF, label="servo" if s else "torque")
    lim = [4, 13]
    ax.plot(lim, lim, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("participation ratio, observation")
    ax.set_ylabel("participation ratio, actor layer 3")
    ax.set_title("servo runs: lower-dimensional input\nand activity",
                 fontsize=9)
    ax.legend(fontsize=7)

    ax = axs[1]
    for f in (False, True):
        m = meta.forward_model.values == f
        ax.scatter(w.phase_frac.obs[m], w.phase_frac.act3[m], s=16, lw=0, alpha=0.85,
                   color=P.ON if f else P.OFF,
                   label="forward model" if f else "no forward model")
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("phase-locked variance fraction, observation")
    ax.set_ylabel("phase-locked variance fraction, layer 3")
    ax.set_title("how cyclic the activity is = how regular\nthe gait is (r = %.2f)"
                 % np.corrcoef(w.phase_frac.obs, w.phase_frac.act3)[0, 1], fontsize=9)
    ax.legend(fontsize=7)

    for ax, col, fac, title, ylab in [
            (axs[2], "align_terrain", "sensor",
             "sensor nets move into new dimensions\non terrain, beyond what their input does",
             "terrain variance in top-10 flat PCs\n(alignment index)"),
            (axs[3], "cka_init_own", "efference",
             "efference nets stay closer to\ntheir untrained network",
             "CKA(trained, untrained net)\non the run's own inputs")]:
        layers = LAYER_ORDER if col == "align_terrain" else ACT
        x = np.arange(len(layers))
        for v in (False, True):
            m = meta[fac].values == v
            vals = w[col][layers].values[m]
            for row in vals:
                ax.plot(x, row, color=P.ON if v else P.OFF, lw=0.5, alpha=0.3)
            ax.plot(x, vals.mean(0), color=P.ON if v else P.OFF, lw=2.2,
                    label=(P.LABEL[fac] if v else f"no {P.LABEL[fac]}") + f" (n={m.sum()})")
        ax.set_xticks(x)
        ax.set_xticklabels(layers, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7)
    fig.suptitle("Per-run activity geometry (one dot / thin line per run; bold = mean). "
                 "'observation' = the normalised obs, incl. sensor dims when present",
                 fontsize=9)
    fig.tight_layout()
    P.save(fig, "pca_geometry.png", HERE / "pca_runs.csv")


def fig_similarity(pairs, meta):
    pairs = pairs.copy()
    pairs["cat"] = pairs.apply(pair_category, axis=1)
    cats = ["replicate", "same condition,\nother seed", "same arch., 1+ factor,\nsame seed",
            "same arch., 1+ factor,\nother seed", "other actor arch."]
    colors = ["#222222", "#1b7f79", "#7b5ea7", "#c2571a", "#9a9a9a"]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2), gridspec_kw=dict(width_ratios=[1.2, 1.1, 1, 1.1]))

    ax = axs[0]
    x = np.arange(len(ACT))
    for c, col in zip(cats, colors):
        q = pairs[pairs.cat == c]
        n = q.a.nunique() and len(q) // len(ACT)
        med = q.groupby("layer").cka_common.median()[ACT]
        ini = q.groupby("layer").cka_init.median()[ACT]
        ax.plot(x, med, "-o", color=col, lw=1.8, ms=4, label=c.replace("\n", " ") + f" ({n})")
        ax.plot(x, ini, "--", color=col, lw=1, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ACT)
    ax.set_ylabel("linear CKA on the shared state pool (median)")
    ax.set_title("solid: trained nets, dashed: their untrained nets\n(number of pairs)",
                 fontsize=9)
    ax.legend(fontsize=6.5, loc="lower left")

    ax = axs[1]
    one = pairs[(pairs.layer == "act3") & (pairs.n_diff == 1)]
    order = ["privileged_critic", "sensor", "forward_model", "servo", "efference"]
    for k, f in enumerate(order):
        q = one[one["diff"] == f]
        ax.scatter(k + P.jitter(len(q), 0.22), q.cka_common, s=9, lw=0, alpha=0.6,
                   color="0.25")
        ax.hlines(q.cka_common.median(), k - 0.3, k + 0.3, color="k", lw=1.8)
        ax.hlines(q.cka_init.median(), k - 0.3, k + 0.3, color="k", lw=1, ls="--")
    sc = pairs[(pairs.layer == "act3") & (pairs.relation == "same condition")]
    ax.axhline(sc.cka_common.median(), color=P.ON, lw=1, ls=":",
               label="same condition, other seed")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([P.LABEL[f] for f in order], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("CKA, actor layer 3")
    ax.set_title("pairs differing in exactly one factor\n(bar: median, dashed: untrained)",
                 fontsize=9)
    ax.legend(fontsize=7, loc="lower left")

    ax = axs[2]
    ids = list(meta.index)
    Y = mds(distance_matrix(pairs, ids, "cka_common", "act3"))
    mk = {(False, False): "o", (True, False): "s", (False, True): "^", (True, True): "D"}
    for w_, (x0, y0) in zip(ids, Y):
        r = meta.loc[w_]
        ax.scatter(x0, y0, s=22, marker=mk[(bool(r.efference), bool(r.forward_model))],
                   color=P.ON if r.servo else P.OFF, lw=0.4, edgecolor="w", alpha=0.9)
    ax.legend([Line2D([], [], ls="", marker=m, color="0.4") for m in mk.values()]
              + [Line2D([], [], ls="", marker="o", color=c) for c in (P.OFF, P.ON)],
              ["MLP", "MLP + eff", "FM", "FM + eff", "torque", "servo"], fontsize=6.5,
              ncol=2, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("MDS of 1 − CKA, actor layer 3\n(shared state pool)", fontsize=9)

    ax = axs[3]
    rows = []
    for lab, col in [("trained, shared pool", "cka_common"), ("untrained, shared pool", "cka_init"),
                     ("trained, stride-aligned", "cka_phase"), ("kinematics", "cka_kin")]:
        rows.append(dict(measure=lab, **neighbour_agreement(pairs, meta, col, "act3")))
    nn = pd.DataFrame(rows).set_index("measure")
    chance = {f: float(np.mean([meta[f].values[i] == meta[f].values[k]
                                for i in range(len(meta)) for k in range(len(meta)) if i != k]))
              for f in NN_FACTORS + ["condition"]}
    nn.loc["chance"] = chance
    nn.to_csv(HERE / "pca_neighbours.csv", float_format="%.3f")
    feats = NN_FACTORS + ["condition"]
    width = 0.2
    bar_cols = ["#1b7f79", "#8fc7c3", "#7b5ea7", "#c2571a"]
    for k, (lab, c) in enumerate(zip(nn.index[:-1], bar_cols)):
        ax.bar(np.arange(len(feats)) + (k - 1.5) * width, nn.loc[lab, feats], width,
               color=c, label=lab)
    for i, f in enumerate(feats):
        ax.hlines(chance[f], i - 0.42, i + 0.42, color="k", lw=1.2, ls=":")
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([P.LABEL.get(f, f) for f in feats], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("nearest neighbour shares the factor")
    ax.set_ylim(0, 1.32)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_title("which factor does a run's most similar\nrun share? (dotted: chance)",
                 fontsize=9)
    ax.legend(fontsize=6.5, loc="upper center", ncol=2)
    fig.tight_layout()
    P.save(fig, "pca_similarity.png", HERE / "pca_pairs.csv")


def main():
    apply_style()
    runs, pairs, meta = load()
    fig_trajectories(meta)
    fig_geometry(runs)
    fig_similarity(pairs, meta)
    P.write_manifest()


if __name__ == "__main__":
    main()
