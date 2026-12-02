"""Population-activity geometry of the actor layers: per-run PCA and cross-network similarity.

    OMP_NUM_THREADS=16 ../../../../.venv/bin/python pca.py

Layers: the four hidden actor layers ``act0``-``act3`` (256 units each; in the forward-
model nets these are the decoder, downstream of the predictor), so every run is
compared on the same footing. The first ``SKIP`` steps of each episode are dropped.

**Per run** (``pca_runs.csv``, one row per run x layer), from the run's own closed-loop
recordings (3 course sets x 3 episodes):

* ``pr_all`` / ``pr_flat``: participation ratio (sum lambda)^2 / sum lambda^2 of the
  activity covariance, all courses pooled / flat course only; ``n90``: PCs for 90 %
  of the variance (all courses); ``top1``, ``top3``: variance fraction of the first 1 / 3 PCs.
* ``phase_frac``: on the flat course, the fraction of activity variance explained by
  gait phase. Every stride (right-foot touchdown to touchdown, as in ``gait_cycle.py``)
  is resampled to 50 phases; this is the between-phase variance (the stride-averaged
  trajectory) over the total variance of those samples. 1 =
  the layer is a pure limit cycle; the rest is stride-to-stride variability.
* ``align_terrain``: does terrain use the same activity subspace as flat walking?
  Alignment index (Elsayed et al. 2016): the variance of the two block courses' activity
  inside the top ``K_ALIGN`` = 10 flat PCs, over the most any 10 dims could capture.
  1 = terrain lives in the flat subspace; low = terrain recruits new dimensions.
* ``cka_init_own``: linear CKA between the trained layer and the *untrained* network
  (``common.init_arrays``) run on the same recorded inputs -- how much training moved
  the representation away from a random projection of its input.
* ``cka_init_common``: the same on the shared state pool (below).
* Input controls, ``layer`` = ``proprio`` (the 24 normalised proprioceptive dims) and
  ``obs`` (plus the 4 block-sensor dims in sensor runs): the same geometry metrics on
  the network's input, so a layer's metric can be read against its input's.

**Across runs** (``pca_pairs.csv``, one row per run pair x layer), three ways of putting
networks on a common footing, since unit identities differ between networks:

* ``cka_common``: every network run on **one shared pool of states**. The pool is episode
  0 of the flat and ``h0.3_irr1`` courses of all 62 runs, every ``POOL_STRIDE``-th step
  (11 904 states). For each state, the raw observation is recovered by undoing the
  source run's normaliser (checked: it reproduces qvel to 2e-2 and the block sensor to
  1e-3). It is then re-normalised with the target network's own statistics, delayed
  5 steps, and given the source run's last 5 actions as the efference queue when the
  target has one. Blind nets ignore the sensor dims. So two networks are compared on
  identical physical states. ``cka_common_torque`` restricts the pool to states
  recorded from torque runs. For servo-vs-torque pairs, half the states, and
  their efference queues, are off the other network's distribution.
* ``cka_init``: the same for the two runs' untrained networks: the random-architecture
  baseline.
* ``cka_phase``: **behaviour-aligned** -- CKA between the two runs' stride-phase-averaged
  flat-course trajectories (50 phase bins x 256 units, each run on its own closed-loop
  data). Compared against ``cka_kin`` (the same for the stride-averaged kinematics of
  ``gait_cycles.npz``) and ``cka_input`` (stride-averaged raw proprioceptive input, each
  channel scaled by its across-run std).

CKA on the pool uses each layer's PCs up to 99.5 % of variance for the cross term
(exact norms), which biases it down by < 0.005.

Also writes ``pca_traj.npz``: per run and layer, the flat phase-averaged trajectory in
its own top-3 PCs and the explained-variance spectrum, for ``plot_pca.py``.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
from gait import CONTACT_H, MIN_SWING, SKIP, _runs_of  # noqa: E402

HERE = Path(__file__).resolve().parent
LAYERS = ["act0", "act1", "act2", "act3"]
#: Input-level controls for the per-run geometry: the normalised observation (proprio
#: only, and everything observed incl. the block sensor), undelayed.
INPUTS = {"proprio": slice(0, 24), "obs": slice(None)}
N_PHASE = 50
K_ALIGN = 10
POOL_COURSES = ("flat", "h0.3_irr1")
POOL_STRIDE = 10
VAR_KEEP = 0.995


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def stride_bounds(d: dict, i: int) -> list[tuple[int, int]]:
    """(start, stop) post-SKIP indices of the valid right-foot strides of episode i."""
    h = d["foot_pos"][SKIP:, i, 0, 1] - d["foot_ground_height"][SKIP:, i, 0]
    contact = h < CONTACT_H
    td = np.array([b for a, b in _runs_of(~contact) if b - a >= MIN_SWING
                   and a > 0 and b < len(contact)])
    if len(td) < 3:
        return []
    med = np.median(np.diff(td))
    return [(a, b) for a, b in zip(td[:-1], td[1:]) if 0.5 * med <= b - a <= 2 * med]


def resample_strides(x: np.ndarray, bounds) -> np.ndarray:
    """[S, N_PHASE, D]: each stride of x [T, D] linearly resampled to N_PHASE phases."""
    grid = np.linspace(0, 1, N_PHASE, endpoint=False)
    out = []
    for a, b in bounds:
        t = np.arange(a, b + 1)
        ph = (t - a) / (b - a)
        out.append(np.stack([np.interp(grid, ph, x[t, c]) for c in range(x.shape[1])], 1))
    return np.stack(out)


def phase_stats(x_eps: np.ndarray, bounds_eps) -> tuple[np.ndarray, float]:
    """Stride-averaged trajectory [N_PHASE, D] and the fraction of variance it explains.

    ``x_eps`` [T, 3, D]; the fraction is between-phase over total variance of the
    resampled stride samples.
    """
    st = np.concatenate([resample_strides(x_eps[:, i], b) for i, b in enumerate(bounds_eps)
                         if b])
    pa = st.mean(0)
    grand = st.reshape(-1, st.shape[-1]).mean(0)
    frac = ((pa - grand) ** 2).sum(-1).mean() / ((st - grand) ** 2).sum(-1).mean()
    return pa, float(frac)


def eig_desc(X: np.ndarray):
    Xc = X - X.mean(0)
    lam, V = np.linalg.eigh(Xc.T @ Xc / len(X))
    return lam[::-1].clip(0), V[:, ::-1], Xc


def pr(lam):
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    xy = np.linalg.norm(X.T @ Y) ** 2
    return float(xy / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


class CKAStats:
    """Low-rank summary of a centred [n, d] activity matrix for many pairwise CKAs."""

    def __init__(self, X: np.ndarray):
        lam, V, Xc = eig_desc(X.astype(np.float64))
        k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), VAR_KEEP) + 1)
        self.R = (Xc @ V[:, :k]).astype(np.float32)     # [n, k]
        self.norm = float(np.sqrt((lam ** 2).sum())) * len(X)   # ||Xc^T Xc||_F

    def __matmul__(self, other: "CKAStats") -> float:
        return float(np.linalg.norm(self.R.T.astype(np.float64) @ other.R) ** 2
                     / (self.norm * other.norm))


def normaliser(arrays):
    std = np.sqrt(np.maximum(arrays["layers/0/M2"] / arrays["layers/0/counter"], 1e-6))
    return arrays["layers/0/mean"], std


def relation(ra, rb):
    diff = [f for f in C.FACTORS if ra[f] != rb[f]]
    if ra.condition == rb.condition and ra.seed_pair == rb.seed_pair:
        rel = "replicate"
    elif ra.seed == rb.seed:
        rel = "same seed"
    elif ra.condition == rb.condition:
        rel = "same condition"
    else:
        rel = "neither"
    return rel, diff


# --------------------------------------------------------------------------------------

def build_pool(runs):
    """Raw (un-normalised) delayed observations, sensor and efference queue of the pool."""
    obs, eff, src = [], [], []
    for _, r in runs.iterrows():
        arrays, _ = C.load_weights(r.wandb_id)
        mean, std = normaliser(arrays)
        for course in POOL_COURSES:
            rec = C.load_rec(r.wandb_id, course)
            raw = rec.acts["0"][:, 0, :24] * std[:24] + mean[:24]                   # [T, 24]
            raw = np.c_[raw, rec.data["block_sensor"][:, 0]]                        # [T, 28]
            raw_del = C.delayed(raw, C.DELAY)
            q = C.efference_queue(rec.data["actions"][:, :1], 5)[:, 0]               # [T, 30]
            t = np.arange(SKIP, rec.T, POOL_STRIDE)
            obs.append(raw_del[t])
            eff.append(q[t])
            src += [(r.wandb_id, bool(r.servo), course)] * len(t)
    src = pd.DataFrame(src, columns=["wandb_id", "servo", "course"])
    return np.concatenate(obs).astype(np.float32), np.concatenate(eff).astype(np.float32), src


def pool_forward(arrays, cfg, stacks, pool_obs, pool_eff):
    mean, std = normaliser(arrays)
    n = len(mean)
    x = (pool_obs[:, :n] - mean) / std
    if int(cfg["net_params"]["efference_length"]):
        x = np.c_[x, pool_eff]
    fm = cfg["net_params"]["network_class"] == "FlatForwardModel"
    return C.actor_forward(stacks, x.astype(np.float32), fm)


def main():
    t0 = time.time()
    runs = C.load_runs()
    pool_obs, pool_eff, pool_src = build_pool(runs)
    subsets = {"": np.ones(len(pool_src), bool), "_torque": ~pool_src.servo.values}
    print(f"pool: {len(pool_src)} states ({(~pool_src.servo).sum()} torque) "
          f"[{time.time() - t0:.0f}s]", flush=True)

    sig = np.load(HERE / "gait_cycles.npz")
    assert list(sig["wandb_id"]) == list(runs.wandb_id)
    kin = sig["sig"].transpose(0, 2, 1)                       # [run, phase, 9]

    rows, traj, spectra = [], {}, {}
    pool_stats = {lay: {} for lay in LAYERS}                  # [layer][(wid, trained)]
    phase_avg = {lay: {} for lay in LAYERS}
    input_phase = {}
    for n_run, (_, r) in enumerate(runs.iterrows()):
        arrays, cfg = C.load_weights(r.wandb_id)
        stacks = C.mlp_stacks(arrays)
        init_stacks = C.mlp_stacks(C.init_arrays(r.wandb_id, int(r.seed)))
        eff_len = int(cfg["net_params"]["efference_length"])
        fm = cfg["net_params"]["network_class"] == "FlatForwardModel"
        mean, std = normaliser(arrays)

        own = {lay: [] for lay in [*LAYERS, *INPUTS]}
        own_init = {lay: [] for lay in LAYERS}
        terr = {lay: [] for lay in [*LAYERS, *INPUTS]}
        flat_x, flat_b = {}, None
        for course in C.COURSE_SETS:
            rec = C.load_rec(r.wandb_id, course)
            names = C.layer_names(rec)
            xin = C.actor_input(rec, eff_len)
            init_out = C.actor_forward(init_stacks, xin, fm)
            for lay in [*LAYERS, *INPUTS]:
                if lay in INPUTS:
                    a = rec.acts["0"][SKIP:, :, INPUTS[lay]]
                else:
                    a = rec.acts[names[lay]][SKIP:]                      # [T', 3, 256]
                    own_init[lay].append(init_out[lay][SKIP:].reshape(-1, a.shape[-1]))
                own[lay].append(a.reshape(-1, a.shape[-1]))
                if course == "flat":
                    flat_x[lay] = a
                else:
                    terr[lay].append(a.reshape(-1, a.shape[-1]))
            if course == "flat":
                flat_b = [stride_bounds(rec.data, i) for i in range(3)]
                raw = rec.acts["0"][SKIP:, :, :24] * std[:24] + mean[:24]
                input_phase[r.wandb_id] = phase_stats(raw, flat_b)[0]

        P_all = pool_forward(arrays, cfg, stacks, pool_obs, pool_eff)
        Pi_all = pool_forward(arrays, cfg, init_stacks, pool_obs, pool_eff)
        for lay in [*LAYERS, *INPUTS]:
            X = np.concatenate(own[lay])
            lam, _, _ = eig_desc(X)
            cum = np.cumsum(lam) / lam.sum()
            a = flat_x[lay]                                              # [T', 3, 256]
            Xf = a.transpose(1, 0, 2).reshape(-1, a.shape[-1])
            lam_f, V_f, Xfc = eig_desc(Xf)
            pa, pfrac = phase_stats(a, flat_b)
            if lay in INPUTS:
                rows.append(dict(
                    wandb_id=r.wandb_id, layer=lay, pr_all=pr(lam), pr_flat=pr(lam_f),
                    n90=int(np.searchsorted(cum, 0.9) + 1), top1=float(cum[0]),
                    top3=float(cum[2]), phase_frac=pfrac, align_terrain=None))
                Vk = V_f[:, :K_ALIGN]
                lam_t, _, Xtc = eig_desc(np.concatenate(terr[lay]))
                rows[-1]["align_terrain"] = float(
                    np.trace(Vk.T @ (Xtc.T @ Xtc / len(Xtc)) @ Vk) / lam_t[:K_ALIGN].sum())
                continue
            phase_avg[lay][r.wandb_id] = pa
            lam_t, _, Xtc = eig_desc(np.concatenate(terr[lay]))
            Vk = V_f[:, :K_ALIGN]
            align = float(np.trace(Vk.T @ (Xtc.T @ Xtc / len(Xtc)) @ Vk) / lam_t[:K_ALIGN].sum())
            traj[f"{r.wandb_id}/{lay}"] = (pa - Xf.mean(0)) @ V_f[:, :3]
            spectra[f"{r.wandb_id}/{lay}"] = (lam_f / lam_f.sum())[:20]

            P, Pi = P_all[lay], Pi_all[lay]
            for sfx, m in subsets.items():
                pool_stats[lay][(r.wandb_id, True, sfx)] = CKAStats(P[m])
                pool_stats[lay][(r.wandb_id, False, sfx)] = CKAStats(Pi[m])
            rows.append(dict(
                wandb_id=r.wandb_id, layer=lay, pr_all=pr(lam), pr_flat=pr(lam_f),
                n90=int(np.searchsorted(cum, 0.9) + 1), top1=float(cum[0]),
                top3=float(cum[2]), phase_frac=pfrac, align_terrain=align,
                cka_init_own=cka(X, np.concatenate(own_init[lay])),
                cka_init_common=pool_stats[lay][(r.wandb_id, True, "")]
                @ pool_stats[lay][(r.wandb_id, False, "")]))
        print(f"{n_run + 1}/{len(runs)} {r.wandb_id} {r.condition} (act3): "
              + " ".join(f"{k}={rows[-3][k]:.3f}" for k in
                         ("pr_all", "phase_frac", "align_terrain", "cka_init_own"))
              + f" [{time.time() - t0:.0f}s]", flush=True)

    meta = runs[["wandb_id", "condition", "arch", *C.FACTORS, "seed", "seed_pair", "reward_480M"]]
    pd.DataFrame(rows).merge(meta, on="wandb_id").to_csv(
        HERE / "pca_runs.csv", index=False, float_format="%.5g")

    # input channels scaled by their across-run std, so no channel dominates by units
    ip = np.stack([input_phase[w] for w in runs.wandb_id])
    ip = ip / ip.reshape(-1, 24).std(0)
    pairs = []
    for a, b in itertools.combinations(range(len(runs)), 2):
        ra, rb = runs.iloc[a], runs.iloc[b]
        rel, diff = relation(ra, rb)
        base = dict(a=ra.wandb_id, b=rb.wandb_id, relation=rel, n_diff=len(diff),
                    diff="+".join(diff) or "-", same_arch=ra.arch == rb.arch,
                    cka_kin=cka(kin[a], kin[b]), cka_input=cka(ip[a], ip[b]))
        for lay in LAYERS:
            st = pool_stats[lay]
            row = dict(base, layer=lay,
                       cka_phase=cka(phase_avg[lay][ra.wandb_id], phase_avg[lay][rb.wandb_id]))
            for sfx in subsets:
                row[f"cka_common{sfx}"] = (st[(ra.wandb_id, True, sfx)]
                                           @ st[(rb.wandb_id, True, sfx)])
            row["cka_init"] = st[(ra.wandb_id, False, "")] @ st[(rb.wandb_id, False, "")]
            pairs.append(row)
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(HERE / "pca_pairs.csv", index=False, float_format="%.5g")
    np.savez_compressed(HERE / "pca_traj.npz",
                        keys=np.array(list(traj), dtype="U32"),
                        traj=np.stack(list(traj.values())),
                        spectra=np.stack(list(spectra.values())))

    pr_ = pd.read_csv(HERE / "pca_runs.csv")
    print(pr_.groupby("layer")[["pr_all", "n90", "top3", "phase_frac", "align_terrain",
                                "cka_init_own", "cka_init_common"]].median().round(3))
    print(pairs.groupby(["layer", "relation"])[["cka_common", "cka_init", "cka_phase",
                                                "cka_kin", "cka_input"]].median().round(3))
    print(f"done [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
