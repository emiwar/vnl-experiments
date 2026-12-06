"""Which walker-terrain factors help a policy generalize to tilted blocks it never trained on?

The cohort is the ``walker-terrain-factors`` grid (WalkerWalkTerrain, 0.3 m irregular
blocks, delay 5, actor 4x256; five factors: efference copy, explicit forward model, block
sensor, privileged critic, servo actuators), restricted to runs that reached the
480 215 040 checkpoint. Every run is read at that checkpoint.

Each run walks the three fixed training-distribution courses ``h0.3_irr1_s{0,1,2}``
(the ``h0.3_irr1`` course set, the 0 deg point) and their tilted twins
``h0.3_irr1_s{i}_tilt{θ}``: the same blocks, every non-buried block's top rotated by
exactly θ, uphill or downhill, with the same signs at every θ
(``vnl_experiments/envs/walker_courses.py``). Training blocks are always flat-topped,
so θ > 0 is out of distribution for every run, sensor or blind (the block sensor reads
the untilted twin's values). Episode ``i`` of every set is the same course up to tilt,
so episodes are paired across θ as well as across runs.

The tilt levels are whatever is in the store: 0, 10, 20, 30 first; 5, 15, 25 once
pulled. ``coverage.txt`` names any gap and ``data.csv`` carries the levels present.

Readouts, per (run, tilt, episode), from the ``activations_dmc`` recordings (1000
deterministic steps on the bare eval env, unscaled reward, no early termination):

* ``return``: sum of per-step reward, 0..1000.
* ``distance_m``: torso x travelled (last step minus first), metres in 25 s. A
  competence measure that is linear in what it measures, unlike reward, which saturates
  at 1 m/s and multiplies a stand term by a move term.
* ``down_frac``: fraction of steps with the torso less than 0.6 m above the ground under
  the lower foot -- half the reward's 1.2 m stand height, where its standing term has
  fallen to ~0.1. Torso height has no clean "fallen" mode (checked over 40 recordings),
  so this is a threshold, not a category; read it as "time spent low".
* ``upright``: mean of the reward's upright term, (1 + torso zz) / 2.

Run it
------
    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract.py
    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract.py --refresh
    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract.py --check

Writes ``runs.csv``, ``data.csv`` (one row per run x tilt x episode), ``provenance.txt``
(the recordings' producer stacks, per course set), ``comparability.txt`` and
``coverage.txt``.
"""

import importlib.util
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from vnl_experiments.artifacts import Store, get_producer
from vnl_experiments.wandb_utils import comparability_report, pipeline

HERE = Path(__file__).resolve().parent
FACTORS_DIR = HERE.parent / "walker-terrain-factors"


def _load_factors_module():
    spec = importlib.util.spec_from_file_location("wtf_extract", FACTORS_DIR / "extract.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = _load_factors_module()
PROJECT = F.PROJECT
STEP = 480_215_040
#: Course set per tilt level (degrees). 0 is the untilted training-distribution set.
COURSE_SETS = {0: "h0.3_irr1", **{d: f"h0.3_irr1_tilt{d}" for d in (5, 10, 15, 20, 25, 30)}}
#: Pinned; main() stops if the producer would now mint different ids.
SPEC_IDS = {
    0: "dact-h0.3_irr1-s0480215040-20e9a69f",
    5: "dact-h0.3_irr1_tilt5-s0480215040-076a5c23",
    10: "dact-h0.3_irr1_tilt10-s0480215040-9112ab90",
    15: "dact-h0.3_irr1_tilt15-s0480215040-319fe1d5",
    20: "dact-h0.3_irr1_tilt20-s0480215040-dfb59234",
    25: "dact-h0.3_irr1_tilt25-s0480215040-046314c9",
    30: "dact-h0.3_irr1_tilt30-s0480215040-aa6d9c9d",
}
REQUIRES = ["index"] + [f"activations_dmc:{sid}" for sid in SPEC_IDS.values()]

TORSO_Z0 = 1.3       # torso height at qpos rootz = 0 (walker.xml)
DOWN_HEIGHT = 0.6    # half the reward's stand height (walker._STAND_HEIGHT = 1.2)
FACTORS = F.FACTORS


def _reached(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["summary._step"], errors="coerce").ge(STEP)


def _with_checkpoint(selector):
    def sel(df: pd.DataFrame) -> pd.Series:
        return selector(df) & _reached(df)
    return sel


#: The factor grid's cells, restricted to runs that have the 480 M checkpoint.
CONDITIONS = {name: _with_checkpoint(sel) for name, sel in F.CONDITIONS.items()}


# --------------------------------------------------------------------------------------
# readouts
# --------------------------------------------------------------------------------------

def episode_rows(path: Path) -> list[dict]:
    with h5py.File(path) as f:
        reward = f["reward"][()]                       # [T, N]
        terms = f["reward_terms"][()]                  # [T, N, 4]
        qpos = f["qpos"][()]                           # [T, N, 9]
        ground = f["foot_ground_height"][()]           # [T, N, 2]
        names = [str(n) for n in f.attrs["course_names"]]
        dones = f["dones"][()]
    torso_above = TORSO_Z0 + qpos[..., 0] - ground.min(axis=-1)
    rows = []
    for i, name in enumerate(names):
        rows.append({
            "episode": i,
            "course": name,
            "return": float(reward[:, i].sum()),
            "distance_m": float(qpos[-1, i, 1] - qpos[0, i, 1]),
            "down_frac": float((torso_above[:, i] < DOWN_HEIGHT).mean()),
            "upright": float(terms[:, i, 1].mean()),
            "any_done": bool(dones[:, i].any()),
        })
    return rows


def build(runs: pd.DataFrame, store: Store) -> tuple[pd.DataFrame, list[dict]]:
    factors = F.factor_frame(runs)
    rows, stamps = [], []
    for i, r in runs.iterrows():
        wid = r["wandb_id"]
        base = {
            "wandb_id": wid,
            "condition": r["condition"],
            **{f: bool(factors.at[i, f]) for f in FACTORS},
            "seed_pair": f"i{int(r['seed'])}/p{int(r['config.seed'])}",
            "network_class": r["net_params.network_class"],
        }
        shas = set()
        for tilt, sid in SPEC_IDS.items():
            entry = store.lookup("activations_dmc", wid, sid)
            if entry is None:
                continue  # coverage.txt names the gap
            res = entry.resolved
            if int(res["checkpoint_step"]) != STEP:
                raise SystemExit(f"{wid} {sid}: checkpoint {res['checkpoint_step']}")
            shas.add(res["source_sha256"])
            p = entry.producer
            stamps.append({"tilt_deg": tilt, "commit": p.get("git_commit"),
                           "dirty": p.get("repos", {}).get("vnl_experiments", {}).get("dirty"),
                           "mujoco": p.get("packages", {}).get("mujoco"),
                           "warp": p.get("packages", {}).get("warp-lang"),
                           "jax": p.get("packages", {}).get("jax"),
                           "nnx_ppo": p.get("repos", {}).get("nnx_ppo", {}).get("commit", "")[:8],
                           "gpu": p.get("gpu"), "impl": res.get("impl")})
            for ep in episode_rows(store.root / entry.path):
                rows.append({**base, "tilt_deg": tilt, **ep})
        if len(shas) > 1:
            raise SystemExit(f"{wid}: recordings come from different weights {shas}")
    df = pd.DataFrame(rows)
    order = ["wandb_id", "tilt_deg", "episode"]
    return df.sort_values(order).reset_index(drop=True), stamps


def provenance_text(stamps: list[dict]) -> str:
    lines = ["Producer stacks of the activations_dmc recordings, per tilt level.",
             "Counts are recordings (one per run).", ""]
    frame = pd.DataFrame(stamps)
    for tilt, g in frame.groupby("tilt_deg"):
        lines.append(f"tilt {tilt:>2} deg ({COURSE_SETS[tilt]}): {len(g)} recordings")
        for col in ("commit", "dirty", "impl", "mujoco", "warp", "jax", "nnx_ppo", "gpu"):
            c = Counter(map(str, g[col]))
            lines.append(f"    {col:<8} " + ", ".join(f"{k} ({v})" for k, v in c.most_common()))
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = pipeline.parse_args(__doc__)
    runs = pipeline.resolve_selection(HERE, CONDITIONS, refresh=args.refresh,
                                      sync=args.sync, project=args.project or PROJECT)
    pipeline.write_coverage(runs, REQUIRES, HERE)

    producer = get_producer("activations_dmc")
    for tilt, sid in SPEC_IDS.items():
        now = producer.spec_id(producer.spec(course=COURSE_SETS[tilt], step=STEP))
        if now != sid:
            raise SystemExit(f"activations_dmc spec id drifted for {tilt} deg: {now} != {sid}")
    F.check_invariants(runs)

    df, stamps = build(runs, Store())
    levels = df.groupby("tilt_deg").wandb_id.nunique()
    text = (f"{len(runs)} runs; recordings per tilt level:\n{levels.to_string()}\n\n"
            + df.groupby(["tilt_deg"])[["return", "distance_m", "down_frac"]]
                .describe().round(2).to_string())
    print(text)
    if not args.check:
        (HERE / "provenance.txt").write_text(provenance_text(stamps))
        report = (comparability_report(runs, invariant_cols=F.INVARIANTS,
                                       group_col="condition")
                  + "\n\n--- DESIGN AXES: expected to vary ---\n"
                  + comparability_report(runs, invariant_cols=F.DESIGN_AXES,
                                         group_col="condition")
                  + "\n" + text + "\n")
        (HERE / "comparability.txt").write_text(report)

    ok = pipeline.write_csv(df, HERE / "data.csv", check=args.check)
    if args.check and not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
