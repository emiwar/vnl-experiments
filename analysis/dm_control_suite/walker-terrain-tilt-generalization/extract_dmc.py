"""Tilted blocks scored on **256 random courses** per run (``eval_dmc``), instead of the
3 fixed courses of ``extract.py`` / ``extract_matched.py``.

The fixed-course score is 3 episodes per run and tilt, with run reliability ~0.75 at
0 deg and ~0.44 at 30 deg. ``eval_dmc`` (``vnl_experiments/dmc/eval_courses.py``) walks
each run over 256 courses drawn from the training distribution (0.3 m blocks,
irregularity 1, gap 1), every course at every tilt level with the same blocks, the same
uphill/downhill signs and the same start pose, so levels are paired course by course.
Only per-episode return and distance are kept. Every run walks the same 256 x 7 courses
(``courses_sha256`` pinned below).

Checkpoints read, as ``basis``:

* ``budget_480M`` -- the 84 runs of ``runs.csv`` (extract.py's selection) at 480 215 040.
* ``reward_800`` / ``reward_850`` -- every run of the
  [`walker-terrain-matched-reward`](../walker-terrain-matched-reward/) selection (cohorts
  ``factors``, ``size``, ``delay``) at its matched checkpoint, recomputed with that
  folder's ``build`` and checked against its committed ``data.csv``. The tilt analysis
  proper uses the ``factors`` cohort; the others ride along because they were evaluated.

Writes, in ``dmc/``: ``data.csv`` (one row per basis x run x tilt: mean, SD and
even/odd-course half means of return, mean and SD of distance), ``coverage.txt``,
``provenance.txt``.

    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract_dmc.py
    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract_dmc.py --check

There is no ``--refresh``: both selections are frozen in their own folders.
"""

import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from vnl_experiments.artifacts import Store, get_producer
from vnl_experiments.wandb_utils import pipeline

HERE = Path(__file__).resolve().parent
OUT = HERE / "dmc"
MR_DIR = HERE.parent / "walker-terrain-matched-reward"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load("wttg_extract", HERE / "extract.py")
MR = _load("wtmr_extract", MR_DIR / "extract.py")

STEP = T.STEP
N_COURSES = 256
TILTS = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
#: Pinned; main() stops if the course generator would now give different courses.
COURSES_SHA256 = "7d922071dc040902e1a0390a985f35b67d3bd765cf7f0387c851fd5daca896b6"
FACTORS = ["forward_model", "sensor", "privileged_critic", "efference", "servo"]
_TOKEN = {"forward_model": "fm", "sensor": "sensor", "privileged_critic": "priv",
          "efference": "eff", "servo": "servo"}


def cell_name(r) -> str:
    parts = [("eff", r["efference"]), ("fm", r["forward_model"]), ("servo", r["servo"]),
             ("sensor", r["sensor"]), ("priv", r["privileged_critic"])]
    return "+".join(p for p, on in parts if on) or "(none)"


def targets() -> pd.DataFrame:
    """One row per (basis, run): which checkpoint to read, and what describes the run."""
    runs = pipeline.resolve_selection(HERE, T.CONDITIONS, refresh=False, project=T.PROJECT)
    fac = T.F.factor_frame(runs)
    budget = pd.DataFrame({
        "basis": "budget_480M", "cohort": "factors", "wandb_id": runs["wandb_id"],
        **{f: fac[f if f != "sensor" else "blind"].astype(bool) for f in FACTORS},
        "seed_pair": [f"i{int(a)}/p{int(b)}" for a, b in zip(runs["seed"], runs["config.seed"])],
        "actor": "4x256", "delay_k": 5, "ckpt_step": STEP, "train_reward": np.nan,
    })
    budget["sensor"] = ~budget["sensor"]          # factor_frame has ``blind``
    budget["cell"] = budget.apply(cell_name, axis=1)

    mr_runs = pipeline.resolve_selection(MR_DIR, MR.CONDITIONS, refresh=False,
                                          project=MR.PROJECT)
    ck = MR.build(mr_runs, Store())
    committed = pd.read_csv(MR_DIR / "data.csv").set_index("wandb_id")
    cols = [f"{p}_{lv}" for lv in MR.LEVELS for p in ("ckpt", "ckpt_ok")]
    mine = ck.set_index("wandb_id")[cols].astype(float)
    if not mine.equals(committed.loc[mine.index, cols].astype(float)):
        raise SystemExit(f"checkpoints disagree with {MR_DIR.name}/data.csv")
    matched = []
    for _, r in ck.iterrows():
        tokens = set(r["cell"].split("+"))
        for lv in MR.LEVELS:
            if not r[f"ckpt_ok_{lv}"]:
                continue
            matched.append({
                "basis": f"reward_{lv}", "cohort": r["cohort"], "wandb_id": r["wandb_id"],
                **{f: _TOKEN[f] in tokens for f in FACTORS},
                "seed_pair": r["seed_pair"], "actor": r["actor"], "delay_k": int(r["delay_k"]),
                "ckpt_step": int(r[f"ckpt_{lv}"]),
                "train_reward": round(float(r[f"reward_ckpt_{lv}"]), 2),
                "cell": r["cell"]})
    return pd.concat([budget, pd.DataFrame(matched)], ignore_index=True)


def build(tg: pd.DataFrame, store: Store):
    producer = get_producer("eval_dmc")
    rows, stamps, missing = [], [], []
    for _, t in tg.iterrows():
        spec = producer.spec(step=int(t["ckpt_step"]), n_courses=N_COURSES)
        if spec["courses_sha256"] != COURSES_SHA256 or spec["tilts_deg"] != TILTS:
            raise SystemExit(f"eval_dmc spec drifted: {spec}")
        sid = producer.spec_id(spec)
        entry = store.lookup("eval_dmc", t["wandb_id"], sid)
        if entry is None:
            missing.append((t["basis"], t["wandb_id"], sid))
            continue
        res = entry.resolved
        if int(res["checkpoint_step"]) != int(t["ckpt_step"]) or res["n_nan"]:
            raise SystemExit(f"{t['wandb_id']} {sid}: step {res['checkpoint_step']}, "
                             f"{res['n_nan']} NaN episodes")
        p = entry.producer
        stamps.append({"basis": t["basis"], "commit": p.get("git_commit"),
                       "dirty": p.get("repos", {}).get("vnl_experiments", {}).get("dirty"),
                       "gpu": p.get("gpu"), "impl": res.get("impl"),
                       "mujoco": p.get("packages", {}).get("mujoco"),
                       "warp": p.get("packages", {}).get("warp-lang"),
                       "jax": p.get("packages", {}).get("jax"),
                       "nnx_ppo": p.get("repos", {}).get("nnx_ppo", {}).get("commit", "")[:8],
                       "network_class": res.get("network_class"),
                       "terrain_matches": res.get("training_terrain_matches")})
        with np.load(store.root / entry.path) as z:
            ret, dist = z["return"], z["distance_m"]          # [tilt, course]
            if list(map(float, z["tilts_deg"])) != TILTS or ret.shape != (7, N_COURSES):
                raise SystemExit(f"{entry.path}: unexpected layout")
        base = t.drop(labels=[]).to_dict()
        for i, tilt in enumerate(TILTS):
            rows.append({**base, "tilt_deg": int(tilt), "n_courses": N_COURSES,
                         "return": ret[i].mean(), "return_sd": ret[i].std(ddof=1),
                         "return_even": ret[i, 0::2].mean(), "return_odd": ret[i, 1::2].mean(),
                         "distance_m": dist[i].mean(), "distance_sd": dist[i].std(ddof=1)})
    df = pd.DataFrame(rows).sort_values(["basis", "cohort", "wandb_id", "tilt_deg"])
    return df.reset_index(drop=True), stamps, missing


def coverage_text(tg: pd.DataFrame, missing: list) -> str:
    lines = ["eval_dmc coverage: one artifact per (basis, run).", ""]
    per = tg.groupby(["basis", "cohort"]).size()
    miss = Counter((b, tg[(tg.basis == b) & (tg.wandb_id == w)].cohort.iloc[0])
                   for b, w, _ in missing)
    for (b, c), n in per.items():
        lines.append(f"{b:<12} {c:<8} {n - miss.get((b, c), 0)}/{n}")
    lines.append("")
    lines.append("GAPS: none" if not missing else
                 "GAPS:\n" + "\n".join(f"  {b} {w} {s}" for b, w, s in missing))
    return "\n".join(lines) + "\n"


def provenance_text(stamps: list[dict]) -> str:
    frame = pd.DataFrame(stamps)
    lines = ["Producer stacks of the eval_dmc artifacts read, per basis.", ""]
    for b, g in frame.groupby("basis"):
        lines.append(f"{b}: {len(g)} artifacts")
        for col in ("commit", "dirty", "impl", "mujoco", "warp", "jax", "nnx_ppo", "gpu",
                    "network_class", "terrain_matches"):
            cnt = Counter(map(str, g[col]))
            lines.append(f"    {col:<15} " + ", ".join(f"{k} ({v})" for k, v in cnt.most_common()))
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = pipeline.parse_args(__doc__)
    OUT.mkdir(exist_ok=True)
    tg = targets()
    df, stamps, missing = build(tg, Store())
    cov = coverage_text(tg, missing)
    print(cov)
    print(df.groupby(["basis", "tilt_deg"])["return"].describe().round(1).to_string())
    if not args.check:
        (OUT / "coverage.txt").write_text(cov)
        (OUT / "provenance.txt").write_text(provenance_text(stamps))
    ok = pipeline.write_csv(df.round(3), OUT / "data.csv", check=args.check)
    if args.check and not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
