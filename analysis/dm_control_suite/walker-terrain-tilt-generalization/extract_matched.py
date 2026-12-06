"""Tilted blocks at **matched training reward**: every factor combination read at the
checkpoint where it first became equally good on the (flat-topped) training terrain.

``extract.py`` reads every run at one budget (480 M), so a factor that speeds up
learning also looks like a factor that helps generalization. Here each run is instead read
at the checkpoint chosen by
[`walker-terrain-matched-reward`](../walker-terrain-matched-reward/): the first checkpoint
at or after the training eval curve (``eval/episode_reward/mean``, 256 episodes on
random training terrain) first reaches ``L`` = 800 or 850. Every run in a level is
therefore equally good on untilted blocks, by construction, and is then walked over the
same 0-30 deg tilt sweep as the main analysis.

Cohort: the ``factors|<cell>`` cohort of ``walker-terrain-matched-reward`` -- the 16
privileged-critic cells of ``walker-terrain-factors`` (delay 5, actor 4x256), as frozen in
that folder's ``runs.csv``. Its ``size`` and ``delay`` cohorts are not used: they vary
other things. The privileged critic is on in every cell, so there are four factors here
(efference copy, forward model, servo, block sensor) and 16 combinations.

The checkpoint is recomputed from the ``history`` artifacts with that folder's own code
(``build``) and checked against its committed ``data.csv``, so the two folders cannot
disagree about which checkpoint a run is read at.

Readouts as in ``extract.py`` (``episode_rows``). Writes, in ``matched/``: ``runs.csv``
(the frozen selection), ``data.csv`` (one row per level x run x tilt x episode),
``coverage.txt``, ``provenance.txt``.

    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract_matched.py
    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract_matched.py --check

``--refresh`` re-selects from the run index with the matched-reward folder's selectors;
without it the selection is ``matched/runs.csv``, seeded once from the matched-reward
folder's frozen ``runs.csv``.
"""

import importlib.util
from collections import Counter
from pathlib import Path

import pandas as pd

from vnl_experiments.artifacts import Store, get_producer
from vnl_experiments.wandb_utils import pipeline

HERE = Path(__file__).resolve().parent
OUT = HERE / "matched"
MR_DIR = HERE.parent / "walker-terrain-matched-reward"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MR = _load("wtmr_extract", MR_DIR / "extract.py")
T = _load("wttg_extract", HERE / "extract.py")

PROJECT = MR.PROJECT
LEVELS = MR.LEVELS
COHORT = "factors"
CONDITIONS = {k: v for k, v in MR.CONDITIONS.items() if k.startswith(COHORT + "|")}
COURSE_SETS = T.COURSE_SETS
FACTORS = ["forward_model", "sensor", "efference", "servo"]
_TOKEN = {"forward_model": "fm", "sensor": "sensor", "efference": "eff", "servo": "servo"}


def seed_selection() -> None:
    """First run: freeze the matched-reward folder's own selection of this cohort."""
    if pipeline.selection_path(OUT).exists():
        return
    mr = pipeline.read_selection(MR_DIR)
    mine = mr[mr.condition.str.startswith(COHORT + "|")]
    OUT.mkdir(exist_ok=True)
    mine.to_csv(pipeline.selection_path(OUT), index=False)
    print(f"seeded {pipeline.selection_path(OUT)} with {len(mine)} runs from {MR_DIR.name}")


def checkpoints(runs: pd.DataFrame, store: Store) -> pd.DataFrame:
    ck = MR.build(runs, store)
    committed = pd.read_csv(MR_DIR / "data.csv").set_index("wandb_id")
    cols = [f"{p}_{lv}" for lv in LEVELS for p in ("ckpt", "ckpt_ok")]
    mine = ck.set_index("wandb_id")[cols]
    theirs = committed.loc[mine.index, cols]
    if not mine.astype(float).equals(theirs.astype(float)):
        diff = mine.astype(float).compare(theirs.astype(float))
        raise SystemExit(f"checkpoints disagree with {MR_DIR.name}/data.csv:\n{diff}")
    return ck


def build(ck: pd.DataFrame, store: Store) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    producer = get_producer("activations_dmc")
    rows, stamps, cover = [], [], []
    for _, r in ck.iterrows():
        tokens = set(r["cell"].split("+"))
        base = {"wandb_id": r["wandb_id"], "cell": r["cell"],
                **{f: _TOKEN[f] in tokens for f in FACTORS},
                "seed_pair": r["seed_pair"], "budget": int(r["budget"])}
        for lv in LEVELS:
            if not r[f"ckpt_ok_{lv}"]:
                continue
            step = int(r[f"ckpt_{lv}"])
            shas = set()
            for tilt, course in COURSE_SETS.items():
                sid = producer.spec_id(producer.spec(course=course, step=step))
                entry = store.lookup("activations_dmc", r["wandb_id"], sid)
                cover.append({"level": lv, "tilt_deg": tilt, "cell": r["cell"],
                              "have": entry is not None})
                if entry is None:
                    continue
                res = entry.resolved
                if int(res["checkpoint_step"]) != step:
                    raise SystemExit(f"{r['wandb_id']} {sid}: step {res['checkpoint_step']}")
                shas.add(res["source_sha256"])
                p = entry.producer
                stamps.append({"level": lv, "tilt_deg": tilt, "commit": p.get("git_commit"),
                               "gpu": p.get("gpu"), "impl": res.get("impl"),
                               "mujoco": p.get("packages", {}).get("mujoco"),
                               "warp": p.get("packages", {}).get("warp-lang")})
                for ep in T.episode_rows(store.root / entry.path):
                    rows.append({**base, "level": lv, "ckpt_step": step,
                                 "train_reward": round(float(r[f"reward_ckpt_{lv}"]), 2),
                                 "tilt_deg": tilt, **ep})
            if len(shas) > 1:
                raise SystemExit(f"{r['wandb_id']} @ {lv}: different weights {shas}")
    df = pd.DataFrame(rows).sort_values(["level", "wandb_id", "tilt_deg", "episode"])
    return df.reset_index(drop=True), stamps, cover


def coverage_text(ck: pd.DataFrame, cover: list[dict]) -> str:
    c = pd.DataFrame(cover)
    lines = [f"{len(ck)} runs in the cohort ({COHORT}|*). A run is evaluable at a level if "
             "it trained past that level's checkpoint (ckpt_ok in the matched-reward "
             "folder).", ""]
    for lv in LEVELS:
        ok = ck[f"ckpt_ok_{lv}"]
        lines.append(f"level {lv}: {int(ok.sum())}/{len(ck)} runs evaluable")
        per = ck.groupby("cell")[f"ckpt_ok_{lv}"].agg(["sum", "size"])
        for cell, (n_ok, n) in per.iterrows():
            lines.append(f"    {cell:<28} {int(n_ok)}/{int(n)}")
        got = c[c.level == lv].groupby("tilt_deg").have.agg(["sum", "size"])
        lines.append("  recordings per tilt: " + ", ".join(
            f"{t}°: {int(s)}/{int(n)}" for t, (s, n) in got.iterrows()))
        lines.append("")
    missing = c[~c.have]
    lines.append("GAPS: none" if missing.empty else
                 f"GAPS: {len(missing)} recordings missing\n{missing.to_string()}")
    return "\n".join(lines) + "\n"


def provenance_text(stamps: list[dict]) -> str:
    frame = pd.DataFrame(stamps)
    lines = ["Producer stacks of the matched-reward activations_dmc recordings.", ""]
    for (lv, tilt), g in frame.groupby(["level", "tilt_deg"]):
        lines.append(f"level {lv}, tilt {tilt:>2} deg: {len(g)} recordings")
        for col in ("commit", "impl", "mujoco", "warp", "gpu"):
            cnt = Counter(map(str, g[col]))
            lines.append(f"    {col:<7} " + ", ".join(f"{k} ({v})" for k, v in cnt.most_common()))
    return "\n".join(lines) + "\n"


def main() -> None:
    args = pipeline.parse_args(__doc__)
    if not args.refresh:
        seed_selection()
    OUT.mkdir(exist_ok=True)
    runs = pipeline.resolve_selection(OUT, CONDITIONS, refresh=args.refresh,
                                      sync=args.sync, project=args.project or PROJECT)
    store = Store()
    ck = checkpoints(runs, store)
    df, stamps, cover = build(ck, store)

    cov = coverage_text(ck, cover)
    print(cov)
    print(df.groupby(["level", "tilt_deg"])["return"].describe().round(1).to_string())
    if not args.check:
        (OUT / "coverage.txt").write_text(cov)
        (OUT / "provenance.txt").write_text(provenance_text(stamps))
    ok = pipeline.write_csv(df, OUT / "data.csv", check=args.check)
    if args.check and not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
