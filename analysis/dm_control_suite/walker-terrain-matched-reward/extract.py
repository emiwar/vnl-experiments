"""WalkerWalkTerrain checkpoints matched on training eval reward rather than on budget.

Earlier walker-terrain analyses read every run at one budget (480 M). That compares a
converged easy configuration with a half-trained hard one. This folder picks, per run, the
**first checkpoint at or after the eval curve first reaches a fixed reward level**, so
harder configurations are read later in training. The offline evaluations (``activations_dmc``
on the fixed courses) are then run on those checkpoints. Two levels are tabulated, 800
and 850; :data:`LEVELS` holds them.

Cohorts (all WalkerWalkTerrain, 0.3 m blocks, irregularity 1, ``min_std`` 0.001, no motor
noise, no distillation, **privileged critic** -- ``FlatForwardModel`` always is):

* ``factors|<cell>`` -- the 16 privileged-critic cells of ``walker-terrain-factors``
  (delay 5, actor 4x256); cell names as there (``eff``, ``fm``, ``servo``, ``sensor``,
  ``priv``).
* ``size|<cell>|4x<w>`` -- actor width 64/128/512/1024 at depth 4, in the same cells
  (the ``factors`` cohort of ``walker-terrain-network-size``, plus the four 4xW shapes of
  its ``eff+priv`` sweep, plus five 4x128 runs of 2026-11-23 that folder predates). The
  4x256 point of each cell is the ``factors`` cohort.
* ``delay|<cell>|d<k>`` -- ``DelayedMLP`` with ``efference_length == delay_k``, actor
  4x256, no servo, blind and observed: the delay sweeps of ``walker-terrain-first-look``.
  Delay 5 is the ``factors`` cohort (``eff+priv`` / ``eff+sensor+priv``). There are no
  forward-model or no-efference delay sweeps on this task yet (2026-12-03).

Readouts, per level ``L``
-------------------------
* ``cross_L``: first eval step at which ``eval/episode_reward/mean`` (unscaled, 256
  episodes) is >= L, over the run's **whole** history, not only the first 480 M.
  ``reward_cross_L`` is that eval's value.
* ``cross3_L``: the same for the 3-point rolling mean. If it is much later than
  ``cross_L``, the first crossing was a spike.
* ``ckpt_L``: the first checkpoint at or after ``cross_L``. Checkpoints are not logged,
  so this is computed from the trainer's rule (``nnx_ppo.algorithms.ppo._should_run``):
  a checkpoint is written on the first PPO iteration whose step count enters a new
  ``checkpoint_every_steps`` bucket, and iterations are ``n_envs * rollout_length`` steps
  (245 760 here). So bucket ``k`` is saved at ``ceil(k * every / iter) * iter``. A resumed
  run restarts the bucket count from the restored step, which keeps the same grid. The
  rule reproduces the 480 215 040 checkpoint the ``weights`` artifacts were exported from.
* ``ckpt_ok_L``: the run trained at least to ``ckpt_L`` (``summary._step``). Runs that
  crossed and then crashed before the next checkpoint are False.
* ``reward_ckpt_L``: mean of the eval points within 10 M steps of ``ckpt_L``: the reward
  that checkpoint should give, give or take one eval's noise.

Every run in the cohort is kept in ``data.csv``, including runs that never reach ``L``
(``cross_L`` NaN). ``eval_list_<L>.tsv`` lists only the runs that can be evaluated
(``ckpt_ok_L``). It has one line per run with the run id and checkpoint step, and is what
``run_activations.sh`` takes on the cluster.

Selection bias
--------------
In a hard cell, only the luckiest seeds (or only the 2 G / 4 G runs) reach ``L``. At a
fixed reward, a hard cell therefore averages over fewer runs, and better ones, than an easy
cell. Read the per-cell counts in ``coverage.txt`` / ``comparability.txt`` alongside any
result.

Run it
------
    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-matched-reward/extract.py
    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-matched-reward/extract.py --sync --refresh
    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-matched-reward/extract.py --check

Writes ``runs.csv``, ``data.csv``, ``eval_list_{800,850}.tsv``, ``comparability.txt``,
``coverage.txt``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vnl_experiments.artifacts import Store, get_producer
from vnl_experiments.wandb_utils import comparability_report, pipeline

HERE = Path(__file__).resolve().parent
PROJECT = "emiwar-team/nnx-ppo-delays"
HISTORY_SPEC_ID = "hist2000-8b97281e"
REQUIRES = ["index", f"history:{HISTORY_SPEC_ID}"]
KEY = "eval/episode_reward/mean"

LEVELS = (800, 850)
NEAR = 10_000_000
HEIGHT = 0.3
BASE_DELAY = 5
MIN_STD = 0.001
PRE_EVAL_FIX_COMMIT = "d168093"
CTRL_DT = 0.025
DEFAULT_ACTOR = json.dumps([256] * 4)
SIZE_WIDTHS = (64, 128, 512, 1024)

INVARIANTS = [
    "config.ppo.n_envs",
    "config.ppo.rollout_length",
    "config.ppo.learning_rate",
    "config.ppo.n_epochs",
    "config.ppo.n_minibatches",
    "config.ppo.clip_range",
    "config.ppo.discounting_factor",
    "config.ppo.gae_lambda",
    "config.checkpoint_every_steps",
    "config.eval.every_steps",
    "config.eval.n_envs",
    "config.eval.max_episode_length",
    "env_params.reward_scale",
    "env_params.episode_length",
    "env_params.ctrl_dt",
    "env_params.terrain.height",
    "env_params.terrain.irregularity",
    "env_params.terrain.gap",
    "env_params.terrain.num_blocks",
    "env_params.impl",
    "net_params.min_std",
    "net_params.entropy_weight",
    "net_params.critic_hidden_sizes",
    "net_params.normalize_obs",
    "repos.nnx_ppo.commit",
    "repos.vnl_playground.commit",
]
DESIGN_AXES = [
    "net_params.network_class",
    "net_params.delay_k",
    "net_params.efference_length",
    "net_params.actor_hidden_sizes",
    "env_params.servo_kp",
    "env_params.terrain.observed",
    "config.ppo.total_steps",
    "summary._step",
    "state",
    "git_commit",
    "seed",
    "config.seed",
]


# --------------------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------------------

def _noise(df: pd.DataFrame) -> pd.Series:
    if "net_params.motor_noise_std" not in df.columns:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df["net_params.motor_noise_std"], errors="coerce").fillna(0.0)


def _fm(df):
    return df["net_params.network_class"].eq("FlatForwardModel")


def _priv(df):
    return _fm(df) | df["net_params.privileged_critic"].map(lambda v: v is not False)


def _eff(df):
    return pd.to_numeric(df["net_params.efference_length"]).fillna(0)


def _kp(df):
    return pd.to_numeric(df["env_params.servo_kp"]).fillna(0.0)


def cell_of(df: pd.DataFrame) -> pd.Series:
    """walker-terrain-factors' cell name (eff, fm, servo, sensor, priv in that order)."""
    sensor = df["env_params.terrain.observed"].fillna(False).astype(bool)
    parts = [_eff(df).gt(0).map({True: "eff", False: ""}),
             _fm(df).map({True: "fm", False: ""}),
             _kp(df).gt(0).map({True: "servo", False: ""}),
             sensor.map({True: "sensor", False: ""}),
             _priv(df).map({True: "priv", False: ""})]
    joined = pd.concat(parts, axis=1).apply(lambda r: "+".join(x for x in r if x), axis=1)
    return joined.replace("", "none")


def _base(df: pd.DataFrame) -> pd.Series:
    return (df["env"].eq("WalkerWalkTerrain")
            & df["env_params.terrain.height"].eq(HEIGHT)
            & df["env_params.terrain.irregularity"].eq(1.0)
            & df["net_params.network_class"].isin(["DelayedMLP", "FlatForwardModel"])
            & df["net_params.min_std"].eq(MIN_STD)
            & _noise(df).eq(0.0)
            & df["distill.teacher"].isna()
            & ~df["git_commit"].str.startswith(PRE_EVAL_FIX_COMMIT, na=False)
            & df["summary._step"].notna()
            & _priv(df))


def _factors(cell: str):
    def selector(df):
        return (_base(df) & df["net_params.delay_k"].eq(BASE_DELAY)
                & df["net_params.actor_hidden_sizes"].eq(DEFAULT_ACTOR)
                & cell_of(df).eq(cell))
    return selector


def _size(cell: str, width: int):
    def selector(df):
        return (_base(df) & df["net_params.delay_k"].eq(BASE_DELAY)
                & df["net_params.actor_hidden_sizes"].eq(json.dumps([width] * 4))
                & cell_of(df).eq(cell))
    return selector


def _delay(cell: str, delay: int):
    def selector(df):
        return (_base(df) & df["net_params.delay_k"].eq(delay)
                & df["net_params.network_class"].eq("DelayedMLP")
                & _eff(df).eq(df["net_params.delay_k"])
                & _kp(df).eq(0.0)
                & df["net_params.actor_hidden_sizes"].eq(DEFAULT_ACTOR)
                & cell_of(df).eq(cell))
    return selector


#: The 16 privileged-critic cells of walker-terrain-factors.
CELLS = ["+".join(x for x in (e, f, sv, sn, "priv") if x)
         for e in ("eff", "") for f in ("fm", "") for sv in ("servo", "")
         for sn in ("sensor", "")]
#: Delay sweeps as run: blind 0-25, observed 0-10. Efference = delay, so delay 0 has
#: none and lands in the ``priv`` / ``sensor+priv`` cell.
DELAY_SWEEP = {
    "blind": (0, 2, 3, 7, 10, 12, 15, 20, 25),
    "sensor": (0, 2, 7, 10),
}


def _delay_cell(kind: str, d: int) -> str:
    return "+".join(x for x in ("eff" if d else "", "sensor" if kind == "sensor" else "",
                                "priv") if x)


CONDITIONS = {
    **{f"factors|{c}": _factors(c) for c in CELLS},
    **{f"size|{c}|4x{w}": _size(c, w) for c in CELLS for w in SIZE_WIDTHS},
    **{f"delay|{_delay_cell(k, d)}|d{d:02d}": _delay(_delay_cell(k, d), d)
       for k, ds in DELAY_SWEEP.items() for d in ds},
}


# --------------------------------------------------------------------------------------
# readouts
# --------------------------------------------------------------------------------------

def checkpoint_at_or_after(step: int, every: int, iteration: int) -> int:
    """The first checkpoint the trainer writes at or after ``step`` (see docstring).

    Bucket ``k``'s checkpoint is the first iteration at or past ``k * every``. ``step``
    is itself that checkpoint when it is the first iteration of its bucket (e.g. the
    final 480 215 040 of a 480 M run); otherwise the answer is the next bucket's.
    """
    def first_iteration_of(bucket: int) -> int:
        return -(-(bucket * every) // iteration) * iteration

    bucket = int(step) // every
    own = first_iteration_of(bucket)
    return own if own >= int(step) else first_iteration_of(bucket + 1)


def _series(store: Store, wandb_id: str) -> pd.DataFrame | None:
    entry = store.lookup("history", wandb_id, HISTORY_SPEC_ID)
    if entry is None:
        return None
    frame = pd.read_csv(store.root / entry.path)
    if frame.empty or KEY not in frame.columns:
        return None
    out = frame.dropna(subset=[KEY])[["_step", KEY]]
    out = out.rename(columns={"_step": "step", KEY: "value"})
    # A requeued run that rewound logs some steps twice; keep the later write.
    return out.drop_duplicates("step", keep="last").sort_values("step", ignore_index=True)


def _readouts(s: pd.DataFrame | None, level: float, every: int, iteration: int,
              trained: float) -> dict:
    out = {f"cross_{level}": np.nan, f"reward_cross_{level}": np.nan,
           f"cross3_{level}": np.nan, f"ckpt_{level}": np.nan,
           f"ckpt_ok_{level}": False, f"reward_ckpt_{level}": np.nan}
    if s is None:
        return out
    hit = s[s.value >= level]
    smooth = s[s.value.rolling(3).mean() >= level]
    if len(smooth):
        out[f"cross3_{level}"] = int(smooth.step.iloc[0])
    if not len(hit):
        return out
    cross = int(hit.step.iloc[0])
    ckpt = checkpoint_at_or_after(cross, every, iteration)
    near = s[(s.step - ckpt).abs() <= NEAR]
    out.update({
        f"cross_{level}": cross,
        f"reward_cross_{level}": float(hit.value.iloc[0]),
        f"ckpt_{level}": ckpt,
        f"ckpt_ok_{level}": bool(ckpt <= trained),
        f"reward_ckpt_{level}": float(near.value.mean()) if len(near) else np.nan,
    })
    return out


def build(runs: pd.DataFrame, store: Store) -> pd.DataFrame:
    rows = []
    for _, r in runs.iterrows():
        s = _series(store, r["wandb_id"])
        every = int(r["config.checkpoint_every_steps"])
        iteration = int(r["config.ppo.n_envs"] * r["config.ppo.rollout_length"])
        trained = float(r["summary._step"])
        cohort, cell, *rest = r["condition"].split("|")
        widths = json.loads(r["net_params.actor_hidden_sizes"])
        row = {
            "wandb_id": r["wandb_id"],
            "condition": r["condition"],
            "cohort": cohort,
            "cell": cell,
            "delay_k": int(r["net_params.delay_k"]),
            "actor": f"{len(widths)}x{widths[0]}",
            "seed_pair": f"i{int(r['seed'])}/p{int(r['config.seed'])}",
            "budget": int(r["config.ppo.total_steps"]),
            "steps_trained": trained,
            "history_max": float(s.step.max()) if s is not None else np.nan,
            "peak_reward": float(s.value.max()) if s is not None else np.nan,
            "state": r["state"],
            "wandb_name": r["wandb_name"],
        }
        for lv in LEVELS:
            row.update(_readouts(s, lv, every, iteration, trained))
        rows.append(row)
    return (pd.DataFrame(rows)
            .sort_values(["cohort", "condition", "seed_pair", "wandb_id"], ignore_index=True))


def eval_list(df: pd.DataFrame, level: int) -> pd.DataFrame:
    ok = df[df[f"ckpt_ok_{level}"]]
    return (pd.DataFrame({"wandb_id": ok.wandb_id,
                          "step": ok[f"ckpt_{level}"].astype("int64"),
                          "condition": ok.condition,
                          "wandb_name": ok.wandb_name})
            .sort_values(["step", "wandb_id"], ignore_index=True))


def summary(df: pd.DataFrame) -> str:
    df = df.copy()
    agg = {"n": ("wandb_id", "size")}
    for lv in LEVELS:
        df[f"_ok_ckpt_{lv}"] = df[f"ckpt_{lv}"].where(df[f"ckpt_ok_{lv}"])
        agg[f"n{lv}"] = (f"ckpt_ok_{lv}", "sum")
        agg[f"med_ckpt{lv}_M"] = (f"_ok_ckpt_{lv}", lambda s: round(s.median() / 1e6)
                                  if s.notna().any() else np.nan)
    table = df.groupby("condition").agg(**agg)
    totals = ", ".join(f"{int(df[f'ckpt_ok_{lv}'].sum())} runs at {lv}" for lv in LEVELS)
    return f"{table.to_string()}\n\n{len(df)} runs in the cohort; evaluable: {totals}"


def main() -> None:
    args = pipeline.parse_args(__doc__)
    runs = pipeline.resolve_selection(HERE, CONDITIONS, refresh=args.refresh,
                                      sync=args.sync, project=args.project or PROJECT)
    pipeline.write_coverage(runs, REQUIRES, HERE)

    got = sorted(runs["env_params.ctrl_dt"].dropna().unique())
    if got != [CTRL_DT]:
        raise SystemExit(f"ctrl_dt: expected {CTRL_DT}, runs carry {got}")
    producer = get_producer("history")
    if (sid := producer.spec_id(producer.spec(project=PROJECT))) != HISTORY_SPEC_ID:
        raise SystemExit(f"history spec id drifted: {sid} != {HISTORY_SPEC_ID}")

    df = build(runs, Store())
    stale = df[df.history_max < df.steps_trained - 5_000_000]
    if len(stale):
        print(f"*** {len(stale)} history artifacts end before the run did; re-make them "
              f"with `artifacts ensure --kind history --override`: "
              f"{list(stale.wandb_id)} ***")

    text = summary(df)
    print(text)
    if not args.check:
        report = (comparability_report(runs, invariant_cols=INVARIANTS,
                                       group_col="condition")
                  + "\n\n--- DESIGN AXES: expected to vary ---\n"
                  + comparability_report(runs, invariant_cols=DESIGN_AXES,
                                         group_col="condition")
                  + "\n\n" + text + "\n")
        (HERE / "comparability.txt").write_text(report)

    ok = pipeline.write_csv(df, HERE / "data.csv", check=args.check)
    for lv in LEVELS:
        # Header as a comment, so `artifacts ... --runs eval_list_<L>.tsv` reads it
        # directly (first column of each non-# line).
        text = "# " + eval_list(df, lv).to_csv(sep="\t", index=False)
        path = HERE / f"eval_list_{lv}.tsv"
        if args.check:
            ok &= path.exists() and path.read_text() == text
        else:
            path.write_text(text)
    if args.check and not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
