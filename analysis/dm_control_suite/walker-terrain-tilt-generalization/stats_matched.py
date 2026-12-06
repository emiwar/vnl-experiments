"""Factor combinations on tilted blocks at matched training reward. Reads ``matched/data.csv``
(extract_matched.py) and, for the budget comparison, ``data.csv`` (extract.py).

Unit: the run (mean of its 3 episodes per tilt). Besides each tilt level, every table has
a pooled **"5-30"** row: the run's mean over the six tilted levels (18 episodes). A single
tilt level's 3-episode mean is noisy (reliability ~0.44 at 30 deg in the main analysis), and
most cells here have 1-7 runs, so the pooled score is the one to rank cells by.

* ``matched/cells.csv`` -- per level, cell and tilt: run count, mean, min and max of the
  run means, and the median checkpoint step. No model.
* ``matched/effects.csv`` -- main-effects OLS of the four factors (efference copy, forward
  model, servo, block sensor) + seed-pair fixed effects, per *basis* and tilt, with
  g-computed adjusted means off / on (see stats.py). Bases:
    - ``reward_800`` / ``reward_850``: the matched checkpoints;
    - ``budget_480M``: the main analysis' 480 M checkpoints, restricted to its
      privileged-critic runs so the cells are the same 16 as here (fm+priv included).

    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/stats_matched.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
OUT = HERE / "matched"
FACTORS = ["forward_model", "sensor", "efference", "servo"]
METRICS = ["return", "distance_m"]
POOLED = "5-30"

_spec = importlib.util.spec_from_file_location("wttg_stats", HERE / "stats.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def cell_name(r) -> str:
    parts = [("eff", r.efference), ("fm", r.forward_model), ("servo", r.servo),
             ("sensor", r.sensor), ("priv", True)]
    return "+".join(p for p, on in parts if on)


def with_pooled(run: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    run = run.assign(tilt=run.tilt_deg.astype(int).astype(str))
    pooled = (run[run.tilt_deg > 0].groupby(keys)[METRICS].mean().reset_index()
              .assign(tilt=POOLED))
    return pd.concat([run, pooled], ignore_index=True)


def matched_runs() -> pd.DataFrame:
    d = pd.read_csv(OUT / "data.csv")
    keys = ["level", "wandb_id", "cell", "seed_pair", "ckpt_step", "train_reward", *FACTORS]
    n_ep = d.groupby(["level", "wandb_id", "tilt_deg"]).size()
    if not (n_ep == 3).all():
        raise SystemExit("expected 3 episodes per run, level and tilt")
    run = d.groupby([*keys, "tilt_deg"])[METRICS].mean().reset_index()
    return with_pooled(run, keys).assign(basis=lambda x: "reward_" + x.level.astype(str))


def budget_runs() -> pd.DataFrame:
    d = pd.read_csv(HERE / "data.csv")
    d = d[d.privileged_critic].assign(sensor=lambda x: ~x.blind)
    keys = ["wandb_id", "seed_pair", *FACTORS]
    run = d.groupby([*keys, "tilt_deg"])[METRICS].mean().reset_index()
    run["cell"] = run.apply(cell_name, axis=1)
    return with_pooled(run, keys + ["cell"]).assign(basis="budget_480M")


def effects(run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (basis, tilt, metric), g in (run.melt(
            id_vars=["basis", "tilt", "wandb_id", "seed_pair", *FACTORS],
            value_vars=METRICS, var_name="metric").groupby(["basis", "tilt", "metric"])):
        g = g.reset_index(drop=True)
        X = pd.concat([pd.Series(1.0, index=g.index, name="const"),
                       g[FACTORS].astype(float),
                       pd.get_dummies(g["seed_pair"], prefix="seed", drop_first=True,
                                      dtype=float)], axis=1)
        beta, cov, dof = S.ols(X, g["value"].to_numpy())
        t = sps.t.ppf(0.975, dof)
        for f in FACTORS:
            row = {"basis": basis, "tilt": tilt, "metric": metric, "factor": f,
                   "coef": beta[f], "se": np.sqrt(cov.at[f, f]), "dof": dof,
                   "n_on": int(g[f].sum()), "n_off": int((~g[f]).sum())}
            row["ci_lo"], row["ci_hi"] = row["coef"] - t * row["se"], row["coef"] + t * row["se"]
            row["p"] = 2 * sps.t.sf(abs(row["coef"]) / row["se"], dof)
            for state, val in (("off", 0.0), ("on", 1.0)):
                a = X.copy()
                a[f] = val
                vec = a.mean().to_numpy()
                m, se = float(vec @ beta.to_numpy()), float(np.sqrt(vec @ cov.to_numpy() @ vec))
                row.update({f"mean_{state}": m, f"mean_{state}_lo": m - t * se,
                            f"mean_{state}_hi": m + t * se})
            rows.append(row)
    return pd.DataFrame(rows)


def cells(run: pd.DataFrame) -> pd.DataFrame:
    m = run[run.basis != "budget_480M"]
    out = (m.groupby(["level", "cell", "tilt"])
           .agg(n=("wandb_id", "size"), ret_mean=("return", "mean"),
                ret_min=("return", "min"), ret_max=("return", "max"),
                dist_mean=("distance_m", "mean"),
                ckpt_median_M=("ckpt_step", lambda s: s.median() / 1e6))
           .reset_index())
    return out


def main() -> None:
    run = pd.concat([matched_runs(), budget_runs()], ignore_index=True)
    c = cells(run)
    c.round(2).to_csv(OUT / "cells.csv", index=False)
    eff = effects(run)
    eff.round(4).to_csv(OUT / "effects.csv", index=False)

    for lv in (800, 850):
        w = c[c.level == lv].pivot_table(index="cell", columns="tilt", values="ret_mean")
        w = w[["0", "15", "30", POOLED]].round(0)
        w["n"] = c[(c.level == lv) & (c.tilt == "0")].set_index("cell").n
        print(f"level {lv}: cell mean return\n{w.sort_values(POOLED).to_string()}\n")
    show = eff[(eff.metric == "return") & eff.tilt.isin(["0", "30", POOLED])].copy()
    show["v"] = show.apply(lambda r: f"{r.mean_off:.0f}->{r.mean_on:.0f} ({r.coef:+.0f}±{r.se:.0f})",
                           axis=1)
    print(show.pivot_table(index=["factor", "basis"], columns="tilt", values="v",
                           aggfunc="first").to_string())


if __name__ == "__main__":
    main()
