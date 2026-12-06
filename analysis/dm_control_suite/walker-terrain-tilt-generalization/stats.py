"""Factor effects at each tilt level, from ``data.csv`` only. Writes the CSVs plot.py reads.

Unit of analysis: the **run** (its 3 episodes averaged; the 3 courses are the same at
every tilt, so every run, at every level, is scored on the same ground). Five init/PPO
seed pairs are shared across conditions, so every model has seed-pair fixed effects.

* ``effects.csv`` -- per metric, tilt level and factor: the main-effects OLS coefficient
  (all five factors + seed-pair fixed effects, fit separately at each level), its SE and
  95 % CI, and the **adjusted means** with the factor off and on: the model's average
  prediction over all runs with the factor set off / on and everything else as observed
  (g-computation). The two means differ by exactly the coefficient. They are absolute
  values, so plots can show the gap on the metric's own axis.
* ``pairs.csv`` -- matched pairs: two runs with the same seed pair and the same other
  four factors, differing only in the named factor; their run means at every tilt. A run
  can be in several pairs. No model.
* ``robustness.csv`` -- does a factor's benefit survive the tilt beyond what its 0 deg
  benefit predicts? Per tilt level > 0 and factor, the coefficient in
  ``metric_tilt ~ metric_0 + metric_0^2 + factors + seed``: at *equal 0 deg performance*,
  how much more runs with the factor keep under tilt. Conditioning on the 0 deg score
  rather than subtracting it sidesteps the reward-to-competence nonlinearity (a run near
  the ceiling has more reward to lose than one far below it).

The factor ``blind`` is reported as ``sensor`` (= not blind) so that every factor reads
"on = the addition".

    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/stats.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
FACTORS = ["forward_model", "sensor", "privileged_critic", "efference", "servo"]
METRICS = ["return", "distance_m", "down_frac"]


def run_means() -> pd.DataFrame:
    d = pd.read_csv(HERE / "data.csv")
    d["sensor"] = ~d["blind"]
    keys = ["wandb_id", "condition", "seed_pair", "network_class", "tilt_deg", *FACTORS]
    n_ep = d.groupby(["wandb_id", "tilt_deg"]).size()
    if not (n_ep == 3).all():
        raise SystemExit(f"expected 3 episodes per run and tilt:\n{n_ep[n_ep != 3]}")
    return d.groupby(keys)[METRICS].mean().reset_index()


def design(g: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
    parts = [pd.Series(1.0, index=g.index, name="const"), g[FACTORS].astype(float)]
    if extra is not None:
        parts.append(extra)
    parts.append(pd.get_dummies(g["seed_pair"], prefix="seed", drop_first=True, dtype=float))
    return pd.concat(parts, axis=1)


def ols(X: pd.DataFrame, y: np.ndarray):
    A = X.to_numpy()
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = len(y) - A.shape[1]
    cov = (resid @ resid / dof) * np.linalg.inv(A.T @ A)
    return pd.Series(beta, index=X.columns), pd.DataFrame(cov, X.columns, X.columns), dof


def effects(run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        for tilt, g in run.groupby("tilt_deg"):
            g = g.reset_index(drop=True)
            X = design(g)
            beta, cov, dof = ols(X, g[metric].to_numpy())
            t = sps.t.ppf(0.975, dof)
            for f in FACTORS:
                means = {}
                for state, val in (("off", 0.0), ("on", 1.0)):
                    a = X.copy()
                    a[f] = val
                    vec = a.mean().to_numpy()
                    m = float(vec @ beta.to_numpy())
                    se = float(np.sqrt(vec @ cov.to_numpy() @ vec))
                    means[state] = (m, se)
                se = float(np.sqrt(cov.at[f, f]))
                rows.append({
                    "metric": metric, "tilt_deg": tilt, "factor": f,
                    "coef": beta[f], "se": se,
                    "ci_lo": beta[f] - t * se, "ci_hi": beta[f] + t * se,
                    "p": 2 * sps.t.sf(abs(beta[f]) / se, dof),
                    "mean_off": means["off"][0], "mean_off_lo": means["off"][0] - t * means["off"][1],
                    "mean_off_hi": means["off"][0] + t * means["off"][1],
                    "mean_on": means["on"][0], "mean_on_lo": means["on"][0] - t * means["on"][1],
                    "mean_on_hi": means["on"][0] + t * means["on"][1],
                    "n_on": int(g[f].sum()), "n_off": int((~g[f]).sum()), "dof": dof,
                })
    return pd.DataFrame(rows)


def pairs(run: pd.DataFrame) -> pd.DataFrame:
    wide = run.pivot_table(index=["wandb_id", "seed_pair", *FACTORS],
                           columns="tilt_deg", values=METRICS).reset_index()
    wide.columns = [f"{m}_{t}" if t != "" else m for m, t in wide.columns]
    rows = []
    value_cols = [c for c in wide.columns if any(c.startswith(m + "_") for m in METRICS)]
    for f in FACTORS:
        others = [g for g in FACTORS if g != f] + ["seed_pair"]
        on, off = wide[wide[f]], wide[~wide[f]]
        m = on.merge(off, on=others, suffixes=("_on", "_off"))
        for _, r in m.iterrows():
            row = {"factor": f, "seed_pair": r["seed_pair"],
                   "run_on": r["wandb_id_on"], "run_off": r["wandb_id_off"],
                   **{g: r[g] for g in FACTORS if g != f}}
            for c in value_cols:
                row[f"{c}_on"], row[f"{c}_off"] = r[f"{c}_on"], r[f"{c}_off"]
            rows.append(row)
    return pd.DataFrame(rows)


def robustness(run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ("return", "distance_m"):
        wide = run.pivot_table(index=["wandb_id", "seed_pair", *FACTORS],
                               columns="tilt_deg", values=metric).reset_index()
        x0 = wide[0]
        extra = pd.DataFrame({"base": x0, "base_sq": (x0 - x0.mean()) ** 2 / x0.std()})
        for tilt in sorted(c for c in wide.columns if isinstance(c, (int, np.integer)) and c > 0):
            X = design(wide, extra)
            beta, cov, dof = ols(X, wide[tilt].to_numpy())
            t = sps.t.ppf(0.975, dof)
            for f in FACTORS:
                se = float(np.sqrt(cov.at[f, f]))
                rows.append({"metric": metric, "tilt_deg": tilt, "factor": f,
                             "coef_at_equal_0deg": beta[f], "se": se,
                             "ci_lo": beta[f] - t * se, "ci_hi": beta[f] + t * se,
                             "p": 2 * sps.t.sf(abs(beta[f]) / se, dof),
                             "base_slope": beta["base"], "dof": dof})
    return pd.DataFrame(rows)


def main() -> None:
    run = run_means()
    eff = effects(run)
    eff.round(4).to_csv(HERE / "effects.csv", index=False)
    pr = pairs(run)
    pr.round(4).to_csv(HERE / "pairs.csv", index=False)
    rob = robustness(run)
    rob.round(4).to_csv(HERE / "robustness.csv", index=False)

    show = eff[eff.metric.isin(["return", "distance_m"])].copy()
    show["effect"] = show.apply(lambda r: f"{r.coef:+.1f} [{r.ci_lo:+.1f}, {r.ci_hi:+.1f}]", axis=1)
    print(show.pivot_table(index=["metric", "factor"], columns="tilt_deg", values="effect",
                           aggfunc="first").to_string())
    print()
    rob["effect"] = rob.apply(lambda r: f"{r.coef_at_equal_0deg:+.1f} ± {r.se:.1f}", axis=1)
    print(rob.pivot_table(index=["metric", "factor"], columns="tilt_deg", values="effect",
                          aggfunc="first").to_string())
    print()
    for f, g in pr.groupby("factor", sort=False):
        wins = {t: float((g[f"return_{t}_on"] > g[f"return_{t}_off"]).mean())
                for t in sorted(run.tilt_deg.unique())}
        print(f"{f:18s} {len(g):3d} pairs; on-run wins (return): "
              + "  ".join(f"{t}deg {w:.0%}" for t, w in wins.items()))


if __name__ == "__main__":
    main()
