"""Factor effects on tilted blocks from the 256-course ``eval_dmc`` scores (``dmc/data.csv``).

Unit: the run, one score per tilt level (mean of 256 courses). Every table also has a
pooled **"5-30"** tilt: the run's mean over the six tilted levels (1536 episodes).

* ``dmc/reliability.csv`` -- per basis, cohort and tilt: number of runs, between-run SD,
  mean within-run SD across courses, and split-half reliability (even vs odd courses,
  Spearman-Brown). For the 480 M and matched factor runs, also the correlation of the
  run's 3-course fixed-course score (``data.csv`` / ``matched/data.csv``) with its
  256-course score.
* ``dmc/effects.csv`` -- per basis, model, tilt, metric and factor: main-effects OLS
  coefficient (+ seed-pair fixed effects), SE, 95 % CI, and g-computed adjusted means off /
  on (see stats.py). Bases:
    - ``budget_480M``: all 84 runs at 480 M, five factors;
    - ``budget_480M_priv``: its privileged-critic runs, four factors, the same 16 cells as
      the matched bases;
    - ``reward_800`` / ``reward_850``: the ``factors`` cohort at matched training reward.
  Models: ``main`` (factors + seed) and, for tilt > 0, ``equal_0deg`` (adds the run's own
  0 deg score and its square: the factor's effect at equal untilted return).
* ``dmc/cells.csv`` -- per basis, cell and tilt: run count, mean / min / max return,
  median checkpoint.
* ``dmc/tests.csv`` -- per matched basis: one-way ANOVA of the pooled tilted score across
  cells (cells with >= 2 runs), and the Spearman correlation of cell means between 800
  and 850.
* ``dmc/other_axes.csv`` -- actor width and delay at matched reward: the slope of the
  score on log2(width) or on delay steps, with cell fixed effects, from the ``size`` /
  ``delay`` cohorts plus the ``factors`` runs of the same cells.

    ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/stats_dmc.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
OUT = HERE / "dmc"
F5 = ["forward_model", "sensor", "privileged_critic", "efference", "servo"]
F4 = ["forward_model", "sensor", "efference", "servo"]
METRICS = ["return", "distance_m"]
POOLED = "5-30"
TILTED = [5, 10, 15, 20, 25, 30]

_spec = importlib.util.spec_from_file_location("wttg_stats", HERE / "stats.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def load() -> pd.DataFrame:
    d = pd.read_csv(OUT / "data.csv")
    n = d.groupby(["basis", "wandb_id"]).size()
    if not (n == 7).all():
        raise SystemExit("expected 7 tilt levels per run and basis")
    d["tilt"] = d.tilt_deg.astype(str)
    keys = [c for c in d.columns if c not in
            {"tilt_deg", "tilt", "return", "return_sd", "return_even", "return_odd",
             "distance_m", "distance_sd", "n_courses"}]
    pooled = (d[d.tilt_deg > 0].groupby(keys, dropna=False)
              [["return", "return_sd", "return_even", "return_odd", "distance_m"]]
              .mean().reset_index().assign(tilt=POOLED))
    return pd.concat([d, pooled], ignore_index=True)


def bases(d: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, list[str]]]:
    f = d[d.cohort == "factors"]
    b480 = f[f.basis == "budget_480M"]
    return {"budget_480M": (b480, F5),
            "budget_480M_priv": (b480[b480.privileged_critic], F4),
            "reward_800": (f[f.basis == "reward_800"], F4),
            "reward_850": (f[f.basis == "reward_850"], F4)}


# --------------------------------------------------------------------------------------

def reliability(d: pd.DataFrame) -> pd.DataFrame:
    fixed = pd.concat([
        pd.read_csv(HERE / "data.csv").assign(basis="budget_480M"),
        pd.read_csv(HERE / "matched" / "data.csv").assign(
            basis=lambda x: "reward_" + x.level.astype(str))])
    fixed = fixed.groupby(["basis", "wandb_id", "tilt_deg"])["return"].mean().reset_index()
    fixed_pooled = (fixed[fixed.tilt_deg > 0].groupby(["basis", "wandb_id"])["return"]
                    .mean().reset_index().assign(tilt=POOLED))
    fixed = pd.concat([fixed.assign(tilt=fixed.tilt_deg.astype(str)), fixed_pooled])
    fixed = fixed.set_index(["basis", "wandb_id", "tilt"])["return"]
    rows = []
    for (basis, cohort, tilt), g in d.groupby(["basis", "cohort", "tilt"]):
        r = np.corrcoef(g.return_even, g.return_odd)[0, 1]
        row = {"basis": basis, "cohort": cohort, "tilt": tilt, "n_runs": len(g),
               "mean": g["return"].mean(), "between_run_sd": g["return"].std(ddof=1),
               "within_run_course_sd": g.return_sd.mean(),
               "split_half_reliability": 2 * r / (1 + r)}
        if cohort == "factors":
            idx = pd.MultiIndex.from_arrays([g.basis, g.wandb_id, g.tilt])
            fx = fixed.reindex(idx).to_numpy()
            if np.isfinite(fx).all():
                row["r_fixed_3course"] = np.corrcoef(fx, g["return"])[0, 1]
                row["fixed_minus_dmc_sd"] = np.std(fx - g["return"].to_numpy(), ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def _fit(g: pd.DataFrame, factors: list[str], y: str, extra: pd.DataFrame | None):
    parts = [pd.Series(1.0, index=g.index, name="const"), g[factors].astype(float)]
    if extra is not None:
        parts.append(extra)
    parts.append(pd.get_dummies(g["seed_pair"], prefix="seed", drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1)
    beta, cov, dof = S.ols(X, g[y].to_numpy(dtype=float))
    return X, beta, cov, dof


def effects(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for basis, (b, factors) in bases(d).items():
        for metric in METRICS:
            wide = b.pivot_table(index=["wandb_id", "seed_pair", *factors], columns="tilt",
                                 values=metric).reset_index()
            x0 = wide["0"]
            covariate = pd.DataFrame({"base": x0, "base_sq": (x0 - x0.mean()) ** 2 / x0.std()})
            for tilt in ["0", *map(str, TILTED), POOLED]:
                for model in ("main", "equal_0deg"):
                    if model == "equal_0deg" and tilt == "0":
                        continue
                    extra = covariate if model == "equal_0deg" else None
                    X, beta, cov, dof = _fit(wide, factors, tilt, extra)
                    t = sps.t.ppf(0.975, dof)
                    for f in factors:
                        se = float(np.sqrt(cov.at[f, f]))
                        row = {"basis": basis, "model": model, "tilt": tilt, "metric": metric,
                               "factor": f, "coef": beta[f], "se": se,
                               "ci_lo": beta[f] - t * se, "ci_hi": beta[f] + t * se,
                               "p": 2 * sps.t.sf(abs(beta[f]) / se, dof), "dof": dof,
                               "n_on": int(wide[f].sum()), "n_off": int((~wide[f]).sum())}
                        for state, val in (("off", 0.0), ("on", 1.0)):
                            a = X.copy()
                            a[f] = val
                            vec = a.mean().to_numpy()
                            m = float(vec @ beta.to_numpy())
                            s = float(np.sqrt(vec @ cov.to_numpy() @ vec))
                            row.update({f"mean_{state}": m, f"mean_{state}_lo": m - t * s,
                                        f"mean_{state}_hi": m + t * s})
                        rows.append(row)
    return pd.DataFrame(rows)


def cells(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for basis, (b, _) in bases(d).items():
        if basis == "budget_480M":
            continue
        out.append(b.groupby(["cell", "tilt"])
                   .agg(n=("wandb_id", "size"), ret_mean=("return", "mean"),
                        ret_min=("return", "min"), ret_max=("return", "max"),
                        dist_mean=("distance_m", "mean"),
                        ckpt_median_M=("ckpt_step", lambda s: s.median() / 1e6))
                   .reset_index().assign(basis=basis))
    return pd.concat(out, ignore_index=True)[["basis", "cell", "tilt", "n", "ret_mean",
                                              "ret_min", "ret_max", "dist_mean",
                                              "ckpt_median_M"]]


def tests(d: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    bs = bases(d)
    for basis in ("reward_800", "reward_850"):
        b = bs[basis][0]
        for tilt in ("0", "30", POOLED):
            g = b[b.tilt == tilt]
            groups = [h["return"].to_numpy() for _, h in g.groupby("cell") if len(h) >= 2]
            res = sps.f_oneway(*groups)
            rows.append({"test": "anova_cells", "basis": basis, "tilt": tilt,
                         "stat": res.statistic, "p": res.pvalue, "n_cells": len(groups),
                         "n_runs": int(sum(map(len, groups)))})
    for tilt in ("0", "30", POOLED):
        w = c[c.tilt == tilt].pivot_table(index="cell", columns="basis", values="ret_mean")
        w = w[["reward_800", "reward_850"]].dropna()
        res = sps.spearmanr(w.reward_800, w.reward_850)
        rows.append({"test": "cell_rank_800_vs_850", "basis": "both", "tilt": tilt,
                     "stat": res.statistic, "p": res.pvalue, "n_cells": len(w)})
    return pd.DataFrame(rows)


def other_axes(d: pd.DataFrame) -> pd.DataFrame:
    m = d[d.basis.str.startswith("reward")]
    rows = []
    for axis, cohort in (("log2_width", "size"), ("delay_k", "delay")):
        cells_ = m[m.cohort == cohort].cell.unique()
        g = m[m.cohort.isin([cohort, "factors"]) & m.cell.isin(cells_)].copy()
        g["log2_width"] = np.log2(g.actor.str.split("x").str[1].astype(float))
        for (basis, tilt), h in g.groupby(["basis", "tilt"]):
            if tilt not in ("0", "30", POOLED):
                continue
            h = h.reset_index(drop=True)
            X = pd.concat([pd.Series(1.0, index=h.index, name="const"), h[[axis]],
                           pd.get_dummies(h.cell, prefix="cell", drop_first=True, dtype=float)],
                          axis=1)
            beta, cov, dof = S.ols(X, h["return"].to_numpy(dtype=float))
            se = float(np.sqrt(cov.at[axis, axis]))
            t = sps.t.ppf(0.975, dof)
            rows.append({"axis": axis, "basis": basis, "tilt": tilt, "slope": beta[axis],
                         "se": se, "ci_lo": beta[axis] - t * se, "ci_hi": beta[axis] + t * se,
                         "p": 2 * sps.t.sf(abs(beta[axis]) / se, dof), "dof": dof,
                         "n_runs": len(h), "n_cells": h.cell.nunique(),
                         "values": " ".join(f"{k}:{v}" for k, v in
                                            h[axis].round(0).astype(int).value_counts()
                                            .sort_index().items())})
    return pd.DataFrame(rows)


def main() -> None:
    d = load()
    rel = reliability(d)
    rel.round(4).to_csv(OUT / "reliability.csv", index=False)
    eff = effects(d)
    eff.round(4).to_csv(OUT / "effects.csv", index=False)
    c = cells(d)
    c.round(2).to_csv(OUT / "cells.csv", index=False)
    tst = tests(d, c)
    tst.round(5).to_csv(OUT / "tests.csv", index=False)
    oth = other_axes(d)
    oth.round(4).to_csv(OUT / "other_axes.csv", index=False)

    pd.set_option("display.width", 200)
    r = rel[rel.cohort == "factors"]
    print(r.pivot_table(index="basis", columns="tilt", values="split_half_reliability")
          .round(2).to_string(), "\n")
    print(r.pivot_table(index="basis", columns="tilt", values="r_fixed_3course")
          .round(2).to_string(), "\n")
    show = eff[(eff.metric == "return") & eff.tilt.isin(["0", "30", POOLED])].copy()
    show["v"] = show.apply(lambda x: f"{x.mean_off:.0f}->{x.mean_on:.0f} "
                                     f"[{x.ci_lo:+.0f},{x.ci_hi:+.0f}]", axis=1)
    print(show.pivot_table(index=["factor", "basis"], columns=["model", "tilt"], values="v",
                           aggfunc="first").to_string(), "\n")
    print(tst.round(4).to_string(), "\n")
    print(oth.round(2).to_string())


if __name__ == "__main__":
    main()
