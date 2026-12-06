"""Score a walker-terrain policy on many random fixed courses, with and without tilt.

The ``eval_dmc`` artifact kind. Where ``activations_dmc`` records *everything* about a few
episodes on a committed course set (3 episodes, ~15 MB), this records only the per-episode
**return** and **distance walked** on many courses -- by default 256 courses x 7 tilt levels
-- so that a run's score is precise enough to compare single runs, at a few tens of KB.

Courses
-------
``n_courses`` training-distribution courses are drawn by :func:`walker_courses.make_course`
(the same formula training uses), course ``c`` from seed ``course_seeds(...)[c]``, and each
is walked at every tilt level in ``tilts_deg``: every non-buried block's top tilted by
exactly that many degrees, with a per-block sign drawn by :func:`walker_courses.make_tilted`
from the course's own seed. So, as with the committed ``h0.3_irr1_tilt*`` sets:

* every level walks the **same** block layouts, and the same blocks tilt the same way at
  every level -- a level differs from the next only in magnitude;
* episode ``(level, c)`` starts from the same initial pose (``reset`` key ``c``) at every
  level, so 0 deg is the untilted twin of every tilted episode.

The courses are not committed: they are regenerated from the spec wherever the eval runs,
and their hash is part of the spec (``courses_sha256``), so a change in the generator or
in JAX's RNG mints a different ``spec_id`` instead of silently changing the ground.
Course seeds start at 1 000 000, clear of the committed courses' seeds 0-2.

Rollout
-------
The same bare eval env and deterministic actions as ``activations_dmc``
(:func:`record_activations.build_env` / ``build_network``): unscaled reward, no early
termination, ``episode_length`` steps. Episodes are vmapped in chunks of exactly
:data:`CHUNK` (well under the 8192 envs the runs trained with, so warp's contact buffers
are sized for it), every chunk padded with repeats that are then discarded. The batch
shape matters: XLA compiles a different program per shape, and in a chaotic rollout the
float differences grow to ~1e-3 of a return in 40 steps. With one fixed shape, an
episode's score depends only on its course, pose and network, not on how many episodes
ran alongside it (so ``n_courses=256`` and ``1024`` agree on their shared courses).

``distance_m`` is torso x at the last observed state minus at the first (``qpos[1]``), the
same definition the tilt analysis uses on ``activations_dmc`` recordings.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jp
import numpy as np
from flax import nnx

from vnl_experiments.envs import walker_courses
from vnl_experiments.envs.walker_terrain import PARK_X, WalkerTerrain

#: Episodes per vmapped rollout.
CHUNK = 2048
#: First course seed; course ``c`` of ``course_seed`` k is ``SEED_BASE * (k + 1) + c``.
SEED_BASE = 1_000_000
#: Course length (m); as the committed courses (see ``walker_courses``).
LENGTH_M = walker_courses.DEFAULT_LENGTH_M


# --------------------------------------------------------------------------------------
# courses
# --------------------------------------------------------------------------------------


def course_seeds(n_courses: int, course_seed: int = 0) -> np.ndarray:
    if not 0 < n_courses < SEED_BASE:
        raise ValueError(f"n_courses must be in 1..{SEED_BASE - 1}")
    return SEED_BASE * (int(course_seed) + 1) + np.arange(int(n_courses))


@functools.lru_cache(maxsize=8)
def _base_courses(n_courses: int, course_seed: int, height: float, irregularity: float,
                  gap: float) -> tuple[walker_courses.Course, ...]:
    terrain = walker_courses.terrain_config(height=height, irregularity=irregularity,
                                            gap=gap)
    return tuple(walker_courses.make_course(terrain, seed=int(s), name=f"rand{int(s)}",
                                            length_m=LENGTH_M)
                 for s in course_seeds(n_courses, course_seed))


def make_courses(n_courses: int, tilts_deg: Sequence[float], *, course_seed: int = 0,
                 height: float = 0.3, irregularity: float = 1.0,
                 gap: float = 1.0) -> list[list[walker_courses.Course]]:
    """``courses[level][c]``: base course ``c`` tilted by ``tilts_deg[level]``."""
    bases = _base_courses(int(n_courses), int(course_seed), float(height),
                          float(irregularity), float(gap))
    out = []
    for deg in tilts_deg:
        if float(deg) == 0.0:
            out.append(list(bases))
        else:
            out.append([walker_courses.make_tilted(b, tilt_deg=float(deg),
                                                   tilt_seed=int(b.meta["seed"]),
                                                   name=f"{b.name}_tilt{deg:g}")
                        for b in bases])
    return out


def courses_sha256(n_courses: int, *, course_seed: int = 0, height: float = 0.3,
                   irregularity: float = 1.0, gap: float = 1.0) -> str:
    """Identity of the base courses and their tilt signs (tilt level 1 deg stands in for
    the sign pattern, which is the same at every level)."""
    digest = hashlib.sha256()
    flat, signs = make_courses(n_courses, [0.0, 1.0], course_seed=course_seed,
                               height=height, irregularity=irregularity, gap=gap)
    for a, b in zip(flat, signs):
        digest.update(a.sha256.encode())
        digest.update(b.sha256.encode())
    return digest.hexdigest()


# --------------------------------------------------------------------------------------
# rollout
# --------------------------------------------------------------------------------------


def rollout_scores(env: WalkerTerrain, networks, course_x, course_top, course_tilt,
                   n_steps: int, keys):
    """Return, distance and parking for a vmapped batch, episode ``i`` on course ``i``.

    Returns ``(return [N], distance [N], n_parked [N], any_nan [N])``. Nothing per-step is
    kept, so memory does not grow with ``n_steps``.
    """
    networks.eval()  # deterministic actions
    n = int(course_x.shape[0])
    state = jax.vmap(env.reset_on_course)(keys, course_x, course_top, course_tilt)
    state = state.replace(done=state.done.astype(float))
    net_state = networks.initialize_state(n)
    x0 = state.data.qpos[:, 1]
    zeros = jp.zeros(n)

    def step(networks, carry):
        env_state, net_state, ret, x_last, parked, nan = carry
        out = networks(net_state, env_state.obs)
        nxt = jax.vmap(env.step)(env_state, out.output.actions)
        nxt = nxt.replace(done=jp.logical_or(nxt.done, env_state.done).astype(float))
        parked = jp.maximum(parked, jp.sum(env_state.data.mocap_pos[..., 0] <= PARK_X / 2,
                                           axis=-1))
        return (nxt, out.next_state, ret + nxt.reward, env_state.data.qpos[:, 1], parked,
                jp.maximum(nan, nxt.done)), ()

    scan = nnx.scan(step, in_axes=(nnx.StateAxes({...: nnx.Carry}), nnx.Carry),
                    out_axes=(nnx.Carry, 0), length=n_steps)
    (_, _, ret, x_last, parked, nan), _ = scan(
        networks, (state, net_state, zeros, x0, zeros, zeros))
    return ret, x_last - x0, parked, nan


def score(env: WalkerTerrain, networks, courses: Sequence[walker_courses.Course],
          keys: jax.Array, n_steps: int, chunk: int = CHUNK) -> dict[str, np.ndarray]:
    """Score ``courses`` (episode ``i`` on ``courses[i]`` from ``keys[i]``), in chunks."""
    xs, tops, tilts = walker_courses.stack_courses(courses)
    n = len(courses)
    run = nnx.jit(rollout_scores, static_argnums=(0, 5))
    parts = []
    for start in range(0, n, chunk):
        idx = np.arange(start, min(start + chunk, n))
        pad = np.concatenate([idx, np.full(chunk - len(idx), idx[-1])])
        res = run(env, networks, jp.asarray(xs[pad]), jp.asarray(tops[pad]),
                  jp.asarray(tilts[pad]), n_steps, keys[pad])
        parts.append([np.asarray(r)[: len(idx)] for r in res])
    ret, dist, parked, nan = (np.concatenate(p) for p in zip(*parts))
    return {"return": ret, "distance_m": dist, "parked": parked > 0, "nan": nan > 0}


# --------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------


def evaluate(out_path: Path | str, *, task: str, config: Mapping[str, Any],
             arrays: Mapping[str, np.ndarray], step: int, n_courses: int,
             tilts_deg: Sequence[float], course_seed: int = 0, seed: int = 0,
             height: float = 0.3, irregularity: float = 1.0, gap: float = 1.0,
             n_steps: int | None = None, impl: str | None = None,
             chunk: int = CHUNK) -> dict[str, Any]:
    """Score one network on ``n_courses`` x ``len(tilts_deg)`` episodes; write ``.npz``.

    Arrays in the file are ``[n_tilts, n_courses]``: ``return``, ``distance_m``; plus
    ``tilts_deg``, ``course_seeds``. Raises if any episode ran off the end of its course.
    """
    from vnl_experiments.dmc.record_activations import build_env, build_network

    env_params, net_params = config["env_params"], config["net_params"]
    env = build_env(task, env_params, impl=impl)
    levels = make_courses(n_courses, tilts_deg, course_seed=course_seed, height=height,
                          irregularity=irregularity, gap=gap)
    flat = [c for level in levels for c in level]
    for c in flat:
        env.check_course(c.x, c.top, c.tilt)
    nets = build_network(net_params, env, arrays, seed)
    n_steps = int(n_steps or env_params.get("episode_length", 1000))
    keys = jax.random.split(jax.random.key(seed), n_courses)
    keys = keys[np.tile(np.arange(n_courses), len(tilts_deg))]  # episode (level, c): key c
    res = score(env, nets, flat, keys, n_steps, chunk=chunk)

    shape = (len(tilts_deg), int(n_courses))
    if res["parked"].any():
        bad = np.flatnonzero(res["parked"])[:5]
        raise RuntimeError(f"episode(s) {bad.tolist()} ran off the end of their course "
                           f"(max distance {res['distance_m'].max():.1f} m)")
    ret, dist = res["return"].reshape(shape), res["distance_m"].reshape(shape)
    nan = res["nan"].reshape(shape)

    out_path = Path(out_path)
    tmp = out_path.with_name(f".tmp-{out_path.stem}.npz")
    np.savez(tmp, **{"return": ret.astype(np.float32), "distance_m": dist.astype(np.float32),
                     "nan": nan, "tilts_deg": np.asarray(tilts_deg, np.float32),
                     "course_seeds": course_seeds(n_courses, course_seed)})
    tmp.replace(out_path)

    train = env_params.get("terrain", {}) or {}
    return {
        "checkpoint_step": int(step),
        "task": task,
        "network_class": str(net_params["network_class"]),
        "n_courses": int(n_courses),
        "n_steps": n_steps,
        "tilts_deg": [float(t) for t in tilts_deg],
        "terrain_observed": bool(env._terrain.observed),
        # The courses follow the spec's terrain; say whether that is the run's own.
        "training_terrain_matches": all(
            np.isclose(float(train.get(k, np.nan)), v)
            for k, v in (("height", height), ("irregularity", irregularity), ("gap", gap))),
        # Unscaled per-episode return, averaged over courses, per tilt level.
        "mean_return": [round(float(v), 2) for v in np.nanmean(ret, axis=1)],
        "mean_distance_m": [round(float(v), 2) for v in np.nanmean(dist, axis=1)],
        "n_nan": int(nan.sum()),
    }
