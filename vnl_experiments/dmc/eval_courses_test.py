"""The ``eval_dmc`` producer: random tilted courses, returns only.

Tiny real checkpoints as in ``record_activations_test`` (``impl="jax"``, 40-step episodes).
The key check is that the lean scoring rollout gives exactly the returns the full
``activations_dmc`` rollout gives on the same courses and initial poses, so the two kinds
measure the same thing.
"""

from __future__ import annotations

import jax
import jax.numpy as jp
import numpy as np
import pytest
from flax import nnx

from vnl_experiments.artifacts.producers import get_producer
from vnl_experiments.artifacts.store import Store
from vnl_experiments.delays.network_builders import build_network
from vnl_experiments.dmc import eval_courses as E
from vnl_experiments.dmc import record_activations as R
from vnl_experiments.dmc.record_activations_test import (N_STEPS, NETS, STEP, _env_params,
                                                         _write_checkpoint)
from vnl_experiments.envs import walker_courses

ENV_PARAMS = _env_params(height=0.3, irregularity=1.0)


@pytest.fixture(scope="module")
def env_and_nets():
    env = R.build_env("WalkerWalkTerrain", ENV_PARAMS)
    nets = build_network(NETS["DelayedMLP"], env, nnx.Rngs(3))
    return env, nets


class TestCourses:
    def test_levels_share_blocks_and_signs(self):
        levels = E.make_courses(5, [0.0, 10.0, 30.0])
        for c in range(5):
            base, t10, t30 = levels[0][c], levels[1][c], levels[2][c]
            assert not base.tilted
            np.testing.assert_array_equal(base.x, t30.x)
            np.testing.assert_array_equal(base.top, t30.top)
            np.testing.assert_array_equal(np.sign(t10.tilt), np.sign(t30.tilt))
            np.testing.assert_allclose(np.abs(t30.tilt[base.top > 1e-6]), np.deg2rad(30),
                                       rtol=1e-6)
            assert np.all(t30.tilt[base.top <= 1e-6] == 0)

    def test_courses_differ_and_avoid_committed_seeds(self):
        levels = E.make_courses(4, [0.0])
        shas = {c.sha256 for c in levels[0]}
        assert len(shas) == 4
        committed = {walker_courses.load_course(f"h0.3_irr1_s{i}").sha256 for i in range(3)}
        assert not shas & committed

    def test_sha_tracks_the_courses(self):
        a = E.courses_sha256(3)
        assert a == E.courses_sha256(3)
        assert a != E.courses_sha256(4)
        assert a != E.courses_sha256(3, course_seed=1)
        assert a != E.courses_sha256(3, height=0.2)


class TestSpec:
    def test_canonical(self):
        p = get_producer("eval_dmc")
        a = p.spec(step=STEP, n_courses=3, tilts_deg=[30, 0, 10])
        b = p.spec(step=str(STEP), n_courses=3.0, tilts_deg=[0.0, 10.0, 30.0, 30])
        assert a == b and p.spec_id(a) == p.spec_id(b)
        assert a["tilts_deg"] == [0.0, 10.0, 30.0]
        assert p.spec_id(a).startswith(f"edmc-n3-s{STEP:010d}-")
        assert p.spec_id(a) != p.spec_id(p.spec(step=STEP, n_courses=3, tilts_deg=[0, 10]))

    def test_rejects(self):
        p = get_producer("eval_dmc")
        with pytest.raises(ValueError):
            p.spec(step=STEP, n_courses=3, tilts_deg=[-5])
        with pytest.raises(ValueError):
            p.spec(step=STEP, n_courses=3, courses_sha256="0" * 64)
        with pytest.raises(ValueError):
            p.prefix(p.spec(n_courses=3))


class TestRollout:
    @pytest.mark.parametrize("course_set", ["h0.3_irr1", "h0.3_irr1_tilt30"])
    def test_matches_the_activations_rollout(self, env_and_nets, course_set):
        env, nets = env_and_nets
        courses = walker_courses.courses_for_episodes(course_set, 3)
        xs, tops, tilts = (jp.asarray(a) for a in walker_courses.stack_courses(courses))
        key = jax.random.key(0)
        ys = R.record_rollout(env, nets, xs, tops, tilts, N_STEPS, key)
        ret, dist, parked, nan = E.rollout_scores(env, nets, xs, tops, tilts, N_STEPS,
                                                  jax.random.split(key, 3))
        np.testing.assert_allclose(np.asarray(ret), np.asarray(ys["reward"]).sum(0),
                                   rtol=1e-5, atol=1e-4)
        qpos = np.asarray(ys["qpos"])
        np.testing.assert_allclose(np.asarray(dist), qpos[-1, :, 1] - qpos[0, :, 1],
                                   rtol=1e-5, atol=1e-5)
        assert not np.asarray(parked).any() and not np.asarray(nan).any()

    def test_score_does_not_depend_on_batch_neighbours(self, env_and_nets):
        """Fixed chunk shape: an episode scores the same whichever others share its chunk."""
        env, nets = env_and_nets
        courses = [c for level in E.make_courses(5, [0.0, 20.0]) for c in level]
        keys = jax.random.split(jax.random.key(1), len(courses))
        whole = E.score(env, nets, courses, keys, N_STEPS, chunk=4)
        tail = E.score(env, nets, courses[3:], keys[3:], N_STEPS, chunk=4)
        for k in whole:
            np.testing.assert_array_equal(whole[k][3:], tail[k])


class TestProducer:
    @pytest.fixture(scope="class")
    def produced(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("edmc")
        run_dir = tmp / "ckpt" / "run"
        _write_checkpoint(run_dir, NETS["FlatForwardModel"], ENV_PARAMS)
        store = Store(tmp / "store")
        producer = get_producer("eval_dmc")
        spec = producer.spec(step=STEP, n_courses=3, tilts_deg=[0, 30])
        ctx = {"checkpoint_dir": run_dir, "env_class": "WalkerWalkTerrain",
               "wandb_name": "run"}
        entry = producer.ensure(store, "run", spec, ctx=ctx)
        return producer, store, spec, ctx, entry

    def test_file(self, produced):
        _, store, _, _, entry = produced
        with np.load(store.root / entry.path) as f:
            assert f["return"].shape == f["distance_m"].shape == (2, 3)
            np.testing.assert_array_equal(f["tilts_deg"], [0.0, 30.0])
            np.testing.assert_array_equal(f["course_seeds"], E.course_seeds(3))
            assert np.isfinite(f["return"]).all() and not f["nan"].any()
            # (Tilt cannot show in these returns: the untrained 40-step walker never
            # reaches the first block. test_evaluate_pairs_levels checks the plumbing.)

    def test_resolved(self, produced):
        _, _, _, _, entry = produced
        r = entry.resolved
        assert r["checkpoint_step"] == STEP and r["n_courses"] == 3
        assert r["tilts_deg"] == [0.0, 30.0] and len(r["mean_return"]) == 2
        assert r["training_terrain_matches"] is True
        assert r["source_sha256"] and r["weights_spec_id"]

    def test_ensure_is_idempotent(self, produced):
        producer, store, spec, ctx, entry = produced
        again = producer.ensure(store, "run", spec, ctx=ctx)
        assert again.path == entry.path
        assert store.lookup("eval_dmc", "run", producer.spec_id(spec)) is not None


def test_evaluate_pairs_levels(tmp_path, monkeypatch):
    """``evaluate`` hands the scorer level-major courses, tilted as asked, with episode
    ``(level, c)`` on base course ``c`` from initial-pose key ``c``."""
    seen = {}

    def fake_score(env, nets, courses, keys, n_steps, chunk=E.CHUNK):
        seen.update(courses=courses, keys=jax.random.key_data(keys))
        n = len(courses)
        return {"return": np.arange(n, dtype=float), "distance_m": np.zeros(n),
                "parked": np.zeros(n, bool), "nan": np.zeros(n, bool)}

    monkeypatch.setattr(E, "score", fake_score)
    env = R.build_env("WalkerWalkTerrain", ENV_PARAMS)
    nets = build_network(NETS["DelayedMLP"], env, nnx.Rngs(0))
    config = {"env_params": ENV_PARAMS, "net_params": NETS["DelayedMLP"]}
    monkeypatch.setattr(R, "build_network", lambda *a, **k: nets)
    facts = E.evaluate(tmp_path / "e.npz", task="WalkerWalkTerrain", config=config,
                       arrays={}, step=STEP, n_courses=3, tilts_deg=[0.0, 30.0])
    courses, keys = seen["courses"], seen["keys"]
    assert len(courses) == 6
    for c in range(3):
        flat, tilted = courses[c], courses[3 + c]
        assert not flat.tilted and tilted.tilted
        np.testing.assert_array_equal(flat.x, tilted.x)
        assert np.isclose(np.rad2deg(np.abs(tilted.tilt).max()), 30.0)
        np.testing.assert_array_equal(keys[c], keys[3 + c])
    assert not np.array_equal(keys[0], keys[1])
    with np.load(tmp_path / "e.npz") as f:
        np.testing.assert_array_equal(f["return"], [[0, 1, 2], [3, 4, 5]])
    assert facts["mean_return"] == [1.0, 4.0]
