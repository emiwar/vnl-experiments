"""Fixed courses: every policy walks the same ground, and training is untouched.

The property that matters is "same ground regardless of trajectory": with a course, the
blocks in the world at any moment are always a contiguous run of course entries, placed
at their absolute course positions -- whichever key reset the walker and however fast it
moved. These tests drive the walker by teleporting it (as the treadmill test does), which
exercises recycling far harder than a policy would.

Tilted courses get the same on-course checks, plus an independent geometry oracle: rays
cast straight down in CPU MuJoCo must hit exactly the surface ``ground_under`` reports.

``impl="jax"`` throughout, so the tests run without a working Warp install.
"""

from __future__ import annotations

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import pytest

from vnl_experiments.envs import registry as env_registry
from vnl_experiments.envs import walker_courses as wc
from vnl_experiments.envs.walker_terrain import PARK_X

TILTED = "h0.3_irr1_s0_tilt30"
#: An untilted course and its steepest tilted twin.
PAIR = ["h0.3_irr1_s0", TILTED]


def _env(**terrain):
    spec = env_registry.get("WalkerWalkTerrain")
    cfg = spec.default_config()
    cfg.impl = "jax"
    for key, value in terrain.items():
        cfg.terrain[key] = value
    return spec.build(cfg, for_eval=True)


@pytest.fixture(scope="module")
def env():
    return _env(height=0.3, irregularity=1.0)


def _course_arrays(course):
    xs, tops, tilts = wc.stack_courses([course])
    return jp.asarray(xs[0]), jp.asarray(tops[0]), jp.asarray(tilts[0])


def _blocks(env, state):
    """(top-face centre x, top, tilt) of every block, sorted by x."""
    b = {k: np.asarray(v) for k, v in env.block_surfaces(state.data).items()}
    order = np.argsort(b["top_x"])
    return b["top_x"][order], b["top_z"][order], np.arctan(b["slope"])[order]


def _walk(env, state, step, hops):
    """Teleport forward ``hops`` times and step once after each; yield every state."""
    for hop in hops:
        state = state.replace(data=state.data.replace(
            qpos=state.data.qpos.at[1].add(hop)))
        state = step(state, jp.zeros(env.action_size))
        yield state


def _assert_on_course(env, state, course):
    x, top, tilt = _blocks(env, state)
    live = x > PARK_X / 2
    assert live.all(), "a block was parked: the course ran out"
    # The blocks are a contiguous run of course entries, at the course positions:
    # exactly when untilted, up to the float error of recovering a tilted top face.
    i0 = int(np.searchsorted(course.x, x[0] - env._L))
    seg = slice(i0, i0 + len(x))
    if course.tilted:
        np.testing.assert_allclose(x, course.x[seg], atol=1e-5)
    else:
        np.testing.assert_array_equal(x, course.x[seg])
    expect_top = np.where(course.top[seg] > 1e-6, course.top[seg], -0.01)
    np.testing.assert_allclose(top, expect_top, atol=1e-5)
    np.testing.assert_allclose(tilt, course.tilt[seg], atol=1e-5)


class TestCourses:
    def test_committed_courses_regenerate_identically(self, tmp_path):
        for made in wc.regenerate(out_dir=tmp_path):
            assert made.sha256 == wc.load_course(made.name).sha256, made.name

    def test_course_matches_the_training_distribution(self):
        c = wc.load_course("h0.3_irr1_s0")
        assert c.top.min() >= 0 and c.top.max() <= 0.6 + 1e-6
        gaps = np.diff(c.x) - 2 * c.meta["block_length"]
        assert gaps.min() >= -1e-5 and gaps.max() <= 2.0 + 1e-5
        assert c.x[-1] >= 399.0
        assert c.x[0] - c.meta["block_length"] == pytest.approx(c.meta["start_gap"])

    def test_sets(self):
        eps = wc.courses_for_episodes("h0.3_irr1", 3)
        assert [c.name for c in eps] == ["h0.3_irr1_s0", "h0.3_irr1_s1", "h0.3_irr1_s2"]
        assert [c.name for c in wc.courses_for_episodes("flat", 3)] == ["flat"] * 3
        assert len({c.sha256 for c in eps}) == 3


class TestTiltedCourses:
    DEGREES = (5, 10, 15, 20, 25, 30)

    def test_twins_of_the_training_courses(self):
        for s in range(3):
            base = wc.load_course(f"h0.3_irr1_s{s}")
            signs = []
            for deg in self.DEGREES:
                c = wc.load_course(f"h0.3_irr1_s{s}_tilt{deg}")
                # Same blocks as the base course; only the tilt differs.
                np.testing.assert_array_equal(c.x, base.x)
                np.testing.assert_array_equal(c.top, base.top)
                assert c.meta["base_sha256"] == base.sha256
                # Fixed magnitude, random sign, both signs present.
                np.testing.assert_allclose(np.abs(c.tilt), np.deg2rad(deg), rtol=1e-6)
                assert 0.3 < np.mean(c.tilt > 0) < 0.7
                signs.append(np.sign(c.tilt))
            # Every level tilts the same blocks the same way: a sweep in magnitude only.
            for sg in signs[1:]:
                np.testing.assert_array_equal(sg, signs[0])
        # The three base courses get different sign patterns.
        a, b = (np.sign(wc.load_course(f"h0.3_irr1_s{s}_tilt10").tilt[:200]) for s in (0, 1))
        assert np.mean(a != b) > 0.3

    def test_sets_are_paired_with_the_training_set(self):
        for deg in self.DEGREES:
            names = wc.course_set(f"h0.3_irr1_tilt{deg}")
            assert [wc.load_course(n).meta["base"] for n in names] == wc.course_set("h0.3_irr1")

    def test_buried_blocks_stay_flat(self):
        base = wc.load_course("h0.3_irr1_s0")
        top = base.top.copy()
        top[[3, 7]] = 0.0
        flat_spots = wc.Course("b", base.x, top, base.meta)
        c = wc.make_tilted(flat_spots, tilt_deg=20, tilt_seed=0, name="t")
        assert c.tilt[3] == 0 and c.tilt[7] == 0 and np.all(c.tilt[top > 0] != 0)

    def test_untilted_hash_ignores_the_zero_tilt(self):
        c = wc.load_course("h0.3_irr1_s0")
        explicit = wc.Course(c.name, c.x, c.top, c.meta, tilt=np.zeros_like(c.top))
        assert explicit.sha256 == c.sha256
        assert wc.load_course(TILTED).sha256 != c.sha256


class TestTiltGeometry:
    @pytest.mark.parametrize("name", ["h0.3_irr1_s1_tilt10", TILTED, "h0.3_irr1_s2"])
    def test_ground_under_matches_ray_casts(self, env, name):
        """CPU MuJoCo rays straight down hit the surface ``ground_under`` reports."""
        course = wc.load_course(name)
        pos, quat = env._course_mocap(*_course_arrays(course))
        m = env.mj_model
        d = mujoco.MjData(m)
        d.mocap_pos[:], d.mocap_quat[:] = np.asarray(pos), np.asarray(quat)
        mujoco.mj_forward(m, d)
        state = type("D", (), dict(mocap_pos=jp.asarray(pos), mocap_quat=jp.asarray(quat)))
        ground = jax.jit(jax.vmap(lambda x: env.ground_under(state, x)))
        # From just before the first block to just before the last placed one. The
        # walker stands around x = 0, out of the way. Grid offset avoids exact edges.
        xs = np.arange(1.5, float(course.x[env._K - 1]), 0.0037)
        heights, tilts = map(np.asarray, ground(jp.asarray(xs)))
        geomid, normal = np.zeros(1, np.int32), np.zeros(3)
        hit_z, hit_tilt = [], []
        for x in xs:
            dist = mujoco.mj_ray(m, d, np.array([x, 0.0, 3.0]), np.array([0.0, 0.0, -1.0]),
                                 None, 1, -1, geomid, normal)
            hit_z.append(3.0 - dist)
            hit_tilt.append(np.arctan2(-normal[0], normal[2]))
        np.testing.assert_allclose(heights, hit_z, atol=1e-4)
        np.testing.assert_allclose(tilts, hit_tilt, atol=1e-4)
        if course.tilted:
            # Top faces of both signs, and the steep side faces past their high ends.
            deg = course.meta["tilt_deg"]
            for angle in (deg, -deg, 90 - deg, deg - 90):
                assert np.any(np.abs(tilts - np.deg2rad(angle)) < 1e-4), angle

    def test_sensor_reads_the_untilted_twin(self):
        """The block sensor is blind to tilt: same readings as on the untilted twin."""
        env = _env(height=0.3, irregularity=1.0, observed=True)
        reads = []
        for name in PAIR:
            state = jax.jit(env.reset_on_course)(jax.random.PRNGKey(2),
                                                 *_course_arrays(wc.load_course(name)))
            reads.append(np.asarray(env._terrain_obs(state.data)))
        np.testing.assert_allclose(reads[1], reads[0], atol=1e-5)


class TestResetOnCourse:
    def test_initial_layout_is_the_course_start(self, env):
        course = wc.load_course("h0.3_irr1_s0")
        state = jax.jit(env.reset_on_course)(jax.random.PRNGKey(0), *_course_arrays(course))
        _assert_on_course(env, state, course)

    def test_initial_pose_is_unchanged_by_the_course(self, env):
        course = wc.load_course("h0.3_irr1_s0")
        a = jax.jit(env.reset)(jax.random.PRNGKey(4))
        b = jax.jit(env.reset_on_course)(jax.random.PRNGKey(4), *_course_arrays(course))
        np.testing.assert_array_equal(a.data.qpos, b.data.qpos)
        np.testing.assert_array_equal(a.info["rng"], b.info["rng"])

    @pytest.mark.parametrize("name", PAIR)
    @pytest.mark.parametrize("hops", [[1.0] * 40, [3.7] * 12, [0.2] * 30 + [8.0] * 4])
    def test_blocks_stay_on_course_at_any_speed(self, env, hops, name):
        course = wc.load_course(name)
        state = jax.jit(env.reset_on_course)(jax.random.PRNGKey(1), *_course_arrays(course))
        step = jax.jit(env.step)
        for state in _walk(env, state, step, hops):
            _assert_on_course(env, state, course)

    def test_same_ground_for_different_keys(self, env):
        course = wc.load_course("h0.3_irr1_s1")
        arrays = _course_arrays(course)
        step = jax.jit(env.step)
        layouts = []
        for key in (0, 99):
            state = jax.jit(env.reset_on_course)(jax.random.PRNGKey(key), *arrays)
            for state in _walk(env, state, step, [2.5] * 10):
                pass
            # Reset poses differ, so compare at the same torso position.
            layouts.append((_blocks(env, state), float(state.data.qpos[1])))
        (b0, x0), (b1, x1) = layouts
        assert x0 == pytest.approx(x1, abs=0.5)
        # Same window of the course in view (up to a block at the recycle boundary).
        assert len(set(b0[0]) & set(b1[0])) >= env._K - 1

    @pytest.mark.parametrize("set_name", ["h0.3_irr1", "h0.3_irr1_tilt20"])
    def test_vmapped_episodes_walk_their_own_courses(self, env, set_name):
        # A tilted and an untilted course in one batch, too.
        courses = wc.courses_for_episodes(set_name, 3) + [wc.load_course(TILTED)]
        xs, tops, tilts = wc.stack_courses(courses)
        keys = jax.random.split(jax.random.PRNGKey(0), len(courses))
        state = jax.jit(jax.vmap(env.reset_on_course))(
            keys, jp.asarray(xs), jp.asarray(tops), jp.asarray(tilts))
        step = jax.jit(jax.vmap(env.step))
        for _ in range(8):
            state = state.replace(data=state.data.replace(
                qpos=state.data.qpos.at[:, 1].add(3.0)))
            state = step(state, jp.zeros((len(courses), env.action_size)))
        for i, course in enumerate(courses):
            one = jax.tree.map(lambda a: a[i], state)
            _assert_on_course(env, one, course)

    @pytest.mark.parametrize("name", PAIR)
    def test_running_off_the_end_parks_blocks(self, env, name):
        course = wc.load_course(name)
        short = wc.Course("short", course.x[:20], course.top[:20], course.meta,
                          tilt=course.tilt[:20])
        state = jax.jit(env.reset_on_course)(jax.random.PRNGKey(0), *_course_arrays(short))
        parked_at = []
        for state in _walk(env, state, jax.jit(env.step), [5.0] * 12):
            x = np.asarray(state.data.mocap_pos[:, 0])
            parked_at.append(int((x == PARK_X).sum()))
            # Once the course has started running out, never wrap back to its start.
            if parked_at[-1]:
                assert not ((x > PARK_X / 2) & (x < short.x[-1] - 15.0)).any()
        assert parked_at[-1] == env._K         # everything parked, and stays parked
        assert parked_at == sorted(parked_at)  # monotonic: nothing un-parks
        np.testing.assert_array_equal(np.asarray(state.data.mocap_quat),
                                      np.tile([1.0, 0, 0, 0], (env._K, 1)))

    def test_bad_courses_are_rejected(self, env):
        course = wc.load_course("h0.3_irr1_s0")
        with pytest.raises(ValueError, match="float"):
            env.check_course(course.x, np.full_like(course.top, 1.5))
        with pytest.raises(ValueError, match="ascending"):
            env.check_course(course.x[::-1], course.top)
        with pytest.raises(ValueError, match="blocks"):
            env.check_course(course.x[:3], course.top[:3])
        tilted = wc.load_course(TILTED)
        env.check_course(tilted.x, tilted.top, tilted.tilt)   # the committed one is fine
        with pytest.raises(ValueError, match="exceeds"):
            env.check_course(course.x, course.top, np.full_like(course.top, np.deg2rad(50)))
        top = course.top.copy()
        top[5] = 0.0
        tilt = np.where(top > 0, np.deg2rad(10), 0.0)
        env.check_course(course.x, top, tilt)
        tilt[5] = np.deg2rad(10)
        with pytest.raises(ValueError, match="buried"):
            env.check_course(course.x, top, tilt)
        # 0.95 m is fine untilted (max 0.99 m) but its corner clears the floor at 30 deg.
        tall = np.full_like(course.top, 0.95)
        env.check_course(course.x, tall)
        with pytest.raises(ValueError, match="float"):
            env.check_course(course.x, tall, np.full_like(tall, np.deg2rad(30)))
