"""2x2 collage: foot lift without (top) vs with (bottom) the block sensor.

    MUJOCO_GL=egl ../../../../.venv/bin/python make_video.py

An illustration for ``figures/gait_features.png`` (swing-foot peak height panel), not a
measurement, and **deliberately cherry-picked** to show the effect clearly: of the
``eff+priv`` runs, the one with among the highest flat-ground swing peaks, and of the
``eff+sensor+priv`` runs the one with the lowest. Both are torque, efference copy,
privileged critic, no forward model, and share init/PPO seed i42/p1234. The full
distribution is in ``gait_features.png``.

Columns: irregular 0.3 m blocks (course ``h0.3_irr1_s2``, the same ground for both
runs) | flat ground. Each tile is re-rendered from the ``activations_dmc`` recording at
the 480 215 040 checkpoint -- the recorded ``qpos`` with the blocks placed from the fixed
course by the env's recycle rule -- so it shows exactly the rollout the CSVs were
computed from. No physics is re-simulated. Camera ``side`` (the tracking camera the
WandB eval videos use) pulled back 1.3x so high steps stay in frame, 640x480 per tile, 40 fps = real time (ctrl_dt 25 ms).

The second label line is the mean swing-foot peak height over the frames shown
(``gait.episode_features``, which skips the first 1 s stand-up), so the number matches
what the viewer sees.

Writes ``eval_videos/collage_2x2_foot_lift_sensor.mp4`` (repo root, gitignored),
``video_audit.txt`` and ``figures/foot_lift_contact_sheet.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
from gait import episode_features  # noqa: E402

from vnl_experiments.dmc.record_activations import build_env  # noqa: E402
from vnl_experiments.envs import walker_terrain as WT  # noqa: E402
from vnl_experiments.video_editing.hq_video import HQVideoWriter  # noqa: E402

HERE = Path(__file__).resolve().parent
OUTPUT = C.REPO / "eval_videos" / "collage_2x2_foot_lift_sensor.mp4"
AUDIT = HERE / "video_audit.txt"
CONTACT_SHEET = HERE / "figures" / "foot_lift_contact_sheet.png"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
W, H = 640, 480
FPS = 40
N_FRAMES = 640          # 16 s; the sensor run stalls at a block on s2 from ~17.5 s
STILL_FRAME = 460
CAMERA = "side"
#: The ``side`` camera crops the torso during high steps; pull it back for this render.
CAMERA_PULLBACK = 1.3

#: (row label, wandb_id) top to bottom; (column label, course set, episode) left to right.
ROWS = [("no block sensor", "i5dr3ysp"), ("block sensor", "d7ytv3fx")]
COLS = [("irregular blocks", "h0.3_irr1", {"i5dr3ysp": 2, "d7ytv3fx": 2}),
        ("flat ground", "flat", {"i5dr3ysp": 1, "d7ytv3fx": 2})]
EXPECT = {"i5dr3ysp": "eff+priv", "d7ytv3fx": "eff+sensor+priv"}


def block_positions(torso_x: float, course_x, course_top, env) -> np.ndarray:
    """The K live blocks' mocap positions: the first K course entries not yet recycled."""
    L, K, Hh = env._L, env._K, env._H
    keep = np.flatnonzero(np.isfinite(course_x)
                          & (course_x + L >= torso_x - env._terrain.back_margin))[:K]
    pos = np.zeros((K, 3))
    pos[:, 0] = WT.PARK_X
    pos[:, 2] = -2.0 * Hh
    top = course_top[keep]
    pos[: len(keep), 0] = course_x[keep]
    pos[: len(keep), 2] = np.where(top > 1e-6, top, -WT._BURY_DEPTH) - Hh
    return pos


def render_episode(env, rec: C.Rec, ep: int) -> list[np.ndarray]:
    m = env.mj_model
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=H, width=W)
    cx, ct = rec.data["course_x"][ep], rec.data["course_top"][ep]
    frames = []
    try:
        for t in range(N_FRAMES):
            d.qpos[:] = rec.data["qpos"][t, ep]
            d.qvel[:] = rec.data["qvel"][t, ep]
            d.mocap_pos[:] = block_positions(d.qpos[1], cx, ct, env)
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=CAMERA)
            frames.append(r.render().copy())
    finally:
        r.close()
    return frames


def draw_label(tile: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(tile)
    dr = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.truetype(str(FONT), 22)
    x0, y0, x1, y1 = dr.textbbox((16, 12), text, font=font)
    dr.rectangle((x0 - 8, y0 - 8, x1 + 8, y1 + 8), fill=(0, 0, 0, 165))
    dr.text((16, 12), text, font=font, fill=(255, 255, 255))
    return np.asarray(img)


def compose(frames, labels) -> np.ndarray:
    tiles = [draw_label(f, lab) for f, lab in zip(frames, labels)]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def window_features(rec: C.Rec, ep: int, terrain: bool) -> dict:
    data = {k: (v[:N_FRAMES] if k not in ("course_x", "course_top", "max_torso_x") else v)
            for k, v in rec.data.items()}
    return episode_features(data, ep, terrain=terrain)


def main() -> None:
    runs = C.load_runs().set_index("wandb_id")
    for w, cond in EXPECT.items():
        if runs.loc[w, "condition"] != cond:
            raise SystemExit(f"{w} is {runs.loc[w, 'condition']}, expected {cond}")
    _, cfg = C.load_weights(ROWS[0][1])
    env = build_env("WalkerWalkTerrain", cfg["env_params"], impl="jax")  # render only
    cam = env.mj_model.camera(CAMERA).id
    env.mj_model.cam_pos[cam] *= CAMERA_PULLBACK

    tiles, labels = [], []
    audit = [f"# {OUTPUT.name}: foot lift without (top) vs with (bottom) block sensor.",
             "# Cherry-picked illustration; the distribution is figures/gait_features.png.",
             f"# First {N_FRAMES} frames ({N_FRAMES / FPS:.0f} s) of each episode, rendered "
             f"from activations_dmc step {C.STEP}; swing peak over those frames.",
             "tile,wandb_id,condition,seed_pair,course,episode,course_name,"
             "swing_peak_window,swing_peak_episode,return_episode,reward_480M"]
    gait = __import__("pandas").read_csv(HERE / "gait.csv")
    for row_label, w in ROWS:
        r = runs.loc[w]
        for col_label, course, eps in COLS:
            ep = eps[w]
            rec = C.load_rec(w, course, acts=False)
            terrain = course != "flat"
            fw = window_features(rec, ep, terrain)
            fe = episode_features(rec.data, ep, terrain)
            tiles.append(render_episode(env, rec, ep))
            labels.append(f"{row_label}, {col_label}\n"
                          f"mean swing-foot peak {fw['swing_peak']:.2f} m")
            audit.append(f"{len(tiles) - 1},{w},{r.condition},{r.seed_pair},{course},{ep},"
                         f"{rec.attrs['course_names'][ep]},{fw['swing_peak']:.3f},"
                         f"{fe['swing_peak']:.3f},{fe['return']:.0f},{r.reward_480M:.1f}")
            print(audit[-1], flush=True)
    for course in ("flat", "h0.3_irr1"):
        g = gait[(gait.course == course) & gait.condition.isin(EXPECT.values())]
        s = g.groupby("condition").swing_peak.agg(["mean", "min", "max", "count"]).round(3)
        audit.append(f"# condition swing_peak on {course} (gait.csv, all runs):\n# "
                     + s.to_string().replace("\n", "\n# "))
    AUDIT.write_text("\n".join(audit) + "\n")

    writer = HQVideoWriter(OUTPUT, 2 * W, 2 * H, FPS, pix_fmt="rgb24")
    for frames in zip(*tiles):
        writer.write(compose(frames, labels))
    n = writer.close()
    CONTACT_SHEET.parent.mkdir(exist_ok=True)
    iio.imwrite(CONTACT_SHEET, compose([t[STILL_FRAME] for t in tiles], labels))
    print(f"Wrote {OUTPUT} ({n} frames @ {FPS} fps), {CONTACT_SHEET.name}, {AUDIT.name}")


if __name__ == "__main__":
    main()
