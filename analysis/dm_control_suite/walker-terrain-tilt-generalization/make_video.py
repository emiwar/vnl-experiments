"""2x2 collage on 25 deg tilted blocks: servo off/on (rows) x block sensor off/on (columns),
all four with efference copy, forward model and privileged critic, at matched training
reward 800.

    MUJOCO_GL=egl ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/make_video.py

An illustration of `dmc_effects_matched.png`, not a measurement. One episode per tile
cannot show a ~25-60 point effect; the 256-course scores in `dmc/data.csv` do.

**Why these four.** Servo and block sensor are the two factors with the largest
generalization effects at equal flat-block skill (servo costs, sensor helps), and the
`eff+fm` background has the most matched runs (4-7 per cell). Every run is read at its
own reward-800 checkpoint, so all four are equally good on flat-topped blocks.

**Which run per cell.** The run whose 256-course 5-30 deg mean (`eval_dmc`) is closest
to its cell's mean, i.e. a typical run, not the best one.

**Which tilt and course.** 25 deg: the tilt is plainly visible from the side and every
policy degrades without collapsing. The course is the one of the three fixed
``h0.3_irr1_s{0,1,2}_tilt25`` courses whose four episode returns are, in RMS z-score,
closest to each run's own 256-course mean at 25 deg: the most *typical* episode for all
four, chosen without looking at which tile wins. All four tiles walk the same course.

**What is shown.** Each tile is re-rendered from the run's ``activations_dmc`` recording
on that course: the recorded ``qpos`` with the blocks placed (position and tilt) from the
fixed course by the env's recycle rule, so it is exactly the rollout `matched/data.csv`
was computed from. No physics is re-simulated. Eval episodes never terminate, so a fallen
walker keeps flailing. Camera ``side`` (the tracking camera of the WandB eval videos),
640x480 per tile, 40 fps = real time (ctrl_dt 25 ms), all 1000 steps.

Label line 2: this episode's return, and the run's 256-course mean at 25 deg.

Writes ``eval_videos/collage_2x2_tilt25_servo_sensor.mp4`` (repo root, gitignored),
``video_audit.txt`` and ``figures/video_tilt25_contact_sheet.png``.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import imageio.v3 as iio
import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from vnl_experiments.artifacts import Store, get_producer
from vnl_experiments.dmc.record_activations import build_env
from vnl_experiments.envs import walker_terrain as WT
from vnl_experiments.video_editing.hq_video import HQVideoWriter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUTPUT = REPO / "eval_videos" / "collage_2x2_tilt25_servo_sensor.mp4"
AUDIT = HERE / "video_audit.txt"
CONTACT_SHEET = HERE / "figures" / "video_tilt25_contact_sheet.png"
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
W, H = 640, 480
FPS = 40
STILL_S = 12.0
CAMERA = "side"

LEVEL = 800
TILT = 25
COURSE_SET = f"h0.3_irr1_tilt{TILT}"
#: Tile order: top-left, top-right, bottom-left, bottom-right.
CELLS = [("eff+fm+priv", "no servo, no block sensor"),
         ("eff+fm+sensor+priv", "no servo, block sensor"),
         ("eff+fm+servo+priv", "servo, no block sensor"),
         ("eff+fm+servo+sensor+priv", "servo, block sensor")]


def pick_runs(d: pd.DataFrame) -> dict[str, pd.Series]:
    """Per cell, the run whose 5-30 deg mean is closest to the cell mean."""
    tilted = (d[d.tilt_deg > 0].groupby(["cell", "wandb_id", "ckpt_step"])["return"]
              .mean().reset_index())
    out = {}
    for cell, _ in CELLS:
        g = tilted[tilted.cell == cell]
        out[cell] = g.loc[(g["return"] - g["return"].mean()).abs().idxmin()]
    return out


def pick_episode(picks, d: pd.DataFrame, fixed: pd.DataFrame) -> tuple[int, list[float]]:
    """The fixed course whose episodes are most typical (RMS z vs each run's 256-course mean)."""
    scores = []
    for ep in range(3):
        z = []
        for r in picks.values():
            e = fixed[(fixed.wandb_id == r.wandb_id) & (fixed.tilt_deg == TILT)
                      & (fixed.episode == ep)]["return"].item()
            ref = d[(d.wandb_id == r.wandb_id) & (d.tilt_deg == TILT)].iloc[0]
            z.append((e - ref["return"]) / ref["return_sd"])
        scores.append(float(np.sqrt(np.mean(np.square(z)))))
    return int(np.argmin(scores)), scores


def recording(wandb_id: str, step: int) -> tuple[Path, dict]:
    producer = get_producer("activations_dmc")
    sid = producer.spec_id(producer.spec(course=COURSE_SET, step=step))
    entry = Store().lookup("activations_dmc", wandb_id, sid)
    if entry is None:
        raise SystemExit(f"{wandb_id}: no {sid}; pull activations_dmc first")
    if int(entry.resolved["checkpoint_step"]) != step:
        raise SystemExit(f"{wandb_id} {sid}: step {entry.resolved['checkpoint_step']}")
    return Store().root / entry.path, entry.resolved


def block_poses(env, max_torso_x: float, cx, ct, ctilt) -> tuple[np.ndarray, np.ndarray]:
    """The K live blocks: the first K course entries not yet recycled (a block recycles
    once it is ``back_margin`` behind the torso, and never comes back)."""
    L, K, Hh = env._L, env._K, env._H
    keep = np.flatnonzero(np.isfinite(cx) & (cx + L >= max_torso_x - env._terrain.back_margin))[:K]
    pos = np.zeros((K, 3))
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (K, 1))
    pos[:, 0] = WT.PARK_X
    pos[:, 2] = -2.0 * Hh
    x, top, tilt = cx[keep], ct[keep], ctilt[keep]
    # WalkerTerrain._course_block in numpy: rotate about the top-face centre.
    top = np.where(top > 1e-6, top, -WT._BURY_DEPTH)
    pos[: len(keep), 0] = x + Hh * np.sin(tilt)
    pos[: len(keep), 2] = top - Hh * np.cos(tilt)
    quat[: len(keep)] = np.stack([np.cos(tilt / 2), 0 * tilt, -np.sin(tilt / 2), 0 * tilt], -1)
    return pos, quat


def render_episode(env, path: Path, ep: int) -> list[np.ndarray]:
    with h5py.File(path) as f:
        qpos, qvel = f["qpos"][:, ep], f["qvel"][:, ep]
        cx, ct, ctilt = f["course_x"][ep], f["course_top"][ep], f["course_tilt"][ep]
    m = env.mj_model
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=H, width=W)
    frames, xmax = [], -np.inf
    try:
        for t in range(qpos.shape[0]):
            d.qpos[:], d.qvel[:] = qpos[t], qvel[t]
            xmax = max(xmax, float(qpos[t, 1]))
            d.mocap_pos[:], d.mocap_quat[:] = block_poses(env, xmax, cx, ct, ctilt)
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=CAMERA)
            frames.append(r.render().copy())
    finally:
        r.close()
    return frames


def draw_label(tile: np.ndarray, text: str) -> np.ndarray:
    """Top-left label on a dark translucent box, as make_collage.draw_label."""
    img = Image.fromarray(tile)
    dr = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.truetype(str(FONT), 20)
    x0, y0, x1, y1 = dr.textbbox((16, 12), text, font=font)
    dr.rectangle((x0 - 8, y0 - 8, x1 + 8, y1 + 8), fill=(0, 0, 0, 165))
    dr.text((16, 12), text, font=font, fill=(255, 255, 255))
    return np.asarray(img)


def compose(frames, labels) -> np.ndarray:
    tiles = [draw_label(f, lab) for f, lab in zip(frames, labels)]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def main() -> None:
    d = pd.read_csv(HERE / "dmc" / "data.csv")
    d = d[(d.basis == f"reward_{LEVEL}") & (d.cohort == "factors")]
    fixed = pd.read_csv(HERE / "matched" / "data.csv")
    fixed = fixed[fixed.level == LEVEL]
    picks = pick_runs(d)
    ep, scores = pick_episode(picks, d, fixed)

    tiles, labels = [], []
    audit = [f"# {OUTPUT.name}: {TILT} deg tilted blocks, matched training reward {LEVEL}; "
             f"rows servo off/on, columns block sensor off/on (all eff+fm+priv).",
             "# Course choice, RMS z of the four episodes vs each run's 256-course mean at "
             f"{TILT} deg: " + ", ".join(f"s{i} {s:.2f}" for i, s in enumerate(scores))
             + f" -> s{ep}.",
             "tile,cell,wandb_id,ckpt_step,course,episode_return,episode_distance_m,"
             f"dmc_return_{TILT}deg,dmc_return_5_30,cell_mean_5_30,recording_gpu"]
    for i, (cell, label) in enumerate(CELLS):
        r = picks[cell]
        path, res = recording(r.wandb_id, int(r.ckpt_step))
        env = build_env("WalkerWalkTerrain",
                        {"terrain": res["terrain"], "servo_kp": res["servo_kp"]}, impl="jax")
        if (res["servo_kp"] > 0) != ("servo" in cell):
            raise SystemExit(f"{r.wandb_id}: servo_kp {res['servo_kp']} but cell {cell}")
        if bool(res["terrain"]["observed"]) != ("sensor" in cell):
            raise SystemExit(f"{r.wandb_id}: observed {res['terrain']['observed']} but cell {cell}")
        e = fixed[(fixed.wandb_id == r.wandb_id) & (fixed.tilt_deg == TILT)
                  & (fixed.episode == ep)].iloc[0]
        dmc = d[(d.wandb_id == r.wandb_id) & (d.tilt_deg == TILT)].iloc[0]
        cell_mean = d[(d.cell == cell) & (d.tilt_deg > 0)]["return"].mean()
        print(f"rendering {cell} {r.wandb_id} episode {ep}", flush=True)
        tiles.append(render_episode(env, path, ep))
        labels.append(f"{label}\nthis episode {e['return']:.0f}  ·  "
                      f"mean of 256 courses {dmc['return']:.0f}")
        audit.append(f"{i},{cell},{r.wandb_id},{int(r.ckpt_step)},{e.course},"
                     f"{e['return']:.1f},{e.distance_m:.2f},{dmc['return']:.1f},"
                     f"{r['return']:.1f},{cell_mean:.1f},"
                     f"{Store().lookup('activations_dmc', r.wandb_id, path.stem).producer.get('gpu')}")
    AUDIT.write_text("\n".join(audit) + "\n")
    print("\n".join(audit))

    writer = HQVideoWriter(OUTPUT, 2 * W, 2 * H, FPS, pix_fmt="rgb24")
    for frames in zip(*tiles):
        writer.write(compose(frames, labels))
    n = writer.close()
    CONTACT_SHEET.parent.mkdir(exist_ok=True)
    iio.imwrite(CONTACT_SHEET, compose([t[int(STILL_S * FPS)] for t in tiles], labels))
    print(f"Wrote {OUTPUT} ({n} frames @ {FPS} fps), {CONTACT_SHEET.name}, {AUDIT.name}")


if __name__ == "__main__":
    main()
