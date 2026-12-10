# Which factors help walker-terrain policies generalize to tilted blocks?

## Question

A colleague suggested that the explicit forward model might generalize better. This
analysis tests that, and more broadly asks **which of the five
[`walker-terrain-factors`](../walker-terrain-factors/) additions keep helping on
terrain the policies never trained on.** The additions are forward model, block sensor,
privileged critic, efference copy and servo actuators.

The new terrain is **tilted blocks**: training-distribution courses (0.3 m blocks,
irregularity 1) with every block's top rotated by exactly ±θ, θ ∈ {5, 10, …, 30}°.
Training blocks are always flat-topped.

There are two questions, and they have different answers:
- **At a fixed budget (480 M steps)**, which additions give a better policy on tilted
  blocks?
- **At equal skill on flat-topped blocks**, does any combination generalize better? This
  is answered two ways:
  - each run is read at the checkpoint where its training reward first reached 800 or
    850;
  - the 480 M runs are compared at equal untilted return.

**Short answer.**
- **Forward model: no.** At 480 M it gives a much better tilted-block policy (+80 on the
  5–30° mean). But at equal flat-block skill its effect is +5 to +7 [CI about −7 to
  +18], and ≈ 0 at 30°. Its advantage is that it learns faster, not that its policy
  transfers better. The colleague's hypothesis is not supported.
- **Servo actuators: they hurt.** At equal flat-block skill, servo runs lose 24–27 more
  on the 5–30° mean and about 55 more at 30°. This replicates at reward 800, at 850, and
  at 480 M with untilted return held equal.
- **Block sensor and efference copy: they help a little.** Each adds about +12 to +18 on
  the 5–30° mean and +20 to +40 at 30°, at equal flat-block skill. This holds although
  the sensor never reports the tilt.
- **Network width: no effect. Delay: shorter is better** (cohorts of the matched-reward
  folder, small n).

These answers come from a new eval, `eval_dmc`: 256 random courses per run, each walked
at all seven tilt levels. They **replace** an earlier version of this report, which
scored runs on 3 fixed courses and found "no combination differs at equal flat-block
skill". That null came from measurement noise; see
[What changed](#what-changed-from-the-3-course-readout).

## Dataset & comparability

- **Runs.**
  - **Fixed budget:** the 84 runs of the factor grid that reached the 480 215 040
    checkpoint. The selection is `walker-terrain-factors`' `CONDITIONS` restricted to
    `summary._step` ≥ that step, frozen in `runs.csv`. All 84 are read at that
    checkpoint, including runs trained to 2 G or 4 G. The grid has 24 cells with 1–8 runs
    each and 7 seed pairs shared across cells. The forward model always has a privileged
    critic, and the 13 "privileged critic off" runs are all DelayedMLP.
  - **Matched reward:** the `factors` cohort of
    [`walker-terrain-matched-reward`](../walker-terrain-matched-reward/), 77 runs in the
    16 privileged-critic cells (delay 5, actor 4×256). Each run is read at the first
    checkpoint at or after its training eval reward (256 episodes on random training
    terrain) first reached **800** (50 runs) or **850** (36 runs). The checkpoints are
    recomputed from the `history` artifacts with that folder's code, and checked against
    its committed `data.csv`.
  - **Other axes:** that folder's `size` (actor 4×64 to 4×1024) and `delay` (0–3 steps)
    cohorts, at their matched checkpoints, are also scored. They are used only in
    § [Width and delay](#width-and-delay-at-matched-reward).
- **Primary measurement: `eval_dmc`** (`extract_dmc.py` → `dmc/data.csv`).
  - Each run walks **256 random training-distribution courses**, each at all seven tilt
    levels. A course keeps the same blocks, the same uphill/downhill signs and the same
    start pose at every level, so 0° is the untilted twin of every tilted episode.
  - Every run walks the same 256 × 7 courses, pinned by `courses_sha256`.
  - Episodes are 1000 steps of the bare eval env: unscaled reward, deterministic
    actions, no termination.
  - The readouts are per-episode **return** (0–1000) and **distance** walked in 25 s.
    The unit of analysis is the run's mean over 256 courses per level.
  - Coverage is complete: 84/84 at 480 M, 50/50 at 800 and 36/36 at 850 (`dmc/coverage.txt`).
- **Secondary measurement: `activations_dmc`** (`extract.py`, `extract_matched.py`). The
  same checkpoints recorded on the three fixed courses `h0.3_irr1_s{0,1,2}` and their
  tilted twins, with per-step state and activations. It is used here only for the
  measurement comparison. It remains the data for any mechanism follow-up.
- **Statistics** (`stats_dmc.py` → `dmc/*.csv`).
  - Main-effects OLS of the factors plus seed-pair fixed effects, fit per tilt level and
    on the run's **mean over 5–30°** ("5–30°"). Adjusted means are g-computed.
  - "At equal 0°" adds the run's own untilted score and its square as covariates.
  - Pairwise interactions on the 5–30° mean are all within 1.5 SE at matched reward, so
    the additive model is kept. At 480 M (privileged-critic runs), servo×sensor is
    +39 ± 11 and servo×fm −27 ± 12, so the 480 M main effects average over those.
  - Matched-reward comparisons use 4 factors, since the privileged critic is always on.
    The 480 M comparisons with them use only the privileged-critic runs (`budget_480M_priv`,
    the same 16 cells).
- **Programmatic comparability** (`comparability.txt`): every non-factor invariant is
  single-valued (PPO, network sizes, terrain, `impl`, nnx-ppo and playground commits).
  `extract.py` reuses the factor grid's `check_invariants` and its list of
  training-path-equivalent commits.
- **`eval_dmc` provenance** (`dmc/provenance.txt`):
  - all 229 artifacts were made at `467c016` on **A100**, with warp, mujoco 4.0.0, jax
    0.12.0.1 and nnx-ppo `21d66431`;
  - none has a NaN episode;
  - every artifact's `checkpoint_step` equals the requested step.

  So the GPU split that affected the 3-course recordings (A100 and H200 alternating with
  tilt level) does not apply here. `vnl_experiments.dirty` is True on all of them, and
  the diff was not recorded.
- **Manual comparability:** inherited from `walker-terrain-factors` and
  `walker-terrain-matched-reward`: the same selections, invariants and commit lists.
- **Caveats:**
  - **The block sensor never sees the tilt.** It reports what it would on the untilted
    twin course.
  - **Selection at matched reward.** Slow cells are represented by the runs that got
    there. `fm` alone has no run at 800. `(none)`, `sensor`, `servo` and `eff+servo` have
    1 run each, typically the luckiest seed or a 2–4 G run. The matched checkpoints
    differ by up to 6× in training steps. Within a level, the checkpoint step does not
    predict the tilted score (r = 0.05 at 800, −0.09 at 850).
  - **Privileged critic** is tested only at 480 M (13 MLP runs off). Its "off" mean
    extrapolates to FM-without-privileged-critic, a cell that cannot exist.

## Measurement: 3 fixed courses vs 256 random ones

![3-course vs 256-course score per run](figures/dmc_measurement.png)

Each dot is one run's checkpoint scored both ways. With 3 courses, one fall costs a run
100–300 return. Within a run, the SD across courses is 100–150 (`dmc/reliability.csv`).
- **At 480 M**, runs differ a lot (between-run SD 97 at 0°, 65 at 30°), so the 3-course
  score still ranks them roughly. It correlates 0.81 with the 256-course score at 0°, and
  0.57 at 30°.
- **At matched reward**, runs are by design close together (between-run SD 14 at 0° and
  23 on the 5–30° mean). There the 3-course score is mostly noise: r = 0.43 with the
  256-course 5–30° mean at 800, and 0.37 at 850.

**The 256-course score is reliable.** Split-half reliability (even vs odd courses,
Spearman–Brown) is ≥ 0.99 at every level at 480 M. At matched reward it is 0.98 (800) and
0.96 (850) for the 5–30° mean, and 0.95 at 30°. Matched runs therefore genuinely differ
on tilted blocks, by an SD of about 20–40 depending on tilt.

**The match carries over.** On 256 random untilted courses, the matched factor runs score
799 (800 level) and 848 (850 level) on average, against training-eval rewards of 801 and
846 at the same checkpoints. No factor shifts the matched untilted score by more than 8 (CIs within
[−10, +17]).

## Fixed budget (480 M steps)

![Adjusted means off vs on per factor and tilt, 480 M](figures/dmc_effects_by_tilt.png)

Each panel is one factor across the tilt sweep, with adjusted means off (open) and on
(filled) and 95 % CI. The lower row is distance walked.
- Forward model, sensor, privileged critic and efference copy keep a clear gap at every
  level, narrowing at 25–30°.
- **Servo flips sign**: +27 untilted, ≈ 0 by 20°, −31 at 30°.

| factor | 0° | 15° | 30° | 5–30° mean |
|---|---|---|---|---|
| forward model | 752 → 842 [+69, +110] | 674 → 766 [+74, +112] | 510 → 560 [+35, +66] | 638 → 718 [+62, +97] |
| block sensor | 753 → 825 [+53, +91] | 676 → 748 [+54, +90] | 504 → 558 [+39, +68] | 638 → 704 [+50, +82] |
| privileged critic | 695 → 804 [+81, +138] | 623 → 726 [+76, +130] | 471 → 540 [+48, +91] | 590 → 684 [+69, +118] |
| efference copy | 755 → 812 [+38, +76] | 675 → 736 [+44, +79] | 503 → 550 [+33, +62] | 637 → 693 [+40, +72] |
| servo | 776 → 803 [+8, +46] | 705 → 717 [−5, +30] | 543 → 512 [−45, −17] | 669 → 670 [−15, +17] |

Adjusted mean return, factor off → on [95 % CI of the difference], all 84 runs. All
levels and distance are in `dmc/effects.csv`.

## At equal flat-block skill

![Factor effects: fixed budget, equal 0°, matched reward](figures/dmc_effects_matched.png)

Each panel is one factor, privileged-critic runs only, so that all bases have the same
16 cells. It shows adjusted means off (open) and on (filled) at three readouts:
- 480 M as-is;
- 480 M at equal untilted return (the covariate-adjusted model);
- matched training reward 800 and 850.

For each readout, the panel shows untilted, the 5–30° mean and 30°.

What to look at:
- **Forward model:** a large gap at 480 M that closes completely in every equal-skill
  readout.
- **Servo:** the gap reverses and *widens* with tilt in every equal-skill readout.
- **Sensor and efference:** a small but consistent gap at 30°.

| factor | 480 M at equal 0°, 5–30° | reward 800, 5–30° | reward 850, 5–30° | reward 800, 30° | reward 850, 30° |
|---|---|---|---|---|---|
| forward model | 667 → 672 [−6, +17] | 674 → 681 [−4, +18] | 716 → 721 [−7, +17] | 534 → 537 [−12, +18] | 568 → 561 [−25, +13] |
| block sensor | 666 → 673 [−3, +16] | 668 → 686 [+6, +29] | 709 → 725 [+3, +29] | 514 → 553 [+23, +55] | 544 → 577 [+12, +53] |
| efference copy | 663 → 674 [+4, +19] | 669 → 682 [+1, +25] | 711 → 723 [−0, +25] | 516 → 545 [+13, +46] | 550 → 571 [+1, +40] |
| servo | 678 → 656 [−29, −15] | 692 → 665 [−37, −17] | 732 → 708 [−36, −13] | 565 → 509 [−70, −42] | 593 → 540 [−71, −35] |

Adjusted mean return, off → on [95 % CI of the difference]. The "480 M at equal 0°"
column uses all 84 runs and five factors (privileged critic: 661 → 671 [−4, +22]).
Residual dof: 72 (480 M), 39 (800), 26 (850).

**Distance** (5–30° mean, m) tells the same story:
- forward model 23.5 → 26.6 at 480 M, but 25.0 → 24.9 at 800 and 27.1 → 26.0 at 850;
- servo 25.5 → 24.3 at 800 [−2.0, −0.4];
- sensor and efference are within ±1 m at matched reward.

So the sensor and efference gains on tilted blocks are in staying upright and in
reward-scored posture rather than in speed.

![Every combination at matched reward](figures/dmc_matched_ranking.png)

Each row is one combination, with its untilted mean (open circle), 5–30° mean (filled)
and 30° mean (diamond). Small dots are single runs' 5–30° means. Rows are sorted by the
5–30° mean at 800.
- All untilted means sit near the matched level, while the tilted ones spread.
- **Combinations differ on tilted blocks.** A one-way ANOVA of the 5–30° mean across
  cells with ≥ 2 runs gives p = 1e-4 at 800 (11 cells) and p = 7e-4 at 850 (9 cells).
  At 30° it gives p < 1e-5 and p = 2e-4. On the untilted score: p = 0.15 and 0.07.
- **The ranking replicates between levels.** The Spearman correlation of combination
  means is 0.74 on the 5–30° mean and 0.82 at 30° (15 combinations; p = 0.002 and
  0.0002).
- **Servo combinations fill the bottom of both lists.** The top is
  `eff+fm+sensor` at both levels: 721 at 800 and 745 at 850, against 652–665 for
  `fm+servo`, `servo+sensor` and `eff+fm+servo`.
- Its rank follows from the additive effects: sensor and efference on, servo off. The
  forward model contributes nothing here. `eff+sensor` (695 at 800) and `fm+sensor`
  (686) are close behind.

### Video: servo × sensor on 25° blocks

![Contact sheet at 12 s](figures/video_tilt25_contact_sheet.png)

`eval_videos/collage_2x2_tilt25_servo_sensor.mp4` (gitignored; `make_video.py`).

**What's shown:**
- The 2×2 is servo off/on (rows) × block sensor off/on (columns), all with efference
  copy, forward model and privileged critic. Each run is read at its reward-800
  checkpoint.
- Per cell, the run shown is the one whose 256-course 5–30° mean is closest to its
  cell's mean.
- All four walk the same course, `h0.3_irr1_s0_tilt25`, for all 1000 steps in real time.
- Tiles are re-rendered from the `activations_dmc` recordings (recorded `qpos`, blocks
  placed from the course), so they are exactly the rollouts in `matched/data.csv`.

**How the course was chosen:** of the three fixed courses, it is the one whose four
returns are most typical of each run's 256-course mean at 25°. The RMS z is 0.41,
against 0.50 and 0.44 for the other two (`video_audit.txt`). The choice did not look at
which tile does best.

**It's an illustration, not evidence.** On this course the four episodes score 607, 550,
549 and 540, while the runs' 256-course means at 25° are 610, 658, 573 and 591.
- The sensor run has a below-average episode here.
- One episode has an SD of ~150, so it cannot show a 25–60 point effect.
- What the video does show is *how* the policies lose return on tilted blocks.

**Render check:** block-contact penetration matches that on the untilted twin course and
on the floor (median 1–2 mm, worst 4–6 cm on hard landings), so the blocks are placed
where the simulation had them.

## Width and delay at matched reward

The `size` and `delay` cohorts were scored at their matched checkpoints too
(`dmc/other_axes.csv`). The model is: score on the axis plus cell fixed effects, using
the same-cell `factors` runs as the 4×256 / delay-5 points.
- **Actor width (4×64 to 4×1024)** has no effect: 0.2 per doubling [−5, +5] on the
  5–30° mean at 800 (83 runs), and 4.8 [−2, +12] at 850.
- **Delay** costs about 11–12 return per step of delay on the 5–30° mean, and 17–19 per
  step at 30°, at both levels (p < 0.001).
  - It comes from only 17 runs (14 at 850) in 4 cells, and only 6 of them are at delay
    0–3.
  - At 800, delay also costs 6 per step untilted [−9, −2], so part of this is residual
    flat-block skill.
  - Read it as a lead: less sensorimotor delay may make a policy more robust to
    unforeseen surfaces.

## What changed from the 3-course readout

The previous version of this report scored each run on the 3 fixed courses only. It
concluded that at matched reward "every factor combination is equally good on tilted
blocks". Its other claims were that combination rankings did not replicate between
800 and 850, and that at 480 M the forward model kept +59 ± 24 at 30° *even at equal
untilted return*.

With 256 courses:
- The **forward-model null at equal skill holds**, now with a CI of about ±12 instead of
  ±28.
- The **480 M "+59 at equal 0°" was covariate noise**, as the old report suspected. With
  a reliable untilted score it is −5 [−24, +15] at 30°.
- **The "everything is equal" null was a power failure.** The 3-course matched scores
  correlated only ≈ 0.4 with the precise ones. The servo cost (−20 and −16 then, with CIs
  touching zero) is real and larger. The sensor and efference effects were invisible
  before (sensor −10 and −5 then).

The 3-course figures are kept for reference but are superseded for run-level
comparisons:
- [`overview.png`](figures/overview.png), [`effects_by_tilt.png`](figures/effects_by_tilt.png),
  [`matched_pairs.png`](figures/matched_pairs.png) and
  [`tilted_vs_untilted_30.png`](figures/tilted_vs_untilted_30.png) (480 M, `plot.py`);
- [`reward_matched_cells_800.png`](figures/reward_matched_cells_800.png),
  [`reward_matched_ranking.png`](figures/reward_matched_ranking.png) and
  [`reward_matched_vs_budget.png`](figures/reward_matched_vs_budget.png) (matched,
  `plot_matched.py`).

Their 480 M group-level effects agree with the 256-course ones within CI.

## Tentative conclusion

- **The forward model does not generalize better.** It gives a better tilted-block
  policy at a fixed budget because it reaches a given flat-block skill sooner. FM
  combinations reached reward 800 at a median of 170–390 M, the others at 240–1090 M.
  Once flat-block skill is equal, its effect on tilted blocks is zero to within about
  ±15.
- **Servo actuators generalize worse.** They help a little on flat blocks at 480 M. But at
  equal flat-block skill they cost about 25 on the 5–30° mean and 50–55 at 30°, and the
  cost grows with tilt. This is consistent across three readouts: 480 M at equal 0°,
  reward 800 and reward 850. A plausible reading is that position-servo actuation
  commits the leg to a target angle that a tilted landing makes wrong. That is a
  hypothesis; the recordings could test it.
- **Block sensor and efference copy generalize slightly better**: +12 to +18 on the 5–30°
  mean and +20 to +40 at 30°. For the sensor this cannot be from sensing the tilt, which
  it never reports. It may be from the gait that the sensor allows (planned foot
  placement), but that is untested.
- **Tilted-block performance mostly tracks flat-block skill.** Between-run SD on the
  5–30° mean is 84 at 480 M but 20–23 at matched reward. Runs matched at 850 score about
  40 more on the 5–30° mean than runs matched at 800. The factor effects at equal skill
  are real but are a modest correction on top of that.
- **Caveats:**
  - Matched cells have 1–7 runs, and the slow cells are represented by their fastest
    seeds.
  - Only two matched levels are tested.
  - The privileged critic is tested only at 480 M.
  - The delay result rests on 6 off-baseline runs.

## Follow-ups

- **Mechanism of the servo cost.** Do servo runs fall on downhill or on uphill landings?
  The `activations_dmc` recordings hold `foot_ground_tilt`, foot positions and joint
  torques per step. `eval_dmc` could also record the tilt sign under the falling foot
  cheaply.
- **Delay**, with a proper sweep: the delay cohorts have no forward-model or servo arm
  and only 1–3 runs per delay. 3–4 seeds at delays 0/2/5 in two cells would settle it.
- **Higher matched levels** (875–900), to see whether the sensor/efference/servo effects
  grow near the ceiling.
- **Other unseen terrain** (higher blocks, larger gaps) with the same `eval_dmc` machinery
  (`--set height=…`), to check whether "servo generalizes worse" is specific to tilt.

---

*Reproduce:*
```bash
# 256-course scores (primary)
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract_dmc.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/stats_dmc.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot_dmc.py
# 3-course fixed-course recordings (secondary; stats_dmc and plot_dmc read their data.csv)
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/stats.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract_matched.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/stats_matched.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot_matched.py
# video (renders from local activations_dmc recordings; no GPU physics)
MUJOCO_GL=egl ../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/make_video.py
# cluster (eval_dmc)
sbatch analysis/dm_control_suite/walker-terrain-tilt-generalization/run_eval_dmc.sh \
    analysis/dm_control_suite/walker-terrain-tilt-generalization/eval_list_480M.tsv
sbatch analysis/dm_control_suite/walker-terrain-tilt-generalization/run_eval_dmc.sh \
    analysis/dm_control_suite/walker-terrain-matched-reward/eval_list_800.tsv   # and _850
```
