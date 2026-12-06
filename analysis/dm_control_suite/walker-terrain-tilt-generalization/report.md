# Which factors help walker-terrain policies generalize to tilted blocks?

## Question

A colleague suggested that the explicit forward model might generalize better. This
analysis tests that, and more broadly asks **which of the five
[`walker-terrain-factors`](../walker-terrain-factors/) additions keep helping on
terrain the policies never trained on.** The additions are forward model, block sensor,
privileged critic, efference copy and servo actuators.

The new terrain is the **tilted-block courses**: the three fixed training-distribution
courses `h0.3_irr1_s{0,1,2}`, with every block's top rotated by exactly ±θ,
θ ∈ {5, 10, …, 30}°. Training blocks are always flat-topped.

The analysis has two parts, and they answer different questions:
- **At a fixed budget (480 M steps)**, which additions give a better policy on tilted
  blocks? (§ Fixed budget.)
- **At equal skill on flat-topped blocks**, does any combination generalize better? Each
  run is read at the checkpoint where its training reward first reached 800 or 850.
  (§ [Matched training reward](#matched-training-reward-equally-good-on-flat-topped-blocks).)

**Short answer:** at 480 M the forward model and block sensor help on tilted blocks by
about as much as they help on flat ones. But once runs are equally good on flat-topped
blocks, **every factor combination is equally good on tilted blocks**, to within about
±30 return. The fixed-budget advantages are advantages in how far training has got, not
in generalization.

## Dataset & comparability

- **Runs (fixed budget):** the 84 runs of the factor grid that reached the 480 215 040
  checkpoint. The selection is `walker-terrain-factors`' `CONDITIONS` restricted to
  `summary._step` ≥ that step, frozen in `runs.csv`. All 84 are read at that checkpoint,
  including runs trained to 2 G or 4 G.
  - The grid has 24 cells with 1–8 runs each and 7 seed pairs shared across cells.
  - The forward model always has a privileged critic. The 13 "privileged critic off"
    runs are all DelayedMLP.
- **Artifacts:** `activations_dmc` at all seven levels, 84/84 each. Each recording is 3
  deterministic 1000-step episodes, one per course, on the bare eval env (unscaled
  reward, no termination).
  - Episode *i* is the same course at every θ, so runs and tilt levels are all scored on
    the same ground.
  - Only the per-step state datasets are read, not the activations.
- **Readouts** (definitions in `extract.py`):
  - **return:** the unscaled episode sum, 0–1000;
  - **distance:** metres walked in 25 s;
  - `down_frac` (secondary): time with the torso < 0.6 m above the ground. Torso height
    has no clean "fallen" mode, so this is a threshold.
- **Unit of analysis:** the run, i.e. the mean of its 3 episodes.
  - Effects come from main-effects OLS with all five factors plus seed-pair fixed
    effects, fit separately at each tilt (`stats.py` → `effects.csv`).
  - Adjusted means are g-computed: the average prediction with the factor set off or on
    for every run.
  - Interaction terms (eff×fm, servo×fm, servo×sensor, eff×servo) were each within one SE
    at 0° and 30°, so the additive model is kept.
- **Programmatic comparability** (`comparability.txt`): every non-factor invariant is
  single-valued (PPO, network sizes, terrain, `impl`, nnx-ppo and playground commits).
  `extract.py` reuses the factor grid's `check_invariants` and its list of
  training-path-equivalent commits, and stops on anything new.
- **Recording provenance** (`provenance.txt`):
  - All 588 recordings use mujoco 4.0.0, warp 1.19.0, jax 0.12.0.1, nnx-ppo `21d66431`,
    `impl = warp`.
  - Each run's seven recordings come from identical weights: `source_sha256` is checked
    in `extract.py`.
  - Recorder commits: 0° at `339ddee` (62) and `2600ff1` (22); 10/20/30° at `2600ff1`;
    5/15/25° at `2389006`. The recorder code is the same in `2600ff1` and `2389006`
    (only analysis files differ), and untilted courses are bit-identical between
    `339ddee` and `2600ff1` (verified when tilt was added).
  - `vnl_experiments.dirty` is True for almost all recordings.
- **Manual comparability:** inherited from `walker-terrain-factors`: the same selection,
  invariants and commit list.
- **Caveats:**
  - **GPU alternates with tilt level.** 10/20/30° ran on A100, 5/15/25° on H200, and 0°
    on both (62 H200, 22 A100). Warp contact dynamics are chaotic, so a different GPU
    gives a different but equally valid episode. This should add noise rather than bias,
    and the median return falls smoothly with tilt (823, 804, 780, 737, 655, 582, 516),
    with no odd/even step. Some per-factor estimates do zig-zag between neighbouring
    levels, though (privileged critic +156, +113, +143 at 5/10/15°). That is within
    their CIs but is one reason to read the pooled 5–30° numbers below rather than single
    levels.
  - **Noisy run scores at high tilt.** Across runs, the three courses correlate
    0.42–0.63 at 0° but only 0.05–0.32 at 30°. A 3-episode mean therefore has
    reliability ≈ 0.75 at 0° and ≈ 0.44 at 30° (Spearman–Brown).
    - Group-level effects, which average over 13–71 runs, are fine.
    - Single-run rankings at 30° are not.
  - **Single budget.** Every run is read at 480 M. Configurations that learn slower are
    less converged, so "factor helps generalization" is partly "factor helps learning".
    The matched-reward section addresses this directly.
  - **Privileged-critic estimates** compare 13 MLP runs against 71 runs, 33 of them
    FM. Its adjusted "off" mean extrapolates to FM-without-privileged-critic, a cell that
    cannot exist.
  - **The block sensor never sees the tilt.** It reports what it would on the untilted
    twin course: correct block positions and centre heights. A sensor run's advantage
    under tilt is therefore not from sensing the tilt.

## Fixed budget (480 M steps)

All reward axes are absolute episode return. Effects are drawn as two dots (factor
off, factor on) on that axis, never as a difference, because a 60-point gap at 500 is a
different amount of competence than one at 800.

![Overview](figures/overview.png)

Every run loses competence with tilt; return and distance fall together. The median
loses ~40 points of return by 10°, ~170 by 20° and ~300 by 30°. The FM median stays above
the MLP median at every level.

![Adjusted means off vs on per factor and tilt](figures/effects_by_tilt.png)

Each panel shows one factor's adjusted mean with the factor off (open) and on (filled),
with 95 % CI, at each tilt.
- Forward model, block sensor and privileged critic keep a clear gap down to 30°.
- Efference copy keeps its gap to about 20–25° and loses it at 30°.
- Servo loses its gap from 15° on.

The distance row (lower) shows the same pattern in metres, which is closer to linear in
competence.

![Matched pairs](figures/matched_pairs.png)

The same question without a model: pairs of runs with the same seed and identical other
factors, differing only in the named one. Blue lines are pairs where the "on" run scored
higher. In 30° pairs, the forward-model and sensor panels stay mostly blue; efference
and servo turn mixed.

![Tilted vs untilted per run](figures/tilted_vs_untilted_30.png)

Each run's untilted return (x) against its 30° return (y). Lines are the adjusted fit of
`stats.py`'s robustness model (30° return on 0° return and its square, plus factors and
seed fixed effects), drawn for factor off and on. A vertical gap between the lines
means runs with the *same* 0° score do better at 30° with the factor. That gap is there
for forward model and sensor; the matched-reward section shows it does not survive a
better measure of flat-block skill.

### Results

Adjusted mean return, factor off → on [95 % CI of the difference]. All seven levels are
in `effects.csv`.

| factor | 0° | 15° | 30° |
|---|---|---|---|
| forward model | 747 → 823 [+31, +120] | 672 → 770 [+65, +133] | 486 → 543 [+15, +99] |
| block sensor | 743 → 815 [+31, +114] | 687 → 736 [+17, +80] | 479 → 541 [+23, +102] |
| privileged critic | 675 → 796 [+57, +184] | 590 → 732 [+95, +191] | 451 → 519 [+8, +128] |
| efference copy | 735 → 808 [+32, +115] | 678 → 735 [+26, +89] | 505 → 511 [−33, +46] |
| servo | 758 → 804 [+4, +87] | 710 → 711 [−30, +33] | 514 → 500 [−53, +25] |

Distance walked in 25 s, off → on (m): forward model 29.5 → 32.2 at 0° and 16.0 → 18.5 at
30°; sensor 28.8 → 32.5 and 15.8 → 18.2; efference 28.7 → 31.9 and 16.9 → 17.0; servo
29.1 → 32.6 and 17.0 → 16.9.

**At equal 0° fixed-course return** (`robustness.csv`), the extra 30° return with the
factor: forward model +59 ± 24, sensor +66 ± 23, privileged critic +36 ± 31, efference
−2 ± 21, servo −10 ± 21. The forward model is between +46 and +85 at every level from 5°
to 30°.

**Matched-pair wins at 30°** (and at 0°): forward model 23/28 (21/28), sensor 20/30
(28/30), privileged critic 9/12 (7/12), efference 15/25 (21/25), servo 15/34 (20/34).

## Matched training reward: equally good on flat-topped blocks

**Question:** how does each combination of factors do on tilted blocks when it is trained
to be equally good on flat-topped blocks?

**Data** (`extract_matched.py` → `matched/`):
- **Runs:** the `factors` cohort of
  [`walker-terrain-matched-reward`](../walker-terrain-matched-reward/). These are the 77
  runs in the 16 privileged-critic cells of the factor grid (delay 5, actor 4×256),
  frozen in `matched/runs.csv` from that folder's selection. All have the privileged
  critic, so the factors here are forward model, sensor, efference and servo.
- **Checkpoint:** each run is read at the first checkpoint at or after its training eval
  reward (256 episodes on random training terrain) first reached **800** (50 runs) or
  **850** (36 runs). These checkpoints are recomputed from the `history` artifacts with
  that folder's code and checked against its committed `data.csv`.
- **Recordings:** `activations_dmc` on the same seven course sets at each run's own
  checkpoint; complete (`matched/coverage.txt`). 580 of the 602 recordings ran on H200.
  The 22 on A100 are the 480 M recordings above, reused where a run's matched checkpoint
  is its 480 M one (`matched/provenance.txt`).
- **Is the match real?** On our three fixed untilted courses, the factor effects at
  matched reward are all within ±40 of zero (table below), against +48 to +78 at 480 M.
  The training-reward match therefore carries over to the fixed courses.
- **Summary score:** besides each level, runs are summarised by their **mean return over
  5–30°** (18 episodes). Per-cell n is 1–7, and a single tilt level is too noisy to rank
  on.

**Selection caveats.**
- At a matched level, slow cells are represented by the runs that got there:
  - `fm` (forward model, no sensor/efference/servo): none of its 2 runs reached 800;
  - `(none)`, `sensor`, `servo` and `eff+servo` are each represented by 1 run (of 3–6),
    typically the luckiest seed or a 2–4 G run.
- The matched checkpoints differ by up to 6× in training steps (median 170 M for
  eff+fm+servo+sensor, 1090 M for `(none)`). Within a level, training steps do not
  predict tilted return (r = 0.16 at 800, −0.01 at 850).

![Every combination across the tilt sweep, at matched reward 800](figures/reward_matched_cells_800.png)

Each panel is one combination, laid out so that neighbours differ by one factor. Rows
add efference and forward model; columns add servo and sensor. The bold line is the
combination's mean and the dashed gray line is the mean of all 50 runs, the same in every
panel. **Every combination tracks the common curve.** The largest deviations are in
single-run combinations (`(none)` and `eff+servo` below it, `servo` above it). The four-factor
combination `eff+fm+servo+sensor` sits slightly below the common curve at most levels,
at the lowest 0° return of any combination (727; table below).

![Ranking of combinations at matched reward](figures/reward_matched_ranking.png)

The same data compressed to two numbers per combination: untilted (0°, open) and mean
over 5–30° (filled), with each run's tilted mean as a small dot. Both levels are sorted
by the 800 ranking.
- **At 800**, combination means span 607–714 tilted. A one-way ANOVA across combinations
  gives p = 0.11.
- **At 850** they span 682–739, with p = 0.87.
- **The ranking does not replicate between levels.** `servo` and `sensor` are the top
  two at 800 but fourth and last at 850. `eff+fm` is sixth at 800 and top at 850.
- Run reliability of the pooled tilted score (split-half over odd/even levels) is 0.58
  at 800 and ≈ 0 at 850. At equal flat-block skill, runs barely differ on tilted blocks
  beyond episode noise.

![Factor effects: fixed budget vs matched reward](figures/reward_matched_vs_budget.png)

The factor view, privileged-critic runs only so that all three bases have the same 16
cells. Each factor is shown off (open) vs on (filled), as adjusted means with seed fixed
effects and 95 % CI. Rows show the untilted score and the 5–30° mean at three readouts:
the 480 M budget, and matched reward 800 and 850. At 480 M, forward model and sensor
lift the tilted mean by about 70. At matched reward both pairs of dots coincide.

### Results

Adjusted mean return, factor off → on [95 % CI of the difference] (`matched/effects.csv`):

| factor | 480 M, 0° | 480 M, 5–30° | reward 800, 0° | reward 800, 5–30° | reward 850, 0° | reward 850, 5–30° |
|---|---|---|---|---|---|---|
| forward model | 771 → 843 [+37, +107] | 645 → 721 [+56, +95] | 808 → 795 [−50, +24] | 658 → 659 [−27, +28] | 821 → 842 [−29, +73] | 701 → 707 [−19, +31] |
| block sensor | 768 → 846 [+42, +114] | 649 → 716 [+48, +87] | 812 → 791 [−61, +17] | 664 → 654 [−38, +20] | 856 → 819 [−92, +20] | 707 → 702 [−33, +23] |
| efference copy | 775 → 823 [+13, +83] | 658 → 694 [+17, +56] | 792 → 804 [−28, +51] | 655 → 660 [−24, +34] | 857 → 822 [−88, +18] | 707 → 703 [−30, +22] |
| servo | 781 → 837 [+21, +92] | 676 → 686 [−9, +30] | 801 → 799 [−36, +32] | 669 → 649 [−45, +5] | 847 → 822 [−73, +23] | 713 → 697 [−40, +8] |

Run counts off/on are in the figure titles; the residual dof are 60, 39 and 26. In
distance walked (5–30° mean), the forward model goes 24.1 → 27.3 m at 480 M and
24.7 → 24.3 m at reward 800. Sensor goes 24.0 → 27.5 and 24.6 → 24.3. No factor's CI at
matched reward excludes zero in either metric.

### Why the two parts disagree

At 480 M, "forward model helps at 30° even at equal 0° return" (+59 ± 24) looked like a
generalization effect. At matched training reward it is +0 (CI −27 to +28 on the 5–30°
mean). The likeliest reconciliation is that **the 0° fixed-course score was a poor
measure of flat-block skill**, for two reasons:
- **Noise.** It is 3 episodes with reliability ≈ 0.75. Conditioning on a noisy covariate
  under-adjusts, so part of the factor's in-distribution advantage leaks into the
  "beyond 0°" coefficient.
- **Ceiling.** Many 480 M FM and sensor runs are at 850–950 on flat blocks, where return
  saturates. Two runs at the same 0° score can then differ in how far they are along in
  training, and tilted blocks reveal it.

The training eval used for matching (256 episodes) has neither problem. The matched
comparison has its own weakness: it compares runs read at very different training steps,
and slow cells only through their fastest seeds. But neither weakness predicts a null
effect in all four factors at both levels.

## Tentative conclusion

- **No factor combination generalizes better to tilted blocks than any other at equal
  skill on flat-topped blocks.** At matched training reward (800 or 850), the 15
  reachable combinations follow the same degradation curve. Their tilted means are
  within noise of each other, and their ranking does not replicate between the two
  levels. Every factor's effect on the 5–30° mean is within ±45 of zero (95 % CI), and
  most are within ±30.
- **So the colleague's hypothesis is not supported in its strong form.** The forward
  model gives a better tilted-block policy *at a given training budget*: +76 on the
  5–30° mean at 480 M, a gain as large as its untilted one. That is because it gets to a
  given flat-block skill sooner: the forward-model combinations reached 800 at a median
  of 170–390 M, the others at 240–1090 M. It is not because its policy, once trained,
  transfers better.
- The **block sensor** is in the same position. It is a large learning-speed advantage
  that carries over to tilted blocks in proportion and adds nothing beyond that.
- **Efference copy and servo** help in-distribution at 480 M but already add little on
  tilted blocks at that budget. Servo's gap is gone from 15° (and reversed at 25°,
  [−86, −4]); efference's is gone by 30°. At
  matched reward they are null too. Servo's point estimate is slightly negative on
  tilted blocks at both levels (−20 and −16 on the 5–30° mean, CIs touching zero).
- **Tilted-block performance tracks flat-block skill.** The runs matched at 850 average
  about 45 more on the 5–30° mean than those matched at 800, whatever their combination.
- **Caveats:** cells have 1–7 runs at matched reward, a CI of ±30 does not rule out
  small effects, and only levels 800 and 850 are tested. The privileged critic cannot be
  assessed here, since it is on in every matched cell.

## Follow-ups

- The **efference/servo transition** is now visible at 5° resolution in
  `effects_by_tilt.png`: servo's benefit is gone from 15°, efference's fades over 25–30°.
- **Higher matched levels** (875 or 900) would test whether a generalization difference
  appears near the ceiling. Few slow cells reach them, so this needs longer runs of
  `(none)`, `sensor`, `servo` and `fm`.
- **More episodes per tilted course** would make single-run comparisons possible. Twelve
  episodes would give reliability ≈ 0.75 at 30°, at about four times the artifact size.
  A returns-only rollout would be cheaper.
- **Mechanism**, now with a sharper question: do all combinations fail on tilted
  landings in the same way? The recordings hold `foot_ground_tilt`, foot positions and
  activations.
- **GPU check:** re-record a few runs at one tilt level on both A100 and H200 to bound
  the GPU effect.

---

*Reproduce:*
```bash
# fixed budget
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/stats.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot.py
# matched training reward
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/extract_matched.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/stats_matched.py
../.venv/bin/python analysis/dm_control_suite/walker-terrain-tilt-generalization/plot_matched.py
```
