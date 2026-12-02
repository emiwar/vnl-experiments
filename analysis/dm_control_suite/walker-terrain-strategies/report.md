# What strategies do the walker-terrain-factors networks learn?

## Question

The five factors of [`walker-terrain-factors`](../walker-terrain-factors/) (efference
copy, explicit forward model, block sensor, privileged critic, servo actuators) each raise
eval reward. The rise is smooth, with no step changes. Do the conditions nonetheless
differ *qualitatively*? Specifically:

1. Behaviourally, are the gaits different?
2. Are there interpretable differences in the learned weights?
3. Do networks without a forward model learn an implicit one?
4. Can the factors be inferred from weights alone, especially for two same-architecture
   runs with similar reward?
5. What else can be said about each network's strategy?

This is an exploratory analysis. Each answer below is a description of 62 runs, not a
tested hypothesis.

## Dataset & comparability

- **Runs:** the 62 `complete` runs of
  [`walker-terrain-factors/data.csv`](../walker-terrain-factors/data.csv). Selection,
  factor definitions, invariants and comparability are all documented there. Settings:
  `WalkerWalkTerrain`, 0.3 m irregular blocks, delay 5 (125 ms), 24 cells. All runs are
  read at the **480 215 040 checkpoint**, including the five 2 G runs.
- **Artifacts:** `weights:w-s0480215040-70e4fc12` and three `activations_dmc` recordings
  per run at the same step: `flat`, `h0.3_irr1`, `stairs_h0.3`. Each recording is
  3 deterministic 1000-step episodes on fixed courses, so every run walks the same
  ground. Coverage is 62/62 for both. The eight runs that never reached 480 M have
  neither artifact and are excluded, exactly as in `walker-terrain-factors`.
- **Pipeline exception:** As agreed for this exploratory question, there is no
  `extract.py`, `runs.csv` or `comparability.txt` here. The scripts `gait.py`,
  `gait_cycle.py`, `attribution.py`, `probe.py` and `weights.py` play the extract role:
  they read the store and write the CSVs. `plot.py` reads only those CSVs.
- **Checks** (`check_forward.py`, written to `checks.txt`):
  - The numpy forward pass in `common.py` reproduces every recorded actor-pathway layer
    of all 10 architecture layouts to float16 precision (≤ 0.9 % relative). The
    efference queue rebuilt from recorded actions (newest first) is therefore correct,
    as is the delay.
  - Each run's initial weights are rebuilt with `build_network(..., nnx.Rngs(seed))`,
    as `train.py` does. Trained hidden layers have cosine 0.86–0.89 with their own
    rebuilt init and about 0 with another seed's init.
  - Actor layers 1–4 start bit-identical across all 393 same-seed pairs, FM decoder
    included. Hidden units are therefore aligned within a seed. This is the
    [seed-shared-init](../ball-in-cup-first-look/) effect, used here as a tool.
- **Caveats:**
  - 24 unbalanced cells, seven with a single run.
  - Five init seeds shared across conditions, so seed, not run, is the unit of
    replication.
  - The design is nested: a forward model always has a privileged critic, and a delayed
    critic exists only in MLP+efference runs.
  - Every regression below is a main-effects OLS over runs, with seed not modelled.
    Treat its t-values as effect-size rankings, not p-values.
  - Behaviour comes from 9 episodes per run.
  - Reward is the unscaled eval reward. `reward_480M` is the 430–480 M WandB eval mean
    (`walker-terrain-factors`). `return` in `gait.csv` is the recordings' own per-episode
    return.

## Summary

| question | answer |
|---|---|
| Different gaits? | **Servo vs torque, yes.** Other factors shift particular gait features but leave the overall stride no more different than two seeds of one condition. |
| Interpretable weight differences? | **Yes, mostly in the first layer and the output head.** The forward model's predictor weights past actions the way the actuator physics requires. |
| Implicit forward model? | **No.** No DelayedMLP layer decodes the current state better than the same layer at initialisation, or better than a random nonlinear expansion of its input. The explicit FM does. |
| Factors from weights? | **Servo: always (6/6 same-seed, matched-reward pairs).** The others only within a network type, and much of their pooled signal is reward. |
| Population activity (PCA)? | **One low-dimensional limit cycle in every network**, as cyclic as the gait is regular. On identical states, representations group by actuator (learned) and by input architecture (already at init), not by sensor or critic (§6). |
| Strategy? | Blind nets step high everywhere; sensor nets scale step height to the block ahead. Efference nets are high-gain and jerky. FM nets are smoother and more regular. Servo nets give up velocity feedback for the block sensor. |

## 1. Behaviour: are the gaits different?

All 62 walkers use the same basic gait: a high-knee, alternating bound at 1.3–1.9 m/s on
flat ground. Mean swing-foot peak is 0.4–0.8 m. On the flat course both feet are off
the ground 17–43 % of the time. Left/right phase is ≈ 0.5 in every run.

![Stride-averaged kinematics, servo vs torque and sensor vs blind](figures/gait_signatures.png)

Stride-averaged kinematics on the flat course, one thin line per run. **Top row:** torque
nets (orange) drive the hip and ankle into their joint limits every stride (dotted
lines), using the joint stops as end-points. Servo nets (teal) stay inside the range,
take a smaller hip arc, and leave the ankle almost still. **Bottom row:** blind nets lift
the swing foot higher on ground that has no blocks.

![Gait features that separate conditions](figures/gait_features.png)

One dot per run.

- **Servo** is the one qualitative split in gait:
  - Hip range of motion 1.69 ± 0.17 vs 2.40 ± 0.08 rad, with no overlap.
  - Higher stepping frequency, 1.31 vs 1.06 Hz.
  - This holds with and without every other factor.
- **Block sensor:**
  - On flat ground the swing peak is 0.55 vs 0.67 m with the sensor. Blind nets step
    high "just in case".
  - On irregular terrain, sensor nets scale step height to the block ahead: the slope
    of swing peak against block height is +0.28 ± 0.26 m/m vs +0.03 ± 0.27 blind. This
    counts only swings that start before either foot has reached that block, so blind
    runs are the null.
  - **Video (cherry-picked to exaggerate the effect):**
    `eval_videos/collage_2x2_foot_lift_sensor.mp4`, still in
    [`figures/foot_lift_contact_sheet.png`](figures/foot_lift_contact_sheet.png), built
    by `make_video.py`.
    - Same-seed pair `i5dr3ysp` (`eff+priv`, blind) vs `d7ytv3fx` (`eff+sensor+priv`).
    - Columns: course `h0.3_irr1_s2` | flat ground. Each tile shows the first 16 s.
    - Rendered from the very recordings the numbers come from.
    - The shown flat episodes (0.78 vs 0.43 m) lie beyond the ends of the
      conditions' run-mean ranges: 0.55–0.76 m blind, 0.45–0.67 m with sensor.
    - On the block course the condition means barely differ (0.72 vs 0.70 m), so
      those tiles (0.81 vs 0.59 m) exaggerate more than the flat ones.
    - Numbers in `video_audit.txt`.
- **Forward model:**
  - More regular left/right alternation: R = 0.93 ± 0.06 vs 0.74 ± 0.14.
  - Less torso pitching: 0.26 vs 0.40 rad.
  - On terrain, FM nets are stuck less often: 5–7 % of 1 s windows vs 13–18 %.
- **Efference copy:** about twice the action power above 4 Hz (0.115 vs 0.060), i.e.
  jerkier actions (§3).
- **One cell walks instead of bounding:** all three `eff+fm+sensor+priv` runs have
  8–11 % flight and 46 % duty on the flat course. Every other run has 17–43 % flight.
  Flight fraction is uncorrelated with speed (r = 0.00), so this is a gait choice, not
  a slower pace. It is the best torque cell.

![Main effects on gait features](figures/gait_effects.png)

Main effect of each factor on each standardised feature. Duty, flight and stride are
blanked on the terrain panel: a foot resting on a block edge with its origin past the
edge reads as airborne there.

![Whole-stride gait distances](figures/gait_distance.png)

**Beyond these features, the stride is idiosyncratic.**

- Two seeds of the same condition differ by a median 0.47 (RMS over stride-averaged
  angles and foot heights).
- Pairs differing in one factor differ by 0.47; pairs differing in all five by 0.59.
- Exact replicates (same condition and seeds, GPU nondeterminism only) differ by 0.24.
  Sharing the seed helps only when nothing else differs: with one factor changed,
  same-seed pairs are as far apart as different-seed pairs (0.475 vs 0.474).

So each factor moves a few specific features while the rest of the gait is set by the
particular training run. That fits the smooth reward picture: no factor switches the
walker onto a different strategy, except servo, which changes the actuator itself.

## 2. What the policy listens to

`attribution.py` takes the Jacobian of the action mean with respect to everything the
actor pathway is given, at the states it visits. For FM runs the Jacobian runs through
predictor and decoder. The Jacobian is the full 6 × D matrix ∂μ_j/∂x_i of the
pre-tanh action mean μ. Input i's attribution is mean over states and over the six
action dims j of |∂μ_j/∂x_i|, times std(x_i) over the visited states. The absolute
value is taken per element before averaging, so opposite-signed effects on different
joints do not cancel. The figure shows each input group's share of the total.

![Input attribution by condition](figures/attribution.png)

- **Efference copy, when present, takes 18–26 %** of the action's sensitivity, mostly
  at the expense of orientation inputs.
- **Servo nets use half as much velocity feedback** (share −0.06, t = −9) and **twice as
  much block sensor** (0.107 vs 0.057 of the total among sensor runs). This fits the
  physics: a position servo supplies its own stiffness and damping, so velocity feedback
  is less needed, and the gain can go to terrain.
- **Total gain** (sum of |∂a/∂x| × std): efference nets 6.1 vs 4.0 for MLP torque nets;
  FM+efference torque 8.2. Servo totals (2.7–4.5) are in different action units and are
  not comparable with torque totals.

![Efference lag profile](figures/attribution_lags.png)

**How each network uses its past actions depends on network type and actuator.** Lag k
is the action emitted k steps ago; lag 5 is the action at the delayed observation's own
time step.

- **FM + torque:** sensitivity rises toward lag 5. A state predictor under torque
  control should do this: an old torque has been integrating into position and velocity
  for longest.
- **FM + servo:** lag 1 dominates (36 %). Also correct physically: under position
  control the joint tracks the most recent target, so that target is the best predictor
  of the current posture.
- **MLP + efference (either actuator):** sensitivity falls with lag. This profile does
  not change with the actuator, as a forward model's would.

The weights strand finds the same thing directly in the predictor's first-layer row
norms (§5): most recent action 1.29 × init with servo vs 0.76 × with torque; oldest
action 0.93 × with torque.

## 3. Is the efference copy an internal oscillator?

With an efference copy the policy is a recurrent system on its own actions. Holding the
sensory input fixed, `attribution.py` linearises the action → queue → action loop at
each visited state and computes its spectral radius ρ.

![Efference loop](figures/efference_loop.png)

- **The loop is stable but lightly damped:**

  | network | median ρ | states with ρ ≥ 1 |
  |---|---|---|
  | MLP torque | 0.83–0.90 | — |
  | FM torque | 0.91–1.00 | 19–51 % |
  | servo, either network | 0.72–0.84 | — |

- **Its dominant mode is at 5–6 Hz, not the ~1 Hz gait rhythm.** So it is not a gait
  central pattern generator.
- **It matches the extra action power** that efference nets show at 4–7 Hz:
  0.079 vs 0.039–0.044 of action power for torque nets.
- **Across runs within one actuator type, ρ barely predicts that power** (r = 0.19
  torque, −0.14 servo). "The loop rings and that is the jerk" is consistent with the
  group data but not shown run by run.

## 4. Implicit forward model

`probe.py` (notes in `probe_notes.md`) ridge-decodes the current proprioception (24
dims) from each actor-pathway layer, with 3-fold cross-validation by held-out episode. The
data pool all three course sets (flat, irregular 0.3 m blocks, 0.3 m stairs; 3 episodes
each). Fold j holds out episode j of every course, one decoder is fit per run and layer,
and the figures and table score the concatenated held-out predictions. Per-course scores
use the same predictions and are summarised under *Contacts* below. It
scores **delta**: prediction error relative to the variance of obs_t − obs_{t−5}, the
part the delayed input does not already contain. There are three references:

- **linear readout of the input:** delayed obs plus efference queue, as in the
  [rodent analysis](../../rodent/implicit-forward-model/report.md);
- **the same layers with the run's rebuilt init weights:** an untrained-network control,
  new here;
- **a random-features ridge on the input:** the standardised input is passed through
  one fixed, untrained random layer, swish(z·W + b) with 2048 units,
  W ~ N(0, 1.5²/D) and b ~ N(0, 1). A ridge readout is then fit on those features. This
  shows what a generic nonlinear expansion of the input gives. It is a rough ceiling
  from a single draw, not a bound.

![Probe layer profiles, delta](figures/probe_layers_delta.png)

![Probe gain over linear input](figures/probe_summary_delta.png)

| family (n) | linear input | random features | best actor layer, trained | same, init | FM `pred_out` |
|---|---|---|---|---|---|
| MLP, no efference (17) | 0.61 | 0.76 | 0.75 | 0.72 | – |
| MLP + efference (21) | 0.69 | 0.79 | 0.77 | 0.76 | – |
| FM, no efference (7) | 0.70 | 0.82 | 0.91 | 0.69 | 0.90 |
| FM + efference (17) | 0.76 | 0.84 | 0.91 | 0.71 | 0.91 |

Held-out delta R² across the 24 proprio dims, family means.

- **DelayedMLP: no implicit forward model.**
  - Every MLP layer beats the linear-input baseline by 0.08–0.14. That margin alone
    would look like a forward model.
  - But the *untrained* network beats it almost as much: trained minus init is only
    +0.01 to +0.03 per run.
  - No layer exceeds the random-features ceiling.
  - The apparent gain is a generic nonlinear re-expansion of the input, not a learned
    state estimate. This confirms the rodent conclusion with a stronger control.
- **Efference copy carries state information but builds no model.** It raises the
  *linear* baseline (0.61 → 0.69): recent actions are informative about the current
  state. Yet trained-minus-init is smaller with efference (+0.012) than without
  (+0.029).
- **The explicit FM does build one.** `pred_out` reaches 0.90–0.91, well above both the
  random-features ceiling and init. The decoder's first layer keeps it, and it fades
  toward the output (0.83–0.88 at `act3`). Without an efference copy the FM is almost as
  good, so most of its gain is a better nonlinear extrapolation of the delayed state,
  not action integration.
- **Contacts:**
  - Every family decodes less well on the block courses than on flat ground, the MLPs
    much more so (−0.10 to −0.16, against −0.04 to −0.08 for FM).
  - Frames within 0.5 m of a block are barely worse than other frames (FM 0.88–0.89 vs
    0.90–0.91), so the loss is not concentrated at the block edge.
  - Servo dynamics are easier to predict linearly: the delta baseline is about 0.74 vs
    0.66 for torque.

Caveats: this is linear decodability only, and the init control reuses the trained
run's observation normaliser and was not run in closed loop.

## 5. Weights: interpretable differences and inferring the factors

`weights.py` (notes in `weights_notes.md`) works on ΔW = W − W₀, using the rebuilt
initialisations.

![Relative weight change by layer](figures/weights_relchange.png)

![First-layer input reliance](figures/weights_input_reliance.png)

**Interpretable differences:**

- **How far each part moved:**
  - The FM predictor, trained by its own prediction loss, moves 0.9–1.4 × its init
    norm.
  - The policy layers move only 0.2–0.64 ×.
  - The critic moves most: 1.2 × at layer 1, rising to 9–16 × at its output.
- **The MLP actor barely re-weights its efference inputs** (1.01–1.09 × init, highest
  for the most recent action).
- **The FM predictor re-weights strongly:**
  - Observation rows grow to 1.2–1.5 ×.
  - Most efference rows shrink below init, in the actuator-dependent pattern of §2.
  - With servo it also uses velocities less.
- **Block-sensor rows stay at about 1.0 × init everywhere**, although the Jacobian shows
  5–14 % of the action's sensitivity coming from the sensor. Its use is spread through
  the network, not visible in first-layer weight size.
- **Servo** moves the hidden actor layers less and the output head more, with the
  head's change more concentrated in one direction. Learned exploration noise (the
  head's std biases) does not differ between conditions.

![Same-seed weight-update agreement](figures/weights_similarity_by_factor.png)

**How differently same-seed runs solve the task.** Cosine of the actor's ΔW within a
seed (hidden units are aligned there):

| pair differs in | median cosine |
|---|---|
| nothing (exact replicates; GPU nondeterminism only) | 0.59 |
| privileged critic only | 0.35 |
| block sensor only | 0.33 |
| efference only | 0.26 |
| servo only | 0.17 |
| forward model only | 0.15 |
| two or more factors | 0.14 |

The forward model and servo change *how* the policy is solved the most. The privileged
critic changes it least. Even nondeterminism alone takes identical runs only to 0.6.

![Factor classification from weights](figures/weights_classify.png)

**Inferring the factors.** Logistic regression on permutation-invariant features of the
layers whose shapes are identical in all 62 runs, so nothing is given away by shape.
Leave-one-seed-out cross-validation, 300-permutation null.

| factor | all runs | all runs, reward regressed out | within MLP or FM, actor only, reward regressed out |
|---|---|---|---|
| servo | 1.00 | 1.00 | 1.00 / 1.00 |
| forward model | 1.00 | 0.57 | 1.00 (efference + privileged-critic runs) |
| privileged critic | 1.00 | 0.60 | 0.86 (MLP) |
| block sensor | 0.98 | 0.92 | 0.76 (MLP) / 0.75 (FM) |
| efference | 0.90 | 0.62 | 1.00 (MLP) / 0.83 (FM) |

Balanced accuracy.

- **Reward is the confound in the pooled numbers.** The same features predict reward
  with held-out R² 0.85. With reward regressed out, efference, forward model and
  privileged critic fall to near chance across all 62 runs.
- **Within a network type their signatures come back**, so they exist but differ
  between MLP and FM networks.
- **The block sensor is read mostly from the critic**, which sees it directly. The best
  single feature is the spread of the critic's first hidden-layer biases (0.92). From
  the actor alone it is about 0.75.

**The framing in the question: same architecture, similar reward.** Within one
architecture only servo (and, in MLP/no-efference runs, the privileged critic) varies.
The matched-reward test is the 6 same-seed torque/servo pairs:

- `eff+fm+priv` vs `eff+fm+servo+priv`, both about 835;
- `eff+fm+sensor+priv` vs `eff+fm+servo+sensor+priv`, 909 vs 917.

Holding each pair out in turn, the servo run is identified in all 6. Each of these
differences flips the same way in all six pairs (sign test p = 0.03):

- the predictor's most recent action row rises and its velocity rows fall;
- the knee outputs of the head differ;
- actor layer 3 moves less.

So for this pair of conditions, yes: the factor can be read off the weights, and the
reason is mechanistic. For the other factors and a matched pair of the *same*
architecture, there is no such pair in this grid. Across architectures it works only
with the network type known, and only partly once reward is removed.

## 6. Population activity: PCA and cross-network similarity

`pca.py` analyses the four hidden actor layers (`act0`–`act3`, 256 units each; in FM
runs these are the decoder). It does PCA within each run and three cross-network
comparisons. Unit identities differ between networks, so a cross-network comparison
needs a common footing. Two are used:

- **Stride-aligned:** each run's own closed-loop flat-course activity, averaged over
  strides resampled to 50 phases (as for `gait_cycles.npz`). Two runs are compared by
  linear CKA of these 50 × 256 trajectories.
- **Shared state pool:** every network is run on the same 11 904 recorded states, flat
  and irregular course, from all 62 runs.
  - The raw observation is recovered by undoing the source run's normaliser and is then
    re-normalised with the target network's own statistics.
  - The efference queue is the source run's last 5 actions.
  - Pairs are compared by linear CKA. The same is done for each run's untrained network
    (same seed, same normaliser) as a baseline.

Every per-run metric is also computed on the network's **input**: the normalised
observation, with the sensor dims in sensor runs. That separates "the network
represents things differently" from "the network sees a different gait".

![Stride-averaged layer-3 trajectories per condition](figures/pca_trajectories.png)

**Every network shows the same picture: one low-dimensional limit cycle.**

- The top 3 PCs hold 54 % of layer-3 variance (46–61 %). The participation ratio is
  7.6 (6.3–10.8), against 256 units.
- On flat ground a median 70 % of activity variance is phase-locked to the stride. The
  rest is stride-to-stride variability.
- In PC1/PC2 every run traces a single loop per stride (above). No condition shows a
  figure-eight, a second loop, or a qualitatively different shape. The shapes vary as
  much between seeds of one condition as between conditions.

![Per-run geometry](figures/pca_geometry.png)

**Most per-run differences are inherited from the input, i.e. from behaviour:**

- **How cyclic the activity is equals how regular the gait is.**
  - The phase-locked fraction of layer 3 correlates r = 0.97 with that of the
    observation itself.
  - FM nets are more phase-locked: 0.76 vs 0.56 at layer 3. Their input is equally
    more phase-locked: 0.76 vs 0.52 for proprio. This is the FM's more regular gait
    (§1).
- **Servo nets are lower-dimensional:** participation ratio 7.3 vs 8.3 at layer 3. Their
  observation is too (7.0 vs 9.1), because of the smaller, in-range joint excursions.

**Two differences that are not in the input:**

- **Sensor nets move into new dimensions on terrain.**
  - Alignment index: the fraction of terrain-course variance captured by the top-10
    flat-course PCs, over the most any 10 dims could capture.
  - At the observation it is the same for sensor and blind nets: 0.90 vs 0.90, even
    though the sensor dims are included.
  - From the first layer on it is lower in sensor nets: 0.82 vs 0.86 at layer 3
    (OLS t = −3.3; −3.8 controlling for the input's own alignment).
  - So the sensor nets amplify four small input dims into terrain-specific activity
    directions. Blind nets mostly replay the flat-ground cycle on blocks. This is the
    activity-level counterpart of anticipatory step-height scaling.
- **Efference nets stay closer to their untrained network.** CKA between trained and
  untrained activity on the same inputs is 0.62 vs 0.47 at layer 3 (t = 8.4). Their
  first layers are also lower-dimensional than their observation predicts (t = −8.6 at
  act0). The efference queue, which is low-dimensional and periodic, dominates the
  early layers.
- Privileged critic: no consistent geometry effect.

![Cross-network similarity](figures/pca_similarity.png)

**Stride-aligned, all networks look alike.**

- The CKA between two runs' stride-averaged trajectories is 0.90 for pairs sharing
  nothing (0.89–0.93 for single-factor pairs), against 0.91 for two seeds of one
  condition.
- Once input similarity is regressed out, the factors add at most 0.02.
- At the level of "what the population does during a stride", there is one solution.

**On identical states, representations differ, mostly by training run, then by actuator
and architecture.**

- **Training run:**
  - Two seeds of the same condition reach CKA 0.76 at layer 3. Their untrained
    networks score 0.73. Within a pair the trained nets are the more similar of the
    two in 78 % of pairs, by a median of +0.12.
  - So training pulls a condition's networks only modestly together. Exact replicates,
    which differ by GPU nondeterminism only, reach 0.89.
- **Sharing a seed is erased by any factor change:**
  - Same architecture, same seed, one or more factors changed: 0.62. Same architecture,
    other seed: 0.62.
  - The untrained baseline for those same-seed pairs is 0.95.
  - This is the activity counterpart of the gait-distance result (§1).
- **Pairs differing in one factor, layer 3** (median CKA, untrained in brackets):

  | factor | trained | untrained |
  |---|---|---|
  | privileged critic | 0.77 | 0.76 |
  | block sensor | 0.73 | 0.69 |
  | forward model | 0.67 | 0.56 |
  | efference | 0.60 | 0.65 |
  | servo | 0.58 | 0.71 |

  Privileged critic and sensor pairs are as similar as two seeds of one condition.
  **Servo is the only factor that training pulls apart** beyond its baseline.
- **Nearest neighbours** (`pca_neighbours.csv`): a run's most similar run on the shared
  pool shares its efference setting 100 % of the time, its forward-model setting 98 %,
  and its actuator 95 % (chance ≈ 52 %).
  - For efference and FM, the untrained networks already do this (98 %): it is
    input/architecture structure, not learning.
  - For servo it is learned: untrained 57 %, trained 95 %. It holds on the torque-only
    states (94 %), so it is not just the servo half of the pool being foreign to torque
    nets.
  - The sensor grouping weakens with training (89 % → 74 %), and privileged critic
    stays near chance (82 % vs 68 %).
  - Same condition: 53 % (untrained 26 %, chance 5 %).

**Reading.** PCA does not reveal hidden strategies beyond those in §1–5. Every network
runs one low-dimensional stride cycle. Whatever geometry differs between conditions
(how cyclic, how many dimensions) is already there in the gait it produces. On top of
that, two things are not inherited from the input:

- the servo controller's representation (consistent with the weights, §5);
- the sensor nets' terrain-specific dimensions (consistent with anticipatory stepping,
  §1).

Everything else is idiosyncrasy of the training run.

*Caveats:*

- The pool is partly off-distribution for any given network:
  - servo-recorded states for torque nets, and vice versa;
  - efference queues from another actuator.
  The torque-only pool gives the same medians to within 0.023.
- Pairs are not independent (each run is in 61 of them), so no p-values are quoted.
- OLS t-values have seeds not modelled, as in §1.
- Linear CKA is dominated by the top PCs. It says nothing about low-variance
  directions, which may still matter for control.

## Tentative conclusion

The smooth reward picture is not hiding discrete strategies, with one exception:
**servo actuators produce a different gait and a different controller.** Smaller,
quicker, in-range joint excursions instead of limit-to-limit swings; less velocity
feedback and more terrain input; a forward model that leans on the latest command. That
signature is legible in behaviour, in the Jacobians and in the weights, at matched
reward.

The other factors act more like **adjustments to one solution**:

- the sensor makes stepping anticipatory and lower;
- the forward model makes the gait more regular and gives the decoder a better state
  estimate;
- the efference copy raises the policy's gain and adds 5–6 Hz action jitter through a
  lightly damped internal loop;
- the privileged critic changes the policy least of all.

Within each condition, much of the stride and most of the weight update is set by the
individual training run. As in the rodent, **networks without a forward model do not
build one implicitly**, and the untrained-network control shows that even the modest
"better than linear input" decodability is a property of the random architecture rather
than of learning.

## Follow-ups

- **Closed-loop ablations,** which need the GPU stack: zero or shuffle the efference
  queue, or the block sensor, at run time. This would test whether the 5–6 Hz loop
  causes the jitter, and how much reward each input actually carries.
- **Matched-reward pairs for the other factors** (e.g. more seeds of `eff+sensor+priv`
  vs `fm+sensor+priv` at ~800–835). These would make the "infer from weights" question
  answerable beyond servo without regressing out reward.
- **Track strategy across checkpoints** (`weights --steps all`). Check whether the
  bound-vs-walk split of `eff+fm+sensor+priv` and the servo signature appear early or
  late, and whether ΔW cosine between same-seed conditions diverges steadily or in a
  burst.
- **Probe the critic** for the current state and for block geometry. The weights say the
  sensor is read there most clearly.
- **Fit a seed-level model** (seed as a random effect or a block permutation, as in
  `ball-in-cup-first-look`) before quoting any effect here as a finding.

---

*Reproduce* (from this folder, CPU only, ~25 min total; the probe takes ~20):

```bash
PY=../../../../.venv/bin/python; export OMP_NUM_THREADS=8
$PY check_forward.py && $PY gait.py && $PY gait_cycle.py && $PY attribution.py
$PY probe.py && $PY weights.py && $PY plot.py
$PY pca.py && $PY plot_pca.py   # ~4 min
```
