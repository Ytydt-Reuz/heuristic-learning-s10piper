# Training notes

## World and signal flow

Each lesson constructs one MuJoCo world from the bundled MJCF. The model uses 1 ms physics
steps, a 5 ms base update and a 20 ms arm update. The simulation starts level. Each axle
has a left and a right leg. Each leg has three position targets and one wheel speed target.
The simulation applies proportional and derivative terms to the actuators for five substeps
per command. The arm stays folded during terrain lessons.

The command specifies forward, lateral and turning intent, plus the selected skill. A skill
is explicit in the lesson. The robot does not have to infer the terrain. The policy
receives joint measurements and a body-aligned gyroscope. The motion program integrates
the body rates into local attitude. The stair program uses phase-relative pitch and yaw
increments. World coordinates and surface heights are used to construct the scene and to
compute training feedback outside the policy.

| File | Role |
| --- | --- |
| [world.json](../configs/world.json) | Geometry, friction, contact time, physics substeps and simulated actuator gains |
| [curriculum.json](../configs/curriculum.json) | Command duration, signed axes, terrain selection and tool goals |
| [initial.json](../configs/initial.json) | Rolling parameters, ramp postures and initial arm settings |
| [ascent_seed.json](../configs/ascent_seed.json) | Six initial phase segments and approach gains |
| [search.json](../configs/search.json) | Ordered sampling bounds, seeds, grids and mutation scales |
| [fit.json](../configs/fit.json) | Public lesson groups and additional speed, ramp and arm sweeps |

## How the program moves

**Rolling and steering.** The policy ramps speed, integrates a yaw target, then applies a
bounded differential wheel correction. During a turn, it blends into a narrower stance.
On a ramp, it offsets the fore and aft postures and adds a wheel trim proportional to the
sine of estimated pitch.

**Lateral motion.** Diagonal pairs have opposite signs. A sinusoid moves the hips, while a
phase-shifted half-wave flexes the legs in swing. The five searched values are frequency,
lift, stride, relative phase and stance feedback gain.

**Stair ascent.** A three-second approach precedes the phase table. Each 1.5 s segment
has four rows. The row `[f, a, b, c, w, u]` sets front hip and knee angles to
`[f - a, 2a]` and rear angles to `[b + c, -2c]`. The corresponding wheel targets
are `-w` and `-u`. Interpolation gives one row each 5 ms. A phase check can hold
the previous pose. The initial and final two segments remain fixed in this recipe.

**Tool motion.** The arm uses a geometric Jacobian with orientation weight 0.14. In each
arm update, the nominal increment solves
`(JᵀJ + 0.0012 I) Δq = Jᵀ (e + J b)`.
Here `b` is a bounded joint tracking correction. A filtered pitch estimate levels the
target. During stationary reaching the stance shares vertical motion. A tool goal holds
three translations in meters, pitch in radians and roll in radians relative to the
reference pose. The moving lesson tracks a tool offset without a payload.

## Proposal generation

The proposal generator uses 81 descending postures, 72 lateral candidates, 30 turn pairs and 256
stair proposals. Its two uniform sweeps initialize separate NumPy generators. The order
of keys under `bounds` is the order of random draws. The turn grid has spread as its
outer loop. For ascent, each of two segments gets eight generations with 16 proposals
each. The first five start from the initializer. Later proposals can sample a retained
parent. The first proposal has zero amplitude. The rest receive clipped Gaussian
perturbations. All proposals are rounded to four decimal places. Replay checks each batch
before applying the decisions from an external trace. The default rollout reads only [the selected settings](../configs/policy.json).

## Fresh optimization

The training curriculum adds four rolling speeds, nine variants per slope direction and
twelve combinations of arm speed and pitch filtering. A complete run proposes 473 candidates across eight groups.
The training loop averages the loss over the lesson or signed pair of lessons in each
group. It retains the lowest-loss proposal for a sweep and the five lowest-loss proposals
seen so far within a stair stage. Ties keep proposal order. Divergent simulations or
invalid arm trajectories are recorded as errors. An entire group with no finite result
stops the run.

The loss is a continuous training signal with a hold penalty. The components are

- Euclidean distance from the requested final planar displacement and yaw, using meters and radians.
- Twice the mean absolute error in final wheel-center height in meters.
- 0.6 times the peak sampled value of one minus the vertical component of the body up axis.
- 0.05 times the norm of the final base velocity vector.
- Ten times mean tool position error in meters while the goal is active.
- One additional unit for a stair phase hold or rate lock.

The nominal travel targets are 0.35 m/s forward, 0.15 m/s lateral and 0.48 rad/s turning,
multiplied by the signed command duration. Ascent instead targets 2.1 m forward.
The exact expression lives in [loss](../train/rollout.py).

`--limit` takes a prefix of each sweep or generation for a short run. It changes the
candidate sequence. `--workers` sets CPU process count. Each process uses a separate
simulation state, and results are consumed in submission order. Dynamics can vary across
platforms, especially near stair edges. Use the pinned environment and the recorded
recipe when comparing parameter files.
