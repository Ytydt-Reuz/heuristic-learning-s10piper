<div align="center">

<img src="docs/figures/mark.svg" alt="S10 code policy" width="96">

# Heuristic Learning · S10 + Piper

**Heuristic Learning for Wheel-Legged Locomotion<br>and Whole-Body Control with Code Policies**

[![Robot](https://img.shields.io/badge/Robot-S10%20%2B%20Piper-6f42c1)](assets/README.md) [![Simulation](https://img.shields.io/badge/Simulation-MuJoCo-087a70)](s10/env.py) [![Python](https://img.shields.io/badge/Python-3.10-35689a)](requirements.txt) [![Agent trace](https://img.shields.io/badge/Agent-trace-008d9b)](trace/README.md) [![License](https://img.shields.io/badge/License-MIT-30844e)](LICENSE)

[Training guide](docs/training.md) · [Code policy](s10/motion.py) · [Agent trace](trace/README.md) · [Replay](train/replay.py) · [Train in MuJoCo](train/search.py)

</div>

> **What does a wheel-legged robot learn when its policy is a program?**<br>
> On stairs, it learns when to lift each axle and how fast to turn the wheels. During a side step, it learns how to time leg lift against hip motion. Each change is visible in the code or its parameters.

<p align="center">
  <img src="docs/figures/training.svg" alt="Stair training loop. A coding agent edits axle targets, MuJoCo runs each proposal, and the search retains five candidates per generation." width="100%">
  <br><sub>Stair ascent, segment 2. The numbers are proposal IDs from the final three generations of the <a href="trace/selections.jsonl">recorded search</a>. Green marks the first choice in each row.</sub>
</p>

## 🦾 Inside the policy

<table>
<tr>
<td width="33%" align="center"><a href="s10/motion.py"><img src="docs/figures/lateral.svg" alt="Nominal lift in radians for the alternating diagonal leg pairs over one second" width="100%"></a></td>
<td width="34%" align="center"><a href="s10/motion.py"><img src="docs/figures/ascent.svg" alt="Interpolated wheel speed parameters for front and rear axles, with the two edited segments shaded" width="100%"></a></td>
<td width="33%" align="center"><a href="s10/arm.py"><img src="docs/figures/arm.svg" alt="Pitch filter gain from stationary to moving for the initial arm settings and two later edits" width="100%"></a></td>
</tr>
<tr>
<td align="center"><b>Side step</b><br><sub>Diagonal leg lift (rad) · <a href="configs/search.json">sweep</a></sub></td>
<td align="center"><b>Stair ascent</b><br><sub>Wheel parameters (rad/s) · <a href="configs/ascent_seed.json">initializer</a></sub></td>
<td align="center"><b>Whole-body reach</b><br><sub>Pitch filter gain · <a href="trace/edits.jsonl">edits</a></sub></td>
</tr>
</table>

These curves come from the policy equations and recorded settings. The shaded interval covers the two stair segments that the search changes. The arm filter responds less to pitch as the base starts moving.

## 📰 News

- **2026-12-31** · Released the MuJoCo training scenes, S10 + Piper model, code policies and replayable selection trace.

## 🧠 How heuristic learning works

1. **Edit the motion rule.** A coding agent chooses a program structure and exposes a few parameters. For lateral stepping, these are frequency, lift, stride, phase and stance feedback gain.
2. **Run the program.** MuJoCo simulates each proposal. The motion policy uses the requested skill, joint measurements and a body gyroscope. The training loop measures motion and tool tracking outside the policy.
3. **Select and refine.** A sweep selects a parameter set. Stair ascent uses a population search that perturbs one segment at a time and keeps five candidates per generation. The saved decisions let you rebuild the selected settings without calling an agent.

The policy runs as Python and NumPy code. Training requires a CPU and the bundled model. No neural weights or API keys are required.

[Training equations and search settings →](docs/training.md)

## 🧩 Tasks

The [curriculum](configs/curriculum.json) contains 12 MuJoCo lessons. Use a lesson name with `train.rollout` and a group name with `train.search`.

| Motion | Lessons | Search group | What changes |
| --- | --- | --- | --- |
| Rolling | `forward`, `backward` | `flat` | Wheel speed |
| Side steps | `left`, `right` | `strafe` | Timing, hip sweep and leg lift |
| Turning | `ccw`, `cw` | `turn` | Stance width and fore–aft spacing |
| 30° ramps | `ramp_up`, `ramp_down` | `ramp_up`, `ramp_down` | Posture and gravity compensation |
| Three steps up | `ascent` | `ascent` | Front and rear axle keyframes |
| Three steps down | `descent` | `descent` | Leg posture, wheel trim and speed |
| Tool motion | `reach`, `carry` | `arm` | Joint correction, pitch filtering and tool speed |

Each stair has a 20 cm rise and 35 cm tread. In `carry`, the arm tracks an offset while the base rolls on level ground without a payload.

## 🚀 Getting started

Run from the repository root on Linux x86-64 with Python 3.10. The model and all 27 meshes are included.

```bash
git clone https://github.com/Ytydt-Reuz/heuristic-learning-s10piper.git
cd heuristic-learning-s10piper
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m train.verify
```

### Rebuild the recorded policy

```bash
python -m train.replay
python -m train.rollout ascent --policy outputs/replay/policy.json
```

Replay starts from the published settings and a six-segment stair initializer. It regenerates **439 proposals** across four searches, checks every batch digest, and applies the recorded selections and three arm edits. It writes `policy.json` and `proposals.jsonl` under `outputs/replay/`.

Add `--view` on a desktop with OpenGL, or use `all` to run all lessons headlessly.

```bash
python -m train.rollout carry --view
python -m train.rollout all
```

### Train a new policy

Start with four lateral candidates. Each runs in both directions. This example keeps the other motion groups at their replayed settings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m train.search strafe --start outputs/replay/policy.json --limit 4 --workers 2 --out outputs/first
python -m train.verify --run outputs/first
python -m train.rollout left --policy outputs/first/policy.json
```

To fit all eight groups, use a fresh output directory.

```bash
python -m train.search all --workers 4 --out outputs/fit
python -m train.verify --run outputs/fit
python -m train.rollout all --policy outputs/fit/policy.json
```

Fresh search ranks candidates using the [training loss](train/rollout.py) on the bundled model. It does not read the recorded selections, so it can produce different parameters. Every new search saves the initializer, candidate feedback, decisions and final policy.

## 🔍 Agent trace

The [trace](trace/README.md) reconstructs observable actions from training artifacts. It is a compact record of edits and choices. You can follow a change from its description to the selected parameters.

| Record | Contents |
| --- | --- |
| [Agent actions](trace/agent.jsonl) | 12 changes to motion, stair ascent and arm coordination |
| [Candidate selections](trace/selections.jsonl) | 3 sweep choices and 16 ordered sets of retained stair proposals |
| [Parameter edits](trace/edits.jsonl) | 3 sequential changes to arm tracking and pitch filtering |
| [Curriculum changes](trace/public_changes.jsonl) | The observation, timing change and follow-up for stair descent |

For example, the side-step sweep generated 72 proposals. The recorded choice, index 60, sets a 1.9481 Hz gait and a −0.698 rad lift phase. [Extract it from the replay →](trace/README.md)

[Instructions for a new agent iteration →](AGENTS.md)

## 🙏 Acknowledgements

We thank DEEP Robotics for the [S10 + Piper model](assets/README.md) and the MuJoCo team for the simulator.

[DEEP Robotics · S10 SDK](https://github.com/DeepRoboticsLab/sdk_deploy/tree/main/src/S10_sdk_deploy)

## 📄 License

The project code uses the [MIT License](LICENSE). The S10 + Piper model and meshes retain their upstream [BSD 3-Clause License](assets/s10_piper/LICENSE.txt).
