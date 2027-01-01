<div align="center">

<img src="docs/figures/mark.svg" alt="Heuristic Learning" width="96">

# Heuristic Learning

**Wheel-Legged Locomotion and Whole-Body Control with Code Policies**

For an arm-equipped wheel-legged quadruped (DeepRobotics S10+Piper)

**Paper coming soon**

[![Simulation](https://img.shields.io/badge/Simulation-MuJoCo-087a70)](s10/env.py) [![Python](https://img.shields.io/badge/Python-3.10-35689a)](requirements.txt) [![Video](https://img.shields.io/badge/Video-Code%20%2B%20Robot-008d9b)](docs/figures/paired.mp4?raw=true) [![License](https://img.shields.io/badge/License-MIT-30844e)](LICENSE)

[Training guide](docs/training.md) · [Code policy](s10/motion.py) · [Simulation scenes](s10/env.py) · [Training loop](train/search.py) · [Agent trace on Hugging Face](https://huggingface.co/datasets/HL-locomotion/heuristic-learning-agent-trace)

</div>

> A motion policy can be a short program. On stairs, it coordinates when each axle lifts and how fast the wheels turn. During a side step, it sets the phase between hip motion and leg lift.

## 🦾 Code execution and robot demonstrations

**Top** · Python policy replay with the active line and changing variables<br>
**Bottom row** · Robot footage of the same motion

<table>
<tr>
<td width="33%" align="center"><a href="docs/figures/paired.mp4?raw=true"><img src="docs/figures/turn.gif" alt="Wheel steering code and the corresponding turn" width="100%"></a></td>
<td width="34%" align="center"><a href="docs/figures/paired.mp4?raw=true"><img src="docs/figures/reach.gif" alt="Arm controller code and the corresponding reach" width="100%"></a></td>
<td width="33%" align="center"><a href="docs/figures/paired.mp4?raw=true"><img src="docs/figures/ramp.gif" alt="Pitch compensation code and a ramp ascent" width="100%"></a></td>
</tr>
<tr>
<td align="center"><b>Turning</b><br><sub><a href="s10/motion.py">Wheel speed and heading</a></sub></td>
<td align="center"><b>Reaching</b><br><sub><a href="s10/arm.py">Whole-body coordination</a></sub></td>
<td align="center"><b>30° ramp</b><br><sub><a href="s10/env.py">Incline geometry</a></sub></td>
</tr>
</table>

**[Watch the full film · 1 min 19 s](docs/figures/paired.mp4?raw=true)**

The film pairs each motion with a replay of the relevant Python controller. Highlighted lines ran during the replay. The values come from the program running on simulated inputs. The robot footage is aligned by motion phase.

## Zero-shot hardware results

We developed the locomotion policy entirely in MuJoCo and deployed it directly to the S10 + PiPER. So far, we have made **zero policy revisions** and tuned **zero parameters** based on hardware feedback.

| Hardware task | Successful trials |
| --- | ---: |
| Six-way motion (forward, backward, left, right, turn left, turn right) | 10/10 |
| 30° ramp ascent | 10/10 |
| 30° ramp descent | 10/10 |
| 20 cm stair ascent | 0/10 |
| 20 cm stair descent | 0/10 |

The clearest sim-to-real gap was on stairs. Both stair tasks succeeded in simulation, but neither transferred to hardware in these trials.

**What the operator controls.** We evaluate velocity-commanded locomotion. The operator uses the keyboard to request forward, lateral and angular velocities. The [code policy](s10/motion.py) uses those commands and sensor feedback to generate wheel speeds and leg joint targets, including step timing and balance corrections. Choosing where to go is outside the scope of this locomotion test.

**Python and C++.** The robot runs the C++ implementation. We publish a shorter, equivalent Python implementation with the same control logic, parameters and input/output interface.

## 📰 News

- **2027-01-01** · Added code playback alongside six-way motion, coordinated reaching and a 30° ramp traversal.
- **2026-12-31** · Added the MuJoCo training scenes, robot model and Python code policies.

## 🧠 How heuristic learning works

1. **Edit the motion rule.** A coding agent chooses a program structure and exposes a few parameters. For lateral stepping, these are frequency, lift, stride, phase and stance feedback gain.
2. **Run the program.** MuJoCo simulates each proposal. The motion policy uses the requested skill, joint measurements and a body gyroscope. The training loop measures motion and tool tracking outside the policy.
3. **Select and refine.** A sweep selects a parameter set. Stair ascent uses a population search that perturbs one segment at a time and keeps five candidates per generation. The selected settings are stored in [policy.json](configs/policy.json).

The simulation runs the Python implementation with NumPy. Training requires a CPU and the bundled model. No neural weights or API keys are required.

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

### Run the selected policy

The default rollout reads [configs/policy.json](configs/policy.json). It runs offline after installation.

```bash
python -m train.rollout ascent
python -m train.rollout all
```

For an interactive view on a desktop with OpenGL, run `python -m train.rollout carry --view`.

### Train a new policy

Start with four lateral candidates. Each runs in both directions. This example keeps the other motion groups at their released settings.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m train.search strafe --start configs/policy.json --limit 4 --workers 2 --out outputs/first
python -m train.verify --run outputs/first
python -m train.rollout left --policy outputs/first/policy.json
```

To fit all eight groups, use a fresh output directory.

```bash
python -m train.search all --workers 4 --out outputs/fit
python -m train.verify --run outputs/fit
python -m train.rollout all --policy outputs/fit/policy.json
```

Fresh search ranks candidates using the [training loss](train/rollout.py) on the bundled model. Every new search saves the initializer, candidate feedback, decisions and final policy.

## 🔍 Agent trace

The [agent trace on Hugging Face](https://huggingface.co/datasets/HL-locomotion/heuristic-learning-agent-trace) records policy edits and candidate selections. It is optional for training. Replay reconstructs the candidate batches and checks the final parameters against [the released policy](configs/policy.json).

To replay the trace, install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and run the following commands.

```bash
hf download HL-locomotion/heuristic-learning-agent-trace --repo-type dataset \
  --revision e414a7de3d441749064aa7d978854da85be83fee \
  --local-dir outputs/agent-trace
python -m train.replay --trace-dir outputs/agent-trace
```

## 🙏 Acknowledgements

We thank DEEP Robotics for the [robot model](assets/README.md) and the MuJoCo team for the simulator.

[DEEP Robotics · Official code](https://github.com/DeepRoboticsLab/sdk_deploy/tree/main/src/S10_sdk_deploy)

## 📄 License

The project code uses the [MIT License](LICENSE). The robot model and meshes retain their upstream [BSD 3-Clause License](assets/s10_piper/LICENSE.txt).
