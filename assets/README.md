# S10 + Piper model

The model comes from [DeepRoboticsLab/deep_robotics_model, S10_Piper/mjcf](https://github.com/DeepRoboticsLab/deep_robotics_model/tree/b428a57aefbbd8955e6a610dd3bebd92c2e8cbf5/S10_Piper/mjcf).
The upstream revision is `b428a57aefbbd8955e6a610dd3bebd92c2e8cbf5`.
The XML, its 27 referenced STL files and the [upstream license](s10_piper/LICENSE.txt) are included unchanged.
Copyright (c) 2024, DeepRoboticsLab. The BSD 3-Clause terms in that file apply to the upstream assets.

The training environment constructs a new scene in memory. It adds terrain, lighting and a body-aligned
gyroscope, sets a simulation timestep, and configures contact response, arm inertia, damping and friction.
See [world.json](../configs/world.json) and [env.py](../s10/env.py). The source XML stays unchanged.

Run this integrity check from the repository root on Linux.

```bash
(cd assets/s10_piper && sha256sum -c SHA256SUMS)
```
