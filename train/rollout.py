"""Generate training feedback or watch a rollout in MuJoCo."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from s10.arm import CENTER, model, ry
from s10.env import LESSONS, WORLD, World

from .replay import read


def run(policy, lesson, view=False):
    env = World(lesson, policy)
    viewer = None
    if view:
        from mujoco.viewer import launch_passive

        viewer = launch_passive(env.m, env.d, show_left_ui=False, show_right_ui=False)
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 105
        viewer.cam.elevation = -15
    start = time.monotonic()
    peak, tracking, samples = 0.0, 0.0, 0
    try:
        for k in range(env.total):
            env.step()
            if k % 4 == 0:
                data = env.d
                R = data.xmat[env.m.body("base_link").id].reshape(3, 3)
                peak = max(peak, 1 - R[2, 2])
                if env.arm and env.lead <= k < env.end:
                    tip = model(data.qpos[env.qi[16:22]])[0]
                    theta = np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))
                    tracking += np.linalg.norm(
                        ry(theta) @ tip - CENTER - env.spec["tool"][:3]
                    )
                    samples += 1
                if viewer:
                    if not viewer.is_running():
                        raise KeyboardInterrupt
                    viewer.cam.lookat[:] = data.qpos[:3]
                    viewer.sync()
                    time.sleep(max(0, start + data.time - time.monotonic()))
    finally:
        if viewer:
            viewer.close()
    mj.mj_forward(env.m, env.d)
    d = env.d
    R = d.xmat[env.m.body("base_link").id].reshape(3, 3)
    y = float(np.arctan2(R[1, 0], R[0, 0]))
    return {
        "lesson": lesson,
        "x": float(d.qpos[0]),
        "y": float(d.qpos[1]),
        "yaw": y,
        "peak_tilt_cost": float(peak),
        "rest_cost": float(np.linalg.norm(d.qvel[:6])),
        "wheel_z": d.xpos[env.wheels, 2].tolist(),
        "mean_tool_error": float(tracking / max(samples, 1)),
        "hold": bool(env.climb and (env.climb.locked or env.climb.hold is not None)),
    }


def loss(row):
    """Continuous shaping for the public curriculum, evaluated outside the policy."""
    lesson = row["lesson"]
    spec = LESSONS[lesson]
    secs = spec["seconds"]
    forward, left, turn = spec["axes"]
    terrain = spec["terrain"]
    z = 0.0
    if terrain == "ramp_up":
        z = WORLD["ramp_length"] * np.sin(np.deg2rad(WORLD["ramp_angle_deg"]))
    if terrain == "ascent":
        z = WORLD["steps"] * WORLD["riser"]
    target = (
        2.1 if terrain == "ascent" else 0.35 * secs * forward,
        0.15 * secs * left,
        0.48 * secs * turn,
    )
    error = np.array([row["x"], row["y"], row["yaw"]]) - target
    ground = np.mean(np.abs(np.array(row["wheel_z"]) - 0.081 - z))
    return float(
        np.linalg.norm(error)
        + 2 * ground
        + 0.6 * row["peak_tilt_cost"]
        + 0.05 * row["rest_cost"]
        + 10 * row["mean_tool_error"]
        + int(row["hold"])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lesson", choices=[*LESSONS, "all"])
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    policy = (
        json.loads(args.policy.read_text())
        if args.policy
        else read("configs/policy.json")
    )
    for lesson in LESSONS if args.lesson == "all" else [args.lesson]:
        print(json.dumps(run(policy, lesson, args.view), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
