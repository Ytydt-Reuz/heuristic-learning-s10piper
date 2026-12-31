"""MuJoCo training worlds. Only the simulator owns the full physical state."""

import json
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .arm import READY, Arm
from .motion import DT, FRONT, STANCE, Ascent, Attitude, Motion

ROOT = Path(__file__).resolve().parents[1]
WORLD = json.loads((ROOT / "configs/world.json").read_text())
LESSONS = json.loads((ROOT / "configs/curriculum.json").read_text())
HOME = np.array([0.0, 2.54, -1.26, 0, -1.22, 0, 0, 0])
WHEELS = ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel")


@lru_cache(maxsize=5)
def build(terrain):
    p = WORLD
    assets = ROOT / "assets/s10_piper"
    xml = ET.parse(assets / "S10_Piper.xml").getroot()
    xml.find("compiler").set("meshdir", str(assets / "meshes"))
    xml.find("option").set("timestep", str(DT / p["substeps"]))
    xml.find(".//default[@class='collision']/geom").set(
        "solref", f"{p['contact_time']} 1"
    )
    for j in range(1, 9):
        joint = xml.find(f".//joint[@name='joint{j}']")
        joint.attrib.update(
            armature=str(p["arm_inertia"]),
            damping=str(p["arm_damping"]),
            frictionloss=str(p["arm_friction"]),
        )
    ET.SubElement(xml.find("sensor"), "gyro", name="body_rates", site="base_site")
    world = xml.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        type="plane",
        size="15 15 .1",
        friction="1 .01 .01",
        rgba=".8 .82 .84 1",
    )
    ET.SubElement(world, "light", pos="1 -2 4", dir="0 .3 -1")

    def box(x, z, length, height, angle=0.0):
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=f"{x} 0 {z}",
            size=f"{length / 2} 1.2 {height / 2}",
            euler=f"0 {angle} 0",
            rgba=".48 .6 .68 1",
        )

    edge = p["edge"]
    start = 0.0
    if terrain in ("ascent", "descent"):
        n, depth, rise = p["steps"], p["tread"], p["riser"]
        if terrain == "descent":
            start = n * rise
            box(edge - 2.5, start / 2, 5, start)
        for i in range(n if terrain == "ascent" else n - 1):
            height = (i + 1 if terrain == "ascent" else n - 1 - i) * rise
            length = 5 if i == n - 1 else depth
            box(edge + i * depth + length / 2, height / 2, length, height)
    elif terrain in ("ramp_up", "ramp_down"):
        sign = 1 if terrain == "ramp_up" else -1
        a = np.deg2rad(p["ramp_angle_deg"])
        length = p["ramp_length"]
        span, height = length * np.cos(a), length * np.sin(a)
        box(
            edge + span / 2 + 0.1 * sign * np.sin(a),
            height / 2 - 0.1 * np.cos(a),
            length,
            0.2,
            -sign * a,
        )
        box(edge + span + 2.5 if sign > 0 else edge - 2.5, height / 2, 5, height)
        if sign < 0:
            start = height
    elif terrain != "flat":
        raise ValueError(terrain)
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    model.geom_friction[:, 0] = p["friction"]
    return model, start


class World:
    def __init__(self, lesson, policy, x0=0.0):
        self.spec = spec = LESSONS[lesson]
        terrain = spec["terrain"]
        self.m, start = build(terrain)
        m = self.m
        self.d = d = mj.MjData(m)
        joint = m.actuator_trnid[:, 0]
        self.qi, self.vi = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
        self.wheels = [m.body(name).id for name in WHEELS]
        self.arm = Arm(policy["arm"]) if "tool" in spec else None
        self.home = HOME.copy()
        if self.arm:
            self.home[:6] = READY
        d.qpos[:7] = [x0, 0, 0.35 + start, 1, 0, 0, 0]
        d.qpos[self.qi] = np.r_[STANCE.ravel(), self.home]
        mj.mj_forward(m, d)
        d.qpos[2] += (
            start + 0.081 + WORLD["wheel_clearance"] - d.xpos[self.wheels, 2].min()
        )
        mj.mj_forward(m, d)
        self.attitude = Attitude()
        self.climb = Ascent(policy["ascent"]) if terrain == "ascent" else None
        self.motion = Motion(policy, terrain) if not self.climb else None
        self.lead = 600 if self.climb else 160
        self.end = self.lead + round(spec["seconds"] / DT)
        self.total = self.end + 160
        self.k = 0
        self.gyro = d.sensor("body_rates").data
        self.kp = np.array(WORLD["leg_kp"])
        self.kd = np.array(WORLD["leg_kd"])

    def step(self):
        m, d, k = self.m, self.d, self.k
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        mj.mj_sensorVel(m, d)
        pos, vel = d.qpos[self.qi], d.qvel[self.vi]
        leg, rate = pos[:16].reshape(4, 4), vel[:16].reshape(4, 4)
        q, dq, gyro = [
            v.astype(np.float32).astype(float).round(n)
            for v, n in [(leg, 4), (rate, 3), (self.gyro, 4)]
        ]
        if self.climb:
            if k < self.lead:
                cmd = STANCE.copy()
                cmd[:, 3] = (
                    -min(0.35, max(0.0, (k - 200) * DT), max(0.0, (470 - k) * DT))
                    / 0.081
                )
            else:
                cmd = self.climb.step(q, dq, gyro, rate)
            cmd = cmd.astype(np.float32).astype(float)
        else:
            active = self.lead <= k < self.end
            axes = self.spec["axes"] if active else (0, 0, 0)
            pitch, yaw = self.attitude.update(gyro)
            cmd = self.motion.step(axes, q, dq, gyro, pitch, yaw)
            if self.arm:
                if k % 4 == 0:
                    goal = np.asarray(self.spec["tool"]) if active else np.zeros(5)
                    self.home[:6] = self.arm.step(pos[16:22], pitch, goal, any(axes))
                cmd[:, 1] -= FRONT * self.arm.lean
                cmd[:, 2] += 2 * FRONT * self.arm.lean
        torque = (cmd - leg) * self.kp - rate * self.kd
        torque[:, 3] += self.kd[3] * cmd[:, 3]
        hold = (self.home - pos[16:]) * WORLD["arm_kp"] - vel[16:] * WORLD["arm_kd"]
        d.ctrl[:] = np.clip(np.r_[torque.ravel(), hold], *m.actuator_ctrlrange.T)
        mj.mj_step(m, d, nstep=WORLD["substeps"])
        self.k += 1
        if not np.isfinite(d.qpos).all() or abs(d.time - self.k * DT) > 1e-6:
            raise FloatingPointError("Simulation diverged")
