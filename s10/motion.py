"""Stateful code policy. Inputs are simulated encoder samples and body rates."""

import math

import numpy as np

DT = 0.005
H = 0.7269239136
SIDE = np.array([1.0, -1.0, 1.0, -1.0])
FRONT = np.array([1.0, 1.0, -1.0, -1.0])
PAIR = SIDE * FRONT
STANCE = np.column_stack([SIDE * 0.08, -FRONT * H, FRONT * 2 * H, np.zeros(4)])
LIMIT = np.array([0.6109, 2.5307, 2.7227, 65.5])


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


class Attitude:
    def __init__(self):
        self.roll = self.pitch = self.yaw = 0.0

    def update(self, gyro):
        x, y, z = gyro
        c, s = math.cos(self.roll), math.sin(self.roll)
        heading = (s * y + c * z) / max(0.1, math.cos(self.pitch))
        self.roll += DT * (x + math.sin(self.pitch) * heading)
        self.pitch += DT * (c * y - s * z)
        self.yaw += DT * heading
        return self.pitch, self.yaw


class Motion:
    def __init__(self, policy, terrain):
        self.policy = policy
        self.terrain = terrain
        self.ticks = 0
        self.v = self.turn = self.yaw_ref = self.pivot = 0.0
        self.lateral = self.wave = 0.0
        self.hold = np.zeros(4)

    def step(self, axes, q, dq, gyro, pitch, yaw):
        self.ticks += 1
        direction, side, spin = axes
        mode = self.terrain
        p = self.policy[mode]
        flat = mode == "flat"
        if not flat:
            side = spin = 0
        elif spin or self.pivot > 0:
            side = 0
        target = STANCE.copy()
        limit = 0.014 if mode == "ramp_down" and not direction else 0.005
        self.v += np.clip(direction * p["speed"] - self.v, -limit, limit)
        self.turn += np.clip(
            self.policy["flat"]["yaw_rate"] * spin - self.turn, -0.012, 0.012
        )
        self.yaw_ref = wrap(self.yaw_ref + DT * self.turn)
        error = wrap(self.yaw_ref - yaw)
        if flat:
            self.pivot += np.clip(float(bool(spin)) - self.pivot, -0.015, 0.015)
            error = np.clip(error, -0.24, 0.24)
            self.yaw_ref = wrap(yaw + error)
        correction = np.clip(
            12 * error + 2 * (self.turn - gyro[2]) + 4 * self.turn, -14, 14
        )
        trim = 0.0
        if not flat:
            blend = min(self.ticks / 100, 1.0)
            target[:, 0] *= 1 - blend
            target[:, 1] += blend * (p["offset"] + FRONT * (p["sweep"] - p["bend"] + H))
            target[:, 2] += blend * FRONT * 2 * (p["bend"] - H)
            target[:, :3] += blend * (
                1.5 * (target[:, :3] - q[:, :3]) - 0.04 * dq[:, :3]
            )
            trim = -(
                p["gravity"] if direction else p.get("brake", p["gravity"])
            ) * np.sin(pitch)
        else:
            self.lateral += np.clip(side - self.lateral, -0.035, 0.035)
            if abs(self.lateral) > 0.001:
                p = self.policy["strafe"]
                self.wave += DT * 2 * np.pi * p["freq"]
                target[:, 0] += PAIR * p["stride"] * self.lateral * np.sin(self.wave)
                lift = (
                    np.maximum(0.0, -PAIR * np.cos(self.wave + p["phase"]))
                    * abs(self.lateral)
                    * p["lift"]
                )
                target[:, 1] -= FRONT * lift
                target[:, 2] += 2 * FRONT * lift
                target[:, :3] += abs(self.lateral) * (
                    p["stiff"] * (target[:, :3] - q[:, :3]) - 0.035 * dq[:, :3]
                )
            if self.pivot > 0:
                p = self.policy["turn"]
                target[:, 0] -= self.pivot * SIDE * p["spread"]
                target[:, 1] -= self.pivot * FRONT * p["narrow"]
                target[:, :3] += self.pivot * (
                    1.2 * (target[:, :3] - q[:, :3]) - 0.035 * dq[:, :3]
                )
        target[:, 3] = -self.v / 0.081 - trim + SIDE * correction
        if not flat and abs(self.v) < 1e-6 and not direction:
            self.hold = np.clip(self.hold + DT * dq[:, 3], -0.9, 0.9)
            target[:, 3] -= 8 * self.hold
        else:
            self.hold.fill(0)
        return np.clip(target, -LIMIT, LIMIT)


def schedule(sequence):
    base = [0.40, 0.54, 0.25, 0.52, 3.0, 3.0]
    keys = [[0, 0, H, 0, H, 0, 0], [0.8, *base], [2.0, *base]]
    for i, segment in enumerate(sequence):
        for dt, row in zip([0.28, 0.69, 1.07, 1.5], segment, strict=True):
            keys.append([2.0 + 1.5 * i + dt, *row])
    times, *values = np.array(keys).T
    ticks = np.arange(round(times[-1] * 200) + 1) / 200
    return np.column_stack([np.interp(ticks, times, v) for v in values])


class Ascent:
    """Front/rear phase schedule with feedback during approach."""

    pitch_windows = {
        700: (-15, 4),
        1000: (-32, -9),
        1300: (-32, -10),
        1600: (-30, -8),
        1900: (-25, -3),
    }

    def __init__(self, policy):
        self.table = schedule(policy["seq"])
        self.balance = policy["balance"]
        self.prev = STANCE.copy()
        self.k = 0
        self.pitch = self.yaw = self.asym = 0.0
        self.hold = None
        self.locked = False

    def step(self, q, dq, gyro, rates):
        self.locked |= bool((abs(rates) > [8, 8, 8, 22]).any())
        cmd = STANCE if self.locked else self.target(q, dq, gyro)
        delta = np.array([0.018, 0.018, 0.018, 0.35])
        self.prev += np.clip(cmd - self.prev, -delta, delta)
        return self.prev.copy()

    def target(self, q, dq, gyro):
        self.yaw += DT * gyro[2]
        self.pitch += DT * gyro[1]
        if self.k in self.pitch_windows and self.hold is None:
            lo, hi = self.pitch_windows[self.k]
            if not lo <= np.degrees(self.pitch) <= hi:
                self.hold = self.table[self.k - 1].copy()
                self.hold[4:] = 0.0
        row = (
            self.table[min(self.k, len(self.table) - 1)]
            if self.hold is None
            else self.hold
        )
        self.k += 1
        f, a, b, c, w, u = row
        cmd = np.array([[0, f - a, 2 * a, -w]] * 2 + [[0, b + c, -2 * c, -u]] * 2)
        cmd[:, :3] += 1.3 * (cmd[:, :3] - q[:, :3]) - 0.012 * dq[:, :3]
        turn = np.clip(15 * self.yaw + 1.4 * gyro[2], -4, 4)
        if 231 <= self.k <= 480:
            gain, front, rear, yaw_scale = self.balance
            self.asym += 0.12 * (q[0, 1] - q[1, 1] - self.asym)
            mix = min(1.0, (self.k - 230) / 50, (480 - self.k) / 80)
            turn += mix * (np.clip(gain * self.asym, -3, 3) + (yaw_scale - 1) * turn)
            cmd[:2, 3] -= mix * (front - 3)
            cmd[2:, 3] -= mix * (rear - 3)
        if self.hold is None:
            cmd[:, 3] -= SIDE * turn
        return np.clip(cmd, -LIMIT, LIMIT)
