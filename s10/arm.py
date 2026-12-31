"""Differential IK for a pitch-compensated tool with shared vertical motion."""

import math

import numpy as np

LOW = np.array([-2.61799, 0.0, -2.967, -1.745, -1.22, -2.09439])
HIGH = np.array([2.61799, 3.14, 0.0, 1.745, 1.22, 2.09439])
SHOULDER = np.array([0.045, 0.0, 0.067616 + 0.123])
LINKS = np.array(
    [
        [0, 0, 0],
        [0, 0, 0],
        [0.28503, 0, 0],
        [-0.021984, -0.25075, 0],
        [0, 0, 0],
        [0.000088259, -0.091, 0],
    ]
)


def quat(w, x, y, z):
    s = 2 / (w * w + x * x + y * y + z * z)
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


FIX = (
    np.eye(3),
    quat(0.0480084, -0.0480134, -0.705476, -0.705474),
    quat(0.623996, 0, 0, -0.781427),
    quat(0.707105, 0.707108, 0, 0),
    quat(0.707105, -0.707108, 0, 0),
    quat(0.707105, 0.707108, 0, 0),
)


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def model(q):
    p = SHOULDER
    r = np.eye(3)
    origins = np.empty((6, 3))
    axes = np.empty((6, 3))
    for i in range(6):
        p = p + r @ LINKS[i]
        r = r @ FIX[i] @ rz(q[i])
        origins[i] = p
        axes[i] = r[:, 2]
    tip = p + 0.10 * r[:, 2]
    return tip, r, origins, axes


# J5 has room to move in either direction here. All six columns of the
# geometric Jacobian are active, including the last tool roll column.
READY = np.array([0.0, 1.94, -1.02, 0.0, -0.833, 0.0])
CENTER, ORIENT, _, _ = model(READY)
BIAS = np.array([0.016, 0.016, 0.016, 0.016, 0.016, 0.016])
DT = 0.02


def twist(r):
    return np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) * 0.5


def jacobian(p, o, axes):
    j = np.empty((6, 6))
    j[:3] = np.cross(axes, p - o).T
    j[3:] = axes.T
    return j


def valid(q):
    return (
        q.shape == (6,)
        and np.isfinite(q).all()
        and np.all(q >= LOW - 0.025)
        and np.all(q <= HIGH + 0.025)
    )


def clearance(p, orig):
    # Geometric keep-out approximations. No external-object sensing.
    for a in (orig[2], orig[3], orig[5], p):
        if a[2] < 0.13 and abs(a[0]) < 0.39 and abs(a[1]) < 0.30:
            return False
    return (
        p[2] > -0.14
        and np.linalg.norm(p - SHOULDER) > 0.135
        and np.linalg.norm(orig[5] - SHOULDER) > 0.10
    )


class Arm:
    def __init__(self, config):
        self.cfg = config
        self.q = READY.copy()
        self.bias = np.zeros(6)
        self.ref = np.zeros(5)
        self.rate = np.zeros(5)
        self.pitch = None
        self.dynamic = self.lean = self.error = 0.0

    def step(self, measured, pitch, goal, moving):
        if not valid(measured) or abs(pitch) > 0.55:
            raise ValueError("Arm input outside the IK workspace")
        p = self.cfg
        if self.pitch is None:
            self.pitch = pitch
        self.dynamic += np.clip(float(moving) - self.dynamic, -0.045, 0.12)
        gain = 0.55 - p["gain_drop"] * self.dynamic
        cap = 0.015 - p["cap_drop"] * self.dynamic
        self.pitch += np.clip(gain * (pitch - self.pitch), -cap, cap)
        aim = 0.0 if moving else np.clip(-0.42 * self.ref[2], -0.055, 0.055)
        self.lean += np.clip(aim - self.lean, -0.002, 0.002)
        lag = np.max(abs(self.q - measured))
        old = self.ref.copy()
        maxima = np.array([p["speed"]] * 3 + [0.36, 0.45])
        desired = 9 * (goal - self.ref)
        desired[:3] *= p["speed"] / 0.07
        self.rate += np.clip(
            np.clip(desired, -maxima, maxima) - self.rate, -0.14 * maxima, 0.14 * maxima
        )
        if lag < 0.085:
            self.ref += DT * self.rate
        rotation = ry(-self.pitch)
        target = rotation @ (CENTER + self.ref[:3])
        orientation = rotation @ ry(self.ref[3]) @ ORIENT @ rz(self.ref[4])
        point, R, origins, axes = model(self.q)
        actual, _, links, _ = model(measured)
        self.error = np.linalg.norm(target - actual)
        if self.error > 0.10 or not clearance(actual, links):
            raise ValueError("Tool tracking or clearance lost")
        if lag < 0.06:
            self.bias = np.clip(
                p["bias_decay"] * self.bias
                + p["bias_gain"] * (self.q - measured - self.bias),
                -p["bias_cap"],
                p["bias_cap"],
            )
        J = jacobian(point, origins, axes)
        J[3:] *= 0.14
        residual = (
            np.r_[target - point, 0.14 * twist(orientation @ R.T)] + J @ self.bias
        )
        dq = np.linalg.solve(J.T @ J + 0.0012 * np.eye(6), J.T @ residual)
        nxt = self.q + dq * min(1.0, 0.72 * DT / max(1e-9, np.max(abs(dq))))
        tip, _, links, _ = model(nxt)
        if (
            np.any(nxt < LOW + BIAS)
            or np.any(nxt > HIGH - BIAS)
            or not clearance(tip, links)
            or self.error > 0.045
        ):
            self.ref = old
            self.rate.fill(0)
            self.bias *= 0.93
        elif lag < 0.11:
            self.q = nxt
        return self.q.copy()
