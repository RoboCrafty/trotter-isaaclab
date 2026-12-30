# SPDX-License-Identifier: BSD-3-Clause

"""The reference walk: one gait cycle for every command, planned by scripts/reference_walk.py (--save)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

TABLE = Path(__file__).with_name("reference_walk.npz")


class ReferenceWalk:
    """Joint angles [rad] and which feet are down, for a command and a point in the gait cycle.

    ``joint_names`` is the order the angles are returned in. Feet are left, then right.
    """

    def __init__(self, joint_names: list[str], device: str):
        data = np.load(TABLE)
        order = [list(data["names"]).index(name) for name in joint_names]
        self.cycle = float(data["cycle"])
        self.axes = [torch.tensor(data[key], dtype=torch.float32, device=device) for key in ("forward", "left", "turn")]
        self.joints = torch.tensor(data["joints"][..., order], device=device)
        self.contacts = torch.tensor(data["contacts"], device=device) > 0.5

    def __call__(self, command: torch.Tensor, phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``command`` (N, 3): forward, left, turn. ``phase`` (N,): 0 to 1. Commands between the planned ones are
        blended; commands beyond them get the outermost walk."""
        frames = self.joints.shape[3]
        frame = (phase * frames).round().long() % frames
        lower, share = [], []
        for i, axis in enumerate(self.axes):
            value = command[:, i].clamp(axis[0], axis[-1])
            low = (torch.searchsorted(axis, value.contiguous(), right=True) - 1).clamp(0, len(axis) - 2)
            lower.append(low)
            share.append((value - axis[low]) / (axis[low + 1] - axis[low]))
        joints = 0.0
        for corner in range(8):
            index, weight = [], 1.0
            for i in range(3):
                up = (corner >> i) & 1
                index.append(lower[i] + up)
                weight = weight * (share[i] if up else 1.0 - share[i])
            joints = joints + weight[:, None] * self.joints[index[0], index[1], index[2], frame]
        # the timing is the same for every command
        return joints, self.contacts[0, 0, 0, frame]
