# SPDX-License-Identifier: BSD-3-Clause

"""Export the actor of an rsl_rl checkpoint to a numpy-only .npz for the Raspberry Pi (scripts/pi_policy.py).

    python scripts/export_policy_npz.py logs/.../model_27000.pt policies/trotter_posture2_model_27000/model_27000.npz

Needs torch and numpy only (not Isaac Lab). The observation normalisation ((x - mean) / (std + eps)) is folded into
the first layer, so the Pi runs a plain MLP: ELU hidden layers, linear output. The result is checked against the
torch actor on random inputs before it is saved.
"""

import argparse
import json
import os

import numpy as np
import torch

# Actor observations per step, as in TrotterPolicyObsCfg (env_cfg.py): the layout the Pi must build. Terms marked
# True are given with their history (the last readings, oldest first).
TERMS = [("imu_ang_vel", 3, True), ("imu_lin_acc", 3, True), ("command", 3, False),
         ("joint_pos", 6, True), ("joint_vel", 6, True), ("actions", 6, True)]
# Joint order of the robot in the simulation (robot.joint_names), which is the order of joint_pos/joint_vel/actions.
JOINTS = ["thigh_right", "hip_right", "knee_right", "thigh_left", "hip_left", "knee_left"]
ACTION_SCALE = 0.25  # target = ACTION_SCALE * action [rad] around the standing pose (all joints 0)
POLICY_DT = 0.02  # decimation 4 x 0.005 s
NORM_EPS = 1.0e-2  # rsl_rl EmpiricalNormalization
CLIP_ACTIONS = 4.0  # as in rsl_rl_ppo_cfg.py; the Pi limits its outputs to this


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = os.path.join(REPO, "src", "trotter_isaaclab", "tasks", "velocity", "config", "trotter",
                         "reference_walk.npz")


def saved_setting(checkpoint, key):
    """The value of ``key`` in the run's saved settings (the first one), or None."""
    folder = os.path.dirname(os.path.abspath(checkpoint))
    for path in (os.path.join(folder, "params", "env.yaml"), os.path.join(folder, "env.yaml")):
        if os.path.exists(path):
            with open(path) as file:
                for line in file:
                    name, _, value = line.strip().partition(":")
                    if name == key:
                        return value.strip()
    return None


def gait_of(checkpoint):
    """For a policy trained with the gait clock: what the robot needs to make the same clock."""
    if saved_setting(checkpoint, "gait_clock") is None:
        return None
    table = np.load(REFERENCE)
    return {"cycle": float(saved_setting(checkpoint, "gait_cycle")),
            "moving_threshold": float(saved_setting(checkpoint, "moving_threshold")),
            "max_command": [float(table[axis].max()) for axis in ("forward", "left", "turn")]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    a = ap.parse_args()

    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean = state["obs_normalizer._mean"].squeeze(0).double().numpy()
    std = state["obs_normalizer._std"].squeeze(0).double().numpy()
    layers = sorted({int(k.split(".")[1]) for k in state if k.startswith("mlp.")})
    w = [state[f"mlp.{i}.weight"].double().numpy() for i in layers]
    b = [state[f"mlp.{i}.bias"].double().numpy() for i in layers]
    gait = gait_of(a.checkpoint)
    terms = TERMS + [("gait_clock", 2, False)] if gait else TERMS
    # the history length follows from the checkpoint's input size
    inputs = w[0].shape[1]
    with_history = sum(size for _, size, repeated in terms if repeated)
    history = (inputs - sum(size for _, size, repeated in terms if not repeated)) // with_history
    layout = [[name, size, history if repeated else 1] for name, size, repeated in terms]
    assert inputs == sum(d * h for _, d, h in layout), (inputs, layout)

    scale = 1.0 / (std + NORM_EPS)
    b[0] = b[0] - w[0] @ (mean * scale)  # W (x - mean) * scale + b  =  (W * scale) x + (b - W (mean * scale))
    w[0] = w[0] * scale

    meta = {"checkpoint": os.path.basename(a.checkpoint), "n_layers": len(w), "activation": "elu",
            "clip_actions": CLIP_ACTIONS, "joints": JOINTS, "layout": layout, "action_scale": ACTION_SCALE,
            "policy_dt": POLICY_DT, "tilt": saved_setting(a.checkpoint, "tilt") == "true", "gait": gait,
            "note": "Isaac Lab / rsl_rl, obs normalisation folded into layer 0"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, meta=json.dumps(meta), **{f"w{i}": x.astype(np.float32) for i, x in enumerate(w)},
             **{f"b{i}": x.astype(np.float32) for i, x in enumerate(b)})

    # check against the torch actor (normaliser + MLP, as rsl_rl runs it)
    x = torch.randn(256, w[0].shape[1]) * 2.0
    h = (x - state["obs_normalizer._mean"]) / (state["obs_normalizer._std"] + NORM_EPS)
    for k, i in enumerate(layers):
        h = h @ state[f"mlp.{i}.weight"].T + state[f"mlp.{i}.bias"]
        if k < len(layers) - 1:
            h = torch.nn.functional.elu(h)
    saved = np.load(a.out)
    y = x.numpy().astype(np.float32)
    for k in range(len(w)):
        y = y @ saved[f"w{k}"].T + saved[f"b{k}"]
        if k < len(w) - 1:
            y = np.where(y > 0, y, np.expm1(np.minimum(y, 0)))
    err = float(np.abs(y - h.numpy()).max())
    print(f"saved {a.out}; max difference to the torch actor: {err:.2e}")
    assert err < 1e-3, "export does not match the torch actor"


if __name__ == "__main__":
    main()
