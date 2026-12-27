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

# Order and size of the actor observations, as in TrotterPolicyObsCfg (env_cfg.py): the layout the Pi must build.
LAYOUT = [["imu_ang_vel", 3, 1], ["imu_lin_acc", 3, 1], ["command", 3, 1],
          ["joint_pos", 6, 1], ["joint_vel", 6, 1], ["actions", 6, 1]]
# Joint order of the robot in the simulation (robot.joint_names), which is the order of joint_pos/joint_vel/actions.
JOINTS = ["thigh_right", "hip_right", "knee_right", "thigh_left", "hip_left", "knee_left"]
ACTION_SCALE = 0.25  # target = ACTION_SCALE * action [rad] around the standing pose (all joints 0)
POLICY_DT = 0.02  # decimation 4 x 0.005 s
NORM_EPS = 1.0e-2  # rsl_rl EmpiricalNormalization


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
    assert w[0].shape[1] == sum(d * h for _, d, h in LAYOUT), (w[0].shape, LAYOUT)

    scale = 1.0 / (std + NORM_EPS)
    b[0] = b[0] - w[0] @ (mean * scale)  # W (x - mean) * scale + b  =  (W * scale) x + (b - W (mean * scale))
    w[0] = w[0] * scale

    meta = {"checkpoint": os.path.basename(a.checkpoint), "n_layers": len(w), "activation": "elu",
            "clip_actions": None, "joints": JOINTS, "layout": LAYOUT, "action_scale": ACTION_SCALE,
            "policy_dt": POLICY_DT, "note": "Isaac Lab / rsl_rl, obs normalisation folded into layer 0"}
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
