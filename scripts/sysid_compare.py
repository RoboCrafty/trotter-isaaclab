# SPDX-License-Identifier: BSD-3-Clause

"""Compare a real servo log with its simulated replay (output of ``sysid_replay.py``). Runs anywhere with
numpy, pandas and matplotlib; it does not need Isaac Lab.

    python scripts/sysid_compare.py --real sine_2026-11-28_22-52-47.csv --sim sim_sine.npz --out_dir sysid_plots

Writes three pictures: time traces of the three amplitude blocks, gain and lag against frequency, and
torque / speed / IMU.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

JOINTS = ["thigh_left", "hip_left", "knee_left", "thigh_right", "hip_right", "knee_right"]
DT = 0.01


def load(real_path, sim_path):
    real = pd.read_csv(real_path)
    sim = np.load(sim_path)
    t = sim["t"]
    out = {"t": t, "cmd": np.rad2deg(sim["cmd"]), "sim": np.rad2deg(sim["q"]), "sim_qd": sim["qd"], "sim_tau": sim["torque"]}
    out["real"] = np.stack([np.interp(t, real.t_read, real[f"meas_{j}"]) for j in JOINTS], axis=1)
    out["real_speed"] = np.stack([np.interp(t, real.t_read, real[f"speed_{j}"]) for j in JOINTS], axis=1)
    out["real_current"] = np.stack([np.interp(t, real.t_read, real[f"current_{j}"]) for j in JOINTS], axis=1)
    out["real_torque"] = np.stack([np.interp(t, real.t_read, real[f"torque_{j}"]) for j in JOINTS], axis=1)
    imu_cols = ["gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"]
    out["real_imu"] = real[imu_cols].values if "gyro_x" in real else None
    out["real_imu_t"] = real.t_read.values
    out["sim_imu"] = np.concatenate([sim["gyro"], sim["acc"]], axis=1)
    return out


def window_response(t, cmd, meas, win=2.0, hop=1.0):
    """Per window: dominant command frequency, command amplitude, gain meas/cmd and lag [ms] of meas behind cmd."""
    rows = []
    n = int(win / DT)
    for s in range(0, len(t) - n, int(hop / DT)):
        c, m = cmd[s : s + n], meas[s : s + n]
        c0, m0 = c - c.mean(), m - m.mean()
        amp = (c0.max() - c0.min()) / 2
        if amp < 3:  # idle
            continue
        spec = np.abs(np.fft.rfft(c0 * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, DT)
        k = spec[1:].argmax() + 1
        f = freqs[k]
        gain = (m0.max() - m0.min()) / (c0.max() - c0.min())
        # phase from the FFT bin of the dominant frequency
        mf = np.fft.rfft(m0 * np.hanning(n))[k]
        cf = np.fft.rfft(c0 * np.hanning(n))[k]
        phase = np.angle(mf / cf)  # negative = lags
        rows.append((f, amp, gain, -phase / (2 * np.pi * f) * 1000.0))
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--out_dir", default="sysid_plots")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    d = load(a.real, a.sim)
    t = d["t"]

    # 1. time traces: one window per block for a thigh, a hip and a knee
    wins = [(2.0, 6.0, "±20°, slow"), (8.0, 12.0, "±40°"), (33.0, 37.0, "±40°, later"), (47.0, 50.0, "±20° fast"), (55.5, 59.5, "±80°")]
    fig, ax = plt.subplots(3, len(wins), figsize=(20, 9))
    for r, jn in enumerate(["thigh_left", "hip_left", "knee_left"]):
        j = JOINTS.index(jn)
        for c, (t0, t1, name) in enumerate(wins):
            m = (t >= t0) & (t <= t1)
            ax[r, c].plot(t[m], d["cmd"][m, j], "k", lw=1, label="command")
            ax[r, c].plot(t[m], d["real"][m, j], lw=1.2, label="real")
            ax[r, c].plot(t[m], d["sim"][m, j], lw=1.2, label="sim")
            ax[r, c].set_title(f"{jn}: {name}", fontsize=9)
    ax[0, 0].legend()
    for x in ax[-1]:
        x.set_xlabel("time [s]")
    ax[1, 0].set_ylabel("angle [deg]")
    plt.tight_layout()
    plt.savefig(f"{a.out_dir}/1_traces.png", dpi=80)
    plt.close()

    # 2. gain and lag against frequency
    fig, ax = plt.subplots(2, 3, figsize=(18, 8), sharex=True)
    for col, grp in enumerate(["thigh", "hip", "knee"]):
        js = [i for i, n in enumerate(JOINTS) if n.startswith(grp)]
        for src, colr in (("real", "C0"), ("sim", "C1")):
            data = np.concatenate([window_response(t, d["cmd"][:, i], d[src][:, i]) for i in js])
            for amp, mk in ((20, "o"), (40, "s"), (80, "^")):
                sel = np.abs(data[:, 1] - amp) < 8
                ax[0, col].scatter(data[sel, 0], data[sel, 2], c=colr, marker=mk, s=18, alpha=0.7, label=f"{src} ±{amp}°")
                ax[1, col].scatter(data[sel, 0], data[sel, 3], c=colr, marker=mk, s=18, alpha=0.7)
        ax[0, col].set_title(grp)
        ax[0, col].set_ylabel("gain (measured / commanded amplitude)")
        ax[1, col].set_ylabel("lag behind command [ms]")
        ax[1, col].set_xlabel("command frequency [Hz]")
        ax[0, col].set_xscale("log")
        ax[0, col].axhline(1, c="grey", lw=0.5)
    ax[0, 0].legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{a.out_dir}/2_gain_lag.png", dpi=80)
    plt.close()

    # 3. speed, torque, IMU
    fig, ax = plt.subplots(3, 2, figsize=(18, 11))
    m = (t >= 55.5) & (t <= 58.5)
    for i, jn in enumerate(["thigh_left", "knee_left"]):
        j = JOINTS.index(jn)
        ax[0, i].plot(t[m], np.abs(d["real_speed"][m, j]), label="real |speed| (servo report)")
        ax[0, i].plot(t[m], np.abs(d["sim_qd"][m, j]), label="sim |joint speed|")
        ax[0, i].set_title(f"{jn} speed [rad/s], ±80° block")
        ax[1, i].plot(t[m], np.abs(d["real_torque"][m, j]), label="real 'torque' column (unit unknown)")
        ax[1, i].plot(t[m], np.abs(d["sim_tau"][m, j]), label="sim applied torque [N·m]")
        ax[1, i].set_title(f"{jn} torque, ±80° block")
        ax[0, i].legend(fontsize=8)
        ax[1, i].legend(fontsize=8)
    names = ["gyro x", "gyro y", "gyro z", "acc x", "acc y", "acc z"]
    quiet = (t >= 0.0) & (t < 1.0)
    if d["real_imu"] is not None:
        qm = d["real_imu_t"] < 1.0
        txt = []
        for k, n in enumerate(names):
            txt.append(f"{n}: real std {d['real_imu'][qm, k].std():.4f}   sim std {d['sim_imu'][quiet, k].std():.4f}")
        ax[2, 0].axis("off")
        ax[2, 0].text(0, 0.5, "IMU spread, first second (robot still)\n" + "\n".join(txt), family="monospace", fontsize=11)
        k = 0
        ax[2, 1].plot(t[m], np.interp(t[m], d["real_imu_t"], d["real_imu"][:, 0]), label="real gyro x")
        ax[2, 1].plot(t[m], d["sim_imu"][m, 0], label="sim gyro x")
        ax[2, 1].legend()
        ax[2, 1].set_title("gyro x, ±80° block (hanging, base pinned in sim)")
    plt.tight_layout()
    plt.savefig(f"{a.out_dir}/3_speed_torque_imu.png", dpi=80)
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()
