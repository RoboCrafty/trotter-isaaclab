"""No policy: move both thighs one small step and back, twice, and record the IMU and joints.

    python3 scripts/pi/step_test.py      # the robot moves: hang or hold it first

Shows how the body and IMU react to a single move, with nothing reacting to the readings. Writes
~/servo_logs/step_<time>.csv (base frame, one row per IMU sample) and goes limp at the end.
"""

import csv
import os
import time

import numpy as np
from pi_policy import ACCEL_REG, NAMES, TORQUE_ENABLE, load_imu_rotation, sync_write_targets
from servo_angles import JOINTS, open_port, read_state, torque_off, write_reg

STEP = 5.0  # [deg]

port = open_port()
rot = load_imu_rotation()
path = os.path.expanduser(time.strftime("~/servo_logs/step_%Y-%m-%d_%H-%M-%S.csv"))
os.makedirs(os.path.dirname(path), exist_ok=True)
rows, last_seq = [], -1
try:
    state = read_state(port)
    start = np.array([state[n]["angle"] for n in NAMES])
    for n in NAMES:
        write_reg(port, JOINTS[n]["id"], ACCEL_REG, 0)
    sync_write_targets(port, start)
    for n in NAMES:
        write_reg(port, JOINTS[n]["id"], TORQUE_ENABLE, 1)
    for f in np.linspace(0, 1, 75):  # to the standing pose over 1.5 s
        sync_write_targets(port, start * (1 - f))
        time.sleep(0.02)
    time.sleep(2.0)

    for thigh, seconds in [(0, 1.0), (STEP, 1.5), (0, 1.5), (STEP, 1.5), (0, 1.5)]:
        target = np.array([thigh if n.startswith("thigh") else 0.0 for n in NAMES])
        sync_write_targets(port, target)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            state = read_state(port)
            q = [state[n]["angle"] if state[n] else "" for n in NAMES]
            for s in list(port.imu)[-20:]:
                if s["seq"] > last_seq and s["ok"]:
                    last_seq = s["seq"]
                    rows.append([round(s["t"], 4), thigh, *q,
                                 *(rot @ np.array(s["gyro"])).round(4), *(rot @ np.array(s["accel"])).round(3)])
            time.sleep(0.003)
finally:
    torque_off(port)
    with open(path, "w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["t", "thigh_target", *NAMES, "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"])
        log.writerows(rows)
    print(f"Limp. {len(rows)} samples in {path}")
