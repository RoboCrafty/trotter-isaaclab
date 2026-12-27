"""Record the raw IMU to ~/servo_logs/imu_<time>_<label>.csv until Ctrl+C.

    python3 scripts/pi/record_imu.py hand

It only reads the IMU and never touches the servos. Close anything else that reads the IMU first (servo_web.py,
pi_policy.py): two programs reading it at once garble each other's samples. Samples are in the chip's own axes:
gyro in rad/s, accelerometer in m/s^2, 200 per second.
"""

import csv
import os
import sys
import time

from pi_imu import PiImu

label = sys.argv[1] if len(sys.argv) > 1 else "test"
imu = PiImu()
os.makedirs(os.path.expanduser("~/servo_logs"), exist_ok=True)
path = os.path.expanduser(time.strftime(f"~/servo_logs/imu_%Y-%m-%d_%H-%M-%S_{label}.csv"))
print(f"Recording to {path}. Ctrl+C stops.")
with open(path, "w", newline="") as f:
    log = csv.writer(f)
    log.writerow(["t", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z"])
    last_seq, second = -1, []
    try:
        while True:
            time.sleep(0.05)
            for s in list(imu.imu):
                if s["seq"] > last_seq and s["ok"]:
                    last_seq = s["seq"]
                    log.writerow([round(s["t"], 4), *(round(v, 4) for v in (*s["gyro"], *s["accel"]))])
                    second.append(s)
            if len(second) >= 200:  # once a second, show the largest readings
                gyro = max(abs(v) for s in second for v in s["gyro"])
                accel = [sum(v * v for v in s["accel"]) ** 0.5 for s in second]
                print(f"gyro up to {gyro:5.2f} rad/s   accel size {min(accel):5.1f} to {max(accel):5.1f} m/s^2")
                second = []
    except KeyboardInterrupt:
        print(f"\nSaved {path}")
