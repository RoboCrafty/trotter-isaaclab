"""A black box for the Raspberry Pi, to find out why it dies. Needs no sudo.

    python3 scripts/pi/blackbox.py --install   # start now, and at every boot (crontab)
    python3 scripts/pi/blackbox.py --show      # after a crash: how the boot before this one ended

One file per boot in ~/blackbox/: how the Pi was reset, then the 5 V supply (whenever it moves, and once a second)
and every kernel message, each forced onto the SD card at once, so that the file ends where the power did.
"""

import argparse
import fcntl
import glob
import os
import subprocess
import sys
import threading
import time

FOLDER = os.path.expanduser("~/blackbox")
KEEP = 30  # boots


def command(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=2, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"({error.__class__.__name__})"


def reset_record():
    """What the firmware says about how this boot started."""
    out = [command("vcgencmd", "get_rsts"), command("vcgencmd", "get_throttled")]
    for path in glob.glob("/proc/device-tree/chosen/power/power_reset"):
        with open(path, "rb") as file:
            out.append("power_reset=0x" + file.read().hex())
    return " ".join(out)


def record():
    os.makedirs(FOLDER, exist_ok=True)
    lock = open(os.path.join(FOLDER, "lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return  # already running
    for old in sorted(glob.glob(os.path.join(FOLDER, "boot_*.log")))[:-KEEP]:
        os.remove(old)
    with open("/proc/sys/kernel/random/boot_id") as file:
        boot = file.read().split("-")[0]
    # numbered, not dated: the clock is often wrong until the network sets it
    numbers = [int(os.path.basename(p).split("_")[1]) for p in glob.glob(os.path.join(FOLDER, "boot_*.log"))]
    log = open(os.path.join(FOLDER, f"boot_{max(numbers, default=0) + 1:05d}_{boot}.log"), "a")
    writing = threading.Lock()

    def write(text):
        with open("/proc/uptime") as file:
            uptime = file.read().split()[0]
        with writing:
            log.write(f"{time.strftime('%m-%d %H:%M:%S')} up {uptime}s  {text}\n")
            log.flush()
            os.fsync(log.fileno())

    def kernel():
        with subprocess.Popen(["journalctl", "-k", "-f", "-n", "40", "-o", "cat"], stdout=subprocess.PIPE,
                              text=True, errors="replace") as journal:
            for line in journal.stdout:
                write("kernel: " + line.rstrip())

    write("start: " + reset_record())
    threading.Thread(target=kernel, daemon=True).start()
    volts, written, flags, checked = 0.0, 0.0, "", 0.0
    while True:
        now = time.monotonic()
        reply = command("vcgencmd", "pmic_read_adc", "EXT5V_V")
        try:
            value = float(reply.split("=")[1].rstrip("V"))
        except (IndexError, ValueError):
            value = 0.0
        if now - checked >= 1.0:
            new, checked = command("vcgencmd", "get_throttled"), now
            if new != flags:
                flags = new
                write(flags)
        if abs(value - volts) >= 0.03 or now - written >= 1.0:
            volts, written = value, now
            write(f"5V {value:.3f}")
        time.sleep(0.1)


def install():
    script = os.path.abspath(__file__)
    line = f"@reboot {sys.executable} {script}"
    current = subprocess.run(["crontab", "-l"], capture_output=True, text=True).stdout.splitlines()
    kept = [entry for entry in current if "blackbox.py" not in entry]
    subprocess.run(["crontab", "-"], input="\n".join([*kept, line]) + "\n", text=True, check=True)
    subprocess.Popen([sys.executable, script], start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Recording to {FOLDER}, now and at every boot.")


def show():
    logs = sorted(glob.glob(os.path.join(FOLDER, "boot_*.log")))
    if len(logs) < 2:
        sys.exit("No earlier boot recorded yet.")
    for title, path, count in (("how the boot before ended", logs[-2], 25), ("how this boot started", logs[-1], 3)):
        with open(path, errors="replace") as file:
            lines = file.read().replace("\x00", "").splitlines()
        print(f"--- {title}: {os.path.basename(path)}")
        print("\n".join(lines[-count:] if count > 3 else lines[:count]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if a.install:
        install()
    elif a.show:
        show()
    else:
        record()
