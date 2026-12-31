#!/bin/bash
# Pair the PS4 controller with the Pi, once. After that, pressing PS reconnects it, also after a reboot.
#
#   1. Hold Share + PS until the light bar flashes quickly.
#   2. bash scripts/pi/pair_gamepad.sh
#
# Pairing it with another computer (the Mac) makes it forget the Pi: run this again then.
set -u
bluetoothctl power on >/dev/null
# Forget any old entry (its keys are stale after pairing elsewhere, or it was never bonded).
for mac in $(bluetoothctl devices | awk '/Wireless Controller/ {print $2}'); do
    bluetoothctl remove "$mac" >/dev/null
done
echo "Scanning for 15 s (controller flashing?)..."
bluetoothctl --timeout 15 scan on >/dev/null
mac=$(bluetoothctl devices | awk '/Wireless Controller/ {print $2; exit}')
if [ -z "$mac" ]; then
    echo "No controller found. Hold Share + PS until the light bar flashes quickly, then run again."
    exit 1
fi
echo "Found $mac, pairing..."
# One session, with an agent and the adapter pairable: without them no bond is stored, and the controller is
# turned away when it tries to reconnect.
{
    # trust first: the controller connects as soon as it is paired, and the Pi refuses one it doesn't trust yet
    # ("Access denied" in its log)
    echo "agent NoInputNoOutput"; echo "default-agent"; echo "pairable on"; echo "trust $mac"; sleep 1
    echo "pair $mac"; sleep 8
    echo "connect $mac"; sleep 5
    echo "quit"
} | bluetoothctl >/dev/null
# again, in case pairing reset it
bluetoothctl trust "$mac" >/dev/null
info=$(bluetoothctl info "$mac")
if grep -q "Bonded: yes" <<<"$info" && grep -q "Trusted: yes" <<<"$info"; then
    echo "Paired, stored and trusted. $(grep Connected <<<"$info" | tr -d '\t')"
    echo "If it says \"Connected: no\", press PS once."
else
    echo "Pairing did not stick (not bonded or not trusted). Put the controller in pairing mode and run this again."
    exit 1
fi
