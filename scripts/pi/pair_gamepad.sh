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
    echo "agent NoInputNoOutput"; echo "default-agent"; echo "pairable on"
    echo "pair $mac"; sleep 8
    echo "trust $mac"; echo "connect $mac"; sleep 5
    echo "quit"
} | bluetoothctl >/dev/null
if bluetoothctl info "$mac" | grep -q "Bonded: yes"; then
    echo "Paired and stored. $(bluetoothctl info "$mac" | grep Connected | tr -d '\t')"
else
    echo "Pairing did not stick (not bonded). Put the controller in pairing mode and run this again."
    exit 1
fi
