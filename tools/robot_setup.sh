#!/usr/bin/env bash
# One-time robot setup for Monday. Run ON the robot from the copied repo: bash tools/robot_setup.sh
# Expects the XRoboToolkit .deb and .whl in ~ (see README "On the robot" for the scp line).
set -euo pipefail

# 1. Wi-Fi power save off for good. Measured 2026-11-20: ping 242 ms with it on, 13 ms off.
#    NetworkManager reads conf.d alphabetically and the last file wins; "wifi-..." sorts after
#    Ubuntu's "default-wifi-powersave-on.conf". 2 = disable.
#    A connection profile's own setting beats the global file, so set the active profile too.
IF=$(iw dev | awk '$1=="Interface"{print $2; exit}')
CON=$(nmcli -t -f NAME,DEVICE connection show --active | awk -F: -v d="$IF" '$2==d{print $1}')
printf '[connection]\nwifi.powersave = 2\n' | sudo tee /etc/NetworkManager/conf.d/wifi-powersave-off.conf >/dev/null
sudo nmcli connection modify "$CON" 802-11-wireless.powersave 2
sudo iw dev "$IF" set power_save off  # takes effect now; the two settings above cover reconnects and reboots
iw dev "$IF" get power_save

# 2. XRoboToolkit PC service (the headset app talks to this) and its Python SDK.
sudo apt install -y ~/XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb
python3 -m pip install --user ~/xrobotoolkit_sdk-1.1.0-cp310-abi3-manylinux_2_34_x86_64.whl

# 3. What teleop.run imports on the robot (stretch_body ships with the robot; pynput/mujoco are not needed).
python3 -c "import stretch_body, scipy, cv2, pyrealsense2, xrobotoolkit_sdk; print('imports OK')"
