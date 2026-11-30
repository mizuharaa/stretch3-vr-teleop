"""Read the Quest 3 through XRoboToolkit. Needs the XRoboToolkit PC service running and the headset app connected.

The only file that knows about XRoboToolkit: if it misbehaves, swap this file for another reader
(e.g. NeuracoreAI/meta_quest_teleop) and nothing else changes.
"""

import time

import xrobotoolkit_sdk as xrt

from teleop.state import Controller

STALE_S = 0.2  # no new headset frame for this long = treat the grip as released


class Quest:
    quit = False

    def __init__(self) -> None:
        xrt.init()
        self._stamp = None
        self._fresh_at = time.monotonic()

    def read(self, dt: float) -> Controller:
        stamp = xrt.get_time_stamp_ns()  # assumed to advance with every headset frame; verify on the headset
        if stamp != self._stamp:
            self._stamp, self._fresh_at = stamp, time.monotonic()
        stale = time.monotonic() - self._fresh_at > STALE_S
        p = xrt.get_right_controller_pose()  # assumed [x, y, z, qx, qy, qz, qw]; verify on the headset
        return Controller(
            left_stick=tuple(xrt.get_left_axis()),
            right_stick=tuple(xrt.get_right_axis()),
            right_trigger=xrt.get_right_trigger(),
            right_grip=0.0 if stale else xrt.get_right_grip(),  # Wi-Fi drop must not leave the deadman held
            a=xrt.get_A_button(),
            b=xrt.get_B_button(),
            x=xrt.get_X_button(),
            y=xrt.get_Y_button(),
            right_stick_click=xrt.get_right_axis_click(),
            right_pos=tuple(p[:3]),
            right_quat=tuple(p[3:7]),
        )

    def close(self) -> None:
        xrt.close()
