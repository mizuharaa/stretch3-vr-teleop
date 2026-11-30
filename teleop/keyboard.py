"""Keyboard stand-in for the Quest, so the pipeline runs without a headset.

Keep the terminal focused (the MuJoCo window uses Space and other keys itself).
  Left Shift (hold) = grip / deadman     F (hold) = trigger, close gripper
  W A S D = left stick (base)            arrow keys = right stick (lift, arm / wrist)
  P = A button (pause/resume; starts paused)
  B = B button (wrist mode)              Tab = right stick click (switch joystick/pose)
  X = X button (record / save)           Y = Y button (discard recording)
  Fake hand for pose mode: I/K forward/back, J/L left/right, U/O up/down, Q/E twist left/right
  Esc = quit
The hook is global: keys count in any window, and after a lock screen or admin prompt Windows can
drop a key release. If the grip seems stuck on, tap Left Shift again.
"""

import math

from pynput import keyboard

from teleop.state import Controller

HAND_SPEED = 0.2  # m/s of fake hand motion per held key
TWIST_SPEED = 0.8  # rad/s


class Keyboard:
    def __init__(self) -> None:
        self.down: set[str] = set()
        self.quit = False
        self.pos = [0.0, 1.0, 0.0]
        self.yaw = 0.0
        self._listener = keyboard.Listener(on_press=self._press, on_release=self._release)
        self._listener.start()

    @staticmethod
    def _name(key) -> str:
        return key.char.lower() if getattr(key, "char", None) else str(key).removeprefix("Key.")

    def _press(self, key) -> None:
        name = self._name(key)
        self.down.add(name)
        self.quit |= name == "esc"

    def _release(self, key) -> None:
        self.down.discard(self._name(key))

    def _axis(self, neg: str, pos: str) -> float:
        return float(pos in self.down) - float(neg in self.down)

    def read(self, dt: float) -> Controller:
        self.pos[0] += self._axis("j", "l") * HAND_SPEED * dt
        self.pos[1] += self._axis("o", "u") * HAND_SPEED * dt
        self.pos[2] += self._axis("i", "k") * HAND_SPEED * dt  # forward is -z
        self.yaw += self._axis("e", "q") * TWIST_SPEED * dt
        return Controller(
            left_stick=(self._axis("a", "d"), self._axis("s", "w")),
            right_stick=(self._axis("left", "right"), self._axis("down", "up")),
            right_trigger=float("f" in self.down),
            right_grip=float("shift" in self.down),
            a="p" in self.down,
            b="b" in self.down,
            x="x" in self.down,
            y="y" in self.down,
            right_stick_click="tab" in self.down,
            right_pos=tuple(self.pos),
            right_quat=(0.0, math.sin(self.yaw / 2), 0.0, math.cos(self.yaw / 2)),
        )

    def close(self) -> None:
        self._listener.stop()
