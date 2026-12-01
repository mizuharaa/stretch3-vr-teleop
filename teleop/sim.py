"""MuJoCo backend. The real-robot backend (teleop/robot.py) offers the same four methods."""

import os
import platform
import time

# WSL's OpenGL falls back to llvmpipe (CPU) and the viewer crawls; route it through the GPU via D3D12.
# Measured 2026-11-23: render warnings stopped and the loop held 30 Hz.
if "microsoft" in platform.release().lower():
    os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
    os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")  # else the integrated AMD GPU

from stretch_mujoco import StretchMujocoSimulator
from stretch_mujoco.enums.stretch_cameras import StretchCameras

from teleop.state import LIMITS, Command

CAMERAS = {StretchCameras.cam_d405_rgb: "wrist", StretchCameras.cam_d435i_rgb: "head"}  # same names as cameras.py


class SimRobot:
    def __init__(self, headless: bool = False, cameras: bool = False, model=None) -> None:
        self.cameras = cameras
        self.sim = StretchMujocoSimulator(model=model, cameras_to_use=list(CAMERAS) if cameras else [])
        self.sim.start(headless=headless)
        deadline = time.monotonic() + 20.0
        while cameras and len(self.images()) < len(CAMERAS):  # first render takes a moment
            if time.monotonic() > deadline:
                raise SystemExit("sim cameras gave no frames in 20 s")
            time.sleep(0.1)

    def positions(self) -> dict[str, float]:
        s = self.sim.pull_status()
        return {j: s[j].pos for j in LIMITS}

    def images(self) -> dict:
        """BGR uint8 frames by camera name; empty when cameras are off."""
        if not self.cameras:
            return {}
        data, out = self.sim.pull_camera_data(), {}
        for cam, name in CAMERAS.items():
            try:
                out[name] = data.get_camera_data(cam)
            except ValueError:  # not rendered yet
                pass
        return out

    def send(self, cmd: Command) -> None:
        for joint, target in cmd.targets.items():
            self.sim.move_to(joint, target)
        self.sim.set_base_velocity(cmd.base_v, cmd.base_w)

    def stop(self) -> None:
        self.sim.set_base_velocity(0.0, 0.0)
        self.sim.stop()
