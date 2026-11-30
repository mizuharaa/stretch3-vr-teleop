"""Stretch 3 RealSense cameras for recording. Robot only; untested on hardware as of 2026-11-21.

D405 on the gripper = "wrist", D435i on the head = "head". Each camera runs in its own thread and
keeps only its newest frame, so the 30 Hz control loop never waits on a camera.
"""

import threading
import time

import numpy as np
import pyrealsense2 as rs

NAMES = {"D405": "wrist", "D435I": "head"}
SIZES = {"D405": (480, 270), "D435I": (424, 240)}  # the sizes Web Teleop streams; small keeps USB and disk light


class RealSense:
    def __init__(self) -> None:
        self.latest: dict[str, np.ndarray] = {}
        self.pipes = []
        for dev in rs.context().query_devices():
            model = next((m for m in NAMES if m in dev.get_info(rs.camera_info.name).upper()), None)
            if model is None:
                continue
            cfg = rs.config()
            cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
            cfg.enable_stream(rs.stream.color, *SIZES[model], rs.format.bgr8, 30)
            pipe = rs.pipeline()
            pipe.start(cfg)
            self.pipes.append(pipe)
            threading.Thread(target=self._grab, args=(pipe, NAMES[model]), daemon=True).start()
        deadline = time.monotonic() + 5.0
        while len(self.latest) < len(self.pipes) or not self.pipes:
            if time.monotonic() > deadline:
                self.stop()
                raise SystemExit(f"cameras: expected D405 + D435i, got frames from {sorted(self.latest)}")
            time.sleep(0.05)

    def _grab(self, pipe, name: str) -> None:
        while True:
            try:
                frame = pipe.wait_for_frames().get_color_frame()
            except RuntimeError:  # pipeline stopped
                return
            self.latest[name] = np.asanyarray(frame.get_data()).copy()

    def images(self) -> dict[str, np.ndarray]:
        return dict(self.latest)

    def stop(self) -> None:
        for p in self.pipes:
            p.stop()
