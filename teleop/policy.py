"""Run a learned policy's actions on our backends: key mapping, the parked base, and the real-robot gate.

tools/policy_client.py plugs these into LeRobot's async RobotClient; this file has no LeRobot or torch.
The two safety decisions, limit_action and stop_reason, are Daniel's and still TODO(daniel) stubs. Until
both are written, open_backend refuses to build the real robot; sim and fake fall back to state.clamp and
skip the stop check, with one warning each.
"""

import warnings
from collections.abc import Callable

import cv2

from teleop.joystick import ARM_SPEED, LIFT_SPEED, WRIST_SPEED
from teleop.record import STATE_NAMES
from teleop.state import LIMITS, Command, clamp

OBS_KEYS = [f"{j}.pos" for j in STATE_NAMES]  # LeRobot's "<motor>.pos" naming, in the order we record
ACTION_KEYS = OBS_KEYS + ["base_v", "base_w"]  # == record.ACTION_NAMES: the order policies are trained on

# PLACEHOLDERS for Daniel to choose: the joystick's full-stick speeds and a gap of 6 ticks at 30 Hz.
MAX_SPEED = {"lift": LIFT_SPEED, "arm": ARM_SPEED, "wrist_yaw": WRIST_SPEED, "wrist_pitch": WRIST_SPEED}
MAX_GAP_S = 0.2


def limit_action(
    targets: dict[str, float], now: dict[str, float], prev: dict[str, float] | None, dt: float | None
) -> dict[str, float]:
    """TODO(daniel): bound one policy target before it reaches a backend.

    Inputs: targets = joint -> target from the policy; now = joint -> measured position; prev = the
    targets sent for the previous action (None for the first); dt = seconds since that action reached
    the adapter (None when prev is None).
    Output: joint -> bounded target, same keys as targets.

    Valid domain (what the tests use): keys from STATE_NAMES; finite targets; now inside LIMITS; prev
    None, or inside LIMITS and within MAX_LEAD of now; 0 < dt <= 0.1, or None when prev is None. In that
    domain every bound can hold at once, because prev (or now) already meets them all.
    Invariants in the domain:
      - every output inside LIMITS;
      - |out - now| <= MAX_LEAD[j] for lift, arm, wrist_yaw, wrist_pitch;
      - with prev, |out - prev| <= MAX_SPEED[j] * dt for those four joints; with prev None no speed bound;
      - a target that already meets every bound comes back unchanged.
    A NaN or inf target either raises ValueError or yields finite outputs inside LIMITS (Daniel's choice).

    Daniel's decisions, with NO test yet: now outside LIMITS; prev far from now; dt <= 0 or NaN;
    unknown joint names; and which bound wins when they cannot all hold.
    """
    raise NotImplementedError("TODO(daniel)")


def stop_reason(now: dict[str, float], targets: dict[str, float], dt: float | None) -> str | None:
    """TODO(daniel): decide whether the policy run must stop before this action is sent.

    Inputs: now = joint -> measured position; targets = joint -> the policy's raw target; dt = seconds
    since the previous action reached the adapter (time.monotonic), None for the first action.
    Output: a non-empty reason to stop, or None to go on.
    Done means: dt > MAX_GAP_S gives a reason; a NaN in now gives a reason; nominal input (dt None or
    small) gives None.

    What this cannot see: chunk age (the stock RobotClient hands the adapter the action, never its
    timestamp) and an empty queue (no action arrives, so this is never called). A silent link needs a
    watchdog outside this function.
    """
    raise NotImplementedError("TODO(daniel)")


def observation(now: dict[str, float], images: dict, cameras: dict[str, str] | None = None) -> dict:
    """LeRobot observation: the five joint positions plus each BGR frame as RGB (datasets store RGB).
    cameras renames ours to the checkpoint's names, e.g. {"wrist": "camera1", "head": "camera2"}."""
    obs = {f"{j}.pos": float(now[j]) for j in STATE_NAMES}
    for name, img in images.items():
        obs[(cameras or {}).get(name, name)] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return obs


def joint_targets(action: dict[str, float]) -> dict[str, float]:
    return {j: float(action[f"{j}.pos"]) for j in STATE_NAMES}


def command(
    action: dict[str, float], now: dict[str, float], prev: dict[str, float] | None, dt: float | None, kind: str
) -> Command:
    """The Command for one policy action. The base is ALWAYS parked: a 50-step chunk at 30 Hz is ~1.7 s open
    loop, so base_v/base_w from the policy are dropped (a scope rule of this phase; Daniel can lift it)."""
    targets = joint_targets(action)
    try:
        targets = limit_action(targets, now, prev, dt)
    except NotImplementedError:
        if kind == "real":
            raise
        warnings.warn("limit_action is TODO(daniel): sim/fake fall back to state.clamp")
        targets = clamp(targets)
    return Command(targets, base_v=0.0, base_w=0.0)


def require_core() -> None:
    """Refuse to go on (SystemExit) while either CORE stub still raises NotImplementedError."""
    now = {j: (lo + hi) / 2 for j, (lo, hi) in LIMITS.items()}
    probes = {
        "limit_action": lambda: limit_action(dict(now), now, None, None),
        "stop_reason": lambda: stop_reason(now, dict(now), None),
    }
    missing = []
    for name, probe in probes.items():
        try:
            probe()
        except NotImplementedError:
            missing.append(name)
    if missing:
        raise SystemExit(f"real robot refused: TODO(daniel) {', '.join(missing)} in teleop/policy.py")


def open_backend(kind: str, make: Callable):
    """The one place a policy run builds its backend. RealRobot starts the hardware in __init__, so the gate
    sits here, before make() is called, not at the first action."""
    if kind == "real":
        require_core()
    return make()


SIM_GONE = (ConnectionError, EOFError)  # what stretch_mujoco raises once it has shut itself down


def park(backend, kind: str) -> None:
    """backend.stop() at the end of a run. A real console Ctrl-C (or Ctrl-Break) also reaches the sim's own
    process and stretch_mujoco's handler, so the sim may already have shut itself down: its stop() then raises
    ConnectionError (or EOFError from a dead proxy). That is tolerated for the sim only; real and fake raise."""
    try:
        backend.stop()
    except SIM_GONE as e:
        if kind != "sim":
            raise
        print(f"sim had already shut itself down: {e!r}")


def act(backend, kind: str, action: dict[str, float], prev: dict[str, float] | None, dt: float | None):
    """Send one policy action, or park and raise SystemExit when stop_reason gives a reason.
    Returns the targets sent, which the caller passes back as prev."""
    now = backend.positions()
    try:
        reason = stop_reason(now, joint_targets(action), dt)
    except NotImplementedError:
        if kind == "real":
            raise
        warnings.warn("stop_reason is TODO(daniel): sim/fake run without a stop check")
        reason = None
    if reason is not None:
        backend.stop()
        raise SystemExit("policy stopped: " + reason)
    cmd = command(action, now, prev, dt, kind)
    backend.send(cmd)
    return cmd.targets
