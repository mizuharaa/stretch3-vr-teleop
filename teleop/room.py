"""A MuJoCo hospital room for Stretch with three nursing tasks, their success checks, and an in-process sim.

Robot frame at the start: the base faces +x and the arm reaches out along -y, so every task is laid out on
the -y side of where the base parks. All furniture and item sizes below are estimates of a typical hospital
room, not measurements of any real one. Whether each task is solvable from its start poses is not yet
validated: that needs teleop demos.

StretchMujocoSimulator runs physics in a child process and reports joints and base pose only (no object
poses, no reset), so success checking happens here in-process. The same scene also goes to that simulator
through build() for teleop (teleop.run --room).
"""

import math
from dataclasses import dataclass

import cv2
import mujoco
import numpy as np
from stretch_mujoco import config, utils

from teleop.sim import CAMERAS
from teleop.state import LIMITS, Command

# --- furniture: (centre xyz, half sizes xyz) of boxes, metres; estimates, not measured -----------------
CART = ((-0.25, -0.78, 0.40), (0.25, 0.20, 0.40))  # supply cart, top at 0.80, near edge at y = -0.58
TABLE = ((0.45, -0.78, 0.835), (0.40, 0.20, 0.015))  # overbed table top, top at 0.85, over the bed
TABLE_POST = ((0.80, -0.62, 0.41), (0.025, 0.025, 0.41))  # its column, beside the bed
BED = ((1.10, -1.20, 0.275), (1.00, 0.45, 0.275))  # mattress and frame, top at 0.55
ITEM_R, ITEM_HALF_H, ITEM_MASS = 0.03, 0.05, 0.1  # cylinder: a supply bottle

CART_TOP = CART[0][2] + CART[1][2]
TABLE_TOP = TABLE[0][2] + TABLE[1][2]
TABLE_RECT = (  # x0, x1, y0, y1 of the table top
    TABLE[0][0] - TABLE[1][0], TABLE[0][0] + TABLE[1][0], TABLE[0][1] - TABLE[1][1], TABLE[0][1] + TABLE[1][1]
)
FLOOR_Z = 0.0

# --- checker thresholds (choices, not measurements) ------------------------------------------------
CLEAR_M = 0.05  # fetch: item bottom this far above the cart top
GRASP_M = 0.05  # item centre this close to the grasp centre counts as held
# Gripper (our -0.376..0.56 range): held = commanded below EMPTY_MAX but reading strictly between the two,
# i.e. told to shut and kept open by the item. A probe with gravity off read 0.53 open, -0.056 closed on the
# 6 cm item and -0.24 closed on nothing (2026-11-30). The home pose reads and commands -0.064, inside the
# band, so the reading alone cannot tell "holding it" from "never closed"; the command can.
OPEN_MIN = 0.2
EMPTY_MAX = -0.15
EDGE_M = 0.03  # deliver: item centre at least this far inside the table-top edges
Z_TOL = 0.01  # deliver: item bottom within this of the table top
REST_V = 0.02  # deliver: item speed below this, m/s
RELEASE_M = 0.10  # deliver: grasp centre farther than this from the item (let go)
LIFT_M = 0.10  # floor: item bottom this far above the floor
HOLD_S = 1.0  # success() needs the check true on every tick for this long (sim seconds)
SETTLE_S = 2.0  # reset() steps this long toward the home pose before the clock starts; lift reads 0.588 after

ITEM_JITTER_M = 0.02  # seed moves the item up to this far in x and y
# Robot start offsets from each task's parking spot: (dx, dy, dyaw). +dy moves away from the furniture.
START_POSES = [(0.0, 0.0, 0.0), (0.05, 0.0, 0.0), (-0.05, 0.0, 0.0), (0.0, 0.03, 0.05), (0.0, 0.03, -0.05)]


@dataclass(frozen=True)
class Task:
    instruction: str  # the language text stored with demos
    base_xy: tuple[float, float]  # where the base parks
    item_xyz: tuple[float, float, float]  # item centre at the start


TASKS = {
    "fetch": Task(
        "Pick up the supply bottle from the cart and hold it up.", (-0.22, 0.0), (-0.25, -0.72, CART_TOP + ITEM_HALF_H)
    ),
    "deliver": Task(
        "Move the supply bottle from the cart onto the overbed table.", (0.0, 0.0), (-0.18, -0.70, CART_TOP + ITEM_HALF_H)
    ),
    "floor": Task("Pick up the supply bottle from the floor.", (1.5, 0.0), (1.48, -0.65, FLOOR_Z + ITEM_HALF_H)),
}


def _closed_on_something(opening, command) -> bool:
    return command < EMPTY_MAX < opening < OPEN_MIN


def fetch_ok(item, half_h, grasp, opening, command, cart_top=CART_TOP) -> bool:
    """Item lifted clear of the cart, at the grasp centre, gripper commanded shut and held open by it."""
    return bool(
        item[2] - half_h >= cart_top + CLEAR_M
        and math.dist(item, grasp) <= GRASP_M
        and _closed_on_something(opening, command)
    )


def deliver_ok(item, half_h, speed, grasp, table_top=TABLE_TOP, rect=TABLE_RECT) -> bool:
    """Item resting on the table top, inside its edges, and no longer in the gripper."""
    x0, x1, y0, y1 = rect
    return bool(
        x0 + EDGE_M <= item[0] <= x1 - EDGE_M
        and y0 + EDGE_M <= item[1] <= y1 - EDGE_M
        and abs(item[2] - half_h - table_top) <= Z_TOL
        and speed < REST_V
        and math.dist(item, grasp) > RELEASE_M
    )


def floor_ok(item, half_h, grasp, opening, command, floor=FLOOR_Z) -> bool:
    """Item lifted off the floor, at the grasp centre, gripper commanded shut and held open by it."""
    return bool(
        item[2] - half_h >= floor + LIFT_M
        and math.dist(item, grasp) <= GRASP_M
        and _closed_on_something(opening, command)
    )


def _box(parent, name, box, rgba):
    (pos, size) = box
    parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba)


def build(task: str, seed: int | None = None, start: int = 0) -> mujoco.MjModel:
    """The packaged Stretch plus the room. Same arguments give the same model; seed=None means no jitter."""
    t = TASKS[task]
    dx, dy, dyaw = START_POSES[start]
    # An XML that <include>s stretch.xml from outside the package loses its mesh directory; MjSpec keeps it.
    spec = mujoco.MjSpec.from_file(utils.models_path + "/stretch.xml")
    base = spec.find_body("base_link")
    base.pos = [t.base_xy[0] + dx, t.base_xy[1] + dy, 0.0]
    base.quat = [math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)]

    world = spec.worldbody
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.75, 0.75, 0.72, 1])
    world.add_light(pos=[0.5, 0.0, 3.0], dir=[0, 0, -1], directional=True)
    _box(world.add_body(name="supply_cart"), "supply_cart", CART, [0.6, 0.62, 0.65, 1])
    table = world.add_body(name="overbed_table")
    _box(table, "overbed_table_top", TABLE, [0.55, 0.4, 0.25, 1])
    _box(table, "overbed_table_post", TABLE_POST, [0.5, 0.5, 0.5, 1])
    _box(world.add_body(name="bed"), "bed", BED, [0.9, 0.92, 0.95, 1])

    jx, jy = np.random.default_rng(seed).uniform(-ITEM_JITTER_M, ITEM_JITTER_M, 2) if seed is not None else (0, 0)
    item = world.add_body(name="item", pos=[t.item_xyz[0] + jx, t.item_xyz[1] + jy, t.item_xyz[2]])
    item.add_freejoint()
    item.add_geom(
        name="item", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ITEM_R, ITEM_HALF_H, 0], mass=ITEM_MASS,
        rgba=[0.2, 0.4, 0.85, 1],
    )
    return spec.compile()


def _to_ours(sim_gripper: float) -> float:
    """Sim gripper units (ctrl or joint length) to our range, as MujocoServer.pull_status maps them."""
    return utils.map_between_ranges(
        sim_gripper, config.robot_settings["sim_gripper_min_max"], config.robot_settings["gripper_min_max"]
    )


def _home_key(model: mujoco.MjModel):
    names = [model.key(i).name for i in range(model.nkey)]
    i = names.index("home") if "home" in names else next(i for i, n in enumerate(names) if n.startswith("home"))
    return model.key(i)


class RoomSim:
    """In-process backend with SimRobot's contract (positions, images, send, stop), plus poses and success.

    Time: the k-th send applies its command and steps physics until sim time reaches (k+1)/CONTROL_HZ, so 30
    sends are exactly 1 s of sim time. Physics advances ONLY inside send: a caller that skips ticks freezes
    the world, so an async policy client's inference latency is not modelled here.
    """

    CONTROL_HZ = 30

    def __init__(self, task: str, seed: int | None = None, start: int = 0, cameras: bool = False) -> None:
        self.task = task
        self.model = m = build(task, seed, start)
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_SENSOR  # 362 lidar sensors: ~29x slower, unused here
        self.data = mujoco.MjData(m)
        jnt = m.body("item").jntadr[0]
        self.item_qpos, self.item_dof = m.jnt_qposadr[jnt], m.jnt_dofadr[jnt]
        self._renderers = {}
        for cam, name in CAMERAS.items() if cameras else ():
            s = cam.initial_camera_settings
            m.cam_fovy[m.camera(cam.camera_name_in_mjcf).id] = s.field_of_view_vertical_in_degrees
            self._renderers[name] = (cam.camera_name_in_mjcf, mujoco.Renderer(m, s.height, s.width))
        self.reset()

    def reset(self) -> None:
        """Back to the start: robot settled at the home pose, item where build() put it, sim time 0."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)  # qpos0 holds the start base pose and item pose
        d.ctrl[:] = _home_key(m).ctrl  # the key's qpos leaves every robot joint at 0; its ctrl is home
        while d.time < SETTLE_S:  # drive there, as the child-process simulator's home() does, off the clock
            mujoco.mj_step(m, d)
        d.time = 0.0
        self.ticks, self._held = 0, 0

    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    def positions(self) -> dict[str, float]:
        out = {j: float(self.data.actuator(j).length[0]) for j in LIMITS}
        out["gripper"] = _to_ours(out["gripper"])
        return out

    def images(self) -> dict:
        """BGR uint8 frames by camera name, as SimRobot gives them (head rotated upright); empty without cameras."""
        out = {}
        for name, (cam, r) in self._renderers.items():
            r.update_scene(self.data, camera=cam)
            rgb = r.render()
            out[name] = cv2.cvtColor(np.rot90(rgb, -1) if name == "head" else rgb, cv2.COLOR_RGB2BGR)
        return out

    def send(self, cmd: Command) -> None:
        d = self.data
        for joint, target in cmd.targets.items():
            if joint == "gripper":
                target = utils.map_between_ranges(
                    target, config.robot_settings["gripper_min_max"], config.robot_settings["sim_gripper_min_max"]
                )
            d.actuator(joint).ctrl = target
        d.actuator("left_wheel_vel").ctrl, d.actuator("right_wheel_vel").ctrl = utils.diff_drive_inv_kinematics(
            cmd.base_v, cmd.base_w
        )
        self.ticks += 1
        while d.time < self.ticks / self.CONTROL_HZ - 1e-9:
            mujoco.mj_step(self.model, d)
        self._held = self._held + 1 if self._ok() else 0

    def success(self) -> bool:
        return self._held >= round(HOLD_S * self.CONTROL_HZ)

    def poses(self) -> dict[str, np.ndarray]:
        """item: xyz + quat (wxyz), grasp: grasp-centre xyz, base: xyz + quat, all in the world frame."""
        d = self.data
        return {
            "item": d.qpos[self.item_qpos : self.item_qpos + 7].copy(),
            "grasp": d.body("link_grasp_center").xpos.copy(),
            "base": np.concatenate([d.body("base_link").xpos, d.body("base_link").xquat]),
        }

    def _ok(self) -> bool:
        p = self.poses()
        item, grasp = p["item"][:3], p["grasp"]
        if self.task == "deliver":
            speed = float(np.linalg.norm(self.data.qvel[self.item_dof : self.item_dof + 3]))
            return deliver_ok(item, ITEM_HALF_H, speed, grasp)
        grip = self.data.actuator("gripper")
        opening, command = _to_ours(float(grip.length[0])), _to_ours(float(grip.ctrl[0]))
        ok = fetch_ok if self.task == "fetch" else floor_ok
        return ok(item, ITEM_HALF_H, grasp, opening, command)

    def stop(self) -> None:
        self.data.ctrl[:2] = 0.0  # wheels
        for _, r in self._renderers.values():
            r.close()
        self._renderers = {}
