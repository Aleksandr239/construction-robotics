# Three Pandas lay one Revit wall together. On Play each arm reads the brick meshes of the
# open stage, takes the bricks nearest to its own base, and lays them course by course.
# Bricks start on two pallets beside every arm. A brick past the reach is handed to the
# next arm, and if nobody reaches it, it is left on the pallet. All three arms lay at the same time, including bricks next to each other. No brick is laid over a missing support.
# Planning runs in small slices while the simulation plays, so the arms start within seconds.

import time
import traceback

import numpy as np
from omni.behavior.scripting.core import BehaviorScript

ROOT = (
    "c:/users/alkis/downloads/isaac-sim-standalone-6.0.1-windows-x86_64/"
    "extsDeprecated/isaacsim.robot_motion.motion_generation/"
)
ARMS = (
    ("/World/Franka", "/World/BrickSupply1", "/World/GripperJaws1"),
    ("/World/Franka2", "/World/BrickSupply2", "/World/GripperJaws2"),
    ("/World/Franka3", "/World/BrickSupply3", "/World/GripperJaws3"),
)
SAFE = np.array([0.0, -0.8, 0.0, -2.0, 0.0, 1.6, -0.8], dtype=np.float64)
ANCHOR = np.array([0.0, -0.75, 0.0, -2.36, 0.0, 1.61, -0.79], dtype=np.float64)
LO = np.array([-2.8973, -1.7638, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
HI = np.array([2.8973, 1.7638, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
# In the base frame: hand Y closes along base +X (toward the wall), hand Z points down.
R_GRASP = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
OPEN = 7.0
CLOSED = 5.4
GRASP_DZ = 15.5
# 55 and 70 are only used when a shallower wrist cannot reach a brick
# directly in front of the base, which happens at 20 cm from the wall.
TILTS = (0.0, 20.0, 30.0, 40.0, 55.0, 70.0)
BUDGET = 0.012
AHEAD = 2
NEAR = 0.0
HANDOVER = 88.0
LOG = r"C:\Users\alkis\Desktop\Robots\isaac_scene_mcp\scripts\brick_lay_multi_log.txt"
SIM_TIME = r"C:\Users\alkis\Desktop\Robots\isaac_scene_mcp\scripts\brick_lay_sim_time.txt"


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_axis(axis, ang):
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(1e-9, float(np.linalg.norm(a)))
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(ang) * k + (1.0 - np.cos(ang)) * (k @ k)


def vee(m):
    return np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) * 0.5


class Arm:
    def __init__(self, index, path, supply, jaws):
        self.i = index
        self.path = path
        self.supply = supply
        self.jaws_path = jaws
        self.robot = None
        self.pv = None
        self.ik = None
        self.idx = np.array([0], dtype=np.int32)
        self.base = np.zeros(3)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.yaw = 0.0
        self.fwd = np.array([1.0, 0.0])
        self.perp = np.array([0.0, 1.0])
        self.jaw_l = None
        self.jaw_r = None
        self.slots = np.zeros((0, 3))
        self.kinds = []
        self.paths = []
        self.long_axis = 1
        self.bricks = None
        self.free = set()
        self.queue = []
        self.gen = None
        self.gen_ti = -1
        self.ready = []
        self.active = None
        self.cursor = 0
        self.q = SAFE.copy()
        self.finger = OPEN
        self.last_arm = SAFE.copy()
        self.last_finger = OPEN
        self.which = -1
        self.offset = None
        self.carry_q = np.array([1.0, 0.0, 0.0, 0.0])
        self.intro = 0
        self.state = "intro"
        self.n_done = 0
        self.n_fail = 0
        self.n_total = 0
        self.note = ""


class BrickLayMulti(BehaviorScript):
    def on_init(self):
        self._clear()

    def on_play(self):
        self._clear()
        self.phase = "boot"
        try:
            import carb
            carb.settings.get_settings().set("/app/scripting/ignoreWarningDialog", True)
        except Exception:
            pass
        self._mark("starting")

    def on_pause(self):
        return

    def on_stop(self):
        self.phase = "hold"
        if hasattr(self, "frame"):
            self._publish_sim_time(final=True)

    def on_update(self, current_time, delta_time):
        if not hasattr(self, "sim_elapsed"):
            self._clear()
        self._track_timeline(current_time)
        try:
            self._tick()
            if self.frame % 24 == 0:
                self._publish_sim_time(final=False)
        except Exception:
            self._log(traceback.format_exc())
            try:
                self._hold_all()
            except Exception:
                pass
            self._mark("retry: " + traceback.format_exc().splitlines()[-1])

    # ------------------------------------------------------------------ state
    def _clear(self):
        self.arms = [Arm(i, p, s, j) for i, (p, s, j) in enumerate(ARMS)]
        self.targets = []
        self.bands = []
        self.supports = {}
        self.placed = set()
        self.failed = set()
        self.owner = {}
        self.boot = 0
        self.frame = 0
        self.phase = "boot"
        self.built = False
        self.sim_elapsed = 0.0
        self.timeline_now = 0.0
        self.timeline_mark = None
        self.timeline_prev = None
        self.timeline_extra = 0.0
        self.motion_t0 = None
        self.motion_t1 = None
        self.motion_logged = False

    def _mark(self, text):
        prim = getattr(self, "prim", None)
        if prim is None or not prim.IsValid():
            return
        attr = prim.GetAttribute("brickLay:note")
        if not attr:
            from pxr import Sdf
            attr = prim.CreateAttribute("brickLay:note", Sdf.ValueTypeNames.String)
        attr.Set(str(text))

    def _playhead(self):
        try:
            import omni.timeline
            return float(omni.timeline.get_timeline_interface().get_current_time())
        except Exception:
            return None

    def _track_timeline(self, current_time):
        playhead = self._playhead()
        now = float(current_time) if playhead is None else playhead
        if self.timeline_mark is None:
            self.timeline_mark = now
            self.timeline_prev = now
        elif now + 1.0e-4 < self.timeline_prev:
            self.timeline_extra += self.timeline_prev - self.timeline_mark
            self.timeline_mark = now
        self.timeline_prev = now
        self.timeline_now = now

    def _sim_seconds(self):
        if self.timeline_mark is None:
            return 0.0
        return self.timeline_extra + (self.timeline_now - self.timeline_mark)

    def _publish_sim_time(self, final):
        sim_s = self._sim_seconds()
        text = "sim_s %.3f\ntimeline_s %.3f\n" % (sim_s, float(self.timeline_now))
        try:
            with open(SIM_TIME, "w", encoding="utf-8") as handle:
                handle.write(text)
        except Exception:
            pass
        if final:
            self._log("SIM sim_s %.3f timeline_s %.3f" % (sim_s, float(self.timeline_now)))

    def _log(self, text):
        try:
            with open(LOG, "a", encoding="utf-8") as handle:
                handle.write(text + "\n")
        except Exception:
            pass

    def _note_motion(self):
        now = self._sim_seconds()
        if self.motion_t0 is None:
            self.motion_t0 = now
        self.motion_t1 = now

    def _axis_m(self, arm):
        if not self.targets:
            return None
        along = []
        for target in self.targets:
            delta = target["center"][:2] - arm.base[:2]
            forward = float(np.dot(delta, arm.fwd))
            side = float(np.dot(delta, arm.perp))
            if forward > 0.0 and abs(side) <= 80.0:
                along.append(forward)
        if not along:
            return None
        along.sort()
        near = along[0]
        cluster = [value for value in along if value - near < 6.0]
        return float(np.median(cluster)) / 100.0

    def _log_motion(self):
        if self.motion_logged:
            return
        self.motion_logged = True
        if self.motion_t0 is None:
            self._log("MOTION no arm movement")
            return
        sim_s = float(self.motion_t1) - float(self.motion_t0)
        axes = []
        for arm in self.arms:
            distance = self._axis_m(arm)
            axes.append("none" if distance is None else "%.3f" % distance)
        bricks = sum(int(arm.n_done) for arm in self.arms)
        self._log(
            "MOTION axis_m %s sim_s %.3f bricks %d"
            % (" ".join(axes), sim_s, bricks)
        )

    # ------------------------------------------------------------------ robot io
    def _write_dof(self, arm, q, finger):
        full = np.zeros((1, 9), dtype=np.float32)
        full[0, :7] = np.asarray(q, dtype=np.float32)
        full[0, 7:] = float(finger)
        arm.pv.set_dof_positions(full, arm.idx)
        arm.pv.set_dof_position_targets(full, arm.idx)
        arm.pv.set_dof_velocities(np.zeros((1, 9), dtype=np.float32), arm.idx)

    def _send(self, arm, q, finger):
        if arm.pv is None:
            self._ensure_phys(arm)
        try:
            self._write_dof(arm, q, finger)
        except Exception:
            arm.pv = None
            arm.robot = None
            self._ensure_phys(arm)
            self._write_dof(arm, q, finger)
        arm.last_arm = np.array(q, dtype=np.float64, copy=True)
        arm.last_finger = float(finger)
        arm.q = arm.last_arm.copy()
        arm.finger = float(finger)

    def _hold(self, arm):
        if arm.pv is None or not np.all(np.isfinite(arm.last_arm)):
            return
        try:
            self._send(arm, arm.last_arm, arm.last_finger)
            self._jaws(arm, arm.last_arm, arm.last_finger)
        except Exception:
            pass

    def _hold_all(self):
        for arm in self.arms:
            self._hold(arm)

    def _ensure_kin(self, arm):
        if arm.ik is not None:
            return
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver
        self._read_base(arm)
        ik = LulaKinematicsSolver(
            ROOT + "motion_policy_configs/franka/rmpflow/robot_descriptor.yaml",
            ROOT + "motion_policy_configs/franka/lula_franka_gen.urdf",
        )
        ik.set_robot_base_pose(arm.base, arm.quat)
        arm.ik = ik
        self._ensure_jaws(arm)

    def _ensure_phys(self, arm):
        if arm.pv is not None:
            return
        from isaacsim.core.prims import SingleArticulation
        robot = SingleArticulation(arm.path)
        robot.initialize()
        pv = robot._articulation_view._physics_view
        lim = pv.get_dof_limits().copy()
        lim[0, 7, 0] = 0.0
        lim[0, 7, 1] = 8.0
        lim[0, 8, 0] = 0.0
        lim[0, 8, 1] = 8.0
        pv.set_dof_limits(lim, arm.idx)
        arm.robot = robot
        arm.pv = pv
        self._send(arm, SAFE, OPEN)

    def _read_base(self, arm):
        from pxr import UsdGeom
        prim = self.stage.GetPrimAtPath(arm.path)
        ops = {op.GetOpName(): op.Get() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
        t = ops.get("xformOp:translate")
        if t is not None:
            arm.base = np.array([float(t[0]), float(t[1]), float(t[2])])
        o = ops.get("xformOp:orient")
        q = np.array([1.0, 0.0, 0.0, 0.0])
        if o is not None:
            im = o.GetImaginary()
            q = np.array([float(o.GetReal()), float(im[0]), float(im[1]), float(im[2])])
            q = q / max(1e-9, float(np.linalg.norm(q)))
        arm.quat = q
        arm.yaw = float(2.0 * np.arctan2(q[3], q[0]))
        arm.fwd = np.array([np.cos(arm.yaw), np.sin(arm.yaw)])
        arm.perp = np.array([-arm.fwd[1], arm.fwd[0]])
        for v in (arm.fwd, arm.perp):
            v[np.abs(v) < 1e-6] = 0.0

    def _ensure_jaws(self, arm):
        from pxr import Gf, Sdf, UsdGeom
        stage = self.stage
        if not stage.GetPrimAtPath(arm.jaws_path):
            UsdGeom.Xform.Define(stage, arm.jaws_path)
        for name, attr_name in (("Left", "jaw_l"), ("Right", "jaw_r")):
            path = arm.jaws_path + "/" + name
            prim = stage.GetPrimAtPath(path)
            if not prim:
                cube = UsdGeom.Cube.Define(stage, path)
                cube.CreateSizeAttr(1.0)
                xf = UsdGeom.Xformable(cube.GetPrim())
                xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
                xf.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
                xf.AddScaleOp().Set(Gf.Vec3d(0.9, 3.2, 9.2))
                cube.GetPrim().CreateAttribute(
                    "primvars:displayColor", Sdf.ValueTypeNames.Color3fArray
                ).Set([Gf.Vec3f(0.16, 0.16, 0.17)])
                prim = cube.GetPrim()
            setattr(arm, attr_name, prim)

    def _jaws(self, arm, q, finger):
        if not arm.jaw_l or not arm.jaw_r or arm.ik is None:
            return
        from pxr import Gf
        pos, rot = arm.ik.compute_forward_kinematics("panda_hand", np.array(q, dtype=np.float64))
        base = np.array(pos, dtype=np.float64).reshape(3)
        m = np.array(rot, dtype=np.float64).reshape(3, 3)
        bite = float(finger) - 1.15
        left = base + m @ np.array([0.0, bite, 10.44])
        right = base + m @ np.array([0.0, -bite, 10.44])
        qw = np.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
        if qw > 1e-6:
            qx = (m[2, 1] - m[1, 2]) / (4.0 * qw)
            qy = (m[0, 2] - m[2, 0]) / (4.0 * qw)
            qz = (m[1, 0] - m[0, 1]) / (4.0 * qw)
        else:
            qx, qy, qz = 1.0, 0.0, 0.0
        quat = Gf.Quatf(float(qw), float(qx), float(qy), float(qz))
        for prim, p in ((arm.jaw_l, left), (arm.jaw_r, right)):
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
            o = prim.GetAttribute("xformOp:orient")
            if o:
                o.Set(quat)

    def _park(self, arm, index, pos, quat):
        self._park_usd(arm, index, pos, quat)

    def _grip(self, arm, index, held):
        from pxr import UsdPhysics
        if index < 0 or index >= len(arm.paths):
            return
        prim = self.stage.GetPrimAtPath(arm.paths[index])
        if not prim or not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(bool(held))
        self._solid(arm, index, not held)

    def _lock(self, arm, index):
        from pxr import UsdPhysics
        if index < 0 or index >= len(arm.paths):
            return
        prim = self.stage.GetPrimAtPath(arm.paths[index])
        if not prim or not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        self._solid(arm, index, True)

    def _park_usd(self, arm, index, pos, quat):
        from pxr import Gf, UsdGeom
        if index < 0 or index >= len(arm.paths):
            return
        prim = self.stage.GetPrimAtPath(arm.paths[index])
        if not prim or not prim.IsValid():
            return
        xf = UsdGeom.Xformable(prim)
        ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
        t = ops.get("xformOp:translate")
        if t:
            t.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
        o = ops.get("xformOp:orient")
        if o:
            o.Set(Gf.Quatf(float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])))

    def _setup_filters(self):
        from pxr import UsdGeom, UsdPhysics
        stage = self.stage
        UsdGeom.Xform.Define(stage, "/World/CollisionGroups")
        robots = UsdPhysics.CollisionGroup.Define(stage, "/World/CollisionGroups/Robots")
        bricks = UsdPhysics.CollisionGroup.Define(stage, "/World/CollisionGroups/Bricks")
        rel = robots.CreateFilteredGroupsRel()
        rel.ClearTargets(True)
        rel.AddTarget(bricks.GetPath())
        rc = robots.GetCollidersCollectionAPI()
        bc = bricks.GetCollidersCollectionAPI()
        rc.ResetCollection()
        bc.ResetCollection()
        for path in ("/World/Franka", "/World/Franka2", "/World/Franka3"):
            rc.IncludePath(path)
        for path in ("/World/BrickSupply1", "/World/BrickSupply2", "/World/BrickSupply3"):
            bc.IncludePath(path)

    # ------------------------------------------------------------------ tick
    def _tick(self):
        self.frame += 1
        if self.phase == "hold":
            self._hold_all()
            return
        if self.phase == "boot":
            self.boot += 1
            for arm in self.arms:
                try:
                    self._ensure_kin(arm)
                    self._ensure_phys(arm)
                    self._send(arm, SAFE, OPEN)
                    self._jaws(arm, SAFE, OPEN)
                except Exception:
                    pass
            if self.boot < 12:
                return
            if not self.built:
                self._mark("reading the wall")
                self._build()
                self._setup_filters()
                for arm in self.arms:
                    try:
                        self._prepare_supply(arm, physics=True)
                    except Exception:
                        self._log(traceback.format_exc())
                        self._prepare_supply(arm, physics=False)
                self.built = True
            self.phase = "run"
            self._mark(self._status())
            return
        for arm in self.arms:
            self._advance_planning(arm)
        for arm in self.arms:
            self._advance_exec(arm)
        if self.frame % 24 == 0:
            self._mark(self._status())
        if all(arm.state in ("done", "idle") for arm in self.arms):
            self.phase = "hold"
            self._mark(self._status())
            self._log(self._status())
            self._log_motion()

    def _status(self):
        parts = []
        for arm in self.arms:
            txt = "arm%d %d/%d" % (arm.i + 1, arm.n_done, arm.n_total)
            if arm.n_fail:
                txt += " fail %d" % arm.n_fail
            if arm.note:
                txt += " " + arm.note
            parts.append(txt)
        return " | ".join(parts)

    # ------------------------------------------------------------------ build
    def _build(self):
        targets = self._scan_targets()
        self.targets = targets
        bands = []
        for z in sorted(float(t["center"][2]) for t in targets):
            if not bands or z - bands[-1] > 6.0:
                bands.append(z)
        self.bands = bands
        for t in targets:
            t["course"] = min(range(len(bands)), key=lambda i: abs(float(t["center"][2]) - bands[i]))
        self.supports = {}
        for ti, t in enumerate(targets):
            out = []
            if t["course"] > 0:
                for oi, o in enumerate(targets):
                    if o["course"] != t["course"] - 1:
                        continue
                    ox = min(t["max"][0], o["max"][0]) - max(t["min"][0], o["min"][0])
                    oy = min(t["max"][1], o["max"][1]) - max(t["min"][1], o["min"][1])
                    if ox > 1.0 and oy > 1.0:
                        out.append(oi)
            self.supports[ti] = out
        for ti, t in enumerate(targets):
            dists = [float(np.linalg.norm(t["center"][:2] - arm.base[:2])) for arm in self.arms]
            k = int(np.argmin(np.round(dists, 3)))
            self.owner[ti] = k
            self.arms[k].queue.append(ti)
        for arm in self.arms:
            self._sort_queue(arm)
            arm.n_total = len(arm.queue)
        solo = self._solo_index()
        if solo is not None:
            for arm in self.arms:
                if arm.i == solo:
                    continue
                for ti in arm.queue:
                    self.failed.add(ti)
                arm.queue.clear()
                arm.n_total = 0
                arm.state = "idle"
                arm.note = "idle"
            kept = []
            for ti in self.arms[solo].queue:
                if any(s in self.failed for s in self.supports.get(ti, [])):
                    self.failed.add(ti)
                    self.arms[solo].n_total -= 1
                    self.arms[solo].n_fail += 1
                    self._log("arm%d skips brick %d: support missing" % (solo + 1, ti))
                else:
                    kept.append(ti)
            self.arms[solo].queue = kept
            self._log("solo arm%d queue %d" % (solo + 1, len(self.arms[solo].queue)))
        self._log(
            "build targets %d bands %s per arm %s"
            % (len(targets), [round(b, 1) for b in bands], [len(a.queue) for a in self.arms])
        )

    def _sort_queue(self, arm):
        def key(ti):
            t = self.targets[ti]
            return (t["course"], float(np.dot(t["center"][:2] - arm.base[:2], arm.perp)))
        arm.queue.sort(key=key)

    def _scan_targets(self):
        from pxr import Usd, UsdGeom
        found = []
        stage = self.stage
        skip = ("/World/Franka", "/World/BrickSupply", "/World/GripperJaws", "/World/Ground", "/World/Pallets")
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if not prim.IsA(UsdGeom.Mesh):
                continue
            if any(path.startswith(s) for s in skip):
                continue
            if path.startswith("/World/Brick_wall"):
                self._ghost(prim)
            bound = UsdGeom.Mesh(prim).ComputeWorldBound(Usd.TimeCode.Default(), UsdGeom.Tokens.default_)
            rng = bound.ComputeAlignedRange()
            mn, mx = rng.GetMin(), rng.GetMax()
            if any(not np.isfinite(mn[i]) or not np.isfinite(mx[i]) for i in range(3)):
                continue
            size = np.array([float(mx[i] - mn[i]) for i in range(3)])
            if float(np.min(size)) <= 0:
                continue
            if abs(size[2] - 10.0) > 3.0:
                continue
            if not all(abs(s - 8.0) <= 2.5 or abs(s - 16.0) <= 2.5 for s in size[:2]):
                continue
            center = np.array([(float(mn[i]) + float(mx[i])) * 0.5 for i in range(3)])
            kind = "full" if float(max(size[0], size[1])) > 12.0 else "half"
            found.append(
                {
                    "center": center,
                    "size": size,
                    "min": np.array([float(mn[0]), float(mn[1]), float(mn[2])]),
                    "max": np.array([float(mx[0]), float(mx[1]), float(mx[2])]),
                    "kind": kind,
                    "long": int(np.argmax(size[:2])),
                    "path": path,
                }
            )
        return found

    def _ghost(self, prim):
        from pxr import UsdPhysics, UsdShade
        try:
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
            else:
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(False)
            mat = self.stage.GetPrimAtPath("/World/Looks/PhantomBrick")
            if mat and mat.IsValid():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(mat))
        except Exception:
            pass

    def _prepare_supply(self, arm, physics):
        from pxr import Usd, UsdGeom
        stage = self.stage
        root = stage.GetPrimAtPath(arm.supply)
        have = sorted(list(root.GetChildren()), key=lambda p: p.GetName()) if root else []
        for prim in have:
            self._restore_home(prim)
        slots = []
        kinds = []
        longs = []
        for prim in have:
            m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            t = m.ExtractTranslation()
            slots.append([float(t[0]), float(t[1]), float(t[2])])
            attr = prim.GetAttribute("brickLay:kind")
            kind = str(attr.Get()) if attr and attr.Get() else ""
            sc = prim.GetAttribute("xformOp:scale").Get()
            sx, sy = (float(sc[0]), float(sc[1])) if sc is not None else (8.0, 16.0)
            if kind not in ("full", "half"):
                kind = "full" if max(sx, sy) > 12.0 else "half"
            kinds.append(kind)
            if kind == "full":
                longs.append(0 if sx > sy else 1)
        arm.slots = np.array(slots, dtype=np.float64) if slots else np.zeros((0, 3))
        arm.kinds = kinds
        arm.paths = [str(prim.GetPath()) for prim in have]
        arm.long_axis = int(round(np.mean(longs))) if longs else 1
        arm.free = set(range(len(slots)))
        arm.bricks = None


    def _local_world(self, arm, lat, back, z):
        xy = arm.base[:2] + arm.fwd * (-float(back)) + arm.perp * float(lat)
        return [float(xy[0]), float(xy[1]), float(z)]

    def _ensure_pad(self, path, center, scale):
        from pxr import Gf, UsdGeom, UsdPhysics

        prim = self.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            cube = UsdGeom.Cube.Define(self.stage, path)
            cube.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(cube.GetPrim())
            xf.ClearXformOpOrder()
            xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*center))
            xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
            xf.AddScaleOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Vec3f(*[float(v) for v in scale]))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
            return
        ops = {op.GetOpName(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
        ops["xformOp:translate"].Set(Gf.Vec3d(*center))
        ops["xformOp:scale"].Set(Gf.Vec3f(*[float(v) for v in scale]))
        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(True)

    def _pad_scale(self, arm, along_lat, along_back):
        if abs(float(arm.fwd[0])) > 0.5:
            return (float(along_back), float(along_lat), 4.0)
        return (float(along_lat), float(along_back), 4.0)

    def _restack_far(self, arm):
        # The back of the cube is outside the hand. After the arm is clear of
        # the pile, move those bricks onto pads beside the half-bricks.
        columns = []
        for s, kind in enumerate(arm.kinds):
            if kind != "full":
                continue
            xy = arm.slots[s][:2]
            hit = None
            for col in columns:
                if float(np.linalg.norm(arm.slots[col[0]][:2] - xy)) < 2.0:
                    hit = col
                    break
            if hit is None:
                columns.append([s])
            else:
                hit.append(s)
        far = []
        for col in columns:
            dist = float(np.linalg.norm(arm.slots[col[0]][:2] - arm.base[:2]))
            if dist >= 78.5:
                far.extend(col)
        if not far:
            return
        spots = (
            (-40.0, 48.0),
            (-40.0, 56.0),
            (-40.0, 64.0),
            (-56.0, 32.0),
            (-56.0, 40.0),
            (-56.0, 48.0),
            (-24.0, 48.0),
        )
        cells = []
        for lat, back in spots:
            for z in (9.0, 19.0, 29.0):
                cells.append(self._local_world(arm, lat, back, z))
        n = arm.i + 1
        self._ensure_pad(
            "/World/Pallets/Pallet%d_reachA" % n,
            self._local_world(arm, -40.0, 56.0, 2.0),
            self._pad_scale(arm, 16.0, 24.0),
        )
        self._ensure_pad(
            "/World/Pallets/Pallet%d_reachB" % n,
            self._local_world(arm, -56.0, 40.0, 2.0),
            self._pad_scale(arm, 16.0, 24.0),
        )
        self._ensure_pad(
            "/World/Pallets/Pallet%d_reachC" % n,
            self._local_world(arm, -24.0, 48.0, 2.0),
            self._pad_scale(arm, 16.0, 8.0),
        )
        order = sorted(far, key=lambda s: float(arm.slots[s][2]))
        self._shift_supply(arm, order[: len(cells)], cells[: len(order)])
        self._log("arm%d moved %d far bricks into reach" % (n, min(len(order), len(cells))))

    def _shift_supply(self, arm, indices, cells):
        from pxr import Gf, UsdGeom, UsdPhysics

        prims = []
        for s in indices:
            prim = self.stage.GetPrimAtPath(arm.paths[s])
            prims.append(prim)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        for s, prim, xyz in zip(indices, prims, cells):
            ops = {op.GetOpName(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
            translate = ops.get("xformOp:translate")
            if translate:
                translate.Set(Gf.Vec3d(float(xyz[0]), float(xyz[1]), float(xyz[2])))
            orient = ops.get("xformOp:orient")
            if orient:
                orient.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
            for name in ("physics:velocity", "physics:angularVelocity"):
                attr = prim.GetAttribute(name)
                if attr:
                    attr.Set(Gf.Vec3f(0.0, 0.0, 0.0))
            arm.slots[s] = np.array(xyz, dtype=np.float64)
        for prim in prims:
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
            collision = prim.GetAttribute("physics:collisionEnabled")
            if collision:
                collision.Set(True)

    def _restore_home(self, prim):
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics
        xf = UsdGeom.Xformable(prim)
        ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
        translate = ops.get("xformOp:translate")
        home = prim.GetAttribute("brickLay:home")
        if home and home.Get() is not None:
            h = home.Get()
            if translate:
                translate.Set(Gf.Vec3d(float(h[0]), float(h[1]), float(h[2])))
        elif translate and translate.Get() is not None:
            cur = translate.Get()
            prim.CreateAttribute("brickLay:home", Sdf.ValueTypeNames.Double3).Set(
                Gf.Vec3d(float(cur[0]), float(cur[1]), float(cur[2]))
            )
        orient = ops.get("xformOp:orient")
        if orient:
            orient.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
        collision = prim.GetAttribute("physics:collisionEnabled")
        if collision:
            collision.Set(True)

    def _solid(self, arm, index, enabled):
        from pxr import UsdPhysics
        if index < 0 or index >= len(arm.paths):
            return
        prim = self.stage.GetPrimAtPath(arm.paths[index])
        if not prim or not prim.IsValid():
            return
        col = UsdPhysics.CollisionAPI(prim) if prim.HasAPI(UsdPhysics.CollisionAPI) else UsdPhysics.CollisionAPI.Apply(prim)
        attr = col.GetCollisionEnabledAttr()
        if not attr:
            attr = col.CreateCollisionEnabledAttr(True)
        attr.Set(bool(enabled))

    # ------------------------------------------------------------------ planning
    def _solo_index(self):
        prim = getattr(self, "prim", None)
        if prim is None or not prim.IsValid():
            return None
        attr = prim.GetAttribute("brickLay:solo")
        if not attr or attr.Get() is None:
            return None
        n = int(attr.Get())
        if n < 1 or n > len(self.arms):
            return None
        return n - 1

    def _advance_planning(self, arm):
        if arm.state == "idle":
            return
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < BUDGET:
            if arm.gen is None:
                if len(arm.ready) >= AHEAD or not arm.queue:
                    return
                ti = arm.queue.pop(0)
                arm.gen_ti = ti
                arm.gen = self._plan_gen(arm, ti)
            try:
                next(arm.gen)
            except StopIteration as stop:
                frames, info = stop.value if stop.value is not None else (None, "none")
                ti = arm.gen_ti
                arm.gen = None
                if frames is None:
                    self._plan_failed(arm, ti, info)
                else:
                    arm.free.discard(info)
                    arm.ready.append((ti, frames, info))

    def _plan_failed(self, arm, ti, reason):
        t = self.targets[ti]
        tried = t.setdefault("tried", set())
        tried.add(arm.i)
        best = None
        for other in self.arms:
            if other.i in tried:
                continue
            d = float(np.linalg.norm(t["center"][:2] - other.base[:2]))
            if d <= HANDOVER and (best is None or d < best[0]):
                best = (d, other)
        self._log("arm%d could not plan brick %d (%s) at %s" % (arm.i + 1, ti, reason, t["center"].round(1)))
        arm.n_total -= 1
        if self._solo_index() is not None:
            best = None
        if best is None:
            self.failed.add(ti)
            arm.n_fail += 1
            return
        other = best[1]
        self.owner[ti] = other.i
        course = t["course"]
        pos = len(other.queue)
        for j, oj in enumerate(other.queue):
            if self.targets[oj]["course"] > course:
                pos = j
                break
        other.queue.insert(pos, ti)
        other.n_total += 1

    def _is_top(self, arm, s):
        xy = arm.slots[s][:2]
        z = arm.slots[s][2]
        for o in arm.free:
            if o != s and np.linalg.norm(arm.slots[o][:2] - xy) < 1.0 and arm.slots[o][2] > z + 0.5:
                return False
        return True

    def _plan_gen(self, arm, ti):
        target = self.targets[ti]
        kind = target["kind"]
        base = arm.base
        cands = sorted(
            [s for s in arm.free if arm.kinds[s] == kind],
            key=lambda s: (round(float(np.linalg.norm(arm.slots[s][:2] - base[:2]))), -float(arm.slots[s][2])),
        )
        tries = 0
        for s in cands:
            if s not in arm.free or not self._is_top(arm, s):
                continue
            frames, reason = yield from self._plan_brick(arm, s, ti)
            if frames is not None:
                return frames, s
            if reason == "grasp":
                xy = arm.slots[s][:2]
                for o in list(arm.free):
                    if np.linalg.norm(arm.slots[o][:2] - xy) < 1.0:
                        arm.free.discard(o)
                continue
            tries += 1
            if tries >= 8:
                break
        return None, "travel"

    def _grasp_rot(self, arm, thick_axis):
        # Hand Y must lie along the brick's thickness axis. Prefer the wrist closest to the anchor.
        best = None
        for ang in (0.0, np.pi / 2.0, np.pi, -np.pi / 2.0):
            r = rot_z(arm.yaw + ang) @ R_GRASP
            y = r[:, 1]
            if abs(abs(float(y[thick_axis])) - 1.0) > 1e-3:
                continue
            cost = abs(ang)
            if best is None or cost < best[0]:
                best = (cost, r)
        return best[1] if best else rot_z(arm.yaw) @ R_GRASP

    def _tilt(self, r0, arm, point, deg):
        if deg <= 0.0:
            return r0
        axis = r0[:, 1]
        d = np.asarray(point[:2], dtype=np.float64) - arm.base[:2]
        best = None
        for sign in (1.0, -1.0):
            r = rot_axis(axis, sign * np.radians(deg)) @ r0
            up = -r[:, 2]
            score = -float(np.dot(up[:2], d))
            if best is None or score > best[0]:
                best = (score, r)
        return best[1]


    def _bring_forward(self, arm, q, rp, hand):
        # Carry the brick toward the robot in short steps. Do not climb to a
        # fixed height above the pallet: that point sits behind the shoulder.
        xy = np.array(hand[:2], dtype=np.float64, copy=True)
        z = float(hand[2])
        qq = np.array(q, dtype=np.float64, copy=True)
        path = []
        for _ in range(6):
            delta = arm.base[:2] - xy
            dist = float(np.linalg.norm(delta))
            if dist <= 40.0:
                break
            step = min(14.0, dist - 38.0)
            if step <= 0.5:
                break
            xy = xy + delta / dist * step
            z = min(50.0, z + 6.0)
            goal = np.array([xy[0], xy[1], z])
            seg, qq = yield from self._track(arm, qq, goal, rp, False)
            if seg is None:
                return None
            path.extend(seg)
        front = np.array(
            [*(arm.base[:2] + arm.fwd * 20.0), max(42.0, min(z, 52.0))]
        )
        seg, qq = yield from self._track(arm, qq, front, rp, False)
        if seg is None:
            return None
        path.extend(seg)
        return path, qq, front

    def _plan_brick(self, arm, s, ti):
        target = self.targets[ti]
        slot = arm.slots[s]
        r_pick0 = self._grasp_rot(arm, int(np.argmax(np.abs(arm.fwd))))
        got = None
        for deg in TILTS:
            rp = self._tilt(r_pick0, arm, slot, deg)
            hand = slot - GRASP_DZ * rp[:, 2]
            hover = hand + np.array([0.0, 0.0, 28.0])
            seg1, q1 = yield from self._track(arm, ANCHOR.copy(), hover, rp, False)
            if seg1 is None:
                continue
            seg2, q2 = yield from self._track(arm, q1, hand, rp, True)
            if seg2 is None:
                continue
            got = (seg1 + seg2, q2, rp, hand)
            break
        if got is None:
            return None, "grasp"
        seg, q, rp, hand_pick = got
        bag = [(qq, OPEN, -1, -1) for qq in seg]
        hold = q.copy()
        for i in range(1, 17):
            finger = OPEN + (CLOSED - OPEN) * (i / 16.0)
            bag.append((hold.copy(), finger, s if i == 16 else -1, -1))
        thick = 1 - target["long"] if target["kind"] == "full" else int(np.argmax(np.abs(arm.fwd)))
        r_place0 = self._grasp_rot(arm, thick)
        center = target["center"]
        brought = yield from self._bring_forward(arm, hold, rp, hand_pick)
        if brought is None:
            return None, "travel"
        approach, q_front, front = brought
        bag.extend((qq, CLOSED, s, -1) for qq in approach)
        steps = None
        q_end = None
        for deg in TILTS:
            rt = self._tilt(r_place0, arm, center, deg)
            hand_p = center - GRASP_DZ * rt[:, 2]
            seg_r, q_r = yield from self._track(arm, q_front, front, rt, False)
            if seg_r is None:
                continue
            seg_h, q_h = yield from self._track(arm, q_r, hand_p, rt, True)
            if seg_h is None:
                continue
            steps = [(qq, CLOSED, s, -1) for qq in seg_r + seg_h]
            q_end = q_h
            r_end = rt
            hand_end = hand_p
            break
        if steps is None:
            return None, "travel"
        bag.extend(steps)
        hold = q_end.copy()
        for i in range(1, 13):
            finger = CLOSED + (OPEN - CLOSED) * (i / 12.0)
            bag.append((hold.copy(), finger, -1, s))
        seg, q = yield from self._track(arm, hold, hand_end + np.array([0.0, 0.0, 12.0]), r_end, False)
        if seg is not None:
            bag.extend((qq, OPEN, -1, -1) for qq in seg)
        else:
            q = hold.copy()
        for i in range(1, 29):
            t = i / 28.0
            bag.append(((1.0 - t) * q + t * ANCHOR, OPEN, -1, -1))
        return bag, "ok"

    def _track(self, arm, q, goal, r_des, tight):
        tol = 1.2 if tight else 2.5
        omax = 0.25 if tight else 0.6
        seg = []
        best = 1e9
        stall = 0
        err = 1e9
        for _ in range(140):
            q, err, ori = self._step(arm, q, goal, r_des)
            yield None
            if not np.all(np.isfinite(q)):
                return None, ANCHOR.copy()
            seg.append(q.copy())
            if err < best - 0.15:
                best = err
                stall = 0
            else:
                stall += 1
            if err < tol and ori < omax:
                return seg, q
            if stall > 36 and err > tol:
                return None, q
        if err < tol:
            return seg, q
        return None, q

    def _step(self, arm, q, target, r_des):
        p, rot = self._fk(arm, q)
        jac = np.zeros((6, 7))
        eps = 1e-3
        for i in range(7):
            d = np.zeros(7)
            d[i] = eps
            p2, r2 = self._fk(arm, q + d)
            jac[:3, i] = (p2 - p) / eps
            jac[3:, i] = vee(r2 @ rot.T) / eps
        ep = np.asarray(target, dtype=np.float64) - p
        eo = vee(r_des @ rot.T)
        err = np.concatenate([ep, eo * 20.0])
        j6 = jac.copy()
        j6[3:] *= 20.0
        dq = j6.T @ np.linalg.solve(j6 @ j6.T + 6.0 * np.eye(6), err)
        n = float(np.max(np.abs(dq)))
        lim = 0.08 if float(np.linalg.norm(ep)) > 8.0 else 0.045
        if n > lim:
            dq *= lim / n
        q2 = np.clip(q + dq, LO + 0.02, HI - 0.02)
        return q2, float(np.linalg.norm(ep)), float(np.linalg.norm(eo))

    def _fk(self, arm, q):
        pos, rot = arm.ik.compute_forward_kinematics("panda_hand", np.array(q, dtype=np.float64))
        return np.array(pos, dtype=np.float64).reshape(3), np.array(rot, dtype=np.float64).reshape(3, 3)

    def _finger_mid(self, arm, q):
        left, _ = arm.ik.compute_forward_kinematics("panda_leftfinger", np.array(q, dtype=np.float64))
        right, _ = arm.ik.compute_forward_kinematics("panda_rightfinger", np.array(q, dtype=np.float64))
        return (np.array(left, dtype=np.float64) + np.array(right, dtype=np.float64)) * 0.5

    # ------------------------------------------------------------------ execution
    def _place_quat(self, arm, target):
        if target["kind"] == "full" and target["long"] != arm.long_axis:
            return np.array([0.70710678, 0.0, 0.0, 0.70710678])
        return np.array([1.0, 0.0, 0.0, 0.0])

    def _advance_exec(self, arm):
        if arm.state == "intro":
            self._note_motion()
            t = min(1.0, arm.intro / 36.0)
            q = (1.0 - t) * SAFE + t * ANCHOR
            self._send(arm, q, OPEN)
            self._jaws(arm, q, OPEN)
            arm.intro += 1
            if t >= 1.0:
                arm.state = "run"
            return
        if arm.state == "idle":
            self._send(arm, SAFE, OPEN)
            self._jaws(arm, SAFE, OPEN)
            return
        if arm.state == "done":
            self._hold(arm)
            return
        if arm.active is None:
            if not arm.ready:
                if not arm.queue and arm.gen is None:
                    arm.state = "done"
                    arm.note = "done"
                else:
                    arm.note = "planning"
                self._hold(arm)
                return
            ti, frames, s = arm.ready[0]
            sup = self.supports.get(ti, [])
            if any(x in self.failed for x in sup):
                arm.ready.pop(0)
                arm.free.add(s)
                self.failed.add(ti)
                arm.n_fail += 1
                arm.n_total -= 1
                self._log("arm%d skips brick %d: support missing" % (arm.i + 1, ti))
                self._hold(arm)
                return
            if any(x not in self.placed for x in sup):
                arm.note = "waiting for the course below"
                self._hold(arm)
                return
            center = self.targets[ti]["center"]
            for other in self.arms:
                if other is arm or other.active is None:
                    continue
                oc = self.targets[other.active[0]]["center"]
                if float(np.linalg.norm(oc[:2] - center[:2])) < NEAR:
                    arm.note = "waiting for arm%d" % (other.i + 1)
                    self._hold(arm)
                    return
            arm.ready.pop(0)
            arm.active = (
                ti,
                np.array([f[0] for f in frames], dtype=np.float64),
                np.array([f[1] for f in frames], dtype=np.float64),
                np.array([f[2] for f in frames], dtype=np.int32),
                np.array([f[3] for f in frames], dtype=np.int32),
                s,
            )
            arm.cursor = 0
            arm.carry_q = self._place_quat(arm, self.targets[ti])
            arm.note = ""
        ti, fq, ff, fc, fs, s = arm.active
        if arm.cursor >= len(fq):
            self.placed.add(ti)
            arm.n_done += 1
            arm.active = None
            arm.which = -1
            arm.offset = None
            return
        q = fq[arm.cursor]
        finger = float(ff[arm.cursor])
        carry = int(fc[arm.cursor])
        snap = int(fs[arm.cursor])
        self._note_motion()
        self._send(arm, q, finger)
        self._jaws(arm, q, finger)
        if carry >= 0:
            if arm.which != carry:
                arm.offset = arm.slots[carry] - self._finger_mid(arm, q)
                arm.which = carry
                self._grip(arm, carry, True)
            self._park(arm, carry, self._finger_mid(arm, q) + arm.offset, arm.carry_q)
        if snap >= 0:
            self._park(arm, snap, self.targets[ti]["center"], arm.carry_q)
            self._lock(arm, snap)
            if arm.which == snap:
                arm.which = -1
                arm.offset = None
        arm.cursor += 1
