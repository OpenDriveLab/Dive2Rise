#!/usr/bin/env python3
"""JT128 point cloud -> raw ball centre -> web demo (UDP :9870).

Per frame this node runs only the *extraction* part of the existing perception code
(`LidarBallExtractor.extract`: reflectivity threshold + clustering + visible-mean centre with ray
offset). The perception package's BallTrackKalman, ThrowTrajectoryEstimator and intercept fit are
NOT used: the page needs raw, uncorrelated measurements for its own release detection (known-gravity
chi^2 fit) and Kalman filter, so every detection is forwarded unfiltered, with the point cloud's
capture stamp (header.stamp).

Frames
  lidar    : JT128 native frame (hesai_lidar).
  Trunk (b): the perception package's frame, with the original goalkeeper mount parameters:
             origin at the LiDAR, R = R_z(pi/2) R_x(pi/2)  (X_b = Z_lidar, Y_b = X_lidar,
             Z_b = Y_lidar), x towards the thrower, y left, z up; the ground is at z_b = -lidar_height.
  field (f): the web demo's frame: origin = robot home spot on the ground, +x towards the thrower,
             +z up.   p_f = Rz(-yaw) (b - [home_x_b, home_y_b, -lidar_height])   (FieldFrame below;
             with yaw = 0: p_f = (x_b - home_x_b, y_b - home_y_b, z_b + lidar_height)).
             The page's goal line is at x_f = -0.6.

Calibrate home_x_b / home_y_b / lidar_height with --calib: put the ball on the ground on the robot's
home spot; the node prints the mean Trunk position and the three values that make it read
(0, 0, ball_radius) in the field frame.

  python3 jt128_web_ball_node.py [--calib]          # bundled ./perception package
  python3 jt128_web_ball_node.py --perception-dir <checkout>   # external copy (tasks/goalkeeper/onboard_perception)
  python3 jt128_web_ball_node.py --replay throw_xxx.jsonl      # no ROS: replay a recorded ball_state log
Unknown arguments are passed through to the extractor's own argument parser
(e.g. --reflectivity-threshold 100, --workspace-x-max 7).

Calibration (web page "Calibration" panel)
  The full LiDAR -> field transform lives in a JSON file (default ~/.config/k1_jt128/calib.json, outside
  the rsync'ed demo dir) and is loaded at start; it overrides --home-x-b/--home-y-b/--lidar-height and
  JT128_LIDAR_TO_BODY_RPY. Model:
      levelled Trunk  b = R(level_rpy) * p_lidar          (level_rpy replaces lidar_to_body_rpy; the
                                                           floor normal is +z_b, heading stays nominal)
      field           f = Rz(-yaw) * (b - [home_x_b, home_y_b, -lidar_height])
  Every UDP ball message also carries "b" (levelled Trunk position) so the page can average captures.
  Control port (UDP 127.0.0.1:9871, JSON, replies go to the normal output port with a "type" field):
      {"cmd": "get"}                                   -> {"type": "calib", ...}
      {"cmd": "set", "calib": {...partial...}}         -> apply + save, {"type": "calib", ...}
      {"cmd": "floor", "frames": 10}                   -> RANSAC floor plane -> {"type": "floor", level_rpy, ...}
      {"cmd": "markers", "frames": 40, "center_f": [x, y], "radius": 0.8, "thr": 100}
                                                       -> accumulated small bright clusters {"type": "markers"}
      {"cmd": "workspace", "x_min": -1.5}              -> extractor workspace x_min (b frame), e.g. to see a
                                                           ball at the goal posts behind the LiDAR plane
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
# "" = the bundled copy in ./perception. A directory = an external checkout with the original package
# layout (<dir>/tasks/goalkeeper/onboard_perception/lidar_ball_extractor_node.py).
DEFAULT_PERCEPTION = ""


def load_perception(perception_dir: str = ""):
    """The LiDAR ball extractor module (LidarBallExtractor, parse_args, pointcloud2_to_xyz_intensity)."""
    if perception_dir:
        sys.path.insert(0, perception_dir)
        from tasks.goalkeeper.onboard_perception import lidar_ball_extractor_node as lbe
    else:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from perception import lidar_ball_extractor_node as lbe
    return lbe

# Detector settings of the original goalkeeper LiDAR pipeline (same JT128_* environment overrides).
def _extractor_argv() -> list[str]:
    e = os.environ.get
    return [
        "--pointcloud-topic", "/lidar_points",
        "--input-frame-id", "hesai_lidar",
        "--output-frame-id", "Trunk",
        "--detector-mode", "reflectivity",
        "--ball-radius", e("JT128_BALL_RADIUS", "0.115"),
        "--reflectivity-threshold", e("JT128_REFLECTIVITY_THRESHOLD", "120"),
        "--reflectivity-use-clusters",
        "--cluster-tolerance", e("JT128_CLUSTER_TOLERANCE", "0.08"),
        "--min-cluster-points", e("JT128_MIN_BRIGHT_POINTS", "2"),
        "--max-reflectivity-cluster-extent", e("JT128_MAX_CLUSTER_EXTENT", "0.35"),
        "--center-offset", e("JT128_CENTER_OFFSET", "0.10"),
        "--min-range", e("JT128_MIN_RANGE", "0.1"),
        "--max-range", e("JT128_MAX_RANGE", "8.0"),
        "--workspace-x-min", e("JT128_WORKSPACE_X_MIN", "0.0"),
        "--workspace-x-max", e("JT128_WORKSPACE_X_MAX", "6.0"),
        "--workspace-y-abs-max", e("JT128_WORKSPACE_Y_ABS_MAX", "2.0"),
        "--workspace-z-min", e("JT128_WORKSPACE_Z_MIN", "-3.0"),
        "--workspace-z-max", e("JT128_WORKSPACE_Z_MAX", "3.0"),
        "--lidar-to-body-xyz", *e("JT128_LIDAR_TO_BODY_XYZ", "0.0 0.0 0.0").split(),
        "--lidar-to-body-rpy", *e("JT128_LIDAR_TO_BODY_RPY", "1.5707963267948966 0.0 1.5707963267948966").split(),
        "--lidar-axis-sign", *e("JT128_LIDAR_AXIS_SIGN", "1.0 1.0 1.0").split(),
    ]


NOMINAL_RPY = (math.pi / 2, 0.0, math.pi / 2)  # lidar_to_body_rpy of the original mount (no tilt)
DEFAULT_CALIB_FILE = os.path.expanduser("~/.config/k1_jt128/calib.json")


def _env_rpy() -> list[float]:
    v = os.environ.get("JT128_LIDAR_TO_BODY_RPY")
    return [float(x) for x in v.split()] if v else list(NOMINAL_RPY)


class FieldFrame:
    """levelled Trunk (b) -> field: f = Rz(-yaw) (b - [home_x_b, home_y_b, -lidar_height]).
    Also holds level_rpy (the extractor's lidar_to_body_rpy) and display-only extras (goal, markers)."""

    KEYS = ("level_rpy", "lidar_height", "home_x_b", "home_y_b", "yaw", "goal", "markers_body", "floor", "home_check", "note")

    def __init__(self, home_x_b: float, home_y_b: float, lidar_height: float, level_rpy=None, yaw: float = 0.0):
        self.home_x_b, self.home_y_b, self.lidar_height = float(home_x_b), float(home_y_b), float(lidar_height)
        self.level_rpy = [float(v) for v in (level_rpy if level_rpy is not None else _env_rpy())]
        self.yaw = float(yaw)
        self.goal = None          # page goal (display only): measured posts, or {"virtual": true, centre_b, yaw, ...}
        self.home_check = None    # last page home confirmation (ball held on the home spot), display only
        self.markers_body = None  # robot marker layout entered on the page
        self.floor = None         # last floor fit summary
        self.note = ""
        self.saved = ""
        self.path = ""

    def __call__(self, p_b) -> list[float]:
        dx, dy = float(p_b[0]) - self.home_x_b, float(p_b[1]) - self.home_y_b
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return [c * dx + s * dy, -s * dx + c * dy, float(p_b[2]) + self.lidar_height]

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.KEYS}
        d.update(saved=self.saved, path=self.path)
        return d

    def update(self, d: dict) -> None:
        for k in self.KEYS:
            if k not in d:
                continue
            v = d[k]
            if k == "level_rpy":
                v = [float(x) for x in v]
                assert len(v) == 3
            elif k in ("lidar_height", "home_x_b", "home_y_b", "yaw"):
                v = float(v)
                assert math.isfinite(v)
            setattr(self, k, v)

    def load(self, path: str) -> bool:
        self.path = path
        if not path or not os.path.isfile(path):
            return False
        d = json.load(open(path, encoding="utf-8"))
        self.update(d)
        self.saved = d.get("saved", "")
        return True

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.saved = time.strftime("%Y-%m-%d %H:%M:%S")
        d = self.to_dict()
        d.pop("path", None)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, self.path)
        # keep a history so a bad calibration can be undone by hand
        with open(self.path + ".history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(d, separators=(",", ":")) + "\n")


def rot_rpy(rpy):
    """Same convention as the extractor's _rotation_from_rpy: Rz(yaw) Ry(pitch) Rx(roll)."""
    import numpy as np
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def rpy_of(R) -> list[float]:
    """Inverse of rot_rpy (ZYX Euler)."""
    pitch = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return [roll, pitch, yaw]


def fit_floor(pts_nominal, rng_seed: int = 0) -> dict:
    """RANSAC + SVD floor plane on points in the *nominal* Trunk frame (no tilt correction).
    Returns the levelling rpy (minimal rotation of the nominal frame that makes the floor normal +z,
    so the heading stays the nominal one), LiDAR height above the floor, tilt and fit quality."""
    import numpy as np
    P = np.asarray(pts_nominal, dtype=np.float64)
    Q = P[P[:, 2] < -0.3]
    if len(Q) < 1000:
        raise ValueError(f"too few low points ({len(Q)}) for a floor fit")
    rng = np.random.default_rng(rng_seed)
    S = Q[rng.choice(len(Q), min(len(Q), 30000), replace=False)]
    best = (0, None, None)
    for _ in range(1500):
        a, b, c = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if abs(n[2]) < 0.7:   # floor within ~45 deg of the nominal horizontal
            continue
        k = int((np.abs((S - a) @ n) < 0.02).sum())
        if k > best[0]:
            best = (k, n, a)
    if best[1] is None:
        raise ValueError("no plane found")
    n, p0 = best[1], best[2]
    for _ in range(3):
        inl = Q[np.abs((Q - p0) @ n) < 0.02]
        p0 = inl.mean(0)
        n = np.linalg.svd(inl - p0, full_matrices=False)[2][2]
        n = n if n[2] > 0 else -n
    res = (inl - p0) @ n
    h = -float(n @ p0)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s, c = np.linalg.norm(v), float(n @ z)
    if s < 1e-12:
        Rc = np.eye(3)
    else:
        k = v / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        ang = math.atan2(s, c)
        Rc = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
    level = rpy_of(Rc @ rot_rpy(NOMINAL_RPY))
    return {
        "level_rpy": [round(v, 6) for v in level],
        "lidar_height": round(h, 4),
        "pitch_deg": round(math.degrees(math.asin(float(n[0]))), 2),   # +: LiDAR looks down towards the thrower
        "roll_deg": round(math.degrees(math.asin(float(n[1]))), 2),
        "tilt_deg": round(math.degrees(math.acos(min(1.0, float(n[2])))), 2),
        "resid_cm": round(float(res.std()) * 100, 2),
        "inliers": int(len(inl)), "candidates": int(len(Q)),
        "extent_x": [round(float(v), 2) for v in np.percentile(inl[:, 0], [1, 99])],
        "extent_y": [round(float(v), 2) for v in np.percentile(inl[:, 1], [1, 99])],
    }


def cluster_points(P, tol: float):
    """Single-linkage clusters (union-find over pairs closer than tol); P small (<~4000)."""
    import numpy as np
    n = len(P)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        d = np.linalg.norm(P[i + 1:] - P[i], axis=1)
        for j in np.nonzero(d < tol)[0] + i + 1:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    return [np.nonzero(roots == r)[0] for r in np.unique(roots)]


class Sender:
    """Ball messages go to the web page (serve.mjs) and to every robot destination (--robot-udp);
    calibration replies only to the page; robot_pose messages to both."""

    def __init__(self, host: str, port: int, log: str, robots: list[tuple[str, int]] | None = None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addr = (host, port)
        self.robots = list(robots or [])
        self.log = Path(log).open("a", encoding="utf-8") if log else None
        self.sent = 0

    def _robots(self, data: bytes) -> None:
        for r in self.robots:
            try:
                self.sock.sendto(data, r)
            except OSError:
                pass  # robot unreachable: never block the page

    def send(self, t: float, p_f: list[float], extra: dict | None = None, net: dict | None = None) -> None:
        msg = {"t": round(t, 6), "p": [round(v, 4) for v in p_f], **(net or {})}
        data = json.dumps(msg, separators=(",", ":")).encode()
        self.sock.sendto(data, self.addr)
        self._robots(data)
        self.sent += 1
        if self.log is not None:
            self.log.write(json.dumps({**msg, **(extra or {})}, separators=(",", ":")) + "\n")
            self.log.flush()

    def send_obj(self, obj: dict, robots: bool = False) -> None:
        """Non-ball message (calibration replies, robot_pose); the page dispatches on "type"."""
        data = json.dumps(obj, separators=(",", ":")).encode()
        self.sock.sendto(data, self.addr)
        if robots:
            self._robots(data)


def run_ros(a: argparse.Namespace, passthrough: list[str], frame: FieldFrame, tx: Sender) -> None:
    lbe = load_perception(a.perception_dir)
    import numpy as np
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2, PointField

    sys.argv = [sys.argv[0], *_extractor_argv(), *passthrough]
    cfg = lbe.parse_args()
    extractor = lbe.LidarBallExtractor(cfg)
    axis_sign = np.asarray(extractor.lidar_axis_sign, dtype=np.float64).reshape(3)
    R_nominal = rot_rpy(NOMINAL_RPY)

    def apply_level() -> None:
        # the extractor only uses R_lidar_to_body at runtime: swap it in place (no restart needed)
        extractor.R_lidar_to_body = rot_rpy(frame.level_rpy).astype(np.float32)

    def set_cfg(name: str, value) -> None:
        try:
            setattr(cfg, name, value)
        except Exception:  # frozen dataclass
            object.__setattr__(cfg, name, value)
    apply_level()
    ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ctl.bind(("127.0.0.1", a.ctl_port))
    ctl.setblocking(False)

    class WebBallNode(Node):
        def __init__(self):
            super().__init__("jt128_web_ball")
            rel = ReliabilityPolicy.RELIABLE if a.qos == "reliable" else ReliabilityPolicy.BEST_EFFORT
            qos = QoSProfile(depth=2, history=HistoryPolicy.KEEP_LAST, reliability=rel)
            self.create_subscription(PointCloud2, cfg.pointcloud_topic, self.cb, qos)
            self.frames = self.hits = 0
            self.last: list[tuple[float, np.ndarray]] = []  # recent raw centres (b) for the soft candidate gate
            self.calib: list[np.ndarray] = []
            self.last_status = time.monotonic()
            self.lat = []
            self.ws_default = float(cfg.workspace_x_min)
            self.ws_expire = None
            self.floor_job = None    # {"id", "need", "pts": [...]}
            # continuous robot pose from the markers (template = calib markers_body), -> page + robot
            from robot_pose import RobotPoseTracker
            self.pose_tr = RobotPoseTracker(None, center=tuple(a.pose_center), radius=a.pose_radius,
                                            yaw_max=math.radians(a.pose_yaw_max)) if a.robot_pose else None
            self.pose_tpl = None
            self.pose_sent = 0
            self.pose_mono = -1e9
            self.marker_job = None   # {"id", "need", "got", "pts": [...], ...}
            self.create_timer(0.05, self.poll_ctl)
            self.get_logger().info(
                f"calibration: {frame.path or '(no file)'} {'loaded ' + frame.saved if frame.saved else '(defaults)'}; "
                f"level_rpy={[round(v, 4) for v in frame.level_rpy]} yaw={math.degrees(frame.yaw):.2f} deg; control udp://127.0.0.1:{a.ctl_port}")
            self.get_logger().info(
                f"{cfg.pointcloud_topic} -> udp://{tx.addr[0]}:{tx.addr[1]}  raw centres, no tracker/KF; "
                f"field = Rz(-{math.degrees(frame.yaw):.2f} deg)(x_b-{frame.home_x_b:.3f}, y_b-{frame.home_y_b:.3f}), z_b+{frame.lidar_height:.3f}; "
                f"refl>={cfg.reflectivity_threshold:g} ball_r={cfg.ball_radius_m:g} centre_offset={cfg.center_offset_m:g}")

        def gate(self, t: float):
            """Soft preference for the candidate nearest to a 2-point extrapolation of the last raw
            centres (only used to rank clusters when several bright blobs are present)."""
            self.last = [(s, p) for s, p in self.last if t - s < 0.2]
            if not self.last:
                return None
            if len(self.last) >= 2 and self.last[-1][0] > self.last[-2][0]:
                (s0, p0), (s1, p1) = self.last[-2], self.last[-1]
                return p1 + (p1 - p0) / (s1 - s0) * (t - s1)
            return self.last[-1][1]

        def cb(self, msg) -> None:
            t0 = time.perf_counter()
            w0 = time.time()
            self.frames += 1
            st = msg.header.stamp
            t = st.sec + st.nanosec * 1e-9
            if not t > 0:
                t = time.monotonic()
            pts, inten = lbe.pointcloud2_to_xyz_intensity(msg, PointField)
            if self.floor_job is not None or self.marker_job is not None:
                self.calib_jobs(pts, inten)
            if self.pose_tr is not None and inten is not None:
                self.track_robot(t, pts, inten)
            if self.pose_tr is not None and self.pose_tr.last_markers is not None and inten is not None:
                pts, inten = self.mask_markers(t, pts, inten)
            ex = extractor.extract(pts, inten, predicted_center_b=self.gate(t))
            if ex is not None:
                c = np.asarray(ex.center_b, dtype=np.float64)
                self.hits += 1
                self.last.append((t, c))
                p_f = frame(c)
                b = [round(float(v), 4) for v in c]
                # latency fields: tw = LiDAR-PC wall clock at send, pr = processing ms (cloud callback -> send),
                # ag = LiDAR-PC wall clock at the callback - capture stamp, ms (meaningful only if the LiDAR clock
                # is synced to the LiDAR PC; else a large constant)
                lat = {"tw": round(time.time(), 6), "pr": round((time.perf_counter() - t0) * 1e3, 2),
                       "ag": round((w0 - t) * 1e3, 1)}
                tx.send(t, p_f, {"p_b": b, "conf": round(float(ex.confidence), 3),
                                 "n": int(ex.points), "method": ex.method}, net={"b": b, "n": int(ex.points), **lat})
                if a.calib:
                    self.calib.append(c)
            self.lat.append((time.perf_counter() - t0) * 1e3)
            self.status(ex)

        # ------------------------------------------------------------ calibration control
        def reply(self, typ: str, req: dict, **kw) -> None:
            tx.send_obj({"type": typ, "id": req.get("id"), **kw})

        def send_calib(self, req: dict, **kw) -> None:
            self.reply("calib", req, calib=frame.to_dict(), workspace_x_min=float(cfg.workspace_x_min),
                       reflectivity_threshold=float(cfg.reflectivity_threshold), ball_radius=float(cfg.ball_radius_m), **kw)

        def poll_ctl(self) -> None:
            while True:
                try:
                    data, _ = ctl.recvfrom(65536)
                except BlockingIOError:
                    return
                except OSError:
                    return
                try:
                    req = json.loads(data.decode("utf-8"))
                    self.handle_cmd(req)
                except Exception as e:  # never let a bad command kill the detector
                    self.get_logger().warn(f"control: {e!r}")
                    try:
                        tx.send_obj({"type": "calib_error", "id": (req or {}).get("id") if isinstance(req, dict) else None, "error": repr(e)})
                    except Exception:
                        pass

        def handle_cmd(self, req: dict) -> None:
            cmd = req.get("cmd")
            if cmd == "get":
                self.send_calib(req)
            elif cmd == "set":
                old_level = list(frame.level_rpy)
                frame.update(req.get("calib") or {})
                if frame.level_rpy != old_level:
                    apply_level()
                    self.last = []
                frame.save()
                self.get_logger().info(f"calibration set + saved -> {frame.path}: {json.dumps(frame.to_dict(), separators=(',', ':'))[:400]}")
                self.send_calib(req, saved=True)
            elif cmd == "workspace":
                # temporary: reverts to the start value after ttl s unless refreshed (page closed mid-calibration)
                x = float(req.get("x_min", self.ws_default))
                set_cfg("workspace_x_min", x)
                self.ws_expire = time.monotonic() + float(req.get("ttl", 120.0)) if x != self.ws_default else None
                self.send_calib(req)
            elif cmd == "floor":
                self.floor_job = {"id": req.get("id"), "need": int(req.get("frames", 10)), "pts": []}
                self.reply("progress", req, job="floor", got=0, need=self.floor_job["need"])
            elif cmd == "markers":
                self.marker_job = {"id": req.get("id"), "need": int(req.get("frames", 40)), "got": 0, "pts": [],
                                   "thr": float(req.get("thr", cfg.reflectivity_threshold)),
                                   "center": [float(v) for v in req.get("center_f", [0.0, 0.0])],
                                   "radius": float(req.get("radius", 0.8)), "zmin": float(req.get("z_min", 0.05)),
                                   "tol": float(req.get("tol", 0.04))}
                self.reply("progress", req, job="markers", got=0, need=self.marker_job["need"])
            else:
                raise ValueError(f"unknown cmd {cmd!r}")

        def calib_jobs(self, pts, inten) -> None:
            L = np.asarray(pts, dtype=np.float64) * axis_sign
            r = np.linalg.norm(L, axis=1)
            fj = self.floor_job
            if fj is not None:
                m = (r > 0.3) & (r < 8.0)
                fj["pts"].append((L[m][::3]) @ R_nominal.T)
                if len(fj["pts"]) % 5 == 0:
                    self.reply("progress", fj, job="floor", got=len(fj["pts"]), need=fj["need"])
                if len(fj["pts"]) >= fj["need"]:
                    self.floor_job = None
                    try:
                        res = fit_floor(np.concatenate(fj["pts"]))
                        res["current"] = {"level_rpy": frame.level_rpy, "lidar_height": frame.lidar_height}
                        self.get_logger().info(f"floor fit: {res}")
                        self.reply("floor", fj, **res)
                    except Exception as e:
                        self.reply("calib_error", fj, error=f"floor fit: {e}")
            mj = self.marker_job
            if mj is not None and inten is not None:
                I = np.asarray(inten, dtype=np.float64)
                m = (I >= mj["thr"]) & (r > 0.3) & (r < 8.0)
                B = L[m] @ rot_rpy(frame.level_rpy).T
                F = np.array([frame(b) for b in B]) if len(B) else np.zeros((0, 3))
                if len(F):
                    k = (np.hypot(F[:, 0] - mj["center"][0], F[:, 1] - mj["center"][1]) < mj["radius"]) & (F[:, 2] > mj["zmin"])
                    for f, b, ii in zip(F[k], B[k], I[m][k]):
                        mj["pts"].append((mj["got"], *f, *b, ii))
                mj["got"] += 1
                if mj["got"] % 10 == 0:
                    self.reply("progress", mj, job="markers", got=mj["got"], need=mj["need"])
                if mj["got"] >= mj["need"]:
                    self.marker_job = None
                    self.finish_markers(mj)

        def to_field(self, pts) -> np.ndarray:
            L = np.asarray(pts, dtype=np.float64) * axis_sign
            B = L @ rot_rpy(frame.level_rpy).T
            c, s_ = math.cos(frame.yaw), math.sin(frame.yaw)
            dx, dy = B[:, 0] - frame.home_x_b, B[:, 1] - frame.home_y_b
            return np.stack([c * dx + s_ * dy, -s_ * dx + c * dy, B[:, 2] + frame.lidar_height], axis=1)

        def mask_markers(self, t, pts, inten):
            """Drop the points around the robot's reflective markers before the ball search: they are bright
            ball-sized blobs, and the extractor's gate (nearest to the last detection) then stays locked on
            them, so a real throw is never picked up."""
            tm, M = self.pose_tr.last_markers
            if t - tm > 2.0:
                return pts, inten
            F = self.to_field(pts)
            near = np.zeros(len(F), dtype=bool)
            for m in M:
                near |= np.sum((F - m) ** 2, axis=1) < a.marker_mask_r ** 2
            if not near.any():
                return pts, inten
            keep = ~near
            return np.asarray(pts)[keep], np.asarray(inten)[keep]

        def track_robot(self, t, pts, inten) -> None:
            tpl = frame.markers_body
            if tpl is not self.pose_tpl:
                self.pose_tpl = tpl
                self.pose_tr.set_template(tpl)
            if self.pose_tr.template is None:
                return
            I = np.asarray(inten, dtype=np.float64)
            L = np.asarray(pts, dtype=np.float64) * axis_sign
            r = np.linalg.norm(L, axis=1)
            m = (I >= a.pose_thr) & (r > 0.3) & (r < 8.0)
            B = L[m] @ rot_rpy(frame.level_rpy).T
            c, s_ = math.cos(frame.yaw), math.sin(frame.yaw)
            dx, dy = B[:, 0] - frame.home_x_b, B[:, 1] - frame.home_y_b
            F = np.stack([c * dx + s_ * dy, -s_ * dx + c * dy, B[:, 2] + frame.lidar_height], axis=1)
            pose = self.pose_tr.add(t, F)
            if pose is not None:
                tx.send_obj({"type": "robot_pose", **pose}, robots=True)
                self.pose_sent += 1
                self.pose_mono = time.monotonic()

        def finish_markers(self, mj: dict) -> None:
            A = np.array(mj["pts"], dtype=np.float64).reshape(-1, 8)
            if len(A) > 4000:
                A = A[np.random.default_rng(0).choice(len(A), 4000, replace=False)]
            out = []
            if len(A):
                for idx in cluster_points(A[:, 1:4], mj["tol"]):
                    q = A[idx]
                    out.append({
                        "f": [round(float(v), 4) for v in q[:, 1:4].mean(0)],
                        "b": [round(float(v), 4) for v in q[:, 4:7].mean(0)],
                        "std_cm": [round(float(v) * 100, 2) for v in q[:, 1:4].std(0)],
                        "extent": round(float(np.ptp(q[:, 1:4], axis=0).max()), 3),
                        "pts": int(len(q)), "frames": int(len(np.unique(q[:, 0]))),
                        "hit_rate": round(len(np.unique(q[:, 0])) / max(mj["got"], 1), 3),
                        "intensity": round(float(q[:, 7].mean()), 1),
                    })
            out.sort(key=lambda c: -c["frames"])
            self.get_logger().info(f"markers: {len(out)} clusters from {len(A)} bright points in {mj['got']} frames")
            self.reply("markers", mj, clusters=out[:20], frames=mj["got"], points=int(len(A)), thr=mj["thr"])

        def status(self, ex) -> None:
            now = time.monotonic()
            if now - self.last_status < 1.0:
                return
            dt = now - self.last_status
            self.last_status = now
            if self.ws_expire is not None and now > self.ws_expire:
                set_cfg("workspace_x_min", self.ws_default)
                self.ws_expire = None
                self.get_logger().info(f"workspace x_min back to {self.ws_default} (calibration page gone)")
                self.send_calib({})
            lat = np.array(self.lat) if self.lat else np.zeros(1)
            s = f"cloud {self.frames / dt:4.1f} Hz  ball {self.hits / dt:4.1f} Hz  proc p50 {np.median(lat):.0f} ms max {lat.max():.0f} ms"
            if ex is not None:
                s += "  last p_f=[{:+.2f} {:+.2f} {:+.2f}]".format(*frame(ex.center_b))
            else:
                s += f"  ({extractor._last_reflectivity_debug.get('reason', '?')})"
            self.get_logger().info(s)
            if self.pose_tr is not None:
                lp = self.pose_tr.last
                s2 = "no marker template" if self.pose_tr.template is None else (
                    f"robot pose x={lp['x']:+.3f} y={lp['y']:+.3f} yaw={math.degrees(lp['yaw']):+.1f}deg rms={lp['rms'] * 100:.1f}cm"
                    if lp and time.monotonic() - self.pose_mono < 2 else "robot pose: markers not found")
                self.get_logger().info(f"{s2}  ({self.pose_sent} sent)")
                self.pose_sent = 0
            self.frames = self.hits = 0
            self.lat = []
            if a.calib and len(self.calib) >= 10:
                C = np.array(self.calib[-100:])
                m, sd = C.mean(0), C.std(0)
                r = cfg.ball_radius_m
                self.get_logger().info(
                    f"CALIB n={len(C)} mean p_b=[{m[0]:+.3f} {m[1]:+.3f} {m[2]:+.3f}] std=[{sd[0]*100:.1f} {sd[1]*100:.1f} {sd[2]*100:.1f}] cm"
                    f"  -> if the ball lies on the home spot: --home-x-b {m[0]:.3f} --home-y-b {m[1]:.3f} --lidar-height {r - m[2]:.3f}")

    rclpy.init()
    node = WebBallNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def run_replay(a: argparse.Namespace, frame: FieldFrame, tx: Sender) -> None:
    """Replay recorded ball_state JSONL (observed frames only) in real time with the original stamps.
    NOTE these logs hold the old tracker's *filtered* position_b, not raw centres - fine for plumbing
    and realism checks, not for noise statistics."""
    rows = []
    for line in open(a.replay, encoding="utf-8"):
        d = json.loads(line)
        if d.get("observed") and d.get("valid", True):
            rows.append((float(d["stamp_monotonic_s"]), d["position_b"]))
    if not rows:
        sys.exit(f"no observed rows in {a.replay}")
    # undo the bridge's x shift if the log was written by the original pipeline's UDP bridge
    sh = json.loads(open(a.replay, encoding="utf-8").readline()).get("radar_ball_translation_m") or [0, 0, 0]
    tx.sock.sendto(b'{"type":"reset"}', tx.addr)
    w0, s0 = time.monotonic(), rows[0][0]
    for s, p in rows:
        while time.monotonic() < w0 + (s - s0):
            time.sleep(0.001)
        p_b = [p[0] - sh[0], p[1] - sh[1], p[2] - sh[2]]
        tx.send(s, frame(p_b), {"p_b": p_b})
    print(f"replayed {len(rows)} detections over {rows[-1][0] - s0:.2f} s from {a.replay}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perception-dir", default=os.environ.get("JT128_PERCEPTION_DIR", DEFAULT_PERCEPTION),
                    help="external perception checkout (original tasks/goalkeeper/onboard_perception layout); "
                         "default: the bundled ./perception package")
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--udp-port", type=int, default=9870)
    ap.add_argument("--home-x-b", type=float, default=float(os.environ.get("K1_HOME_X_B", "0.56")),
                    help="robot home spot x in the Trunk frame (default 0.56 = home 0.56 m in front of the LiDAR, which then sits on the page's goal line; calibrate on site)")
    ap.add_argument("--home-y-b", type=float, default=float(os.environ.get("K1_HOME_Y_B", "0.0")))
    ap.add_argument("--lidar-height", type=float, default=float(os.environ.get("K1_LIDAR_HEIGHT", "1.79")),
                    help="LiDAR origin above the ground (m)")
    ap.add_argument("--log", default="", help="append every sent detection (+ Trunk position, confidence) as JSONL")
    ap.add_argument("--calib", action="store_true", help="print the mean ball position every second (ball resting on the home spot)")
    ap.add_argument("--qos", choices=("reliable", "best_effort"), default="reliable",
                    help="point cloud subscription reliability (FastDDS drops large best-effort clouds)")
    ap.add_argument("--replay", default="", help="replay a recorded ball_state JSONL instead of running ROS")
    ap.add_argument("--calib-file", default=os.environ.get("K1_CALIB_FILE", DEFAULT_CALIB_FILE),
                    help="calibration JSON written by the web page (loaded at start, overrides --home-*/--lidar-height/"
                         "JT128_LIDAR_TO_BODY_RPY); '' = none")
    ap.add_argument("--ctl-port", type=int, default=9871, help="UDP control port (127.0.0.1) for the web page")
    ap.add_argument("--robot-udp", default=os.environ.get("K1_ROBOT_UDP", ""),
                    help="also send ball + robot_pose messages to these robots, 'host:port[,host:port]' "
                         "(gk_robot/run.py --ball live listens on 9872)")
    ap.add_argument("--robot-pose", action="store_true",
                    help="track the robot markers continuously and send robot_pose messages (needs the page's marker "
                         "template; deferred to the final stage, off by default)")
    ap.add_argument("--pose-thr", type=float, default=float(os.environ.get("K1_POSE_THR", "100")),
                    help="marker reflectivity threshold (page step 4 default 100)")
    ap.add_argument("--pose-yaw-max", type=float, default=60.0,
                    help="deg: only marker fits with the robot facing the thrower (back to the LiDAR) within this; "
                         "a 180 deg flipped fit is never sent")
    ap.add_argument("--marker-mask-r", type=float, default=0.12,
                    help="m: with --robot-pose, points this close to the fitted robot markers are hidden from the ball search")
    ap.add_argument("--pose-radius", type=float, default=1.0, help="markers searched within this of the last pose / --pose-center (m)")
    ap.add_argument("--pose-center", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"),
                    help="field xy where the robot stands (= gk_robot run.py --home X Y), first search centre for the markers")
    a, passthrough = ap.parse_known_args()
    frame = FieldFrame(a.home_x_b, a.home_y_b, a.lidar_height)
    frame.load(a.calib_file)
    robots = [(h, int(p)) for h, p in (x.rsplit(":", 1) for x in a.robot_udp.split(",") if x.strip())]
    tx = Sender(a.udp_host, a.udp_port, a.log, robots)
    if a.replay:
        run_replay(a, frame, tx)
    else:
        run_ros(a, passthrough, frame, tx)


if __name__ == "__main__":
    main()
