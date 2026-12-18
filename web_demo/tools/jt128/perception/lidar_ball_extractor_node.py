from __future__ import annotations

import argparse
import json
import math
import threading
import time
from dataclasses import dataclass, field
from collections import deque
from typing import Sequence

import numpy as np

from .ball_state import BallState, ball_state_to_json_payload, source_code
from .ball_tracker import BallTrackKalman, BallTrackerCfg, TrackResult


GOALKEEPER_GOAL_WIDTH_M = 2.60
GOALKEEPER_GOAL_HEIGHT_M = 1.68
GOALKEEPER_NEAR_SIDE_HALF_WIDTH_M = 0.75
GOALKEEPER_STEP_MAX_HEIGHT_M = 0.35
GOALKEEPER_JUMP_MIN_HEIGHT_M = 0.95
GOALKEEPER_10_REGION_NAMES = (
    "lefthand",
    "righthand",
    "leftjump",
    "rightjump",
    "leftstep",
    "rightstep",
    "leftdive",
    "rightdive",
    "leftjumpfall",
    "rightjumpfall",
)


def goalkeeper_region_from_target_yz(target_y: float, target_z: float) -> str:
    y = float(target_y)
    z = float(target_z)
    abs_y = abs(y)
    side = "left" if y >= 0.0 else "right"
    if abs_y <= GOALKEEPER_NEAR_SIDE_HALF_WIDTH_M:
        if z < GOALKEEPER_STEP_MAX_HEIGHT_M:
            return f"{side}step"
        if z < GOALKEEPER_JUMP_MIN_HEIGHT_M:
            return f"{side}hand"
        return f"{side}jump"
    return f"{side}dive" if z < GOALKEEPER_JUMP_MIN_HEIGHT_M else f"{side}jumpfall"


def predict_goalkeeper_intercept(
    pos_b: np.ndarray,
    vel_b: np.ndarray,
    *,
    target_x_b: float,
    min_approach_speed: float,
    max_time_s: float,
    gravity_z: float,
) -> dict:
    pos = np.asarray(pos_b, dtype=np.float32).reshape(3)
    vel = np.asarray(vel_b, dtype=np.float32).reshape(3)
    vx = float(vel[0])
    if vx >= -abs(float(min_approach_speed)):
        t = float(max_time_s)
        valid = False
    else:
        t = (float(target_x_b) - float(pos[0])) / vx
        t = max(0.0, min(float(max_time_s), t))
        valid = True
    target = np.asarray(
        [
            float(target_x_b),
            float(pos[1]) + float(vel[1]) * t,
            float(pos[2]) + float(vel[2]) * t + 0.5 * float(gravity_z) * t * t,
        ],
        dtype=np.float32,
    )
    target_in_goal = (
        abs(float(target[1])) <= 0.5 * GOALKEEPER_GOAL_WIDTH_M
        and 0.0 <= float(target[2]) <= GOALKEEPER_GOAL_HEIGHT_M
    )
    region_name = goalkeeper_region_from_target_yz(float(target[1]), float(target[2]))
    return {
        "valid": bool(valid and target_in_goal),
        "target_b": target,
        "contact_time_s": float(t),
        "region_name": region_name,
        "region_id": int(GOALKEEPER_10_REGION_NAMES.index(region_name)),
        "reason": "valid" if valid and target_in_goal else "target_out_of_goal",
    }


def predict_goalkeeper_intercept_from_observations(
    observations: Sequence[tuple[float, np.ndarray]],
    *,
    target_x_b: float,
    min_approach_speed: float,
    max_time_s: float,
    gravity_z: float,
    min_observations: int = 3,
) -> dict:
    """Fit the latest real observations and predict the goal-plane crossing.

    x/y are fitted linearly and z is fitted linearly after removing known
    gravity. The fit is intentionally based on observations only; Kalman coast
    points must never be treated as additional measurements.
    """
    needed = max(2, int(min_observations))
    if len(observations) < needed:
        return {"valid": False, "reason": f"need_{needed}_observations"}
    recent = list(observations)[-5:]
    times = np.asarray([float(item[0]) for item in recent], dtype=np.float64)
    positions = np.asarray([item[1] for item in recent], dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(times).all() or not np.isfinite(positions).all():
        return {"valid": False, "reason": "nonfinite_observations"}
    if np.any(np.diff(times) <= 1.0e-4):
        return {"valid": False, "reason": "non_monotonic_observations"}
    forward_steps = np.diff(positions[:, 0])
    if forward_steps.size and float(np.mean(forward_steps <= 0.03)) < 0.75:
        return {"valid": False, "reason": "not_continuously_approaching_goal"}
    end_t = float(times[-1])
    tau = times - end_t
    if float(np.ptp(tau)) < 1.0e-4:
        return {"valid": False, "reason": "short_observation_duration"}

    design = np.stack([np.ones_like(tau), tau], axis=1)
    try:
        x_end, vx = np.linalg.lstsq(design, positions[:, 0], rcond=None)[0]
        y_end, vy = np.linalg.lstsq(design, positions[:, 1], rcond=None)[0]
        z_without_gravity = positions[:, 2] - 0.5 * float(gravity_z) * tau * tau
        z_end, vz = np.linalg.lstsq(design, z_without_gravity, rcond=None)[0]
    except np.linalg.LinAlgError:
        return {"valid": False, "reason": "fit_failed"}

    if not all(math.isfinite(v) for v in (x_end, y_end, z_end, vx, vy, vz)):
        return {"valid": False, "reason": "nonfinite_fit"}
    if vx >= -abs(float(min_approach_speed)):
        return {"valid": False, "reason": "not_approaching_goal"}
    t_goal = (float(target_x_b) - float(x_end)) / float(vx)
    if not math.isfinite(t_goal) or t_goal < 0.0 or t_goal > float(max_time_s):
        return {"valid": False, "reason": "bad_goal_time"}

    target = np.asarray(
        [
            float(target_x_b),
            float(y_end) + float(vy) * t_goal,
            float(z_end) + float(vz) * t_goal + 0.5 * float(gravity_z) * t_goal * t_goal,
        ],
        dtype=np.float32,
    )
    target_in_goal = (
        abs(float(target[1])) <= 0.5 * GOALKEEPER_GOAL_WIDTH_M
        and 0.0 <= float(target[2]) <= GOALKEEPER_GOAL_HEIGHT_M
    )
    region_name = goalkeeper_region_from_target_yz(float(target[1]), float(target[2]))
    return {
        "valid": bool(target_in_goal),
        "target_b": target,
        "contact_time_s": float(t_goal),
        "region_name": region_name,
        "region_id": int(GOALKEEPER_10_REGION_NAMES.index(region_name)),
        "fit_observations": len(recent),
        "fit_velocity_b": [float(vx), float(vy), float(vz)],
        "fit_source": "latest_observations_gravity",
        "reason": "valid" if target_in_goal else "target_out_of_goal",
    }


def default_lidar_tracker_cfg() -> BallTrackerCfg:
    return BallTrackerCfg(
        confirm_hits=3,
        max_coast_s=0.25,
        max_predict_dt_s=0.12,
        measurement_noise=0.16,
        process_pos_noise=0.02,
        process_vel_noise=1.2,
        max_reacquire_jump_m=0.45,
        # Real test throws reach about 14.6 m/s. Keep margin for 10-20 Hz
        # LiDAR timing while the observation-history guard rejects jumps.
        max_ball_speed_mps=20.0,
        # Match RoboNaldo's constant-velocity center tracker. Gravity belongs
        # to the throw prediction, not to the measured ball position.
        gravity_z_mps2=0.0,
    )


@dataclass
class LidarBallExtractorCfg:
    pointcloud_topic: str = "/livox/lidar"
    output_topic: str = "/goalkeeper/ball_state"
    input_frame_id: str = "livox_frame"
    output_frame_id: str = "Trunk"
    detector_mode: str = "reflectivity"
    ball_radius_m: float = 0.115
    reflectivity_threshold: float = 140.0
    center_offset_m: float = 0.085
    core_radius_m: float = 0.20
    shell_tolerance_m: float = 0.01
    reflectivity_use_clusters: bool = False
    max_reflectivity_cluster_extent_m: float = 0.60
    temporal_candidate_gate_m: float = 0.75
    predicted_bright_fallback_radius_m: float = 0.35
    radius_tolerance_m: float = 0.055
    cluster_tolerance_m: float = 0.08
    voxel_size_m: float = 0.025
    min_cluster_points: int = 5
    max_cluster_points: int = 500
    max_frame_points: int = 120_000
    min_range_m: float = 0.05
    max_range_m: float = 10.0
    workspace_x_min: float = 0.0
    workspace_x_max: float = 3.0
    workspace_y_abs_max: float = 1.3
    workspace_z_min: float = -0.5
    workspace_z_max: float = 2.5
    range_gate_enabled: bool = False
    range_gate_y_abs_max: float = 2.5
    range_gate_z_min: float = -0.2
    range_gate_z_max: float = 2.5
    range_gate_goal_x: float | None = None
    range_gate_curtain_x: float | None = None
    range_gate_goal_min_x: float = 0.35
    range_gate_goal_max_x: float = 8.0
    range_gate_goal_margin_m: float = 0.05
    range_gate_goal_y_margin_m: float = 0.20
    range_gate_curtain_margin_m: float = 0.05
    range_gate_bin_size_m: float = 0.12
    range_gate_goal_front_percentile: float = 30.0
    range_gate_goal_fit_band_m: float = 0.25
    range_gate_goal_fit_max_residual_m: float = 0.25
    range_gate_min_goal_points: int = 30
    range_gate_min_curtain_points: int = 30
    range_gate_curtain_percentile: float = 50.0
    range_gate_goal_top_z: float | None = None
    range_gate_goal_top_z_min: float = 1.45
    range_gate_goal_top_z_max: float = 1.75
    range_gate_goal_top_middle_y_abs_max: float = 0.35
    range_gate_goal_top_x_band_m: float = 0.30
    range_gate_goal_top_x_min: float | None = None
    range_gate_goal_top_bin_size_m: float = 0.05
    range_gate_min_top_points: int = 3
    range_gate_min_top_layer_points: int = 8
    range_gate_goal_wall_gap_m: float = 0.20
    range_gate_goal_width_m: float = 2.6
    range_gate_freeze_goal: bool = True
    range_gate_side_x_band_m: float = 0.18
    range_gate_side_y_bin_size_m: float = 0.08
    range_gate_min_side_points: int = 8
    range_gate_side_min_abs_y: float = 1.50
    range_gate_side_min_z_span_m: float = 0.40
    range_gate_keep_without_estimate: bool = True
    range_gate_lock_once: bool = True
    max_bbox_extent_m: float = 0.36
    min_bbox_extent_m: float = 0.035
    max_sphere_residual_m: float = 0.045
    min_confidence: float = 0.20
    status_every_s: float = 1.0
    publish_invalid_every_s: float = 0.05
    realtime_expected_hz: float = 0.0
    visualize: bool = False
    viz_frame_id: str = "livox_frame"
    viz_topic_prefix: str = "/goalkeeper/lidar_ball"
    viz_cloud_max_points: int = 3000
    viz_ball_points: int = 480
    viz_show_raw: bool = False
    viz_publish_every_s: float = 0.10
    debug_heartbeat: bool = True
    lidar_to_body_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lidar_to_body_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lidar_axis_sign: tuple[float, float, float] = (1.0, 1.0, 1.0)
    prediction_target_x_b: float = 0.0
    prediction_min_approach_speed: float = 0.20
    prediction_max_time_s: float = 1.50
    prediction_gravity_z: float = -9.81
    prediction_min_observations: int = 3
    prediction_restart_gap_s: float = 0.45
    tracker: BallTrackerCfg = field(default_factory=default_lidar_tracker_cfg)


@dataclass(frozen=True)
class BallExtraction:
    center_b: np.ndarray
    radius_m: float
    confidence: float
    points: int
    bbox_extent_m: np.ndarray
    fit_residual_m: float
    method: str
    in_shell_points: int = 0
    candidate_points: int = 0
    candidate_points_b: np.ndarray | None = None


@dataclass(frozen=True)
class RangeGateEstimate:
    goal_plane: tuple[float, float, float] | None
    curtain_x: float | None
    lower_x: float | None
    y_abs_max: float
    z_min: float
    z_max: float
    goal_points: int
    curtain_points: int
    goal_residual_m: float | None
    goal_top_x: float | None
    goal_top_z: float | None
    goal_top_points: int
    goal_top_y_min: float | None
    goal_top_y_max: float | None
    goal_wall_x: float | None
    goal_wall_points: int
    goal_side_left_y: float | None
    goal_side_right_y: float | None
    goal_side_left_points: int
    goal_side_right_points: int
    goal_center_y: float | None
    goal_frozen: bool
    locked: bool = False


@dataclass(frozen=True)
class FrozenGoalEstimate:
    top_x: float
    top_z: float
    top_y_min: float | None
    top_y_max: float | None
    center_y: float
    left_y: float
    right_y: float
    wall_x: float | None


def _rotation_from_rpy(rpy: Sequence[float]) -> np.ndarray:
    roll, pitch, yaw = [float(v) for v in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float32)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return rz @ ry @ rx


def _pointcloud2_dtype(msg, point_field_cls) -> np.dtype:
    endian = ">" if msg.is_bigendian else "<"
    datatype_map = {
        point_field_cls.INT8: ("i1", 1),
        point_field_cls.UINT8: ("u1", 1),
        point_field_cls.INT16: ("i2", 2),
        point_field_cls.UINT16: ("u2", 2),
        point_field_cls.INT32: ("i4", 4),
        point_field_cls.UINT32: ("u4", 4),
        point_field_cls.FLOAT32: ("f4", 4),
        point_field_cls.FLOAT64: ("f8", 8),
    }
    names: list[str] = []
    formats: list[object] = []
    offsets: list[int] = []
    for field in msg.fields:
        if field.datatype not in datatype_map:
            continue
        dtype_code, dtype_size = datatype_map[field.datatype]
        dtype = dtype_code if dtype_size == 1 else endian + dtype_code
        names.append(field.name)
        formats.append(dtype if field.count == 1 else (dtype, (field.count,)))
        offsets.append(int(field.offset))
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": int(msg.point_step)})


def pointcloud2_to_xyz_intensity(msg, point_field_cls) -> tuple[np.ndarray, np.ndarray | None]:
    dtype = _pointcloud2_dtype(msg, point_field_cls)
    required = {"x", "y", "z"}
    if not required.issubset(dtype.names or ()):
        missing = sorted(required - set(dtype.names or ()))
        raise ValueError(f"PointCloud2 is missing required fields: {missing}")

    row_points_bytes = int(msg.width) * int(msg.point_step)
    if int(msg.row_step) == row_points_bytes:
        cloud = np.frombuffer(msg.data, dtype=dtype, count=int(msg.width) * int(msg.height))
    else:
        rows = []
        for row_idx in range(int(msg.height)):
            start = row_idx * int(msg.row_step)
            stop = start + row_points_bytes
            rows.append(np.frombuffer(msg.data[start:stop], dtype=dtype, count=int(msg.width)))
        cloud = np.concatenate(rows) if rows else np.empty(0, dtype=dtype)

    xyz = np.empty((cloud.shape[0], 3), dtype=np.float32)
    xyz[:, 0] = cloud["x"]
    xyz[:, 1] = cloud["y"]
    xyz[:, 2] = cloud["z"]
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    intensity = None
    # Livox ROS2 drivers use both `intensity` and `reflectivity` depending on
    # the message/driver version. Treat either field as the reflectivity input.
    for field_name in ("reflectivity", "intensity", "reflectance"):
        if field_name in (dtype.names or ()):
            intensity = np.asarray(cloud[field_name], dtype=np.float32)[finite]
            break
    return xyz, intensity


def pointcloud2_to_xyz(msg, point_field_cls) -> np.ndarray:
    xyz, _ = pointcloud2_to_xyz_intensity(msg, point_field_cls)
    return xyz


def xyz_to_pointcloud2(points: np.ndarray, *, frame_id: str, stamp, pointcloud_cls, point_field_cls):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    msg = pointcloud_cls()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(points.shape[0])
    msg.fields = [
        point_field_cls(name="x", offset=0, datatype=point_field_cls.FLOAT32, count=1),
        point_field_cls(name="y", offset=4, datatype=point_field_cls.FLOAT32, count=1),
        point_field_cls(name="z", offset=8, datatype=point_field_cls.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = bool(np.isfinite(points).all())
    msg.data = np.ascontiguousarray(points, dtype=np.float32).tobytes()
    return msg


def xyzi_to_pointcloud2(
    points: np.ndarray,
    intensity: np.ndarray,
    *,
    frame_id: str,
    stamp,
    pointcloud_cls,
    point_field_cls,
):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    intensity = np.asarray(intensity, dtype=np.float32).reshape(-1)
    if intensity.shape[0] != points.shape[0]:
        raise ValueError("Point and intensity counts must match for xyzi PointCloud2.")

    cloud = np.empty(points.shape[0], dtype=[
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
    ])
    cloud["x"] = points[:, 0]
    cloud["y"] = points[:, 1]
    cloud["z"] = points[:, 2]
    cloud["intensity"] = intensity

    msg = pointcloud_cls()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(points.shape[0])
    msg.fields = [
        point_field_cls(name="x", offset=0, datatype=point_field_cls.FLOAT32, count=1),
        point_field_cls(name="y", offset=4, datatype=point_field_cls.FLOAT32, count=1),
        point_field_cls(name="z", offset=8, datatype=point_field_cls.FLOAT32, count=1),
        point_field_cls(name="intensity", offset=12, datatype=point_field_cls.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = bool(np.isfinite(points).all() and np.isfinite(intensity).all())
    msg.data = cloud.tobytes()
    return msg


def xyzrgb_to_pointcloud2(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    frame_id: str,
    stamp,
    pointcloud_cls,
    point_field_cls,
):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if colors.shape[0] != points.shape[0]:
        raise ValueError("Point and color counts must match for xyzrgb PointCloud2.")

    packed = (
        (colors[:, 0].astype(np.uint32) << 16)
        | (colors[:, 1].astype(np.uint32) << 8)
        | colors[:, 2].astype(np.uint32)
    )
    rgb_float = packed.view(np.float32)
    cloud = np.empty(points.shape[0], dtype=[
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("rgb", "<f4"),
    ])
    cloud["x"] = points[:, 0]
    cloud["y"] = points[:, 1]
    cloud["z"] = points[:, 2]
    cloud["rgb"] = rgb_float

    msg = pointcloud_cls()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(points.shape[0])
    msg.fields = [
        point_field_cls(name="x", offset=0, datatype=point_field_cls.FLOAT32, count=1),
        point_field_cls(name="y", offset=4, datatype=point_field_cls.FLOAT32, count=1),
        point_field_cls(name="z", offset=8, datatype=point_field_cls.FLOAT32, count=1),
        point_field_cls(name="rgb", offset=12, datatype=point_field_cls.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = bool(np.isfinite(points).all())
    msg.data = cloud.tobytes()
    return msg


def sphere_points(center: np.ndarray, radius: float, count: int) -> np.ndarray:
    count = max(24, int(count))
    center = np.asarray(center, dtype=np.float32).reshape(3)
    idx = np.arange(count, dtype=np.float32)
    golden = np.float32(np.pi * (3.0 - np.sqrt(5.0)))
    z = 1.0 - 2.0 * (idx + 0.5) / float(count)
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = golden * idx
    unit = np.column_stack((np.cos(theta) * r_xy, np.sin(theta) * r_xy, z)).astype(np.float32)
    return center.reshape(1, 3) + unit * float(radius)


class LidarBallExtractor:
    """Extract a bright soccer ball from a Livox point cloud."""

    def __init__(self, cfg: LidarBallExtractorCfg):
        self.cfg = cfg
        self.R_lidar_to_body = _rotation_from_rpy(cfg.lidar_to_body_rpy)
        self.t_lidar_to_body = np.asarray(cfg.lidar_to_body_xyz, dtype=np.float32).reshape(3)
        self.lidar_axis_sign = np.asarray(cfg.lidar_axis_sign, dtype=np.float32).reshape(3)
        if not np.all(np.isfinite(self.lidar_axis_sign)) or np.any(np.abs(np.abs(self.lidar_axis_sign) - 1.0) > 1.0e-6):
            raise ValueError(f"lidar_axis_sign must contain only +/-1 values, got {self.lidar_axis_sign}.")
        self._last_range_gate: RangeGateEstimate | None = None
        self._frozen_goal: FrozenGoalEstimate | None = None
        self._range_gate_locked = False
        self._last_reflectivity_debug: dict[str, object] = {
            "candidate_points": 0,
            "reason": "not_run",
        }

    @property
    def lidar_origin_b(self) -> np.ndarray:
        return self.t_lidar_to_body.astype(np.float32, copy=True)

    def points_lidar_to_body(self, points_lidar: np.ndarray) -> np.ndarray:
        points_lidar = np.asarray(points_lidar, dtype=np.float32).reshape(-1, 3)
        if points_lidar.size == 0:
            return points_lidar.reshape(0, 3)
        points_convention = points_lidar * self.lidar_axis_sign.reshape(1, 3)
        return points_convention @ self.R_lidar_to_body.T + self.t_lidar_to_body

    def points_body_to_lidar(self, points_b: np.ndarray) -> np.ndarray:
        points_b = np.asarray(points_b, dtype=np.float32).reshape(-1, 3)
        if points_b.size == 0:
            return points_b.reshape(0, 3)
        points_convention = (points_b - self.t_lidar_to_body.reshape(1, 3)) @ self.R_lidar_to_body
        return points_convention * self.lidar_axis_sign.reshape(1, 3)

    def extract(
        self,
        points_lidar: np.ndarray,
        intensity: np.ndarray | None = None,
        predicted_center_b: np.ndarray | None = None,
    ) -> BallExtraction | None:
        points_lidar = np.asarray(points_lidar, dtype=np.float32).reshape(-1, 3)
        if points_lidar.size == 0:
            return None
        if intensity is not None:
            intensity = np.asarray(intensity, dtype=np.float32).reshape(-1)
            if intensity.shape[0] != points_lidar.shape[0]:
                intensity = None
        if points_lidar.shape[0] > int(self.cfg.max_frame_points):
            stride = int(np.ceil(points_lidar.shape[0] / float(self.cfg.max_frame_points)))
            points_lidar = points_lidar[::stride]
            if intensity is not None:
                intensity = intensity[::stride]

        points_b = self.points_lidar_to_body(points_lidar)
        self._update_range_gate(points_b)
        mode = str(self.cfg.detector_mode).lower()
        if mode in ("auto", "reflectivity"):
            extraction = self._extract_reflectivity(points_b, intensity, predicted_center_b)
            if extraction is not None or mode == "reflectivity":
                return extraction

        points_b = self._filter_candidates(points_b)
        if points_b.shape[0] < int(self.cfg.min_cluster_points):
            return None

        if self.cfg.voxel_size_m > 0.0:
            points_b = self._voxel_downsample(points_b, float(self.cfg.voxel_size_m))
        clusters = self._clusters(points_b)
        best: BallExtraction | None = None
        for cluster in clusters:
            candidate = self._score_cluster(cluster)
            if candidate is not None and (best is None or candidate.confidence > best.confidence):
                best = candidate
        return best

    def _extract_reflectivity(
        self,
        points_b: np.ndarray,
        intensity: np.ndarray | None,
        predicted_center_b: np.ndarray | None = None,
    ) -> BallExtraction | None:
        self._last_reflectivity_debug = {"candidate_points": 0, "reason": "no_intensity"}
        if intensity is None:
            return None

        candidate_mask = self._candidate_mask(points_b)
        bright = points_b[(intensity >= float(self.cfg.reflectivity_threshold)) & candidate_mask]
        candidates = bright
        self._last_reflectivity_debug = {
            "candidate_points": int(candidates.shape[0]),
            "reason": "bright_candidates",
        }
        if int(candidates.shape[0]) < int(self.cfg.min_cluster_points):
            self._last_reflectivity_debug["reason"] = "too_few_bright_candidates"
            return None

        if self.cfg.reflectivity_use_clusters:
            clusters = self._clusters(candidates)
        else:
            clusters = [candidates]

        best: BallExtraction | None = None
        best_score = -float("inf")
        predicted = None if predicted_center_b is None else np.asarray(predicted_center_b, dtype=np.float32).reshape(3)
        for cluster in clusters:
            extraction = self._extract_reflectivity_visible_mean(cluster)
            if extraction is None:
                self._last_reflectivity_debug["reason"] = "center_outside_workspace"
                continue
            score = float(extraction.confidence)
            if predicted is not None and np.isfinite(predicted).all():
                distance = float(np.linalg.norm(extraction.center_b - predicted))
                gate = max(float(self.cfg.temporal_candidate_gate_m), 1.0e-6)
                # Prefer candidates near the predicted track, but do not lose a
                # fast ball completely when a 10 Hz frame moves beyond the gate.
                score += 1.0 - min(1.0, distance / gate)
                if distance > gate:
                    self._last_reflectivity_debug["reason"] = "temporal_gate_soft"
            if best is None or score > best_score:
                best = extraction
                best_score = score

        # A fast ball can produce several bright points on the same ball that
        # are too far apart for the voxel-cell clusterer to connect. When a
        # track prediction exists, recover only points close to that prediction
        # instead of accepting all bright points in the workspace.
        fallback_radius = max(float(self.cfg.predicted_bright_fallback_radius_m), 0.0)
        if best is None and predicted is not None and np.isfinite(predicted).all() and fallback_radius > 0.0:
            distances = np.linalg.norm(candidates.astype(np.float64) - predicted.astype(np.float64).reshape(1, 3), axis=1)
            near_predicted = candidates[distances <= fallback_radius]
            self._last_reflectivity_debug["predicted_near_points"] = int(near_predicted.shape[0])
            if near_predicted.shape[0] >= int(self.cfg.min_cluster_points):
                fallback = self._extract_reflectivity_visible_mean(
                    near_predicted,
                    method="reflectivity_predicted_fallback",
                )
                if fallback is not None:
                    best = fallback
                    best_score = float(fallback.confidence) + 2.0
                    self._last_reflectivity_debug["reason"] = "predicted_bright_fallback"
        if best is None and self._last_reflectivity_debug.get("reason") == "bright_candidates":
            self._last_reflectivity_debug["reason"] = "no_bright_cluster" if not clusters else "no_accepted_candidate"
        elif best is not None:
            if self._last_reflectivity_debug.get("reason") != "predicted_bright_fallback":
                self._last_reflectivity_debug["reason"] = "accepted"
        return best

    def _extract_reflectivity_visible_mean(
        self,
        candidates: np.ndarray,
        *,
        method: str = "reflectivity_visible_mean",
    ) -> BallExtraction | None:
        candidate_count = int(candidates.shape[0])
        if candidate_count < int(self.cfg.min_cluster_points):
            return None

        visible_mean = candidates.mean(axis=0).astype(np.float64)
        d_to_mean = np.linalg.norm(candidates.astype(np.float64) - visible_mean.reshape(1, 3), axis=1)
        core = candidates[d_to_mean < float(self.cfg.core_radius_m)]
        visible_points = core if core.shape[0] > 0 else candidates
        surface_center = visible_points.mean(axis=0).astype(np.float64)

        bbox_min = candidates.min(axis=0)
        bbox_max = candidates.max(axis=0)
        extents = (bbox_max - bbox_min).astype(np.float32)
        if float(extents.max()) > float(self.cfg.max_reflectivity_cluster_extent_m):
            return None

        direction = surface_center - self.lidar_origin_b.astype(np.float64)
        norm = float(np.linalg.norm(direction))
        if norm > 1.0e-6:
            center_b = surface_center + direction / norm * float(self.cfg.center_offset_m)
        else:
            center_b = surface_center
        center_b = center_b.astype(np.float32)
        if not self._center_in_workspace(center_b):
            return None

        d_shell = np.linalg.norm(candidates - center_b.reshape(1, 3), axis=1)
        shell_tol = float(self.cfg.shell_tolerance_m)
        in_shell = (d_shell < float(self.cfg.ball_radius_m) + shell_tol) & (
            d_shell > float(self.cfg.ball_radius_m) - shell_tol
        )
        in_shell_count = int(in_shell.sum())

        count_score = min(1.0, candidate_count / float(max(int(self.cfg.min_cluster_points) * 4, 1)))
        shell_score = min(1.0, in_shell_count / float(max(int(self.cfg.min_cluster_points), 1)))
        confidence = float(np.clip(0.75 * count_score + 0.25 * shell_score, float(self.cfg.min_confidence), 1.0))

        return BallExtraction(
            center_b=center_b,
            radius_m=float(self.cfg.ball_radius_m),
            confidence=confidence,
            points=candidate_count,
            bbox_extent_m=extents,
            fit_residual_m=float("inf"),
            method=method,
            in_shell_points=in_shell_count,
            candidate_points=candidate_count,
            candidate_points_b=candidates.astype(np.float32, copy=True),
        )

    def _filter_workspace(self, points_b: np.ndarray) -> np.ndarray:
        return points_b[self._workspace_mask(points_b)]

    def _filter_candidates(self, points_b: np.ndarray) -> np.ndarray:
        return points_b[self._candidate_mask(points_b)]

    def _workspace_mask(self, points_b: np.ndarray) -> np.ndarray:
        sensor = self.lidar_origin_b
        rel = points_b - sensor.reshape(1, 3)
        r2 = np.sum(rel * rel, axis=1)
        mask = (r2 >= float(self.cfg.min_range_m) ** 2) & (r2 <= float(self.cfg.max_range_m) ** 2)
        mask &= (points_b[:, 0] >= float(self.cfg.workspace_x_min)) & (points_b[:, 0] <= float(self.cfg.workspace_x_max))
        mask &= np.abs(points_b[:, 1]) <= float(self.cfg.workspace_y_abs_max)
        mask &= (points_b[:, 2] >= float(self.cfg.workspace_z_min)) & (points_b[:, 2] <= float(self.cfg.workspace_z_max))
        return mask

    def _range_yz_mask(self, points_b: np.ndarray) -> np.ndarray:
        sensor = self.lidar_origin_b
        rel = points_b - sensor.reshape(1, 3)
        r2 = np.sum(rel * rel, axis=1)
        mask = np.isfinite(points_b).all(axis=1)
        mask &= (r2 >= float(self.cfg.min_range_m) ** 2) & (r2 <= float(self.cfg.max_range_m) ** 2)
        mask &= np.abs(points_b[:, 1]) <= float(self.cfg.range_gate_y_abs_max)
        mask &= (points_b[:, 2] >= float(self.cfg.range_gate_z_min)) & (
            points_b[:, 2] <= float(self.cfg.range_gate_z_max)
        )
        return mask

    def _candidate_mask(self, points_b: np.ndarray) -> np.ndarray:
        if not self.cfg.range_gate_enabled:
            return self._workspace_mask(points_b)

        mask = self._range_yz_mask(points_b)
        gate = self._last_range_gate
        if gate is None:
            if not self.cfg.range_gate_keep_without_estimate:
                return np.zeros(points_b.shape[0], dtype=bool)
            mask &= (points_b[:, 0] >= float(self.cfg.workspace_x_min)) & (
                points_b[:, 0] <= float(self.cfg.workspace_x_max)
            )
            return mask

        if gate.lower_x is not None:
            lower_x = max(float(gate.lower_x), float(self.cfg.workspace_x_min))
            mask &= points_b[:, 0] >= lower_x
        elif not self.cfg.range_gate_keep_without_estimate:
            return np.zeros(points_b.shape[0], dtype=bool)
        else:
            mask &= points_b[:, 0] >= float(self.cfg.workspace_x_min)

        upper_x = self._goal_x_for_points(points_b, gate)
        if upper_x is not None:
            mask &= points_b[:, 0] <= upper_x + float(self.cfg.range_gate_goal_margin_m)
        elif not self.cfg.range_gate_keep_without_estimate:
            return np.zeros(points_b.shape[0], dtype=bool)
        else:
            mask &= points_b[:, 0] <= float(self.cfg.workspace_x_max)

        if gate.z_min is not None:
            mask &= points_b[:, 2] >= float(gate.z_min)
        if gate.z_max is not None:
            mask &= points_b[:, 2] <= float(gate.z_max)

        y0, y1 = self._range_gate_goal_y_bounds(gate)
        margin = max(float(self.cfg.range_gate_goal_y_margin_m), 0.0)
        mask &= points_b[:, 1] >= y0 - margin
        mask &= points_b[:, 1] <= y1 + margin
        return mask

    def _range_gate_goal_y_bounds(self, gate: RangeGateEstimate) -> tuple[float, float]:
        if gate.goal_top_y_min is not None and gate.goal_top_y_max is not None:
            center_y = 0.5 * (float(gate.goal_top_y_min) + float(gate.goal_top_y_max))
            half_width = 0.5 * max(float(self.cfg.range_gate_goal_width_m), 1.0e-3)
            return center_y - half_width, center_y + half_width
        if gate.goal_side_left_y is not None and gate.goal_side_right_y is not None:
            return float(gate.goal_side_left_y), float(gate.goal_side_right_y)
        center_y = 0.0 if gate.goal_center_y is None else float(gate.goal_center_y)
        half_width = 0.5 * max(float(self.cfg.range_gate_goal_width_m), 1.0e-3)
        return center_y - half_width, center_y + half_width

    def _update_range_gate(self, points_b: np.ndarray) -> None:
        if not self.cfg.range_gate_enabled:
            self._last_range_gate = None
            self._range_gate_locked = False
            return
        if self.cfg.range_gate_lock_once and self._range_gate_locked:
            return

        estimate = self._estimate_range_gate(points_b)
        if estimate is None:
            return

        should_lock = self._range_gate_should_lock(estimate)
        self._range_gate_locked = bool(self.cfg.range_gate_lock_once and should_lock)
        self._last_range_gate = RangeGateEstimate(
            goal_plane=estimate.goal_plane,
            curtain_x=estimate.curtain_x,
            lower_x=estimate.lower_x,
            y_abs_max=estimate.y_abs_max,
            z_min=estimate.z_min,
            z_max=estimate.z_max,
            goal_points=estimate.goal_points,
            curtain_points=estimate.curtain_points,
            goal_residual_m=estimate.goal_residual_m,
            goal_top_x=estimate.goal_top_x,
            goal_top_z=estimate.goal_top_z,
            goal_top_points=estimate.goal_top_points,
            goal_top_y_min=estimate.goal_top_y_min,
            goal_top_y_max=estimate.goal_top_y_max,
            goal_wall_x=estimate.goal_wall_x,
            goal_wall_points=estimate.goal_wall_points,
            goal_side_left_y=estimate.goal_side_left_y,
            goal_side_right_y=estimate.goal_side_right_y,
            goal_side_left_points=estimate.goal_side_left_points,
            goal_side_right_points=estimate.goal_side_right_points,
            goal_center_y=estimate.goal_center_y,
            goal_frozen=estimate.goal_frozen,
            locked=self._range_gate_locked,
        )

    def _range_gate_should_lock(self, estimate: RangeGateEstimate) -> bool:
        if (estimate.goal_plane is not None or estimate.goal_top_x is not None) and estimate.curtain_x is not None:
            return True
        has_manual_goal = self.cfg.range_gate_goal_x is not None
        has_manual_curtain = self.cfg.range_gate_curtain_x is not None
        has_goal_estimate = estimate.goal_plane is not None or estimate.goal_top_x is not None
        return bool((has_manual_goal or has_manual_curtain) and (has_goal_estimate or estimate.curtain_x is not None))

    def _estimate_range_gate(self, points_b: np.ndarray) -> RangeGateEstimate | None:
        if not self.cfg.range_gate_enabled:
            return None

        points_b = np.asarray(points_b, dtype=np.float32).reshape(-1, 3)
        roi_mask = self._range_yz_mask(points_b)
        roi = points_b[roi_mask]
        if roi.shape[0] == 0:
            return None

        goal_plane, goal_points, goal_residual = self._estimate_goal_plane(roi)
        curtain_x, curtain_points = self._estimate_curtain_x(roi)
        (
            goal_top_x,
            goal_top_z,
            goal_top_points,
            goal_top_y_min,
            goal_top_y_max,
            goal_wall_x,
            goal_wall_points,
        ) = self._estimate_goal_top_line(
            roi, goal_plane, curtain_x
        )
        side_left_y, side_right_y, side_left_points, side_right_points = self._estimate_goal_side_lines(
            roi, goal_top_x, goal_top_z
        )
        goal_center_y = self._goal_center_y_from_sides(side_left_y, side_right_y)
        side_left_y, side_right_y = self._goal_side_y_from_center(goal_center_y)
        goal_frozen = False
        if self.cfg.range_gate_freeze_goal:
            self._maybe_freeze_goal(
                goal_top_x=goal_top_x,
                goal_top_z=goal_top_z,
                goal_top_y_min=goal_top_y_min,
                goal_top_y_max=goal_top_y_max,
                goal_center_y=goal_center_y,
                side_left_points=side_left_points,
                side_right_points=side_right_points,
                wall_x=goal_wall_x,
            )
            if self._frozen_goal is not None:
                frozen = self._frozen_goal
                goal_top_x = frozen.top_x
                goal_top_z = frozen.top_z
                goal_top_y_min = frozen.top_y_min
                goal_top_y_max = frozen.top_y_max
                goal_center_y = frozen.center_y
                side_left_y = frozen.left_y
                side_right_y = frozen.right_y
                goal_wall_x = frozen.wall_x
                goal_frozen = True
        lower_x = None if curtain_x is None else float(curtain_x) - float(self.cfg.range_gate_curtain_margin_m)
        if goal_plane is None and curtain_x is None and goal_top_x is None:
            return None
        z_max = float(goal_top_z) if goal_top_z is not None else float(self.cfg.range_gate_z_max)
        return RangeGateEstimate(
            goal_plane=goal_plane,
            curtain_x=curtain_x,
            lower_x=lower_x,
            y_abs_max=float(self.cfg.range_gate_y_abs_max),
            z_min=float(self.cfg.range_gate_z_min),
            z_max=z_max,
            goal_points=goal_points,
            curtain_points=curtain_points,
            goal_residual_m=goal_residual,
            goal_top_x=goal_top_x,
            goal_top_z=goal_top_z,
            goal_top_points=goal_top_points,
            goal_top_y_min=goal_top_y_min,
            goal_top_y_max=goal_top_y_max,
            goal_wall_x=goal_wall_x,
            goal_wall_points=goal_wall_points,
            goal_side_left_y=side_left_y,
            goal_side_right_y=side_right_y,
            goal_side_left_points=side_left_points,
            goal_side_right_points=side_right_points,
            goal_center_y=goal_center_y,
            goal_frozen=goal_frozen,
        )

    def _estimate_goal_plane(self, roi: np.ndarray) -> tuple[tuple[float, float, float] | None, int, float | None]:
        if self.cfg.range_gate_goal_x is not None:
            return (0.0, 0.0, float(self.cfg.range_gate_goal_x)), 0, 0.0

        goal_mask = (roi[:, 0] >= float(self.cfg.range_gate_goal_min_x)) & (
            roi[:, 0] <= float(self.cfg.range_gate_goal_max_x)
        )
        goal_roi = roi[goal_mask]
        if goal_roi.shape[0] < int(self.cfg.range_gate_min_goal_points):
            return None, int(goal_roi.shape[0]), None

        nearest = self._nearest_points_by_yz(goal_roi, float(self.cfg.range_gate_bin_size_m))
        min_points = int(self.cfg.range_gate_min_goal_points)
        if nearest.shape[0] < min_points:
            return None, int(nearest.shape[0]), None

        front_percentile = float(np.clip(self.cfg.range_gate_goal_front_percentile, 1.0, 90.0))
        front_x = float(np.percentile(nearest[:, 0], front_percentile))
        fit_band = max(float(self.cfg.range_gate_goal_fit_band_m), 1.0e-3)
        frame = nearest[nearest[:, 0] <= front_x + fit_band]
        if frame.shape[0] < min_points:
            frame = nearest[np.argsort(nearest[:, 0])[:min_points]]

        plane = self._fit_x_plane(frame)
        if plane is None:
            return None, int(frame.shape[0]), None
        residual = self._x_plane_residual(frame, plane)
        max_residual = float(self.cfg.range_gate_goal_fit_max_residual_m)
        if residual > max_residual and frame.shape[0] > min_points:
            keep = np.abs(frame[:, 0] - self._goal_x_from_plane(frame, plane)) <= max_residual
            refined = frame[keep]
            if refined.shape[0] >= min_points:
                refined_plane = self._fit_x_plane(refined)
                if refined_plane is not None:
                    refined_residual = self._x_plane_residual(refined, refined_plane)
                    if refined_residual <= residual:
                        plane = refined_plane
                        residual = refined_residual
                        frame = refined
        if residual > max_residual:
            return None, int(frame.shape[0]), float(residual)
        return plane, int(frame.shape[0]), float(residual)

    def _estimate_curtain_x(self, roi: np.ndarray) -> tuple[float | None, int]:
        if self.cfg.range_gate_curtain_x is not None:
            return float(self.cfg.range_gate_curtain_x), 0

        curtain = roi[roi[:, 0] < -float(self.cfg.min_range_m)]
        count = int(curtain.shape[0])
        if count < int(self.cfg.range_gate_min_curtain_points):
            return None, count
        percentile = float(np.clip(self.cfg.range_gate_curtain_percentile, 1.0, 99.0))
        return float(np.percentile(curtain[:, 0], percentile)), count

    def _estimate_goal_top_line(
        self,
        roi: np.ndarray,
        goal_plane: tuple[float, float, float] | None,
        curtain_x: float | None,
    ) -> tuple[float | None, float | None, int, float | None, float | None, float | None, int]:
        if self.cfg.range_gate_goal_top_z is not None:
            top_x = float(goal_plane[2]) if goal_plane is not None else curtain_x
            return (None if top_x is None else float(top_x), float(self.cfg.range_gate_goal_top_z), 0, None, None, None, 0)
        if roi.shape[0] == 0:
            return None, None, 0, None, None, None, 0

        top_mask = np.abs(roi[:, 1]) <= float(self.cfg.range_gate_goal_top_middle_y_abs_max)
        top_mask &= roi[:, 2] >= float(self.cfg.range_gate_goal_top_z_min)
        top_mask &= roi[:, 2] <= float(self.cfg.range_gate_goal_top_z_max)
        top_candidates = roi[top_mask]
        if self.cfg.range_gate_goal_top_x_min is not None:
            top_candidates = top_candidates[top_candidates[:, 0] >= float(self.cfg.range_gate_goal_top_x_min)]
        if top_candidates.shape[0] == 0:
            return None, None, 0, None, None, None, 0

        refs: list[float] = []
        if goal_plane is not None:
            refs.append(float(goal_plane[2]))
        if curtain_x is not None and (
            self.cfg.range_gate_goal_top_x_min is None
            or float(curtain_x) >= float(self.cfg.range_gate_goal_top_x_min)
        ):
            refs.append(float(curtain_x))

        top = top_candidates
        wall_x = None
        wall_points = 0
        layers = self._x_layers(
            top_candidates,
            bin_size=max(float(self.cfg.range_gate_goal_top_bin_size_m), 1.0e-3),
            min_points=max(int(self.cfg.range_gate_min_top_layer_points), int(self.cfg.range_gate_min_top_points)),
        )
        if layers:
            selected = layers[0]
            wall_gap = max(float(self.cfg.range_gate_goal_wall_gap_m), 0.0)
            for layer in layers[1:]:
                if float(layer["min_x"]) - float(selected["max_x"]) >= wall_gap:
                    wall_x = float(layer["median_x"])
                    wall_points = int(layer["count"])
                    break
            top = top_candidates[
                (top_candidates[:, 0] >= float(selected["min_x"]) - float(self.cfg.range_gate_goal_top_bin_size_m))
                & (top_candidates[:, 0] <= float(selected["max_x"]) + float(self.cfg.range_gate_goal_top_bin_size_m))
            ]
        else:
            for ref_x in refs:
                near_ref = top_candidates[
                    np.abs(top_candidates[:, 0] - ref_x) <= float(self.cfg.range_gate_goal_top_x_band_m)
                ]
                if near_ref.shape[0] >= int(self.cfg.range_gate_min_top_points):
                    top = near_ref
                    break
            else:
                x_bin_size = max(float(self.cfg.range_gate_goal_top_x_band_m) * 0.5, 0.05)
                x_bins = np.floor(top_candidates[:, 0] / x_bin_size).astype(np.int32)
                bins, counts = np.unique(x_bins, return_counts=True)
                best_bin = int(bins[int(np.argmax(counts))])
                center_x = (best_bin + 0.5) * x_bin_size
                top = top_candidates[np.abs(top_candidates[:, 0] - center_x) <= x_bin_size]

        count = int(top.shape[0])
        if count < int(self.cfg.range_gate_min_top_points):
            return None, None, count, None, None, wall_x, wall_points

        bin_size = max(float(self.cfg.range_gate_goal_top_bin_size_m), 1.0e-3)
        z_bins = np.floor(top[:, 2] / bin_size).astype(np.int32)
        bins, counts = np.unique(z_bins, return_counts=True)
        best_bin = int(bins[int(np.argmax(counts))])
        band = top[np.abs(top[:, 2] - (best_bin + 0.5) * bin_size) <= bin_size]
        if band.shape[0] < int(self.cfg.range_gate_min_top_points):
            band = top
        y_min = float(np.min(band[:, 1]))
        y_max = float(np.max(band[:, 1]))
        return float(np.median(band[:, 0])), float(np.median(band[:, 2])), count, y_min, y_max, wall_x, wall_points

    def _x_layers(self, points: np.ndarray, *, bin_size: float, min_points: int) -> list[dict[str, float | int]]:
        if points.shape[0] == 0:
            return []
        bins = np.floor(points[:, 0] / max(float(bin_size), 1.0e-3)).astype(np.int32)
        unique_bins = np.unique(bins)
        layers: list[dict[str, float | int]] = []
        current_bins: list[int] = []
        for b in unique_bins:
            if current_bins and int(b) > current_bins[-1] + 1:
                layer = self._x_layer_from_bins(points, bins, current_bins)
                if int(layer["count"]) >= int(min_points):
                    layers.append(layer)
                current_bins = []
            current_bins.append(int(b))
        if current_bins:
            layer = self._x_layer_from_bins(points, bins, current_bins)
            if int(layer["count"]) >= int(min_points):
                layers.append(layer)
        return sorted(layers, key=lambda layer: float(layer["median_x"]))

    def _x_layer_from_bins(
        self,
        points: np.ndarray,
        bins: np.ndarray,
        layer_bins: Sequence[int],
    ) -> dict[str, float | int]:
        layer_mask = np.isin(bins, np.asarray(layer_bins, dtype=np.int32))
        layer_points = points[layer_mask]
        return {
            "min_x": float(np.min(layer_points[:, 0])),
            "max_x": float(np.max(layer_points[:, 0])),
            "median_x": float(np.median(layer_points[:, 0])),
            "count": int(layer_points.shape[0]),
        }

    def _estimate_goal_side_lines(
        self,
        roi: np.ndarray,
        goal_top_x: float | None,
        goal_top_z: float | None,
    ) -> tuple[float | None, float | None, int, int]:
        if goal_top_x is None or goal_top_z is None or roi.shape[0] == 0:
            return None, None, 0, 0

        x_band = max(float(self.cfg.range_gate_side_x_band_m), 1.0e-3)
        z_low = max(float(self.cfg.range_gate_z_min), 0.0)
        z_high = float(goal_top_z) + max(float(self.cfg.range_gate_goal_top_bin_size_m), 0.02)
        side_mask = np.abs(roi[:, 0] - float(goal_top_x)) <= x_band
        side_mask &= roi[:, 2] >= z_low
        side_mask &= roi[:, 2] <= z_high
        side_mask &= np.abs(roi[:, 1]) <= float(self.cfg.range_gate_y_abs_max)
        side_mask &= np.abs(roi[:, 1]) >= float(self.cfg.range_gate_side_min_abs_y)
        candidates = roi[side_mask]
        if candidates.shape[0] == 0:
            return None, None, 0, 0

        layers = self._y_layers(
            candidates,
            bin_size=max(float(self.cfg.range_gate_side_y_bin_size_m), 1.0e-3),
            min_points=int(self.cfg.range_gate_min_side_points),
            min_z_span=float(self.cfg.range_gate_side_min_z_span_m),
        )
        left_layers = [layer for layer in layers if float(layer["median_y"]) < 0.0]
        right_layers = [layer for layer in layers if float(layer["median_y"]) > 0.0]
        left = min(left_layers, key=lambda layer: float(layer["median_y"])) if left_layers else None
        right = max(right_layers, key=lambda layer: float(layer["median_y"])) if right_layers else None
        left_y = None if left is None else float(left["median_y"])
        right_y = None if right is None else float(right["median_y"])
        left_points = 0 if left is None else int(left["count"])
        right_points = 0 if right is None else int(right["count"])
        return left_y, right_y, left_points, right_points

    def _goal_center_y_from_sides(self, left_y: float | None, right_y: float | None) -> float | None:
        width = max(float(self.cfg.range_gate_goal_width_m), 1.0e-3)
        if left_y is not None and right_y is not None:
            return 0.5 * (float(left_y) + float(right_y))
        if left_y is not None:
            return float(left_y) + 0.5 * width
        if right_y is not None:
            return float(right_y) - 0.5 * width
        return None

    def _goal_side_y_from_center(self, center_y: float | None) -> tuple[float | None, float | None]:
        if center_y is None:
            return None, None
        half_width = 0.5 * max(float(self.cfg.range_gate_goal_width_m), 1.0e-3)
        return float(center_y) - half_width, float(center_y) + half_width

    def _maybe_freeze_goal(
        self,
        *,
        goal_top_x: float | None,
        goal_top_z: float | None,
        goal_top_y_min: float | None,
        goal_top_y_max: float | None,
        goal_center_y: float | None,
        side_left_points: int,
        side_right_points: int,
        wall_x: float | None,
    ) -> None:
        if self._frozen_goal is not None:
            return
        if goal_top_x is None or goal_top_z is None or goal_center_y is None:
            return
        wall_gap = max(float(self.cfg.range_gate_goal_wall_gap_m), 0.0)
        if wall_x is None or float(wall_x) - float(goal_top_x) < wall_gap:
            return
        min_side_points = int(self.cfg.range_gate_min_side_points)
        if int(side_left_points) < min_side_points or int(side_right_points) < min_side_points:
            return
        left_y, right_y = self._goal_side_y_from_center(goal_center_y)
        if left_y is None or right_y is None:
            return
        self._frozen_goal = FrozenGoalEstimate(
            top_x=float(goal_top_x),
            top_z=float(goal_top_z),
            top_y_min=None if goal_top_y_min is None else float(goal_top_y_min),
            top_y_max=None if goal_top_y_max is None else float(goal_top_y_max),
            center_y=float(goal_center_y),
            left_y=float(left_y),
            right_y=float(right_y),
            wall_x=None if wall_x is None else float(wall_x),
        )

    def _y_layers(
        self,
        points: np.ndarray,
        *,
        bin_size: float,
        min_points: int,
        min_z_span: float,
    ) -> list[dict[str, float | int]]:
        if points.shape[0] == 0:
            return []
        bins = np.floor(points[:, 1] / max(float(bin_size), 1.0e-3)).astype(np.int32)
        unique_bins = np.unique(bins)
        layers: list[dict[str, float | int]] = []
        current_bins: list[int] = []
        for b in unique_bins:
            if current_bins and int(b) > current_bins[-1] + 1:
                layer = self._y_layer_from_bins(points, bins, current_bins)
                if self._side_layer_is_valid(layer, min_points=min_points, min_z_span=min_z_span):
                    layers.append(layer)
                current_bins = []
            current_bins.append(int(b))
        if current_bins:
            layer = self._y_layer_from_bins(points, bins, current_bins)
            if self._side_layer_is_valid(layer, min_points=min_points, min_z_span=min_z_span):
                layers.append(layer)
        return sorted(layers, key=lambda layer: float(layer["median_y"]))

    def _y_layer_from_bins(
        self,
        points: np.ndarray,
        bins: np.ndarray,
        layer_bins: Sequence[int],
    ) -> dict[str, float | int]:
        layer_mask = np.isin(bins, np.asarray(layer_bins, dtype=np.int32))
        layer_points = points[layer_mask]
        return {
            "min_y": float(np.min(layer_points[:, 1])),
            "max_y": float(np.max(layer_points[:, 1])),
            "median_y": float(np.median(layer_points[:, 1])),
            "min_z": float(np.min(layer_points[:, 2])),
            "max_z": float(np.max(layer_points[:, 2])),
            "count": int(layer_points.shape[0]),
        }

    def _side_layer_is_valid(
        self,
        layer: dict[str, float | int],
        *,
        min_points: int,
        min_z_span: float,
    ) -> bool:
        if int(layer["count"]) < int(min_points):
            return False
        return float(layer["max_z"]) - float(layer["min_z"]) >= max(float(min_z_span), 0.0)

    def _nearest_points_by_yz(self, points: np.ndarray, bin_size: float) -> np.ndarray:
        if points.shape[0] == 0:
            return points.reshape(0, 3)
        bin_size = max(float(bin_size), 1.0e-3)
        yz_bins = np.floor(points[:, 1:3] / bin_size).astype(np.int32)
        nearest: dict[tuple[int, int], int] = {}
        for idx, cell in enumerate(yz_bins):
            key = (int(cell[0]), int(cell[1]))
            prev = nearest.get(key)
            if prev is None or float(points[idx, 0]) < float(points[prev, 0]):
                nearest[key] = idx
        return points[np.asarray(list(nearest.values()), dtype=np.int64)]

    def _fit_x_plane(self, points: np.ndarray) -> tuple[float, float, float] | None:
        if points.shape[0] < 3:
            return None
        A = np.column_stack((points[:, 1], points[:, 2], np.ones(points.shape[0], dtype=np.float32))).astype(np.float64)
        b = points[:, 0].astype(np.float64)
        try:
            params, *_ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(params).all():
            return None
        return float(params[0]), float(params[1]), float(params[2])

    def _goal_x_from_plane(self, points: np.ndarray, plane: tuple[float, float, float]) -> np.ndarray:
        a, b, c = plane
        return points[:, 1] * float(a) + points[:, 2] * float(b) + float(c)

    def _goal_x_for_points(self, points: np.ndarray, gate: RangeGateEstimate) -> np.ndarray | None:
        if gate.goal_top_x is not None:
            return np.full(points.shape[0], float(gate.goal_top_x), dtype=np.float32)
        if gate.goal_plane is None:
            return None
        return self._goal_x_from_plane(points, gate.goal_plane)

    def _x_plane_residual(self, points: np.ndarray, plane: tuple[float, float, float]) -> float:
        if points.shape[0] == 0:
            return float("inf")
        return float(np.median(np.abs(points[:, 0] - self._goal_x_from_plane(points, plane))))

    def _voxel_downsample(self, points: np.ndarray, voxel_size: float) -> np.ndarray:
        if points.shape[0] == 0:
            return points
        voxels = np.floor(points / voxel_size).astype(np.int32)
        _, unique_idx = np.unique(voxels, axis=0, return_index=True)
        return points[np.sort(unique_idx)]

    def _clusters(self, points: np.ndarray) -> list[np.ndarray]:
        min_points = int(self.cfg.min_cluster_points)
        if points.shape[0] < min_points:
            return []
        cell_size = max(float(self.cfg.cluster_tolerance_m), 1.0e-3)
        cells = np.floor(points / cell_size).astype(np.int32)
        cell_to_indices: dict[tuple[int, int, int], list[int]] = {}
        for idx, cell in enumerate(cells):
            key = (int(cell[0]), int(cell[1]), int(cell[2]))
            cell_to_indices.setdefault(key, []).append(idx)

        visited: set[tuple[int, int, int]] = set()
        clusters: list[np.ndarray] = []
        offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
        for start in cell_to_indices:
            if start in visited:
                continue
            stack = [start]
            visited.add(start)
            indices: list[int] = []
            while stack:
                cell = stack.pop()
                indices.extend(cell_to_indices[cell])
                for dx, dy, dz in offsets:
                    nbr = (cell[0] + dx, cell[1] + dy, cell[2] + dz)
                    if nbr in cell_to_indices and nbr not in visited:
                        visited.add(nbr)
                        stack.append(nbr)
            if len(indices) >= min_points:
                clusters.append(points[np.asarray(indices, dtype=np.int64)])
        return clusters

    def _score_cluster(self, cluster: np.ndarray) -> BallExtraction | None:
        point_count = int(cluster.shape[0])
        if point_count < int(self.cfg.min_cluster_points) or point_count > int(self.cfg.max_cluster_points):
            return None

        bbox_min = cluster.min(axis=0)
        bbox_max = cluster.max(axis=0)
        extents = bbox_max - bbox_min
        max_extent = float(extents.max())
        min_extent = float(extents.min())
        expected_diameter = 2.0 * float(self.cfg.ball_radius_m)
        if max_extent > float(self.cfg.max_bbox_extent_m) or max_extent < float(self.cfg.min_bbox_extent_m):
            return None
        if min_extent < min(float(self.cfg.min_bbox_extent_m), expected_diameter * 0.25):
            return None

        fit = self._fit_sphere(cluster)
        centroid = cluster.mean(axis=0).astype(np.float32)
        method = "ray_offset"
        fit_residual = float("inf")
        radius_est = float(self.cfg.ball_radius_m)
        center = self._ray_offset_center(centroid)
        if fit is not None:
            fit_center, fit_radius, fit_residual = fit
            radius_low = float(self.cfg.ball_radius_m) - float(self.cfg.radius_tolerance_m)
            radius_high = float(self.cfg.ball_radius_m) + float(self.cfg.radius_tolerance_m)
            if radius_low <= fit_radius <= radius_high and fit_residual <= float(self.cfg.max_sphere_residual_m):
                center = fit_center
                radius_est = fit_radius
                method = "sphere_fit"

        if not self._center_in_workspace(center):
            return None

        extent_score = math.exp(-abs(max_extent - expected_diameter) / max(float(self.cfg.radius_tolerance_m), 1.0e-6))
        count_score = min(1.0, point_count / float(max(int(self.cfg.min_cluster_points) * 4, 1)))
        if np.isfinite(fit_residual):
            residual_score = max(0.0, 1.0 - fit_residual / max(float(self.cfg.max_sphere_residual_m), 1.0e-6))
        else:
            residual_score = 0.45
        compactness = float(np.clip(min_extent / max(max_extent, 1.0e-6), 0.0, 1.0))
        confidence = float(np.clip(0.35 * extent_score + 0.25 * count_score + 0.25 * residual_score + 0.15 * compactness, 0.0, 1.0))
        if confidence < float(self.cfg.min_confidence):
            return None
        return BallExtraction(
            center_b=center.astype(np.float32),
            radius_m=float(radius_est),
            confidence=confidence,
            points=point_count,
            bbox_extent_m=extents.astype(np.float32),
            fit_residual_m=fit_residual,
            method=method,
            candidate_points=point_count,
            candidate_points_b=cluster.astype(np.float32, copy=True),
        )

    def _ray_offset_center(self, surface_center_b: np.ndarray) -> np.ndarray:
        direction = surface_center_b.astype(np.float32) - self.lidar_origin_b
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-6:
            return surface_center_b.astype(np.float32)
        return surface_center_b.astype(np.float32) + direction / norm * float(self.cfg.ball_radius_m)

    def _fit_sphere(self, points: np.ndarray) -> tuple[np.ndarray, float, float] | None:
        if points.shape[0] < 4:
            return None
        A = np.column_stack((points, np.ones(points.shape[0], dtype=np.float32))).astype(np.float64)
        b = -np.sum(points.astype(np.float64) ** 2, axis=1)
        try:
            params, *_ = np.linalg.lstsq(A, b, rcond=None)
        except np.linalg.LinAlgError:
            return None
        center = (-0.5 * params[:3]).astype(np.float32)
        radius_sq = float(np.dot(center, center) - params[3])
        if radius_sq <= 0.0 or not np.isfinite(radius_sq):
            return None
        radius = math.sqrt(radius_sq)
        residual = float(np.mean(np.abs(np.linalg.norm(points - center.reshape(1, 3), axis=1) - radius)))
        if not np.isfinite(residual):
            return None
        return center, float(radius), residual

    def _center_in_workspace(self, center_b: np.ndarray) -> bool:
        center_b = np.asarray(center_b, dtype=np.float32).reshape(3)
        if self.cfg.range_gate_enabled:
            return bool(self._candidate_mask(center_b.reshape(1, 3))[0])
        return (
            np.isfinite(center_b).all()
            and float(self.cfg.workspace_x_min) <= float(center_b[0]) <= float(self.cfg.workspace_x_max)
            and abs(float(center_b[1])) <= float(self.cfg.workspace_y_abs_max)
            and float(self.cfg.workspace_z_min) <= float(center_b[2]) <= float(self.cfg.workspace_z_max)
        )

    def range_gate_debug(self) -> dict[str, object] | None:
        if not self.cfg.range_gate_enabled:
            return None
        gate = self._last_range_gate
        if gate is None:
            return {"enabled": True, "estimated": False}
        goal_plane = None
        if gate.goal_plane is not None:
            goal_plane = [float(v) for v in gate.goal_plane]
        return {
            "enabled": True,
            "estimated": True,
            "goal_plane_x_yzc": goal_plane,
            "curtain_x": None if gate.curtain_x is None else float(gate.curtain_x),
            "lower_x": None if gate.lower_x is None else float(gate.lower_x),
            "y_abs_max": float(gate.y_abs_max),
            "z_min": float(gate.z_min),
            "z_max": float(gate.z_max),
            "goal_points": int(gate.goal_points),
            "curtain_points": int(gate.curtain_points),
            "goal_residual_m": None if gate.goal_residual_m is None else float(gate.goal_residual_m),
            "goal_top_x": None if gate.goal_top_x is None else float(gate.goal_top_x),
            "goal_top_z": None if gate.goal_top_z is None else float(gate.goal_top_z),
            "goal_top_points": int(gate.goal_top_points),
            "goal_top_y_min": None if gate.goal_top_y_min is None else float(gate.goal_top_y_min),
            "goal_top_y_max": None if gate.goal_top_y_max is None else float(gate.goal_top_y_max),
            "goal_wall_x": None if gate.goal_wall_x is None else float(gate.goal_wall_x),
            "goal_wall_points": int(gate.goal_wall_points),
            "goal_side_left_y": None if gate.goal_side_left_y is None else float(gate.goal_side_left_y),
            "goal_side_right_y": None if gate.goal_side_right_y is None else float(gate.goal_side_right_y),
            "goal_side_left_points": int(gate.goal_side_left_points),
            "goal_side_right_points": int(gate.goal_side_right_points),
            "goal_center_y": None if gate.goal_center_y is None else float(gate.goal_center_y),
            "goal_frozen": bool(gate.goal_frozen),
            "locked": bool(gate.locked),
        }

    @property
    def range_gate_estimate(self) -> RangeGateEstimate | None:
        return self._last_range_gate


class LidarBallExtractorNode:
    def __init__(self, cfg: LidarBallExtractorCfg):
        import rclpy
        from geometry_msgs.msg import Point
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2, PointField
        from std_msgs.msg import String
        from visualization_msgs.msg import Marker

        self.rclpy = rclpy
        self.Point = Point
        self.PointCloud2 = PointCloud2
        self.PointField = PointField
        self.Marker = Marker
        self.String = String
        self.cfg = cfg
        self.extractor = LidarBallExtractor(cfg)
        self.tracker = BallTrackKalman(cfg.tracker)
        self.node = rclpy.create_node("k1_lidar_ball_extractor")
        self._buf_lock = threading.Lock()
        self._buf_event = threading.Event()
        self._buf_msg = None
        self._buf_seq = 0
        self._buf_recv_wall_s: float | None = None
        self._stop_flag = threading.Event()
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.node.create_subscription(PointCloud2, cfg.pointcloud_topic, self._pointcloud_cb, qos)
        self.pub = self.node.create_publisher(String, cfg.output_topic, qos)
        self._viz_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self._last_status_s = 0.0
        self._last_invalid_publish_s = 0.0
        self._last_viz_publish_s = 0.0
        self._frame_count = 0
        self._received_frame_count = 0
        self._last_processed_seq = 0
        self._last_frame_wall_s = 0.0
        self._last_cb_start_s: float | None = None
        self._last_msg_stamp_s: float | None = None
        self._input_period_ewma_s: float | None = None
        self._callback_period_ewma_s: float | None = None
        self._nominal_msg_period_s: float | None = (
            1.0 / float(cfg.realtime_expected_hz) if float(cfg.realtime_expected_hz) > 0.0 else None
        )
        self._latency_ewma_ms: float | None = None
        self._max_latency_ms = 0.0
        self._overrun_count = 0
        self._estimated_dropped_frames = 0
        self._worker_overwrite_dropped_frames = 0
        self._observations: deque[tuple[float, np.ndarray]] = deque(maxlen=5)
        self._throw_confirmed = False
        self._last_realtime_debug: dict[str, object] = {
            "latency_ms": 0.0,
            "latency_ewma_ms": 0.0,
            "max_latency_ms": 0.0,
            "input_hz": None,
            "callback_hz": None,
            "worker_hz": None,
            "worker_queue_age_ms": None,
            "nominal_input_hz": None,
            "overrun_count": 0,
            "estimated_dropped_frames": 0,
            "worker_overwrite_dropped_frames": 0,
            "processing_over_period": False,
        }
        self._last_debug: dict[str, object] = {
            "reason": "startup",
            "raw_points": 0,
            "high_points": 0,
            "candidate_points": 0,
            "has_intensity": False,
            "intensity_stats": None,
            "valid": False,
        }
        self._viz_cloud_pub = None
        self._viz_cloud_with_ball_pub = None
        self._viz_candidate_pub = None
        self._viz_raw_marker_pub = None
        self._viz_track_marker_pub = None
        self._viz_range_gate_marker_pub = None
        if cfg.visualize:
            self._setup_visualization(self._viz_qos)
        if cfg.debug_heartbeat and cfg.status_every_s > 0.0:
            self.node.create_timer(float(cfg.status_every_s), self._heartbeat)
        self._worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._worker_thread.start()
        self.node.get_logger().info(
            f"Lidar ball extractor ready: pointcloud={cfg.pointcloud_topic} output={cfg.output_topic} "
            f"mode={cfg.detector_mode} radius={cfg.ball_radius_m:.3f}m "
            f"reflectivity>={cfg.reflectivity_threshold:.0f} offset={cfg.center_offset_m:.3f}m "
            f"range_gate={cfg.range_gate_enabled} "
            f"output_frame={cfg.output_frame_id} viz_frame={cfg.viz_frame_id} visualize={cfg.visualize}"
        )

    def _stamp_seconds(self, stamp) -> float | None:
        if stamp is None:
            return None
        sec = getattr(stamp, "sec", None)
        nanosec = getattr(stamp, "nanosec", None)
        if sec is None or nanosec is None:
            return None
        out = float(sec) + float(nanosec) * 1.0e-9
        return out if out > 0.0 and np.isfinite(out) else None

    def _tracker_prediction(self, stamp_s: float) -> np.ndarray | None:
        if self.tracker.last_measurement_s is None:
            return None
        base_s = self.tracker.last_predict_s
        if base_s is None:
            base_s = self.tracker.last_measurement_s
        dt = max(0.0, min(float(self.tracker.cfg.max_predict_dt_s), float(stamp_s) - float(base_s)))
        return self.tracker.position + self.tracker.velocity * float(dt)

    def _append_throw_observation(self, stamp_s: float, position: np.ndarray) -> None:
        position = np.asarray(position, dtype=np.float32).reshape(3)
        if self._observations:
            previous_stamp, previous_position = self._observations[-1]
            gap_s = float(stamp_s) - float(previous_stamp)
            displacement_m = float(np.linalg.norm(position - previous_position))
            max_speed = max(0.0, float(self.tracker.cfg.max_ball_speed_mps))
            # A lost track or a new throw must never share a five-frame fit.
            if (
                gap_s > float(self.cfg.prediction_restart_gap_s)
                or gap_s <= 0.0
                or (max_speed > 0.0 and displacement_m / max(gap_s, 1.0e-3) > max_speed)
            ):
                self._observations.clear()
                self._throw_confirmed = False
        self._observations.append((float(stamp_s), position.copy()))

    def _ewma(self, old: float | None, new: float, alpha: float) -> float:
        return float(new) if old is None else float(alpha * float(new) + (1.0 - alpha) * old)

    def _note_frame_start(self, msg, start_s: float) -> None:
        if self._last_cb_start_s is not None:
            callback_dt_s = max(0.0, float(start_s) - self._last_cb_start_s)
            if callback_dt_s > 0.0:
                self._callback_period_ewma_s = self._ewma(self._callback_period_ewma_s, callback_dt_s, 0.20)
        self._last_cb_start_s = float(start_s)

        msg_stamp_s = self._stamp_seconds(getattr(getattr(msg, "header", None), "stamp", None))
        if msg_stamp_s is not None and self._last_msg_stamp_s is not None:
            msg_dt_s = msg_stamp_s - self._last_msg_stamp_s
            if msg_dt_s > 1.0e-4:
                self._input_period_ewma_s = self._ewma(self._input_period_ewma_s, msg_dt_s, 0.20)
                if self.cfg.realtime_expected_hz > 0.0:
                    self._nominal_msg_period_s = 1.0 / float(self.cfg.realtime_expected_hz)
                elif self._nominal_msg_period_s is None or msg_dt_s < self._nominal_msg_period_s:
                    self._nominal_msg_period_s = float(msg_dt_s)
                nominal = self._nominal_msg_period_s
                if nominal is not None and nominal > 1.0e-4:
                    skipped = max(0, int(round(msg_dt_s / nominal)) - 1)
                    self._estimated_dropped_frames += skipped
        if msg_stamp_s is not None:
            self._last_msg_stamp_s = msg_stamp_s

    def _note_frame_finish(self, latency_ms: float, worker_queue_age_ms: float | None = None) -> dict[str, object]:
        latency_ms = float(latency_ms)
        self._latency_ewma_ms = self._ewma(self._latency_ewma_ms, latency_ms, 0.20)
        self._max_latency_ms = max(self._max_latency_ms, latency_ms)
        nominal_s = self._nominal_msg_period_s
        overrun = bool(nominal_s is not None and latency_ms * 1.0e-3 > nominal_s)
        if overrun:
            self._overrun_count += 1

        input_hz = None if self._input_period_ewma_s in (None, 0.0) else 1.0 / float(self._input_period_ewma_s)
        callback_hz = (
            None if self._callback_period_ewma_s in (None, 0.0) else 1.0 / float(self._callback_period_ewma_s)
        )
        nominal_input_hz = None if nominal_s in (None, 0.0) else 1.0 / float(nominal_s)
        self._last_realtime_debug = {
            "latency_ms": latency_ms,
            "latency_ewma_ms": 0.0 if self._latency_ewma_ms is None else float(self._latency_ewma_ms),
            "max_latency_ms": float(self._max_latency_ms),
            "input_hz": None if input_hz is None else float(input_hz),
            "callback_hz": None if callback_hz is None else float(callback_hz),
            "worker_hz": None if callback_hz is None else float(callback_hz),
            "worker_queue_age_ms": None if worker_queue_age_ms is None else float(worker_queue_age_ms),
            "nominal_input_hz": None if nominal_input_hz is None else float(nominal_input_hz),
            "overrun_count": int(self._overrun_count),
            "estimated_dropped_frames": int(self._estimated_dropped_frames),
            "worker_overwrite_dropped_frames": int(self._worker_overwrite_dropped_frames),
            "processing_over_period": overrun,
        }
        return self._last_realtime_debug

    def _setup_visualization(self, qos) -> None:
        prefix = self.cfg.viz_topic_prefix.rstrip("/")
        self._viz_cloud_pub = self.node.create_publisher(self.PointCloud2, f"{prefix}/cloud", qos)
        self._viz_cloud_with_ball_pub = self.node.create_publisher(self.PointCloud2, f"{prefix}/cloud_with_ball", qos)
        self._viz_candidate_pub = self.node.create_publisher(self.PointCloud2, f"{prefix}/candidates", qos)
        self._viz_raw_marker_pub = self.node.create_publisher(self.Marker, f"{prefix}/ball_raw", qos)
        self._viz_track_marker_pub = self.node.create_publisher(self.Marker, f"{prefix}/ball_track", qos)
        self._viz_range_gate_marker_pub = self.node.create_publisher(self.Marker, f"{prefix}/range_gate", qos)
        self.node.get_logger().info(
            "RViz topics: "
            f"{prefix}/cloud, {prefix}/cloud_with_ball, {prefix}/candidates, "
            f"{prefix}/ball_raw, {prefix}/ball_track, {prefix}/range_gate"
        )

    def _pointcloud_cb(self, msg) -> None:
        with self._buf_lock:
            self._received_frame_count += 1
            self._buf_seq = self._received_frame_count
            self._buf_msg = msg
            self._buf_recv_wall_s = time.time()
        self._buf_event.set()

    def _process_loop(self) -> None:
        while not self._stop_flag.is_set():
            if not self._buf_event.wait(timeout=1.0):
                continue
            if self._stop_flag.is_set():
                break
            self._buf_event.clear()
            with self._buf_lock:
                msg = self._buf_msg
                seq = self._buf_seq
                recv_wall_s = self._buf_recv_wall_s
            if msg is None:
                continue
            if seq <= self._last_processed_seq:
                continue
            self._worker_overwrite_dropped_frames += max(0, seq - self._last_processed_seq - 1)
            self._last_processed_seq = seq
            self._process_pointcloud_msg(msg, recv_wall_s)

    def close(self) -> None:
        self._stop_flag.set()
        self._buf_event.set()
        if hasattr(self, "_worker_thread"):
            self._worker_thread.join(timeout=2.0)

    def _process_pointcloud_msg(self, msg, recv_wall_s: float | None = None) -> None:
        t0 = time.perf_counter()
        worker_queue_age_ms = None if recv_wall_s is None else max(0.0, (time.time() - recv_wall_s) * 1000.0)
        self._note_frame_start(msg, t0)
        try:
            points_lidar, intensity = pointcloud2_to_xyz_intensity(msg, self.PointField)
            stamp_s = self._stamp_seconds(getattr(getattr(msg, "header", None), "stamp", None))
            if stamp_s is None:
                stamp_s = time.perf_counter()
            extraction = self.extractor.extract(
                points_lidar,
                intensity,
                predicted_center_b=self._tracker_prediction(stamp_s),
            )
        except Exception as exc:
            self.node.get_logger().error(f"Lidar ball extraction failed: {exc}")
            self._note_frame_finish((time.perf_counter() - t0) * 1000.0, worker_queue_age_ms)
            self._publish_invalid("extract_error", t0=t0)
            return

        self._frame_count += 1
        self._last_frame_wall_s = time.time()
        high_points = 0
        high_workspace_points = 0
        intensity_stats = None
        if intensity is not None:
            high_points = int(np.count_nonzero(intensity >= float(self.cfg.reflectivity_threshold)))
            points_body = self.extractor.points_lidar_to_body(points_lidar)
            workspace_mask = self.extractor._workspace_mask(points_body)
            high_workspace_points = int(
                np.count_nonzero((intensity >= float(self.cfg.reflectivity_threshold)) & workspace_mask)
            )
            if intensity.shape[0] > 0:
                intensity_stats = {
                    "max": float(np.max(intensity)),
                    "p99": float(np.percentile(intensity, 99.0)),
                    "p95": float(np.percentile(intensity, 95.0)),
                }

        if extraction is None:
            result = self.tracker.predict_only(stamp_s)
            range_gate_debug = self.extractor.range_gate_debug()
            reflectivity_debug = dict(self.extractor._last_reflectivity_debug)
            self._publish_visualization(points_lidar, intensity, extraction, result, msg.header.stamp)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            realtime = self._note_frame_finish(latency_ms, worker_queue_age_ms)
            self._last_debug = {
                "reason": "no_ball_cluster",
                "raw_points": int(points_lidar.shape[0]),
                "high_points": high_points,
                "high_workspace_points": high_workspace_points,
                "candidate_points": int(reflectivity_debug.get("candidate_points", 0)),
                "candidate_rejection": reflectivity_debug.get("reason", "unknown"),
                "has_intensity": intensity is not None,
                "intensity_stats": intensity_stats,
                "range_gate": range_gate_debug,
                "realtime": realtime,
                "valid": bool(result.valid),
                "pos": [float(v) for v in result.position] if result.valid else None,
            }
            self._publish_track(
                result,
                "no_ball_cluster",
                t0=t0,
                source_stamp_s=stamp_s,
                extras={"realtime": realtime, "candidate_rejection": reflectivity_debug.get("reason", "unknown")},
            )
            self._print_status(result, reason="no_ball_cluster", extraction=None, latency_ms=latency_ms)
            return

        result = self.tracker.update(extraction.center_b, extraction.confidence, stamp_s)
        self._publish_visualization(points_lidar, intensity, extraction, result, msg.header.stamp)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        realtime = self._note_frame_finish(latency_ms, worker_queue_age_ms)
        extras = {
            "observed": True,
            "extract_method": extraction.method,
            "cluster_points": int(extraction.points),
            "candidate_points": int(extraction.candidate_points or extraction.points),
            "candidate_rejection": "accepted",
            "in_shell_points": int(extraction.in_shell_points),
            "cluster_bbox_extent_m": [float(v) for v in extraction.bbox_extent_m],
            "sphere_fit_residual_m": None
            if not np.isfinite(extraction.fit_residual_m)
            else float(extraction.fit_residual_m),
            "realtime": realtime,
        }
        range_gate_debug = self.extractor.range_gate_debug()
        if range_gate_debug is not None:
            extras["range_gate"] = range_gate_debug
        reason = "observed:lidar_reflectivity" if extraction.method.startswith("reflectivity_") else "observed:lidar_cluster"
        self._last_debug = {
            "reason": reason,
            "raw_points": int(points_lidar.shape[0]),
            "high_points": high_points,
            "high_workspace_points": high_workspace_points,
            "candidate_points": int(extraction.candidate_points or extraction.points),
            "has_intensity": intensity is not None,
            "intensity_stats": intensity_stats,
            "range_gate": range_gate_debug,
            "realtime": realtime,
            "valid": bool(result.valid),
            "method": extraction.method,
            "confidence": float(result.confidence),
            "pos": [float(v) for v in result.position],
        }
        self._publish_track(result, reason, t0=t0, source_stamp_s=stamp_s, radius_m=extraction.radius_m, extras=extras)
        self._print_status(result, reason=reason, extraction=extraction, latency_ms=latency_ms)

    def _heartbeat(self) -> None:
        now = time.time()
        if self._frame_count == 0:
            self.node.get_logger().warn(
                f"waiting for PointCloud2 on {self.cfg.pointcloud_topic}; "
                "RViz will stay empty until this topic publishes"
            )
            return
        age_s = max(0.0, now - self._last_frame_wall_s)
        dbg = self._last_debug
        pos = dbg.get("pos")
        stats = dbg.get("intensity_stats")
        pos_txt = ""
        if isinstance(pos, list) and len(pos) == 3:
            pos_txt = f" pos=[{pos[0]:+.2f},{pos[1]:+.2f},{pos[2]:+.2f}]"
        intensity_txt = ""
        if isinstance(stats, dict):
            intensity_txt = (
                f" imax={float(stats.get('max', 0.0)):.1f}"
                f" i99={float(stats.get('p99', 0.0)):.1f}"
                f" i95={float(stats.get('p95', 0.0)):.1f}"
            )
        realtime_txt = ""
        realtime = dbg.get("realtime")
        if isinstance(realtime, dict):
            input_hz = realtime.get("input_hz")
            worker_hz = realtime.get("worker_hz", realtime.get("callback_hz"))
            worker_queue_age_ms = realtime.get("worker_queue_age_ms")
            nominal_hz = realtime.get("nominal_input_hz")
            input_txt = "?" if input_hz is None else f"{float(input_hz):.1f}"
            worker_txt = "?" if worker_hz is None else f"{float(worker_hz):.1f}"
            age_txt = "?" if worker_queue_age_ms is None else f"{float(worker_queue_age_ms):.1f}"
            nominal_txt = "?" if nominal_hz is None else f"{float(nominal_hz):.1f}"
            realtime_txt = (
                f" latency={float(realtime.get('latency_ms', 0.0)):.1f}ms"
                f" latency_avg={float(realtime.get('latency_ewma_ms', 0.0)):.1f}ms"
                f" queue_age={age_txt}ms"
                f" input_hz={input_txt}/{nominal_txt}"
                f" worker_hz={worker_txt}"
                f" overrun={int(realtime.get('overrun_count', 0))}"
                f" drop_est={int(realtime.get('estimated_dropped_frames', 0))}"
                f" worker_drop={int(realtime.get('worker_overwrite_dropped_frames', 0))}"
            )
        gate_txt = ""
        gate = dbg.get("range_gate")
        if isinstance(gate, dict) and gate.get("enabled"):
            if gate.get("estimated"):
                plane = gate.get("goal_plane_x_yzc")
                goal_x = None
                if isinstance(plane, list) and len(plane) == 3:
                    goal_x = float(plane[2])
                curtain_x = gate.get("curtain_x")
                goal_part = "" if goal_x is None else f" goal_x0={goal_x:+.2f}"
                curtain_part = "" if curtain_x is None else f" curtain_x={float(curtain_x):+.2f}"
                lock_part = " locked" if gate.get("locked") else ""
                gate_txt = (
                    f" gate=ok{lock_part}{goal_part}{curtain_part}"
                    f" gpts={int(gate.get('goal_points', 0))}"
                    f" cpts={int(gate.get('curtain_points', 0))}"
                )
                top_z = gate.get("goal_top_z")
                if top_z is not None:
                    top_x = gate.get("goal_top_x")
                    top_x_txt = "" if top_x is None else f" top_x={float(top_x):+.2f}"
                    gate_txt += f"{top_x_txt} top_z={float(top_z):+.2f} tpts={int(gate.get('goal_top_points', 0))}"
                    top_y_min = gate.get("goal_top_y_min")
                    top_y_max = gate.get("goal_top_y_max")
                    if top_y_min is not None and top_y_max is not None:
                        gate_txt += f" top_y=[{float(top_y_min):+.2f},{float(top_y_max):+.2f}]"
                wall_x = gate.get("goal_wall_x")
                if wall_x is not None:
                    gate_txt += f" wall_x={float(wall_x):+.2f} wpts={int(gate.get('goal_wall_points', 0))}"
                left_y = gate.get("goal_side_left_y")
                right_y = gate.get("goal_side_right_y")
                if left_y is not None or right_y is not None:
                    left_txt = "none" if left_y is None else f"{float(left_y):+.2f}"
                    right_txt = "none" if right_y is None else f"{float(right_y):+.2f}"
                    frozen_txt = " frozen" if bool(gate.get("goal_frozen", False)) else ""
                    gate_txt += (
                        f" side_y=[{left_txt},{right_txt}]{frozen_txt}"
                        f" spts=[{int(gate.get('goal_side_left_points', 0))},"
                        f"{int(gate.get('goal_side_right_points', 0))}]"
                    )
            else:
                gate_txt = " gate=no_estimate"
        self.node.get_logger().info(
            f"frames={self._frame_count}/{self._received_frame_count} age={age_s:.2f}s "
            f"raw={dbg.get('raw_points', 0)} high={dbg.get('high_points', 0)} "
            f"high_ws={dbg.get('high_workspace_points', 0)} "
            f"cand={dbg.get('candidate_points', 0)} intensity={dbg.get('has_intensity', False)} "
            f"valid={dbg.get('valid', False)} reason={dbg.get('reason', '?')} "
            f"reject={dbg.get('candidate_rejection', '-') }"
            f"{intensity_txt}{realtime_txt}{gate_txt}{pos_txt}"
        )

    def _sample_points(self, points: np.ndarray, max_points: int) -> np.ndarray:
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        max_points = int(max_points)
        if max_points <= 0 or points.shape[0] <= max_points:
            return points
        stride = int(np.ceil(points.shape[0] / float(max_points)))
        return points[::stride]

    def _sample_points_with_values(
        self,
        points: np.ndarray,
        values: np.ndarray | None,
        max_points: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        values = None if values is None else np.asarray(values, dtype=np.float32).reshape(-1)
        if values is not None and values.shape[0] != points.shape[0]:
            values = None
        max_points = int(max_points)
        if max_points <= 0 or points.shape[0] <= max_points:
            return points, values
        stride = int(np.ceil(points.shape[0] / float(max_points)))
        return points[::stride], None if values is None else values[::stride]

    def _publish_visualization(
        self,
        points_lidar: np.ndarray,
        intensity_lidar: np.ndarray | None,
        extraction: BallExtraction | None,
        result: TrackResult,
        stamp,
    ) -> None:
        if not self.cfg.visualize:
            return
        now_s = time.perf_counter()
        if now_s - self._last_viz_publish_s < float(self.cfg.viz_publish_every_s):
            return
        self._last_viz_publish_s = now_s

        frame_id = self.cfg.viz_frame_id or self.cfg.input_frame_id
        if frame_id == self.cfg.output_frame_id:
            cloud_viz = self.extractor.points_lidar_to_body(points_lidar)
            intensity_viz = intensity_lidar
        else:
            cloud_viz = np.asarray(points_lidar, dtype=np.float32).reshape(-1, 3)
            intensity_viz = intensity_lidar
        cloud_viz, intensity_viz = self._sample_points_with_values(
            cloud_viz,
            intensity_viz,
            int(self.cfg.viz_cloud_max_points),
        )

        candidates_b = (
            np.zeros((0, 3), dtype=np.float32)
            if extraction is None or extraction.candidate_points_b is None
            else self._sample_points(extraction.candidate_points_b, int(self.cfg.viz_cloud_max_points))
        )
        candidates_viz = candidates_b if frame_id == self.cfg.output_frame_id else self.extractor.points_body_to_lidar(candidates_b)

        if self._viz_cloud_pub is not None:
            if intensity_viz is not None:
                self._viz_cloud_pub.publish(
                    xyzi_to_pointcloud2(
                        cloud_viz,
                        intensity_viz,
                        frame_id=frame_id,
                        stamp=stamp,
                        pointcloud_cls=self.PointCloud2,
                        point_field_cls=self.PointField,
                    )
                )
            else:
                self._viz_cloud_pub.publish(
                    xyz_to_pointcloud2(
                        cloud_viz,
                        frame_id=frame_id,
                        stamp=stamp,
                        pointcloud_cls=self.PointCloud2,
                        point_field_cls=self.PointField,
                    )
                )
        if self._viz_candidate_pub is not None:
            self._viz_candidate_pub.publish(
                xyz_to_pointcloud2(candidates_viz, frame_id=frame_id, stamp=stamp, pointcloud_cls=self.PointCloud2, point_field_cls=self.PointField)
            )
        self._publish_range_gate_markers(frame_id=frame_id, stamp=stamp)

        raw_center = None
        track_center = None
        if extraction is not None and self.cfg.viz_show_raw:
            raw_center = extraction.center_b if frame_id == self.cfg.output_frame_id else self.extractor.points_body_to_lidar(extraction.center_b)[0]
        if result.valid:
            track_center = result.position if frame_id == self.cfg.output_frame_id else self.extractor.points_body_to_lidar(result.position)[0]

        if self._viz_cloud_with_ball_pub is not None:
            overlay_points = [cloud_viz]
            overlay_colors = [
                np.tile(np.asarray([[150, 150, 150]], dtype=np.uint8), (cloud_viz.shape[0], 1))
            ]
            if candidates_viz.shape[0] > 0:
                overlay_points.append(candidates_viz)
                overlay_colors.append(
                    np.tile(np.asarray([[255, 230, 0]], dtype=np.uint8), (candidates_viz.shape[0], 1))
                )
            if raw_center is not None and self.cfg.viz_show_raw:
                raw_sphere = sphere_points(raw_center, float(self.cfg.ball_radius_m), max(24, int(self.cfg.viz_ball_points) // 2))
                overlay_points.append(raw_sphere)
                overlay_colors.append(
                    np.tile(np.asarray([[255, 40, 20]], dtype=np.uint8), (raw_sphere.shape[0], 1))
                )
            if track_center is not None:
                track_sphere = sphere_points(track_center, float(self.cfg.ball_radius_m), int(self.cfg.viz_ball_points))
                overlay_points.append(track_sphere)
                overlay_colors.append(
                    np.tile(np.asarray([[20, 255, 70]], dtype=np.uint8), (track_sphere.shape[0], 1))
                )
            all_points = np.vstack(overlay_points) if overlay_points else np.zeros((0, 3), dtype=np.float32)
            all_colors = np.vstack(overlay_colors) if overlay_colors else np.zeros((0, 3), dtype=np.uint8)
            self._viz_cloud_with_ball_pub.publish(
                xyzrgb_to_pointcloud2(
                    all_points,
                    all_colors,
                    frame_id=frame_id,
                    stamp=stamp,
                    pointcloud_cls=self.PointCloud2,
                    point_field_cls=self.PointField,
                )
            )

        if extraction is not None and self.cfg.viz_show_raw and self._viz_raw_marker_pub is not None:
            self._viz_raw_marker_pub.publish(
                self._ball_marker(
                    center=raw_center,
                    radius=extraction.radius_m,
                    frame_id=frame_id,
                    stamp=stamp,
                    marker_id=1,
                    ns="lidar_ball_raw",
                    rgba=(1.0, 0.15, 0.05, 0.45),
                )
            )
        elif self._viz_raw_marker_pub is not None:
            self._viz_raw_marker_pub.publish(self._delete_marker(frame_id=frame_id, stamp=stamp, marker_id=1, ns="lidar_ball_raw"))

        if result.valid and self._viz_track_marker_pub is not None:
            self._viz_track_marker_pub.publish(
                self._ball_marker(
                    center=track_center,
                    radius=float(self.cfg.ball_radius_m),
                    frame_id=frame_id,
                    stamp=stamp,
                    marker_id=2,
                    ns="lidar_ball_track",
                    rgba=(0.1, 0.85, 0.25, 0.80),
                )
            )
        elif self._viz_track_marker_pub is not None:
            self._viz_track_marker_pub.publish(self._delete_marker(frame_id=frame_id, stamp=stamp, marker_id=2, ns="lidar_ball_track"))

    def _publish_range_gate_markers(self, *, frame_id: str, stamp) -> None:
        if self._viz_range_gate_marker_pub is None:
            return
        gate = self.extractor.range_gate_estimate if self.cfg.range_gate_enabled else None
        if gate is None:
            self._delete_range_gate_markers(frame_id=frame_id, stamp=stamp)
            return

        published = set()
        if gate.goal_plane is not None or gate.goal_top_x is not None:
            visual_goal_plane = self._range_gate_visual_goal_plane(gate)
            goal_corners_b = self._range_gate_rectangle_points_b(gate, visual_goal_plane)
            self._viz_range_gate_marker_pub.publish(
                self._line_strip_marker(
                    points=self._points_body_to_viz(goal_corners_b, frame_id),
                    frame_id=frame_id,
                    stamp=stamp,
                    marker_id=10,
                    ns="lidar_range_gate_goal",
                    rgba=(1.0, 0.48, 0.05, 0.95),
                    width=0.035,
                )
            )
            published.add(10)
            top_line_b = self._range_gate_top_line_points_b(gate, visual_goal_plane)
            if top_line_b is not None:
                self._viz_range_gate_marker_pub.publish(
                    self._line_strip_marker(
                        points=self._points_body_to_viz(top_line_b, frame_id),
                        frame_id=frame_id,
                        stamp=stamp,
                        marker_id=13,
                        ns="lidar_range_gate_goal_top",
                        rgba=(1.0, 0.95, 0.08, 1.0),
                        width=0.06,
                    )
                )
                published.add(13)
            for marker_id, side_line_b in (
                (14, self._range_gate_side_line_points_b(gate, "left")),
                (15, self._range_gate_side_line_points_b(gate, "right")),
            ):
                if side_line_b is None:
                    continue
                self._viz_range_gate_marker_pub.publish(
                    self._line_strip_marker(
                        points=self._points_body_to_viz(side_line_b, frame_id),
                        frame_id=frame_id,
                        stamp=stamp,
                        marker_id=marker_id,
                        ns="lidar_range_gate_goal_side",
                        rgba=(0.0, 0.95, 1.0, 1.0),
                        width=0.055,
                    )
                )
                published.add(marker_id)

        if gate.curtain_x is not None:
            curtain_plane = (0.0, 0.0, float(gate.curtain_x))
            curtain_corners_b = self._range_gate_rectangle_points_b(gate, curtain_plane)
            self._viz_range_gate_marker_pub.publish(
                self._line_strip_marker(
                    points=self._points_body_to_viz(curtain_corners_b, frame_id),
                    frame_id=frame_id,
                    stamp=stamp,
                    marker_id=11,
                    ns="lidar_range_gate_curtain",
                    rgba=(0.1, 0.45, 1.0, 0.75),
                    width=0.025,
                )
            )
            published.add(11)

        if (gate.goal_plane is not None or gate.goal_top_x is not None) and gate.curtain_x is not None:
            visual_goal_plane = self._range_gate_visual_goal_plane(gate)
            goal_open = self._range_gate_rectangle_points_b(gate, visual_goal_plane)[:-1]
            curtain_open = self._range_gate_rectangle_points_b(gate, (0.0, 0.0, float(gate.curtain_x)))[:-1]
            edges_b = []
            for goal_corner, curtain_corner in zip(goal_open, curtain_open):
                edges_b.extend((goal_corner, curtain_corner))
            self._viz_range_gate_marker_pub.publish(
                self._line_list_marker(
                    points=self._points_body_to_viz(np.asarray(edges_b, dtype=np.float32), frame_id),
                    frame_id=frame_id,
                    stamp=stamp,
                    marker_id=12,
                    ns="lidar_range_gate_volume",
                    rgba=(0.2, 0.95, 0.35, 0.65),
                    width=0.018,
                )
            )
            published.add(12)

        for marker_id, ns in (
            (10, "lidar_range_gate_goal"),
            (11, "lidar_range_gate_curtain"),
            (12, "lidar_range_gate_volume"),
            (13, "lidar_range_gate_goal_top"),
            (14, "lidar_range_gate_goal_side"),
            (15, "lidar_range_gate_goal_side"),
        ):
            if marker_id not in published:
                self._viz_range_gate_marker_pub.publish(self._delete_marker(frame_id=frame_id, stamp=stamp, marker_id=marker_id, ns=ns))

    def _delete_range_gate_markers(self, *, frame_id: str, stamp) -> None:
        for marker_id, ns in (
            (10, "lidar_range_gate_goal"),
            (11, "lidar_range_gate_curtain"),
            (12, "lidar_range_gate_volume"),
            (13, "lidar_range_gate_goal_top"),
            (14, "lidar_range_gate_goal_side"),
            (15, "lidar_range_gate_goal_side"),
        ):
            self._viz_range_gate_marker_pub.publish(self._delete_marker(frame_id=frame_id, stamp=stamp, marker_id=marker_id, ns=ns))

    def _range_gate_rectangle_points_b(
        self,
        gate: RangeGateEstimate,
        plane: tuple[float, float, float],
    ) -> np.ndarray:
        y0, y1 = self._range_gate_goal_y_bounds(gate)
        z0 = float(gate.z_min)
        z1 = float(gate.z_max)
        yz = np.asarray([[y0, z0], [y1, z0], [y1, z1], [y0, z1], [y0, z0]], dtype=np.float32)
        a, b, c = plane
        x = yz[:, 0] * float(a) + yz[:, 1] * float(b) + float(c)
        return np.column_stack((x, yz[:, 0], yz[:, 1])).astype(np.float32)

    def _range_gate_goal_y_bounds(self, gate: RangeGateEstimate) -> tuple[float, float]:
        if gate.goal_top_y_min is not None and gate.goal_top_y_max is not None:
            center_y = 0.5 * (float(gate.goal_top_y_min) + float(gate.goal_top_y_max))
            half_width = 0.5 * max(float(self.cfg.range_gate_goal_width_m), 1.0e-3)
            return center_y - half_width, center_y + half_width
        if gate.goal_side_left_y is not None and gate.goal_side_right_y is not None:
            return float(gate.goal_side_left_y), float(gate.goal_side_right_y)
        center_y = 0.0 if gate.goal_center_y is None else float(gate.goal_center_y)
        half_width = 0.5 * max(float(self.cfg.range_gate_goal_width_m), 1.0e-3)
        return center_y - half_width, center_y + half_width

    def _range_gate_visual_goal_plane(self, gate: RangeGateEstimate) -> tuple[float, float, float]:
        if gate.goal_top_x is not None:
            return (0.0, 0.0, float(gate.goal_top_x))
        if gate.goal_plane is not None:
            return gate.goal_plane
        return (0.0, 0.0, float(self.cfg.range_gate_goal_x or self.cfg.workspace_x_max))

    def _range_gate_top_line_points_b(
        self,
        gate: RangeGateEstimate,
        plane: tuple[float, float, float],
    ) -> np.ndarray | None:
        if gate.goal_top_z is None:
            return None
        y0, y1 = self._range_gate_goal_y_bounds(gate)
        y_mid = 0.5 * (y0 + y1)
        z = float(gate.goal_top_z)
        yz = np.asarray([[y0, z], [y_mid, z], [y1, z]], dtype=np.float32)
        if gate.goal_top_x is not None:
            x = np.full(yz.shape[0], float(gate.goal_top_x), dtype=np.float32)
        else:
            a, b, c = plane
            x = yz[:, 0] * float(a) + yz[:, 1] * float(b) + float(c)
        return np.column_stack((x, yz[:, 0], yz[:, 1])).astype(np.float32)

    def _range_gate_side_line_points_b(self, gate: RangeGateEstimate, side: str) -> np.ndarray | None:
        if gate.goal_top_x is None or gate.goal_top_z is None:
            return None
        y0, y1 = self._range_gate_goal_y_bounds(gate)
        if side == "left":
            y = y0
        elif side == "right":
            y = y1
        else:
            return None
        return np.asarray(
            [
                [float(gate.goal_top_x), float(y), float(gate.z_min)],
                [float(gate.goal_top_x), float(y), float(gate.goal_top_z)],
            ],
            dtype=np.float32,
        )

    def _points_body_to_viz(self, points_b: np.ndarray, frame_id: str) -> np.ndarray:
        points_b = np.asarray(points_b, dtype=np.float32).reshape(-1, 3)
        if frame_id == self.cfg.output_frame_id:
            return points_b
        return self.extractor.points_body_to_lidar(points_b)

    def _ball_marker(
        self,
        *,
        center: np.ndarray,
        radius: float,
        frame_id: str,
        stamp,
        marker_id: int,
        ns: str,
        rgba: tuple[float, float, float, float],
    ):
        marker = self.Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = frame_id
        marker.ns = ns
        marker.id = int(marker_id)
        marker.type = self.Marker.SPHERE
        marker.action = self.Marker.ADD
        marker.pose.position.x = float(center[0])
        marker.pose.position.y = float(center[1])
        marker.pose.position.z = float(center[2])
        marker.pose.orientation.w = 1.0
        scale = 2.0 * float(radius)
        marker.scale.x = scale
        marker.scale.y = scale
        marker.scale.z = scale
        marker.color.r = float(rgba[0])
        marker.color.g = float(rgba[1])
        marker.color.b = float(rgba[2])
        marker.color.a = float(rgba[3])
        marker.lifetime.sec = 1
        return marker

    def _line_strip_marker(
        self,
        *,
        points: np.ndarray,
        frame_id: str,
        stamp,
        marker_id: int,
        ns: str,
        rgba: tuple[float, float, float, float],
        width: float,
    ):
        return self._line_marker(
            points=points,
            marker_type=self.Marker.LINE_STRIP,
            frame_id=frame_id,
            stamp=stamp,
            marker_id=marker_id,
            ns=ns,
            rgba=rgba,
            width=width,
        )

    def _line_list_marker(
        self,
        *,
        points: np.ndarray,
        frame_id: str,
        stamp,
        marker_id: int,
        ns: str,
        rgba: tuple[float, float, float, float],
        width: float,
    ):
        return self._line_marker(
            points=points,
            marker_type=self.Marker.LINE_LIST,
            frame_id=frame_id,
            stamp=stamp,
            marker_id=marker_id,
            ns=ns,
            rgba=rgba,
            width=width,
        )

    def _line_marker(
        self,
        *,
        points: np.ndarray,
        marker_type: int,
        frame_id: str,
        stamp,
        marker_id: int,
        ns: str,
        rgba: tuple[float, float, float, float],
        width: float,
    ):
        marker = self.Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = frame_id
        marker.ns = ns
        marker.id = int(marker_id)
        marker.type = marker_type
        marker.action = self.Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = float(width)
        marker.color.r = float(rgba[0])
        marker.color.g = float(rgba[1])
        marker.color.b = float(rgba[2])
        marker.color.a = float(rgba[3])
        marker.lifetime.sec = 1
        marker.points = []
        for point in np.asarray(points, dtype=np.float32).reshape(-1, 3):
            msg_point = self.Point()
            msg_point.x = float(point[0])
            msg_point.y = float(point[1])
            msg_point.z = float(point[2])
            marker.points.append(msg_point)
        return marker

    def _delete_marker(self, *, frame_id: str, stamp, marker_id: int, ns: str):
        marker = self.Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = frame_id
        marker.ns = ns
        marker.id = int(marker_id)
        marker.action = self.Marker.DELETE
        return marker

    def _publish_invalid(self, reason: str, *, t0: float) -> None:
        now_s = time.perf_counter()
        if now_s - self._last_invalid_publish_s < float(self.cfg.publish_invalid_every_s):
            return
        self._last_invalid_publish_s = now_s
        zero = np.zeros(3, dtype=np.float32)
        result = TrackResult(
            position=zero,
            velocity=zero,
            confidence=0.0,
            valid=False,
            observed=False,
            state=self.tracker.state,
            age_s=float("inf"),
        )
        self._publish_track(result, reason, t0=t0, extras={"realtime": self._last_realtime_debug})

    def _publish_track(
        self,
        result: TrackResult,
        reason: str,
        *,
        t0: float,
        source_stamp_s: float | None = None,
        radius_m: float | None = None,
        extras: dict | None = None,
    ) -> None:
        stamp_s = time.perf_counter() if source_stamp_s is None else float(source_stamp_s)
        confidence = float(result.confidence if result.valid else 0.0)
        payload = ball_state_to_json_payload(
            BallState(
                pos_b=result.position,
                vel_b=result.velocity,
                confidence=confidence,
                source=source_code("lidar"),
                frame_id=self.cfg.output_frame_id,
                valid=bool(result.valid),
                radius_m=float(self.cfg.ball_radius_m if radius_m is None else radius_m),
            ),
            stamp_s=stamp_s,
        )
        if result.state.value == "lost":
            self._observations.clear()
            self._throw_confirmed = False
        elif result.observed and result.valid:
            self._append_throw_observation(stamp_s, result.position)
        prediction = predict_goalkeeper_intercept_from_observations(
            self._observations,
            target_x_b=float(self.cfg.prediction_target_x_b),
            min_approach_speed=float(self.cfg.prediction_min_approach_speed),
            max_time_s=float(self.cfg.prediction_max_time_s),
            gravity_z=float(self.cfg.prediction_gravity_z),
            min_observations=int(self.cfg.prediction_min_observations),
        )
        if prediction.get("valid", False):
            self._throw_confirmed = True
        elif self._throw_confirmed and result.valid:
            # Once five real frames confirmed a throw, coast through a short
            # reflectivity miss using the gravity-aware tracker state.
            prediction = predict_goalkeeper_intercept(
                result.position,
                result.velocity,
                target_x_b=float(self.cfg.prediction_target_x_b),
                min_approach_speed=float(self.cfg.prediction_min_approach_speed),
                max_time_s=float(self.cfg.prediction_max_time_s),
                gravity_z=float(self.cfg.prediction_gravity_z),
            )
            prediction["fit_observations"] = len(self._observations)
            prediction["fit_source"] = "confirmed_throw_coast"
        else:
            prediction = {
                "valid": False,
                "target_b": np.zeros(3, dtype=np.float32),
                "contact_time_s": 0.0,
                "region_name": "lefthand",
                "region_id": 0,
                "fit_observations": len(self._observations),
                "fit_source": "waiting_for_five_observations",
                "reason": prediction.get("reason", "waiting_for_five_observations"),
            }
        payload.update(
            {
                "prediction_valid": bool(result.valid and prediction["valid"]),
                "throw_detected": bool(self._throw_confirmed),
                "throw_observations": int(len(self._observations)),
                "predicted_target_b": [float(x) for x in prediction["target_b"]],
                "predicted_contact_time_s": float(prediction["contact_time_s"]),
                "predicted_region_id": int(prediction["region_id"]),
                "predicted_region_name": str(prediction["region_name"]),
                "prediction_fit_observations": int(prediction.get("fit_observations", 0)),
                "prediction_fit_source": str(prediction.get("fit_source", "single_state_fallback")),
                "prediction_reason": str(prediction.get("reason", "valid" if prediction["valid"] else "invalid")),
            }
        )
        payload.update(
            {
                "observed": bool(result.observed),
                "track_state": result.state.value,
                "track_age_s": None if not np.isfinite(result.age_s) else float(result.age_s),
                "reason": reason,
                "latency_ms": float((time.perf_counter() - t0) * 1000.0),
                "innovation_m": float(result.innovation_m),
                "input_frame_id": self.cfg.input_frame_id,
                "coordinate_convention": {
                    "frame_id": self.cfg.output_frame_id,
                    "origin": "goal_center_robot_anchor",
                    "x_positive": "goal_to_lidar",
                    "y_positive": "robot_left",
                    "z_positive": "anchor_up",
                    "lidar_axis_sign": [float(v) for v in self.extractor.lidar_axis_sign],
                    "lidar_to_output_xyz_m": [float(v) for v in self.extractor.t_lidar_to_body],
                },
            }
        )
        if extras:
            payload.update(extras)
        msg = self.String()
        msg.data = json.dumps(payload, separators=(",", ":"))
        self.pub.publish(msg)

    def _print_status(
        self,
        result: TrackResult,
        *,
        reason: str,
        extraction: BallExtraction | None,
        latency_ms: float,
    ) -> None:
        if self.cfg.debug_heartbeat:
            return
        now_s = time.perf_counter()
        if now_s - self._last_status_s < float(self.cfg.status_every_s):
            return
        self._last_status_s = now_s
        if extraction is None:
            self.node.get_logger().info(
                f"lidar_ball valid={result.valid} state={result.state.value} reason={reason} latency_ms={latency_ms:.1f}"
            )
            return
        pos = result.position
        self.node.get_logger().info(
            f"lidar_ball valid={result.valid} state={result.state.value} reason={reason} "
            f"pos=[{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}] conf={result.confidence:.2f} "
            f"points={extraction.points} radius={extraction.radius_m:.3f} latency_ms={latency_ms:.1f}"
        )


def _float3(values: Sequence[str]) -> tuple[float, float, float]:
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected exactly 3 floats")
    return float(values[0]), float(values[1]), float(values[2])


def parse_args() -> LidarBallExtractorCfg:
    tracker_defaults = default_lidar_tracker_cfg()
    parser = argparse.ArgumentParser(description="Extract a bright soccer ball from a Livox ROS2 PointCloud2 stream.")
    parser.add_argument("--pointcloud-topic", default=LidarBallExtractorCfg.pointcloud_topic)
    parser.add_argument("--output-topic", default=LidarBallExtractorCfg.output_topic)
    parser.add_argument("--input-frame-id", default=LidarBallExtractorCfg.input_frame_id)
    parser.add_argument("--output-frame-id", default=LidarBallExtractorCfg.output_frame_id)
    parser.add_argument("--detector-mode", choices=("auto", "reflectivity", "cluster"), default=LidarBallExtractorCfg.detector_mode)
    parser.add_argument("--ball-radius", type=float, default=LidarBallExtractorCfg.ball_radius_m)
    parser.add_argument("--reflectivity-threshold", type=float, default=LidarBallExtractorCfg.reflectivity_threshold)
    parser.add_argument("--center-offset", type=float, default=LidarBallExtractorCfg.center_offset_m)
    parser.add_argument("--core-radius", type=float, default=LidarBallExtractorCfg.core_radius_m)
    parser.add_argument("--shell-tolerance", type=float, default=LidarBallExtractorCfg.shell_tolerance_m)
    parser.add_argument("--reflectivity-use-clusters", action="store_true", help="Split bright points into clusters before visible-mean center estimation.")
    parser.add_argument("--no-reflectivity-clusters", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-reflectivity-cluster-extent", type=float, default=LidarBallExtractorCfg.max_reflectivity_cluster_extent_m)
    parser.add_argument("--temporal-candidate-gate", type=float, default=LidarBallExtractorCfg.temporal_candidate_gate_m)
    parser.add_argument(
        "--predicted-bright-fallback-radius",
        type=float,
        default=LidarBallExtractorCfg.predicted_bright_fallback_radius_m,
        help="Use bright points within this radius of the predicted ball when clustering fails.",
    )
    parser.add_argument("--radius-tolerance", type=float, default=LidarBallExtractorCfg.radius_tolerance_m)
    parser.add_argument("--cluster-tolerance", type=float, default=LidarBallExtractorCfg.cluster_tolerance_m)
    parser.add_argument("--voxel-size", type=float, default=LidarBallExtractorCfg.voxel_size_m)
    parser.add_argument("--min-cluster-points", type=int, default=LidarBallExtractorCfg.min_cluster_points)
    parser.add_argument("--max-cluster-points", type=int, default=LidarBallExtractorCfg.max_cluster_points)
    parser.add_argument("--min-range", type=float, default=LidarBallExtractorCfg.min_range_m)
    parser.add_argument("--max-range", type=float, default=LidarBallExtractorCfg.max_range_m)
    parser.add_argument("--workspace-x-min", type=float, default=LidarBallExtractorCfg.workspace_x_min)
    parser.add_argument("--workspace-x-max", type=float, default=LidarBallExtractorCfg.workspace_x_max)
    parser.add_argument("--workspace-y-abs-max", type=float, default=LidarBallExtractorCfg.workspace_y_abs_max)
    parser.add_argument("--workspace-z-min", type=float, default=LidarBallExtractorCfg.workspace_z_min)
    parser.add_argument("--workspace-z-max", type=float, default=LidarBallExtractorCfg.workspace_z_max)
    parser.add_argument("--range-gate", action="store_true", help="Limit ball candidates to the fitted goal/curtain volume.")
    parser.add_argument("--range-gate-y-abs-max", type=float, default=LidarBallExtractorCfg.range_gate_y_abs_max)
    parser.add_argument("--range-gate-z-min", type=float, default=LidarBallExtractorCfg.range_gate_z_min)
    parser.add_argument("--range-gate-z-max", type=float, default=LidarBallExtractorCfg.range_gate_z_max)
    parser.add_argument("--range-gate-goal-x", type=float, default=LidarBallExtractorCfg.range_gate_goal_x)
    parser.add_argument("--range-gate-curtain-x", type=float, default=LidarBallExtractorCfg.range_gate_curtain_x)
    parser.add_argument("--range-gate-goal-min-x", type=float, default=LidarBallExtractorCfg.range_gate_goal_min_x)
    parser.add_argument("--range-gate-goal-max-x", type=float, default=LidarBallExtractorCfg.range_gate_goal_max_x)
    parser.add_argument("--range-gate-goal-margin", type=float, default=LidarBallExtractorCfg.range_gate_goal_margin_m)
    parser.add_argument("--range-gate-goal-y-margin", type=float, default=LidarBallExtractorCfg.range_gate_goal_y_margin_m)
    parser.add_argument("--range-gate-curtain-margin", type=float, default=LidarBallExtractorCfg.range_gate_curtain_margin_m)
    parser.add_argument("--range-gate-bin-size", type=float, default=LidarBallExtractorCfg.range_gate_bin_size_m)
    parser.add_argument("--range-gate-goal-front-percentile", type=float, default=LidarBallExtractorCfg.range_gate_goal_front_percentile)
    parser.add_argument("--range-gate-goal-fit-band", type=float, default=LidarBallExtractorCfg.range_gate_goal_fit_band_m)
    parser.add_argument("--range-gate-goal-fit-max-residual", type=float, default=LidarBallExtractorCfg.range_gate_goal_fit_max_residual_m)
    parser.add_argument("--range-gate-min-goal-points", type=int, default=LidarBallExtractorCfg.range_gate_min_goal_points)
    parser.add_argument("--range-gate-min-curtain-points", type=int, default=LidarBallExtractorCfg.range_gate_min_curtain_points)
    parser.add_argument("--range-gate-curtain-percentile", type=float, default=LidarBallExtractorCfg.range_gate_curtain_percentile)
    parser.add_argument("--range-gate-goal-top-z", type=float, default=LidarBallExtractorCfg.range_gate_goal_top_z)
    parser.add_argument("--range-gate-goal-top-z-min", type=float, default=LidarBallExtractorCfg.range_gate_goal_top_z_min)
    parser.add_argument("--range-gate-goal-top-z-max", type=float, default=LidarBallExtractorCfg.range_gate_goal_top_z_max)
    parser.add_argument(
        "--range-gate-goal-top-middle-y-abs-max",
        type=float,
        default=LidarBallExtractorCfg.range_gate_goal_top_middle_y_abs_max,
    )
    parser.add_argument("--range-gate-goal-top-x-band", type=float, default=LidarBallExtractorCfg.range_gate_goal_top_x_band_m)
    parser.add_argument("--range-gate-goal-top-x-min", type=float, default=LidarBallExtractorCfg.range_gate_goal_top_x_min)
    parser.add_argument("--range-gate-goal-top-bin-size", type=float, default=LidarBallExtractorCfg.range_gate_goal_top_bin_size_m)
    parser.add_argument("--range-gate-min-top-points", type=int, default=LidarBallExtractorCfg.range_gate_min_top_points)
    parser.add_argument(
        "--range-gate-min-top-layer-points",
        type=int,
        default=LidarBallExtractorCfg.range_gate_min_top_layer_points,
    )
    parser.add_argument("--range-gate-goal-wall-gap", type=float, default=LidarBallExtractorCfg.range_gate_goal_wall_gap_m)
    parser.add_argument("--range-gate-goal-width", type=float, default=LidarBallExtractorCfg.range_gate_goal_width_m)
    parser.add_argument("--no-range-gate-freeze-goal", action="store_true")
    parser.add_argument("--range-gate-side-x-band", type=float, default=LidarBallExtractorCfg.range_gate_side_x_band_m)
    parser.add_argument("--range-gate-side-y-bin-size", type=float, default=LidarBallExtractorCfg.range_gate_side_y_bin_size_m)
    parser.add_argument("--range-gate-min-side-points", type=int, default=LidarBallExtractorCfg.range_gate_min_side_points)
    parser.add_argument("--range-gate-side-min-abs-y", type=float, default=LidarBallExtractorCfg.range_gate_side_min_abs_y)
    parser.add_argument("--range-gate-side-min-z-span", type=float, default=LidarBallExtractorCfg.range_gate_side_min_z_span_m)
    parser.add_argument("--range-gate-require-estimate", action="store_true")
    parser.add_argument("--range-gate-refresh", action="store_true", help="Re-estimate the goal/curtain gate every frame instead of locking once.")
    parser.add_argument("--lidar-to-body-xyz", nargs=3, metavar=("X", "Y", "Z"), default=LidarBallExtractorCfg.lidar_to_body_xyz)
    parser.add_argument("--lidar-to-body-rpy", nargs=3, metavar=("ROLL", "PITCH", "YAW"), default=LidarBallExtractorCfg.lidar_to_body_rpy)
    parser.add_argument(
        "--lidar-axis-sign",
        nargs=3,
        type=float,
        metavar=("SX", "SY", "SZ"),
        default=LidarBallExtractorCfg.lidar_axis_sign,
        help="Sign conversion from LiDAR coordinate convention before pose transform; use 1 -1 1 when LiDAR y is right.",
    )
    parser.add_argument("--prediction-target-x-b", type=float, default=LidarBallExtractorCfg.prediction_target_x_b)
    parser.add_argument(
        "--prediction-min-approach-speed",
        type=float,
        default=LidarBallExtractorCfg.prediction_min_approach_speed,
    )
    parser.add_argument("--prediction-max-time-s", type=float, default=LidarBallExtractorCfg.prediction_max_time_s)
    parser.add_argument("--prediction-gravity-z", type=float, default=LidarBallExtractorCfg.prediction_gravity_z)
    parser.add_argument(
        "--prediction-min-observations",
        type=int,
        default=LidarBallExtractorCfg.prediction_min_observations,
        help="Start trajectory prediction after this many real observations (default: 5 at 10 Hz).",
    )
    parser.add_argument("--prediction-restart-gap-s", type=float, default=LidarBallExtractorCfg.prediction_restart_gap_s)
    parser.add_argument("--status-every-s", type=float, default=LidarBallExtractorCfg.status_every_s)
    parser.add_argument("--realtime-expected-hz", type=float, default=LidarBallExtractorCfg.realtime_expected_hz)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--viz-frame-id", default=LidarBallExtractorCfg.viz_frame_id)
    parser.add_argument("--viz-topic-prefix", default=LidarBallExtractorCfg.viz_topic_prefix)
    parser.add_argument("--viz-cloud-max-points", type=int, default=LidarBallExtractorCfg.viz_cloud_max_points)
    parser.add_argument("--viz-ball-points", type=int, default=LidarBallExtractorCfg.viz_ball_points)
    parser.add_argument("--viz-show-raw", action="store_true")
    parser.add_argument("--viz-publish-every-s", type=float, default=LidarBallExtractorCfg.viz_publish_every_s)
    parser.add_argument("--no-debug-heartbeat", action="store_true")
    parser.add_argument("--track-confirm-hits", type=int, default=tracker_defaults.confirm_hits)
    parser.add_argument("--track-max-coast-s", type=float, default=tracker_defaults.max_coast_s)
    parser.add_argument("--track-min-publish-confidence", type=float, default=tracker_defaults.min_publish_confidence)
    parser.add_argument("--track-max-predict-dt", type=float, default=tracker_defaults.max_predict_dt_s)
    parser.add_argument("--track-process-pos-noise", type=float, default=tracker_defaults.process_pos_noise)
    parser.add_argument("--track-process-vel-noise", type=float, default=tracker_defaults.process_vel_noise)
    parser.add_argument("--track-measurement-noise", type=float, default=tracker_defaults.measurement_noise)
    parser.add_argument("--track-mahalanobis-gate", type=float, default=tracker_defaults.mahalanobis_gate)
    parser.add_argument("--track-max-speed", type=float, default=tracker_defaults.max_ball_speed_mps)
    parser.add_argument("--track-max-reacquire-jump", type=float, default=tracker_defaults.max_reacquire_jump_m)
    args = parser.parse_args()
    tracker_cfg = BallTrackerCfg(
        confirm_hits=args.track_confirm_hits,
        max_coast_s=args.track_max_coast_s,
        min_publish_confidence=args.track_min_publish_confidence,
        max_predict_dt_s=args.track_max_predict_dt,
        process_pos_noise=args.track_process_pos_noise,
        process_vel_noise=args.track_process_vel_noise,
        measurement_noise=args.track_measurement_noise,
        mahalanobis_gate=args.track_mahalanobis_gate,
        max_reacquire_jump_m=args.track_max_reacquire_jump,
        max_ball_speed_mps=args.track_max_speed,
        gravity_z_mps2=tracker_defaults.gravity_z_mps2,
    )
    return LidarBallExtractorCfg(
        pointcloud_topic=args.pointcloud_topic,
        output_topic=args.output_topic,
        input_frame_id=args.input_frame_id,
        output_frame_id=args.output_frame_id,
        detector_mode=args.detector_mode,
        ball_radius_m=args.ball_radius,
        reflectivity_threshold=args.reflectivity_threshold,
        center_offset_m=args.center_offset,
        core_radius_m=args.core_radius,
        shell_tolerance_m=args.shell_tolerance,
        reflectivity_use_clusters=bool(args.reflectivity_use_clusters and not args.no_reflectivity_clusters),
        max_reflectivity_cluster_extent_m=args.max_reflectivity_cluster_extent,
        temporal_candidate_gate_m=args.temporal_candidate_gate,
        predicted_bright_fallback_radius_m=args.predicted_bright_fallback_radius,
        radius_tolerance_m=args.radius_tolerance,
        cluster_tolerance_m=args.cluster_tolerance,
        voxel_size_m=args.voxel_size,
        min_cluster_points=args.min_cluster_points,
        max_cluster_points=args.max_cluster_points,
        min_range_m=args.min_range,
        max_range_m=args.max_range,
        workspace_x_min=args.workspace_x_min,
        workspace_x_max=args.workspace_x_max,
        workspace_y_abs_max=args.workspace_y_abs_max,
        workspace_z_min=args.workspace_z_min,
        workspace_z_max=args.workspace_z_max,
        range_gate_enabled=args.range_gate,
        range_gate_y_abs_max=args.range_gate_y_abs_max,
        range_gate_z_min=args.range_gate_z_min,
        range_gate_z_max=args.range_gate_z_max,
        range_gate_goal_x=args.range_gate_goal_x,
        range_gate_curtain_x=args.range_gate_curtain_x,
        range_gate_goal_min_x=args.range_gate_goal_min_x,
        range_gate_goal_max_x=args.range_gate_goal_max_x,
        range_gate_goal_margin_m=args.range_gate_goal_margin,
        range_gate_goal_y_margin_m=args.range_gate_goal_y_margin,
        range_gate_curtain_margin_m=args.range_gate_curtain_margin,
        range_gate_bin_size_m=args.range_gate_bin_size,
        range_gate_goal_front_percentile=args.range_gate_goal_front_percentile,
        range_gate_goal_fit_band_m=args.range_gate_goal_fit_band,
        range_gate_goal_fit_max_residual_m=args.range_gate_goal_fit_max_residual,
        range_gate_min_goal_points=args.range_gate_min_goal_points,
        range_gate_min_curtain_points=args.range_gate_min_curtain_points,
        range_gate_curtain_percentile=args.range_gate_curtain_percentile,
        range_gate_goal_top_z=args.range_gate_goal_top_z,
        range_gate_goal_top_z_min=args.range_gate_goal_top_z_min,
        range_gate_goal_top_z_max=args.range_gate_goal_top_z_max,
        range_gate_goal_top_middle_y_abs_max=args.range_gate_goal_top_middle_y_abs_max,
        range_gate_goal_top_x_band_m=args.range_gate_goal_top_x_band,
        range_gate_goal_top_x_min=args.range_gate_goal_top_x_min,
        range_gate_goal_top_bin_size_m=args.range_gate_goal_top_bin_size,
        range_gate_min_top_points=args.range_gate_min_top_points,
        range_gate_min_top_layer_points=args.range_gate_min_top_layer_points,
        range_gate_goal_wall_gap_m=args.range_gate_goal_wall_gap,
        range_gate_goal_width_m=args.range_gate_goal_width,
        range_gate_freeze_goal=not args.no_range_gate_freeze_goal,
        range_gate_side_x_band_m=args.range_gate_side_x_band,
        range_gate_side_y_bin_size_m=args.range_gate_side_y_bin_size,
        range_gate_min_side_points=args.range_gate_min_side_points,
        range_gate_side_min_abs_y=args.range_gate_side_min_abs_y,
        range_gate_side_min_z_span_m=args.range_gate_side_min_z_span,
        range_gate_keep_without_estimate=not args.range_gate_require_estimate,
        range_gate_lock_once=not args.range_gate_refresh,
        lidar_to_body_xyz=_float3(args.lidar_to_body_xyz),
        lidar_to_body_rpy=_float3(args.lidar_to_body_rpy),
        lidar_axis_sign=_float3(args.lidar_axis_sign),
        prediction_target_x_b=args.prediction_target_x_b,
        prediction_min_approach_speed=args.prediction_min_approach_speed,
        prediction_max_time_s=args.prediction_max_time_s,
        prediction_gravity_z=args.prediction_gravity_z,
        prediction_min_observations=args.prediction_min_observations,
        prediction_restart_gap_s=args.prediction_restart_gap_s,
        status_every_s=args.status_every_s,
        realtime_expected_hz=args.realtime_expected_hz,
        visualize=args.visualize,
        viz_frame_id=args.viz_frame_id,
        viz_topic_prefix=args.viz_topic_prefix,
        viz_cloud_max_points=args.viz_cloud_max_points,
        viz_ball_points=args.viz_ball_points,
        viz_show_raw=args.viz_show_raw,
        viz_publish_every_s=args.viz_publish_every_s,
        debug_heartbeat=not args.no_debug_heartbeat,
        tracker=tracker_cfg,
    )


def main() -> int:
    cfg = parse_args()

    import rclpy

    rclpy.init()
    node = LidarBallExtractorNode(cfg)
    try:
        rclpy.spin(node.node)
    finally:
        node.close()
        node.node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
