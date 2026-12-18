from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class TrackState(str, Enum):
    LOST = "lost"
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    COASTING = "coasting"


@dataclass
class BallTrackerCfg:
    confirm_hits: int = 2
    max_coast_s: float = 0.08
    min_publish_confidence: float = 0.20
    max_predict_dt_s: float = 0.05
    process_pos_noise: float = 0.03
    process_vel_noise: float = 1.2
    measurement_noise: float = 0.06
    mahalanobis_gate: float = 16.0
    max_reacquire_jump_m: float = 0.9
    max_ball_speed_mps: float = 15.0
    gravity_z_mps2: float = 0.0


@dataclass(frozen=True)
class TrackResult:
    position: np.ndarray
    velocity: np.ndarray
    confidence: float
    valid: bool
    observed: bool
    state: TrackState
    age_s: float
    innovation_m: float = 0.0


class BallTrackKalman:
    """3D constant-velocity Kalman tracker with short, confidence-decayed coast."""

    def __init__(self, cfg: BallTrackerCfg):
        self.cfg = cfg
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.state = TrackState.LOST
        self.hit_count = 0
        self.last_measurement_s: float | None = None
        self.last_predict_s: float | None = None
        self.last_confidence = 0.0

    @property
    def initialized(self) -> bool:
        return self.state != TrackState.LOST or self.last_measurement_s is not None

    @property
    def position(self) -> np.ndarray:
        return self.x[:3, 0].astype(np.float32)

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:6, 0].astype(np.float32)

    def reset(self) -> None:
        self.x[:] = 0.0
        self.P = np.eye(6, dtype=np.float64)
        self.state = TrackState.LOST
        self.hit_count = 0
        self.last_measurement_s = None
        self.last_predict_s = None
        self.last_confidence = 0.0

    def update(self, measurement: np.ndarray, confidence: float, stamp_s: float) -> TrackResult:
        z = np.asarray(measurement, dtype=np.float64).reshape(3, 1)
        if not np.isfinite(z).all():
            raise ValueError("Ball tracker measurement must be finite.")
        confidence = float(confidence)
        if not np.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
            raise ValueError(f"Ball tracker confidence must be in [0, 1], got {confidence}.")
        stamp_s = float(stamp_s)

        if self.last_measurement_s is None or self.state == TrackState.LOST:
            self._reset_to_measurement(z, stamp_s, confidence)
            return self._result(observed=True, valid=self._confirmed(), age_s=0.0, innovation_m=0.0)

        dt = self._dt(stamp_s)
        self._predict(dt)
        innovation = z - self.H @ self.x
        innovation_m = float(np.linalg.norm(innovation))
        if self._reject_measurement(innovation, confidence, dt):
            return self.predict_only(stamp_s, innovation_m=innovation_m)

        self._correct(z, confidence)
        self.hit_count += 1
        self.state = TrackState.CONFIRMED if self._confirmed() else TrackState.TENTATIVE
        self.last_measurement_s = stamp_s
        self.last_predict_s = stamp_s
        self.last_confidence = confidence
        return self._result(observed=True, valid=self._confirmed(), age_s=0.0, innovation_m=innovation_m)

    def predict_only(self, stamp_s: float, *, innovation_m: float = 0.0) -> TrackResult:
        stamp_s = float(stamp_s)
        if self.last_measurement_s is None:
            self.state = TrackState.LOST
            return self._result(observed=False, valid=False, age_s=float("inf"), innovation_m=innovation_m)

        dt = self._dt(stamp_s)
        self._predict(dt)
        age_s = max(0.0, stamp_s - self.last_measurement_s)
        if self._confirmed() and age_s <= float(self.cfg.max_coast_s):
            self.state = TrackState.COASTING
            confidence = self._coast_confidence(age_s)
            valid = confidence >= float(self.cfg.min_publish_confidence)
            return self._result(observed=False, valid=valid, age_s=age_s, confidence=confidence, innovation_m=innovation_m)

        self.state = TrackState.LOST
        self.hit_count = 0
        self.x[3:6, 0] = 0.0
        return self._result(observed=False, valid=False, age_s=age_s, confidence=0.0, innovation_m=innovation_m)

    def _reset_to_measurement(self, z: np.ndarray, stamp_s: float, confidence: float) -> None:
        self.x[:] = 0.0
        self.x[:3, 0] = z[:, 0]
        self.P = np.eye(6, dtype=np.float64) * 0.25
        self.hit_count = 1
        self.state = TrackState.CONFIRMED if self._confirmed() else TrackState.TENTATIVE
        self.last_measurement_s = stamp_s
        self.last_predict_s = stamp_s
        self.last_confidence = confidence

    def _confirmed(self) -> bool:
        return self.hit_count >= max(1, int(self.cfg.confirm_hits))

    def _dt(self, stamp_s: float) -> float:
        if self.last_predict_s is None:
            self.last_predict_s = stamp_s
            return 1.0e-3
        dt = stamp_s - self.last_predict_s
        return float(np.clip(dt, 1.0e-3, float(self.cfg.max_predict_dt_s)))

    def _transition(self, dt: float) -> np.ndarray:
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        return F

    def _process_noise(self, dt: float) -> np.ndarray:
        pos_q = float(self.cfg.process_pos_noise) ** 2
        vel_q = float(self.cfg.process_vel_noise) ** 2
        return np.diag([pos_q, pos_q, pos_q, vel_q, vel_q, vel_q]).astype(np.float64) * max(dt, 1.0e-3)

    def _predict(self, dt: float) -> None:
        F = self._transition(dt)
        self.x = F @ self.x
        gravity_z = float(self.cfg.gravity_z_mps2)
        if gravity_z != 0.0:
            self.x[2, 0] += 0.5 * gravity_z * dt * dt
            self.x[5, 0] += gravity_z * dt
        self.P = F @ self.P @ F.T + self._process_noise(dt)
        speed = float(np.linalg.norm(self.x[3:6, 0]))
        max_speed = float(self.cfg.max_ball_speed_mps)
        if speed > max_speed > 0.0:
            self.x[3:6, 0] *= max_speed / speed
        if self.last_predict_s is not None:
            self.last_predict_s += dt

    def _correct(self, z: np.ndarray, confidence: float) -> None:
        noise = float(self.cfg.measurement_noise) / max(float(confidence), 0.15)
        R = np.eye(3, dtype=np.float64) * (noise * noise)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P @ (I - K @ self.H).T + K @ R @ K.T

    def _reject_measurement(self, innovation: np.ndarray, confidence: float, dt: float) -> bool:
        S = self.H @ self.P @ self.H.T + np.eye(3, dtype=np.float64) * float(self.cfg.measurement_noise) ** 2
        mahal_sq = float((innovation.T @ np.linalg.inv(S) @ innovation).item())
        innovation_m = float(np.linalg.norm(innovation))
        adaptive_jump = float(self.cfg.max_reacquire_jump_m) + float(self.cfg.max_ball_speed_mps) * max(dt, 1.0e-3)
        if innovation_m > adaptive_jump:
            return True
        return mahal_sq > float(self.cfg.mahalanobis_gate)

    def _coast_confidence(self, age_s: float) -> float:
        coast = max(float(self.cfg.max_coast_s), 1.0e-6)
        decay = max(0.0, 1.0 - age_s / coast)
        return float(np.clip(self.last_confidence * decay, 0.0, 1.0))

    def _result(
        self,
        *,
        observed: bool,
        valid: bool,
        age_s: float,
        confidence: float | None = None,
        innovation_m: float,
    ) -> TrackResult:
        conf = self.last_confidence if confidence is None else float(confidence)
        return TrackResult(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            confidence=float(np.clip(conf, 0.0, 1.0)),
            valid=bool(valid),
            observed=bool(observed),
            state=self.state,
            age_s=float(age_s),
            innovation_m=float(innovation_m),
        )
