from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np


SOURCE_CODES = {
    "unknown": 0,
    "camera": 1,
    "lidar": 2,
    "fusion": 3,
    "manual": 4,
    "json": 6,
}


def source_code(source: Any) -> int:
    if isinstance(source, (int, np.integer)):
        return int(source)
    if source is None or source == "":
        raise ValueError("Ball state source must be explicit.")
    text = str(source).lower()
    try:
        return int(text)
    except ValueError:
        if text not in SOURCE_CODES:
            raise ValueError(f"Unknown ball state source: {source!r}.")
        return SOURCE_CODES[text]


def vector3(value: Any, *, field: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"Ball state is missing '{field}'.")
    if isinstance(value, dict):
        missing = [axis for axis in ("x", "y", "z") if axis not in value]
        if missing:
            raise ValueError(f"Ball state field '{field}' is missing components: {missing}.")
        value = [value["x"], value["y"], value["z"]]
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"Ball state field '{field}' must have exactly 3 values.")
    if not np.isfinite(arr).all():
        raise ValueError(f"Ball state field '{field}' contains non-finite values.")
    return arr.astype(np.float32, copy=False)


def _strict_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"Ball state field '{field}' must be a JSON boolean.")


def _strict_optional_float(value: Any, *, field: str) -> float | None:
    if value is None or value == "":
        return None
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"Ball state field '{field}' must be finite.")
    return out


def _strict_float(value: Any, *, field: str) -> float:
    out = _strict_optional_float(value, field=field)
    if out is None:
        raise ValueError(f"Ball state field '{field}' must be present and finite.")
    return out


@dataclass
class BallState:
    pos_b: np.ndarray
    vel_b: np.ndarray | None = None
    stamp_s: float | None = None
    receipt_stamp_s: float | None = None
    confidence: float = 1.0
    source: int = 0
    frame_id: str = ""
    valid: bool = True
    radius_m: float | None = None

    def normalized(self) -> "BallState":
        pos_b = vector3(self.pos_b, field="pos_b")
        vel_b = None if self.vel_b is None else vector3(self.vel_b, field="vel_b")
        confidence_raw = _strict_float(self.confidence, field="confidence")
        if confidence_raw < 0.0 or confidence_raw > 1.0:
            raise ValueError(f"Ball state confidence must be in [0, 1], got {confidence_raw}.")
        return BallState(
            pos_b=pos_b,
            vel_b=vel_b,
            stamp_s=_strict_optional_float(self.stamp_s, field="stamp_s"),
            receipt_stamp_s=_strict_optional_float(self.receipt_stamp_s, field="receipt_stamp_s"),
            confidence=confidence_raw,
            source=int(self.source),
            frame_id=str(self.frame_id),
            valid=_strict_bool(self.valid, field="valid"),
            radius_m=_strict_optional_float(self.radius_m, field="radius_m"),
        )


def ball_state_from_json(data: str | dict[str, Any]) -> BallState:
    payload = json.loads(data) if isinstance(data, str) else dict(data)
    required = [
        "frame_id",
        "stamp_monotonic_s",
        "valid",
        "confidence",
        "source",
        "position_b",
        "velocity_b",
    ]
    missing = [key for key in required if key not in payload or payload.get(key) in (None, "")]
    if missing:
        raise ValueError(f"Ball state JSON is missing required keys: {missing}.")
    stamp_s = _strict_float(payload.get("stamp_monotonic_s"), field="stamp_monotonic_s")
    return BallState(
        pos_b=vector3(payload["position_b"], field="position_b"),
        vel_b=vector3(payload["velocity_b"], field="velocity_b"),
        stamp_s=stamp_s,
        confidence=_strict_float(payload["confidence"], field="confidence"),
        source=source_code(payload["source"]),
        frame_id=str(payload["frame_id"]),
        valid=_strict_bool(payload["valid"], field="valid"),
        radius_m=_strict_optional_float(payload.get("radius_m"), field="radius_m"),
    ).normalized()


def ball_state_to_json_payload(state: BallState, *, stamp_s: float) -> dict[str, Any]:
    state = state.normalized()
    if state.vel_b is None:
        raise ValueError("Ball state JSON payload requires velocity_b.")
    return {
        "frame_id": state.frame_id,
        "stamp_monotonic_s": float(stamp_s),
        "valid": bool(state.valid),
        "confidence": float(state.confidence),
        "source": int(state.source),
        "position_b": [float(x) for x in state.pos_b],
        "velocity_b": [float(x) for x in state.vel_b],
        "radius_m": None if state.radius_m is None else float(state.radius_m),
    }
