"""Validated 6-axis F/T wrench transformation pipeline (sensor -> tool -> base TCP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WrenchConfig:
    input_frame: str = "sensor"  # "sensor" | "base"
    sensor_to_tool_axis_map: np.ndarray | None = None  # (3, 3) orthogonal rotation
    sensor_origin_in_tool_m: np.ndarray | None = None  # (3,) r_sensor_in_tool
    environment_on_robot_scale: float = 1.0
    auto_tare_on_prepare: bool = True
    tare_samples: int = 50
    low_pass_alpha: float = 1.0
    wrench_timeout_s: float = 0.1
    require_fresh_wrench: bool = True

    @staticmethod
    def from_dicts(wrench_dict: dict[str, Any], control_dict: dict[str, Any]) -> "WrenchConfig":
        raw_map = wrench_dict.get("sensor_to_tool_axis_map", [1, 0, 0, 0, 1, 0, 0, 0, 1])
        arr = np.asarray(raw_map, dtype=np.float64).reshape(-1)
        if arr.size != 9:
            raise ValueError(
                f"sensor_to_tool_axis_map must have exactly 9 elements (3x3), got {arr.size}"
            )
        rot = arr.reshape(3, 3)
        ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
        det = float(np.linalg.det(rot))
        if ortho_err > 1.0e-5 or abs(abs(det) - 1.0) > 1.0e-5:
            raise ValueError(
                f"sensor_to_tool_axis_map must be orthogonal (ortho_err={ortho_err:.2e}, det={det:.3f})"
            )

        origin = np.asarray(wrench_dict.get("sensor_origin_in_tool_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        if origin.shape != (3,):
            raise ValueError(f"sensor_origin_in_tool_m must have shape (3,), got {origin.shape}")

        alpha = float(wrench_dict.get("low_pass_alpha", 1.0))
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"low_pass_alpha must be in (0, 1], got {alpha}")

        input_frame = str(wrench_dict.get("input_frame", "sensor")).lower()
        if input_frame not in ("sensor", "base"):
            raise ValueError(f"input_frame must be 'sensor' or 'base', got '{input_frame}'")

        return WrenchConfig(
            input_frame=input_frame,
            sensor_to_tool_axis_map=rot,
            sensor_origin_in_tool_m=origin,
            environment_on_robot_scale=float(wrench_dict.get("environment_on_robot_scale", 1.0)),
            auto_tare_on_prepare=bool(wrench_dict.get("auto_tare_on_prepare", True)),
            tare_samples=max(1, int(wrench_dict.get("tare_samples", 50))),
            low_pass_alpha=alpha,
            wrench_timeout_s=float(control_dict.get("wrench_timeout_s", 0.1)),
            require_fresh_wrench=bool(control_dict.get("require_fresh_wrench", True)),
        )


class WrenchProcessor:
    """Transforms raw F/T sensor wrenches into base-aligned TCP environment-on-robot wrenches."""

    def __init__(self, cfg: WrenchConfig) -> None:
        self.cfg = cfg
        self._rot_tool_sensor = (
            np.eye(3, dtype=np.float64)
            if cfg.sensor_to_tool_axis_map is None
            else cfg.sensor_to_tool_axis_map.copy()
        )
        self._r_sensor_in_tool = (
            np.zeros(3, dtype=np.float64)
            if cfg.sensor_origin_in_tool_m is None
            else cfg.sensor_origin_in_tool_m.copy()
        )
        self._bias = np.zeros(6, dtype=np.float64)
        self._tare_acc: list[np.ndarray] = []
        self._filtered = np.zeros(6, dtype=np.float64)
        self._initialized = False

    def reset_tare(self) -> None:
        self._bias.fill(0.0)
        self._tare_acc.clear()
        self._filtered.fill(0.0)
        self._initialized = False

    def add_tare_sample(self, raw_wrench: np.ndarray) -> bool:
        """Accumulate a sample during PREPARE; returns True once tare bias is finalized."""
        sample = np.asarray(raw_wrench, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(sample)):
            raise ValueError("Non-finite wrench sample received during tare")
        self._tare_acc.append(sample)
        if len(self._tare_acc) >= self.cfg.tare_samples:
            self._bias = np.mean(self._tare_acc, axis=0)
            return True
        return False

    @property
    def bias(self) -> np.ndarray:
        return self._bias.copy()

    def process(
        self,
        raw_wrench: np.ndarray,
        rot_base_tool: np.ndarray,
        *,
        wrench_age_s: float = 0.0,
        use_measured_wrench: bool = True,
    ) -> tuple[np.ndarray, bool]:
        """Return (wrench_tcp_base[6], valid). Raises RuntimeError on required stale wrench."""
        if not use_measured_wrench:
            return np.zeros(6, dtype=np.float64), True

        if wrench_age_s > self.cfg.wrench_timeout_s:
            if self.cfg.require_fresh_wrench:
                raise RuntimeError(
                    f"Measured wrench stale ({wrench_age_s:.3f}s > {self.cfg.wrench_timeout_s:.3f}s)"
                )
            return np.zeros(6, dtype=np.float64), False

        w = np.asarray(raw_wrench, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(w)):
            raise RuntimeError("Non-finite wrench reading received")

        w_tared = (w - self._bias) * self.cfg.environment_on_robot_scale
        f_raw = w_tared[:3]
        m_raw = w_tared[3:]

        if self.cfg.input_frame == "sensor":
            f_tool = self._rot_tool_sensor @ f_raw
            m_sensor_in_tool = self._rot_tool_sensor @ m_raw
            # Shift moment from sensor origin to TCP origin: M_tcp = M_sensor + r_sensor_in_tool x F
            m_tool = m_sensor_in_tool + np.cross(self._r_sensor_in_tool, f_tool)
            f_base = rot_base_tool @ f_tool
            m_base = rot_base_tool @ m_tool
            wrench_base = np.concatenate((f_base, m_base))
        else:
            wrench_base = w_tared

        if not self._initialized or self.cfg.low_pass_alpha >= 1.0:
            self._filtered = wrench_base
            self._initialized = True
        else:
            a = self.cfg.low_pass_alpha
            self._filtered = a * wrench_base + (1.0 - a) * self._filtered

        return self._filtered.copy(), True
