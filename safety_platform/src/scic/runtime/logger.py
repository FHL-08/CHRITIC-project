"""Crash-resilient 1 kHz experiment logger (CSV + NPZ + .failure.txt) and log replayer."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from scic.types import ControlCommand, DragForceState, RobotState


class ExperimentLogger:
    """High-rate CSV logger with periodic flushing and NPZ export on close."""

    def __init__(
        self,
        directory: Path,
        *,
        robot_name: str,
        variant: str,
        ndof: int = 7,
        flush_steps: int = 25,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        stem = f"{stamp}_{robot_name}_{variant}"
        self.csv_path = self.directory / f"{stem}.csv"
        self.npz_path = self.directory / f"{stem}.npz"
        self.failure_path = self.directory / f"{stem}.failure.txt"
        self.ndof = ndof
        self.flush_steps = max(1, int(flush_steps))

        self._file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._header = (
            ["t_s", "drag_active", "drag_role"]
            + [f"drag_origin_{ax}" for ax in "xyz"]
            + [f"drag_force_{ax}" for ax in "xyz"]
            + [f"wrench_{ax}" for ax in ("fx", "fy", "fz", "tx", "ty", "tz")]
            + [f"q_{i + 1}" for i in range(ndof)]
            + [f"dq_{i + 1}" for i in range(ndof)]
            + [f"q_ref_{i + 1}" for i in range(ndof)]
            + [f"tau_cmd_{i + 1}" for i in range(ndof)]
            + [f"tau_applied_{i + 1}" for i in range(ndof)]
            + [f"barrier_{i + 1}" for i in range(ndof)]
            + [f"ee_pos_{ax}" for ax in "xyz"]
            + [f"ee_des_{ax}" for ax in "xyz"]
            + ["min_h", "ee_pos_err_m", "ee_ori_err_rad", "nn_weight_norm", "qp_time_us", "ctrl_time_us", "qp_ok"]
        )
        self._writer.writerow(self._header)
        self._samples = 0
        self._steps_since_flush = 0
        self._closed = False
        self._npz_rows: list[list[float]] = []

    @property
    def samples(self) -> int:
        return self._samples

    def write(
        self,
        *,
        state: RobotState,
        cmd: ControlCommand,
        tau_applied: np.ndarray,
        drag: DragForceState,
    ) -> None:
        if self._closed:
            return
        d = cmd.diagnostics
        row = (
            [float(state.t_s), 1 if drag.active else 0, drag.role]
            + drag.origin_world.tolist()
            + drag.force_world.tolist()
            + state.wrench_tcp_base.tolist()
            + state.q.tolist()
            + state.dq.tolist()
            + d.q_ref.tolist()
            + cmd.tau_total.tolist()
            + np.asarray(tau_applied, dtype=np.float64).tolist()
            + d.barrier.tolist()
            + d.ee_pos.tolist()
            + d.ee_des.tolist()
            + [
                float(d.min_h),
                float(d.ee_pos_err_m),
                float(d.ee_ori_err_rad),
                float(d.nn_weight_norm),
                float(d.qp_time_us),
                float(d.ctrl_time_us),
                1 if cmd.qp_ok else 0,
            ]
        )
        self._writer.writerow(row)
        # Store numeric subset for compact NPZ export
        self._npz_rows.append(
            [float(state.t_s), float(d.min_h), float(d.ee_pos_err_m), float(d.ee_ori_err_rad)]
            + state.q.tolist()
            + state.dq.tolist()
            + cmd.tau_total.tolist()
        )
        self._samples += 1
        self._steps_since_flush += 1
        if self._steps_since_flush >= self.flush_steps:
            self._file.flush()
            self._steps_since_flush = 0

    def record_failure(self, reason: str) -> None:
        self.failure_path.write_text(f"{datetime.now().isoformat()} | {reason}\n", encoding="utf-8")

    def close(self) -> Path:
        if not self._closed:
            self._file.flush()
            self._file.close()
            self._closed = True
            if self._npz_rows:
                arr = np.asarray(self._npz_rows, dtype=np.float64)
                np.savez_compressed(
                    self.npz_path,
                    t_s=arr[:, 0],
                    min_h=arr[:, 1],
                    ee_pos_err_m=arr[:, 2],
                    ee_ori_err_rad=arr[:, 3],
                    q=arr[:, 4 : 4 + self.ndof],
                    dq=arr[:, 4 + self.ndof : 4 + 2 * self.ndof],
                    tau_cmd=arr[:, 4 + 2 * self.ndof : 4 + 3 * self.ndof],
                )
        return self.csv_path


def replay_csv_log(csv_path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed rows from a recorded CSV experiment log."""
    with Path(csv_path).open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            parsed: dict[str, Any] = {}
            for key, val in row.items():
                if key == "drag_role":
                    parsed[key] = val
                else:
                    parsed[key] = float(val)
            yield parsed
