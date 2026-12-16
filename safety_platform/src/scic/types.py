"""Core typed data contracts shared across simulation, hardware HAL, controller, and dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Any, Protocol
import xml.etree.ElementTree as ET

import numpy as np
import yaml

PLATFORM_ROOT = Path(__file__).resolve().parents[2]
AVAILABLE_ROBOTS: tuple[str, ...] = ("kinova_gen3", "franka_panda")
AVAILABLE_VARIANTS: tuple[str, ...] = (
    "full",
    "smc_cbf_qp",
    "cbf_qp",
    "mr_nn",
    "aworm",
    "nominal",
    "gravity_comp",
)
ROBOT_ALIASES: dict[str, str] = {
    "kinova": "kinova_gen3",
    "kinova_gen3": "kinova_gen3",
    "gen3": "kinova_gen3",
    "panda": "franka_panda",
    "franka": "franka_panda",
    "franka_panda": "franka_panda",
}


class RunnerState(str, Enum):
    IDLE = "IDLE"
    PREPARING = "PREPARING"
    ENGAGING = "ENGAGING"
    ACTIVE = "ACTIVE"
    ESTOP = "ESTOP"
    FAULT = "FAULT"


@dataclass(frozen=True)
class LinkVisualSpec:
    link_name: str
    mesh_url: str
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    origin_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "link_name": self.link_name,
            "mesh_url": self.mesh_url,
            "origin_xyz": list(self.origin_xyz),
            "origin_rpy": list(self.origin_rpy),
            "scale": list(self.scale),
        }


@dataclass(frozen=True)
class PlantFidelityConfig:
    enabled: bool
    reflected_armature: np.ndarray
    viscous_damping: np.ndarray
    coulomb_friction: np.ndarray
    stiction_velocity: np.ndarray
    actuator_time_constant_s: float
    param_mismatch_scale: float = 0.0
    param_mismatch_mode: str = "uniform"  # "uniform" | "per_link_random"
    param_mismatch_seed: int = 0
    velocity_noise_std: float = 0.0


@dataclass(frozen=True)
class RobotSpec:
    name: str
    display_name: str
    ndof: int
    urdf_path: Path
    meshes_dir: Path
    urdf_url: str
    meshes_base_url: str
    ee_link: str
    tcp_link: str
    tcp_offset: np.ndarray
    compensates_gravity_internally: bool
    joint_names: tuple[str, ...]
    link_names: tuple[str, ...]
    q_home: np.ndarray
    continuous_joint_mask: tuple[bool, ...]
    pos_limited_mask: tuple[bool, ...]
    q_min: np.ndarray
    q_max: np.ndarray
    dq_max: np.ndarray
    tau_lim: np.ndarray
    tau_peak: np.ndarray
    tau_rate_max: np.ndarray
    links_visual: tuple[LinkVisualSpec, ...]

    @property
    def q_mid(self) -> np.ndarray:
        """Midpoint of asymmetric joint box bounds (0 for continuous joints)."""
        mid = 0.5 * (self.q_min + self.q_max)
        return np.where(np.asarray(self.pos_limited_mask, dtype=bool), mid, 0.0)

    @property
    def q_half(self) -> np.ndarray:
        """Half-width of asymmetric joint box bounds (1e9 for continuous joints)."""
        half = 0.5 * (self.q_max - self.q_min)
        return np.where(np.asarray(self.pos_limited_mask, dtype=bool), half, 1.0e9)

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "ndof": self.ndof,
            "joint_names": list(self.joint_names),
            "link_names": list(self.link_names),
            "ee_link": self.ee_link,
            "tcp_offset": self.tcp_offset.tolist(),
            "q_min": self.q_min.tolist(),
            "q_max": self.q_max.tolist(),
            "pos_limited_mask": list(self.pos_limited_mask),
            "continuous_joint_mask": list(self.continuous_joint_mask),
            "dq_max": self.dq_max.tolist(),
            "tau_lim": self.tau_lim.tolist(),
            "tau_peak": self.tau_peak.tolist(),
            "urdf_url": self.urdf_url,
            "meshes_base_url": self.meshes_base_url,
            "links_visual": [lv.to_dict() for lv in self.links_visual],
        }


@dataclass(frozen=True)
class RobotConfig:
    spec: RobotSpec
    control: dict[str, Any]
    plant_fidelity: PlantFidelityConfig
    hardware: dict[str, Any]


@dataclass
class RobotState:
    t_s: float
    q: np.ndarray
    dq: np.ndarray
    tau_measured: np.ndarray
    wrench_tcp_base: np.ndarray
    wrench_valid: bool = True
    state_age_s: float = 0.0
    wrench_age_s: float = 0.0
    gravity_hw: np.ndarray | None = None


@dataclass
class DragForceState:
    active: bool = False
    link_name: str = ""
    role: str = "none"  # "tcp" | "body" | "none"
    origin_world: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    force_world: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    mag_n: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "link_name": self.link_name,
            "role": self.role,
            "origin_world": self.origin_world.tolist(),
            "force_world": self.force_world.tolist(),
            "mag_n": float(self.mag_n),
        }


@dataclass
class ControllerDiagnostics:
    q_ref: np.ndarray
    ee_pos: np.ndarray
    ee_des: np.ndarray
    ee_pos_err_m: float
    ee_ori_err_rad: float
    min_h: float
    barrier: np.ndarray
    max_abs_r: float
    nn_weight_norm: float
    max_ddq_diff: float
    max_torque_slack: float
    qp_time_us: float
    ctrl_time_us: float
    max_abs_tau: float
    tcp_force_n: float
    max_abs_ah: float
    max_w_hat: float
    max_abs_do: float
    max_robust_margin: float
    cbf_active_mask: list[bool]
    cbf_active_count: int
    qp_bypassed: bool
    qp_status: str = "solved"
    d_hat_o: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float64))
    f_hat: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float64))
    qp_slack: np.ndarray = field(default_factory=lambda: np.zeros(7, dtype=np.float64))
    cbf_lower: np.ndarray = field(default_factory=lambda: np.full(7, -1.0e6, dtype=np.float64))
    cbf_upper: np.ndarray = field(default_factory=lambda: np.full(7, 1.0e6, dtype=np.float64))

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "min_h": float(self.min_h),
            "max_abs_r": float(self.max_abs_r),
            "nn_weight_norm": float(self.nn_weight_norm),
            "max_ddq_diff": float(self.max_ddq_diff),
            "max_torque_slack": float(self.max_torque_slack),
            "qp_time_us": float(self.qp_time_us),
            "ctrl_time_us": float(self.ctrl_time_us),
            "max_abs_tau": float(self.max_abs_tau),
            "tcp_force_n": float(self.tcp_force_n),
            "max_abs_ah": float(self.max_abs_ah),
            "max_w_hat": float(self.max_w_hat),
            "max_abs_do": float(self.max_abs_do),
            "max_robust_margin": float(self.max_robust_margin),
            "cbf_active_mask": [bool(x) for x in self.cbf_active_mask],
            "cbf_active_count": int(self.cbf_active_count),
            "qp_bypassed": bool(self.qp_bypassed),
            "qp_status": str(self.qp_status),
        }


@dataclass
class ControlCommand:
    tau_total: np.ndarray
    qp_ok: bool
    diagnostics: ControllerDiagnostics


@dataclass
class TelemetryFrame:
    t_s: float
    state: str
    robot: str
    variant: str
    q: list[float]
    dq: list[float]
    q_ref: list[float]
    tau_cmd: list[float]
    tau_lim: list[float]
    link_poses: dict[str, dict[str, list[float]]]
    ee_pos: list[float]
    ee_des: list[float]
    ee_pos_err_m: float
    ee_ori_err_rad: float
    wrench_tcp: list[float]
    drag_force: dict[str, Any]
    metrics: dict[str, Any]
    recording: dict[str, Any]
    fault_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_s": self.t_s,
            "state": self.state,
            "robot": self.robot,
            "variant": self.variant,
            "q": self.q,
            "dq": self.dq,
            "q_ref": self.q_ref,
            "tau_cmd": self.tau_cmd,
            "tau_lim": self.tau_lim,
            "link_poses": self.link_poses,
            "ee_pos": self.ee_pos,
            "ee_des": self.ee_des,
            "ee_pos_err_m": self.ee_pos_err_m,
            "ee_ori_err_rad": self.ee_ori_err_rad,
            "wrench_tcp": self.wrench_tcp,
            "drag_force": self.drag_force,
            "metrics": self.metrics,
            "recording": self.recording,
            "fault_reason": self.fault_reason,
        }


class ControllerProtocol(Protocol):
    """Single controller interface shared by Newton simulation and real robot hardware."""

    @property
    def variant(self) -> str: ...

    def set_variant(self, variant: str) -> None: ...

    def reset(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ee_pos_des: np.ndarray | None = None,
        ee_quat_des_xyzw: np.ndarray | None = None,
        tau_prev: np.ndarray | None = None,
    ) -> None: ...

    def set_target(
        self,
        ee_pos: np.ndarray,
        ee_quat_xyzw: np.ndarray | None = None,
    ) -> None: ...

    def evaluate_barriers(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray: ...

    def preview(self, state: RobotState, dt: float) -> ControlCommand: ...

    def step(self, state: RobotState, dt: float) -> ControlCommand: ...


def wrap_joint_diff(
    a: np.ndarray,
    b: np.ndarray,
    continuous_mask: tuple[bool, ...] | np.ndarray,
) -> np.ndarray:
    """Shortest-arc angular difference (a - b) on continuous joints; plain difference otherwise."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mask = np.asarray(continuous_mask, dtype=bool)
    if np.any(mask):
        wrapped = np.remainder(diff[mask] + math.pi, 2.0 * math.pi) - math.pi
        diff = diff.copy()
        diff[mask] = wrapped
    return diff


def normalize_robot_name(name: str) -> str:
    key = name.strip().lower()
    if key not in ROBOT_ALIASES:
        raise ValueError(f"Unknown robot '{name}'. Available: {AVAILABLE_ROBOTS}")
    return ROBOT_ALIASES[key]


def parse_urdf_visuals(urdf_path: Path, platform_root: Path = PLATFORM_ROOT) -> tuple[LinkVisualSpec, ...]:
    """Extract visual mesh descriptors from a URDF so backend and Three.js stay in lockstep."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = urdf_path.parent
    visuals: list[LinkVisualSpec] = []
    for link_el in root.findall("link"):
        link_name = link_el.attrib.get("name", "")
        for vis_el in link_el.findall("visual"):
            geom_el = vis_el.find("geometry")
            if geom_el is None:
                continue
            mesh_el = geom_el.find("mesh")
            if mesh_el is None or "filename" not in mesh_el.attrib:
                continue
            raw_fname = mesh_el.attrib["filename"]
            resolved = (urdf_dir / raw_fname).resolve()
            try:
                rel = resolved.relative_to(platform_root.resolve()).as_posix()
                mesh_url = f"/{rel}"
            except ValueError:
                mesh_url = raw_fname

            origin_el = vis_el.find("origin")
            xyz = (0.0, 0.0, 0.0)
            rpy = (0.0, 0.0, 0.0)
            if origin_el is not None:
                if "xyz" in origin_el.attrib:
                    xyz_vals = [float(x) for x in origin_el.attrib["xyz"].split()]
                    xyz = (xyz_vals[0], xyz_vals[1], xyz_vals[2])
                if "rpy" in origin_el.attrib:
                    rpy_vals = [float(x) for x in origin_el.attrib["rpy"].split()]
                    rpy = (rpy_vals[0], rpy_vals[1], rpy_vals[2])

            scale = (1.0, 1.0, 1.0)
            if "scale" in mesh_el.attrib:
                sc_vals = [float(x) for x in mesh_el.attrib["scale"].split()]
                scale = (sc_vals[0], sc_vals[1], sc_vals[2])

            visuals.append(
                LinkVisualSpec(
                    link_name=link_name,
                    mesh_url=mesh_url,
                    origin_xyz=xyz,
                    origin_rpy=rpy,
                    scale=scale,
                )
            )
    return tuple(visuals)


def load_robot_config(robot_name: str, platform_root: Path = PLATFORM_ROOT) -> RobotConfig:
    canonical = normalize_robot_name(robot_name)
    cfg_path = platform_root / "configs" / f"{canonical}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Robot config not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rc = raw["robot"]
    urdf_path = (platform_root / rc["urdf_rel_path"]).resolve()
    meshes_dir = (platform_root / rc["meshes_rel_dir"]).resolve()
    if not urdf_path.exists():
        raise FileNotFoundError(f"URDF not found: {urdf_path}")

    ndof = int(rc["ndof"])
    q_min = np.asarray(rc["q_min"], dtype=np.float64)
    q_max = np.asarray(rc["q_max"], dtype=np.float64)
    dq_max = np.asarray(rc["dq_max"], dtype=np.float64)
    tau_lim = np.asarray(rc["tau_lim"], dtype=np.float64)
    tau_peak = np.asarray(rc["tau_peak"], dtype=np.float64)
    tau_rate_max = np.asarray(rc["tau_rate_max"], dtype=np.float64)
    q_home = np.asarray(rc["q_home"], dtype=np.float64)
    for arr_name, arr in (
        ("q_min", q_min),
        ("q_max", q_max),
        ("dq_max", dq_max),
        ("tau_lim", tau_lim),
        ("tau_peak", tau_peak),
        ("tau_rate_max", tau_rate_max),
        ("q_home", q_home),
    ):
        if arr.shape != (ndof,):
            raise ValueError(f"{canonical}.{arr_name} shape {arr.shape} != ({ndof},)")
    if np.any(q_max <= q_min):
        raise ValueError(f"{canonical}: q_max must strictly exceed q_min")

    links_visual = parse_urdf_visuals(urdf_path, platform_root)
    spec = RobotSpec(
        name=canonical,
        display_name=str(rc["display_name"]),
        ndof=ndof,
        urdf_path=urdf_path,
        meshes_dir=meshes_dir,
        urdf_url=f"/{rc['urdf_rel_path']}",
        meshes_base_url=f"/{rc['meshes_rel_dir']}",
        ee_link=str(rc["ee_link"]),
        tcp_link=str(rc["tcp_link"]),
        tcp_offset=np.asarray(rc["tcp_offset"], dtype=np.float64),
        compensates_gravity_internally=bool(rc["compensates_gravity_internally"]),
        joint_names=tuple(rc["joint_names"]),
        link_names=tuple(rc["link_names"]),
        q_home=q_home,
        continuous_joint_mask=tuple(bool(x) for x in rc["continuous_joint_mask"]),
        pos_limited_mask=tuple(bool(x) for x in rc["pos_limited_mask"]),
        q_min=q_min,
        q_max=q_max,
        dq_max=dq_max,
        tau_lim=tau_lim,
        tau_peak=tau_peak,
        tau_rate_max=tau_rate_max,
        links_visual=links_visual,
    )

    pf = raw["plant_fidelity"]
    plant_fidelity = PlantFidelityConfig(
        enabled=bool(pf["enabled"]),
        reflected_armature=np.asarray(pf["reflected_armature"], dtype=np.float64),
        viscous_damping=np.asarray(pf["viscous_damping"], dtype=np.float64),
        coulomb_friction=np.asarray(pf["coulomb_friction"], dtype=np.float64),
        stiction_velocity=np.asarray(pf["stiction_velocity"], dtype=np.float64),
        actuator_time_constant_s=float(pf["actuator_time_constant_s"]),
        param_mismatch_scale=float(pf.get("param_mismatch_scale", 0.0)),
    )

    return RobotConfig(
        spec=spec,
        control=dict(raw["control"]),
        plant_fidelity=plant_fidelity,
        hardware=dict(raw["hardware"]),
    )
