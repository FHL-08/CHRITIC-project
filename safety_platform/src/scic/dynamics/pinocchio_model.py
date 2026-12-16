"""Fast Pinocchio 4.x nominal dynamics & kinematics model (~7 us/step).

Decouples controller nominal dynamics from Newton plant simulation so both
Newton simulation and 1 kHz real-robot hardware share the exact same model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pinocchio as pin

from scic.types import RobotSpec


@dataclass(frozen=True)
class DynamicsSnapshot:
    mass_matrix: np.ndarray       # (ndof, ndof) symmetric positive-definite M_hat(q)
    coriolis_bias: np.ndarray     # (ndof,) C_hat(q, dq) @ dq
    gravity: np.ndarray           # (ndof,) g_hat(q)
    jacobian_tcp: np.ndarray      # (6, ndof) base-aligned [v; omega] at EE TCP
    ee_pos: np.ndarray            # (3,) world/base position of EE TCP
    ee_rot: np.ndarray            # (3, 3) world/base rotation matrix of EE TCP
    ee_quat_xyzw: np.ndarray      # (4,) [x, y, z, w] quaternion of EE TCP
    tcp_rot_base: np.ndarray      # (3, 3) rotation of tcp_link frame in base


def rot_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [x, y, z, w]."""
    q = pin.Quaternion(rot)
    q.normalize()
    return np.array([q.x, q.y, q.z, q.w], dtype=np.float64)


def orientation_error_axis_angle(rot_des: np.ndarray, rot_cur: np.ndarray) -> np.ndarray:
    """Base-frame 3D orientation error e_o = log3(R_des @ R_cur^T) (rot_cur -> rot_des)."""
    return pin.log3(rot_des @ rot_cur.T)


class PinocchioDynamicsModel:
    """Nominal rigid-body dynamics & FK/Jacobian engine backed by Pinocchio."""

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec
        self.model = pin.buildModelFromUrdf(str(spec.urdf_path))
        if self.model.nv != spec.ndof:
            raise ValueError(
                f"URDF {spec.urdf_path} has nv={self.model.nv}, expected ndof={spec.ndof}"
            )
        self.data = self.model.createData()
        self._ee_fid = self.model.getFrameId(spec.ee_link)
        if self._ee_fid >= self.model.nframes:
            raise ValueError(f"EE link '{spec.ee_link}' not found in URDF {spec.urdf_path}")
        self._tcp_fid = self.model.getFrameId(spec.tcp_link)
        if self._tcp_fid >= self.model.nframes:
            self._tcp_fid = self._ee_fid

        # Precompute (nq_j, idx_q) for each actuated joint 1..ndof (handles continuous cos/sin joints)
        self._joint_q_layout: list[tuple[int, int]] = []
        idx_q = 0
        for j_id in range(1, self.model.njoints):
            nj = int(self.model.joints[j_id].nq)
            self._joint_q_layout.append((idx_q, nj))
            idx_q += nj

        self._q_pin_buf = np.zeros(self.model.nq, dtype=np.float64)
        self._aux_data = self.model.createData()
        self._link_frame_ids: dict[str, int] = {}
        for link_name in spec.link_names:
            fid = self.model.getFrameId(link_name)
            if fid < self.model.nframes:
                self._link_frame_ids[link_name] = fid

    def tcp_kinematics_and_jdot(
        self, q: np.ndarray, dq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (ee_pos, ee_rot, J_tcp, J_dot_tcp) in LOCAL_WORLD_ALIGNED frame."""
        q_pin = self.to_pinocchio_q(q)
        v = np.asarray(dq, dtype=np.float64)
        pin.computeJointJacobiansTimeVariation(self.model, self._aux_data, q_pin, v)
        pin.updateFramePlacement(self.model, self._aux_data, self._ee_fid)
        J = pin.getFrameJacobian(
            self.model, self._aux_data, self._ee_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        ).copy()
        J_dot = pin.getFrameJacobianTimeVariation(
            self.model, self._aux_data, self._ee_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        ).copy()
        oMf = self._aux_data.oMf[self._ee_fid]
        return oMf.translation.copy(), oMf.rotation.copy(), J, J_dot

    def to_pinocchio_q(self, q: np.ndarray) -> np.ndarray:
        """Map ndof joint angles to Pinocchio configuration vector (cos/sin on continuous joints)."""
        q_arr = np.asarray(q, dtype=np.float64)
        if q_arr.shape != (self.spec.ndof,):
            raise ValueError(f"Expected q shape ({self.spec.ndof},), got {q_arr.shape}")
        q_pin = self._q_pin_buf
        for j, (idx_q, nj) in enumerate(self._joint_q_layout):
            angle = float(q_arr[j])
            if nj == 2:
                q_pin[idx_q] = math.cos(angle)
                q_pin[idx_q + 1] = math.sin(angle)
            else:
                q_pin[idx_q] = angle
        return q_pin

    def compute(self, q: np.ndarray, dq: np.ndarray) -> DynamicsSnapshot:
        """Compute M_hat, C_hat*dq, g_hat, base-aligned TCP Jacobian, and EE pose."""
        q_pin = self.to_pinocchio_q(q)
        v = np.asarray(dq, dtype=np.float64)
        pin.computeAllTerms(self.model, self.data, q_pin, v)
        pin.updateFramePlacement(self.model, self.data, self._ee_fid)
        if self._tcp_fid != self._ee_fid:
            pin.updateFramePlacement(self.model, self.data, self._tcp_fid)

        # Symmetrize CRBA upper-triangular M into full matrix
        M_upper = self.data.M
        M = np.triu(M_upper) + np.triu(M_upper, 1).T
        g = self.data.g.copy()
        c_dq = (self.data.nle - self.data.g).copy()
        J_tcp = pin.getFrameJacobian(
            self.model, self.data, self._ee_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        ).copy()

        oMf_ee = self.data.oMf[self._ee_fid]
        ee_pos = oMf_ee.translation.copy()
        ee_rot = oMf_ee.rotation.copy()
        ee_quat = rot_to_quat_xyzw(ee_rot)
        tcp_rot = self.data.oMf[self._tcp_fid].rotation.copy()

        return DynamicsSnapshot(
            mass_matrix=M,
            coriolis_bias=c_dq,
            gravity=g,
            jacobian_tcp=J_tcp,
            ee_pos=ee_pos,
            ee_rot=ee_rot,
            ee_quat_xyzw=ee_quat,
            tcp_rot_base=tcp_rot,
        )

    def link_poses(self, q: np.ndarray) -> dict[str, dict[str, list[float]]]:
        """Compute world/base poses {pos:[3], quat_xyzw:[4]} for all robot links."""
        q_pin = self.to_pinocchio_q(q)
        pin.forwardKinematics(self.model, self.data, q_pin)
        pin.updateFramePlacements(self.model, self.data)
        poses: dict[str, dict[str, list[float]]] = {}
        for name, fid in self._link_frame_ids.items():
            oMf = self.data.oMf[fid]
            poses[name] = {
                "pos": oMf.translation.tolist(),
                "quat_xyzw": rot_to_quat_xyzw(oMf.rotation).tolist(),
            }
        return poses

    def verify_newton_parity(
        self,
        q: np.ndarray | None = None,
        dq: np.ndarray | None = None,
        *,
        atol_m: float = 1.0e-4,
        atol_g: float = 1.0e-3,
        atol_c: float = 1.0e-3,
        atol_p: float = 1.0e-4,
    ) -> dict[str, float]:
        """Cross-check Pinocchio nominal dynamics against Newton on the exact same URDF."""
        import newton
        import warp as wp

        wp.init()
        q_test = self.spec.q_home.copy() if q is None else np.asarray(q, dtype=np.float64)
        dq_test = (
            np.array([0.1, -0.2, 0.15, -0.1, 0.2, -0.15, 0.1], dtype=np.float64)[: self.spec.ndof]
            if dq is None
            else np.asarray(dq, dtype=np.float64)
        )

        snap = self.compute(q_test, dq_test)

        builder = newton.ModelBuilder()
        builder.add_urdf(str(self.spec.urdf_path), floating=False)
        nm = builder.finalize(device="cpu")
        if nm.joint_dof_count != self.spec.ndof:
            raise AssertionError(
                f"Newton URDF ndof={nm.joint_dof_count} != spec.ndof={self.spec.ndof}"
            )
        st = nm.state()
        st.joint_q.assign(q_test.astype(np.float32))
        st.joint_qd.assign(dq_test.astype(np.float32))
        newton.eval_fk(nm, st.joint_q, st.joint_qd, st)

        M_wp = wp.zeros((1, self.spec.ndof, self.spec.ndof), dtype=wp.float32, device="cpu")
        g_wp = wp.zeros(self.spec.ndof, dtype=wp.float32, device="cpu")
        c_wp = wp.zeros(self.spec.ndof, dtype=wp.float32, device="cpu")
        newton.eval_inverse_dynamics_passive(
            nm, st, mass_matrix=M_wp, gravity_force=g_wp, coriolis_force=c_wp
        )

        ee_idx = nm.body_count - 1
        for i, lbl in enumerate(nm.body_label):
            if lbl.rsplit("/", 1)[-1] == self.spec.ee_link:
                ee_idx = i
                break

        err_m = float(np.max(np.abs(snap.mass_matrix - M_wp.numpy()[0])))
        err_g = float(np.max(np.abs(snap.gravity - g_wp.numpy())))
        err_c = float(np.max(np.abs(snap.coriolis_bias - c_wp.numpy())))
        err_p = float(np.max(np.abs(snap.ee_pos - st.body_q.numpy()[ee_idx, :3])))

        if err_m > atol_m or err_g > atol_g or err_c > atol_c or err_p > atol_p:
            raise AssertionError(
                f"Pinocchio/Newton parity failed for {self.spec.name}: "
                f"err_M={err_m:.2e}, err_g={err_g:.2e}, err_C={err_c:.2e}, err_p={err_p:.2e}"
            )

        return {"err_m": err_m, "err_g": err_g, "err_c": err_c, "err_p": err_p}
