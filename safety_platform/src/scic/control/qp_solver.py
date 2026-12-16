"""Fast exact-penalty 7-DoF NCBF-QP solver with analytic bypass and warm-started OSQP.

Solves (CONTROLLER_SPEC_NN_NCBF.md section 2.6):
  min_{ddq, s}  0.5 ||ddq - ddq_nom||_2^2 + rho * 1^T s + 0.5 * eps_s ||s||_2^2
  s.t.          ddq_lo <= ddq <= ddq_hi
                tau_lo_eff - s <= M ddq - tau_base <= tau_hi_eff + s
                s >= 0
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import osqp
from scipy import optimize, sparse


@dataclass(frozen=True)
class QpResult:
    ddq_cmd: np.ndarray
    slack: np.ndarray
    qp_ok: bool
    bypassed: bool
    status: str
    solve_time_us: float
    mfcq_violated: bool = False


class ExactPenaltyQpSolver:
    """Pre-structured warm-started OSQP solver for the 2n-variable exact-penalty NCBF-QP."""

    def __init__(
        self,
        ndof: int = 7,
        *,
        rho: float = 1000.0,
        eps_s: float = 1.0e-6,
        tol: float = 1.0e-5,
    ) -> None:
        self.ndof = int(ndof)
        self.rho = float(rho)
        self.eps_s = float(eps_s)
        self.tol = float(tol)
        n = self.ndof

        # Hessian P = diag(I_n, eps_s * I_n) — constant across all steps
        self._P = sparse.diags(
            np.concatenate((np.ones(n, dtype=np.float64), np.full(n, self.eps_s, dtype=np.float64))),
            format="csc",
        )

        # Constraint matrix A (shape 4n x 2n) with fixed sparsity pattern:
        # Row block 0 (n): ddq in [ddq_lo, ddq_hi]                 -> [ I_n,   0  ]
        # Row block 1 (n): s >= 0                                  -> [  0,   I_n ]
        # Row block 2 (n): M ddq - s <= tau_hi_eff + tau_base      -> [  M,  -I_n ]
        # Row block 3 (n): M ddq + s >= tau_lo_eff + tau_base      -> [  M,  +I_n ]
        I_n = sparse.eye(n, format="csc")
        Z_n = sparse.csc_matrix((n, n), dtype=np.float64)
        M_dense_mask = sparse.csc_matrix(np.ones((n, n), dtype=np.float64))
        A_template = sparse.bmat(
            [
                [I_n, Z_n],
                [Z_n, I_n],
                [M_dense_mask, -I_n],
                [M_dense_mask, I_n],
            ],
            format="csc",
        )
        self._A_template = A_template
        self._A_data = A_template.data.copy()

        # Precompute flat CSC indices for updating M entries in rows [2n:3n] and [3n:4n]
        self._m_idx_upper = np.empty((n, n), dtype=np.int64)
        self._m_idx_lower = np.empty((n, n), dtype=np.int64)
        indptr = A_template.indptr
        indices = A_template.indices
        for col in range(n):
            col_start = indptr[col]
            col_end = indptr[col + 1]
            row_ids = indices[col_start:col_end]
            for pos, r in enumerate(row_ids):
                if 2 * n <= r < 3 * n:
                    self._m_idx_upper[r - 2 * n, col] = col_start + pos
                elif 3 * n <= r < 4 * n:
                    self._m_idx_lower[r - 3 * n, col] = col_start + pos

        self._q_vec = np.zeros(2 * n, dtype=np.float64)
        self._q_vec[n:] = self.rho
        self._l_vec = np.full(4 * n, -np.inf, dtype=np.float64)
        self._u_vec = np.full(4 * n, np.inf, dtype=np.float64)
        self._l_vec[n : 2 * n] = 0.0

        self._solver = osqp.OSQP()
        self._solver.setup(
            P=self._P,
            q=self._q_vec,
            A=self._A_template,
            l=np.zeros(4 * n, dtype=np.float64),
            u=np.ones(4 * n, dtype=np.float64),
            verbose=False,
            warm_starting=True,
            polishing=True,
            adaptive_rho=True,
            eps_abs=self.tol,
            eps_rel=self.tol,
            max_iter=1500,
        )

    def solve(
        self,
        *,
        ddq_nom: np.ndarray,
        ddq_lo: np.ndarray,
        ddq_hi: np.ndarray,
        mass_matrix: np.ndarray,
        tau_base: np.ndarray,
        tau_lo_eff: np.ndarray,
        tau_hi_eff: np.ndarray,
        tau_scale: np.ndarray | None = None,
    ) -> QpResult:
        """Solve torque-normalized exact-penalty NCBF-QP with <1 us bypass and explicit MFCQ guard."""
        t0 = time.perf_counter()
        n = self.ndof

        # Explicitly detect inverted NCBF boxes (MFCQ violation) rather than silently swapping
        inverted = ddq_lo > ddq_hi
        mfcq_violated = bool(np.any(inverted))
        if mfcq_violated:
            mid = 0.5 * (ddq_lo + ddq_hi)
            lo_eff = np.where(inverted, mid, ddq_lo)
            hi_eff = np.where(inverted, mid, ddq_hi)
        else:
            lo_eff = ddq_lo
            hi_eff = ddq_hi

        # Fast exact analytic bypass: unconstrained ddq_nom is globally optimal if feasible
        tau_nom = mass_matrix @ ddq_nom - tau_base
        if (
            not mfcq_violated
            and np.all(ddq_nom >= lo_eff - 1.0e-9)
            and np.all(ddq_nom <= hi_eff + 1.0e-9)
            and np.all(tau_nom >= tau_lo_eff - 1.0e-9)
            and np.all(tau_nom <= tau_hi_eff + 1.0e-9)
        ):
            elapsed_us = (time.perf_counter() - t0) * 1.0e6
            return QpResult(
                ddq_cmd=ddq_nom.copy(),
                slack=np.zeros(n, dtype=np.float64),
                qp_ok=True,
                bypassed=True,
                status="bypass",
                solve_time_us=elapsed_us,
                mfcq_violated=False,
            )

        # Normalize torque rows by tau_scale (e.g., tau_lim) so exact penalty rho is dimensionless
        # across heavy shoulder joints and low-inertia wrist joints
        scale = (
            np.ones(n, dtype=np.float64)
            if tau_scale is None
            else np.maximum(np.asarray(tau_scale, dtype=np.float64), 1.0e-6)
        )
        inv_scale = 1.0 / scale
        m_scaled = mass_matrix * inv_scale[:, None]

        # Update OSQP numeric data in-place (zero symbolic re-factorization)
        self._A_data[self._m_idx_upper] = m_scaled
        self._A_data[self._m_idx_lower] = m_scaled
        self._q_vec[:n] = -ddq_nom

        self._l_vec[:n] = lo_eff
        self._u_vec[:n] = hi_eff
        # s >= 0 already set in _l_vec[n:2n], _u_vec[n:2n] = +inf
        self._l_vec[2 * n : 3 * n] = -np.inf
        self._u_vec[2 * n : 3 * n] = (tau_hi_eff + tau_base) * inv_scale
        self._l_vec[3 * n : 4 * n] = (tau_lo_eff + tau_base) * inv_scale
        self._u_vec[3 * n : 4 * n] = np.inf

        self._solver.update(q=self._q_vec, l=self._l_vec, u=self._u_vec, Ax=self._A_data)
        res = self._solver.solve(raise_error=False)
        elapsed_us = (time.perf_counter() - t0) * 1.0e6

        status_val = int(res.info.status_val)
        x = res.x
        if status_val in (1, 2) and x is not None and np.all(np.isfinite(x)):
            ddq_cmd = np.clip(x[:n], lo_eff, hi_eff)
            slack_nm = np.maximum(0.0, x[n:]) * scale
            status = (
                "mfcq_violated"
                if mfcq_violated
                else ("solved" if status_val == 1 else "solved_inaccurate")
            )
            return QpResult(
                ddq_cmd=ddq_cmd,
                slack=slack_nm,
                qp_ok=not mfcq_violated,
                bypassed=False,
                status=status,
                solve_time_us=elapsed_us,
                mfcq_violated=mfcq_violated,
            )

        # Deterministic safe fallback: hard NCBF box clamp guarantees forward invariance
        ddq_fb = np.clip(ddq_nom, lo_eff, hi_eff)
        tau_fb = mass_matrix @ ddq_fb - tau_base
        slack_fb = np.maximum(0.0, np.maximum(tau_fb - tau_hi_eff, tau_lo_eff - tau_fb))
        return QpResult(
            ddq_cmd=ddq_fb,
            slack=slack_fb,
            qp_ok=False,
            bypassed=False,
            status="mfcq_violated" if mfcq_violated else f"fallback({res.info.status})",
            solve_time_us=elapsed_us,
            mfcq_violated=mfcq_violated,
        )


def _solve_directional_force_lp(
    *,
    j_dir: np.ndarray,
    mass_matrix: np.ndarray,
    c_plus_g_plus_rob: np.ndarray,
    ddq_lo: np.ndarray,
    ddq_hi: np.ndarray,
    tau_lo_eff: np.ndarray,
    tau_hi_eff: np.ndarray,
) -> float:
    """Exact LP: max_{ddq, alpha >= 0} alpha s.t. ddq in [lo, hi], tau_lo <= M ddq + c - alpha*j_dir <= tau_hi."""
    n = mass_matrix.shape[0]
    # Decision vector z = [ddq (n), alpha (1)], minimize -alpha
    c_obj = np.zeros(n + 1, dtype=np.float64)
    c_obj[n] = -1.0

    # M ddq - alpha j_dir <= tau_hi_eff - c_plus_g_plus_rob
    # -M ddq + alpha j_dir <= -tau_lo_eff + c_plus_g_plus_rob
    a_ub = np.vstack(
        (
            np.hstack((mass_matrix, -j_dir[:, None])),
            np.hstack((-mass_matrix, j_dir[:, None])),
        )
    )
    b_ub = np.concatenate((tau_hi_eff - c_plus_g_plus_rob, -tau_lo_eff + c_plus_g_plus_rob))
    bounds = [(float(ddq_lo[i]), float(ddq_hi[i])) for i in range(n)] + [(0.0, 500.0)]
    res = optimize.linprog(c_obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success and res.x is not None and np.isfinite(res.x[n]):
        return float(max(0.0, res.x[n]))
    return 0.0


def compute_admissible_wrench_margin(
    *,
    jacobian_tcp: np.ndarray,
    mass_matrix: np.ndarray,
    c_plus_g_plus_rob: np.ndarray,
    ddq_lo: np.ndarray,
    ddq_hi: np.ndarray,
    tau_lim: np.ndarray,
    tau_lo_eff: np.ndarray | None = None,
    tau_hi_eff: np.ndarray | None = None,
    force_direction: np.ndarray | None = None,
) -> float:
    """Exact zero-slack admissible TCP force margin F_max [N] via LP (includes rate-tightened box).

    - If `force_direction` (unit 3-vector of active TCP force) is supplied, solves the exact
      directional LP along `d = F_h / ||F_h||` so `||F_h|| <= F_max(d)` iff zero-slack feasible.
    - Otherwise returns the inscribed-ball certified margin `min_{+-e_k} F_max(+-e_k) / sqrt(3)`
      guaranteeing zero-slack feasibility for all force directions inside the sphere ||F_h|| <= F_cert.
    """
    if np.any(ddq_lo > ddq_hi):
        return 0.0
    t_lo = -tau_lim if tau_lo_eff is None else tau_lo_eff
    t_hi = tau_lim if tau_hi_eff is None else tau_hi_eff
    j_lin = jacobian_tcp[:3, :]  # 3 x n

    if force_direction is not None:
        d = np.asarray(force_direction, dtype=np.float64).reshape(3)
        dn = float(np.linalg.norm(d))
        if dn > 1.0e-9:
            d = d / dn
            j_dir = j_lin.T @ d
            return _solve_directional_force_lp(
                j_dir=j_dir,
                mass_matrix=mass_matrix,
                c_plus_g_plus_rob=c_plus_g_plus_rob,
                ddq_lo=ddq_lo,
                ddq_hi=ddq_hi,
                tau_lo_eff=t_lo,
                tau_hi_eff=t_hi,
            )

    axis_margins: list[float] = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            j_dir = sign * j_lin[axis, :]
            axis_margins.append(
                _solve_directional_force_lp(
                    j_dir=j_dir,
                    mass_matrix=mass_matrix,
                    c_plus_g_plus_rob=c_plus_g_plus_rob,
                    ddq_lo=ddq_lo,
                    ddq_hi=ddq_hi,
                    tau_lo_eff=t_lo,
                    tau_hi_eff=t_hi,
                )
            )
    return float(min(axis_margins) / np.sqrt(3.0))
