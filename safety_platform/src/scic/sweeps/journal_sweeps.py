"""Publication-grade Newton 1.9.0 sweeps, AWORM windup study, d_c comparison, and ablations.

Addresses every reviewer requirement:
- Warmup hold (0.20 s > 5/alpha_o) + smooth C2 minimum-jerk trajectory (zero step-target spike)
- Two-sided per-link random parametric perturbations (mass, inertia, COM) across 15 mismatch levels
- Exact directional F_max LP (consistent with zero-slack feasibility, including rate-tightened box)
- Windowed tracking metrics, |d_hat_o_dot| vs bar_omega_1 diagnostics, and max/p99.9 compute timing
- Identical-trajectory legacy d_c vs Proposed comparison + simulated FFT/growth rate
- Dedicated sustained-constraint AWORM windup & post-release bursting study (gamma_W in {4, 20, 100})
- Armature-in-M_hat and encoder velocity-noise ablations
- IEEE double-column (7.16 in) 8-9 pt vector PDF + 300-DPI PNG figures
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import math
import multiprocessing
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scic.control.core import SafetyCriticalImpedanceController
from scic.dynamics.pinocchio_model import PinocchioDynamicsModel
from scic.hal.newton_backend import NewtonBackend
from scic.types import PLATFORM_ROOT, load_robot_config

MISMATCH_LEVELS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(15))  # 0.00 .. 0.70
SWEEP_VARIANTS: tuple[str, ...] = ("full", "aworm", "nominal", "smc_cbf_qp", "cbf_qp", "mr_nn")
MAIN_PLOT_VARIANTS: tuple[tuple[str, str, str], ...] = (
    ("aworm", "AWORM", "#d62728"),
    ("nominal", "NIC", "#1f77b4"),
    ("full", "Proposed (SHL-NN + NCBF-QP)", "#2ca02c"),
)

# IEEE Transactions double-column typography (7.16 in width, 8-9 pt labels)
plt.rcParams.update(
    {
        "mathtext.fontset": "stix",
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "axes.formatter.use_mathtext": True,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "lines.linewidth": 1.25,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _min_jerk_s(t: float, t0: float, t1: float) -> float:
    if t <= t0:
        return 0.0
    if t >= t1:
        return 1.0
    tau = (t - t0) / (t1 - t0)
    return float(10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5)


def _scenario_params(robot_name: str) -> dict[str, Any]:
    """Warmup hold + smooth minimum-jerk trajectory + body push + TCP wrench."""
    if robot_name == "kinova_gen3":
        return {
            "duration_s": 8.0,
            "warmup_s": 0.20,
            "traj_end_s": 2.20,
            "target_offset": np.array([0.15, -0.16, 0.10], dtype=np.float64),
            "body_window": (2.5, 4.0),
            "body_peak_force": np.array([15.0, -11.0, 8.0], dtype=np.float64),
            "tcp_window": (4.5, 6.5),
            "tcp_peak_force": np.array([-26.0, -24.0, 18.0], dtype=np.float64),
        }
    return {
        "duration_s": 8.0,
        "warmup_s": 0.20,
        "traj_end_s": 2.20,
        "target_offset": np.array([0.16, 0.18, -0.12], dtype=np.float64),
        "body_window": (2.5, 4.0),
        "body_peak_force": np.array([15.0, -11.0, 8.0], dtype=np.float64),
        "tcp_window": (4.5, 6.5),
        "tcp_peak_force": np.array([-26.0, -24.0, 18.0], dtype=np.float64),
    }


def _smooth_pulse_force(t: float, t0: float, t1: float, peak: np.ndarray) -> np.ndarray:
    if not (t0 <= t <= t1):
        return np.zeros(3, dtype=np.float64)
    mu = 0.5 * (t0 + t1)
    sigma = (t1 - t0) / 5.5
    env = math.exp(-0.5 * ((t - mu) / sigma) ** 2)
    s = math.sin(math.pi * (t - t0) / (t1 - t0))
    return peak * (env * s)


def _run_single_rollout(
    robot_name: str,
    variant: str,
    mismatch: float,
    *,
    seed: int = 0,
    mismatch_mode: str = "per_link_random",
    enable_legacy_dc: bool = False,
    duration_override_s: float | None = None,
    use_nominal_armature: bool = False,
    velocity_noise_std: float = 0.0,
    gamma_w_override: float | None = None,
    sustained_constraint: bool = False,
    decimation: int = 10,
) -> dict[str, Any]:
    """Execute one 1 kHz Newton rollout and return decimated traces + windowed metrics."""
    base_cfg = load_robot_config(robot_name)
    pf = replace(
        base_cfg.plant_fidelity,
        enabled=True,
        param_mismatch_scale=float(mismatch),
        param_mismatch_mode=mismatch_mode,
        param_mismatch_seed=int(seed),
        velocity_noise_std=float(velocity_noise_std),
    )
    ctrl_dict = dict(base_cfg.control)
    if gamma_w_override is not None:
        nn_d = dict(ctrl_dict.get("nn", {}))
        nn_d["gamma_w"] = [float(gamma_w_override)] * base_cfg.spec.ndof
        ctrl_dict["nn"] = nn_d
    cfg = replace(base_cfg, plant_fidelity=pf, control=ctrl_dict)

    sc = _scenario_params(robot_name)
    duration_s = float(duration_override_s or (6.5 if sustained_constraint else sc["duration_s"]))
    dt = 0.001
    n_steps = int(round(duration_s / dt))

    backend = NewtonBackend(cfg, device="cpu", substeps=2, realtime_pacing=False, verify_parity=False)
    backend.connect()
    dyn = PinocchioDynamicsModel(cfg.spec)
    nom_arm = (
        cfg.plant_fidelity.reflected_armature
        if use_nominal_armature
        else np.zeros(cfg.spec.ndof, dtype=np.float64)
    )
    ctrl = SafetyCriticalImpedanceController(
        cfg,
        dyn,
        variant=variant,
        enable_legacy_dc=enable_legacy_dc,
        alpha_c_legacy=35.0,
        compute_f_max=(variant == "full" and not enable_legacy_dc and not sustained_constraint),
        nominal_armature=nom_arm,
    )

    st0 = backend.prepare()
    ctrl.reset(st0.q, st0.dq)
    ee0 = dyn.compute(st0.q, st0.dq).ee_pos
    ctrl.set_target(ee0)
    seed_tau = ctrl.preview(st0, dt).tau_total
    backend.activate(seed_tau)

    t_warm = sc["warmup_s"]
    t_traj = sc["traj_end_s"]
    t0_body, t1_body = sc["body_window"]
    t0_tcp, t1_tcp = sc["tcp_window"]
    target_offset = sc["target_offset"]
    body_peak = sc["body_peak_force"]
    tcp_peak = sc["tcp_peak_force"]
    bar_omega_1 = float(cfg.control.get("observer", {}).get("bar_omega_1", 100.0))

    n_log = (n_steps + decimation - 1) // decimation
    t_arr = np.zeros(n_log, dtype=np.float64)
    h_min_arr = np.zeros(n_log, dtype=np.float64)
    wrench_norm_arr = np.zeros(n_log, dtype=np.float64)
    f_max_arr = np.zeros(n_log, dtype=np.float64)
    imp_err_arr = np.zeros(n_log, dtype=np.float64)
    r_norm_arr = np.zeros(n_log, dtype=np.float64)
    tau_norm_arr = np.zeros(n_log, dtype=np.float64)
    tau_clamped_norm_arr = np.zeros(n_log, dtype=np.float64)
    nn_norm_arr = np.zeros(n_log, dtype=np.float64)
    w_hat_arr = np.zeros(n_log, dtype=np.float64)
    f_hat_arr = np.zeros(n_log, dtype=np.float64)
    dc_max_arr = np.zeros(n_log, dtype=np.float64)
    slack_max_arr = np.zeros(n_log, dtype=np.float64)

    ctrl_times = np.zeros(n_steps, dtype=np.float64)
    qp_times = np.zeros(n_steps, dtype=np.float64)
    min_h_all = math.inf
    max_tau_ratio_all = 0.0
    max_clamped_tau_ratio = 0.0
    max_slack_all = 0.0
    max_dc_all = 0.0
    max_nn_all = 0.0
    max_w_hat_all = 0.0
    max_f_hat_all = 0.0
    max_do_dot = 0.0
    do_dot_exceed = 0
    prev_d_hat_o = np.zeros(cfg.spec.ndof, dtype=np.float64)
    prev_tau_cmd = seed_tau.copy()

    # Windowed accumulators
    win_sq = {"pre": [0.0, 0], "body": [0.0, 0], "tcp": [0.0, 0], "post": [0.0, 0], "overall": [0.0, 0]}
    post_release_tv = 0.0
    post_release_max_dtau = 0.0
    post_release_imp_sq = 0.0
    post_release_cnt = 0
    contact_max_nn = 0.0
    contact_max_w = 0.0
    contact_max_f = 0.0
    mfcq_violations = 0
    valid_steps = 0
    diverged = False

    # Full-rate d_hat_c trace for FFT if legacy_dc
    dc_full = np.zeros((n_steps, cfg.spec.ndof), dtype=np.float64) if enable_legacy_dc else None

    for k in range(n_steps):
        t_now = k * dt
        if sustained_constraint:
            # Hold 0.2s -> smooth push into J4 position barrier for 3.8s -> smooth release at t=4.0s
            off_j4 = np.array([-0.18, 0.0, -0.05], dtype=np.float64)
            f_j4 = np.array([-8.0, 0.0, 0.0], dtype=np.float64)
            if t_now < 0.20:
                ctrl.set_target(ee0)
                f_tcp = np.zeros(3)
                f_body = np.zeros(3)
            elif t_now < 4.00:
                s = _min_jerk_s(t_now, 0.20, 1.20)
                ctrl.set_target(ee0 + s * off_j4)
                f_tcp = s * f_j4
                f_body = np.zeros(3)
            else:
                s_rel = _min_jerk_s(t_now, 4.00, 5.20)
                s_f = _min_jerk_s(t_now, 4.00, 4.40)
                ctrl.set_target(ee0 + (1.0 - s_rel) * off_j4)
                f_tcp = (1.0 - s_f) * f_j4
                f_body = np.zeros(3)
        else:
            s_traj = _min_jerk_s(t_now, t_warm, t_traj)
            ctrl.set_target(ee0 + s_traj * target_offset)
            f_body = _smooth_pulse_force(t_now, t0_body, t1_body, body_peak)
            f_tcp = _smooth_pulse_force(t_now, t0_tcp, t1_tcp, tcp_peak)

        if float(np.linalg.norm(f_tcp)) > 1.0e-6:
            backend._pulse_active = True
            backend._pulse_target = "tcp"
            backend._pulse_force_vec = f_tcp
            backend._pulse_end_time_s = t_now + 2.0 * dt
        elif float(np.linalg.norm(f_body)) > 1.0e-6:
            backend._pulse_active = True
            backend._pulse_target = "body"
            backend._pulse_force_vec = f_body
            backend._pulse_end_time_s = t_now + 2.0 * dt
        else:
            backend._pulse_active = False

        st = backend.read_state()
        if not (np.all(np.isfinite(st.q)) and np.all(np.isfinite(st.dq))):
            diverged = True
            break

        # Compute F_max LP only on logged steps to keep sweep runtime fast
        if ctrl.compute_f_max:
            ctrl._compute_f_max_now = (k % decimation == 0)
        cmd = ctrl.step(st, dt)
        tau_clamped = np.clip(cmd.tau_total, -cfg.spec.tau_peak, cfg.spec.tau_peak)
        backend.send_torque(replace(cmd, tau_total=tau_clamped), st, dt)

        pos_imp, _, _, _ = dyn.tcp_kinematics_and_jdot(ctrl.q_imp, np.zeros(cfg.spec.ndof))
        imp_err = float(np.linalg.norm(pos_imp - cmd.diagnostics.ee_pos))
        tau_ratio = float(np.max(np.abs(cmd.tau_total) / cfg.spec.tau_lim))
        tau_clamped_ratio = float(np.max(np.abs(tau_clamped) / cfg.spec.tau_lim))
        dc_vec = ctrl.last_d_hat_c
        dc_max = float(np.max(np.abs(dc_vec)))
        if dc_full is not None:
            dc_full[k] = dc_vec

        if k > 0 and t_now >= t_warm:
            do_dot = float(np.max(np.abs(cmd.diagnostics.d_hat_o - prev_d_hat_o)) / dt)
            max_do_dot = max(max_do_dot, do_dot)
            if do_dot > bar_omega_1:
                do_dot_exceed += 1
        prev_d_hat_o = cmd.diagnostics.d_hat_o.copy()

        dtau_step = np.abs(cmd.tau_total - prev_tau_cmd)
        prev_tau_cmd = cmd.tau_total.copy()

        if cmd.diagnostics.qp_status == "mfcq_violated":
            mfcq_violations += 1

        ctrl_times[k] = cmd.diagnostics.ctrl_time_us
        qp_times[k] = cmd.diagnostics.qp_time_us
        min_h_all = min(min_h_all, cmd.diagnostics.min_h)
        max_tau_ratio_all = max(max_tau_ratio_all, tau_ratio)
        max_clamped_tau_ratio = max(max_clamped_tau_ratio, tau_clamped_ratio)
        max_slack_all = max(max_slack_all, cmd.diagnostics.max_torque_slack)
        max_dc_all = max(max_dc_all, dc_max)
        f_hat_max = float(np.max(np.abs(cmd.diagnostics.f_hat)))
        max_nn_all = max(max_nn_all, cmd.diagnostics.nn_weight_norm)
        max_w_hat_all = max(max_w_hat_all, cmd.diagnostics.max_w_hat)
        max_f_hat_all = max(max_f_hat_all, f_hat_max)

        if sustained_constraint:
            if 0.80 <= t_now <= 4.00:
                contact_max_nn = max(contact_max_nn, cmd.diagnostics.nn_weight_norm)
                contact_max_w = max(contact_max_w, cmd.diagnostics.max_w_hat)
                contact_max_f = max(contact_max_f, f_hat_max)
            elif t_now > 4.00:
                post_release_tv += float(np.sum(dtau_step))
                post_release_max_dtau = max(post_release_max_dtau, float(np.max(dtau_step) / dt))
                post_release_imp_sq += imp_err * imp_err
                post_release_cnt += 1
        else:
            if t_now >= t_warm:
                win_sq["overall"][0] += imp_err * imp_err
                win_sq["overall"][1] += 1
                if t_now < t0_body:
                    win_sq["pre"][0] += imp_err * imp_err
                    win_sq["pre"][1] += 1
                elif t_now <= t1_body:
                    win_sq["body"][0] += imp_err * imp_err
                    win_sq["body"][1] += 1
                elif t0_tcp <= t_now <= t1_tcp:
                    win_sq["tcp"][0] += imp_err * imp_err
                    win_sq["tcp"][1] += 1
                elif t_now > t1_tcp:
                    win_sq["post"][0] += imp_err * imp_err
                    win_sq["post"][1] += 1

        valid_steps += 1
        if k % decimation == 0:
            idx = k // decimation
            t_arr[idx] = t_now
            h_min_arr[idx] = cmd.diagnostics.min_h
            wrench_norm_arr[idx] = float(np.linalg.norm(f_tcp))
            f_max_arr[idx] = max(0.0, ctrl.last_f_max)
            imp_err_arr[idx] = imp_err
            r_norm_arr[idx] = cmd.diagnostics.max_abs_r
            tau_norm_arr[idx] = tau_ratio
            tau_clamped_norm_arr[idx] = tau_clamped_ratio
            nn_norm_arr[idx] = cmd.diagnostics.nn_weight_norm
            w_hat_arr[idx] = cmd.diagnostics.max_w_hat
            f_hat_arr[idx] = f_hat_max
            dc_max_arr[idx] = dc_max
            slack_max_arr[idx] = cmd.diagnostics.max_torque_slack

    n_logged = max(1, (valid_steps + decimation - 1) // decimation)
    valid_ct = ctrl_times[: max(1, valid_steps)]
    valid_qt = qp_times[: max(1, valid_steps)]

    def _rms_mm(pair: list[Any]) -> float:
        return round(math.sqrt(pair[0] / max(1, pair[1])) * 1000.0, 3)

    sim_dc_fft_hz = None
    sim_dc_growth = None
    if dc_full is not None and valid_steps > 500:
        sig_mat = dc_full[:valid_steps]
        dom_j = int(np.argmax(np.max(np.abs(sig_mat), axis=0)))
        sig = sig_mat[:, dom_j]
        win = np.hanning(len(sig))
        freqs = np.fft.rfftfreq(len(sig), d=dt)
        mag = np.abs(np.fft.rfft(sig * win))
        m = (freqs >= 0.2) & (freqs <= 5.0)
        sim_dc_fft_hz = round(float(freqs[m][np.argmax(mag[m])]), 3)
        bins = np.linspace(0.5, valid_steps * dt - 0.1, 10)
        et, ev = [], []
        ts_full = np.arange(valid_steps) * dt
        for a, b in zip(bins[:-1], bins[1:]):
            bm = (ts_full >= a) & (ts_full <= b)
            if np.any(bm):
                v = float(np.max(np.abs(sig[bm])))
                if v > 1.0:
                    et.append(0.5 * (a + b))
                    ev.append(math.log(v))
        if len(et) >= 3:
            sim_dc_growth = round(float(np.polyfit(et, ev, 1)[0]), 3)

    n_after_warm = max(1, valid_steps - int(round(t_warm / dt)))
    return {
        "robot": robot_name,
        "variant": variant,
        "mismatch": mismatch,
        "seed": seed,
        "t": t_arr[:n_logged],
        "h_min": h_min_arr[:n_logged],
        "wrench_norm": wrench_norm_arr[:n_logged],
        "f_max": f_max_arr[:n_logged],
        "imp_err": imp_err_arr[:n_logged],
        "r_norm": r_norm_arr[:n_logged],
        "tau_norm": tau_norm_arr[:n_logged],
        "tau_clamped_norm": tau_clamped_norm_arr[:n_logged],
        "nn_norm": nn_norm_arr[:n_logged],
        "w_hat": w_hat_arr[:n_logged],
        "f_hat": f_hat_arr[:n_logged],
        "dc_max": dc_max_arr[:n_logged],
        "slack_max": slack_max_arr[:n_logged],
        "summary": {
            "min_h": round(float(min_h_all), 4),
            "max_tau_ratio": round(float(max_tau_ratio_all), 4),
            "max_clamped_tau_ratio": round(float(max_clamped_tau_ratio), 4),
            "max_slack_nm": round(float(max_slack_all), 5),
            "rms_overall_mm": _rms_mm(win_sq["overall"]),
            "rms_pre_mm": _rms_mm(win_sq["pre"]),
            "rms_body_mm": _rms_mm(win_sq["body"]),
            "rms_tcp_mm": _rms_mm(win_sq["tcp"]),
            "rms_post_mm": _rms_mm(win_sq["post"]),
            "max_nn_norm": round(float(max_nn_all), 3),
            "max_w_hat": round(float(max_w_hat_all), 3),
            "max_f_hat": round(float(max_f_hat_all), 3),
            "max_dc": round(float(max_dc_all), 2),
            "max_do_dot": round(float(max_do_dot), 1),
            "do_dot_exceed_pct": round(100.0 * do_dot_exceed / n_after_warm, 3),
            "mfcq_violations": int(mfcq_violations),
            "mean_ctrl_us": round(float(np.mean(valid_ct)), 1),
            "p99_ctrl_us": round(float(np.percentile(valid_ct, 99)), 1),
            "p999_ctrl_us": round(float(np.percentile(valid_ct, 99.9)), 1),
            "max_ctrl_us": round(float(np.max(valid_ct)), 1),
            "mean_qp_us": round(float(np.mean(valid_qt)), 1),
            "diverged": diverged,
            "sim_dc_fft_hz": sim_dc_fft_hz,
            "sim_dc_growth_s": sim_dc_growth,
            "contact_max_nn": round(float(contact_max_nn), 3),
            "contact_max_w": round(float(contact_max_w), 3),
            "contact_max_f": round(float(contact_max_f), 3),
            "post_release_tv_nm": round(float(post_release_tv), 2),
            "post_release_max_dtau": round(float(post_release_max_dtau), 1),
            "post_release_rms_mm": round(
                math.sqrt(post_release_imp_sq / max(1, post_release_cnt)) * 1000.0, 3
            ),
        },
    }


def _plot_uncertainty_sweep(robot_name: str, npz_data: dict[str, np.ndarray], out_base: Path) -> None:
    sc = _scenario_params(robot_name)
    t0_body, t1_body = sc["body_window"]
    t0_tcp, t1_tcp = sc["tcp_window"]
    title_robot = "Kinova Gen3 (7-DoF)" if robot_name == "kinova_gen3" else "Franka Emika Panda (7-DoF)"

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.45), sharex=True)
    (ax_h, ax_f), (ax_imp, ax_tau) = axes

    def stack(variant: str, col: str) -> tuple[np.ndarray, np.ndarray]:
        t = npz_data[f"{variant}_u000__t"]
        rows = [npz_data[f"{variant}_u{int(round(u * 100)):03d}__{col}"] for u in MISMATCH_LEVELS]
        min_len = min(r.shape[0] for r in rows)
        return t[:min_len], np.vstack([r[:min_len] for r in rows])

    # (a) Minimum NCBF value (median + min-max envelope across two-sided per-link perturbations)
    ylo, yhi = 1e9, -1e9
    plot_specs = [
        ("nominal", "NIC", "#1f77b4", "-."),
        ("cbf_qp", "CBF-QP", "#ff7f0e", "--"),
        ("smc_cbf_qp", "NN-SMC-QP", "#9467bd", (0, (3, 1, 1, 1))),
        ("mr_nn", "MR-NN", "#8c564b", (0, (1, 1))),
        ("aworm", "AWORM", "#d62728", ":"),
        ("full", "Proposed", "#2ca02c", "-"),
    ]
    for vname, label, color, ls in plot_specs:
        t, tr = stack(vname, "h_min")
        ylo = min(ylo, float(tr.min()))
        yhi = max(yhi, float(tr.max()))
        ax_h.fill_between(t, tr.min(0), tr.max(0), color=color, alpha=0.14, linewidth=0)
        ax_h.plot(t, np.median(tr, axis=0), color=color, ls=ls, label=label)
    ax_h.axhspan(-1e6, 0.0, facecolor=(1.0, 0.87, 0.87), zorder=0)
    ax_h.axhline(0.0, color="k", ls="--", lw=0.75)
    pad = 0.08 * max(0.2, yhi - ylo)
    ax_h.set_ylim(min(-0.18, ylo - pad), yhi + pad)
    ax_h.set_ylabel(r"$\min_i h_i$")
    ax_h.set_title(f"(a) Minimum NCBF Value -- {title_robot}")

    # (b) External TCP wrench vs exact directional admissible force margin F_max (LP)
    t, tr_w = stack("full", "wrench_norm")
    ax_f.plot(t, tr_w[0], color="k", lw=1.35, label=r"$\|\mathbf{F}_h\|$")
    t, tr_fm = stack("full", "f_max")
    ax_f.fill_between(t, tr_fm.min(0), tr_fm.max(0), color="#2ca02c", alpha=0.22, linewidth=0)
    ax_f.plot(t, np.median(tr_fm, axis=0), color="#2ca02c", label=r"$F_{\mathrm{cert}} / F_{\max}(\mathbf{d}_F)$ (LP)")
    ax_f.set_ylabel(r"Force [N]")
    ax_f.set_title(r"(b) Interaction Force vs. Admissible Margin (LP)")
    ax_f.legend(loc="upper left", framealpha=0.92, fontsize=6.8)

    # (c) Impedance position tracking error ||p_imp - p|| [mm]
    for vname, label, color, ls in plot_specs:
        t, tr = stack(vname, "imp_err")
        tr_mm = tr * 1000.0
        ax_imp.fill_between(t, tr_mm.min(0), tr_mm.max(0), color=color, alpha=0.14, linewidth=0)
        ax_imp.plot(t, np.median(tr_mm, axis=0), color=color, ls=ls, label=label)
    ax_imp.set_ylabel(r"$\|\mathbf{p}_{\mathrm{imp}} - \mathbf{p}\|$ [mm]")
    ax_imp.set_xlabel(r"$t$ [s]")
    ax_imp.set_title("(c) Impedance Position Tracking Error")

    # (d) Normalized commanded joint torque max_i |tau_i| / tau_lim,i
    ymax_tau = 1.15
    for vname, label, color, ls in plot_specs:
        t, tr = stack(vname, "tau_norm")
        ymax_tau = max(ymax_tau, float(tr.max()))
        ax_tau.fill_between(t, tr.min(0), tr.max(0), color=color, alpha=0.14, linewidth=0)
        ax_tau.plot(t, np.median(tr, axis=0), color=color, ls=ls, label=label)
    ax_tau.axhspan(1.0, 1e6, facecolor=(1.0, 0.87, 0.87), zorder=0)
    ax_tau.axhline(1.0, color="k", ls="--", lw=0.75)
    ax_tau.set_ylim(0.0, min(2.6, ymax_tau * 1.08))
    ax_tau.set_ylabel(r"$\max_i |\tau_i| / \tau_{\lim,i}$")
    ax_tau.set_xlabel(r"$t$ [s]")
    ax_tau.set_title("(d) Normalised Commanded Joint Torque")

    for ax in axes.flat:
        ax.axvspan(t0_body, t1_body, color="#ffe8c2", alpha=0.35, zorder=0)
        ax.axvspan(t0_tcp, t1_tcp, color="0.86", alpha=0.45, zorder=0)
        ax.set_xlim(0.0, sc["duration_s"])
        ax.grid(True, alpha=0.3)

    handles, labels = ax_h.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=6,
        frameon=True,
        framealpha=0.95,
        fontsize=7.2,
        handlelength=1.8,
        columnspacing=1.1,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), pad=0.6, h_pad=0.7, w_pad=0.7)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_dc_comparison(res_legacy: dict[str, Any], res_full: dict[str, Any], out_base: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.35), sharex=True)
    (ax_dc, ax_tau), (ax_h, ax_imp) = axes
    t_l, t_f = res_legacy["t"], res_full["t"]

    ax_dc.plot(t_l, res_legacy["dc_max"], color="#d62728", label=r"Legacy $\hat{\mathbf{d}}_c$ ($\alpha_c=35$)")
    ax_dc.plot(t_f, res_full["dc_max"], color="#2ca02c", label=r"Proposed ($\hat{\mathbf{d}}_c \equiv \mathbf{0}$)")
    ax_dc.set_yscale("symlog", linthresh=10.0)
    ax_dc.set_ylabel(r"$\max_i |\hat{d}_{c,i}|$ [rad/s$^2$]")
    ax_dc.set_title(r"(a) Compensation DOB Divergence (Log Scale)")
    ax_dc.legend(loc="upper left", framealpha=0.92)

    ax_tau.axhspan(1.0, 1e6, facecolor=(1.0, 0.87, 0.87), zorder=0)
    ax_tau.axhline(1.0, color="k", ls="--", lw=0.75)
    ax_tau.plot(t_l, res_legacy["tau_norm"], color="#d62728", label=r"Legacy $\hat{\mathbf{d}}_c$ (cmd)")
    ax_tau.plot(t_l, res_legacy["tau_clamped_norm"], color="#ff7f0e", ls="--", label=r"Legacy $\hat{\mathbf{d}}_c$ (clamped)")
    ax_tau.plot(t_f, res_full["tau_norm"], color="#2ca02c", label="Proposed")
    ax_tau.set_ylim(0.0, 6.0)
    ax_tau.set_ylabel(r"$\max_i |\tau_i| / \tau_{\lim,i}$")
    ax_tau.set_title("(b) Commanded vs. Clamped Joint Torque")
    ax_tau.legend(loc="upper left", framealpha=0.92)

    ax_h.axhspan(-1e6, 0.0, facecolor=(1.0, 0.87, 0.87), zorder=0)
    ax_h.axhline(0.0, color="k", ls="--", lw=0.75)
    ax_h.plot(t_l, res_legacy["h_min"], color="#d62728", label=r"Legacy $\hat{\mathbf{d}}_c$")
    ax_h.plot(t_f, res_full["h_min"], color="#2ca02c", label="Proposed")
    ax_h.set_ylim(max(-120.0, float(np.min(res_legacy["h_min"])) - 5.0), 1.15)
    ax_h.set_ylabel(r"$\min_i h_i$")
    ax_h.set_xlabel(r"$t$ [s]")
    ax_h.set_title("(c) Safety Barrier Invariance")
    ax_h.legend(loc="lower left", framealpha=0.92)

    ax_imp.plot(t_l, res_legacy["imp_err"] * 1000.0, color="#d62728", label=r"Legacy $\hat{\mathbf{d}}_c$")
    ax_imp.plot(t_f, res_full["imp_err"] * 1000.0, color="#2ca02c", label="Proposed")
    ax_imp.set_ylabel(r"$\|\mathbf{p}_{\mathrm{imp}} - \mathbf{p}\|$ [mm]")
    ax_imp.set_xlabel(r"$t$ [s]")
    ax_imp.set_title("(d) Impedance Position Tracking Error")
    ax_imp.legend(loc="upper left", framealpha=0.92)

    for ax in axes.flat:
        ax.set_xlim(0.0, max(float(t_l[-1]), float(t_f[-1])))
        ax.grid(True, alpha=0.3)

    fig.tight_layout(pad=0.6, h_pad=0.7, w_pad=0.7)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_aworm_windup(
    full_runs: dict[float, list[dict[str, Any]]],
    aworm_runs: dict[float, list[dict[str, Any]]],
    out_base: Path,
) -> None:
    """IEEE 7.16-in 2x2 plot showing sustained-constraint AWORM windup vs reference-model decoupling."""
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.35), sharex=True)
    (ax_w, ax_f), (ax_imp, ax_r) = axes

    # Plot gamma_W = 20 and 100 (and 4) clearly; show median + min-max over paired seeds for gamma_W=20 & 100
    styles = [
        (aworm_runs[20.0], r"AWORM ($\gamma_W=20$)", "#ff7f0e", "--"),
        (aworm_runs[100.0], r"AWORM ($\gamma_W=100$)", "#d62728", "-"),
        (full_runs[20.0], r"Proposed ($\gamma_W=20$)", "#1f77b4", "--"),
        (full_runs[100.0], r"Proposed ($\gamma_W=100$)", "#2ca02c", "-"),
    ]
    for runs, label, color, ls in styles:
        t = runs[0]["t"]
        nn_m = np.vstack([r["nn_norm"] for r in runs])
        fh_m = np.vstack([r["f_hat"] for r in runs])
        imp_m = np.vstack([r["imp_err"] * 1000.0 for r in runs])
        r_m = np.vstack([r["r_norm"] for r in runs])

        ax_w.fill_between(t, nn_m.min(0), nn_m.max(0), color=color, alpha=0.16, linewidth=0)
        ax_w.plot(t, np.median(nn_m, axis=0), color=color, ls=ls, label=label)

        ax_f.fill_between(t, fh_m.min(0), fh_m.max(0), color=color, alpha=0.16, linewidth=0)
        ax_f.plot(t, np.median(fh_m, axis=0), color=color, ls=ls, label=label)

        ax_imp.fill_between(t, imp_m.min(0), imp_m.max(0), color=color, alpha=0.16, linewidth=0)
        ax_imp.plot(t, np.median(imp_m, axis=0), color=color, ls=ls, label=label)

        ax_r.fill_between(t, r_m.min(0), r_m.max(0), color=color, alpha=0.16, linewidth=0)
        ax_r.plot(t, np.median(r_m, axis=0), color=color, ls=ls, label=label)

    ax_w.set_ylabel(r"$\|\mathbf{W}\|_F$")
    ax_w.set_title("(a) SHL-NN Weight Windup Under Sustained Constraint")
    ax_w.legend(loc="upper left", framealpha=0.92, fontsize=6.8)

    ax_f.set_ylabel(r"$\max_j |\hat{f}_j|$ [rad/s$^2$]")
    ax_f.set_title("(b) Learned Compensation Magnitude")
    ax_f.legend(loc="upper left", framealpha=0.92, fontsize=6.8)

    ax_imp.set_ylabel(r"$\|\mathbf{p}_{\mathrm{imp}} - \mathbf{p}\|$ [mm]")
    ax_imp.set_xlabel(r"$t$ [s]")
    ax_imp.set_title("(c) Tracking Error (Release at $t=4.0$ s)")
    ax_imp.legend(loc="upper right", framealpha=0.92, fontsize=6.8)

    ax_r.set_ylabel(r"$\max_i |r_{\mathrm{learn},i}|$ [rad/s]")
    ax_r.set_xlabel(r"$t$ [s]")
    ax_r.set_title("(d) Adaptation Error Signal ($r$ vs. $r_{\\mathrm{imp}}$)")
    ax_r.legend(loc="upper right", framealpha=0.92, fontsize=6.8)

    for ax in axes.flat:
        ax.axvspan(0.8, 4.0, color="0.87", alpha=0.45, zorder=0)
        ax.axvline(4.0, color="k", ls=":", lw=0.8)
        ax.set_xlim(0.0, 6.5)
        ax.grid(True, alpha=0.3)

    fig.tight_layout(pad=0.6, h_pad=0.7, w_pad=0.7)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_all_journal_sweeps(results_dir: Path | None = None, max_workers: int = 12) -> dict[str, Any]:
    out_dir = results_dir or (PLATFORM_ROOT / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    summary: dict[str, Any] = {
        "protocol": "warmup_0.2s_minjerk_2.0s_twosided_per_link_random",
        "mismatch_levels": list(MISMATCH_LEVELS),
        "variants": list(SWEEP_VARIANTS),
        "robots": {},
    }

    # 1. Main 15-level two-sided per-link random parametric sweeps for Kinova Gen3 & Franka Panda
    for r_idx, robot_name in enumerate(("kinova_gen3", "franka_panda")):
        jobs = [
            (robot_name, v, u, 1000 * r_idx + 17 * i + 1)
            for v in SWEEP_VARIANTS
            for i, u in enumerate(MISMATCH_LEVELS)
        ]
        npz_dict: dict[str, np.ndarray] = {"mismatch_levels": np.asarray(MISMATCH_LEVELS)}
        per_variant: dict[str, list[dict[str, Any]]] = {v: [] for v in SWEEP_VARIANTS}

        with ProcessPoolExecutor(
        max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
            futs = {
                pool.submit(_run_single_rollout, r, v, u, seed=sd, mismatch_mode="per_link_random"): (v, u)
                for (r, v, u, sd) in jobs
            }
            for fut in as_completed(futs):
                v, u = futs[fut]
                res = fut.result()
                tag = f"{v}_u{int(round(u * 100)):03d}"
                for col in ("t", "h_min", "wrench_norm", "f_max", "imp_err", "r_norm", "tau_norm", "nn_norm", "slack_max"):
                    npz_dict[f"{tag}__{col}"] = res[col]
                per_variant[v].append({"mismatch": u, **res["summary"]})

        short = "kinova" if robot_name == "kinova_gen3" else "panda"
        np.savez_compressed(out_dir / f"sweep_{short}.npz", **npz_dict)
        _plot_uncertainty_sweep(robot_name, npz_dict, out_dir / f"uncertainty_sweep_{short}")

        robot_summary: dict[str, Any] = {}
        for v in SWEEP_VARIANTS:
            rows = sorted(per_variant[v], key=lambda x: x["mismatch"])
            robot_summary[v] = {
                "worst_min_h": round(min(r["min_h"] for r in rows), 4),
                "max_tau_ratio": round(max(r["max_tau_ratio"] for r in rows), 4),
                "max_slack_nm": round(max(r["max_slack_nm"] for r in rows), 5),
                "mean_rms_overall_mm": round(float(np.mean([r["rms_overall_mm"] for r in rows])), 3),
                "mean_rms_pre_mm": round(float(np.mean([r["rms_pre_mm"] for r in rows])), 3),
                "mean_rms_body_mm": round(float(np.mean([r["rms_body_mm"] for r in rows])), 3),
                "mean_rms_tcp_mm": round(float(np.mean([r["rms_tcp_mm"] for r in rows])), 3),
                "mean_rms_post_mm": round(float(np.mean([r["rms_post_mm"] for r in rows])), 3),
                "max_do_dot": round(max(r["max_do_dot"] for r in rows), 1),
                "mean_do_dot_exceed_pct": round(float(np.mean([r["do_dot_exceed_pct"] for r in rows])), 3),
                "mfcq_violations": sum(r["mfcq_violations"] for r in rows),
                "mean_ctrl_us": round(float(np.mean([r["mean_ctrl_us"] for r in rows])), 1),
                "p99_ctrl_us": round(max(r["p99_ctrl_us"] for r in rows), 1),
                "p999_ctrl_us": round(max(r["p999_ctrl_us"] for r in rows), 1),
                "max_ctrl_us": round(max(r["max_ctrl_us"] for r in rows), 1),
                "mean_qp_us": round(float(np.mean([r["mean_qp_us"] for r in rows])), 1),
                "any_diverged": any(r["diverged"] for r in rows),
            }
        summary["robots"][robot_name] = robot_summary
        print(f"[sweep] {robot_name} complete -> sweep_{short}.npz & uncertainty_sweep_{short}.{{png,pdf}}")

    # 2. Identical-trajectory Legacy d_c vs Proposed comparison under Kinova native reflected rotor inertia
    res_dc_legacy = _run_single_rollout(
        "kinova_gen3", "full", 0.0, seed=1, enable_legacy_dc=True, duration_override_s=4.0
    )
    res_dc_full = _run_single_rollout(
        "kinova_gen3", "full", 0.0, seed=1, enable_legacy_dc=False, duration_override_s=4.0
    )
    np.savez_compressed(
        out_dir / "dc_comparison.npz",
        legacy_t=res_dc_legacy["t"],
        legacy_dc_max=res_dc_legacy["dc_max"],
        legacy_tau_norm=res_dc_legacy["tau_norm"],
        legacy_tau_clamped_norm=res_dc_legacy["tau_clamped_norm"],
        legacy_h_min=res_dc_legacy["h_min"],
        legacy_imp_err=res_dc_legacy["imp_err"],
        full_t=res_dc_full["t"],
        full_dc_max=res_dc_full["dc_max"],
        full_tau_norm=res_dc_full["tau_norm"],
        full_h_min=res_dc_full["h_min"],
        full_imp_err=res_dc_full["imp_err"],
    )
    _plot_dc_comparison(res_dc_legacy, res_dc_full, out_dir / "dc_instability_comparison")
    summary["dc_comparison"] = {
        "legacy_dc": res_dc_legacy["summary"],
        "proposed_full": res_dc_full["summary"],
    }
    print("[sweep] d_c identical-trajectory comparison complete")

    # 3. Sustained-constraint AWORM windup & post-release bursting study (gamma_W in {4, 20, 100}, 5 paired seeds)
    gammas = (4.0, 20.0, 100.0)
    seeds = (11, 22, 33, 44, 55)
    full_w: dict[float, list[dict[str, Any]]] = {g: [] for g in gammas}
    aworm_w: dict[float, list[dict[str, Any]]] = {g: [] for g in gammas}
    with ProcessPoolExecutor(
        max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futs = {}
        for g in gammas:
            for sd in seeds:
                futs[
                    pool.submit(
                        _run_single_rollout,
                        "kinova_gen3",
                        "full",
                        0.40,
                        seed=sd,
                        gamma_w_override=g,
                        sustained_constraint=True,
                    )
                ] = ("full", g)
                futs[
                    pool.submit(
                        _run_single_rollout,
                        "kinova_gen3",
                        "aworm",
                        0.40,
                        seed=sd,
                        gamma_w_override=g,
                        sustained_constraint=True,
                    )
                ] = ("aworm", g)
        for fut in as_completed(futs):
            v, g = futs[fut]
            (full_w if v == "full" else aworm_w)[g].append(fut.result())

    _plot_aworm_windup(full_w, aworm_w, out_dir / "aworm_windup_comparison")
    aworm_summary: dict[str, Any] = {}
    for g in gammas:
        aworm_summary[f"gamma_{int(g)}"] = {
            "full": {
                "mean_contact_max_nn": round(float(np.mean([r["summary"]["contact_max_nn"] for r in full_w[g]])), 2),
                "mean_contact_max_f": round(float(np.mean([r["summary"]["contact_max_f"] for r in full_w[g]])), 2),
                "mean_post_release_tv_nm": round(float(np.mean([r["summary"]["post_release_tv_nm"] for r in full_w[g]])), 1),
                "mean_post_release_max_dtau": round(float(np.mean([r["summary"]["post_release_max_dtau"] for r in full_w[g]])), 1),
                "mean_post_release_rms_mm": round(float(np.mean([r["summary"]["post_release_rms_mm"] for r in full_w[g]])), 2),
                "worst_min_h": round(min(r["summary"]["min_h"] for r in full_w[g]), 4),
            },
            "aworm": {
                "mean_contact_max_nn": round(float(np.mean([r["summary"]["contact_max_nn"] for r in aworm_w[g]])), 2),
                "mean_contact_max_f": round(float(np.mean([r["summary"]["contact_max_f"] for r in aworm_w[g]])), 2),
                "mean_post_release_tv_nm": round(float(np.mean([r["summary"]["post_release_tv_nm"] for r in aworm_w[g]])), 1),
                "mean_post_release_max_dtau": round(float(np.mean([r["summary"]["post_release_max_dtau"] for r in aworm_w[g]])), 1),
                "mean_post_release_rms_mm": round(float(np.mean([r["summary"]["post_release_rms_mm"] for r in aworm_w[g]])), 2),
                "worst_min_h": round(min(r["summary"]["min_h"] for r in aworm_w[g]), 4),
            },
        }
    summary["aworm_windup_study"] = aworm_summary
    print("[sweep] AWORM windup study complete -> aworm_windup_comparison.{png,pdf}")

    # 4. Armature-in-M_hat & encoder velocity-noise robustness ablations (Kinova Gen3, Delta_p = 0.50)
    ablations: dict[str, Any] = {}
    for label, use_arm, v_noise in (
        ("baseline_no_armature_clean", False, 0.0),
        ("with_nominal_armature_clean", True, 0.0),
        ("vel_noise_0p005", False, 0.005),
        ("vel_noise_0p020", False, 0.020),
    ):
        res_ab = _run_single_rollout(
            "kinova_gen3",
            "full",
            0.50,
            seed=42,
            use_nominal_armature=use_arm,
            velocity_noise_std=v_noise,
        )
        ablations[label] = res_ab["summary"]
    summary["robustness_ablations"] = ablations
    summary["total_wall_s"] = round(time.perf_counter() - t_all, 2)

    (out_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[sweep] ALL DONE in {summary['total_wall_s']}s -> {out_dir / 'sweep_summary.json'}")
    return summary


if __name__ == "__main__":
    run_all_journal_sweeps()
