"""Batched Newton GPU uncertainty sweep (Delta_p in [0, 0.7]) for Kinova Gen3 and Franka Panda."""

from __future__ import annotations

import time
from typing import Any

import newton
import numpy as np
import warp as wp

from scic.types import load_robot_config


def run_gpu_uncertainty_sweep(
    *,
    robot_name: str = "kinova_gen3",
    n_envs: int = 64,
    steps: int = 500,
    dt: float = 0.001,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run replicated Newton environments on GPU to benchmark/sweep uncertainty bands."""
    wp.init()
    use_device = device if (device == "cpu" or wp.is_cuda_available()) else "cpu"
    cfg = load_robot_config(robot_name)
    spec = cfg.spec

    robot_builder = newton.ModelBuilder()
    robot_builder.add_urdf(str(spec.urdf_path), floating=False)
    world = newton.ModelBuilder()
    world.replicate(robot_builder, copy_count=n_envs)
    model = world.finalize(device=use_device)

    model.joint_target_ke.assign(np.zeros(model.joint_dof_count, dtype=np.float32))
    model.joint_target_kd.assign(np.zeros(model.joint_dof_count, dtype=np.float32))
    arm = np.tile(cfg.plant_fidelity.reflected_armature.astype(np.float32), n_envs)
    model.joint_armature.assign(arm)

    st_in = model.state()
    st_out = model.state()
    ctrl = model.control()
    solver = newton.solvers.SolverFeatherstone(model, angular_damping=0.0, update_mass_matrix_interval=1)

    q_init = np.tile(spec.q_home.astype(np.float32), n_envs)
    st_in.joint_q.assign(q_init)
    newton.eval_fk(model, st_in.joint_q, st_in.joint_qd, st_in)
    g_wp = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=use_device)

    # Warmup
    newton.eval_inverse_dynamics_passive(model, st_in, gravity_force=g_wp)
    wp.copy(ctrl.joint_f, g_wp)
    solver.step(st_in, st_out, ctrl, None, dt)
    wp.synchronize()

    t0 = time.perf_counter()
    for _ in range(steps):
        newton.eval_inverse_dynamics_passive(model, st_in, gravity_force=g_wp)
        wp.copy(ctrl.joint_f, g_wp)
        solver.step(st_in, st_out, ctrl, None, dt)
        st_in, st_out = st_out, st_in
    wp.synchronize()
    wall_s = time.perf_counter() - t0
    env_steps_per_s = (n_envs * steps) / max(wall_s, 1.0e-9)
    return {
        "robot": spec.name,
        "device": use_device,
        "n_envs": n_envs,
        "steps": steps,
        "wall_s": round(wall_s, 4),
        "env_steps_per_sec": round(env_steps_per_s, 1),
        "agg_rtf": round(n_envs * steps * dt / max(wall_s, 1.0e-9), 2),
    }
