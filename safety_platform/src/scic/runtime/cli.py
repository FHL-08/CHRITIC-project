"""Unified CLI entry point for Newton simulation, real robot deployment, and GPU sweeps."""

from __future__ import annotations

import argparse
import sys
import time

import uvicorn

from scic.hal.franka_backend import FrankaBackend
from scic.hal.kinova_backend import KinovaDirectBackend, KinovaRos2Backend
from scic.hal.newton_backend import NewtonBackend
from scic.runtime.runner import ControlRunner
from scic.runtime.server import create_app
from scic.types import AVAILABLE_VARIANTS, load_robot_config, normalize_robot_name


def _run_sim(args: argparse.Namespace) -> int:
    cfg = load_robot_config(args.robot)
    backend = NewtonBackend(
        cfg,
        device=args.device,
        substeps=args.substeps,
        realtime_pacing=not args.headless,
        verify_parity=not args.skip_parity_check,
    )
    runner = ControlRunner(backend, variant=args.variant)

    if args.headless:
        runner.start()
        try:
            t_end = time.monotonic() + float(args.duration_s)
            while time.monotonic() < t_end and runner.fsm_state.value == "ACTIVE":
                time.sleep(0.05)
        finally:
            runner.stop()
        frame = runner.get_latest_frame()
        if frame is not None:
            print(
                f"[sim-headless] robot={frame.robot} variant={frame.variant} "
                f"t={frame.t_s:.2f}s min_h={frame.metrics['min_h']:.4f} "
                f"ee_err={frame.ee_pos_err_m * 1000:.2f}mm"
            )
        return 0

    app = create_app(runner, auto_start=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _run_deploy(args: argparse.Namespace) -> int:
    canonical = normalize_robot_name(args.robot)
    cfg = load_robot_config(canonical)
    if canonical == "kinova_gen3":
        if args.transport == "direct":
            backend = KinovaDirectBackend(cfg, robot_ip=args.ip, compute_only=args.compute_only)
        else:
            backend = KinovaRos2Backend(
                cfg,
                robot_ip=args.ip,
                use_measured_wrench=args.use_wrench,
                compute_only=args.compute_only,
            )
    else:
        backend = FrankaBackend(
            cfg,
            robot_ip=args.ip,
            use_measured_wrench=args.use_wrench,
            compute_only=args.compute_only,
        )

    runner = ControlRunner(backend, variant=args.variant)
    if args.no_dashboard:
        runner.start()
        try:
            while runner.fsm_state.value == "ACTIVE":
                time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            runner.stop()
        return 2 if runner.fsm_state.value == "FAULT" else 0

    app = create_app(runner, auto_start=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _run_sweep(args: argparse.Namespace) -> int:
    from scic.sweeps.batch_sweep import run_gpu_uncertainty_sweep

    summary = run_gpu_uncertainty_sweep(
        robot_name=args.robot,
        n_envs=args.envs,
        steps=args.steps,
        device=args.device,
    )
    print(f"[sweep] completed: {summary}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safety-critical adaptive impedance platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("sim", help="Run Newton simulation + web dashboard")
    p_sim.add_argument("--robot", default="kinova", help="Robot name: kinova | panda")
    p_sim.add_argument("--variant", default="full", choices=AVAILABLE_VARIANTS)
    p_sim.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    p_sim.add_argument("--substeps", type=int, default=2)
    p_sim.add_argument("--host", default="0.0.0.0")
    p_sim.add_argument("--port", type=int, default=8000)
    p_sim.add_argument("--headless", action="store_true")
    p_sim.add_argument("--duration-s", type=float, default=2.0)
    p_sim.add_argument("--skip-parity-check", action="store_true")
    p_sim.set_defaults(func=_run_sim)

    p_dep = sub.add_parser("deploy", help="Deploy identical controller to Kinova Gen3 or Franka Panda")
    p_dep.add_argument("robot", choices=("kinova", "kinova_gen3", "panda", "franka_panda"))
    p_dep.add_argument("--ip", default=None)
    p_dep.add_argument("--transport", default="ros2", choices=("ros2", "direct", "fci"))
    p_dep.add_argument("--variant", default="full", choices=AVAILABLE_VARIANTS)
    p_dep.add_argument("--compute-only", action="store_true")
    p_dep.add_argument("--use-wrench", action=argparse.BooleanOptionalAction, default=None)
    p_dep.add_argument("--no-dashboard", action="store_true")
    p_dep.add_argument("--host", default="0.0.0.0")
    p_dep.add_argument("--port", type=int, default=8000)
    p_dep.set_defaults(func=_run_deploy)

    p_swp = sub.add_parser("sweep", help="Run batched Newton GPU uncertainty sweep")
    p_swp.add_argument("--robot", default="kinova")
    p_swp.add_argument("--envs", type=int, default=64)
    p_swp.add_argument("--steps", type=int, default=500)
    p_swp.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    p_swp.set_defaults(func=_run_sweep)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
