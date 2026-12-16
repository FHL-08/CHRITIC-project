"""Integration tests for NewtonBackend, PlantFidelity, ExperimentLogger, and FastAPI/WS server."""

from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
import numpy as np

from scic.control.core import SafetyCriticalImpedanceController
from scic.dynamics.pinocchio_model import PinocchioDynamicsModel
from scic.hal.newton_backend import NewtonBackend, TorqueActuator
from scic.runtime.logger import ExperimentLogger, replay_csv_log
from scic.runtime.runner import ControlRunner
from scic.runtime.server import create_app
from scic.types import load_robot_config


def test_plant_fidelity_lag_and_friction() -> None:
    cfg = load_robot_config("kinova_gen3")
    act = TorqueActuator(cfg.plant_fidelity)
    dq = np.full(7, 0.5)
    tau_1 = act.apply(np.full(7, 10.0), dq, 0.001)
    tau_2 = act.apply(np.full(7, 10.0), dq, 0.001)
    # First-order lag ramps toward 10 Nm minus Coulomb+viscous friction
    assert np.all(tau_1 < tau_2)
    assert np.all(tau_2 < 10.0)


def test_newton_drag_tcp_vs_body_link_role_split() -> None:
    cfg = load_robot_config("kinova_gen3")
    backend = NewtonBackend(cfg, device="cpu", substeps=2, realtime_pacing=False, verify_parity=False)
    backend.connect()
    dyn = PinocchioDynamicsModel(cfg.spec)
    ctrl = SafetyCriticalImpedanceController(cfg, dyn, variant="full")
    st0 = backend.prepare()
    ctrl.reset(st0.q, st0.dq)
    seed = ctrl.preview(st0, 0.001).tau_total
    backend.activate(seed)

    # 1. Drag bracelet_with_vision_link -> role="tcp" and enters measured wrench_tcp_base
    ee0 = dyn.compute(st0.q, st0.dq).ee_pos
    backend.set_drag_force(
        active=True,
        link_name="bracelet_with_vision_link",
        hit_local=np.zeros(3),
        target_world=ee0 + np.array([0.2, 0.0, 0.0]),
    )
    for _ in range(25):
        st = backend.read_state()
        cmd = ctrl.step(st, 0.001)
        backend.send_torque(cmd, st, 0.001)
    drag_tcp = backend.get_drag_force_state()
    st_tcp = backend.read_state()
    assert drag_tcp.active and drag_tcp.role == "tcp" and drag_tcp.mag_n > 5.0
    assert float(np.linalg.norm(st_tcp.wrench_tcp_base[:3])) > 5.0

    # 2. Drag forearm_link -> role="body", physically pushes arm, wrench_tcp_base stays zero
    backend.reset()
    st0 = backend.read_state()
    poses = dyn.link_poses(st0.q)
    forearm_p = np.asarray(poses["forearm_link"]["pos"])
    backend.set_drag_force(
        active=True,
        link_name="forearm_link",
        hit_local=np.zeros(3),
        target_world=forearm_p + np.array([0.25, 0.0, 0.0]),
    )
    for _ in range(40):
        st = backend.read_state()
        cmd = ctrl.step(st, 0.001)
        backend.send_torque(cmd, st, 0.001)
    drag_body = backend.get_drag_force_state()
    st_body = backend.read_state()
    assert drag_body.active and drag_body.role == "body" and drag_body.mag_n > 5.0
    assert float(np.linalg.norm(st_body.wrench_tcp_base)) == 0.0
    assert float(np.linalg.norm(st_body.q - st0.q)) > 1.0e-4


def test_experiment_logger_and_replay(tmp_path: Path) -> None:
    cfg = load_robot_config("kinova_gen3")
    dyn = PinocchioDynamicsModel(cfg.spec)
    ctrl = SafetyCriticalImpedanceController(cfg, dyn, variant="full")
    st = cfg.spec.q_home.copy()
    from scic.types import DragForceState, RobotState

    rs = RobotState(0.001, st, np.zeros(7), np.zeros(7), np.zeros(6))
    cmd = ctrl.step(rs, 0.001)

    logger = ExperimentLogger(tmp_path, robot_name="kinova_gen3", variant="full", flush_steps=1)
    logger.write(state=rs, cmd=cmd, tau_applied=cmd.tau_total, drag=DragForceState())
    logger.record_failure("test_fault")
    csv_path = logger.close()

    assert csv_path.exists()
    assert logger.npz_path.exists()
    assert logger.failure_path.exists()
    rows = list(replay_csv_log(csv_path))
    assert len(rows) == 1
    assert np.isclose(rows[0]["t_s"], 0.001)


def test_fastapi_server_info_ws_and_commands(tmp_path: Path) -> None:
    cfg = load_robot_config("kinova_gen3")
    backend = NewtonBackend(cfg, device="cpu", substeps=2, realtime_pacing=True, verify_parity=False)
    runner = ControlRunner(backend, variant="full", recordings_dir=tmp_path)
    app = create_app(runner, auto_start=True, telemetry_hz=30.0)

    with TestClient(app) as client:
        # 1. GET /api/info contract check
        resp = client.get("/api/info")
        assert resp.status_code == 200
        info = resp.json()
        assert info["robot"] == "kinova_gen3"
        assert info["mode"] == "sim"
        assert info["variant"] == "full"
        assert info["spec"]["ndof"] == 7
        assert len(info["spec"]["links_visual"]) >= 8

        # 2. Static robot mesh serving
        mesh_url = info["spec"]["links_visual"][0]["mesh_url"]
        mesh_resp = client.get(mesh_url)
        assert mesh_resp.status_code == 200
        assert len(mesh_resp.content) > 1000

        # 3. WS /ws/telemetry schema & inbound commands
        with client.websocket_connect("/ws/telemetry") as ws:
            frame = ws.receive_json()
            for key in (
                "t_s", "state", "robot", "variant", "q", "dq", "q_ref",
                "tau_cmd", "tau_lim", "link_poses", "ee_pos", "ee_des",
                "ee_pos_err_m", "ee_ori_err_rad", "wrench_tcp", "drag_force",
                "metrics", "recording", "fault_reason",
            ):
                assert key in frame, f"Missing WS frame field: {key}"
            assert frame["state"] == "ACTIVE"
            assert len(frame["q"]) == 7
            assert "min_h" in frame["metrics"]
            assert "cbf_active_mask" in frame["metrics"]

            # Test variant switch, pulse, record, estop, clear_estop
            assert client.post("/api/command", json={"type": "set_variant", "variant": "cbf_qp"}).status_code == 200
            assert client.post("/api/command", json={"type": "pulse_test", "target": "tcp", "force_n": 12.0, "duration_s": 0.2}).status_code == 200
            assert client.post("/api/command", json={"type": "record", "action": "start"}).status_code == 200
            time.sleep(0.08)
            stop_rec = client.post("/api/command", json={"type": "record", "action": "stop"}).json()
            assert stop_rec["recording"]["samples"] > 0

            assert client.post("/api/command", json={"type": "estop"}).status_code == 200
            assert runner.fsm_state.value == "ESTOP"
            assert client.post("/api/command", json={"type": "clear_estop"}).status_code == 200
            assert runner.fsm_state.value == "ACTIVE"

        # 4. Switch robot live to Franka Panda
        sw = client.post("/api/command", json={"type": "set_robot", "robot": "panda"})
        assert sw.status_code == 200
        info2 = client.get("/api/info").json()
        assert info2["robot"] == "franka_panda"
        assert info2["spec"]["ndof"] == 7
        mesh_resp2 = client.get(info2["spec"]["links_visual"][0]["mesh_url"])
        assert mesh_resp2.status_code == 200
