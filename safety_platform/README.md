# Safety-Critical Adaptive Impedance Platform (Newton Sim2Real)

Unified 1 kHz safety-critical neural-network adaptive impedance control platform (`NN-NCBF-QP`) supporting **Kinova Gen3 7-DoF** and **Franka Emika Panda 7-DoF** across **Newton 1.9.0** physics simulation and real robot hardware behind a single Hardware Abstraction Layer (HAL).

## Architecture

- **Single Shared Controller Core (`src/scic/control/`):** Both Newton simulation and real hardware run the exact same controller (`SafetyCriticalImpedanceController`), normalised single-hidden-layer neural network (`ShlNeuralNetwork`, $M=64$, $\Gamma$-projection with $\sigma_W$-modification), smooth sliding-mode compensator, self-damped safety disturbance observer with a direct exponential margin, composed position--velocity nonsmooth CBFs supporting symmetric and asymmetric joint limits, and warm-started exact-penalty QP (`ExactPenaltyQpSolver`) with in-QP torque-rate limits.
- **Fast Nominal Dynamics (`src/scic/dynamics/pinocchio_model.py`):** Decoupled Pinocchio 4.x kinematics and inverse dynamics (~7 µs/step) on both the Kinova Gen3 and 7-DoF Franka Panda URDFs.
- **Hardware Abstraction Layer (`src/scic/hal/`):**
  - `NewtonBackend`: Newton 1.9.0 Featherstone articulated plant with reflected harmonic-drive rotor inertia, viscous and Coulomb friction, first-order torque actuator lag, parametric uncertainty scaling $\Delta_p \in [0, 0.7]$, interactive link force dragging (end-effector vs. unmeasured body-link split), and deterministic force pulses.
  - `KinovaRos2Backend`: Fresh-sample-gated 1 kHz ROS 2 bridge to `hy_devices/kinova_follower` (`sensor_msgs/msg/JointState` torque commands, validated 9-element orthogonal `WrenchProcessor`, stale-feedback watchdog, and bounded `SwitchControlMode("cartesian")` safe stop).
  - `FrankaBackend`: Callback-driven 1 kHz FCI interface (`pylibfranka` / `panda-py`), subtracting libfranka's own `model.gravity(state)`, enforcing FCI's torque-rate limit inside the QP, and stopping via `MotionFinished(Torques(0))`.
- **Interactive Web Dashboard (`dashboard/`):** Real-time 3D WebGL digital twin (Three.js / React Three Fiber rendering robot `.dae`/`.stl` meshes), interactive link force dragging, CBF active joint rings, per-joint torque meters, scrolling telemetry charts, experiment recording, and E-STOP control served at `http://localhost:8000` (packaged in all three Docker images: `sim`, `kinova`, and `panda`).

---

## Step-by-Step Deployment Guide

Follow the steps below in order. `./run.sh` automatically uses Docker Compose (`docker/docker-compose.yml`) whenever Docker Engine is running, and falls back to native `uv` execution if `--native` is passed or Docker is unavailable.

### Step 1: One-Time Host Setup (Docker + GPU)

On a fresh Ubuntu 24.04 workstation, install Docker Engine and the NVIDIA Container Toolkit once:

```bash
cd "/home/j30695fl/Desktop/PhD/CDC Paper/safety_platform"
bash scripts/setup_docker_host.sh
```

Activate the `docker` group in your current terminal (or log out and back in once so it applies everywhere):

```bash
newgrp docker
docker ps
```

### Step 2: Verify in Newton Simulation + Web Dashboard

Launch the simulation and web dashboard for either manipulator:

```bash
cd "/home/j30695fl/Desktop/PhD/CDC Paper/safety_platform"
./run.sh sim --robot kinova --variant full
# or Franka Emika Panda 7-DoF:
./run.sh sim --robot panda --variant full
```

Open `http://localhost:8000` in your browser to interact with the arm and inspect telemetry. Headless verification is available via:

```bash
./run.sh sim --headless --robot kinova --duration-s 2.0
```

### Step 3A: Deploy on Real Kinova Gen3 7-DoF

1. **Connect the arm and verify network reachability** (default IP `192.168.3.16`):
   ```bash
   ping -c 3 192.168.3.16
   ```
2. **Start your ROS 2 Kinova driver (`hy_devices/kinova_follower`) and wrist F/T sensor node** in a separate terminal, and verify the live topics are publishing:
   ```bash
   ros2 topic list | grep -E "kinova_f|force_sensor"
   ros2 topic hz /kinova_f/pub/joint_states
   ros2 topic hz /force_sensor/pub/raw_data
   ```
   *(Measured end-effector wrench feedback is enabled by default via `use_measured_wrench: true` in `configs/kinova_gen3.yaml`. If running without a wrist F/T sensor, set `use_measured_wrench: false` in `configs/kinova_gen3.yaml`.)*
3. **Run a dry-run (`--compute-only`) first** — this reads live joint states and wrenches and publishes computed torques only to the isolated test topic (`/kinova_f/test/safety_torque_command`) without actuating the arm:
   ```bash
   cd "/home/j30695fl/Desktop/PhD/CDC Paper/safety_platform"
   ./run.sh deploy kinova --ip 192.168.3.16 --compute-only
   ```
   Open `http://localhost:8000` and confirm that joint angles, gravity torques, and wrench signs look physically sensible. Stop with `Ctrl+C`.
4. **Launch live 1 kHz torque control** (keep the physical E-STOP within reach):
   ```bash
   ./run.sh deploy kinova --ip 192.168.3.16
   ```
   Pressing E-STOP in the dashboard or `Ctrl+C` halts torque publication immediately and issues a bounded `SwitchControlMode("cartesian")` safe stop.

### Step 3B: Deploy on Real Franka Emika Panda / FR3 7-DoF

1. **Verify the host is running a `PREEMPT_RT` kernel** (required for 1 kHz FCI control):
   ```bash
   uname -a   # should show PREEMPT_RT
   ```
2. **Connect Ethernet and enable FCI** on the robot (default IP `172.16.0.2`):
   - Open Franka Desk at `https://172.16.0.2`, unlock the joints, and activate **FCI** mode.
   - Verify reachability:
     ```bash
     ping -c 3 172.16.0.2
     ```
3. **Enable the firmware-matched FCI Python binding** in `docker/Dockerfile.panda`:
   - Uncomment the `ARG LIBFRANKA_PY_PKG=...` and `uv pip install` lines in `docker/Dockerfile.panda` so the installed `pylibfranka` / `panda-py` package matches your robot's firmware version, then build the Panda image:
     ```bash
     cd "/home/j30695fl/Desktop/PhD/CDC Paper/safety_platform"
     docker compose -f docker/docker-compose.yml --profile panda build
     ```
   *(Measured end-effector wrench feedback is enabled by default via `use_measured_wrench: true` in `configs/franka_panda.yaml`. If running without a wrist F/T sensor, set `use_measured_wrench: false` in `configs/franka_panda.yaml`.)*
4. **Run a dry-run (`--compute-only`) first** to verify live states and torques without commanding motion:
   ```bash
   ./run.sh deploy panda --ip 172.16.0.2 --compute-only
   ```
   Inspect `http://localhost:8000`, then stop with `Ctrl+C`.
5. **Launch live 1 kHz FCI torque control** (keep the physical E-STOP within reach):
   ```bash
   ./run.sh deploy panda --ip 172.16.0.2
   ```
   Stopping cleanly returns `MotionFinished(Torques(0))` so libfranka holds gravity and engages brakes safely.

---

## Journal Uncertainty Sweeps & Tests

### Uncertainty Sweeps & Journal Figures

```bash
cd "/home/j30695fl/Desktop/PhD/CDC Paper/safety_platform"

# Full 15-level Newton uncertainty sweeps (Kinova + Panda) & sustained-constraint AWORM windup study
uv run python -m scic.sweeps.journal_sweeps

# Batched CUDA GPU throughput sweep (Newton Warp)
./run.sh sweep --robot kinova --envs 128
```

Outputs are written to `results/`:
- `sweep_kinova.npz`, `sweep_panda.npz`, `sweep_summary.json`
- `uncertainty_sweep_kinova.{png,pdf}`, `uncertainty_sweep_panda.{png,pdf}`

### Unit Tests

```bash
cd "/home/j30695fl/Desktop/PhD/CDC Paper/safety_platform"
uv run pytest -v
```
