# CHRITIC — Safety-Critical Adaptive Impedance Control (NN-NCBF-QP)

[![arXiv](https://img.shields.io/badge/arXiv-2605.28367-b31b1b.svg)](https://arxiv.org/abs/2605.28367)

Dockerised 1 kHz **Safety-Critical Adaptive Impedance Control** platform for 7-DoF torque-controlled manipulators (**Kinova Gen3 7-DoF** and **Franka Emika Panda**), combining:

- **Task-space adaptive impedance control** with singularity-consistent damped least-squares (DLS) mapping,
- **Asymmetric nonsmooth control barrier functions (NCBFs)** certifying joint position and velocity safety across all four phase-plane quadrants,
- **Command-driven reference-model neural adaptation** (normalised SHL-NN + smooth sliding mode compensator) that eliminates adaptation windup against active safety constraints,
- **Self-damped safety disturbance observer (DOB)** with a parameter-free direct robustness margin, and
- **1 kHz exact-penalty NCBF-QP** enforcing joint torque and FCI torque-rate limits.

![Control Architecture](docs/architecture.png)

## Quick Start (Docker — Zero Manual Setup)

All Python, Pinocchio, OSQP, Newton simulation, ROS 2 Humble (Kinova), `libfranka` FCI (Franka Panda), and React 3D dashboard dependencies are pre-packaged in Docker images inside [`safety_platform/`](safety_platform/).

### 1. One-Time Host Setup (Ubuntu 22.04 / 24.04)

```bash
git clone https://github.com/FHL-08/CHRITIC-project.git
cd CHRITIC-project/safety_platform
bash scripts/setup_docker_host.sh
newgrp docker
```

### 2. Interactive 1 kHz Newton Simulation + 3D Web Dashboard

```bash
# Franka Emika Panda (default)
./run.sh sim --robot panda

# Kinova Gen3 7-DoF
./run.sh sim --robot kinova
```

Open `http://localhost:8000` to drag the desired target pose, apply interactive external forces to the end-effector or arm links, switch controller baselines live, and inspect real-time barrier/torque telemetry.

### 3. Deploy Directly on Real Hardware

```bash
# Kinova Gen3 7-DoF (ROS 2 Humble torque control + wrist F/T sensor)
./run.sh kinova --compute-only   # dry-run verification first
./run.sh kinova                  # live 1 kHz torque control

# Franka Emika Panda (libfranka FCI 1 kHz torque control)
./run.sh panda --ip 172.16.0.2 --compute-only   # dry-run verification first
./run.sh panda --ip 172.16.0.2                  # live 1 kHz torque control
```

Full step-by-step hardware checklists, F/T sensor calibration, and safety watchdog documentation are in [`safety_platform/README.md`](safety_platform/README.md).

## Repository Structure

- [`safety_platform/`](safety_platform/) — Unified 1 kHz Python/C++ controller, Docker images (`sim`, `kinova`, `panda`), Newton simulation backend, ROS 2 & `libfranka` HALs, and React Three Fiber 3D dashboard.
- `Adaptive_Fuzzy_KINOVA/`, `Adaptive_Fuzzy_KINOVA_AWORG/`, `ODE45_Ideal/`, `ODE45_Ideal_with_disturbances/`, `Process_Results/` — Original MATLAB/Simulink benchmark scripts.

## Citation

If you use this code in your research, please cite our paper ([arXiv:2605.28367](https://arxiv.org/abs/2605.28367)).
