# CHRITIC: Safety-Critical Adaptive Impedance Control (NN-NCBF-QP)

[![arXiv](https://img.shields.io/badge/arXiv-2605.28367-b31b1b.svg)](https://arxiv.org/abs/2605.28367)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](safety_platform/pyproject.toml)
[![Docker](https://img.shields.io/badge/Docker-Sim%20%7C%20Kinova%20%7C%20Panda-2496ed.svg)](safety_platform/docker/)

Dockerised 1 kHz safety-critical adaptive impedance control platform for 7-DoF torque-controlled manipulators (**Kinova Gen3 7-DoF** and **Franka Emika Panda**). The framework integrates five components within one closed-loop architecture:

- **Task-space adaptive impedance control** with singularity-consistent damped least-squares (DLS) mapping.
- **Asymmetric nonsmooth control barrier functions (NCBFs)** certifying joint position and velocity safety across all four phase-plane quadrants.
- **Command-driven reference-model neural adaptation** (normalised single-hidden-layer neural network and smooth sliding mode compensator) that prevents adaptation windup against active safety constraints.
- **Self-damped safety disturbance observer (DOB)** providing a parameter-free direct robustness margin.
- **1 kHz torque-normalised exact-penalty NCBF-QP** enforcing joint torque and torque-rate limits.

![Control Architecture](docs/architecture.png)

## Quick Start

All Python, Pinocchio, OSQP, Newton simulation, ROS 2 Humble (Kinova), `libfranka` FCI (Franka Panda), and React 3D dashboard dependencies are packaged in Docker images inside [`safety_platform/`](safety_platform/).

### 1. One-Time Host Setup (Ubuntu 22.04 / 24.04)

```bash
git clone https://github.com/FHL-08/CHRITIC-project.git
cd CHRITIC-project/safety_platform
bash scripts/setup_docker_host.sh
newgrp docker
```

### 2. Interactive 1 kHz Newton Simulation and 3D Web Dashboard

```bash
# Franka Emika Panda (default)
./run.sh sim --robot panda

# Kinova Gen3 7-DoF
./run.sh sim --robot kinova
```

Open `http://localhost:8000` to drag the desired target pose, apply interactive external forces to the end-effector or arm links, switch controllers live, and inspect real-time barrier and torque telemetry.

### 3. Real-Hardware Deployment

```bash
# Kinova Gen3 7-DoF (ROS 2 Humble torque control + wrist F/T sensor)
./run.sh kinova --compute-only   # dry-run verification first
./run.sh kinova                  # live 1 kHz torque control

# Franka Emika Panda (libfranka FCI 1 kHz torque control)
./run.sh panda --ip 172.16.0.2 --compute-only   # dry-run verification first
./run.sh panda --ip 172.16.0.2                  # live 1 kHz torque control
```

Step-by-step hardware checklists, force/torque sensor calibration, and safety watchdog documentation are provided in [`safety_platform/README.md`](safety_platform/README.md).

## Repository Structure

```text
CHRITIC-project/
├── docs/                # Control architecture diagram
├── safety_platform/     # Unified 1 kHz controller, Docker images (sim, kinova, panda),
│                        # Newton simulation backend, ROS 2 and libfranka HALs,
│                        # React Three Fiber 3D dashboard, and pytest suite
├── LICENSE              # MIT licence
└── README.md
```

## Citation

If you use this code or framework in your research, please cite:

```bibtex
@misc{lawan2026safetycritical,
  title         = {Safety-Critical Adaptive Impedance Control via Nonsmooth Control Barrier Functions under State and Input Constraints},
  author        = {Lawan, Faisal and Han, Xiaoran and Carrasco, Joaquin and Lennox, Barry and Cheng, Xiaoxiao},
  year          = {2026},
  eprint        = {2605.28367},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```
