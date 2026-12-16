#!/usr/bin/env bash
# Single-command launcher for Newton simulation + Web Dashboard and Kinova/Panda deployment.
#
# Usage:
#   ./run.sh sim [--robot kinova|panda] [--variant full] [--headless] [--native]
#   ./run.sh deploy kinova [--ip 192.168.3.16] [--compute-only] [--use-wrench] [--native]
#   ./run.sh deploy panda  [--ip 172.16.0.2] [--compute-only] [--native]
#   ./run.sh sweep [--robot kinova|panda] [--envs 128] [--native]
#
# Automatically uses Docker Compose when Docker Engine is installed and running,
# and falls back cleanly to native `uv` execution otherwise (or when --native is passed).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="${ROOT_DIR}/docker/docker-compose.yml"

FORCE_NATIVE=0
ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--native" ]]; then
    FORCE_NATIVE=1
  else
    ARGS+=("${arg}")
  fi
done

if [[ "${#ARGS[@]}" -lt 1 ]]; then
  echo "Usage: $0 {sim|deploy <kinova|panda>|sweep} [options] [--native]"
  exit 1
fi

MODE="${ARGS[0]}"

docker_available() {
  [[ "${FORCE_NATIVE}" -eq 0 ]] && command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1
}

if docker_available; then
  case "${MODE}" in
    sim)
      echo "[run.sh] Launching Newton simulation + Web Dashboard via Docker Compose..."
      exec docker compose -f "${COMPOSE_FILE}" --profile sim up --build
      ;;
    sweep)
      echo "[run.sh] Launching GPU uncertainty sweep via Docker Compose..."
      exec docker compose -f "${COMPOSE_FILE}" --profile sweep run --rm --build sweep
      ;;
    deploy)
      ROBOT="${ARGS[1]:-kinova}"
      PROFILE="kinova"
      if [[ "${ROBOT}" == "panda" || "${ROBOT}" == "franka_panda" ]]; then
        PROFILE="panda"
      fi
      echo "[run.sh] Deploying ${PROFILE} controller via Docker Compose..."
      exec docker compose -f "${COMPOSE_FILE}" --profile "${PROFILE}" up --build
      ;;
    *)
      echo "Unknown command: ${MODE}" >&2
      exit 1
      ;;
  esac
else
  if [[ "${FORCE_NATIVE}" -eq 0 ]]; then
    echo "[run.sh] Docker not available on host; falling back cleanly to native uv runtime."
    echo "[run.sh] (Run 'bash scripts/setup_docker_host.sh' to enable GPU Docker containers.)"
  fi
  cd "${ROOT_DIR}"
  exec uv run python -m scic.runtime.cli "${ARGS[@]}"
fi
