#!/usr/bin/env bash
# One-time host setup for Docker Engine + NVIDIA Container Toolkit on Ubuntu 24.04.
# Run interactively as a user with sudo privileges:
#   bash scripts/setup_docker_host.sh
set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  SUDO="sudo"
else
  SUDO=""
fi

echo "[1/4] Installing Docker Engine and Compose plugin..."
${SUDO} apt-get update
${SUDO} apt-get install -y ca-certificates curl gnupg
${SUDO} install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | ${SUDO} gpg --dearmor -o /etc/apt/keyrings/docker.gpg
${SUDO} chmod a+r /etc/apt/keyrings/docker.gpg
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "${VERSION_CODENAME}") stable" | \
  ${SUDO} tee /etc/apt/sources.list.d/docker.list >/dev/null
${SUDO} apt-get update
${SUDO} apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

echo "[2/4] Installing NVIDIA Container Toolkit..."
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  ${SUDO} gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  ${SUDO} tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
${SUDO} apt-get update
${SUDO} apt-get install -y nvidia-container-toolkit
${SUDO} nvidia-ctk runtime configure --runtime=docker
${SUDO} systemctl restart docker

echo "[3/4] Adding current user (${USER}) to docker group..."
${SUDO} usermod -aG docker "${USER}" || true

echo "[4/4] Verifying GPU inside Docker..."
${SUDO} docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
echo "Docker + NVIDIA Container Toolkit setup complete. Log out/in to apply docker group."
