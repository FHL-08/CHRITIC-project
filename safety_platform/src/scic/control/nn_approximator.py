"""Normalized Single-Hidden-Layer Neural Network (SHL-NN) with Gamma-projection & sigma-mod.

Matches CONTROLLER_SPEC_NN_NCBF.md section 2.3 identically:
- Feature vector chi = [sin(q), cos(q), tanh(dq / c_dq), tanh(xi_bar / c_xi)] in [-1, 1]^(4n)
- Hidden basis phi_0 = 1/sqrt(M), phi_k = tanh(V_k^T chi + b_k)/sqrt(M) with ||phi(chi)||_2 <= 1
- Per-joint Gamma-projection + sigma_W leakage + post-Euler projection clamp onto ||W_j||_2 <= Theta_j + eps_theta
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ShlNnConfig:
    ndof: int = 7
    num_neurons: int = 64
    gamma_w: np.ndarray | None = None
    sigma_w: float = 0.02
    theta_bound: float = 75.0
    eps_theta: float = 2.0
    c_dq: float = 3.0
    c_xi: float = 20.0
    seed: int = 42


class ShlNeuralNetwork:
    """Globally bounded SHL-NN online uncertainty approximator."""

    def __init__(self, cfg: ShlNnConfig) -> None:
        if cfg.num_neurons < 2:
            raise ValueError("num_neurons must be >= 2")
        if cfg.sigma_w <= 0.0 or cfg.theta_bound <= 0.0 or cfg.eps_theta <= 0.0:
            raise ValueError("sigma_w, theta_bound, and eps_theta must be strictly positive")

        self.cfg = cfg
        self.ndof = int(cfg.ndof)
        self.num_neurons = int(cfg.num_neurons)
        self.input_dim = 4 * self.ndof
        self._inv_sqrt_m = 1.0 / math.sqrt(float(self.num_neurons))
        self.gamma_w = (
            np.full(self.ndof, 4.0, dtype=np.float64)
            if cfg.gamma_w is None
            else np.asarray(cfg.gamma_w, dtype=np.float64).reshape(self.ndof)
        )
        if np.any(self.gamma_w <= 0.0):
            raise ValueError("All gamma_w gains must be strictly positive")

        self.theta_max = float(cfg.theta_bound + cfg.eps_theta)
        self._proj_denom = 2.0 * cfg.eps_theta * cfg.theta_bound + cfg.eps_theta * cfg.eps_theta

        # Deterministic fixed hidden layer V in R^((M-1) x 4n), b in R^(M-1)
        rng = np.random.default_rng(cfg.seed)
        scale = 1.0 / math.sqrt(float(self.input_dim))
        self.V = rng.normal(0.0, scale, size=(self.num_neurons - 1, self.input_dim)).astype(np.float64)
        self.b = rng.uniform(-0.5, 0.5, size=(self.num_neurons - 1,)).astype(np.float64)

        # Output weights W in R^(M x n)
        self.W = np.zeros((self.num_neurons, self.ndof), dtype=np.float64)
        self._phi_buf = np.empty(self.num_neurons, dtype=np.float64)
        self._phi_buf[0] = self._inv_sqrt_m

    def reset(self) -> None:
        self.W.fill(0.0)

    def build_features(self, q: np.ndarray, dq: np.ndarray, xi_bar: np.ndarray) -> np.ndarray:
        """Build globally bounded smooth feature vector chi in [-1, 1]^(4n)."""
        return np.concatenate(
            (
                np.sin(q),
                np.cos(q),
                np.tanh(dq / self.cfg.c_dq),
                np.tanh(xi_bar / self.cfg.c_xi),
            )
        )

    def evaluate_basis(self, chi: np.ndarray) -> np.ndarray:
        """Evaluate normalized hidden basis phi(chi) satisfying ||phi(chi)||_2 <= 1."""
        self._phi_buf[1:] = self._inv_sqrt_m * np.tanh(self.V @ chi + self.b)
        return self._phi_buf.copy()

    def predict(self, q: np.ndarray, dq: np.ndarray, xi_bar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (f_hat[n], phi[M]) where f_hat = W^T phi(chi)."""
        chi = self.build_features(q, dq, xi_bar)
        phi = self.evaluate_basis(chi)
        f_hat = self.W.T @ phi
        return f_hat, phi

    def weight_derivative(self, phi: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Compute W_dot using per-joint Gamma-projection + sigma_W leakage."""
        W_dot = np.empty_like(self.W)
        theta_sq = self.cfg.theta_bound * self.cfg.theta_bound
        sigma_w = self.cfg.sigma_w

        for j in range(self.ndof):
            w_j = self.W[:, j]
            y_j = -phi * float(r[j]) - sigma_w * w_j
            norm_sq = float(np.dot(w_j, w_j))
            f_val = (norm_sq - theta_sq) / self._proj_denom
            wy = float(np.dot(w_j, y_j))
            if f_val > 0.0 and wy > 0.0:
                proj = y_j - f_val * (wy / max(norm_sq, 1.0e-12)) * w_j
                W_dot[:, j] = self.gamma_w[j] * proj
            else:
                W_dot[:, j] = self.gamma_w[j] * y_j
        return W_dot

    def step_update(self, phi: np.ndarray, r: np.ndarray, dt: float) -> None:
        """Forward-Euler weight update + hard norm clamp onto ||W_j||_2 <= Theta_j + eps_theta."""
        W_dot = self.weight_derivative(phi, r)
        self.W += dt * W_dot
        norms = np.linalg.norm(self.W, axis=0)
        over = norms > self.theta_max
        if np.any(over):
            self.W[:, over] *= (self.theta_max / norms[over])[None, :]

    @property
    def frobenius_norm(self) -> float:
        return float(np.linalg.norm(self.W))
