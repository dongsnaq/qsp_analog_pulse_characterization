"""QSP phase recovery used by the original supplementary experiments (pulse_phase_recovery_noise_robustness_analysis.ipynb)."""

# qsp_phase_recovery.py
# -*- coding: utf-8 -*-

from typing import Dict
import numpy as np


def extend_QSP_data(data: np.ndarray, deg: int) -> np.ndarray:
    """
    Extend first-quadrant midpoint samples on [0, π/2] to the full circle.

    Input/Output theta orders are ascending.
    For a batch of N samples (N, 2, 2), this returns (4N, 2, 2) as:
      - First  N: original data
      - Next   N: (-1)^deg * Z @ data[::-1] @ Z  (off-diagonals get a sign flip)
      - Last 2N: reverse of the first 2N with the same off-diagonal sign flip

    Parameters
    ----------
    data : np.ndarray
        Array of shape (N, 2, 2), matrix-valued samples on [0, π/2].
    deg : int
        Polynomial degree; used for the overall (-1)**deg sign on the mirrored half.

    Returns
    -------
    np.ndarray
        Array of shape (4N, 2, 2) covering [0, 2π) on a midpoint grid.
    """
    N = data.shape[0]
    ret = np.zeros((2 * N, 2, 2), dtype=data.dtype)
    ret[:N, :, :] = data

    # Reverse the first-quadrant batch
    rev_data = data[::-1, :, :].copy()

    # Off-diagonals flip sign (equivalent to Z @ A @ Z)
    rev_data[:, 0, 1] = -rev_data[:, 0, 1]
    rev_data[:, 1, 0] = -rev_data[:, 1, 0]

    # Degree-based global sign
    rev_data = ((-1) ** deg) * rev_data

    # Concatenate to reach [0, π]
    ret[N:, :, :] = rev_data

    # Mirror [0, π] to [π, 2π] with the same off-diagonal sign convention
    full_ret = np.zeros((4 * N, 2, 2), dtype=data.dtype)
    full_ret[: 2 * N, :, :] = ret
    ret_rev = ret[::-1, :, :].copy()
    ret_rev[:, 0, 1] = -ret_rev[:, 0, 1]
    ret_rev[:, 1, 0] = -ret_rev[:, 1, 0]
    full_ret[2 * N :, :, :] = ret_rev
    return full_ret


def print_matrix(mat: np.ndarray, name: str = "Matrix") -> None:
    """
    Pretty-print a matrix/stack with 3 decimals for quick inspection.

    Parameters
    ----------
    mat : np.ndarray
        Array or matrix to print.
    name : str
        Label shown before the content.
    """
    mat = np.asarray(mat)
    print(f"{name} (shape={mat.shape}):")
    with np.printoptions(precision=3, suppress=True):
        print(mat)


def get_matrix_fourier_coeffs_midpoint(samples: np.ndarray, d: int) -> Dict[int, np.ndarray]:
    """
    Compute matrix-valued Fourier coefficients C_k (2×2) on the midpoint grid.

    Grid (full circle, midpoints):
        θ_j = (2j + 1)π / M,  j = 0..M-1  (M must be even)

    NumPy FFT convention:
        S_k = Σ_j A_j * exp(-2πi * j * k / M)

    Midpoint relation used here:
        C_k = (1/M) * FFT(samples)_k * exp(-i * π * k / M)

    This function returns the band-limited dictionary {k: C_k} for k ∈ [-d, ..., d].

    Parameters
    ----------
    samples : np.ndarray
        Shape (M, 2, 2). Midpoint samples over [0, 2π).
    d : int
        Maximum degree to retain (require d < M/4).

    Returns
    -------
    Dict[int, np.ndarray]
        Mapping from k ∈ [-d, ..., d] to 2×2 complex matrices C_k.
    """
    samples = np.asarray(samples)
    assert samples.ndim == 3 and samples.shape[1:] == (2, 2), \
        "samples must have shape (M, 2, 2)"
    M = samples.shape[0]
    assert M % 2 == 0, "M must be even (midpoint full-circle grid)"
    assert d < M // 4, f"Need d < M/4 to avoid aliasing, got d={d}, M/4={M/4}"

    # Apply the midpoint phase to the normalized FFT.
    C_fft = (1.0 / M) * np.fft.fft(samples, axis=0)

    coeffs: Dict[int, np.ndarray] = {}
    # Non-negative modes: k = 0..d
    for p in range(d + 1):
        coeffs[p] = C_fft[p, :, :] * np.exp(-1j * p * np.pi / M)
    # Negative modes: k = -d..-1  (wrap from the top end of FFT bins)
    for p in range(M - d, M):
        k = p - M
        coeffs[k] = C_fft[p, :, :] * np.exp(-1j * k * np.pi / M)

    return coeffs


def convert_C_to_projection(C: np.ndarray) -> np.ndarray:
    """
    Normalize C†C into a rank-1 projector (trace-normalized).

    Parameters
    ----------
    C : np.ndarray
        2×2 complex matrix.

    Returns
    -------
    np.ndarray
        2×2 projector:  (C†C) / trace(C†C)
    """
    CdagC = C.transpose().conjugate() @ C
    tr_val = np.trace(CdagC)
    return CdagC / tr_val


def reduction_and_compute_phase_factors(coeffs: Dict[int, np.ndarray]) -> np.ndarray:
    """
    Single-sided reduction to extract phase factors from band-limited coefficients.

    Parameters
    ----------
    coeffs : Dict[int, np.ndarray]
        {k: C_k} for k ∈ [-d..d], each C_k is 2×2 complex.

    Returns
    -------
    np.ndarray
        Array of length d containing the phase angles (float).
    """
    d = (len(coeffs) - 1) // 2
    phases = np.zeros(d, dtype=float)
    # Store the modes in increasing order so each layer can update them together.
    band = np.stack([coeffs[k] for k in range(-d, d + 1)])
    for j in range(d, 0, -1):
        P = convert_C_to_projection(band[-1])
        Q = convert_C_to_projection(band[0])
        phases[j - 1] = np.arcsin(np.imag(P[0, 1] - P[1, 0]))
        band = band[:-2] @ Q + band[2:] @ P

    return phases


def double_sided_reduction_and_compute_phase_factors(coeffs: Dict[int, np.ndarray]) -> np.ndarray:
    """
    Double-sided reduction: run the reduction on the right and left,
    then stitch phases together in the original phase order.

    Parameters
    ----------
    coeffs : Dict[int, np.ndarray]
        {k: C_k} for k ∈ [-d..d].

    Returns
    -------
    np.ndarray
        Phase array of length d (float).
    """
    phi_right = reduction_and_compute_phase_factors(coeffs)
    # Left reduction uses transpose and sign flip stitching
    phi_left = reduction_and_compute_phase_factors({k: C.transpose() for k, C in coeffs.items()})

    d = len(phi_right)
    phi_out = np.zeros_like(phi_right)
    mid = d // 2
    phi_out[mid:] = phi_right[mid:]
    phi_out[:mid] = -phi_left[: -mid - 1 : -1]
    return phi_out


class QSPPhaseRecoveryFromQuadrant:
    """
    End-to-end phase recovery from first-quadrant midpoint samples.

    Pipeline:
      1) extend_QSP_data(samples_quadrant, deg) -> (4N, 2, 2)
      2) get_matrix_fourier_coeffs_midpoint(QSP_extend, deg) -> {k: C_k}
      3) double_sided_reduction_and_compute_phase_factors(coeffs) -> phases (deg,)

    Usage:
      runner = QSPPhaseRecoveryFromQuadrant(samples_quadrant, deg)
      phases = runner.run()
    """

    def __init__(self, samples_quadrant: np.ndarray, deg: int) -> None:
        self.samples_quadrant = np.asarray(samples_quadrant)
        self.deg = int(deg)
        assert self.samples_quadrant.ndim == 3 and self.samples_quadrant.shape[1:] == (2, 2), \
            "samples_quadrant must be (N, 2, 2) on [0, π/2]"
        N = self.samples_quadrant.shape[0]
        assert self.deg < N, f"Require deg < N (here N={N}, deg={self.deg})"

    def run(self) -> np.ndarray:
        """Run the full pipeline and return a (deg,) array of phases."""
        QSP_extend: np.ndarray = extend_QSP_data(self.samples_quadrant, self.deg)
        coeffs: Dict[int, np.ndarray] = get_matrix_fourier_coeffs_midpoint(QSP_extend, self.deg)
        phases: np.ndarray = double_sided_reduction_and_compute_phase_factors(coeffs)
        return phases


def recover_qsp_phases_from_quadrant(samples_quadrant: np.ndarray, deg: int) -> np.ndarray:
    """
    Convenience function: one-shot phase recovery.

    Parameters
    ----------
    samples_quadrant : np.ndarray
        First-quadrant midpoint samples, shape (N, 2, 2).
    deg : int
        Target degree (must satisfy deg < N).

    Returns
    -------
    np.ndarray
        Phase array of shape (deg,).
    """
    return QSPPhaseRecoveryFromQuadrant(samples_quadrant, deg).run()

paulis = {
    "x": np.array([[0, 1], [1, 0]], dtype = complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype = complex),
    "z": np.array([[1, 0], [0, -1]], dtype = complex),
    "i": np.array([[1, 0], [0, 1]], dtype = complex)
}

def midpoint_thetas(N: int, left: float = 0.0, right: float = np.pi / 2) -> np.ndarray:
    delta = (right - left) / N
    n = np.arange(N)
    thetas = left + (n + 0.5) * delta
    return thetas

def get_QSP_variable_range(Phi: np.ndarray, N: int, left: float, right: float):
    """Evaluate the notebook's ordered product at all N angles in parallel."""
    theta = midpoint_thetas(N, left, right)
    x_rotation = np.empty((N, 2, 2), dtype=complex)
    x_rotation[:, 0, 0] = x_rotation[:, 1, 1] = np.cos(theta)
    x_rotation[:, 0, 1] = x_rotation[:, 1, 0] = 1j * np.sin(theta)
    result = np.broadcast_to(np.eye(2, dtype=complex), (N, 2, 2)).copy()
    for phase in Phi:
        z_rotation = np.diag([np.exp(0.5j * phase), np.exp(-0.5j * phase)])
        result = result @ z_rotation @ x_rotation @ z_rotation.conj().T
    return result
