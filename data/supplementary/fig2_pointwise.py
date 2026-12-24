"""Supplementary Fig. 2 from fig2_recovered.ipynb. Pass --solver dop853 for the revision."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from phase_recovery import midpoint_thetas, recover_qsp_phases_from_quadrant


def pulse(t):
    return np.sin(3 * np.pi * t)


def dop853_samples(omega):
    # Evolve the first column for every omega. SU(2) fixes the second column.
    def rhs(t, state):
        a, b = state.reshape(2, -1)
        phase = np.exp(1j * pulse(t))
        return -1j * np.r_[omega * phase.conjugate() * b, omega * phase * a]

    initial = np.r_[np.ones(len(omega), complex), np.zeros(len(omega), complex)]
    solution = solve_ivp(rhs, (0, 1), initial, method="DOP853", rtol=1e-11,
                         atol=1e-13, t_eval=[1])
    if not solution.success:
        raise RuntimeError(solution.message)
    a, b = solution.y[:, -1].reshape(2, -1)
    return np.array([[a, -b.conj()], [b, a.conj()]]).transpose(2, 0, 1)


def original_rk4_samples(omega, level):
    # Original full-interval RK4 step count for this level, including the 2L run.
    steps = max(400, 10 * level)
    h = 1.0 / steps
    samples = np.broadcast_to(np.eye(2, dtype=complex), (len(omega), 2, 2)).copy()

    def rhs(t, matrices):
        phase = pulse(t)
        sigma = np.array([[0, np.cos(phase) - 1j * np.sin(phase)],
                          [np.cos(phase) + 1j * np.sin(phase), 0]])
        return (-1j * omega[:, None, None] * sigma) @ matrices

    for i in range(steps):
        t = i * h
        k1 = h * rhs(t, samples)
        k2 = h * rhs(t + h / 2, samples + k1 / 2)
        k3 = h * rhs(t + h / 2, samples + k2 / 2)
        k4 = h * rhs(t + h, samples + k3)
        samples += (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return samples


def reconstruct(level, times, solver):
    omega = level * midpoint_thetas(level + 1)
    samples = original_rk4_samples(omega, level) if solver == "rk4" else dop853_samples(omega)
    phases = recover_qsp_phases_from_quadrant(samples, level)
    edges = np.linspace(0, 1, level + 1)
    midpoints = (edges[:-1] + edges[1:]) / 2
    return CubicSpline(midpoints, phases[::-1], bc_type="not-a-knot")(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("rk4", "dop853"), default="rk4")
    solver = parser.parse_args().solver
    levels = (30, 60, 150)
    times = np.linspace(0, 1, 2001)
    estimates = {k: reconstruct(k, times, solver) for k in sorted(set(levels) | {2*k for k in levels})}
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 15, "legend.fontsize": 15})
    fig, ax = plt.subplots(figsize=(7, 4))
    for level in levels:
        error = 2 * estimates[2 * level] - estimates[level] - pulse(times)
        ax.plot(times, error, label=f"L={level}")
    ax.axhline(0, color="k", linewidth=0.8, alpha=0.6)
    ax.set(xlim=(0, 1), xlabel="t", ylabel=r"Pointwise error $\hat\phi(t)-\phi(t)$")
    ax.grid(True, ls=":", alpha=0.7)
    ax.legend(loc="lower center")
    fig.tight_layout()
    fig.savefig(f"fig2_pointwise_{solver}.pdf", dpi=300, bbox_inches="tight")
