"""Supplementary Fig. 5. From pulse_phase_recovery_noise_robustness_analysis.ipynb, cells 10 and 11. Run the three cases in their original order to preserve the NumPy random draws."""

from phase_recovery import get_QSP_variable_range, get_matrix_fourier_coeffs_midpoint, extend_QSP_data, recover_qsp_phases_from_quadrant

# -*- coding: utf-8 -*-
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt

# ========= Pauli & helpers =========
paulis = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
    "i": np.array([[1, 0], [0, 1]], dtype=complex),
}
Z = paulis["z"]

def fro2(A: np.ndarray) -> float:
    """Frobenius norm squared."""
    return float(np.linalg.norm(A, "fro") ** 2)

def convert_C_to_projection(C: np.ndarray) -> np.ndarray:
    """Return P = C^† C / tr(C^† C) (rank-1 projector when C is a boundary mode)."""
    H = C.conj().T @ C
    tr = np.trace(H)
    if abs(tr) < 1e-15:
        raise ValueError("trace(C^†C) ~ 0, cannot form projector.")
    return H / tr

def reduce_one_layer(coeffs_j: dict[int, np.ndarray], j: int):
    """Layer reduction: C'_{k} = C_{k-1} Q + C_{k+1} P for k ∈ [-(j-1)..(j-1)]."""
    Cj_plus  = coeffs_j[j]
    Cj_minus = coeffs_j[-j]
    P = convert_C_to_projection(Cj_plus)
    Q = convert_C_to_projection(Cj_minus)

    coeffs_next = {}
    for k in range(-(j-1), j):  # inclusive j-1
        coeffs_next[k] = coeffs_j[k - 1] @ Q + coeffs_j[k + 1] @ P
    Cnext_plus = coeffs_next[j - 1]
    return coeffs_next, P, Q, Cj_plus, Cj_minus, Cnext_plus

# ========= Per-layer sensitivities =========
def per_layer_sensitivities(
    coeffs_with_error: dict[int, np.ndarray],
    deg: int,
):
    recs = []
    coeffs = {k: V.copy() for k, V in coeffs_with_error.items()}

    for j in range(deg, 0, -1):
        coeffs_next, P, Q, Cj_plus, Cj_minus, Cnext_plus = reduce_one_layer(coeffs, j)
        s_next = fro2(Cnext_plus)
        if s_next < 1e-30:
            raise ValueError(f"s_{j-1} ~ 0, ill-conditioned readout at layer {j-1}.")

        # Phase gain g_j
        Pprime = 0.5j * (P @ Z - Z @ P)
        A_phase = (Cj_plus - coeffs.get(j - 2, np.zeros_like(Cj_plus))) @ Pprime
        g_j = -(2.0 / s_next) * np.imag(np.trace(A_phase.conj().T @ (Cnext_plus @ Z)))

        # R/L functionals
        A_R = -(2.0 / s_next) * (Cnext_plus @ Z @ P)
        A_L = -(2.0 / s_next) * (Cnext_plus @ Z @ Q)

        # The projector variations enter through the phase gain g_j.
        D = fro2(A_R) + fro2(A_L)
        alpha = D + 2 * abs(g_j) * np.sqrt(2 * D / fro2(Cj_plus))

        rec = {
            "j": j,
            "s_next": s_next,
            "g": float(g_j),
            "A_right": A_R,
            "A_left": A_L,
            "alpha": float(alpha),
            "norm2_A_right": fro2(A_R),
            "norm2_A_left":  fro2(A_L),
        }

        recs.append(rec)
        coeffs = coeffs_next

    return recs


# ========= Three-panel plotter =========
def make_three_panel_pdf(
    Phi,
    deg: int,
    *,
    left: float = 0.0,
    right: float = np.pi / 2,
    M: int = 10_000,
    rep: int = 20,
    seed: Optional[int] = None,
    filename: str = "qsp_four_panel.pdf",
    use_constrained_layout: bool = True,
):
    if seed is not None:
        np.random.seed(seed)

    import matplotlib.ticker as mtick
    fmt = mtick.ScalarFormatter(useMathText=False)
    fmt.set_scientific(False)
    fmt.set_useOffset(False)

    N = deg + 1
    # ----- noisy samples for panels 1 to 3 -----
    samples = get_QSP_variable_range(Phi, N, left=left, right=right)
    err1 = np.random.normal(loc=0.0, scale=1 / np.sqrt(M), size=samples.shape)
    err2 = np.random.normal(loc=0.0, scale=1 / np.sqrt(M), size=samples.shape)
    exp_samples = samples + (err1 + 1j * err2)

    coeffs_noisy = get_matrix_fourier_coeffs_midpoint(
        extend_QSP_data(exp_samples, deg), deg
    )

    recs = per_layer_sensitivities(coeffs_noisy, deg)

    # ----- Panel 4: Monte Carlo variance -----
    rep = int(rep)
    var_est = np.zeros(deg, dtype=float)
    for _ in range(rep):
        e1 = np.random.normal(loc=0.0, scale=1 / np.sqrt(M), size=samples.shape)
        e2 = np.random.normal(loc=0.0, scale=1 / np.sqrt(M), size=samples.shape)
        est = recover_qsp_phases_from_quadrant(samples + (e1 + 1j * e2), deg)
        diff = (np.asarray(est) - np.asarray(Phi))
        var_est += diff**2
    var_est /= rep

    # ----- figure with 4 panels -----
    fig, axes = plt.subplots(
        nrows=4, ncols=1, figsize=(7.2, 12.0),
        constrained_layout=use_constrained_layout
    )
    fig.subplots_adjust(hspace=0.35)
    ms = 5

    # ===== Panel 1: rho_j = g_j^2 =====
    ax = axes[0]
    js = np.array([r["j"] for r in recs])
    g  = np.array([r["g"] for r in recs])
    order = np.argsort(js)
    ax.plot(js[order], (g[order] ** 2), "o-", ms=ms, label=r"$g_j^2$")
    ax.set_xlabel("phase index j (iter index d - j)")
    ax.set_ylabel(r"$\rho_j = g_j^2$")
    ax.set_title("Phase noise propagation")
    ax.grid(True, alpha=0.25)
    ax.invert_xaxis()

    # ===== Panel 2: functional norms =====
    ax = axes[1]
    nr  = np.array([r["norm2_A_right"] for r in recs])[order]
    nl  = np.array([r["norm2_A_left"]  for r in recs])[order]
    h1, = ax.plot(js[order], nr,  "o-", ms=ms, lw=2, label=r"$\|A^{(R)}_j\|_F^2$")
    h2, = ax.plot(js[order], nl,  "s-", ms=ms, lw=2, label=r"$\|A^{(L)}_j\|_F^2$")
    ax.set_xlabel("phase index j (iter index d - j)")
    ax.set_ylabel("functional norm")
    ax.set_title("Coefficient noise propagation")
    ax.grid(True, alpha=0.25)
    ax.legend(handles=[h1, h2], ncol=2, loc="best", frameon=True, fontsize=13)
    ax.invert_xaxis()

    # The last phase has no successor.
    ax = axes[2]
    steps = js[js > 1]
    alpha = np.array([rec["alpha"] for rec in recs if rec["j"] > 1])
    ax.plot(steps, alpha, "o-", lw=2.0, ms=ms)
    ax.set_xlabel("phase index j (iter index d - j)")
    ax.set_ylabel(r"$\alpha_j$")
    ax.set_title("Variance bound coefficient")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(axes[0].get_xlim())
    ax.set_ylim(0, 1.08 * alpha.max())

    # ===== Panel 4: estimation variance =====
    ax = axes[3]
    j_idx_desc = np.arange(deg, 0, -1)
    ax.plot(j_idx_desc, var_est[::-1], linestyle="none",
            marker="x", markersize=6, mew=1.75)
    ax.axhline(y=1/M, ls="--", linewidth=2.0, alpha=0.5)
    ax.set_xlabel("phase index j (iter index d - j)")
    ax.set_ylabel("estimation variance")
    ax.set_title("Phase estimation variance")
    ax.grid(True, alpha=0.25)
    ax.invert_xaxis()

    # save
    if use_constrained_layout:
        fig.savefig(filename, bbox_inches="tight", transparent=True)
    else:
        plt.tight_layout()
        fig.savefig(filename, bbox_inches="tight", transparent=True)
    print(f"[OK] Saved four-panel figure to: {filename}")



def pulse_signal(t: np.ndarray) -> np.ndarray:
    """
    Example pulse over [0, 1]. Vectorized over t.
    Replace this with your actual pulse definition.
    """
    return 0.5 * np.sin(2 * np.pi * 1.0 * t) + 0.5 * np.sin(2 * np.pi * 2.0 * t)


def segment_average_pulse(L: int, *, subgrid: int = 256) -> np.ndarray:
    """
    Compute Phi by averaging pulse_signal over L equal segments on [0, 1].
    For segment j (0-based), Phi[j] = average of pulse over [j/L, (j+1)/L].
    Numerical integration is done by uniform subsampling per segment.

    Parameters
    ----------
    L : int
        Number of segments (also your 'deg').
    subgrid : int
        Number of subsamples per segment (midpoint rule).

    Returns
    -------
    np.ndarray
        Phi of shape (L,), segment-averaged values.
    """
    delta = 1.0 / L
    Phi = np.zeros(L, dtype=float)
    m = np.arange(subgrid) + 0.5  # midpoints in each segment
    for j in range(L):
        t_samples = j * delta + (m / subgrid) * delta
        Phi[j] = pulse_signal(t_samples).mean()
    return Phi

# These plotting settings were active from the preceding phase-estimation figure.
import seaborn as sns
sns.set_context("talk")
sns.set_style("white")

deg = 40
M=10_000
rep = 50

seed = 42222

# 1. constant phi
Phi = [1.,] * deg
make_three_panel_pdf(
    Phi=Phi,
    deg=deg,
    left=0.0,
    right=np.pi/2,
    M=M,
    rep=rep,
    seed=seed,
    filename="qsp_error_propagation_constant_phi.pdf",
    use_constrained_layout=False,
)

# 2. random phi
scale = 0.7
Phi = scale * (2 * np.random.rand(deg) - 1)
make_three_panel_pdf(
    Phi=Phi,
    deg=deg,
    left=0.0,
    right=np.pi/2,
    M=M,
    rep=rep,
    seed=seed,
    filename="qsp_error_propagation_random_phi.pdf",
    use_constrained_layout=False,
)

# 3. bi-harmonic phi
Phi = segment_average_pulse(deg)
make_three_panel_pdf(
    Phi=Phi,
    deg=deg,
    left=0.0,
    right=np.pi/2,
    M=M,
    rep=rep,
    seed=seed,
    filename="qsp_error_propagation_bi_harmonic_phi.pdf",
    use_constrained_layout=False,
)
