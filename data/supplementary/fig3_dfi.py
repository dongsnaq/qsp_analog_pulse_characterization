"""Supplementary Fig. 3. From pulse_learning_proofs.ipynb, cell 33 (zero-based)."""

# Toeplitz determinant vs ν for different L

import numpy as np
import matplotlib.pyplot as plt

def c_m(nu, m):
    if m == 0:
        return 0.5*nu - 0.25*np.sin(2*nu)
    else:
        term1 = np.sin(2*m*nu) / (4.0*m)
        if m == 1:
            s_mminus1 = nu  # limit sin(2(m-1)ν)/(2(m-1)) -> ν
        else:
            s_mminus1 = np.sin(2*(m-1)*nu) / (2.0*(m-1))
        s_mplus1 = np.sin(2*(m+1)*nu) / (2.0*(m+1))
        term2 = 0.25 * (s_mminus1 + s_mplus1)
        return term1 - term2

def toeplitz_from_c(c):
    L = len(c)
    idx = np.arange(L)
    return c[np.abs(idx[:,None] - idx[None,:])]

def logdet_from_eigs(A, tol=1e-14):
#     return max(np.linalg.det(A), tol)
    w = np.linalg.eigvalsh(A)
    if np.any(w <= tol):
        return -14
    return float(max(np.mean(np.log10(w)), -14))

nu_grid = np.linspace(1e-4, np.pi, 600)
Ls = [8, 16, 32, 64, 128]

curves_ln = {L: [] for L in Ls}
for nu in nu_grid:
    for L in Ls:
        c = np.array([c_m(nu, m) for m in range(L)], dtype=float)
        A = toeplitz_from_c(c)
        val = logdet_from_eigs(A, tol=1e-14)
        curves_ln[L].append(val if np.isfinite(val) else -400.0)

plt.figure(figsize=(5,4))
for L, vals in curves_ln.items():
    plt.plot(nu_grid, vals, label=f"L={L}")
plt.axvline(np.pi/2, ls="--", c = "black")
plt.text(np.pi/2+0.05, -14, r"$\pi/2$", rotation=0, va="bottom")
plt.xlabel(r"maximum sample range $\nu$")
plt.ylabel(r"normalized log DFI $(\log \det(\mathcal{F}) / L$")
# plt.title("Toeplitz determinant vs ν  (A_{ij} = ∫_0^ν sin^2θ cos(2(i-j)θ) dθ)")
plt.legend()
# plt.yscale("log")
plt.tight_layout()
plt.savefig("pulse_learning_phase_transition_of_DFI.pdf", dpi=300, bbox_inches="tight", format="pdf")
plt.close()
