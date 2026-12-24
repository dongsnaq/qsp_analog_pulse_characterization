"""Supplementary Fig. 4. From pulse_learning_proofs.ipynb, cells 21 and 19."""

# New experiment: same layout, but with nu = 1e-3 and an upper bound
#   UB = (2/3) * M * N * L * nu^2
# We'll keep N = 2L (same default as earlier first case) and M = 1, unless changed.

import numpy as np
import matplotlib.pyplot as plt

# ---------- Core functions (copied for standalone run) ----------
def K_d(d: int, nu: float, N: int) -> float:
    if d == 0:
        return float(N)
    num = np.sin(d * nu)
    den = np.sin(d * nu / N)
    if np.isclose(den, 0.0, atol=1e-14):
        n = np.arange(1, N + 1, dtype=float)
        return float(np.sum(np.cos(2.0 * d * nu * n / N)))
    return float(np.cos((N + 1) * d * nu / N) * num / den)

def s_first_column(L: int, nu: float, N: int, M: float = 1.0) -> np.ndarray:
    s = np.zeros(L, dtype=float)
    for d in range(L):
        Kd = K_d(d, nu, N)
        Kp = K_d(d + 1, nu, N)
        Km = K_d(1, nu, N) if d == 0 else K_d(d - 1, nu, N)
        s[d] = (M / 4.0) * (2.0 * Kd - Kp - Km)
    return s

def toeplitz_from_first_col(s: np.ndarray) -> np.ndarray:
    L = len(s)
    idx = np.arange(L)
    return s[np.abs(idx[:, None] - idx[None, :])]

def FI_max(L: int, nu: float, N: int, M: float = 1.0) -> float:
    s = s_first_column(L, nu, N, M)
    S = toeplitz_from_first_col(s)
    w = np.linalg.eigvalsh(S)
    return float(w[-1])

# ---------------- Experiments & plotting ----------------

M = 1.0
L_values = np.logspace(1, 3, 13).astype(int)

cases = [
    {"nu": 1e-3, "N_of_L": lambda L: 2*L, "label": r"$\nu=10^{-3},\ N=2L$", "marker": "o"},
    {"nu": 1e-4, "N_of_L": lambda L: 2*L, "label": r"$\nu=10^{-4},\ N=2L$", "marker": "s"},
    {"nu": 1e-5, "N_of_L": lambda L: 2*L,   "label": r"$\nu=10^{-5},\ N=2L$",   "marker": "D"},
]

results = []
for case in cases:
    nu = case["nu"]
    fi_list, ub_list = [], []
    for L in L_values:
        N = case["N_of_L"](L)
        fi_list.append(FI_max(L, nu, N, M))
        ub_list.append((2/3) * M * N * L * (nu**2))
    results.append({"case": case, "FI": np.array(fi_list), "UB": np.array(ub_list)})

plt.figure(figsize=(5.5, 5.0))
for r in results:
    case = r["case"]
    plt.plot(L_values, r["FI"], marker=case["marker"], linestyle='-',
             label=rf"$FI_{{\max}}$ ({case['label']})")
for r in results:
    case = r["case"]
    plt.plot(L_values, r["UB"], linestyle='--',
             label=rf"UB ({case['label']})")

plt.xlabel(r"$L$")
plt.ylabel(r"value")
# plt.title(r"$FI_{\max}$ vs. $L$  with upper bound  $\,\mathrm{UB}=\frac{{2}}{{3}}\,MNL\,\nu^2$")
# plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(ncol=2, fontsize=9)
plt.xscale("log")
plt.yscale("log")
plt.ylim(1e-9, 100)
plt.tight_layout()
fig = plt.gcf()
fig.savefig("FI_upper_bound_small_nu.pdf", format='pdf', dpi=1000, bbox_inches='tight', pad_inches = 0.1)
plt.close()

# # ---------- Table for quick check ----------
# print("   L        FI_max            UB        UB/FI")
# for L, fi, ub in zip(L_values, fi_vals, ub_vals):
#     print(f"{L:4d}   {fi:12.6e}  {ub:12.6e}   {ub/fi:8.3f}")

import numpy as np
import matplotlib.pyplot as plt

# ---------------- Core formulas ----------------

def K_d(d: int, nu: float, N: int) -> float:
    """
    Exact K(d; nu) = sum_{n=1}^N cos( 2 d theta_n ),  theta_n = nu * n / N.
    Stable closed form:
        K(d) = cos(((N+1) d nu)/N) * sin(d nu) / sin(d nu / N)
    Fallback to direct sum if denominator ~ 0.
    """
    if d == 0:
        return float(N)
    num = np.sin(d * nu)
    den = np.sin(d * nu / N)
    if np.isclose(den, 0.0, atol=1e-14):
        n = np.arange(1, N + 1, dtype=float)
        return float(np.sum(np.cos(2.0 * d * nu * n / N)))
    return float(np.cos((N + 1) * d * nu / N) * num / den)

def s_first_column(L: int, nu: float, N: int, M: float = 1.0) -> np.ndarray:
    """
    First column s_0..s_{L-1} of the FI Toeplitz matrix:
        s_d = (M/4) * ( 2K(d) - K(d+1) - K(d-1) ), with K(-1) := K(1).
    """
    s = np.zeros(L, dtype=float)
    for d in range(L):
        Kd = K_d(d, nu, N)
        Kp = K_d(d + 1, nu, N)
        Km = K_d(1, nu, N) if d == 0 else K_d(d - 1, nu, N)  # K(-1)=K(1)
        s[d] = (M / 4.0) * (2.0 * Kd - Kp - Km)
    return s

def toeplitz_from_first_col(s: np.ndarray) -> np.ndarray:
    """Build a symmetric Toeplitz matrix from its first column s."""
    L = len(s)
    idx = np.arange(L)
    return s[np.abs(idx[:, None] - idx[None, :])]

def FI_max(L: int, nu: float, N: int, M: float = 1.0) -> float:
    """Compute the maximal eigenvalue of the FI matrix."""
    s = s_first_column(L, nu, N, M)
    S = toeplitz_from_first_col(s)
    w = np.linalg.eigvalsh(S)  # symmetric eigenvalues (ascending)
    return float(w[-1])

# ---------------- Experiments & plotting ----------------

M = 1.0
L_values = [8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256]

cases = [
    {"nu": 1.0, "N_of_L": lambda L: 2*L, "label": r"$\nu=1,\ N=2L$", "marker": "o"},
    {"nu": 1.0, "N_of_L": lambda L: L,   "label": r"$\nu=1,\ N=L$",   "marker": "D"},
    {"nu": 0.1, "N_of_L": lambda L: 2*L, "label": r"$\nu=0.1,\ N=2L$", "marker": "s"},
]

results = []
for case in cases:
    nu = case["nu"]
    fi_list, ub_list = [], []
    for L in L_values:
        N = case["N_of_L"](L)
        fi_list.append(FI_max(L, nu, N, M))
        ub_list.append((np.sin(nu)**2)/(2*nu) * np.pi * M * N)  # UB = (sin^2 nu / (2 nu)) * pi * M * N
    results.append({"case": case, "FI": np.array(fi_list), "UB": np.array(ub_list)})

plt.figure(figsize=(5.5, 5.0))
for r in results:
    case = r["case"]
    plt.plot(L_values, r["FI"], marker=case["marker"], linestyle='-',
             label=rf"$FI_{{\max}}$ ({case['label']})")
for r in results:
    case = r["case"]
    plt.plot(L_values, r["UB"], linestyle='--',
             label=rf"UB ({case['label']})")

plt.xlabel(r"$L$")
plt.ylabel(r"value")
# plt.title(r"$FI_{\max}$ vs. $L$  with upper bound  $\,\mathrm{UB}=\frac{\pi}{2\nu}\sin^2(\nu) MN$")
# plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(ncol=2, fontsize=9)
plt.tight_layout()
fig = plt.gcf()
fig.savefig("FI_upper_bound.pdf", format='pdf', dpi=1000, bbox_inches='tight', pad_inches = 0.1)
plt.close()

# ---- Quick table at the largest L ----
print("Summary at largest L (tightness check):")
L = L_values[-1]
for r in results:
    case = r["case"]
    v = r["FI"][-1]
    u = r["UB"][-1]
    print(f"{case['label']:>16s} : L={L:4d}  FI_max={v:10.6f}  UB={u:10.6f}  UB/FI={u/v:7.3f}")
