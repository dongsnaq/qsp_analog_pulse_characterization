"""Supplementary Fig. 6. Original IPython session 227, inputs 16, 18 (phase_recovery.py), 31 and 66. The saved notebook contains a later sweep."""

from phase_recovery import get_QSP_variable_range, recover_qsp_phases_from_quadrant

import numpy as np
import pandas as pd

# --- User-defined pulse over [0, 1] (replace with your actual pulse) ---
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


# -------------------- Experiment configuration --------------------
L_list = list(range(10, 1011, 50))   # multiple L values
rep = 20                            # number of noise repetitions
M = 10_000                          # noise scaling parameter
rng = np.random.default_rng(42)     # reproducible randomness

# -------------------- Core loop: collect all records --------------------
records = []     # per-index records across reps and L
perL_stats = []  # per-L summary: min/max std, weighted avg correlation

for L in L_list:
    N = L + 1

    # 1) Build Phi by segment-averaging pulse_signal over [0, 1]
    Phi = segment_average_pulse(L)  # shape (L,)

    # 2) Generate first-quadrant midpoint samples on [0, π/2]
    #    NOTE: your function signature is get_QSP_variable_range(deg, Phi, N, left, right)
    samples = get_QSP_variable_range(Phi=Phi, N=N, left=0.0, right=np.pi / 2)

    # 3) Repeat: add noise -> recover phases -> collect
    #    Complex noise: real and imag ~ N(0, 1/M) independently
    noise_scale = 1.0 / np.sqrt(M)
    est_stack = np.zeros((rep, L), dtype=float)

    for r in range(rep):
        noise_real = rng.normal(loc=0.0, scale=noise_scale, size=samples.shape)
        noise_imag = rng.normal(loc=0.0, scale=noise_scale, size=samples.shape)
        err = noise_real + 1j * noise_imag

        exp_samples = samples + err
        Phi_hat = recover_qsp_phases_from_quadrant(exp_samples, L)  # shape (L,)

        est_stack[r, :] = Phi_hat

        # Store per-index record (use t_mid to align index to [0, 1])
        for i in range(L):
            t_mid = (i + 0.5) / L
            records.append({
                "L": L,
                "rep": r,
                "i": i + 1,               # 1..L
                "t_mid": t_mid,
                "phi_true": Phi[i],
                "phi_hat": Phi_hat[i],
                "err": Phi_hat[i] - Phi[i],
            })

    # 4) Per-L statistics: bias/std for each index, and weighted avg correlation
    phi_true = Phi[None, :]               # (1, L)
    errs = est_stack - phi_true           # (rep, L)
    bias_i = errs.mean(axis=0)            # (L,)
    std_i = errs.std(axis=0, ddof=1)      # (L,)

    # Covariance and correlation of errors across indices
    cov_ij = np.cov(errs, rowvar=False, ddof=1)  # (L, L)
    sigma = std_i
    denom = np.outer(sigma, sigma)
    with np.errstate(invalid='ignore', divide='ignore'):
        rho_ij = np.where(denom > 0, cov_ij / denom, 0.0)

    # Weighted average correlation: sum_{i<j} σ_i σ_j ρ_ij / sum_{i<j} σ_i σ_j
    triu = np.triu_indices(L, k=1)
    num = (denom * rho_ij)[triu].sum()
    den = denom[triu].sum()
    avg_corr = float(num / den) if den > 0 else 0.0

    perL_stats.append({
        "L": L,
        "min_std": float(std_i.min()),
        "max_std": float(std_i.max()),
        "avg_corr": avg_corr,
    })

# -------------------- Pack into DataFrames --------------------
df = pd.DataFrame.from_records(records)
dfL = pd.DataFrame.from_records(perL_stats)

# Per-index summary per L (std and bias)
df_point = (
    df.groupby(["L", "i", "t_mid"], as_index=False)
      .agg(std=("err", "std"), bias=("err", "mean"))
)

# Sort for tidy plotting
dfL.sort_values("L", inplace=True)
df_point.sort_values(["L", "i"], inplace=True)

dfL.to_csv("fig6_summary_by_L.csv", index=False)
df_point.to_csv("fig6_pointwise_summary.csv", index=False)

# Summary of the sweep
print("dfL head:\n", dfL.head(), "\n")
print("df_point head:\n", df_point.head(), "\n")

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_context("talk")
sns.set_style("white")

# ---- choose which L to plot (drop the last two) ----
L_all  = sorted(dfL["L"].unique().tolist())
L_plot = L_all[:-2]  # omit the last two Ls

fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))

# ---------- Panel 1: min/max std vs L ----------

ms = 7
ax = axes[0]
subL = dfL[dfL["L"].isin(L_plot)]
ax.plot(subL["L"], subL["max_std"], "o-", ms = ms, label="max std")
ax.plot(subL["L"], subL["min_std"], "s-", ms = ms, label="min std")
ax.set_xlabel("L")
ax.set_ylabel("estimation std")
ax.set_title("Min/Max estimation standard deviation")
ax.set_xscale("log")
ax.set_yscale("log")
# ax.grid(True, alpha=0.3)

# --- 1/sqrt(L) guide (short dashed segment above the orange curve) ---
L_vals  = subL["L"].to_numpy()
min_std = subL["min_std"].to_numpy()

# short segment on log-x (adjust 1.1 / 0.6 to change length)
L_seg = np.geomspace(70, L_vals.max()*0.6, 80)

# choose c so that c / sqrt(L) sits slightly above the orange curve
c = 1.15 * np.max(min_std * np.sqrt(L_vals))

ax.plot(L_seg, c / np.sqrt(L_seg), "--", color="k", lw=1.3, alpha=0.9)
ax.text(
    L_seg[int(len(L_seg)*0.65)],
    (c / np.sqrt(L_seg))[int(len(L_seg)*0.65)] * 1.15,
    r"$L^{-1/2}$",
    ha="left", va="bottom", color="k"
)

# Panel 1 legend: inside the axes, right-center
leg = ax.legend(
    loc="lower left",          # inside the panel, right-middle
    frameon=True,
    fontsize=17,
)
# Optional: make the legend box slightly opaque so it reads well
leg.get_frame().set_alpha(0.85)

# ---------- Panel 2 (REPLACED): avg bias vs L with yerr = std of bias ----------
ax = axes[1]
biasL = (
    df_point[df_point["L"].isin(L_plot)]
    .groupby("L", as_index=False)
    .agg(mean_bias=("bias", "mean"),
         std_bias=("bias", "std"))
)
h_err = ax.errorbar(
    biasL["L"],
    biasL["mean_bias"],
    yerr=biasL["std_bias"],
    fmt="o-",
    capsize=4,
    linewidth=2.0,
    markersize=6,
    label="avg bias ± std (over indices)",
)
ax.axhline(0.0, color="k", lw=1, alpha=0.6)
ax.set_xlabel("L")
ax.set_ylabel("estimation bias")
ax.set_title("Average estimation bias")
# ax.grid(True, alpha=0.3)

# ---------- Panel 3: weighted average correlation vs L ----------
ax = axes[2]
ax.plot(subL["L"], subL["avg_corr"], "o-", label="weighted avg corr")
ax.set_xlabel("L")
ax.set_ylabel("avg estimator corr")
ax.set_title("Average correlation among estimators")
axes[2].set_ylim(bottom=0.1)
# ax.grid(True, alpha=0.3)

# # ---------- single legend at the bottom (from panel 2 handle) ----------
# fig.legend([h_err.lines[0]], ["avg bias ± std (over indices)"],
#            loc="lower center", ncol=1,
#            frameon=True, columnspacing=0.8, handlelength=2.0,
#            bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
plt.subplots_adjust(bottom=0.22)
fig.set_size_inches(18, 5, forward=True)
plt.savefig("phase_factor_estimation_digital_surrogate.pdf", format="pdf", bbox_inches="tight", pad_inches=0, dpi=400)
plt.close()
