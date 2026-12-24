"""Supplementary Fig. 7. From pulse_learning_tomography.ipynb, cell 3."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import fractional_matrix_power

# ========== helpers ==========
rng_global = np.random.default_rng(7)

def hat(v):
    x,y,z = v
    return np.array([[0,-z, y],[z,0,-x],[-y,x,0]], float)

def random_SO3(rng):
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    ang = rng.uniform(0, 2*np.pi)
    K = hat(axis)
    return np.eye(3) + np.sin(ang)*K + (1-np.cos(ang))*(K@K)

def polar_orthogonal(B):
    H = B.T @ B
    Hm12 = fractional_matrix_power(H, -0.5)
    return B @ Hm12

# ========== SPAM generators ==========
def rand_gen(rng, scale=1.0):
    G = rng.normal(size=(3,3))
    G -= np.trace(G)/3.0 * np.eye(3)
    return scale * G

def random_pair(rng, scale=1.0):
    return rand_gen(rng, scale), rand_gen(rng, scale)

def symmetric_diff_pair(rng, scale=1.0):
    A = rand_gen(rng, scale)
    Q = rng.normal(size=(3,3))
    H = 0.5*(Q+Q.T); H -= np.trace(H)/3.0*np.eye(3)
    return A+H, A-H  # gM, gS so that 0.5(gM-gS)=H is symmetric

# ========== measurement-level sampler ==========
# From Eq. (K3): with t≈0 (TP & unital), r_z+ = +A[:,3], r_z- = -A[:,3], r_x = A[:,1], r_y = A[:,2].
def ideal_r_vectors(A):
    return {
        ('z','+'): A[:,2],     # column 3 (0-based idx 2)
        ('z','-'): -A[:,2],
        ('x',None): A[:,0],
        ('y',None): A[:,1],
    }

def sample_expectations(r_dict, shots, rng):
    """For each component mu in r_dict (3-vectors), produce sample means in [-1,1]."""
    r_hat = {}
    for key, vec in r_dict.items():
        mu = np.clip(vec, -1.0, 1.0)
        if shots is None:
            r_hat[key] = mu.copy()
        else:
            # For each component independently: outcomes in {+1,-1} with P(+1)=(1+mu)/2
            p = (1.0 + mu) * 0.5
            k = rng.binomial(shots, p)          # number of +1
            m = (k - (shots - k)) / shots       # sample mean in [-1,1]
            r_hat[key] = m
    return r_hat

def assemble_A_from_r(r_hat):
    # Eq. (K3) with t≈0:
    # A[:,3] = (r_z+ - r_z-)/2   and r_x = A[:,1], r_y = A[:,2]
    A = np.zeros((3,3))
    A[:,0] = r_hat[('x',None)]
    A[:,1] = r_hat[('y',None)]
    A[:,2] = 0.5*(r_hat[('z','+')] - r_hat[('z','-')])
    return A

# ========== experiment & recovery ==========
def simulate_once(delta, alpha, R_true, mode, shots, rng):
    # SPAM generators
    if mode == 'random':
        gM, gS = random_pair(rng)
    elif mode == 'symdiff':
        gM, gS = symmetric_diff_pair(rng)
    else:
        raise ValueError

    # first-order accurate maps (enough for scaling)
    M = np.eye(3) + delta*gM
    S = np.eye(3) + delta*gS

    # K and Atilde (Eq. K5, lower-right 3x3)
    K_true = alpha * (M @ S)
    Atilde_true = alpha * (M @ R_true @ S)

    # --- measurement-level sampling ---
    # Reference experiment: build r's from K_true
    r_ref = ideal_r_vectors(K_true)
    r_ref_hat = sample_expectations(r_ref, shots, rng)
    K_hat = assemble_A_from_r(r_ref_hat)

    # Target experiment: build r's from Atilde_true
    r_meas = ideal_r_vectors(Atilde_true)
    r_meas_hat = sample_expectations(r_meas, shots, rng)
    Atilde_hat = assemble_A_from_r(r_meas_hat)

    # Whitening & polar (Eq. K6-K7)
    K_inv_sqrt = fractional_matrix_power(K_hat, -0.5)
    B = K_inv_sqrt @ Atilde_hat @ K_inv_sqrt
    R_hat = polar_orthogonal(B)

    return np.linalg.norm(R_hat - R_true, 2)

# ========== sweep & plot ==========
def run_sweep_per_panel(alpha, shots, trials=10, seed=7, reuse_R=True):
    """
    Run sweep for a single (alpha, shots) combination.
    δ range automatically depends on shots.
    Returns:
      deltas,
      {
        'random_mean': [...], 'random_std': [...],
        'symdiff_mean': [...], 'symdiff_std': [...]
      }
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    R0 = random_SO3(rng)
    M = np.inf if shots is None else shots
    delta_min = max(1e-5, 0.1 / np.sqrt(M))
    delta_max = 0.2
    deltas = np.logspace(np.log10(delta_min), np.log10(delta_max), 21)

    rand_mean, rand_std = [], []
    sym_mean, sym_std = [], []

    for d in deltas:
        R_true = R0 if reuse_R else random_SO3(rng)
        errs_rand, errs_sym = [], []
        for _ in range(trials):
            errs_rand.append(simulate_once(d, alpha, R_true, 'random', shots, rng))
            errs_sym.append(simulate_once(d, alpha, R_true, 'symdiff', shots, rng))
        errs_rand = np.asarray(errs_rand, float)
        errs_sym  = np.asarray(errs_sym , float)
        rand_mean.append(errs_rand.mean())
        sym_mean.append(errs_sym.mean())
        # Sample standard deviation across trials
        rand_std.append(errs_rand.std(ddof=1))
        sym_std.append(errs_sym.std(ddof=1))

    out = {
        'random_mean': rand_mean,
        'random_std':  rand_std,
        'symdiff_mean': sym_mean,
        'symdiff_std':  sym_std
    }
    return deltas, out



def plot_3x3_grid(deltas_dict, results_dict, alphas=(0.9, 0.5, 0.1),
                  shots_list=(None, 1_000_000, 10_000)):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(3, 3, figsize=(13, 10),
                             sharex='row', sharey='row')
    plt.subplots_adjust(wspace=0.05, hspace=0.28)

    row_titles = [
        r"No measurement noise: $M = \infty$",
        r"Measurement repetitions: $M = 10^6$ (1m)",
        r"Measurement repetitions: $M = 10^4$ (10k)"
    ]
    col_titles = [r"$\alpha=0.9$", r"$\alpha=0.5$", r"$\alpha=0.1$"]

    for i_row, shots in enumerate(shots_list):
        for j_col, alpha in enumerate(alphas):
            ax = axes[i_row, j_col]
            key = (alpha, shots)
            deltas = deltas_dict[key]
            res = results_dict[key]

            # Error bars show the sample standard deviation across trials.
            # Set both axes to log scale before plotting the error bars.
            ax.set_xscale('log'); ax.set_yscale('log')

            eb1 = ax.errorbar(
                deltas, res['random_mean'], yerr=res['random_std'],
                fmt='o-', capsize=2, elinewidth=1, lw=1.5, label="random SPAM error"
            )
            eb2 = ax.errorbar(
                deltas, res['symdiff_mean'], yerr=res['symdiff_std'],
                fmt='s-', capsize=2, elinewidth=1, lw=1.5, label=r"symmetric $\Delta_{\mathrm{SPAM}}$"
            )

            # Noise floor or reference slopes
            if shots is not None:
                ax.axhline(y=1/(alpha*np.sqrt(shots)), ls="--", c="black")
            else:
                xx = np.logspace(-5, -3.5, 100)
                yy1 = 5 * xx
                yy2 = 5 * xx**2
                ax.plot(xx, yy1, ls="-.", c="black", lw=1)
                ax.plot(xx, yy2, ls="-.", c="black", lw=1)
                # Label the reference slopes
                ax.text(xx[70], yy1[70]*1.8, r"$\sim\ \delta$", fontsize=12, color="black", rotation=25)
                ax.text(xx[70], yy2[70]*1.8, r"$\sim\ \delta^2$", fontsize=12, color="black", rotation=25)

            # Row and column titles
            if j_col != 1:
                ax.set_title(col_titles[j_col], fontsize=15, pad=10)
            else:
                title_text = f"{row_titles[i_row]}\n{col_titles[j_col]}"
                ax.set_title(title_text, fontsize=15, pad=15, linespacing=1.5)

            if j_col == 0:
                ax.set_ylabel("2-norm recovery error", fontsize=11)
            if i_row == len(shots_list) - 1:
                ax.set_xlabel(r"$\delta$", fontsize=11)

            # Optional grid
            # ax.grid(True, which='both', ls=':')

    # Show the legend in the top left panel.
    axes[0, 0].legend(loc='lower right', fontsize=12, frameon=True)

    plt.tight_layout()
    plt.savefig("pulse_learning_robust_unitary_tomography_errorbar.pdf",
                dpi=300, bbox_inches="tight", format="pdf")
    plt.close()




if __name__ == "__main__":
    alphas = (0.9, 0.5, 0.1)
    shots_list = (None, 1_000_000, 10_000)
    results_dict = {}
    deltas_dict = {}

    for alpha in alphas:
        for shots in shots_list:
            deltas, res = run_sweep_per_panel(alpha, shots, trials=30, seed=7, reuse_R=True)
            results_dict[(alpha, shots)] = res
            deltas_dict[(alpha, shots)] = deltas

    plot_3x3_grid(deltas_dict, results_dict, alphas, shots_list)
