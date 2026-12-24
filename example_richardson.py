"""Generate Figure 2, or use --level L to run one Richardson reconstruction."""
import argparse

import numpy as np

from functools import lru_cache

from data import plot_main_figure_2 as plot
from src.dop853 import dop853
from src.pauli_utils import build_first_quadrant_midpoint_grid
from src.qsp_phase_recovery import QSPPhaseRecoveryFromQuadrant
from src.signal_reconstruction import SignalReconstructor


def richardson_reconstruction(coarse_phases, fine_phases, T, t, **spline_options):
    """Combine independent QSP recovery outputs on a common time grid."""
    if len(fine_phases) != 2 * len(coarse_phases):
        raise ValueError("Expected phase sequences of lengths L and 2L.")

    def reconstruct(phases):
        recon = SignalReconstructor(len(phases), T, phases[::-1])
        return recon.midpoint_direct_spline(**spline_options)(t)

    return 2 * reconstruct(fine_phases) - reconstruct(coarse_phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, help="Run only this coarse level and print the errors.")
    level = parser.parse_args().level
    if level is not None and level < 5:
        parser.error("Use L >= 5 for the refined midpoint reconstruction.")
    levels = [level] if level is not None else [10, 15, 20, 24, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200]
    t = np.linspace(0, 1, 2001)
    interior = (t >= 0.1) & (t <= 0.9)

    def pulse(t):
        return np.sin(3 * np.pi * t)

    @lru_cache(None)
    def recover(n):
        omega = n * build_first_quadrant_midpoint_grid(n + 1)
        return QSPPhaseRecoveryFromQuadrant(dop853(pulse, omega), n).run()

    rows = []
    for n in levels:
        row = [n]
        for refined in (False, True):
            estimate = richardson_reconstruction(recover(n), recover(2*n), 1, t, avg_to_point=refined)
            error = np.abs(estimate - pulse(t))
            row.extend([error.max(), error[interior].max()])
            if level is not None:
                print("refined" if refined else "direct", *row[-2:])
        rows.append(row)
    if level is None:
        np.savetxt(plot.DATA, rows, delimiter=",", fmt=["%d"] + ["%.12g"] * 4,
                   header="L,direct_overall,direct_interior,refined_overall,refined_interior", comments="")
        plot.main()


if __name__ == "__main__":
    main()
