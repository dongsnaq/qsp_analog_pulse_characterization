"""Noise-free reconstruction at L and 2L. Run: python example_richardson.py --level 10"""
import argparse

import numpy as np

from src.pulse_signal import Pulse_Signal, generate_true_unitaries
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, default=10, help="Coarse resolution L")
    L = parser.parse_args().level
    T = 1.0
    if L < 5:
        parser.error("Use L >= 5 for the refined midpoint reconstruction.")
    t = np.linspace(0, T, 2001)
    pulse = Pulse_Signal(lambda s: np.sin(3 * np.pi * s), T)

    def recover(level):
        samples = generate_true_unitaries(pulse, level + 1, level,
                                         n_rk4_per_segment=max(3000, 10 * level))
        return QSPPhaseRecoveryFromQuadrant(samples, level).run()

    coarse, fine = recover(L), recover(2 * L)
    for refined in (False, True):
        estimate = richardson_reconstruction(coarse, fine, T, t, avg_to_point=refined)
        error = np.abs(estimate - pulse.signal(t))
        interior = (t >= 0.1*T) & (t <= 0.9*T)
        print("refined" if refined else "direct", error.max(), error[interior].max())
