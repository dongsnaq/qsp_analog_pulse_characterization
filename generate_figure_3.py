"""Generate Figure 3 and its plotted data."""
import numpy as np
import pandas as pd

from data import plot_main_figure_3 as plot
from src.dop853 import dop853
from src.pauli_utils import build_first_quadrant_midpoint_grid
from src.perturbation import perturb_and_window_pulse_fn
from src.pulse_signal import generate_noisy_unitaries
from src.qsp_phase_recovery import QSPPhaseRecoveryFromQuadrant
from src.signal_reconstruction import SignalReconstructor
from src.tomography import NoisyTomographySimulator


def pulse_definitions():
    return [(lambda t: t, "linear"), (lambda t: np.sin(2*np.pi*t), "sinusoidal"),
            (lambda t: (np.sin(2*np.pi*t) + np.sin(4*np.pi*t))/2, "biharmonic")]


def main():
    pert = np.loadtxt(plot.ROOT / "main_figure_3_pulse_perturbations.csv", delimiter=",", skiprows=1)
    pulses = [(fn, perturb_and_window_pulse_fn(fn, pert), name)
              for fn, name in pulse_definitions()]
    sims = [(f"delta_{delta}_M_{shots}", NoisyTomographySimulator(
        delta=delta, alpha=0.9, mode="random", shots=shots, seed=42))
        for delta, shots in [(0.01, 10_000), (0.001, 1_000_000)]]
    time = np.linspace(0, 1, 2000)
    frames = []
    for level in plot.LEVELS:
        for ideal, actual, name in pulses:
            u = dop853(actual, level * build_first_quadrant_midpoint_grid(level + 1))
            target = actual(time)
            for config, sim in sims:
                measured = generate_noisy_unitaries(u, sim)
                phases = QSPPhaseRecoveryFromQuadrant(measured, level).run()
                spline = SignalReconstructor(level, 1, phases[::-1]).build_evaluator(
                    route="differentiate-spline", bc="not-a-knot")
                estimate = spline(time)
                frames.append(pd.DataFrame(dict(pulse=name, noise_configuration=config,
                    L=level, t=time, ideal=ideal(time), actual=target, estimate=estimate,
                    error=estimate-target)))
    pd.concat(frames, ignore_index=True).to_csv(plot.DATA, index=False)
    plot.main()


if __name__ == "__main__":
    main()
