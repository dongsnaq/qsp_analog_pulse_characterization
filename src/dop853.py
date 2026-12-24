import numpy as np
from scipy.integrate import solve_ivp


def dop853(pulse, omega, rtol=1e-11):
    """Compute endpoint propagators on [0, 1] for the supplied amplitudes."""
    # T=1. Integrate the first SU(2) column for all drive strengths together.
    count = len(omega)
    initial = np.r_[np.ones(count, complex), np.zeros(count, complex)]

    def rhs(t, state):
        a, b = state.reshape(2, count)
        phase = np.exp(1j * pulse(t))
        return -1j * np.r_[omega * phase.conjugate() * b, omega * phase * a]

    sol = solve_ivp(rhs, (0, 1), initial, method="DOP853", rtol=rtol,
                    atol=rtol * 0.01, t_eval=[1])
    if not sol.success:
        raise RuntimeError(sol.message)
    a, b = sol.y[:, -1].reshape(2, count)
    return np.array([[a, -b.conj()], [b, a.conj()]]).transpose(2, 0, 1)
