"""Supplementary Fig. 1. From trajectory_learning.ipynb, generator-error cells 74 and 75 (zero-based)."""

import numpy as np
import scipy.integrate
import scipy.linalg
import matplotlib.pyplot as plt

paulix = np.array([[0, 1], [1, 0]], dtype = complex)
pauliy = np.array([[0, -1j], [1j, 0]], dtype = complex)
pauliz = np.array([[1, 0], [0, -1]], dtype = complex)
paulii = np.array([[1, 0], [0, 1]], dtype = complex)

def sigma_phi(phi: float):
    return np.cos(phi) * paulix + np.sin(phi) * pauliy

def Lipschitz_signal(t: float, L_const: float):
    return np.sin(np.pi * L_const * t)

def rk4_integrate(f, t0, t1, n):
    h = (t1 - t0) / n
    u = paulii
    for i in range(n):
        t = t0 + i * h
        k1 = h * f(u, t)
        k2 = h * f(u + k1 / 2, t + h / 2)
        k3 = h * f(u + k2 / 2, t + h / 2)
        k4 = h * f(u + k3, t + h)
        u = u + (k1 + 2*k2 + 2*k3 + k4) / 6
    return u

def Hamiltonian(t, h, L_const, blowup_constant = True):
    if blowup_constant:
        omega = 1 / h
    else:
        omega = 1
    return omega * sigma_phi(Lipschitz_signal(t, L_const))

def Hamiltonian_integrator_first(L_const: float, h: float, blowup_constant = True, t0: float = 0, generator: bool = False):
    if blowup_constant:
        omega = 1 / h
    else:
        omega = 1
    int_cos = scipy.integrate.quad(lambda t: np.cos(Lipschitz_signal(t, L_const)), t0, t0 + h)[0]
    int_sin = scipy.integrate.quad(lambda t: np.sin(Lipschitz_signal(t, L_const)), t0, t0 + h)[0]
    gen = omega * (int_cos * paulix + int_sin * pauliy)
    if generator:
        return 1j * gen
    else:
        return scipy.linalg.expm(1j * gen)

def Hamiltonian_integrator_rk4(L_const: float, h: float, blowup_constant = True, t0: float = 0, n = 10_000, generator: bool = False):
    def _f(u, t):
        return 1j * Hamiltonian(t, h, L_const, blowup_constant) @ u
    ret = rk4_integrate(_f, t0, t0 + h, n)
    if generator:
        return scipy.linalg.logm(ret)
    else:
        return ret

plt.figure()
blowup_constant = False
N = 20
h_list = np.logspace(-3, -1, N)
err_list = np.zeros((2, N), dtype = float)
L_const = 5

for i in range(N):
    h = h_list[i]
    int_1st = Hamiltonian_integrator_first(L_const, h, blowup_constant, generator=True)
    int_rk4 = Hamiltonian_integrator_rk4(L_const, h, blowup_constant, generator=True)
    err_list[0, i] = np.abs(int_1st[0, 1] - int_rk4[0, 1])
    err_list[1, i] = np.abs(int_1st[0, 0] - int_rk4[0, 0])

plt.plot(h_list, err_list[0, :], "o-", label = r"$\Omega_3 + \Omega_5 + \cdots$")
plt.plot(h_list, err_list[1, :], "o-", label = r"$\Omega_2 + \Omega_4 + \cdots$")
# plt.plot(h_list, h_list, "--", label = "O(h)")
# plt.plot(h_list, h_list ** 2, "--", label = "O(h^2)")
plt.plot(h_list, h_list ** 3, "--", label = "O(h^3)")
# plt.plot(h_list, h_list ** 4, "--", label = "O(h^4)")
plt.plot(h_list, h_list ** 5, "--", label = "O(h^5)")
plt.xscale("log")
plt.yscale("log")
plt.legend(loc = "best")
plt.xlabel(r"$h$")
plt.ylabel("error")
plt.savefig("local_truncation_error_omega_1.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure()
blowup_constant = True
N = 20
h_list = np.logspace(-5, -1, N)
err_list = np.zeros((2, N), dtype = float)
L_const = 5

for i in range(N):
    h = h_list[i]
    int_1st = Hamiltonian_integrator_first(L_const, h, blowup_constant, generator=True)
    int_rk4 = Hamiltonian_integrator_rk4(L_const, h, blowup_constant, generator=True)
    err_list[0, i] = np.abs(int_1st[0, 1] - int_rk4[0, 1])
    err_list[1, i] = np.abs(int_1st[0, 0] - int_rk4[0, 0])

plt.plot(h_list, err_list[0, :], "o-", label = r"$\Omega_3 + \Omega_5 + \cdots$")
plt.plot(h_list, err_list[1, :], "o-", label = r"$\Omega_2 + \Omega_4 + \cdots$")
plt.plot(h_list, h_list, "--", label = "O(h)")
plt.plot(h_list, h_list ** 2, "--", label = "O(h^2)")
plt.xscale("log")
plt.yscale("log")
plt.legend(loc = "best")
plt.xlabel(r"$h$")
plt.ylabel("error")
plt.savefig("local_truncation_error_omega_h.png", dpi=150, bbox_inches="tight")
plt.close()
