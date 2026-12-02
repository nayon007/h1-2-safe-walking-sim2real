"""Spectral chatter test of the validation gate.

A policy can look perfect in its training simulator and still drive its legs in a bang-bang pattern (the action
flips sign every 20 ms control step) once the contact model, joint friction or actuator latency change. On a real
robot that is loud, heats the motors and can damage the gearboxes. The gate measures the share of leg action
power above 10 Hz while the robot walks in a second simulator with zero joint friction and 2 ms actuator latency
(the hardware minimum):

    rho_HF = int_{10 Hz}^{25 Hz} P_a(f) df / int_{0.2 Hz}^{25 Hz} P_a(f) df,   pass if rho_HF < 2 %

In our runs the policy with the best training curves had rho_HF = 40 % and was rejected; the deployed policies had
0.2-1.0 %.
"""

import numpy as np


def chatter_ratio(actions: np.ndarray, dt: float = 0.02, f_cut: float = 10.0, f_min: float = 0.2) -> float:
    """actions: (T, J) leg actions during steady walking, sampled every dt seconds."""
    x = actions - actions.mean(0)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    power = spec.sum(1)
    f = np.fft.rfftfreq(len(x), dt)
    return float(power[f > f_cut].sum() / power[f > f_min].sum())


def action_jerk(a_t, a_tm1, a_tm2):
    """Training-side counterpart: |a_t - 2 a_{t-1} + a_{t-2}|^2 costs a step-to-step sign flip 16x per joint,
    while a smooth gait costs almost nothing."""
    return ((a_t - 2 * a_tm1 + a_tm2) ** 2).sum(-1)
