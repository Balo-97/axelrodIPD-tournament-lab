"""Signal views of the agent's matches: z-transforms, poles, Laplace, spectra.

Notation: r_t is the agent's payoff on move t = 0, 1, 2, ... and p the chance a
match ends after any move, gamma = 1 - p.

z-transform   R(z) = sum_t r_t z^-t.
Value         With a random end, the expected payoff of a match is
              sum_t gamma^t r_t = R(1 / gamma). In points per turn that is
              (1 - gamma) R(1 / gamma), which is what the agent's Q-values
              estimate from each state.
Markov model  The joint move pair s_t in {CC, CD, DC, DD} (agent first) is
              fitted as a Markov chain M. Expected payoffs E[r_t] = r . pi_t
              with pi_{t+1} = M^T pi_t have z-transform z r^T (zI - M^T)^-1 pi_0,
              a rational function whose poles are the eigenvalues of M.
Laplace       For the piecewise-constant reward signal r(t) = r_n on [n, n+1),
              L{r}(s) = (1 - e^-s) / s * R(e^s). Stopping at exponential rate s
              gives the per-turn value s L{r}(s), equal to the z-domain value at
              s = -ln(gamma). z = e^s maps the s-plane onto the z-plane, so a
              pole at z = lambda sits at s = ln(lambda).
Spectrum      Periodogram of the mean-removed cooperation sequence on the unit
              circle z = e^(i omega): echoes show at omega = pi and period-k
              cycles at 2 pi / k.
"""

import numpy as np
from scipy import signal

STATES = ("CC", "CD", "DC", "DD")


def z_transform(rewards, z):
    """R(z) = sum_t r_t z^-t for each z (real or complex)."""
    rewards = np.asarray(rewards, dtype=float)
    z = np.atleast_1d(np.asarray(z))
    exponents = -np.arange(len(rewards))
    return np.power(z[:, None], exponents[None, :]) @ rewards


def value_per_turn(rewards, gamma):
    """(1 - gamma) R(1 / gamma): the discounted payoff in points per turn."""
    gamma = np.atleast_1d(np.asarray(gamma, dtype=float))
    return (1 - gamma) * z_transform(rewards, 1 / gamma).real


def laplace_value(rewards, s):
    """s L{r}(s) = (1 - e^-s) R(e^s): the per-turn value under exponential stopping at rate s."""
    s = np.atleast_1d(np.asarray(s, dtype=float))
    return (1 - np.exp(-s)) * z_transform(rewards, np.exp(s)).real


def joint_codes(a, b):
    """Move pairs as 0..3 for CC, CD, DC, DD, the agent's move first (C = 0, D = 1)."""
    return 2 * np.asarray(a, dtype=int) + np.asarray(b, dtype=int)


def fit_markov(sequences):
    """Transition matrix over the joint states a matchup actually reached.

    Returns (M, states): M is row-stochastic over `states`, the indices into
    STATES that appear in play. A state that is only ever the last of a match
    is treated as absorbing.
    """
    counts = np.zeros((4, 4))
    seen = np.zeros(4, dtype=bool)
    for codes in sequences:
        codes = np.asarray(codes)
        seen[codes] = True
        np.add.at(counts, (codes[:-1], codes[1:]), 1)
    states = np.flatnonzero(seen)
    sub = counts[np.ix_(states, states)]
    for i in range(len(states)):
        if sub[i].sum() == 0:
            sub[i, i] = 1
    return sub / sub.sum(axis=1, keepdims=True), states


def matchup_system(sequences, payoff=(3, 0, 5, 1)):
    """Poles and zeros of the matchup's expected-payoff transfer function.

    Y(z) = z r^T (zI - M^T)^-1 pi_0, with pi_0 the observed distribution of the
    first move pair and r the agent's payoff in each joint state.
    """
    M, states = fit_markov(sequences)
    first = np.zeros(len(states))
    for codes in sequences:
        first[np.searchsorted(states, codes[0])] += 1
    pi0 = first / first.sum()
    r = np.asarray(payoff, dtype=float)[states]
    poles = np.linalg.eigvals(M.T)
    if len(states) == 1:
        zeros = np.array([0.0])
    else:
        num, _ = signal.ss2tf(M.T, pi0[:, None], r[None, :], np.zeros((1, 1)))
        num = np.trim_zeros(num[0], "f")
        zeros = np.concatenate([np.roots(num) if len(num) > 1 else [], [0.0]])
    return {"M": M, "states": [STATES[i] for i in states], "pi0": pi0, "poles": poles, "zeros": zeros}


def s_plane(z_points):
    """s = ln z (principal branch); points at z = 0 map to -inf and are dropped."""
    z_points = np.asarray(z_points, dtype=complex)
    keep = np.abs(z_points) > 1e-12
    return np.log(z_points[keep])


def spectrum(moves):
    """Periodogram of a mean-removed cooperation sequence (C = 1), omega in [0, pi]."""
    x = 1.0 - np.asarray(moves, dtype=float)  # moves are 0 for C, 1 for D
    x = x - x.mean()
    power = np.abs(np.fft.rfft(x)) ** 2 / max(1, len(x))
    omega = 2 * np.pi * np.arange(len(power)) / max(1, len(x))
    return omega, power
