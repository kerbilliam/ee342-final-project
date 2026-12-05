"""Minimal, independent QPSK link pieces used only by tests and temporary experiments.

They follow the interface contract in CLAUDE.md but are deliberately separate from qpsk/tx.py and
qpsk/rx.py, so channel and metrics code can be validated before (and independently of) the real
encoder and decoder. Once tx.py and rx.py exist, they are checked against these as well.
"""

import numpy as np


def map_qpsk(bits):
    """Contract mapping: first bit -> sign of I, second -> sign of Q, 0 -> +, unit symbol energy."""
    b = np.asarray(bits).reshape(-1, 2)
    return ((1 - 2 * b[:, 0]) + 1j * (1 - 2 * b[:, 1])) / np.sqrt(2)


def demap_qpsk(z):
    """Hard decisions: sign of I gives the first bit, sign of Q the second."""
    return np.column_stack([z.real < 0, z.imag < 0]).astype(np.int8).ravel()


def rrc_taps(beta, span, sps):
    """Root-raised-cosine FIR with span*sps + 1 taps, normalised to unit energy.

    h(t) = [sin(pi t (1-b)) + 4 b t cos(pi t (1+b))] / [pi t (1 - (4 b t)^2)], t in symbol periods,
    with the standard limits at t = 0 and |t| = 1/(4b). Same formula as the reference script.
    """
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.empty_like(t)
    t0 = np.isclose(t, 0)
    tb = np.isclose(np.abs(t), 1 / (4 * beta))
    tr = ~(t0 | tb)
    h[t0] = 1 - beta + 4 * beta / np.pi
    h[tb] = (beta / np.sqrt(2)) * (
        (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
    )
    x = t[tr]
    h[tr] = (np.sin(np.pi * x * (1 - beta)) + 4 * beta * x * np.cos(np.pi * x * (1 + beta))) / (
        np.pi * x * (1 - (4 * beta * x) ** 2)
    )
    return h / np.sqrt(np.sum(h**2))


def shape(symbols, h, sps):
    """Upsample by sps (insert sps-1 zeros) and filter: x[n] = sum_k a_k h[n - k sps]."""
    up = np.zeros(len(symbols) * sps, complex)
    up[::sps] = symbols
    return np.convolve(up, h)


def matched_filter_samples(r, h, sps, n_symbols):
    """Filter with the same RRC (matched filter) and take one sample per symbol at the pulse peaks.

    Each RRC adds (len(h) - 1) / 2 samples of delay, so symbol k peaks at k*sps + (len(h) - 1).
    With unit-energy h and unit-energy symbols, the peak equals the transmitted symbol.
    """
    y = np.convolve(r, h)
    return y[(len(h) - 1) + sps * np.arange(n_symbols)]
