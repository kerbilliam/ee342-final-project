"""Measurements: BER, SER, EVM, confidence intervals and theory curves (testing/measurement owner).

Every function documents the maths it implements, not just what the code does.
"""

import numpy as np
from scipy import special, stats


def count_bit_errors(tx_bits, rx_bits):
    """Number of positions where the received bit differs from the transmitted bit.

    errors = sum_i [tx_i != rx_i]

    tx_bits, rx_bits: 1-D arrays of 0/1, same length (the receiver must return aligned bits).
    Returns an int.
    """
    tx_bits, rx_bits = np.asarray(tx_bits), np.asarray(rx_bits)
    if tx_bits.shape != rx_bits.shape:
        raise ValueError(
            f"length mismatch: {tx_bits.shape} vs {rx_bits.shape} (check delay alignment)"
        )
    return int(np.count_nonzero(tx_bits != rx_bits))


def bit_error_rate(tx_bits, rx_bits):
    """Measured bit error rate: BER = errors / number of bits compared."""
    return count_bit_errors(tx_bits, rx_bits) / len(tx_bits)


def symbol_error_rate(tx_bits, rx_bits, bits_per_symbol):
    """Measured symbol error rate.

    Bits are grouped into symbols of `bits_per_symbol` bits; a symbol is wrong if any of its bits is
    wrong. SER = wrong symbols / symbols. For Gray-coded QPSK at high SNR, SER is about 2 * BER,
    because most symbol errors flip exactly one of the two bits.
    """
    tx = np.asarray(tx_bits).reshape(-1, bits_per_symbol)
    rx = np.asarray(rx_bits).reshape(-1, bits_per_symbol)
    return float(np.mean(np.any(tx != rx, axis=1)))


def ber_confidence_interval(errors, n_bits, confidence=0.95):
    """Exact (Clopper-Pearson) confidence interval for the true BER, given `errors` in `n_bits`.

    Each bit is modelled as an independent trial that fails with the true probability p, so the error
    count is Binomial(n_bits, p). The interval [lo, hi] contains p with at least `confidence`
    probability. Bounds come from the beta distribution (the exact inverse of the binomial tail):
        lo = Beta^-1(alpha/2;   k,   n-k+1)   (0 if k = 0)
        hi = Beta^-1(1-alpha/2; k+1, n-k)     (1 if k = n)
    with alpha = 1 - confidence.

    Why it matters: with zero errors the BER is NOT zero. For k = 0 the 95% one-sided bound is about
    3/n ("rule of three"); the two-sided upper bound computed here is about 3.7/n.

    Returns (lo, hi) as floats.
    """
    k, n = int(errors), int(n_bits)
    if not 0 <= k <= n or n <= 0:
        raise ValueError(f"need 0 <= errors <= n_bits and n_bits > 0, got {k}, {n}")
    alpha = 1 - confidence
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def format_ber(errors, n_bits, confidence=0.95):
    """Human-readable BER: the estimate with its interval, or an upper bound when there are no errors."""
    lo, hi = ber_confidence_interval(errors, n_bits, confidence)
    if errors == 0:
        return f"< {hi:.1e} (0 errors in {n_bits} bits, {confidence:.0%} bound)"
    return f"{errors / n_bits:.3e} [{lo:.2e}, {hi:.2e}] ({errors} errors)"


def ber_theory_qpsk(ebn0_db):
    """Theoretical BER of Gray-coded QPSK in AWGN with an ideal coherent receiver.

    Pb = Q(sqrt(2 Eb/N0)) = 0.5 * erfc(sqrt(Eb/N0)), with Eb/N0 converted from dB to linear.
    Same as BPSK: I and Q are independent BPSK channels, each carrying one bit.
    """
    ebn0 = 10 ** (np.asarray(ebn0_db, dtype=float) / 10)
    return 0.5 * special.erfc(np.sqrt(ebn0))


def ebn0_db_for_ber_qpsk(target_ber):
    """Inverse of ber_theory_qpsk: the Eb/N0 [dB] at which theory gives `target_ber`.

    From 0.5 * erfc(sqrt(x)) = Pb  =>  x = erfcinv(2 Pb)^2.
    Example: Pb = 1e-9 gives about 12.55 dB.
    """
    return 10 * np.log10(special.erfcinv(2 * np.asarray(target_ber, dtype=float)) ** 2)


def evm_rms(received, reference):
    """RMS error vector magnitude, as a fraction of the reference RMS amplitude.

    EVM = sqrt( mean |r_k - s_k|^2 / mean |s_k|^2 )
    received: complex samples at the decision point (one per symbol, already scaled to the
    constellation); reference: the transmitted ideal symbols. Multiply by 100 for percent.
    For AWGN only, EVM^2 is about 1 / (Es/N0), so it doubles as a direct SNR measurement.
    """
    r, s = np.asarray(received), np.asarray(reference)
    return float(np.sqrt(np.mean(np.abs(r - s) ** 2) / np.mean(np.abs(s) ** 2)))
