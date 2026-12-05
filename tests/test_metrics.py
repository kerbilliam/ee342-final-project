"""Tests for qpsk/metrics.py.

The Monte Carlo test uses a minimal symbol-level QPSK link from tests/helpers.py (not qpsk/tx.py or rx.py),
so the metrics can be validated independently of the encoder and decoder.
"""

import numpy as np
import pytest
from scipy import stats

from qpsk import config, metrics
from tests.helpers import demap_qpsk as _demap_qpsk
from tests.helpers import map_qpsk as _map_qpsk


def _awgn_symbols(symbols, ebn0_db, rng):
    """Es = 1, Eb = Es / 2, N0 = Eb / (Eb/N0); complex noise variance N0 (N0/2 per component)."""
    n0 = 0.5 / 10 ** (ebn0_db / 10)
    noise = np.sqrt(n0 / 2) * (
        rng.standard_normal(len(symbols)) + 1j * rng.standard_normal(len(symbols))
    )
    return symbols + noise


# --- counting -----------------------------------------------------------------------------------
def test_count_bit_errors():
    assert metrics.count_bit_errors([0, 1, 1, 0], [0, 1, 1, 0]) == 0
    assert metrics.count_bit_errors([0, 1, 1, 0], [1, 1, 0, 0]) == 2


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.count_bit_errors([0, 1, 1, 0], [0, 1, 1])


def test_symbol_error_rate():
    tx = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    rx = np.array([0, 1, 1, 1, 1, 0, 1, 0])  # symbols 1 and 3 wrong (3 bit errors)
    assert metrics.symbol_error_rate(tx, rx, 2) == 0.5
    assert metrics.bit_error_rate(tx, rx) == 3 / 8


# --- confidence intervals -----------------------------------------------------------------------
def test_zero_errors_gives_upper_bound_not_zero():
    lo, hi = metrics.ber_confidence_interval(0, 1_000_000)
    assert lo == 0.0
    assert 3e-6 < hi < 4e-6  # two-sided 95% bound is about 3.69/n


def test_interval_contains_estimate():
    lo, hi = metrics.ber_confidence_interval(500, 100_000)
    assert lo < 500 / 100_000 < hi


def test_zero_error_upper_bound_rule_of_three():
    # Hand-checkable: n = 1000 -> 1 - 0.05**(1/1000) = 2.99125e-3
    assert metrics.zero_error_upper_bound(1000) == pytest.approx(2.99125e-3, rel=1e-5)
    # Large n: about -ln(0.05)/n = 2.9957/n
    assert metrics.zero_error_upper_bound(10**10) == pytest.approx(2.9957e-10, rel=1e-4)


@pytest.mark.parametrize("c", [0.95, 0.99])
@pytest.mark.parametrize("n", [100, 1000, 5000, 100_000])
def test_zero_error_upper_bound_definition(n, c):
    """At the bound p, the chance of n error-free bits, (1 - p)^n, is exactly 1 - confidence.

    This is the coverage property of the one-sided bound, stated exactly: if the true BER is above
    the bound, a zero-error run is rarer than 1 - confidence. It replaces an earlier simulated
    coverage test (20000 seeded binomial draws checked against 5 % +- 0.5 %), which only estimated
    the same number. The n values include those the simulation used (100, 1000, 100000).
    """
    p = metrics.zero_error_upper_bound(n, c)
    assert (1 - p) ** n == pytest.approx(1 - c)


def test_zero_error_bound_is_tighter_than_two_sided():
    # One-sided bound (~3.0/n) is below the two-sided Clopper-Pearson upper limit (~3.7/n)
    _, hi_two_sided = metrics.ber_confidence_interval(0, 1000)
    assert metrics.zero_error_upper_bound(1000) < hi_two_sided


def test_zero_error_upper_bound_rejects_bad_input():
    with pytest.raises(ValueError):
        metrics.zero_error_upper_bound(0)
    with pytest.raises(ValueError):
        metrics.zero_error_upper_bound(1000, confidence=1.0)


def test_bits_needed_for_zero_error_claim():
    assert metrics.bits_needed_for_zero_error_claim(1e-9) == pytest.approx(2.9957e9, rel=1e-4)
    # Round trip: that many error-free bits gives a bound at (just below) the target
    n = int(np.ceil(metrics.bits_needed_for_zero_error_claim(1e-6, 0.99)))
    assert metrics.zero_error_upper_bound(n, 0.99) <= 1e-6
    assert metrics.zero_error_upper_bound(n, 0.99) == pytest.approx(1e-6, rel=1e-5)
    with pytest.raises(ValueError):
        metrics.bits_needed_for_zero_error_claim(0)


# Cross-check against scipy's independent exact (Clopper-Pearson) implementation.
# Grid covers the edges k = 0 and k = n, small n (where discreteness matters) and large n.
_CI_GRID = [
    (k, n)
    for n in (1, 2, 10, 100, 1000, 1_000_000)
    for k in sorted({0, 1, n // 2, n - 1, n})
    if 0 <= k <= n
]


@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.999])
@pytest.mark.parametrize(("k", "n"), _CI_GRID)
def test_interval_matches_scipy_exact(k, n, confidence):
    ref = stats.binomtest(k, n).proportion_ci(confidence_level=confidence, method="exact")
    lo, hi = metrics.ber_confidence_interval(k, n, confidence)
    assert lo == pytest.approx(ref.low, rel=1e-9, abs=1e-300)
    assert hi == pytest.approx(ref.high, rel=1e-9, abs=1e-300)


@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.999])
@pytest.mark.parametrize("n", [1, 2, 10, 1000, 1_000_000, 10**10])
def test_zero_error_bound_matches_scipy_one_sided(n, confidence):
    # Our bound is the one-sided ("less") exact upper limit for k = 0.
    ref = stats.binomtest(0, n, alternative="less").proportion_ci(
        confidence_level=confidence, method="exact"
    )
    assert metrics.zero_error_upper_bound(n, confidence) == pytest.approx(ref.high, rel=1e-9)


@pytest.mark.parametrize("n", [100, 1000])
@pytest.mark.parametrize("p", [0.001, 0.01, 0.1, 0.5])
def test_interval_coverage(p, n):
    """The 95% interval contains the true BER p with probability at least 0.95, computed exactly.

    If the true BER is p, the error count k is Binomial(n, p). The interval built from k covers p
    with probability
        coverage(p) = sum_{k=0..n} binom.pmf(k, n, p) * [lo(k) <= p <= hi(k)]
    Clopper-Pearson guarantees coverage(p) >= 0.95 for every p (it is conservative, so usually above).

    This replaces an earlier simulated version (2000 seeded binomial draws, threshold 94 %): the
    simulation only estimated this sum, needed slack for sampling noise, and needed its own seed,
    an exception to the config.SEED rule. The exact sum has no randomness, so the threshold can be
    the full 0.95. p = 0.5 adds the case where k is far from the edges; n = 100 adds a small n.
    """
    k = np.arange(n + 1)
    bounds = np.array([metrics.ber_confidence_interval(ki, n, 0.95) for ki in k])
    covers = (bounds[:, 0] <= p) & (p <= bounds[:, 1])
    coverage = float(np.sum(stats.binom.pmf(k, n, p) * covers))
    assert coverage >= 0.95, f"coverage {coverage:.4f} for p = {p}, n = {n}"


def test_format_ber_uses_one_sided_bound_for_zero_errors():
    assert metrics.format_ber(0, 1000).startswith("< 3.0e-03")
    assert metrics.format_ber(3, 1000).startswith("3.000e-03 [6.19e-04, 8.74e-03]")


# --- theory -------------------------------------------------------------------------------------
def test_theory_known_values():
    # Hand-checkable: Eb/N0 = 0 dB -> 0.5*erfc(1) = 0.0786496
    assert metrics.ber_theory_qpsk(0) == pytest.approx(0.0786496, rel=1e-5)
    # Values printed by the reference script (reference/README.md)
    assert metrics.ber_theory_qpsk([1, 2, 3, 4]) == pytest.approx(
        [5.628e-2, 3.751e-2, 2.288e-2, 1.250e-2], rel=1e-3
    )


def test_theory_inverse():
    assert metrics.ebn0_db_for_ber_qpsk(1e-9) == pytest.approx(12.55, abs=0.01)
    assert metrics.ber_theory_qpsk(metrics.ebn0_db_for_ber_qpsk(1e-5)) == pytest.approx(1e-5)


# --- end to end: simulated BER must agree with theory -------------------------------------------
@pytest.mark.parametrize("ebn0_db", [0, 2, 4, 6])
def test_simulated_ber_matches_theory(ebn0_db):
    rng = np.random.default_rng(config.SEED)
    bits = rng.integers(0, 2, 400_000).astype(np.int8)
    rx_bits = _demap_qpsk(_awgn_symbols(_map_qpsk(bits), ebn0_db, rng))
    errors = metrics.count_bit_errors(bits, rx_bits)
    lo, hi = metrics.ber_confidence_interval(errors, len(bits), confidence=0.999)
    assert lo <= metrics.ber_theory_qpsk(ebn0_db) <= hi


def test_noiseless_round_trip_is_error_free():
    bits = np.random.default_rng(config.SEED).integers(0, 2, 10_000).astype(np.int8)
    assert metrics.count_bit_errors(bits, _demap_qpsk(_map_qpsk(bits))) == 0


def test_evm_matches_snr():
    rng = np.random.default_rng(config.SEED)
    s = _map_qpsk(rng.integers(0, 2, 200_000).astype(np.int8))
    r = _awgn_symbols(s, 10, rng)  # Eb/N0 = 10 dB -> Es/N0 = 13.01 dB
    esn0 = 2 * 10 ** (10 / 10)
    assert metrics.evm_rms(r, s) == pytest.approx(1 / np.sqrt(esn0), rel=0.01)
