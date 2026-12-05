"""Tests for qpsk/channel.py: the noise power is checked directly, then end to end through an
oversampled RRC link (complex baseband and real passband), where the BER must match theory."""

import numpy as np
import pytest

from qpsk import channel, config, metrics
from tests.helpers import demap_qpsk, map_qpsk, matched_filter_samples, rrc_taps, shape


def test_ebn0_to_n0_hand_example():
    # P = 1/8 at 8 sps -> Es = 1; QPSK -> Eb = 0.5; Eb/N0 = 0 dB -> N0 = 0.5
    assert channel.ebn0_to_n0(1 / 8, 0, sps=8, bits_per_symbol=2) == pytest.approx(0.5)
    # rate-1/2 code: Eb doubles, so N0 doubles at the same Eb/N0
    assert channel.ebn0_to_n0(1 / 8, 0, 8, 2, code_rate=0.5) == pytest.approx(1.0)


@pytest.mark.parametrize("complex_signal", [True, False])
def test_added_noise_has_the_intended_power(complex_signal):
    rng = np.random.default_rng(config.SEED)
    x = rng.standard_normal(500_000) + (1j * rng.standard_normal(500_000) if complex_signal else 0)
    y, n0 = channel.add_awgn(x, ebn0_db=3, sps=8, bits_per_symbol=2, rng=rng)
    expected = n0 if complex_signal else n0 / 2
    assert np.var(y - x) == pytest.approx(expected, rel=0.01)
    if complex_signal:  # split evenly between I and Q
        assert np.var((y - x).real) == pytest.approx(n0 / 2, rel=0.01)


def test_same_seed_same_noise():
    x = np.ones(1000, complex)
    a, _ = channel.add_awgn(x, 5, 8, 2, np.random.default_rng(config.SEED))
    b, _ = channel.add_awgn(x, 5, 8, 2, np.random.default_rng(config.SEED))
    assert np.array_equal(a, b)


def _run_link(ebn0_db, sps, passband, n_bits=200_000):
    """Bits -> QPSK -> RRC at `sps` -> (optional upconversion) -> AWGN -> MF -> decisions."""
    rng = np.random.default_rng(config.SEED)
    bits = rng.integers(0, 2, n_bits).astype(np.int8)
    h = rrc_taps(config.BETA, config.SPAN, sps)
    x = shape(map_qpsk(bits), h, sps)
    n = np.arange(len(x))
    if passband:  # carrier at a quarter of the sample rate, far outside the signal band
        lo = np.exp(2j * np.pi * 0.25 * n)
        s = np.sqrt(2) * np.real(x * lo)
        r, _ = channel.add_awgn(s, ebn0_db, sps, 2, rng)
        rb = np.sqrt(2) * r * np.conj(lo)  # back to baseband; the 2fc image is removed by the MF
    else:
        rb, _ = channel.add_awgn(x, ebn0_db, sps, 2, rng)
    z = matched_filter_samples(rb, h, sps, len(bits) // 2)
    return metrics.count_bit_errors(bits, demap_qpsk(z)), n_bits


@pytest.mark.parametrize("passband", [False, True])
@pytest.mark.parametrize("ebn0_db", [2, 5])
def test_oversampled_link_matches_theory(ebn0_db, passband):
    errors, n = _run_link(ebn0_db, sps=16, passband=passband)
    lo, hi = metrics.ber_confidence_interval(errors, n, confidence=0.999)
    assert lo <= metrics.ber_theory_qpsk(ebn0_db) <= hi


def test_ber_does_not_depend_on_oversampling():
    """Changing sps changes the noise per sample, but N0 (and so the BER) must stay the same."""
    errors = [_run_link(3, sps, passband=False)[0] for sps in (4, 8, 16)]
    assert max(errors) - min(errors) < 6 * np.sqrt(np.mean(errors))  # within random spread
