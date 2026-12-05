"""Tests for qpsk/metrics.py.

The Monte Carlo test uses a minimal symbol-level QPSK link written here (not qpsk/tx.py or rx.py),
so the metrics can be validated independently of the encoder and decoder.
"""

import numpy as np
import pytest

from qpsk import config, metrics


# --- minimal independent QPSK link (symbol level, no pulse shaping) -----------------------------
def _map_qpsk(bits):
    """Contract mapping: first bit -> sign of I, second -> sign of Q, 0 -> +, unit symbol energy."""
    b = bits.reshape(-1, 2)
    return ((1 - 2 * b[:, 0]) + 1j * (1 - 2 * b[:, 1])) / np.sqrt(2)


def _demap_qpsk(z):
    return np.column_stack([z.real < 0, z.imag < 0]).astype(np.int8).ravel()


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
