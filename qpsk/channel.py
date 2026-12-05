"""Channel: AWGN and impairments applied to the transmitted waveform (testing/measurement owner).

Every function documents the maths it implements, not just what the code does.

Units convention used throughout: time is measured in samples (sample spacing = 1), so energies
are sums of squared sample values and N0 is the noise power per unit bandwidth on that scale.
"""

import numpy as np


def signal_power(x):
    """Mean power per sample: P = mean(|x[n]|^2). Works for real or complex signals.

    Assumption: x is long enough that filter start-up and tail transients barely affect the mean.
    """
    return float(np.mean(np.abs(np.asarray(x)) ** 2))


def ebn0_to_n0(signal_pwr, ebn0_db, sps, bits_per_symbol, code_rate=1.0):
    """Noise density N0 that gives the requested Eb/N0 for a signal of known power.

    One symbol lasts `sps` samples, so the energy per symbol is   Es = P * sps.
    Each symbol carries bits_per_symbol * code_rate INFORMATION bits, so
        Eb = Es / (bits_per_symbol * code_rate)
        N0 = Eb / 10^(EbN0_dB / 10)
    code_rate < 1 (FEC) charges the redundancy to Eb: for rate 1/2, Es/N0 is 3 dB below Eb/N0.

    For a real passband signal s(t) = sqrt(2) Re{x(t) e^(j 2 pi fc t)}, P is the same as the complex
    baseband power, so the same formula applies to either representation.
    """
    es = signal_pwr * sps
    eb = es / (bits_per_symbol * code_rate)
    return eb / 10 ** (ebn0_db / 10)


def add_awgn(x, ebn0_db, sps, bits_per_symbol, rng, code_rate=1.0, signal_pwr=None):
    """Add white Gaussian noise to a waveform at a given Eb/N0 (per information bit).

    N0 comes from ebn0_to_n0. The noise per sample then depends on the representation:
      - complex baseband x: complex noise with variance N0 per sample, i.e. N0/2 on I and N0/2 on Q
      - real passband x:    real noise with variance N0/2 per sample
    Both are the discrete version of a two-sided noise PSD of N0/2 over the full simulation
    bandwidth (fs = 1 in sample units). The matched filter in the receiver removes the noise outside
    the signal band, which is why the oversampling factor `sps` does not change the final BER.

    x: real or complex 1-D array, `sps` samples per symbol.
    rng: np.random.Generator (pass one seeded from config.SEED for reproducibility).
    signal_pwr: optional known power; by default it is measured from x with signal_power(x).
    Returns (noisy waveform, N0).
    """
    x = np.asarray(x)
    p = signal_power(x) if signal_pwr is None else signal_pwr
    n0 = ebn0_to_n0(p, ebn0_db, sps, bits_per_symbol, code_rate)
    if np.iscomplexobj(x):
        noise = np.sqrt(n0 / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    else:
        noise = np.sqrt(n0 / 2) * rng.standard_normal(x.shape)
    return x + noise, n0
