#!/usr/bin/env python3
"""
qpsk_link_sim.py - QPSK link simulation, uncoded and with rate-1/2 FEC.

Part 1  Uncoded QPSK. Gray mapping, RRC pulse shaping and upconversion to a 10 MHz carrier,
        generated in blocks with the filter state and carrier phase carried across block
        boundaries. AWGN is added on the 64 samples/symbol "analog" grid. An analog I/Q
        front end (downconversion + anti-aliasing LPF) feeds ADCs at 1, 2 and 4 samples/symbol,
        followed by an ideal coherent RRC matched-filter receiver.
Part 2  The same link with three rate-1/2 codes: K = 7 (171,133) convolutional code with
        soft-decision Viterbi, 8-state PCCC turbo code with iterative log-MAP decoding, and a
        (3,6)-regular LDPC code with sum-product belief propagation.

The codes are constructed and encoded with scikit-commpy (Trellis, conv_encode, turbo_encode,
RandInterlv) and pyldpc (make_ldpc). The library decoders are pure-Python loops (commpy) or keep
dense m x n message arrays per codeword (pyldpc), which would take hours for 1e6-bit runs, so the
decoders below are NumPy versions vectorised over many frames. validate_decoders() checks each
one against its library counterpart at start-up.

Usage:  python qpsk_link_sim.py                        full run, 1e6 information bits per run
        python qpsk_link_sim.py --bits 100000 --show   quick run, open the figures
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal, special
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=SyntaxWarning)          # commpy docstring escapes
from commpy.channelcoding import (Trellis, conv_encode, viterbi_decode,  # noqa: E402
                                  turbo_encode, RandInterlv)
from commpy.channelcoding.turbo import map_decode                   # noqa: E402
import pyldpc                                                       # noqa: E402

# ------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------
RS = 1e6                          # symbol rate [sym/s]
FC = 10e6                         # carrier frequency [Hz]
BETA = 0.35                       # RRC roll-off
SPAN = 10                         # RRC span [symbols]
SPS_A = 64                        # "analog" samples per symbol
FS_A = SPS_A * RS                 # analog simulation rate [Hz]
N_INFO_BITS = 10**6               # information bits per run
SEED = 2026                       # fixed random seed
EBN0_DB = (1, 2, 3, 4)
RX_SPS = (1, 2, 4)                # ADC rates [samples/symbol]; 1 sps is below Nyquist (1.35 MHz)

BLOCK_SYMBOLS = 8192              # streaming block length [symbols]
PHI0 = np.pi / 5                  # initial carrier phase [rad]
N_GUARD = 16                      # guard symbols before/after the data, discarded at the receiver

# Analog anti-aliasing LPF, modelled as a linear-phase FIR on the 64x grid. Flat to the signal
# edge (1+BETA)*RS/2 = 0.675 MHz and > 60 dB down from 1.325 MHz, the frequency that folds back
# onto the signal band when sampling at 2 sps. 385 taps gives a group delay of exactly 3 symbols.
AA_TAPS = 6 * SPS_A + 1
AA_CUTOFF = 1.0e6
AA_KAISER_BETA = 5.65

TX_DELAY = SPAN // 2                          # group delays [symbols]
AA_DELAY = (AA_TAPS - 1) // 2 // SPS_A
MF_DELAY = SPAN // 2
TOTAL_DELAY = TX_DELAY + AA_DELAY + MF_DELAY  # 13 symbols

N_PLOT = 4000                     # symbols drawn per constellation panel
OUTDIR = Path("qpsk_results")

# Plot styling
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
C_OK, C_ERR = "#008a17", "#ec4647"
SCHEME_STYLE = {                  # colour, marker
    "Uncoded": ("#257de0", "o"),
    "Convolutional": ("#f47230", "s"),
    "Turbo": ("#00b894", "^"),
    "LDPC": ("#f2a600", "D"),
}
plt.rcParams.update({
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 9, "axes.titlesize": 9, "legend.frameon": False, "lines.linewidth": 2,
})


# ------------------------------------------------------------------------------------------
# Part 1 building blocks
# ------------------------------------------------------------------------------------------
# Gray-coded QPSK. Table index = 2*b0 + b1; b0 sets the I sign, b1 the Q sign (bit 0 -> +).
QPSK_TABLE = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)


def qpsk_map(bits):
    b = np.asarray(bits).reshape(-1, 2)
    return QPSK_TABLE[2 * b[:, 0] + b[:, 1]]


def qpsk_demap_hard(z):
    """Sign decisions on I and Q, mapped back through the same Gray table as qpsk_map."""
    idx = 2 * (z.real < 0) + (z.imag < 0)          # quadrant -> QPSK_TABLE index
    return np.column_stack([idx >> 1, idx & 1]).astype(np.int8).ravel()


def rrc_taps(beta, span, sps):
    """Root-raised-cosine FIR, span*sps + 1 taps, unit energy."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps      # time in symbol periods
    h = np.empty_like(t)
    t0 = np.isclose(t, 0)
    tb = np.isclose(np.abs(t), 1 / (4 * beta))
    tr = ~(t0 | tb)
    h[t0] = 1 - beta + 4 * beta / np.pi
    h[tb] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                 + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
    x = t[tr]
    h[tr] = (np.sin(np.pi * x * (1 - beta)) + 4 * beta * x * np.cos(np.pi * x * (1 + beta))) \
        / (np.pi * x * (1 - (4 * beta * x) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def aa_filter_taps():
    return signal.firwin(AA_TAPS, AA_CUTOFF, window=("kaiser", AA_KAISER_BETA), fs=FS_A)


class StreamingInterpolator:
    """Upsample-by-L polyphase FIR that keeps its delay line (past symbols) between blocks.
    Output n is sum_i a[i] h[n - L i], i.e. a causal FIR on the zero-stuffed symbol stream."""

    def __init__(self, h, L):
        ntap = int(np.ceil(len(h) / L))
        hp = np.zeros(ntap * L)
        hp[:len(h)] = h
        self.H = hp.reshape(ntap, L)                  # H[j, p] = h[j L + p]
        self.L, self.ntap = L, ntap
        self.state = np.zeros(ntap - 1, complex)     # last ntap-1 symbols (filter state)

    def process(self, a):
        x = np.concatenate([self.state, a])
        win = sliding_window_view(x, self.ntap)[:, ::-1]   # win[k, j] = a[k - j]
        self.state = x[len(x) - (self.ntap - 1):]
        return (win @ self.H).ravel()


class CarrierNCO:
    """Complex oscillator exp(j(2 pi f n / fs + phase)); the phase is carried between blocks."""

    def __init__(self, f, fs, phase0, block_len):
        self.dphi = 2 * np.pi * f / fs
        self.phase = phase0
        self.base = np.exp(1j * self.dphi * np.arange(block_len))

    def next(self, n):
        base = self.base if n == len(self.base) else np.exp(1j * self.dphi * np.arange(n))
        out = np.exp(1j * self.phase) * base
        self.phase = np.mod(self.phase + self.dphi * n, 2 * np.pi)
        return out


class StreamingDecimatingFIR:
    """FIR followed by keep-every-D-th-sample, with the filter state carried between blocks.
    Only the output samples that are kept are computed (polyphase via upfirdn)."""

    def __init__(self, g, D):
        assert (len(g) - 1) % D == 0
        self.g, self.D = g, D
        self.state = np.zeros(len(g) - 1, complex)

    def process(self, x):
        assert len(x) % self.D == 0
        buf = np.concatenate([self.state, x])
        y = signal.upfirdn(self.g, buf, up=1, down=self.D)
        start = (len(self.g) - 1) // self.D
        self.state = buf[len(buf) - (len(self.g) - 1):]
        return y[start:start + len(x) // self.D]


class Transmitter:
    """Steps 2-4: RRC pulse shaping at 64 sps and upconversion, generated block by block."""

    def __init__(self, block_symbols=BLOCK_SYMBOLS):
        self.h = rrc_taps(BETA, SPAN, SPS_A)
        self.block_symbols = block_symbols

    def blocks(self, symbols, with_baseband=False):
        interp = StreamingInterpolator(self.h, SPS_A)
        nco = CarrierNCO(FC, FS_A, PHI0, self.block_symbols * SPS_A)
        for i in range(0, len(symbols), self.block_symbols):
            x = interp.process(symbols[i:i + self.block_symbols])       # complex baseband
            s = np.sqrt(2) * np.real(x * nco.next(len(x)))              # real passband
            yield (s, x) if with_baseband else s


class AnalogFrontEnd:
    """Step 7: I/Q downconversion with the TX carrier frequency/phase, then the AA filter.
    The AA output is evaluated only on the 4-sps ADC grid, which contains the 2- and 1-sps
    grids; this equals filtering on the 64x grid and then sampling."""

    def __init__(self, block_len):
        self.lo = CarrierNCO(FC, FS_A, PHI0, block_len)
        self.aa = StreamingDecimatingFIR(aa_filter_taps(), SPS_A // max(RX_SPS))

    def process(self, r):
        return self.aa.process(np.sqrt(2) * r * np.conj(self.lo.next(len(r))))


def check_continuity():
    """Step 4 check: block-wise generation must equal a one-shot direct computation."""
    rng = np.random.default_rng(0)
    syms = qpsk_map(rng.integers(0, 2, 2 * 3000))
    up = np.zeros(len(syms) * SPS_A, complex)
    up[::SPS_A] = syms
    x = np.convolve(up, rrc_taps(BETA, SPAN, SPS_A))[:len(up)]
    n = np.arange(len(up))
    ref = np.sqrt(2) * np.real(x * np.exp(1j * (2 * np.pi * FC / FS_A * n + PHI0)))
    for blk in (700, 3000):
        s = np.concatenate(list(Transmitter(blk).blocks(syms)))
        err = np.max(np.abs(s - ref))
        assert err < 1e-9, f"block-continuity check failed (max error {err:.2e})"
    print("  TX continuity check: block-wise output matches one-shot output.")


def run_channel(tx_syms, n_info_bits, seed):
    """Steps 3-7 for every Eb/N0: stream the passband signal through AWGN and one analog front
    end per Eb/N0. Returns {Eb/N0: AA output on the 4-sps grid}, {Eb/N0: sigma^2}, Eb."""
    tx = Transmitter()
    acc, nsamp = 0.0, 0
    for s in tx.blocks(tx_syms):                        # pass 1: measure the signal power
        acc += np.dot(s, s)
        nsamp += len(s)
    P = acc / nsamp
    n_data_sym = len(tx_syms) - 2 * N_GUARD
    Eb = P * (n_data_sym / RS) / n_info_bits            # energy per information bit
    sigma2 = {e: (Eb / 10 ** (e / 10)) / 2 * FS_A for e in EBN0_DB}   # (N0/2) * fs

    rngs = dict(zip(EBN0_DB, (np.random.default_rng(s)
                              for s in np.random.SeedSequence(seed).spawn(len(EBN0_DB)))))
    fes = {e: AnalogFrontEnd(BLOCK_SYMBOLS * SPS_A) for e in EBN0_DB}
    out = {e: [] for e in EBN0_DB}
    for s in tx.blocks(tx_syms):                        # pass 2: noise + receiver front ends
        for e in EBN0_DB:
            r = s + np.sqrt(sigma2[e]) * rngs[e].standard_normal(len(s))
            out[e].append(fes[e].process(r))
    return {e: np.concatenate(v) for e, v in out.items()}, sigma2, Eb


def demodulate(bb4, M, n_sym):
    """Steps 8-9b: ADC at M sps, RRC matched filter rebuilt for M sps, delay compensation and
    one sample per symbol. Returns matched-filter outputs for every symbol that is available."""
    r = bb4[::max(RX_SPS) // M]
    y = np.convolve(r, rrc_taps(BETA, SPAN, M))
    idx = M * (np.arange(n_sym) + TOTAL_DELAY)
    return y[idx[idx < len(y)]]


_chain_cache = {}


def chain_response(M):
    """Signal amplitude, noise gain and residual ISI at the decision point for M sps, computed
    from the known filter chain (the ideal receiver knows its channel and N0).
    Returns (A, noise_gain, isi): z = A a + ISI + n, var(n per component) = sigma^2 noise_gain."""
    if M not in _chain_cache:
        D = SPS_A // M
        g, hM = aa_filter_taps(), rrc_taps(BETA, SPAN, M)
        p = np.convolve(rrc_taps(BETA, SPAN, SPS_A), g)        # pulse at the AA output (64x)
        pk = (TX_DELAY + AA_DELAY) * SPS_A                      # its peak (multiple of D)
        e = np.convolve(p[pk % D::D], hM)                       # pulse after ADC and MF
        k0 = pk // D + MF_DELAY * M
        taps = e[k0 % M::M]
        A = e[k0]
        isi = np.sum(taps ** 2) - A ** 2
        hup = np.zeros((len(hM) - 1) * D + 1)
        hup[::D] = hM
        noise_gain = np.sum(np.convolve(hup, g) ** 2)           # analog noise -> decision
        _chain_cache[M] = (A, noise_gain, isi)
    return _chain_cache[M]


def qpsk_llr(z, M, sigma2):
    """Bit LLRs, L = log P(b=0)/P(b=1), from matched-filter outputs (ISI treated as Gaussian)."""
    A, ng, isi = chain_response(M)
    var = sigma2 * ng + isi / 2
    amp = A / np.sqrt(2)
    return np.column_stack([z.real, z.imag]).ravel() * (2 * amp / var)


def simulate_scheme(name, info_bits, code=None, seed=SEED):
    """Run one scheme (uncoded if code is None) through the link at all Eb/N0 and ADC rates."""
    t0 = time.time()
    coded = code.encode(info_bits) if code is not None else info_bits
    data_syms = qpsk_map(coded)
    g_rng = np.random.default_rng(seed + 1)
    guards = [qpsk_map(g_rng.integers(0, 2, 2 * N_GUARD)) for _ in range(2)]
    tx_syms = np.concatenate([guards[0], data_syms, guards[1]])
    rate = len(info_bits) / len(coded)
    print(f"\n[{name}] {len(info_bits)} info bits -> {len(coded)} channel bits "
          f"({len(data_syms)} symbols), effective rate {rate:.4f}, "
          f"Es/N0 = Eb/N0 {10 * np.log10(2 * rate):+.2f} dB")

    bb4, sigma2, _ = run_channel(tx_syms, len(info_bits), seed)
    print(f"  channel + front ends: {time.time() - t0:.1f} s")
    res = {}
    for e in EBN0_DB:
        for M in RX_SPS:
            z = demodulate(bb4[e], M, len(tx_syms))[N_GUARD:N_GUARD + len(data_syms)]
            assert len(z) == len(data_syms)
            chan_bits = qpsk_demap_hard(z)
            sym_ok = np.all(chan_bits.reshape(-1, 2) == coded.reshape(-1, 2), axis=1)
            if code is None:
                dec = chan_bits
            else:
                td = time.time()
                dec = code.decode(qpsk_llr(z, M, sigma2[e]), len(info_bits))
                td = time.time() - td
            nerr = int(np.count_nonzero(dec != info_bits))
            A = chain_response(M)[0]
            res[(M, e)] = dict(errors=nerr, ber=nerr / len(info_bits),
                               ser=1 - sym_ok.mean(),
                               z=z[:N_PLOT] * np.sqrt(2) / A, ok=sym_ok[:N_PLOT])
            msg = f"  {M} sps, Eb/N0 {e} dB: channel SER {1 - sym_ok.mean():.3e}, " \
                  f"BER {nerr / len(info_bits):.3e} ({nerr} errors)"
            print(msg + (f", decode {td:.1f} s" if code is not None else ""))
        del bb4[e]
    print(f"  total {time.time() - t0:.1f} s")
    return res


def ber_theory(ebn0_db):
    return 0.5 * special.erfc(np.sqrt(10 ** (np.asarray(ebn0_db) / 10)))   # Q(sqrt(2 Eb/N0))


# ------------------------------------------------------------------------------------------
# Plots and tables
# ------------------------------------------------------------------------------------------
def plot_passband_snippet(tx_syms, path):
    """Step 5: passband signal and its I/Q components across a TX block boundary."""
    s_parts, x_parts = [], []
    for s, x in Transmitter().blocks(tx_syms[:2 * BLOCK_SYMBOLS], with_baseband=True):
        s_parts.append(s)
        x_parts.append(x)
    s, x = np.concatenate(s_parts), np.concatenate(x_parts)
    k0, nsym = BLOCK_SYMBOLS - 4, 8
    sl = slice(k0 * SPS_A, (k0 + nsym) * SPS_A)
    t = np.arange(sl.start, sl.stop) / FS_A * 1e6
    tb = BLOCK_SYMBOLS * SPS_A / FS_A * 1e6

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    env = np.sqrt(2) * np.abs(x[sl])
    a1.plot(t, s[sl], color="#257de0", lw=1, label=r"$s(t)=\sqrt{2}\,\mathrm{Re}\{x(t)e^{j(2\pi f_c t+\phi_0)}\}$")
    a1.plot(t, env, color=INK2, lw=1, ls="--", label=r"envelope $\pm\sqrt{2}|x(t)|$")
    a1.plot(t, -env, color=INK2, lw=1, ls="--")
    a1.set_ylabel("Passband")
    a2.plot(t, x[sl].real, color="#257de0", label="I(t)")
    a2.plot(t, x[sl].imag, color="#f47230", label="Q(t)")
    a2.set_ylabel("Baseband I/Q")
    a2.set_xlabel(r"Time [$\mu$s]")
    for a in (a1, a2):
        a.axvline(tb, color=INK, ls=":", lw=1.2)
        a.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8)
    fig.suptitle(f"TX signal around a block boundary (dotted line), $f_c$ = {FC / 1e6:.0f} MHz, "
                 f"{SPS_A} samples/symbol", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_constellation_grid(res, title, path):
    """Steps 10/13: 3 x 4 grid, rows = ADC rate, columns = Eb/N0; green correct, red error."""
    fig, axes = plt.subplots(len(RX_SPS), len(EBN0_DB), figsize=(13, 10), sharex=True, sharey=True)
    for r, M in enumerate(RX_SPS):
        for c, e in enumerate(EBN0_DB):
            ax = axes[r, c]
            d = res[(M, e)]
            z, ok = d["z"], d["ok"]
            ax.scatter(z.real[ok], z.imag[ok], s=3, color=C_OK, lw=0, rasterized=True)
            ax.scatter(z.real[~ok], z.imag[~ok], s=5, color=C_ERR, lw=0, rasterized=True)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.axvline(0, color=INK2, lw=0.6)
            ax.set_xlim(-3, 3)
            ax.set_ylim(-3, 3)
            ax.set_aspect("equal")
            ax.set_title(f"{M} sps, $E_b/N_0$ = {e} dB\nsymbol error rate {d['ser']:.2e}", color=INK)
            if c == 0:
                ax.set_ylabel("Q (normalised)")
            if r == len(RX_SPS) - 1:
                ax.set_xlabel("I (normalised)")
    fig.suptitle(f"{title}: matched-filter outputs, first {N_PLOT} symbols "
                 "(green = correct symbol, red = symbol error)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def fmt_ber(d, nbits):
    return f"{d['ber']:.3e}" if d["errors"] else f"0 (<{1 / nbits:.0e})"


def write_tables(all_res, nbits, outdir):
    names = list(all_res)
    th = dict(zip(EBN0_DB, ber_theory(EBN0_DB)))

    # Step 11: uncoded table
    lines = ["Uncoded QPSK BER vs theory",
             f"{'sps':>4} {'Eb/N0 [dB]':>11} {'errors':>8} {'BER (sim)':>14} {'BER (theory)':>13}"]
    csv = ["sps,EbN0_dB,errors,ber_sim,ber_theory"]
    for M in RX_SPS:
        for e in EBN0_DB:
            d = all_res["Uncoded"][(M, e)]
            lines.append(f"{M:>4} {e:>11} {d['errors']:>8} {fmt_ber(d, nbits):>14} {th[e]:>13.3e}")
            csv.append(f"{M},{e},{d['errors']},{d['ber']:.6e},{th[e]:.6e}")
    (outdir / "ber_uncoded.txt").write_text("\n".join(lines) + "\n")
    (outdir / "ber_uncoded.csv").write_text("\n".join(csv) + "\n")
    print("\n" + "\n".join(lines))

    if len(names) == 1:
        return
    # Step 14: combined table
    w = 14
    lines = [f"BER per information bit ({nbits} information bits per point)",
             f"{'sps':>4} {'Eb/N0 [dB]':>11} {'Theory':>{w}}" + "".join(f"{n:>{w}}" for n in names)]
    csv = ["sps,EbN0_dB,theory_uncoded," + ",".join(f"ber_{n.lower()}" for n in names)]
    for M in RX_SPS:
        for e in EBN0_DB:
            row = [all_res[n][(M, e)] for n in names]
            lines.append(f"{M:>4} {e:>11} {th[e]:>{w}.3e}" + "".join(f"{fmt_ber(d, nbits):>{w}}" for d in row))
            csv.append(f"{M},{e},{th[e]:.6e}," + ",".join(f"{d['ber']:.6e}" for d in row))
    (outdir / "ber_all.txt").write_text("\n".join(lines) + "\n")
    (outdir / "ber_all.csv").write_text("\n".join(csv) + "\n")
    print("\n" + "\n".join(lines))


def plot_ber(all_res, nbits, path):
    """Step 14: BER vs Eb/N0, one panel per ADC rate."""
    fig, axes = plt.subplots(1, len(RX_SPS), figsize=(14, 4.8), sharey=True)
    eb_fine = np.linspace(0, 5, 101)
    for ax, M in zip(axes, RX_SPS):
        ax.semilogy(eb_fine, ber_theory(eb_fine), color=INK2, lw=1.5, ls="--",
                    label=r"Theory, uncoded $Q(\sqrt{2E_b/N_0})$")
        for name, res in all_res.items():
            col, mk = SCHEME_STYLE[name]
            b = np.array([res[(M, e)]["ber"] for e in EBN0_DB])
            b[b == 0] = np.nan
            ax.semilogy(EBN0_DB, b, color=col, marker=mk, ms=8, mec="white", mew=1.2, label=name)
        ax.axhline(1 / nbits, color=INK2, lw=0.8, ls=":")
        ax.text(4.95, 1 / nbits * 1.25, f"1 error in {nbits:,} bits", color=INK2, fontsize=8, ha="right")
        ax.set_xlim(0, 5)
        ax.set_ylim(0.3 / nbits, 0.5)
        ax.set_xlabel(r"$E_b/N_0$ per information bit [dB]")
        ax.set_title(f"ADC at {M} sample{'s' if M > 1 else ''}/symbol", loc="left", color=INK)
    axes[0].set_ylabel("Bit error rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9)
    fig.suptitle("QPSK BER vs $E_b/N_0$ (points with zero errors are not drawn)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    return fig


# ------------------------------------------------------------------------------------------
# Part 2: FEC decoders (vectorised over frames). All take LLRs L = log P(0)/P(1).
# ------------------------------------------------------------------------------------------
def _predecessors(trellis):
    S = trellis.number_states
    prev = [[] for _ in range(S)]
    for s in range(S):
        for u in range(trellis.number_inputs):
            prev[trellis.next_state_table[s, u]].append((s, u))
    assert all(len(p) == 2 for p in prev)
    prev = np.array(prev)                       # (S, 2, 2): [next state, branch, (s, u)]
    return prev[..., 0], prev[..., 1]


def _output_bits(trellis):
    """(S, 2, n) array of coded bits for each (state, input); MSB = first coded bit (commpy)."""
    n = trellis.n
    return (trellis.output_table[..., None] >> np.arange(n - 1, -1, -1)) & 1


class ViterbiDecoder:
    """Soft-decision Viterbi (correlation metric) for a rate-1/n commpy Trellis. Frames start
    and end in state 0 (conv_encode termination='term'); full traceback from state 0."""

    def __init__(self, trellis):
        self.S, self.n = trellis.number_states, trellis.n
        self.prev_s, self.prev_u = _predecessors(trellis)
        bits = _output_bits(trellis)
        self.cw = (bits * (1 << np.arange(self.n - 1, -1, -1))).sum(-1)[self.prev_s, self.prev_u]
        self.signs = 1 - 2 * ((np.arange(2 ** self.n)[:, None] >> np.arange(self.n - 1, -1, -1)) & 1)

    def decode(self, llr):
        F = llr.shape[0]
        T = llr.shape[1] // self.n
        bm_all = 0.5 * np.einsum("ftn,cn->tfc", llr.reshape(F, T, self.n), self.signs)
        pm = np.full((F, self.S), -1e30)
        pm[:, 0] = 0.0
        surv = np.empty((T, F, self.S), dtype=bool)
        for t in range(T):
            cand = pm[:, self.prev_s] + bm_all[t][:, self.cw]          # (F, S, 2)
            j = cand[..., 1] > cand[..., 0]
            surv[t] = j
            pm = np.where(j, cand[..., 1], cand[..., 0])
            pm -= pm.max(axis=1, keepdims=True)
        bits = np.empty((F, T), np.int8)
        s = np.zeros(F, int)
        rows = np.arange(F)
        for t in range(T - 1, -1, -1):
            j = surv[t, rows, s].astype(int)
            bits[:, t] = self.prev_u[s, j]
            s = self.prev_s[s, j]
        return bits


class LogMAPDecoder:
    """Log-MAP BCJR for a rate-1/2 systematic commpy Trellis (RSC), vectorised over frames.
    Starts in state 0, open end (uniform final state), as commpy's map_decode."""

    def __init__(self, trellis):
        self.ns = trellis.next_state_table
        self.prev_s, self.prev_u = _predecessors(trellis)
        bits = _output_bits(trellis)
        assert np.array_equal(bits[..., 0], np.broadcast_to([0, 1], bits.shape[:2])), "not systematic"
        self.sgn_u = np.array([1.0, -1.0])                  # +1 for u = 0
        self.sgn_p = 1.0 - 2 * bits[..., 1]                 # (S, 2) parity sign

    def __call__(self, Ls, Lp, La):
        """Inputs (F, K): systematic, parity and a-priori LLRs. Returns a-posteriori LLRs."""
        g = 0.5 * ((Ls + La).T[:, :, None, None] * self.sgn_u
                   + Lp.T[:, :, None, None] * self.sgn_p)   # (K, F, S, 2) branch metrics
        K, F, S = g.shape[0], g.shape[1], g.shape[2]
        alpha = np.empty((K + 1, F, S))
        alpha[0] = -1e30
        alpha[0, :, 0] = 0.0
        beta = np.empty((K + 1, F, S))
        beta[K] = 0.0
        gp = g[:, :, self.prev_s, self.prev_u]               # (K, F, S, 2) metrics into s'
        for t in range(K):
            m = alpha[t][:, self.prev_s] + gp[t]
            a = np.logaddexp(m[..., 0], m[..., 1])
            alpha[t + 1] = a - a.max(axis=1, keepdims=True)
        for t in range(K - 1, -1, -1):
            m = g[t] + beta[t + 1][:, self.ns]
            b = np.logaddexp(m[..., 0], m[..., 1])
            beta[t] = b - b.max(axis=1, keepdims=True)
        m = alpha[:-1, :, :, None] + g + beta[1:][:, :, self.ns]
        return (special.logsumexp(m[..., 0], axis=2) - special.logsumexp(m[..., 1], axis=2)).T


class BPDecoder:
    """Sum-product (tanh rule, flooding schedule) LDPC decoder, the same algorithm as
    pyldpc.decode, vectorised over codewords and stopped per codeword on a zero syndrome."""

    def __init__(self, H):
        H = np.asarray(H)
        self.m, self.n = H.shape
        rows, cols = np.nonzero(H)                           # edges grouped by check (row-major)
        dc, dv = np.bincount(rows), np.bincount(cols)
        assert dc.min() == dc.max() and dv.min() == dv.max(), "regular H expected"
        self.dc, self.dv = dc[0], dv[0]
        self.edge_var = cols
        self.chk_vars = cols.reshape(self.m, self.dc)
        self.var_edges = np.argsort(cols, kind="stable").reshape(self.n, self.dv)

    def decode(self, L, max_iter=50, early_stop=True, chunk=256):
        out = np.empty(L.shape, np.int8)
        for c0 in range(0, L.shape[0], chunk):
            out[c0:c0 + chunk] = self._decode_chunk(L[c0:c0 + chunk], max_iter, early_stop)
        return out

    def _decode_chunk(self, Lc, max_iter, early_stop):
        Q = Lc[:, self.edge_var]                             # variable -> check messages
        x = (Lc <= 0).astype(np.int8)
        act = np.arange(Lc.shape[0])
        for _ in range(max_iter):
            T = np.tanh(0.5 * Q[act]).reshape(len(act), self.m, self.dc)
            pre = np.ones_like(T)
            pre[..., 1:] = np.cumprod(T[..., :-1], axis=-1)
            suf = np.ones_like(T)
            suf[..., :-1] = np.cumprod(T[..., :0:-1], axis=-1)[..., ::-1]
            R = 2 * np.arctanh(np.clip(pre * suf, -1 + 1e-12, 1 - 1e-12)).reshape(len(act), -1)
            tot = Lc[act] + R[:, self.var_edges].sum(axis=-1)   # a-posteriori LLRs
            Q[act] = tot[:, self.edge_var] - R
            xa = (tot <= 0).astype(np.int8)
            x[act] = xa
            if early_stop:
                act = act[(xa[:, self.chk_vars].sum(axis=-1) & 1).any(axis=1)]
                if act.size == 0:
                    break
        return x


# ------------------------------------------------------------------------------------------
# Part 2: rate-1/2 codes (library construction/encoding + vectorised decoders)
# ------------------------------------------------------------------------------------------
class FrameCode:
    """Splits the information bits into frames of K bits; the last frame is padded with known
    filler bits that are transmitted but not counted (their energy is charged to Eb)."""
    K = None

    def _frames(self, info):
        nf = -(-len(info) // self.K)
        pad = np.random.default_rng(SEED + 7).integers(0, 2, nf * self.K - len(info))
        return np.concatenate([info, pad]).reshape(nf, self.K)


class ConvolutionalCode(FrameCode):
    name = "Convolutional"

    def __init__(self, K=10000):
        self.K = K
        self.trellis = Trellis(np.array([6]), np.array([[0o171, 0o133]]))
        self.vit = ViterbiDecoder(self.trellis)

    def encode(self, info):
        return np.concatenate([conv_encode(f, self.trellis, "term") for f in self._frames(info)])

    def decode(self, llr, n_info):
        bits = self.vit.decode(llr.reshape(-1, 2 * (self.K + 6)))
        return bits[:, :self.K].ravel()[:n_info]


class TurboCode(FrameCode):
    """PCCC of two 8-state RSC (1, 15/13) codes, random interleaver, parity punctured
    alternately (p1 on even, p2 on odd positions) from rate 1/3 to rate 1/2."""
    name = "Turbo"

    def __init__(self, K=5000, iterations=8):
        self.K, self.iterations = K, iterations
        self.trellis = Trellis(np.array([3]), np.array([[0o13, 0o15]]), feedback=0o13, code_type="rsc")
        self.il = RandInterlv(K, SEED)
        self.bcjr = LogMAPDecoder(self.trellis)
        self.even = (np.arange(K) % 2 == 0)

    def encode(self, info):
        out = []
        for f in self._frames(info):
            sys, p1, p2 = turbo_encode(f, self.trellis, self.trellis, self.il)
            par = np.where(self.even, p1, p2[:self.K])
            out.append(np.column_stack([sys, par]).ravel())
        return np.concatenate(out)

    def decode(self, llr, n_info):
        L = llr.reshape(-1, self.K, 2)
        Ls, Lp = L[..., 0], L[..., 1]
        Lp1 = np.where(self.even, Lp, 0.0)               # depuncture: erased bits get LLR 0
        Lp2 = np.where(self.even, 0.0, Lp)
        p = self.il.p_array
        Ls_i = Ls[:, p]
        La1 = np.zeros_like(Ls)
        for _ in range(self.iterations):
            Le1 = self.bcjr(Ls, Lp1, La1) - Ls - La1      # extrinsic only (no systematic part)
            La2 = Le1[:, p]
            Lapp2 = self.bcjr(Ls_i, Lp2, La2)
            La1 = np.empty_like(Ls)
            La1[:, p] = Lapp2 - Ls_i - La2
        Lfinal = np.empty_like(Ls)
        Lfinal[:, p] = Lapp2
        return (Lfinal <= 0).astype(np.int8).ravel()[:n_info]


class LDPCCode(FrameCode):
    """(3,6)-regular Gallager LDPC code from pyldpc in systematic form (message = first k bits)."""
    name = "LDPC"

    def __init__(self, n=4002, max_iter=50):
        self.H, self.G = pyldpc.make_ldpc(n, 3, 6, systematic=True, sparse=True, seed=SEED)
        self.n, self.K = self.G.shape
        assert np.array_equal(self.G[:self.K], np.eye(self.K, dtype=self.G.dtype))
        self.bp = BPDecoder(self.H)
        self.max_iter = max_iter

    def encode(self, info):
        U = self._frames(info).T.astype(np.float32)                 # (k, frames)
        C = np.mod(self.G.astype(np.float32) @ U, 2).astype(np.int8)  # exact: sums < 2^24
        assert not np.any((self.H @ C) % 2)
        return C.T.ravel()

    def decode(self, llr, n_info):
        cw = self.bp.decode(llr.reshape(-1, self.n), self.max_iter)
        return cw[:, :self.K].ravel()[:n_info]


def validate_decoders(conv, turbo, ldpc):
    """Check each vectorised decoder against the scikit-commpy / pyldpc implementation."""
    rng = np.random.default_rng(SEED + 3)

    # Viterbi vs commpy viterbi_decode (soft LLRs in commpy's log P(1)/P(0) convention)
    msg = rng.integers(0, 2, 400)
    c = conv_encode(msg, conv.trellis, "term")
    L = 2 * ((1 - 2 * c) + 0.9 * rng.standard_normal(len(c))) / 0.9 ** 2
    ref = viterbi_decode(-L, conv.trellis, tb_depth=len(c) // 2, decoding_type="soft")[:len(msg)]
    mine = conv.vit.decode(L[None])[0, :len(msg)]
    assert np.array_equal(ref, mine), "Viterbi mismatch vs commpy"
    print(f"  Viterbi: identical decisions to commpy.viterbi_decode "
          f"({np.count_nonzero(mine != msg)} errors in {len(msg)} bits, both)")

    # Log-MAP constituent decoder vs commpy map_decode (commpy maps bit 1 -> +1)
    tr, sig2 = turbo.trellis, 0.8
    msg = rng.integers(0, 2, 300)
    st = conv_encode(msg, tr, "cont")
    r = (2 * st - 1) + np.sqrt(sig2) * rng.standard_normal(len(st))
    La_c = rng.standard_normal(len(msg))                       # commpy prior, log P(1)/P(0)
    ref, _ = map_decode(r[::2], r[1::2], tr, sig2, La_c, "decode")
    mine = turbo.bcjr((-2 * r[::2] / sig2)[None], (-2 * r[1::2] / sig2)[None], -La_c[None])[0]
    err = np.max(np.abs(mine + ref))
    assert err < 1e-6, f"log-MAP mismatch vs commpy ({err:.2e})"
    print(f"  Log-MAP BCJR: matches commpy map_decode APP LLRs (max |diff| = {err:.1e})")

    # BP vs pyldpc.decode, same number of iterations, no early stop
    U = rng.integers(0, 2, (ldpc.K, 3))
    C = (ldpc.G @ U) % 2
    y = (1 - 2 * C) + 1.0 * rng.standard_normal(C.shape)       # sigma = 1 -> snr = 0 dB
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = pyldpc.decode(ldpc.H, y, snr=0, maxiter=5)
    mine = ldpc.bp.decode(2 * y.T, max_iter=5, early_stop=False).T
    agree = np.mean(ref == mine)
    assert agree > 0.9999, f"BP mismatch vs pyldpc ({agree:.6f})"
    print(f"  LDPC BP: {100 * agree:.3f}% of hard decisions identical to pyldpc.decode")


# ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bits", type=int, default=N_INFO_BITS, help="information bits per run")
    ap.add_argument("--uncoded-only", action="store_true", help="run Part 1 only")
    ap.add_argument("--show", action="store_true", help="show the figures at the end")
    args = ap.parse_args()
    nbits = args.bits - args.bits % 2
    OUTDIR.mkdir(exist_ok=True)
    t_start = time.time()
    info_bits = np.random.default_rng(SEED).integers(0, 2, nbits).astype(np.int8)   # step 1

    # ---------------- Part 1 ----------------
    print("Part 1: uncoded QPSK")
    assert np.array_equal(qpsk_demap_hard(QPSK_TABLE), [0, 0, 0, 1, 1, 0, 1, 1])
    check_continuity()
    for M in RX_SPS:
        A, ng, isi = chain_response(M)
        print(f"  {M} sps receiver chain: residual ISI {10 * np.log10(isi / A ** 2 + 1e-300):6.1f} dB "
              f"relative to the signal")
    plot_passband_snippet(qpsk_map(info_bits[:4 * BLOCK_SYMBOLS]), OUTDIR / "fig1_passband_snippet.png")
    all_res = {"Uncoded": simulate_scheme("Uncoded", info_bits)}
    plot_constellation_grid(all_res["Uncoded"], "Uncoded QPSK", OUTDIR / "fig2_constellations_uncoded.png")
    write_tables(all_res, nbits, OUTDIR)

    # ---------------- Part 2 ----------------
    if not args.uncoded_only:
        print("\nPart 2: rate-1/2 FEC")
        codes = [ConvolutionalCode(), TurboCode(), LDPCCode()]
        print(f"  LDPC code: n = {codes[2].n}, k = {codes[2].K}")
        validate_decoders(*codes)
        for i, code in enumerate(codes):
            all_res[code.name] = simulate_scheme(code.name, info_bits, code, seed=SEED + 100 * (i + 1))
            plot_constellation_grid(all_res[code.name], f"{code.name} code, coded channel symbols",
                                    OUTDIR / f"fig{3 + i}_constellations_{code.name.lower()}.png")
        write_tables(all_res, nbits, OUTDIR)
    plot_ber(all_res, nbits, OUTDIR / "fig6_ber_vs_ebn0.png")
    print(f"\nFigures and tables written to {OUTDIR.resolve()} ({time.time() - t_start:.0f} s total)")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
