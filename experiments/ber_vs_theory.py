"""Validation figure: simulated QPSK BER vs Eb/N0 against theory, with 95% confidence intervals.

Uses the oversampled RRC link from tests/helpers.py and qpsk/channel.add_awgn. Once qpsk/tx.py and
qpsk/rx.py exist, swap the helpers for them: the figure must not change beyond random spread.

Run from the repo root:  python -m experiments.ber_vs_theory   (writes results/ber_vs_theory.png)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from qpsk import channel, config, metrics
from tests.helpers import demap_qpsk, map_qpsk, matched_filter_samples, rrc_taps, shape

EBN0_DB = np.arange(0, 11)  # simulated points [dB]
N_BITS = 2_000_000  # per point; enough for ~10+ errors down to about 5e-6
SPS = 8
OUT = Path("results")

INK, INK2, GRID, BLUE = "#1a1a1a", "#666666", "#e7e7e7", "#257de0"


def simulate(ebn0_db, rng, h):
    bits = rng.integers(0, 2, N_BITS).astype(np.int8)
    x = shape(map_qpsk(bits), h, SPS)
    r, _ = channel.add_awgn(x, ebn0_db, SPS, config.BITS_PER_SYMBOL, rng)
    z = matched_filter_samples(r, h, SPS, N_BITS // 2)
    return metrics.count_bit_errors(bits, demap_qpsk(z))


def main():
    rng = np.random.default_rng(config.SEED)
    h = rrc_taps(config.BETA, config.SPAN, SPS)
    rows = []
    for e in EBN0_DB:
        k = simulate(e, rng, h)
        if k == 0:  # one-sided bound for zero errors (decisions.md)
            lo, hi = 0.0, metrics.zero_error_upper_bound(N_BITS)
        else:
            lo, hi = metrics.ber_confidence_interval(k, N_BITS)
        rows.append((e, k, lo, hi))
        print(
            f"Eb/N0 {e:>2} dB: {metrics.format_ber(k, N_BITS):<45} theory {metrics.ber_theory_qpsk(e):.3e}"
        )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fine = np.linspace(0, 13, 200)
    ax.semilogy(
        fine,
        metrics.ber_theory_qpsk(fine),
        color=INK2,
        lw=1.5,
        ls="--",
        label=r"Theory  $\frac{1}{2}\mathrm{erfc}\sqrt{E_b/N_0}$",
    )
    for e, k, lo, hi in rows:
        if k > 0:
            p = k / N_BITS
            ax.errorbar(
                e,
                p,
                yerr=[[p - lo], [hi - p]],
                fmt="o",
                color=BLUE,
                ms=6,
                mec="white",
                mew=1,
                capsize=3,
                lw=1.2,
            )
        else:  # zero errors: show only the upper bound
            ax.plot(e, hi, marker="v", color=BLUE, ms=7, mec="white", mew=1, ls="none")
    ax.plot([], [], "o", color=BLUE, mec="white", label="Simulated, 95% interval")
    if any(k == 0 for _, k, _, _ in rows):
        ax.plot([], [], "v", color=BLUE, mec="white", label="0 errors: 95% one-sided upper bound")
    target = metrics.ebn0_db_for_ber_qpsk(1e-9)
    ax.axhline(1e-9, color=INK2, lw=0.8, ls=":")
    ax.annotate(
        f"BER = 1e-9 needs {target:.2f} dB (theory)",
        (target, 1e-9),
        xytext=(-8, 6),
        textcoords="offset points",
        ha="right",
        color=INK2,
        fontsize=8,
    )
    ax.set_xlim(0, 13)
    ax.set_ylim(1e-10, 0.2)
    ax.set_xlabel(r"$E_b/N_0$ [dB]", color=INK)
    ax.set_ylabel("Bit error rate", color=INK)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(
        f"QPSK in AWGN, RRC β={config.BETA}, {SPS} samples/symbol, {N_BITS:,} bits per point",
        loc="left",
        fontsize=9,
        color=INK,
    )
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "ber_vs_theory.png", dpi=150)
    print(f"wrote {OUT / 'ber_vs_theory.png'}")


if __name__ == "__main__":
    main()
