"""Textbook-style QPSK diagram: carrier chopped by 90° phase shifts, 2 bits each.

Like a classic BPSK picture (phase flips above a bit stream), but for QPSK each
symbol interval uses one of four phases spaced by 90°, carrying a dibit.

Phases follow this project's Gray map (bit0 -> sign(I), bit1 -> sign(Q), 0 -> +):
    00 -> +45°,  01 -> -45°,  10 -> +135°,  11 -> -135°.

Run from the repo root:
    python -m experiments.qpsk_waveform_shape
Writes results/qpsk_waveform_shape.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from tests.helpers import map_qpsk

# Dibit sequence under the wave (each pair = one symbol = one phase)
DIBITS = np.array(
    [
        [0, 0],  # +45°
        [0, 1],  # -45°
        [1, 1],  # -135°
        [1, 0],  # +135°
        [0, 0],  # +45°
        [1, 0],  # +135°
        [1, 1],  # -135°
        [0, 1],  # -45°
    ],
    dtype=np.int8,
)

CYCLES_PER_SYMBOL = 1  # one carrier cycle per symbol, like the BPSK sketch
SAMPLES_PER_CYCLE = 240
OUT = Path("results")

INK, INK2, GRID = "#1a1a1a", "#555555", "#d0d0d0"
WAVE = "#1a1a1a"
# Fill colors for the four dibits (legend-free, just visual grouping)
DIBIT_COLOR = {
    (0, 0): "#d9e8ff",
    (0, 1): "#d8f3e8",
    (1, 0): "#ffe6cc",
    (1, 1): "#f8d6d6",
}


def phase_deg(bits_2):
    """Carrier phase [deg] for a Gray QPSK dibit: angle of (±1 ± j)/sqrt(2)."""
    s = map_qpsk(bits_2)
    return float(np.degrees(np.angle(s[0])))


def dibit_str(b):
    return f"{int(b[0])}{int(b[1])}"


def main():
    n_sym = len(DIBITS)
    sps = CYCLES_PER_SYMBOL * SAMPLES_PER_CYCLE
    n = n_sym * sps
    t = np.arange(n) / sps  # time in symbol periods
    symbols = map_qpsk(DIBITS.ravel())
    phases = np.angle(symbols)  # radians

    # Piecewise-constant phase: s(t) = cos(2π f t + φ_k), f = CYCLES_PER_SYMBOL
    phi = np.repeat(phases, sps)
    carrier = np.cos(2 * np.pi * CYCLES_PER_SYMBOL * t + phi)

    fig, (ax_wave, ax_bits) = plt.subplots(
        2,
        1,
        figsize=(11, 4.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0], "hspace": 0.06},
    )

    # --- Top: phase-shifted carrier ---
    ax_wave.axhline(0, color=GRID, lw=1.1)
    ax_wave.plot(t, carrier, color=WAVE, lw=1.7)
    for k in range(n_sym + 1):
        ax_wave.axvline(k, color=GRID, lw=0.9, ls="--")
    for k, bits in enumerate(DIBITS):
        ax_wave.text(
            k + 0.5,
            1.28,
            f"{phase_deg(bits):+.0f}°",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK2,
        )
    ax_wave.set_xlim(0, n_sym)
    ax_wave.set_ylim(-1.4, 1.6)
    ax_wave.set_yticks([-1, 0, 1])
    ax_wave.set_ylabel("Modulated\ncarrier", color=INK, rotation=0, labelpad=28, va="center")
    ax_wave.set_title(
        "QPSK: wave chopped by 90° phase shifts — each interval carries 2 bits",
        loc="left",
        fontsize=11,
        color=INK,
        pad=10,
    )
    ax_wave.tick_params(labelbottom=False, colors=INK2)
    for spine in ("top", "right", "bottom"):
        ax_wave.spines[spine].set_visible(False)
    ax_wave.spines["left"].set_color(INK2)

    # --- Bottom: dibit stream under each symbol (textbook bit-lane style) ---
    for k, bits in enumerate(DIBITS):
        key = (int(bits[0]), int(bits[1]))
        ax_bits.axvline(k, color=GRID, lw=0.9, ls="--")
        box = FancyBboxPatch(
            (k + 0.08, 0.22),
            0.84,
            0.56,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=DIBIT_COLOR[key],
            edgecolor=INK,
            linewidth=1.2,
        )
        ax_bits.add_patch(box)
        ax_bits.text(
            k + 0.5,
            0.50,
            dibit_str(bits),
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=INK,
            fontfamily="monospace",
        )
    ax_bits.axvline(n_sym, color=GRID, lw=0.9, ls="--")
    ax_bits.set_xlim(0, n_sym)
    ax_bits.set_ylim(0, 1)
    ax_bits.set_yticks([])
    ax_bits.set_xticks(np.arange(n_sym) + 0.5)
    ax_bits.set_xticklabels([f"T{k}" for k in range(n_sym)])
    ax_bits.set_xlabel(
        "Gray map: bit0 → sign(I), bit1 → sign(Q);  0 → +, 1 → −.  "
        "Phases ±45°, ±135° (neighbors differ by 90°).",
        color=INK2,
        fontsize=8,
        labelpad=10,
    )
    ax_bits.set_ylabel("Bits", color=INK, rotation=0, labelpad=28, va="center")
    for spine in ("top", "right", "left"):
        ax_bits.spines[spine].set_visible(False)
    ax_bits.spines["bottom"].set_color(INK2)
    ax_bits.tick_params(colors=INK2)

    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.18, hspace=0.08)

    OUT.mkdir(exist_ok=True)
    out_path = OUT / "qpsk_waveform_shape.png"
    fig.savefig(out_path, dpi=170)
    print(f"wrote {out_path}")
    for bits in DIBITS:
        print(f"  {dibit_str(bits)}  →  {phase_deg(bits):+7.1f}°")


if __name__ == "__main__":
    main()
