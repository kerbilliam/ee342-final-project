# Project brief for AI coding tools

EE 342 final project: simulate QPSK (and later 16-QAM) links in Python and answer the question
**how much noise can each scheme take before BER rises above 1e-9, and how can errors be mitigated?**
Three people work on separate parts. This file keeps every AI tool working to the same rules.
(Draft: the team will replace this with the full master brief.)

## Ownership: only edit your owner's files
| Area | Files | Owner |
|---|---|---|
| Encoding (transmitter) | `qpsk/tx.py` | encoding owner |
| Decoding (receiver) | `qpsk/rx.py` | decoding owner |
| Channel, noise, measurement, tests | `qpsk/channel.py`, `qpsk/metrics.py`, `tests/` | testing owner |
| Shared parameters | `qpsk/config.py` | whole team: change only after agreement, log in `decisions.md` |
| Reference oracle | `reference/` | nobody: frozen, never edit |

If a task needs a change in someone else's file, stop and say so instead of making it.

## Interface contract
- Bits: numpy `int8`/`uint8` array of 0s and 1s, length a multiple of `config.BITS_PER_SYMBOL`.
- Symbols: `complex128`, average symbol energy 1.
- QPSK mapping (Gray): first bit sets the sign of I, second bit the sign of Q, bit 0 -> +, bit 1 -> -.
  Symbols are `(±1 ± 1j)/sqrt(2)`. Same table as `QPSK_TABLE` in the reference script.
- Waveform: oversampled at `config.SPS_ANALOG` samples per symbol, RRC pulse shaping (`config.BETA`, `config.SPAN`).
- Noise level is always specified as **Eb/N0 in dB, per information bit**.
- Every function that adds filter delay documents it, and the receiver returns bits already aligned with the transmitted bits.

## Coding rules (no black boxes)
- Core code uses numpy, scipy and matplotlib only. Communication libraries (commpy, pyldpc, ...) may be used only as an independent cross-check, never as the implementation.
- Every function has a docstring stating the maths it implements (equation and why), plus input/output shapes and units.
- Keep functions small: one idea per function.
- All randomness comes from `np.random.default_rng(config.SEED)` (or generators passed in), so results are reproducible.
- No magic numbers: take parameters from `qpsk/config.py`.
- Every new function gets a test in `tests/`. `pytest` must pass before committing.
- When explaining or writing code, state assumptions explicitly. If something is uncertain, say so instead of guessing.

## Validation
- `reference/qpsk_link_sim.py` is the frozen oracle. Its uncoded BER at 2 and 4 samples/symbol matches theory
  `0.5*erfc(sqrt(Eb/N0))`. New code is checked against both.
- A BER of zero errors in N bits is reported as an upper bound (about 3/N at 95% confidence), never as 0.

## Records
- `decisions.md`: one line per decision with the reason. Check it before proposing changes to agreed choices.
