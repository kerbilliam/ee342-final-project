# Reference oracle (frozen)

`qpsk_link_sim.py` is the first full simulation, generated from a single AI prompt. It is kept unchanged
as a source of known answers. Do not edit it; the new code in `qpsk/` is checked against its results.

Known results (1e6 bits, seed 2026), uncoded BER:

| Eb/N0 [dB] | 2 sps | 4 sps | theory |
|---|---|---|---|
| 1 | 5.602e-2 | 5.601e-2 | 5.628e-2 |
| 2 | 3.750e-2 | 3.747e-2 | 3.751e-2 |
| 3 | 2.308e-2 | 2.308e-2 | 2.288e-2 |
| 4 | 1.252e-2 | 1.252e-2 | 1.250e-2 |

Run with `pip install -r requirements-reference.txt` then `python reference/qpsk_link_sim.py --uncoded-only`.
