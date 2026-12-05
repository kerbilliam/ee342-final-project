# Decision log

One line per decision: date, decision, reason. Newest at the bottom.

- 2026-12-04: Noise is specified as Eb/N0 (per information bit). Reason: standard for comparing modulations and codes; theory curves are stated in it.
- 2026-12-04: Simulate an oversampled ("continuous") waveform, not one sample per symbol. Reason: needed for pulse shaping, sampling/ADC effects and eye diagrams.
- 2026-12-04: Gray-coded QPSK, first bit -> sign of I, second bit -> sign of Q, 0 -> +. Reason: matches the reference script.
- 2026-12-04: reference/qpsk_link_sim.py is frozen as the oracle; new modular code is built from scratch and checked against it. Reason: the script was generated in one prompt and is not yet fully understood by the team.
- 2026-12-04: One repo, one branch per person, merges to master by pull request with a teammate's review.
- 2026-12-04: BER reporting: 0 errors in n bits -> one-sided upper bound 1 - (1-c)^(1/n) (about 3/n at 95%); errors > 0 -> two-sided Clopper-Pearson interval. Bits needed to claim BER < p with 0 errors: -ln(1-c)/p (about 3.0e9 for 1e-9 at 95%). Reason: with no errors only an upper limit makes sense, so the whole 5% goes on that side; this matches the 3/N rule in CLAUDE.md.
