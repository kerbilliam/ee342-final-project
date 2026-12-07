"""Shared simulation parameters: the single source of truth for the whole team.

Values are copied from reference/qpsk_link_sim.py so the new modules can be checked against it.
Changing anything here changes everyone's results: agree it with the team and log it in
decisions.md first.
"""

# Symbol timing and carrier
RS = 1e6  # symbol rate [symbols/s]
FC = 10e6  # carrier frequency [Hz]

# Pulse shaping: root-raised cosine (RRC)
BETA = 0.35  # roll-off; occupied bandwidth is about RS * (1 + BETA)
SPAN = 10  # filter length [symbols]

# Sampling
SPS_ANALOG = 64  # samples per symbol on the "analog" (fine) grid
FS_ANALOG = SPS_ANALOG * RS  # [samples/s]

# Bits per symbol: 2 for QPSK, 4 for 16-QAM
BITS_PER_SYMBOL = 2

# Reproducibility: every random draw must come from np.random.default_rng(SEED) or a child of it
SEED = 2026
