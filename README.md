# EE 342 Final Project - IQ Modulation

QPSK and 16-QAM link simulation in Python. See `CLAUDE.md` for the project rules and interface contract,
and `decisions.md` for agreed decisions.

## Setup (once per clone)
```
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pre-commit install
pytest
```

## Layout
```
qpsk/          config.py (shared)  tx.py  rx.py  channel.py  metrics.py
tests/         pytest tests; must pass before every commit
experiments/   scripts that run sweeps and make figures
reference/     frozen oracle script and its known results
```

## Workflow
Work on your own branch, commit small, open a pull request to `master`, and have a teammate review it.
