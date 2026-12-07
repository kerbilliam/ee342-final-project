"""Smoke test: the package imports and the shared config is consistent."""

from qpsk import config


def test_config_consistent():
    assert config.FS_ANALOG == config.SPS_ANALOG * config.RS
    assert config.BITS_PER_SYMBOL in (2, 4)
    assert 0 < config.BETA <= 1
