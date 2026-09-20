import pytest

from mediot_shield.trust import train_engine


@pytest.fixture(scope="session")
def engine():
    """A small, fast engine: enough runs to see every attack type, few enough to keep tests quick."""
    return train_engine(n_if_runs=2, n_xgb_runs=4, ticks=1000, n_devices=6, seed=0, log=lambda *a: None)
