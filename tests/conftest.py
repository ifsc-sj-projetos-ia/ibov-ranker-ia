"""Dados sintéticos: os testes rodam offline e em segundos."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ibov_ranker.config import Config, load_config

N_TICKERS = 30
N_DAYS = 900


@pytest.fixture(scope="session")
def cfg() -> Config:
    c = Config(deepcopy(load_config().raw))
    c.raw["filters"]["min_avg_volume_brl"] = 0
    return c


def make_prices(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=N_DAYS)
    mkt = rng.normal(0.0004, 0.012, N_DAYS)
    rows = []
    for i in range(N_TICKERS):
        beta = rng.uniform(0.5, 1.5)
        r = beta * mkt + rng.normal(0, 0.015, N_DAYS)
        close = 20 * np.exp(np.cumsum(r))
        vol = rng.integers(1e5, 1e6, N_DAYS)
        rows.append(pd.DataFrame({"date": dates, "ticker": f"TST{i:02d}", "open": close, "high": close * 1.01,
                                  "low": close * 0.99, "close": close, "volume": vol}))
    ibov = 100000 * np.exp(np.cumsum(mkt))
    rows.append(pd.DataFrame({"date": dates, "ticker": "IBOV", "open": ibov, "high": ibov, "low": ibov,
                              "close": ibov, "volume": 0}))
    return pd.concat(rows, ignore_index=True)


def make_macro() -> pd.DataFrame:
    dates = pd.bdate_range("2018-01-01", periods=N_DAYS)
    return pd.DataFrame({"date": dates, "cdi_daily_pct": 0.04, "selic_meta_pct": 10.0})


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    return make_prices()


@pytest.fixture(scope="session")
def macro() -> pd.DataFrame:
    return make_macro()
