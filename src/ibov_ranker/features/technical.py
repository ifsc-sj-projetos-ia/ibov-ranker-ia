"""Features técnicas calculadas em matrizes largas (datas x tickers).

Regra de ouro: toda feature na data t usa SOMENTE informação até o fechamento de t.
Os testes em tests/test_no_lookahead.py verificam isso.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Nome legível de cada feature (usado nas explicações em texto e no app)
FEATURE_LABELS: dict[str, str] = {
    "ret_1m": "retorno de 1 mês",
    "ret_3m": "retorno de 3 meses",
    "ret_6m": "retorno de 6 meses",
    "mom_12_1": "momentum 12-1 meses",
    "rel_ret_1m": "retorno de 1 mês vs Ibovespa",
    "rel_ret_3m": "retorno de 3 meses vs Ibovespa",
    "vol_20d": "volatilidade de 20 dias",
    "vol_60d": "volatilidade de 60 dias",
    "rsi_14": "RSI de 14 dias",
    "dist_ma50": "distância da média de 50 dias",
    "dist_ma200": "distância da média de 200 dias",
    "drawdown_252": "queda desde a máxima de 1 ano",
    "beta_60d": "beta de 60 dias",
    "liq_log": "liquidez (volume financeiro)",
    "vol_ratio": "volume recente vs média",
    "ibov_ret_1m": "retorno de 1 mês do Ibovespa",
    "ibov_vol_20d": "volatilidade do Ibovespa",
    "selic": "Selic meta",
    "selic_chg_3m": "variação da Selic em 3 meses",
}

# Features por ação (entram ranqueadas cross-sectionalmente)
STOCK_FEATURES = [
    "ret_1m", "ret_3m", "ret_6m", "mom_12_1", "rel_ret_1m", "rel_ret_3m",
    "vol_20d", "vol_60d", "rsi_14", "dist_ma50", "dist_ma200", "drawdown_252",
    "beta_60d", "liq_log", "vol_ratio",
]
# Features de mercado/macro (mesmo valor para todas as ações na data)
MARKET_FEATURES = ["ibov_ret_1m", "ibov_vol_20d", "selic", "selic_chg_3m"]


def _rsi(close: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _rolling_beta(rets: pd.DataFrame, mkt: pd.Series, window: int = 60) -> pd.DataFrame:
    mkt_var = mkt.rolling(window, min_periods=window // 2).var()
    cov = rets.rolling(window, min_periods=window // 2).cov(mkt)
    return cov.div(mkt_var, axis=0)


def stock_features(close: pd.DataFrame, volume: pd.DataFrame, ibov: pd.Series) -> dict[str, pd.DataFrame]:
    """Calcula as features por ação. Entradas alinhadas no calendário do Ibovespa."""
    rets = close.pct_change(fill_method=None)
    ibov_rets = ibov.pct_change()
    ma50 = close.rolling(50, min_periods=40).mean()
    ma200 = close.rolling(200, min_periods=150).mean()
    vol_brl = close * volume

    f = {
        "ret_1m": close.pct_change(21, fill_method=None),
        "ret_3m": close.pct_change(63, fill_method=None),
        "ret_6m": close.pct_change(126, fill_method=None),
        # momentum clássico: retorno de t-252 a t-21 (pula o último mês, que tende a reverter)
        "mom_12_1": close.shift(21) / close.shift(TRADING_DAYS) - 1,
        "vol_20d": rets.rolling(20, min_periods=15).std() * np.sqrt(TRADING_DAYS),
        "vol_60d": rets.rolling(60, min_periods=45).std() * np.sqrt(TRADING_DAYS),
        "rsi_14": _rsi(close),
        "dist_ma50": close / ma50 - 1,
        "dist_ma200": close / ma200 - 1,
        "drawdown_252": close / close.rolling(TRADING_DAYS, min_periods=126).max() - 1,
        "beta_60d": _rolling_beta(rets, ibov_rets),
        "liq_log": np.log1p(vol_brl.rolling(21, min_periods=15).mean()),
        "vol_ratio": vol_brl.rolling(5, min_periods=3).mean() / vol_brl.rolling(60, min_periods=40).mean(),
    }
    f["rel_ret_1m"] = f["ret_1m"].sub(ibov.pct_change(21), axis=0)
    f["rel_ret_3m"] = f["ret_3m"].sub(ibov.pct_change(63), axis=0)
    return f


def market_features(ibov: pd.Series, selic: pd.Series) -> pd.DataFrame:
    """Features de regime de mercado, indexadas por data."""
    ibov_rets = ibov.pct_change()
    return pd.DataFrame({
        "ibov_ret_1m": ibov.pct_change(21),
        "ibov_vol_20d": ibov_rets.rolling(20, min_periods=15).std() * np.sqrt(TRADING_DAYS),
        "selic": selic,
        "selic_chg_3m": selic - selic.shift(63),
    })


def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Percentil (0-1) de cada ação entre as ações válidas da mesma data."""
    return df.rank(axis=1, pct=True)
