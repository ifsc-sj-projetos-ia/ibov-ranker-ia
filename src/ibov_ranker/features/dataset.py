"""Montagem do painel (data x ação) com features, filtros de elegibilidade e alvo.

Alvo: y = 1 se o retorno da ação nos próximos H pregões > retorno do Ibovespa no mesmo período.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ibov_ranker.config import Config
from ibov_ranker.features.technical import (
    MARKET_FEATURES, STOCK_FEATURES, cross_sectional_rank, market_features, stock_features,
)
from ibov_ranker.ingest.prices import BENCHMARK_TICKER

log = logging.getLogger(__name__)

RANKED = [f"{c}_rk" for c in STOCK_FEATURES]
ALL_FEATURES = RANKED + MARKET_FEATURES


def model_features(cfg: Config) -> list[str]:
    """Lista de colunas que entram no modelo, conforme a config."""
    return ALL_FEATURES if cfg["model"].get("use_market_features", False) else list(RANKED)


def to_wide(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Pivota preços para matrizes largas no calendário de pregões do Ibovespa."""
    bench = prices[prices["ticker"] == BENCHMARK_TICKER].set_index("date")["close"].sort_index()
    stocks = prices[prices["ticker"] != BENCHMARK_TICKER]
    close = stocks.pivot(index="date", columns="ticker", values="close").reindex(bench.index)
    volume = stocks.pivot(index="date", columns="ticker", values="volume").reindex(bench.index)
    # Preenche no máximo 5 pregões sem negociação (feriado local, suspensão curta)
    close = close.ffill(limit=5)
    volume = volume.fillna(0)
    return close, volume, bench


def forward_return(close: pd.DataFrame | pd.Series, h: int) -> pd.DataFrame | pd.Series:
    """Retorno de t até t+h. É o ÚNICO lugar onde olhamos para o futuro (alvo)."""
    return close.shift(-h) / close - 1


def cdi_forward(cdi_daily_pct: pd.Series, h: int) -> pd.Series:
    """CDI acumulado entre t e t+h (retorno livre de risco do mesmo período)."""
    growth = (1 + cdi_daily_pct.fillna(0) / 100).cumprod()
    return growth.shift(-h) / growth - 1


def build_panel(prices: pd.DataFrame, macro: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    h = cfg.horizon
    flt = cfg["filters"]
    close, volume, ibov = to_wide(prices)
    dates = ibov.index

    macro = macro.set_index("date").sort_index()
    selic = macro["selic_meta_pct"].reindex(dates, method="ffill")
    cdi = macro["cdi_daily_pct"].reindex(dates)

    # --- elegibilidade (tudo conhecido em t) ---
    n_hist = close.notna().cumsum()
    avg_vol_brl = (close * volume).rolling(21, min_periods=15).mean()
    eligible = (
        (close >= flt["min_price"])
        & (avg_vol_brl >= flt["min_avg_volume_brl"])
        & (n_hist >= flt["min_history_days"])
    )

    # --- features ---
    feats = stock_features(close, volume, ibov)
    long_parts = {}
    for name, mat in feats.items():
        mat = mat.where(eligible)              # ranking só entre ações elegíveis
        long_parts[name] = mat.stack(future_stack=True)
        long_parts[f"{name}_rk"] = cross_sectional_rank(mat).stack(future_stack=True)

    # --- alvo ---
    fwd = forward_return(close, h)
    ibov_fwd = forward_return(ibov, h)
    long_parts["fwd_ret"] = fwd.stack(future_stack=True)
    long_parts["close"] = close.stack(future_stack=True)
    long_parts["eligible"] = eligible.stack(future_stack=True)

    panel = pd.DataFrame(long_parts)
    panel.index.names = ["date", "ticker"]
    panel = panel.reset_index()
    panel = panel[panel["eligible"]].drop(columns="eligible")

    mkt = market_features(ibov, selic)
    mkt["ibov_fwd"] = ibov_fwd
    mkt["cdi_fwd"] = cdi_forward(cdi, h)
    panel = panel.merge(mkt, left_on="date", right_index=True, how="left")

    panel["excess_fwd"] = panel["fwd_ret"] - panel["ibov_fwd"]
    panel["y"] = np.where(panel["excess_fwd"].isna(), np.nan, (panel["excess_fwd"] > 0).astype(float))

    setores = cfg.universe().set_index("ticker")["setor"]
    panel["setor"] = panel["ticker"].map(setores).fillna("Outros")

    # Descarta linhas sem as features essenciais (início do histórico)
    panel = panel.dropna(subset=ALL_FEATURES).reset_index(drop=True)
    log.info("Painel: %d linhas, %d datas, %d ações, %d sem alvo (datas recentes)",
             len(panel), panel["date"].nunique(), panel["ticker"].nunique(), panel["y"].isna().sum())
    return panel


def load_panel(cfg: Config, prices: pd.DataFrame | None = None, macro: pd.DataFrame | None = None,
               rebuild: bool = False) -> pd.DataFrame:
    path = cfg.processed_dir / "panel.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    from ibov_ranker.ingest.bcb import load_macro
    from ibov_ranker.ingest.prices import load_prices
    prices = load_prices(cfg) if prices is None else prices
    macro = load_macro(cfg) if macro is None else macro
    panel = build_panel(prices, macro, cfg)
    panel.to_parquet(path, index=False)
    return panel
