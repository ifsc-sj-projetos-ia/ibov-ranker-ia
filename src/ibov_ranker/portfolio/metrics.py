"""Métricas e alertas de carteira.

Entrada: posições (ticker, quantidade, preco_medio) e o histórico de preços.
O risco é estimado com os pesos ATUAIS aplicados ao último ano de retornos
(aproximação comum: "como a carteira de hoje teria se comportado").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class Thresholds:
    max_position: float = 0.25        # nenhuma ação acima de 25% da carteira
    max_sector: float = 0.40          # nenhum setor acima de 40%
    max_avg_corr: float = 0.60        # correlação média entre posições
    max_drawdown: float = -0.20       # queda máxima tolerada no último ano
    min_positions: int = 5


@dataclass
class PortfolioReport:
    positions: pd.DataFrame
    sectors: pd.Series
    stats: dict[str, float]
    corr: pd.DataFrame
    equity: pd.DataFrame
    alerts: list[str] = field(default_factory=list)


def read_positions(path_or_buffer) -> pd.DataFrame:
    df = pd.read_csv(path_or_buffer)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"ticker", "quantidade", "preco_medio"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV precisa das colunas {sorted(required)}")
    df["ticker"] = df["ticker"].str.upper().str.replace(".SA", "", regex=False).str.strip()
    return df.groupby("ticker", as_index=False).agg(
        quantidade=("quantidade", "sum"),
        preco_medio=("preco_medio", lambda s: float(np.average(s, weights=df.loc[s.index, "quantidade"]))),
    )


def _max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def analyze(positions: pd.DataFrame, close: pd.DataFrame, ibov: pd.Series, cdi_daily_pct: pd.Series,
            sectors: pd.Series, lookback: int = TRADING_DAYS, th: Thresholds | None = None) -> PortfolioReport:
    """close: matriz larga (datas x tickers); ibov e cdi indexados por data."""
    th = th or Thresholds()
    pos = positions.copy()
    unknown = sorted(set(pos["ticker"]) - set(close.columns))
    pos = pos[pos["ticker"].isin(close.columns)]
    if pos.empty:
        raise ValueError("Nenhum ticker da carteira tem dados de preço.")

    last = close.ffill().iloc[-1]
    pos["preco_atual"] = pos["ticker"].map(last)
    pos["valor"] = pos["quantidade"] * pos["preco_atual"]
    pos["custo"] = pos["quantidade"] * pos["preco_medio"]
    pos["resultado_pct"] = pos["valor"] / pos["custo"] - 1
    pos["peso"] = pos["valor"] / pos["valor"].sum()
    pos["setor"] = pos["ticker"].map(sectors).fillna("Outros")
    pos = pos.sort_values("peso", ascending=False).reset_index(drop=True)

    w = pos.set_index("ticker")["peso"]
    rets = close[w.index].pct_change(fill_method=None).iloc[-lookback:].fillna(0)
    port = rets @ w
    mkt = ibov.pct_change().reindex(rets.index).fillna(0)
    rf = (cdi_daily_pct.reindex(rets.index).fillna(0) / 100)

    ann_ret = (1 + port).prod() ** (TRADING_DAYS / len(port)) - 1
    vol = port.std() * np.sqrt(TRADING_DAYS)
    excess = port - rf
    downside = excess[excess < 0].std() * np.sqrt(TRADING_DAYS)
    corr = rets.corr()
    n = len(w)
    avg_corr = float((corr.values.sum() - n) / (n * (n - 1))) if n > 1 else np.nan
    equity = pd.DataFrame({
        "Carteira": (1 + port).cumprod(),
        "Ibovespa": (1 + mkt).cumprod(),
        "CDI": (1 + rf).cumprod(),
    })

    stats = {
        "valor_total": float(pos["valor"].sum()),
        "resultado_total_pct": float(pos["valor"].sum() / pos["custo"].sum() - 1),
        "retorno_12m": float(equity["Carteira"].iloc[-1] - 1),
        "ibov_12m": float(equity["Ibovespa"].iloc[-1] - 1),
        "cdi_12m": float(equity["CDI"].iloc[-1] - 1),
        "retorno_anualizado": float(ann_ret),
        "volatilidade": float(vol),
        "sharpe": float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS)) if excess.std() > 0 else np.nan,
        "sortino": float(excess.mean() * TRADING_DAYS / downside) if downside > 0 else np.nan,
        "max_drawdown": _max_drawdown(equity["Carteira"]),
        "beta": float(np.cov(port, mkt)[0, 1] / mkt.var()) if mkt.var() > 0 else np.nan,
        "hhi": float((w ** 2).sum()),
        "n_efetivo": float(1 / (w ** 2).sum()),   # nº "equivalente" de posições iguais
        "corr_media": avg_corr,
    }
    sec = pos.groupby("setor")["peso"].sum().sort_values(ascending=False)

    alerts = []
    if unknown:
        alerts.append(f"Sem dados de preço para: {', '.join(unknown)} (ignorados na análise).")
    for _, r in pos[pos["peso"] > th.max_position].iterrows():
        alerts.append(f"Concentração: {r['ticker']} representa {r['peso']:.0%} da carteira (limite {th.max_position:.0%}).")
    for s, p in sec[sec > th.max_sector].items():
        alerts.append(f"Concentração setorial: {s} soma {p:.0%} da carteira (limite {th.max_sector:.0%}).")
    if n < th.min_positions:
        alerts.append(f"Apenas {n} posições: diversificação baixa (sugerido ≥ {th.min_positions}).")
    if n > 1 and avg_corr > th.max_avg_corr:
        alerts.append(f"Correlação média entre posições alta ({avg_corr:.2f}): os ativos tendem a cair juntos.")
    if stats["max_drawdown"] < th.max_drawdown:
        alerts.append(f"Queda máxima de {stats['max_drawdown']:.0%} no último ano (limite {th.max_drawdown:.0%}).")
    return PortfolioReport(pos, sec, stats, corr, equity, alerts)
