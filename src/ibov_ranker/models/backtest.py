"""Backtest simples e honesto do ranking.

A cada H pregões (sem sobreposição): compra em pesos iguais as ações no top `q` do score,
segura por H pregões, paga custo de transação proporcional ao giro.

Compara com:
  - Ibovespa (o que o alvo tenta bater)
  - Média igualitária de todo o universo (separa o efeito "pesos iguais" do efeito "ranking")
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 252 / 21


def rebalance_dates(dates: pd.Series | pd.DatetimeIndex, horizon: int) -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(sorted(pd.unique(dates)))
    return cal[::horizon]


def run_backtest(df: pd.DataFrame, horizon: int, top: float = 0.2, cost_bps: float = 10,
                 score_col: str = "score") -> pd.DataFrame:
    """df precisa de: date, ticker, score, fwd_ret, ibov_fwd, cdi_fwd."""
    df = df.dropna(subset=["fwd_ret"])
    rdates = rebalance_dates(df["date"], horizon)
    rows = []
    prev_w = pd.Series(dtype=float)
    for d in rdates:
        g = df[df["date"] == d]
        if len(g) < 10:
            continue
        n_top = max(int(round(len(g) * top)), 1)
        picks = g.nlargest(n_top, score_col)
        w = pd.Series(1 / n_top, index=picks["ticker"].values)
        turnover = w.subtract(prev_w, fill_value=0).abs().sum()   # 2.0 = troca total
        cost = turnover * cost_bps / 1e4
        gross = float(picks["fwd_ret"].mean())
        rows.append({
            "date": d,
            "estrategia": gross - cost,
            "estrategia_bruta": gross,
            "universo_eq": float(g["fwd_ret"].mean()),
            "ibovespa": float(g["ibov_fwd"].iloc[0]),
            "cdi": float(g["cdi_fwd"].iloc[0]),
            "turnover": turnover,
            "n": n_top,
        })
        # os pesos "andam" com os preços até o próximo rebalanceamento
        drift = w * (1 + picks.set_index("ticker")["fwd_ret"])
        prev_w = drift / drift.sum()
    return pd.DataFrame(rows).set_index("date")


def perf_stats(ret: pd.Series, rf: pd.Series | None = None) -> dict[str, float]:
    """Estatísticas de uma série de retornos por período de H pregões."""
    ret = ret.dropna()
    if ret.empty:
        return {}
    equity = (1 + ret).cumprod()
    years = len(ret) / PERIODS_PER_YEAR
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    vol = ret.std() * np.sqrt(PERIODS_PER_YEAR)
    excess = ret - (rf.reindex(ret.index).fillna(0) if rf is not None else 0)
    sharpe = excess.mean() / excess.std() * np.sqrt(PERIODS_PER_YEAR) if excess.std() > 0 else np.nan
    mdd = (equity / equity.cummax() - 1).min()
    return {
        "retorno_total": float(equity.iloc[-1] - 1),
        "cagr": float(cagr),
        "volatilidade": float(vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(mdd),
        "periodos": int(len(ret)),
    }


def summarize_backtest(bt: pd.DataFrame) -> dict[str, dict[str, float]]:
    out = {}
    for col in ["estrategia", "estrategia_bruta", "universo_eq", "ibovespa", "cdi"]:
        out[col] = perf_stats(bt[col], bt["cdi"])
    out["estrategia"]["hit_rate_vs_ibov"] = float((bt["estrategia"] > bt["ibovespa"]).mean())
    out["estrategia"]["turnover_medio"] = float(bt["turnover"].mean())
    return out
