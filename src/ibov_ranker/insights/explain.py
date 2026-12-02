"""Explicações em linguagem natural a partir dos valores SHAP (templates determinísticos).

Nenhum número aqui é inventado: tudo vem do ranking e das contribuições do modelo.
"""
from __future__ import annotations

import pandas as pd

from ibov_ranker.features.technical import FEATURE_LABELS

PCT_FEATURES = {"ret_1m", "ret_3m", "ret_6m", "mom_12_1", "rel_ret_1m", "rel_ret_3m",
                "vol_20d", "vol_60d", "dist_ma50", "dist_ma200", "drawdown_252"}


def _fmt_value(feat: str, value: float) -> str:
    if pd.isna(value):
        return "n/d"
    if feat in PCT_FEATURES:
        return f"{value:+.1%}" if not feat.startswith("vol_") else f"{value:.0%} a.a."
    if feat == "liq_log":
        import math
        return f"R$ {math.expm1(value) / 1e6:,.0f} mi/dia"
    return f"{value:.2f}"


def top_drivers(contrib_row: pd.Series, raw_row: pd.Series, k: int = 3) -> tuple[list[dict], list[dict]]:
    """Fatores que mais puxaram a probabilidade para cima e para baixo."""
    c = contrib_row.drop(labels=["_bias"], errors="ignore")
    out = []
    for col, val in c.items():
        feat = col.removesuffix("_rk")
        out.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "contrib": float(val),
            "valor": _fmt_value(feat, raw_row.get(feat)),
            "percentil": float(raw_row.get(col, float("nan"))) if col in raw_row else None,
        })
    out.sort(key=lambda d: d["contrib"])
    neg = [d for d in out if d["contrib"] < 0][:k]
    pos = [d for d in reversed(out) if d["contrib"] > 0][:k]
    return pos, neg


def explain_stock(ticker: str, ranking: pd.DataFrame, contrib: pd.DataFrame, k: int = 3) -> str:
    row = ranking.set_index("ticker").loc[ticker]
    pos, neg = top_drivers(contrib.loc[ticker], row, k)
    n = len(ranking)
    lines = [
        f"**{ticker}** ({row['setor']}): probabilidade estimada de {row['prob']:.0%} de superar o "
        f"Ibovespa nos próximos 21 pregões — posição {int(row['rank'])} de {n} (sinal: **{row['sinal']}**)."
    ]
    if pos:
        lines.append("A favor: " + "; ".join(f"{d['label']} ({d['valor']})" for d in pos) + ".")
    if neg:
        lines.append("Contra: " + "; ".join(f"{d['label']} ({d['valor']})" for d in neg) + ".")
    return " ".join(lines)


def explain_portfolio(report, ranking: pd.DataFrame) -> str:
    """Resumo textual da carteira combinando métricas de risco e sinais do modelo."""
    s = report.stats
    pos = report.positions.merge(ranking[["ticker", "sinal", "prob"]], on="ticker", how="left")
    fav = pos[pos["sinal"] == "Favorável"]["ticker"].tolist()
    desf = pos[pos["sinal"] == "Desfavorável"]["ticker"].tolist()
    parts = [
        f"Nos últimos 12 meses, a carteira atual teria rendido {s['retorno_12m']:+.1%}, contra "
        f"{s['ibov_12m']:+.1%} do Ibovespa e {s['cdi_12m']:+.1%} do CDI, com volatilidade de "
        f"{s['volatilidade']:.0%} a.a. e queda máxima de {s['max_drawdown']:.0%}.",
        f"O beta é {s['beta']:.2f} (sensibilidade ao Ibovespa) e a carteira equivale a "
        f"{s['n_efetivo']:.1f} posições de mesmo peso.",
    ]
    if fav:
        parts.append(f"Sinal favorável do modelo: {', '.join(fav)}.")
    if desf:
        parts.append(f"Sinal desfavorável do modelo: {', '.join(desf)}.")
    if report.alerts:
        parts.append(f"Há {len(report.alerts)} alerta(s) de risco listados abaixo.")
    return " ".join(parts)
