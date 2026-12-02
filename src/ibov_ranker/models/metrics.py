"""Métricas de classificação e de ranking.

Regra de decisão (classificação): em cada data, as ações na metade de cima do score
são classificadas como "vai superar o Ibovespa" (1). Usamos uma regra por ranking porque
o objetivo do sistema é ORDENAR ações; um limiar fixo de probabilidade (0,5) é instável
quando o mercado inteiro sobe ou cai.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def rank_decision(df: pd.DataFrame, score_col: str = "score", q: float = 0.5) -> pd.Series:
    """1 se o score está no top (1-q) da data."""
    pct = df.groupby("date")[score_col].rank(pct=True, method="first")
    return (pct > q).astype(int)


def classification_metrics(df: pd.DataFrame, score_col: str = "score") -> dict[str, float]:
    y = df["y"].astype(int)
    pred = rank_decision(df, score_col)
    out = {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "base_rate": float(y.mean()),
    }
    out["roc_auc"] = roc_auc_score(y, df[score_col]) if df[score_col].nunique() > 1 else 0.5
    return out


def rank_ic(df: pd.DataFrame, score_col: str = "score", target_col: str = "excess_fwd") -> pd.Series:
    """Information Coefficient: correlação de Spearman entre score e retorno futuro, por data."""
    def _ic(g: pd.DataFrame) -> float:
        if g[score_col].nunique() < 2 or len(g) < 10:
            return np.nan
        return spearmanr(g[score_col], g[target_col]).statistic
    return df.groupby("date")[[score_col, target_col]].apply(_ic).dropna()


def precision_at_top(df: pd.DataFrame, score_col: str = "score", top: float = 0.2) -> float:
    """% das ações no top `top` do score que de fato superaram o Ibovespa."""
    pct = df.groupby("date")[score_col].rank(pct=True, method="first")
    sel = df[pct > 1 - top]
    return float(sel["y"].mean())


def all_metrics(df: pd.DataFrame, score_col: str = "score", top: float = 0.2) -> dict[str, float]:
    m = classification_metrics(df, score_col)
    ic = rank_ic(df, score_col)
    m["rank_ic_mean"] = float(ic.mean()) if len(ic) else np.nan
    # t-stat do IC (dates amostradas a cada 5 pregões ainda têm sobreposição; é indicativo)
    m["rank_ic_tstat"] = float(ic.mean() / ic.std() * np.sqrt(len(ic))) if len(ic) > 1 and ic.std() > 0 else np.nan
    m[f"precision_top{int(top * 100)}"] = precision_at_top(df, score_col, top)
    m["n_obs"] = int(len(df))
    return m
