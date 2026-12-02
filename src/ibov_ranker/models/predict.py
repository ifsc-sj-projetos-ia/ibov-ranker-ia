"""Pontua a data mais recente com o modelo live e gera o ranking + explicações."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from ibov_ranker.config import Config
from ibov_ranker.features.dataset import model_features
from ibov_ranker.features.technical import STOCK_FEATURES

SIGNALS = {"favoravel": "Favorável", "neutro": "Neutro", "desfavoravel": "Desfavorável"}


def signal_from_pct(pct: float, top: float = 0.2) -> str:
    if pct > 1 - top:
        return SIGNALS["favoravel"]
    if pct <= top:
        return SIGNALS["desfavoravel"]
    return SIGNALS["neutro"]


def score_latest(panel: pd.DataFrame, cfg: Config, as_of: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retorna (ranking, contribuições SHAP) para a data `as_of` (padrão: a mais recente)."""
    model = joblib.load(cfg.artifacts_dir / "model_live.joblib")
    feats = model_features(cfg)
    as_of = as_of or panel["date"].max()
    cur = panel[panel["date"] == as_of].copy().set_index("ticker")

    cur["prob"] = model.score(cur[feats])
    cur["percentil"] = cur["prob"].rank(pct=True)
    cur["rank"] = cur["prob"].rank(ascending=False, method="first").astype(int)
    top = cfg["backtest"]["top_quantile"]
    cur["sinal"] = cur["percentil"].apply(lambda p: signal_from_pct(p, top))

    contrib = model.contributions(cur[feats])
    ranking = cur[["setor", "close", "prob", "percentil", "rank", "sinal"] + STOCK_FEATURES].sort_values("rank")
    ranking.insert(0, "data", as_of)
    ranking = ranking.reset_index()
    return ranking, contrib.loc[ranking["ticker"]]


def save_latest(panel: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    ranking, contrib = score_latest(panel, cfg)
    ranking.to_parquet(cfg.artifacts_dir / "ranking_latest.parquet", index=False)
    contrib.to_parquet(cfg.artifacts_dir / "contrib_latest.parquet")
    return ranking


def to_probability(log_odds: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-log_odds))
