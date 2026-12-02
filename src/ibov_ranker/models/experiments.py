"""Experimentos de ablação no walk-forward (reproduz a tabela de reports/experimentos.md).

Pergunta: o que ajuda o LightGBM a ranquear melhor?
  - incluir features de mercado/macro (Selic, regime do Ibovespa)?
  - mais ou menos regularização?
"""
from __future__ import annotations

import logging
from copy import deepcopy

import pandas as pd

from ibov_ranker.config import Config
from ibov_ranker.models.train import cross_validate

log = logging.getLogger(__name__)

VARIANTS = [
    ("todas as features, pouco regularizado", True, {"num_leaves": 15, "min_child_samples": 200, "n_estimators": 400, "learning_rate": 0.03}),
    ("só ações, pouco regularizado", False, {"num_leaves": 15, "min_child_samples": 200, "n_estimators": 400, "learning_rate": 0.03}),
    ("todas as features, regularizado", True, {"num_leaves": 7, "min_child_samples": 1000, "n_estimators": 200, "learning_rate": 0.03}),
    ("só ações, regularizado", False, {"num_leaves": 7, "min_child_samples": 1000, "n_estimators": 200, "learning_rate": 0.03}),
    ("só ações, muito regularizado (escolhido)", False, {"num_leaves": 3, "min_child_samples": 2000, "n_estimators": 300, "learning_rate": 0.02}),
]


def run_experiments(panel: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows = []
    for label, use_mkt, overrides in VARIANTS:
        c = Config(deepcopy(cfg.raw))
        c.raw["model"]["use_market_features"] = use_mkt
        params = {**c["model"]["lgbm"], **overrides}
        _, folds = cross_validate(panel, c, params, only_lgbm=True)
        rows.append({
            "variante": label,
            "roc_auc": folds["roc_auc"].mean(),
            "rank_ic": folds["rank_ic_mean"].mean(),
            "folds_ic_positivo": f"{(folds['rank_ic_mean'] > 0).sum()}/{len(folds)}",
            "precision_top20": folds["precision_top20"].mean(),
        })
        log.info("%s -> IC %.4f", label, rows[-1]["rank_ic"])
    df = pd.DataFrame(rows)
    out = cfg.path("reports")
    df.to_csv(out / "experimentos.csv", index=False)
    with open(out / "experimentos.md", "w", encoding="utf-8") as f:
        f.write("# Experimentos de ablação (walk-forward 2016–2025)\n\n")
        f.write("Métricas médias nos folds anuais. Gerado por `ibov-ranker experiments`.\n\n")
        f.write(df.round(4).to_markdown(index=False))
        f.write("\n")
    return df
