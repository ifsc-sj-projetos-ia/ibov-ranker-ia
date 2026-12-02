"""Treino e avaliação: walk-forward (CV) -> holdout final -> modelo "live".

Saídas:
  artifacts/oos_predictions.parquet  previsões fora da amostra de todos os modelos
  artifacts/model_holdout.joblib     LightGBM treinado até antes do holdout
  artifacts/model_live.joblib        LightGBM treinado com todos os dados rotulados (usado no app)
  reports/metrics.json               todas as métricas
"""
from __future__ import annotations

import itertools
import json
import logging
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd

from ibov_ranker.config import Config
from ibov_ranker.features.dataset import model_features
from ibov_ranker.models.backtest import run_backtest, summarize_backtest
from ibov_ranker.models.metrics import all_metrics
from ibov_ranker.models.validation import (
    assert_no_overlap, holdout_split, sample_dates, walk_forward_folds,
)
from ibov_ranker.models.zoo import LGBM, build_models

log = logging.getLogger(__name__)


def _train_rows(panel: pd.DataFrame, end: pd.Timestamp, sampled: pd.DatetimeIndex) -> pd.DataFrame:
    tr = panel[(panel["date"] <= end) & panel["date"].isin(sampled)]
    return tr.dropna(subset=["y"])


def cross_validate(panel: pd.DataFrame, cfg: Config, lgbm_params: dict | None = None,
                   only_lgbm: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Roda o walk-forward. Retorna (previsões OOS, métricas por fold)."""
    v = cfg["validation"]
    feats = model_features(cfg)
    params = lgbm_params or cfg["model"]["lgbm"]
    labeled = panel.dropna(subset=["y"])
    all_dates = pd.DatetimeIndex(panel["date"].unique())
    sampled = sample_dates(all_dates, cfg["sampling"]["train_every"])
    holdout_start = pd.Timestamp(v["holdout_start"])
    train_end_final, _ = holdout_split(all_dates, holdout_start, v["embargo"])
    folds = walk_forward_folds(all_dates, v["first_test_year"], holdout_start, v["embargo"])

    preds, rows = [], []
    for fold in folds:
        tr = _train_rows(labeled, fold.train_end, sampled)
        # validação vai até o fim do ano, mas nunca entra no embargo do holdout
        val_end = min(fold.val_end, train_end_final)
        va = labeled[(labeled["date"] >= fold.val_start) & (labeled["date"] <= val_end)].copy()
        if va.empty:
            continue
        assert_no_overlap(tr["date"].values, va["date"].values, all_dates, cfg.horizon)
        models = [LGBM(**params)] if only_lgbm else build_models(params)
        for m in models:
            m.fit(tr[feats], tr["y"].astype(int))
            va[m.name] = m.score(va[feats])
            met = all_metrics(va[va["date"].isin(sampled)].rename(columns={m.name: "score"}),
                              top=cfg["backtest"]["top_quantile"])
            rows.append({"fold": fold.name, "modelo": m.name, "n_train": len(tr), **met})
        va["periodo"] = "cv"
        preds.append(va)
        log.info("Fold %s: treino até %s (%d linhas), validação %d linhas",
                 fold.name, fold.train_end.date(), len(tr), len(va))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(rows)


def tune_lgbm(panel: pd.DataFrame, cfg: Config) -> tuple[dict, pd.DataFrame]:
    """Busca em grade pequena, escolhendo pela média do Rank IC no walk-forward.

    O holdout NÃO participa da escolha.
    """
    base = cfg["model"]["lgbm"]
    grid = {
        "num_leaves": [3, 7, 15],
        "min_child_samples": [500, 2000],
        "n_estimators": [150, 300],
    }
    results = []
    for values in itertools.product(*grid.values()):
        params = {**base, **dict(zip(grid.keys(), values))}
        _, folds = cross_validate(panel, cfg, params, only_lgbm=True)
        results.append({**dict(zip(grid.keys(), values)),
                        "rank_ic": folds["rank_ic_mean"].mean(),
                        "roc_auc": folds["roc_auc"].mean(),
                        "rank_ic_std_folds": folds["rank_ic_mean"].std()})
        log.info("Tuning %s -> IC %.4f", values, results[-1]["rank_ic"])
    res = pd.DataFrame(results).sort_values("rank_ic", ascending=False)
    best = {**base, **{k: int(res.iloc[0][k]) for k in grid}}
    return best, res


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) else round(float(obj), 6)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def train_and_evaluate(panel: pd.DataFrame, cfg: Config, tune: bool = False) -> dict:
    v = cfg["validation"]
    feats = model_features(cfg)
    top = cfg["backtest"]["top_quantile"]
    cost = cfg["backtest"]["cost_bps"]
    all_dates = pd.DatetimeIndex(panel["date"].unique())
    sampled = sample_dates(all_dates, cfg["sampling"]["train_every"])
    labeled = panel.dropna(subset=["y"])
    params = deepcopy(cfg["model"]["lgbm"])
    report: dict = {}

    if tune:
        params, tuning = tune_lgbm(panel, cfg)
        tuning.to_csv(cfg.path("reports") / "tuning.csv", index=False)
        report["tuning_best_params"] = {k: params[k] for k in ["num_leaves", "min_child_samples", "n_estimators"]}

    # 1) Walk-forward
    cv_preds, cv_folds = cross_validate(panel, cfg, params)
    cv_folds.to_csv(cfg.path("reports") / "cv_folds.csv", index=False)
    model_names = cv_folds["modelo"].unique().tolist()

    # 2) Holdout: treina tudo até o embargo, avalia no período nunca visto
    holdout_start = pd.Timestamp(v["holdout_start"])
    train_end, hold_first = holdout_split(all_dates, holdout_start, v["embargo"])
    tr = _train_rows(labeled, train_end, sampled)
    ho = labeled[labeled["date"] >= hold_first].copy()
    assert_no_overlap(tr["date"].values, ho["date"].values, all_dates, cfg.horizon)
    holdout_metrics = {}
    lgbm_holdout = None
    for m in build_models(params):
        m.fit(tr[feats], tr["y"].astype(int))
        ho[m.name] = m.score(ho[feats])
        holdout_metrics[m.name] = all_metrics(ho[ho["date"].isin(sampled)].rename(columns={m.name: "score"}), top=top)
        if isinstance(m, LGBM):
            lgbm_holdout = m
    ho["periodo"] = "holdout"
    joblib.dump(lgbm_holdout, cfg.artifacts_dir / "model_holdout.joblib")

    # 3) Modelo live: todos os dados rotulados (para pontuar a data mais recente)
    tr_live = _train_rows(labeled, labeled["date"].max(), sampled)
    live = LGBM(**params).fit(tr_live[feats], tr_live["y"].astype(int))
    joblib.dump(live, cfg.artifacts_dir / "model_live.joblib")

    # 4) Backtests
    oos = pd.concat([cv_preds, ho], ignore_index=True)
    keep = ["date", "ticker", "setor", "periodo", "y", "fwd_ret", "excess_fwd", "ibov_fwd", "cdi_fwd"] + model_names
    oos[keep].to_parquet(cfg.artifacts_dir / "oos_predictions.parquet", index=False)

    backtests = {}
    for periodo, part in oos.groupby("periodo"):
        backtests[periodo] = {}
        for name in model_names:
            bt = run_backtest(part.rename(columns={name: "score"}), cfg.horizon, top, cost)
            bt.to_parquet(cfg.artifacts_dir / f"backtest_{periodo}_{name}.parquet")
            backtests[periodo][name] = summarize_backtest(bt)

    cv_summary = cv_folds.groupby("modelo").mean(numeric_only=True).drop(columns=["n_train"]).to_dict(orient="index")
    report.update({
        "config": {"horizon": cfg.horizon, "holdout_start": str(hold_first.date()),
                   "train_end_holdout": str(train_end.date()), "lgbm_params": params,
                   "n_features": len(feats), "features": feats},
        "cv_mean": cv_summary,
        "holdout": holdout_metrics,
        "backtest": backtests,
        "feature_importance": (live.feature_importance() / live.feature_importance().sum()).round(4).to_dict(),
    })
    report = _to_jsonable(report)
    with open(cfg.path("reports") / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report
