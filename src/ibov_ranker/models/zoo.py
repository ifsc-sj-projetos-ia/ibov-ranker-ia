"""Modelos comparados: 2 baselines triviais, 1 linear e o modelo principal (LightGBM).

Todos expõem a mesma interface: fit(X, y) e score(X) -> array (maior = melhor).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MajorityBaseline:
    """Sempre prevê a mesma probabilidade (taxa base). AUC = 0,5 por construção."""
    name = "maioria"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MajorityBaseline":
        self.p_ = float(y.mean())
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        # ruído ínfimo só para desempatar o ranking de forma aleatória e reprodutível
        rng = np.random.default_rng(0)
        return self.p_ + rng.normal(0, 1e-9, len(X))


class MomentumRule:
    """Regra clássica de mercado, sem treino: compra quem mais subiu (12-1 meses)."""
    name = "momentum_12_1"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MomentumRule":
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return X["mom_12_1_rk"].to_numpy()


class LogReg:
    name = "regressao_logistica"

    def __init__(self, C: float = 0.1):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LogReg":
        self.model.fit(X, y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class LGBM:
    name = "lightgbm"

    def __init__(self, **params):
        self.model = lgb.LGBMClassifier(**params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LGBM":
        self.model.fit(X, y)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Valores SHAP (TreeSHAP nativo do LightGBM), em log-odds.

        A última coluna é o valor esperado (bias); soma de tudo = log-odds da previsão.
        """
        contrib = self.model.predict(X, pred_contrib=True)
        return pd.DataFrame(contrib, columns=list(X.columns) + ["_bias"], index=X.index)

    def feature_importance(self) -> pd.Series:
        booster = self.model.booster_
        return pd.Series(booster.feature_importance("gain"), index=booster.feature_name()).sort_values(ascending=False)


def build_models(lgbm_params: dict) -> list:
    return [MajorityBaseline(), MomentumRule(), LogReg(), LGBM(**lgbm_params)]
