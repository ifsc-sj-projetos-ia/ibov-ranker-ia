"""Validação walk-forward com embargo.

Por que não usar train_test_split aleatório?
  1. Séries temporais: treinar com 2024 e testar em 2020 é "ver o futuro".
  2. Janelas sobrepostas: o alvo de t (t..t+21) compartilha 20 dias com o alvo de t+1.
     Sem um embargo de H pregões entre treino e validação, o modelo vaza informação.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: pd.Timestamp     # última data de treino (inclusiva)
    val_start: pd.Timestamp
    val_end: pd.Timestamp       # inclusiva


def sample_dates(dates: pd.DatetimeIndex, every: int) -> pd.DatetimeIndex:
    """Mantém 1 a cada `every` pregões (a partir do mais antigo)."""
    dates = pd.DatetimeIndex(sorted(dates.unique()))
    return dates[::every]


def walk_forward_folds(dates: pd.DatetimeIndex, first_year: int, holdout_start: pd.Timestamp,
                       embargo: int) -> list[Fold]:
    """Um fold por ano civil, de `first_year` até a véspera do holdout.

    O treino de cada fold usa todas as datas anteriores ao início da validação,
    menos `embargo` pregões (expanding window).
    """
    cal = pd.DatetimeIndex(sorted(dates.unique()))
    cal = cal[cal < holdout_start]
    folds = []
    for year in range(first_year, cal[-1].year + 1):
        in_year = cal[cal.year == year]
        if len(in_year) == 0:
            continue
        start_pos = cal.get_loc(in_year[0])
        train_end_pos = start_pos - embargo - 1
        if train_end_pos <= 0:
            continue
        # o fim da validação também respeita o embargo antes do holdout
        val_end = in_year[-1]
        folds.append(Fold(str(year), cal[train_end_pos], in_year[0], val_end))
    return folds


def holdout_split(dates: pd.DatetimeIndex, holdout_start: pd.Timestamp, embargo: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Retorna (fim do treino final, início do holdout) com embargo entre eles."""
    cal = pd.DatetimeIndex(sorted(dates.unique()))
    first_hold = cal[cal >= holdout_start][0]
    pos = cal.get_loc(first_hold)
    return cal[pos - embargo - 1], first_hold


def last_label_safe_date(dates: pd.DatetimeIndex, val_end: pd.Timestamp, horizon: int) -> pd.Timestamp:
    """Última data cujo alvo (t..t+H) termina até val_end. Útil para checagens."""
    cal = pd.DatetimeIndex(sorted(dates.unique()))
    pos = cal.get_loc(val_end)
    return cal[max(pos - horizon, 0)]


def assert_no_overlap(train_dates: np.ndarray, val_dates: np.ndarray, all_dates: pd.DatetimeIndex, horizon: int) -> None:
    """Garante que nenhum alvo do treino invade o período de validação."""
    cal = pd.DatetimeIndex(sorted(all_dates.unique()))
    last_train_pos = cal.get_loc(pd.Timestamp(np.max(train_dates)))
    first_val_pos = cal.get_loc(pd.Timestamp(np.min(val_dates)))
    if last_train_pos + horizon >= first_val_pos:
        raise AssertionError("Vazamento: janela do alvo de treino sobrepõe a validação.")
