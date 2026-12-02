"""Snapshot enxuto dos dados que o app Streamlit lê, para deploy sem rodar o pipeline.

O app usa no máximo ~2 anos de preços (gráfico da ação, média de 200 dias e risco de 12 meses),
então guardamos só os últimos 800 pregões. O resultado fica em `snapshot/` e é versionado no git.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from ibov_ranker.config import ROOT, Config

SNAPSHOT_DIR = ROOT / "snapshot"
FILES = ["prices.parquet", "macro.parquet", "ranking_latest.parquet", "contrib_latest.parquet"]


def make_snapshot(cfg: Config, days: int = 800) -> Path:
    SNAPSHOT_DIR.mkdir(exist_ok=True)
    prices = pd.read_parquet(cfg.raw_dir / "prices.parquet")
    cutoff = sorted(prices["date"].unique())[-days]
    prices[prices["date"] >= cutoff][["date", "ticker", "close", "volume"]].to_parquet(
        SNAPSHOT_DIR / "prices.parquet", index=False)
    macro = pd.read_parquet(cfg.raw_dir / "macro.parquet")
    macro[macro["date"] >= cutoff].to_parquet(SNAPSHOT_DIR / "macro.parquet", index=False)
    for name in ["ranking_latest.parquet", "contrib_latest.parquet"]:
        shutil.copy(cfg.artifacts_dir / name, SNAPSHOT_DIR / name)
    return SNAPSHOT_DIR


def data_dirs(cfg: Config) -> tuple[Path, Path]:
    """(pasta de dados brutos, pasta de artefatos): usa o pipeline local se existir, senão o snapshot."""
    if (cfg.artifacts_dir / "ranking_latest.parquet").exists() and (cfg.raw_dir / "prices.parquet").exists():
        return cfg.raw_dir, cfg.artifacts_dir
    return SNAPSHOT_DIR, SNAPSHOT_DIR
