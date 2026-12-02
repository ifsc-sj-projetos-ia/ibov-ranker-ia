"""Séries macro do Banco Central (SGS): CDI diário e meta Selic.

API pública: https://dadosabertos.bcb.gov.br  (sem token)
Séries diárias aceitam no máximo 10 anos por requisição, então baixamos em blocos.
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd
import requests

from ibov_ranker.config import Config

log = logging.getLogger(__name__)

SGS_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
SERIES = {
    "cdi_daily_pct": 12,     # CDI, % ao dia
    "selic_meta_pct": 432,   # Meta Selic definida pelo Copom, % a.a.
}


def _fetch_series(code: int, start: date, end: date, block_years: int = 5) -> pd.Series:
    parts = []
    cur = start
    while cur <= end:
        stop = min(date(cur.year + block_years, cur.month, cur.day), end)
        params = {
            "formato": "json",
            "dataInicial": cur.strftime("%d/%m/%Y"),
            "dataFinal": stop.strftime("%d/%m/%Y"),
        }
        r = requests.get(SGS_URL.format(code=code), params=params, timeout=30)
        r.raise_for_status()
        js = r.json()
        if js:
            df = pd.DataFrame(js)
            df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
            parts.append(df.set_index("data")["valor"].astype(float))
        cur = date(stop.year, stop.month, stop.day) + pd.Timedelta(days=1)
    s = pd.concat(parts)
    return s[~s.index.duplicated()].sort_index()


def download_macro(cfg: Config) -> pd.DataFrame:
    start = pd.Timestamp(cfg["data"]["start"]).date()
    end = pd.Timestamp(cfg["data"]["end"] or date.today()).date()
    cols = {}
    for name, code in SERIES.items():
        log.info("Baixando série SGS %d (%s)", code, name)
        cols[name] = _fetch_series(code, start, end)
    macro = pd.DataFrame(cols)
    macro.index.name = "date"
    # Meta Selic só muda em reuniões do Copom: forward-fill é correto (valor vigente).
    macro["selic_meta_pct"] = macro["selic_meta_pct"].ffill()
    return macro.reset_index()


def load_macro(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    path = cfg.raw_dir / "macro.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    macro = download_macro(cfg)
    macro.to_parquet(path, index=False)
    log.info("Macro salvo em %s (%d linhas)", path, len(macro))
    return macro
