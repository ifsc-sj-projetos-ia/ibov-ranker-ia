"""Download de preços diários (OHLCV ajustado) via yfinance, com cache em Parquet.

Formato de saída (long): date, ticker, open, high, low, close, volume
O benchmark (Ibovespa) é salvo no mesmo arquivo com ticker = "IBOV".
"""
from __future__ import annotations

import logging
import time

import pandas as pd
import yfinance as yf

from ibov_ranker.config import Config

log = logging.getLogger(__name__)

BENCHMARK_TICKER = "IBOV"
_FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def _yahoo_symbol(ticker: str) -> str:
    return ticker if ticker.startswith("^") or ticker.endswith(".SA") else f"{ticker}.SA"


def _download_chunk(symbols: list[str], start: str, end: str | None, retries: int = 3) -> pd.DataFrame:
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                symbols, start=start, end=end, auto_adjust=True,
                progress=False, threads=True, group_by="column",
            )
            if not df.empty:
                return df
        except Exception as exc:  # rede instável / rate limit do Yahoo
            log.warning("Falha no download (tentativa %d/%d): %s", attempt, retries, exc)
        time.sleep(2 * attempt)
    return pd.DataFrame()


def _to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Converte o DataFrame multi-coluna do yfinance para formato long."""
    if wide.empty:
        return pd.DataFrame(columns=["date", "ticker", "open", "high", "low", "close", "volume"])
    stacked = wide[_FIELDS].stack(level=1, future_stack=True).reset_index()
    stacked.columns = ["date", "symbol", "open", "high", "low", "close", "volume"]
    stacked = stacked.dropna(subset=["close"])
    stacked["ticker"] = stacked["symbol"].str.replace(".SA", "", regex=False)
    return stacked.drop(columns="symbol")


def download_prices(cfg: Config, chunk_size: int = 25) -> pd.DataFrame:
    """Baixa o universo + benchmark e devolve o DataFrame long."""
    d = cfg["data"]
    tickers = cfg.universe()["ticker"].tolist()
    symbols = [_yahoo_symbol(t) for t in tickers]

    frames = []
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i : i + chunk_size]
        log.info("Baixando %d-%d de %d tickers", i + 1, i + len(chunk), len(symbols))
        frames.append(_to_long(_download_chunk(chunk, d["start"], d["end"])))

    # Benchmark separado (o símbolo ^BVSP não leva .SA)
    bench = _download_chunk([d["benchmark"]], d["start"], d["end"])
    if bench.empty:
        raise RuntimeError("Não foi possível baixar o benchmark (Ibovespa).")
    bench_long = _to_long(bench)
    bench_long["ticker"] = BENCHMARK_TICKER
    frames.append(bench_long)

    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.normalize()
    prices = prices.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"])

    missing = sorted(set(tickers) - set(prices["ticker"]))
    if missing:
        log.warning("Sem dados para: %s (verifique se o ticker mudou)", ", ".join(missing))
    return prices.reset_index(drop=True)


def load_prices(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    """Lê do cache; baixa se não existir ou se refresh=True."""
    path = cfg.raw_dir / "prices.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    prices = download_prices(cfg)
    prices.to_parquet(path, index=False)
    log.info("Preços salvos em %s (%d linhas)", path, len(prices))
    return prices
