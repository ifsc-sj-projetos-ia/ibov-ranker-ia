import io

import numpy as np
import pandas as pd
import pytest

from ibov_ranker.features.dataset import to_wide
from ibov_ranker.insights.explain import explain_stock, top_drivers
from ibov_ranker.portfolio.metrics import analyze, read_positions


@pytest.fixture
def wide(prices, macro):
    close, _, ibov = to_wide(prices)
    cdi = macro.set_index("date")["cdi_daily_pct"]
    return close, ibov, cdi


def test_read_positions_merges_duplicates():
    csv = io.StringIO("Ticker,quantidade,preco_medio\npetr4.sa,100,10\nPETR4,100,20\nVALE3,50,60\n")
    pos = read_positions(csv)
    p = pos.set_index("ticker")
    assert p.loc["PETR4", "quantidade"] == 200
    assert p.loc["PETR4", "preco_medio"] == pytest.approx(15)


def test_analyze_weights_and_alerts(wide):
    close, ibov, cdi = wide
    pos = pd.DataFrame({"ticker": ["TST00", "TST01", "XXXX9"], "quantidade": [1000, 10, 5], "preco_medio": [20, 20, 1]})
    sectors = pd.Series({"TST00": "A", "TST01": "A"})
    rep = analyze(pos, close, ibov, cdi, sectors)
    assert rep.positions["peso"].sum() == pytest.approx(1.0)
    assert rep.stats["hhi"] > 0.9
    assert rep.stats["n_efetivo"] == pytest.approx(1 / rep.stats["hhi"])
    text = " ".join(rep.alerts)
    assert "XXXX9" in text and "TST00" in text and "setorial" in text


def test_beta_close_to_one_for_index_like_stock(wide):
    close, ibov, cdi = wide
    close = close.copy()
    close["CLONE"] = ibov
    rep = analyze(pd.DataFrame({"ticker": ["CLONE"], "quantidade": [1], "preco_medio": [1]}),
                  close, ibov, cdi, pd.Series(dtype=str))
    assert rep.stats["beta"] == pytest.approx(1.0, abs=1e-6)


def test_explanations_use_model_contributions():
    ranking = pd.DataFrame({"ticker": ["AAA3", "BBB4"], "setor": ["X", "Y"], "prob": [0.6, 0.4],
                            "rank": [1, 2], "sinal": ["Favorável", "Desfavorável"],
                            "mom_12_1": [0.3, -0.2], "vol_60d": [0.25, 0.5]})
    contrib = pd.DataFrame({"mom_12_1_rk": [0.2, -0.1], "vol_60d_rk": [-0.05, -0.3], "_bias": [0, 0]},
                           index=["AAA3", "BBB4"])
    pos, neg = top_drivers(contrib.loc["AAA3"], ranking.set_index("ticker").loc["AAA3"])
    assert pos[0]["feature"] == "mom_12_1" and neg[0]["feature"] == "vol_60d"
    txt = explain_stock("AAA3", ranking, contrib)
    assert "60%" in txt and "momentum" in txt and "+30.0%" in txt
