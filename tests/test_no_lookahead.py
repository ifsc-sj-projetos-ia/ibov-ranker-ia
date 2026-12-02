"""Garante que features não usam o futuro e que o alvo está correto."""
import numpy as np
import pandas as pd

from ibov_ranker.features.dataset import ALL_FEATURES, build_panel, forward_return


def test_features_do_not_change_when_future_changes(prices, macro, cfg):
    cut = pd.Timestamp(sorted(prices["date"].unique())[600])
    base = build_panel(prices, macro, cfg)

    # Altera radicalmente todos os preços DEPOIS do corte
    shocked = prices.copy()
    mask = shocked["date"] > cut
    shocked.loc[mask, ["open", "high", "low", "close"]] *= np.random.default_rng(1).uniform(0.3, 3.0, mask.sum())[:, None]
    after = build_panel(shocked, macro, cfg)

    a = base[base["date"] <= cut].set_index(["date", "ticker"])[ALL_FEATURES].sort_index()
    b = after[after["date"] <= cut].set_index(["date", "ticker"])[ALL_FEATURES].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_target_definition(prices, macro, cfg):
    panel = build_panel(prices, macro, cfg)
    h = cfg.horizon
    row = panel.dropna(subset=["y"]).iloc[100]
    s = prices[prices["ticker"] == row["ticker"]].set_index("date")["close"]
    b = prices[prices["ticker"] == "IBOV"].set_index("date")["close"]
    pos = s.index.get_loc(row["date"])
    expected = (s.iloc[pos + h] / s.iloc[pos] - 1) - (b.iloc[pos + h] / b.iloc[pos] - 1)
    assert np.isclose(row["excess_fwd"], expected)
    assert row["y"] == float(expected > 0)


def test_recent_dates_have_no_label(prices, macro, cfg):
    panel = build_panel(prices, macro, cfg)
    last_dates = sorted(panel["date"].unique())[-cfg.horizon:]
    assert panel[panel["date"].isin(last_dates)]["y"].isna().all()


def test_forward_return_series():
    s = pd.Series([1.0, 2.0, 4.0, 8.0])
    out = forward_return(s, 1)
    assert list(out[:3]) == [1.0, 1.0, 1.0] and np.isnan(out.iloc[3])


def test_ranks_are_cross_sectional(prices, macro, cfg):
    panel = build_panel(prices, macro, cfg)
    g = panel[panel["date"] == panel["date"].max()]
    assert g["ret_1m_rk"].between(0, 1).all()
    assert g["ret_1m_rk"].rank().corr(g["ret_1m"].rank()) > 0.999
