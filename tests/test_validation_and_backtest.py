import numpy as np
import pandas as pd
import pytest

from ibov_ranker.models.backtest import perf_stats, run_backtest
from ibov_ranker.models.metrics import all_metrics, rank_decision
from ibov_ranker.models.validation import assert_no_overlap, holdout_split, walk_forward_folds


@pytest.fixture
def cal():
    return pd.bdate_range("2014-01-01", "2020-12-31")


def test_folds_respect_embargo(cal):
    folds = walk_forward_folds(cal, 2016, pd.Timestamp("2020-06-01"), embargo=21)
    assert [f.name for f in folds] == ["2016", "2017", "2018", "2019", "2020"]
    for f in folds:
        gap = cal.get_loc(f.val_start) - cal.get_loc(f.train_end)
        assert gap == 22  # 21 pregões de embargo + o próximo dia
        assert f.val_end < pd.Timestamp("2020-06-01")


def test_overlap_is_detected(cal):
    with pytest.raises(AssertionError):
        assert_no_overlap(cal[:100].values, cal[110:200].values, cal, horizon=21)
    assert_no_overlap(cal[:100].values, cal[122:200].values, cal, horizon=21)


def test_holdout_split(cal):
    end, first = holdout_split(cal, pd.Timestamp("2020-01-01"), 21)
    assert first == pd.Timestamp("2020-01-01")
    assert cal.get_loc(first) - cal.get_loc(end) == 22


def _fake_preds(perfect: bool):
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.bdate_range("2020-01-01", periods=84):
        fwd = rng.normal(0, 0.05, 40)
        ibov = 0.0
        score = fwd if perfect else rng.normal(size=40)
        for i in range(40):
            rows.append({"date": d, "ticker": f"T{i}", "score": score[i], "fwd_ret": fwd[i],
                         "excess_fwd": fwd[i] - ibov, "y": float(fwd[i] > ibov),
                         "ibov_fwd": ibov, "cdi_fwd": 0.008})
    return pd.DataFrame(rows)


def test_perfect_score_metrics():
    m = all_metrics(_fake_preds(perfect=True))
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["rank_ic_mean"] == pytest.approx(1.0)
    assert m["precision_top20"] == 1.0


def test_random_score_metrics_near_chance():
    m = all_metrics(_fake_preds(perfect=False))
    assert 0.45 < m["roc_auc"] < 0.55


def test_rank_decision_is_half():
    df = _fake_preds(perfect=False)
    assert rank_decision(df).groupby(df["date"]).mean().eq(0.5).all()


def test_backtest_costs_and_turnover():
    df = _fake_preds(perfect=True)
    bt = run_backtest(df, horizon=21, top=0.2, cost_bps=10)
    assert len(bt) == 4
    assert bt["turnover"].iloc[0] == pytest.approx(1.0)        # entrada: só compra
    assert (bt["estrategia"] <= bt["estrategia_bruta"]).all()
    assert (bt["estrategia_bruta"] > bt["universo_eq"]).all()


def test_perf_stats_drawdown():
    s = perf_stats(pd.Series([0.1, -0.5, 0.2]))
    assert s["max_drawdown"] == pytest.approx(-0.5)
