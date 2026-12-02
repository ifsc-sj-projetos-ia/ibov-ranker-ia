"""Figuras e tabela de resultados (reports/figures/*.png e reports/resultados.md)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ibov_ranker.config import Config  # noqa: E402
from ibov_ranker.features.technical import FEATURE_LABELS  # noqa: E402

MODEL_LABELS = {
    "maioria": "Maioria (aleatório)",
    "momentum_12_1": "Regra de momentum",
    "regressao_logistica": "Regressão logística",
    "lightgbm": "LightGBM",
}
COLORS = {"maioria": "#9aa0a6", "momentum_12_1": "#e8a33d", "regressao_logistica": "#5b8def", "lightgbm": "#2e9e6b"}


def _save(fig, cfg: Config, name: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.figures_dir / name, dpi=130)
    plt.close(fig)


def fig_eda(panel: pd.DataFrame, cfg: Config) -> None:
    lab = panel.dropna(subset=["y"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    by_year = lab.groupby(lab["date"].dt.year)
    by_year["y"].mean().plot.bar(ax=axes[0], color="#5b8def")
    axes[0].axhline(0.5, color="k", lw=0.8, ls="--")
    axes[0].set(title="% de ações que superaram o Ibovespa (21d)", xlabel="", ylabel="taxa de positivos")
    by_year["ticker"].nunique().plot(ax=axes[1], marker="o", color="#2e9e6b")
    axes[1].set(title="Ações elegíveis por ano", xlabel="", ylabel="nº de ações")
    lab["excess_fwd"].clip(-0.5, 0.5).hist(bins=100, ax=axes[2], color="#e8a33d")
    axes[2].set(title="Distribuição do retorno em excesso (21d)", xlabel="retorno da ação − Ibovespa")
    _save(fig, cfg, "eda.png")


def fig_cv(cfg: Config) -> None:
    folds = pd.read_csv(cfg.path("reports") / "cv_folds.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for metric, ax, title in [("roc_auc", axes[0], "ROC-AUC por ano (walk-forward)"),
                              ("rank_ic_mean", axes[1], "Rank IC médio por ano (walk-forward)")]:
        piv = folds.pivot(index="fold", columns="modelo", values=metric)[list(MODEL_LABELS)]
        piv.rename(columns=MODEL_LABELS).plot.bar(ax=ax, color=[COLORS[m] for m in MODEL_LABELS], width=0.8)
        ax.axhline(0.5 if metric == "roc_auc" else 0, color="k", lw=0.8, ls="--")
        ax.set(title=title, xlabel="ano de validação")
        if metric == "roc_auc":
            ax.set_ylim(0.40, 0.60)
        ax.legend(fontsize=8, loc="lower left", ncol=2)
    _save(fig, cfg, "cv_por_ano.png")


def fig_backtest(cfg: Config) -> None:
    for periodo, title in [("cv", "Backtest fora da amostra (walk-forward 2016–2025)"),
                           ("holdout", "Backtest no holdout (dados nunca vistos)")]:
        fig, ax = plt.subplots(figsize=(11, 4.5))
        bt = None
        for name in MODEL_LABELS:
            path = cfg.artifacts_dir / f"backtest_{periodo}_{name}.parquet"
            if not path.exists():
                continue
            bt = pd.read_parquet(path)
            (1 + bt["estrategia"]).cumprod().plot(ax=ax, label=f"Top 20% — {MODEL_LABELS[name]}",
                                                  color=COLORS[name], lw=2 if name == "lightgbm" else 1.2)
        if bt is not None:
            (1 + bt["ibovespa"]).cumprod().plot(ax=ax, label="Ibovespa", color="k", lw=2)
            (1 + bt["universo_eq"]).cumprod().plot(ax=ax, label="Universo (pesos iguais)", color="k", ls="--", lw=1)
            (1 + bt["cdi"]).cumprod().plot(ax=ax, label="CDI", color="#c2185b", ls=":", lw=1.5)
        ax.set(title=title + " — líquido de custos", ylabel="R$ 1 investido", xlabel="")
        ax.legend(fontsize=8, ncol=2)
        _save(fig, cfg, f"backtest_{periodo}.png")


def fig_importance(report: dict, cfg: Config) -> None:
    imp = pd.Series(report["feature_importance"]).sort_values()
    imp.index = [FEATURE_LABELS.get(i.removesuffix("_rk"), i) for i in imp.index]
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot.barh(ax=ax, color="#2e9e6b")
    ax.set(title="Importância das features (ganho) — modelo live", xlabel="participação no ganho")
    _save(fig, cfg, "importancia_features.png")


def _fmt_table(d: dict, cols: list[str]) -> str:
    df = pd.DataFrame(d).T.reindex(list(MODEL_LABELS))
    df.index = [MODEL_LABELS[i] for i in df.index]
    return df[cols].round(4).to_markdown()


def write_results_md(report: dict, cfg: Config) -> None:
    cls_cols = ["roc_auc", "f1", "accuracy", "precision", "recall", "rank_ic_mean", "precision_top20"]
    lines = [
        "# Resultados",
        "",
        f"Gerado automaticamente por `ibov-ranker train`. Horizonte: {report['config']['horizon']} pregões. "
        f"Holdout a partir de {report['config']['holdout_start']} (treino final até {report['config']['train_end_holdout']}).",
        "",
        "## Classificação — média do walk-forward (2016 → holdout)",
        "",
        _fmt_table(report["cv_mean"], cls_cols),
        "",
        "## Classificação — holdout (nunca usado em nenhuma escolha)",
        "",
        _fmt_table(report["holdout"], cls_cols),
        "",
    ]
    for periodo, nome in [("cv", "walk-forward"), ("holdout", "holdout")]:
        bt = report["backtest"][periodo]
        strat = {m: bt[m]["estrategia"] for m in bt}
        ref = next(iter(bt.values()))
        df = pd.DataFrame(strat).T.reindex(list(MODEL_LABELS))
        df.index = [f"Top 20% — {MODEL_LABELS[i]}" for i in df.index]
        for k, lbl in [("ibovespa", "Ibovespa"), ("universo_eq", "Universo (pesos iguais)"), ("cdi", "CDI")]:
            df.loc[lbl] = pd.Series(ref[k])
        cols = ["retorno_total", "cagr", "volatilidade", "sharpe", "max_drawdown", "hit_rate_vs_ibov"]
        lines += [f"## Backtest — {nome} (líquido de {cfg['backtest']['cost_bps']} bps por lado)", "",
                  df[cols].round(3).to_markdown(), ""]
    with open(cfg.path("reports") / "resultados.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def make_all(panel: pd.DataFrame, cfg: Config) -> None:
    with open(cfg.path("reports") / "metrics.json", encoding="utf-8") as f:
        report = json.load(f)
    fig_eda(panel, cfg)
    fig_cv(cfg)
    fig_backtest(cfg)
    fig_importance(report, cfg)
    write_results_md(report, cfg)
