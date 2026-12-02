"""Linha de comando.

  ibov-ranker ingest         baixa preços (yfinance) e macro (BCB)
  ibov-ranker build          monta o painel de features + alvo
  ibov-ranker train [--tune] walk-forward, holdout, backtest, modelo live
  ibov-ranker experiments    ablação de features/regularização
  ibov-ranker predict        ranking da data mais recente
  ibov-ranker report         figuras + reports/resultados.md
  ibov-ranker snapshot       copia enxuta dos dados que o app usa (para deploy)
  ibov-ranker all [--refresh] tudo acima (exceto experiments)
"""
from __future__ import annotations

import argparse
import logging

from ibov_ranker.config import load_config


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ibov-ranker", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["ingest", "build", "train", "experiments", "predict", "report", "snapshot", "all"])
    ap.add_argument("--config", default=None, help="caminho do config.yaml")
    ap.add_argument("--refresh", action="store_true", help="rebaixa os dados mesmo com cache")
    ap.add_argument("--tune", action="store_true", help="busca de hiperparâmetros no walk-forward")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    cmd = args.command

    from ibov_ranker.features.dataset import load_panel
    from ibov_ranker.ingest.bcb import load_macro
    from ibov_ranker.ingest.prices import load_prices

    if cmd in ("ingest", "all"):
        load_prices(cfg, refresh=args.refresh)
        load_macro(cfg, refresh=args.refresh)
    if cmd in ("build", "all"):
        load_panel(cfg, rebuild=True)
    if cmd in ("train", "all"):
        from ibov_ranker.models.train import train_and_evaluate
        train_and_evaluate(load_panel(cfg), cfg, tune=args.tune)
    if cmd == "experiments":
        from ibov_ranker.models.experiments import run_experiments
        print(run_experiments(load_panel(cfg), cfg).round(4).to_string(index=False))
    if cmd in ("predict", "all"):
        from ibov_ranker.models.predict import save_latest
        rk = save_latest(load_panel(cfg), cfg)
        print(rk[["rank", "ticker", "setor", "prob", "sinal"]].head(15).to_string(index=False))
    if cmd in ("report", "all"):
        from ibov_ranker.reporting import make_all
        make_all(load_panel(cfg), cfg)
        print(f"Figuras em {cfg.figures_dir} e tabela em reports/resultados.md")
    if cmd == "snapshot":
        from ibov_ranker.snapshot import make_snapshot
        print(f"Snapshot salvo em {make_snapshot(cfg)}")


if __name__ == "__main__":
    main()
