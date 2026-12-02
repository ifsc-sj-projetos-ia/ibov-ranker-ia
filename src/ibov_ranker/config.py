"""Carregamento da configuração central (configs/config.yaml)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

def _find_root() -> Path:
    """Raiz do repositório (pasta que contém configs/config.yaml).

    Ordem: variável IBOV_RANKER_ROOT -> diretório atual e seus pais -> caminho do pacote
    (instalação editável: src/ibov_ranker/config.py -> ../../). Isso permite instalar o
    pacote sem `-e`, como faz o Streamlit Community Cloud.
    """
    env = os.environ.get("IBOV_RANKER_ROOT")
    if env:
        return Path(env).resolve()
    for base in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[2]]:
        if (base / "configs" / "config.yaml").exists():
            return base
    raise FileNotFoundError("configs/config.yaml não encontrado. Rode a partir da raiz do repositório "
                            "ou defina IBOV_RANKER_ROOT.")


ROOT = _find_root()
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


@dataclass
class Config:
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, rel: str) -> Path:
        """Resolve um caminho relativo à raiz do repo e garante que a pasta exista."""
        p = ROOT / rel
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def raw_dir(self) -> Path:
        return self.path(self.raw["data"]["raw_dir"])

    @property
    def processed_dir(self) -> Path:
        return self.path(self.raw["data"]["processed_dir"])

    @property
    def artifacts_dir(self) -> Path:
        return self.path(self.raw["artifacts_dir"])

    @property
    def figures_dir(self) -> Path:
        return self.path(self.raw["figures_dir"])

    @property
    def horizon(self) -> int:
        return int(self.raw["target"]["horizon"])

    def universe(self) -> pd.DataFrame:
        """Tabela ticker -> setor do universo configurado."""
        return pd.read_csv(ROOT / self.raw["data"]["universe_file"])


def load_config(path: str | Path | None = None) -> Config:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
