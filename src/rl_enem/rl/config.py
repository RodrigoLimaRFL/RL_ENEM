"""Configuração: segredos e caminhos no ``.env``, hiperparâmetros no YAML.

Variáveis do ``.env`` (ver ``.env.example``)::

    HF_TOKEN          token do Hugging Face (o dataset é privado)
    MODELO            id do modelo no Hub (padrão Qwen/Qwen3-14B)
    MODELO_REVISAO    commit do modelo no Hub (fixa a versão)
    MODELOS_DIR       onde o 01_baixar_modelo.py salva os pesos
    DATASET           id do dataset no Hub ou pasta local com <partição>.parquet/.jsonl
    DATASET_REVISAO   commit do dataset no Hub (opcional)
    RESULTADOS_DIR    saídas da avaliação
    TREINOS_DIR       checkpoints e adaptadores do treino
    CONFIG            YAML de hiperparâmetros (padrão configs/rl.yaml)

Variáveis já definidas no ambiente têm precedência sobre o ``.env``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULTS = {
    "MODELO": "Qwen/Qwen3-14B",
    "MODELO_REVISAO": "",
    "MODELOS_DIR": "modelos",
    "DATASET": "RodrigoLimaRFL/rl-enem",
    "DATASET_REVISAO": "",
    "RESULTADOS_DIR": "resultados",
    "TREINOS_DIR": "treinos",
    "CONFIG": "configs/rl.yaml",
}


@dataclass(frozen=True)
class Settings:
    model: str
    model_revision: str | None
    models_dir: Path
    dataset: str
    dataset_revision: str | None
    results_dir: Path
    runs_dir: Path
    config_path: Path
    hf_token: str | None

    @property
    def model_dir(self) -> Path:
        """Pasta local do modelo (``MODELOS_DIR/<nome>``), baixada pelo 01_baixar_modelo.py."""
        return self.models_dir / self.model.replace("/", "__")

    @property
    def model_path(self) -> str:
        """Pasta local se o modelo já foi baixado; senão, o id do Hub."""
        return str(self.model_dir) if (self.model_dir / "config.json").exists() else self.model


def load_settings(env_file: str | Path = ".env", model: str | None = None) -> Settings:
    try:
        from dotenv import load_dotenv
    except ImportError:  # sem python-dotenv, vale só o ambiente
        load_dotenv = None
    if load_dotenv is not None and Path(env_file).exists():
        load_dotenv(env_file, override=False)

    def get(name: str) -> str:
        return os.environ.get(name) or DEFAULTS[name]

    return Settings(
        model=model or get("MODELO"),
        model_revision=get("MODELO_REVISAO") or None,
        models_dir=Path(get("MODELOS_DIR")),
        dataset=get("DATASET"),
        dataset_revision=get("DATASET_REVISAO") or None,
        results_dir=Path(get("RESULTADOS_DIR")),
        runs_dir=Path(get("TREINOS_DIR")),
        config_path=Path(get("CONFIG")),
        hf_token=os.environ.get("HF_TOKEN") or None,
    )


def load_config(path: Path, calibrated: bool = True) -> dict:
    """YAML de hiperparâmetros, com a calibração do servidor por cima, se houver.

    A calibração (``<config>.calibrado.yaml``, gerada pelo 02_teste_rapido.py)
    fica registrada em ``cfg["_calibracao"]``.
    """
    from .calibration import calibration_path, deep_merge

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cal = calibration_path(path)
    if calibrated and cal.exists():
        cfg = deep_merge(cfg, yaml.safe_load(cal.read_text(encoding="utf-8")) or {})
        cfg["_calibracao"] = str(cal)
    return cfg
