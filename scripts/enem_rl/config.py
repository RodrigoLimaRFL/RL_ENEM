"""Configuração: segredos e caminhos no ``.env``, hiperparâmetros no YAML.

A pasta ``scripts/`` é autossuficiente (pode ser copiada sozinha para a
máquina de treino): o ``.env``, o YAML e, por padrão, todas as saídas ficam
dentro dela, qualquer que seja o diretório de onde os scripts são chamados.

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

Caminhos relativos são relativos à pasta ``scripts/``. Variáveis já definidas
no ambiente têm precedência sobre o ``.env``.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

# pasta scripts/ (este pacote fica em scripts/enem_rl/)
BASE = Path(__file__).resolve().parents[1]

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


def resolve(path: str | Path) -> Path:
    """Caminho relativo à pasta ``scripts/`` (absolutos ficam como estão)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else BASE / p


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


def _dataset_source(value: str) -> str:
    """Pasta local (relativa a ``scripts/``) se existir; senão, o id no Hub."""
    local = resolve(value)
    return str(local) if local.exists() else value


def load_settings(env_file: str | Path | None = None, model: str | None = None) -> Settings:
    env_file = resolve(env_file) if env_file else BASE / ".env"
    try:
        from dotenv import load_dotenv
    except ImportError:  # sem python-dotenv, vale só o ambiente
        load_dotenv = None
    if load_dotenv is not None and env_file.exists():
        load_dotenv(env_file, override=False)

    def get(name: str) -> str:
        return os.environ.get(name) or DEFAULTS[name]

    return Settings(
        model=model or get("MODELO"),
        model_revision=get("MODELO_REVISAO") or None,
        models_dir=resolve(get("MODELOS_DIR")),
        dataset=_dataset_source(get("DATASET")),
        dataset_revision=get("DATASET_REVISAO") or None,
        results_dir=resolve(get("RESULTADOS_DIR")),
        runs_dir=resolve(get("TREINOS_DIR")),
        config_path=resolve(get("CONFIG")),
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
        print(f"Usando a calibração de {cal}")
    return cfg


GPU_PACKAGES = ("torch", "vllm", "trl", "peft", "transformers")


def package_versions(packages=GPU_PACKAGES) -> dict[str, str | None]:
    out = {}
    for pkg in packages:
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def provenance(s: Settings) -> dict:
    """O que identifica uma execução: versões, código e os commits de fato usados.

    Os commits ficam registrados mesmo com MODELO_REVISAO/DATASET_REVISAO vazios.
    """
    from .data import dataset_commit, model_commit

    return {"versoes": package_versions(), "codigo": code_version(),
            "modelo_commit": model_commit(s.model_dir, s.model_revision),
            "dataset_commit": dataset_commit(s.dataset, s.dataset_revision, s.hf_token)}


def code_version() -> dict:
    """Versão do código que rodou: o commit do git, se houver, e um hash dos arquivos.

    Na máquina de treino a pasta ``scripts/`` pode ter sido copiada sem o git;
    o hash (dos ``.py``, ``.sh`` e do YAML principal) identifica a versão mesmo assim.
    """
    files = sorted([*BASE.glob("*.py"), *BASE.glob("*.sh"), *(BASE / "enem_rl").glob("*.py"),
                    *(BASE / "configs").glob("rl.yaml")])
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(BASE).as_posix().encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    try:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True, cwd=BASE).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        git = None
    return {"git": git, "hash_codigo": h.hexdigest()[:12]}
