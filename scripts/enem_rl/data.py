"""Leitura das partições do dataset (Hub ou pasta local) e arquivos JSON."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

SPLITS = ("train", "val", "test", "test_clean")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict], mode: str = "w") -> None:
    with Path(path).open(mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_questions(s, split: str, limit: int | None = None) -> list[dict]:
    """Partição do dataset configurado em ``s`` (``config.Settings``); ``limit``: só as N primeiras."""
    qs = load_split(s.dataset, split, s.dataset_revision, s.hf_token)
    return qs[:limit] if limit else qs


def load_split(source: str, split: str, revision: str | None = None, token: str | None = None) -> list[dict]:
    """Questões de uma partição como dicionários.

    ``source`` é uma pasta local (com ``<split>.parquet``, ``data/<split>.parquet``
    ou ``<split>.jsonl``) ou o id de um dataset no Hub.
    """
    import pyarrow.parquet as pq

    local = Path(source)
    if local.exists():
        for cand in (local / f"{split}.parquet", local / "data" / f"{split}.parquet"):
            if cand.exists():
                return _fix(pq.read_table(cand).to_pylist())
        if (local / f"{split}.jsonl").exists():
            return _fix(read_jsonl(local / f"{split}.jsonl"))
        raise FileNotFoundError(f"partição {split} não encontrada em {local}")

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(source, f"data/{split}.parquet", repo_type="dataset",
                           revision=revision, token=token)
    return _fix(pq.read_table(path).to_pylist())


def dataset_commit(source: str, revision: str | None = None, token: str | None = None) -> str | None:
    """Commit do dataset no Hub que ``load_split`` usa (o mais recente se ``revision`` for None).

    Fica registrado em cada avaliação e treino, mesmo com DATASET_REVISAO vazio.
    Para uma pasta local ou sem acesso à rede, devolve ``revision``.
    """
    if Path(source).exists():
        return revision
    try:
        from huggingface_hub import HfApi

        return HfApi(token=token).dataset_info(source, revision=revision).sha
    except Exception:  # noqa: BLE001 - só registro; não deve interromper a execução
        return revision


def model_commit(model_dir: Path, revision: str | None = None) -> str | None:
    """Commit do modelo: o gravado pelo 01_baixar_modelo.py em ``REVISAO``, ou ``revision``."""
    rev_file = Path(model_dir) / "REVISAO"
    return rev_file.read_text(encoding="utf-8").strip() if rev_file.exists() else revision


def _fix(rows: list[dict]) -> list[dict]:
    for r in rows:
        if isinstance(r.get("meta"), str):  # no Parquet publicado, meta é texto JSON
            r["meta"] = json.loads(r["meta"])
        r["subjects"] = list(r.get("subjects") or [])
    return rows
