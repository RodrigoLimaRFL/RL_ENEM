"""Leitura das partições do dataset (Hub ou pasta local)."""

from __future__ import annotations

import json
from pathlib import Path

SPLITS = ("train", "val", "test", "test_clean")
EVAL_SPLITS = ("val", "test", "test_clean")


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
        jsonl = local / f"{split}.jsonl"
        if jsonl.exists():
            with jsonl.open(encoding="utf-8") as f:
                return _fix([json.loads(line) for line in f if line.strip()])
        raise FileNotFoundError(f"partição {split} não encontrada em {local}")

    from huggingface_hub import hf_hub_download

    path = hf_hub_download(source, f"data/{split}.parquet", repo_type="dataset",
                           revision=revision, token=token)
    return _fix(pq.read_table(path).to_pylist())


def _fix(rows: list[dict]) -> list[dict]:
    for r in rows:
        if isinstance(r.get("meta"), str):  # no Parquet publicado, meta é texto JSON
            r["meta"] = json.loads(r["meta"])
        r["subjects"] = list(r.get("subjects") or [])
    return rows
