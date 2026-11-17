#!/usr/bin/env python
"""Baixa o modelo-base e o dataset para a máquina de treino.

    python scripts/01_baixar_modelo.py
    python scripts/01_baixar_modelo.py --modelo Qwen/Qwen3-0.6B   # modelo pequeno para depurar

Lê do .env: HF_TOKEN, MODELO, MODELO_REVISAO, MODELOS_DIR, DATASET,
DATASET_REVISAO. O modelo vai para MODELOS_DIR/<org>__<nome> (os outros scripts
usam essa pasta se ela existir) e o dataset fica no cache do Hugging Face.
Rodar de novo só baixa o que faltar.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from rl_enem.rl.config import load_settings
from rl_enem.rl.data import SPLITS, load_split

WEIGHT_FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "merges.txt", "vocab.json"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", help="sobrepõe MODELO do .env")
    ap.add_argument("--sem-dataset", action="store_true", help="não baixa o dataset")
    args = ap.parse_args()
    s = load_settings(model=args.modelo)

    info = HfApi(token=s.hf_token).model_info(s.model, revision=s.model_revision, files_metadata=True)
    size = sum(f.size or 0 for f in info.siblings) / 1e9
    print(f"Modelo {s.model} @ {info.sha[:12]} ({size:.1f} GB), licença: "
          f"{(info.card_data or {}).get('license', '?')}")
    path = snapshot_download(s.model, revision=info.sha, local_dir=s.model_dir,
                             allow_patterns=WEIGHT_FILES, token=s.hf_token)
    (Path(path) / "REVISAO").write_text(info.sha + "\n", encoding="utf-8")
    print(f"Pesos em {path}")
    if not s.model_revision:
        print(f"Dica: fixe MODELO_REVISAO={info.sha} no .env para reprodutibilidade.")

    if not args.sem_dataset:
        counts = {sp: len(load_split(s.dataset, sp, s.dataset_revision, s.hf_token)) for sp in SPLITS}
        print(f"Dataset {s.dataset}: {json.dumps(counts)}")


if __name__ == "__main__":
    main()
