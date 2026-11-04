"""Publica as partições de ``data/processed/`` como dataset no Hugging Face.

    python -m rl_enem.publish                       # RodrigoLimaRFL/rl-enem, privado
    python -m rl_enem.publish --dry-run             # só gera data/hf/

Cada partição vira um Parquet com esquema fixo (``meta``, que varia de fonte
para fonte, vai como texto JSON), acompanhado de um cartão (README.md) com as
fontes, as estatísticas do build e a origem das descrições de figura.

O repositório é privado por padrão: o teste limpo (Unicamp e Fuvest 2027) só
serve para medir contaminação enquanto não circular publicamente, e parte das
fontes (ENEM Challenge, BLUEX, textos das provas de 2027) não declara licença.
Se o repositório já existir e for público, a publicação é recusada, a não ser
com ``--public``. Requer login prévio (``hf auth login``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .build import SPLIT_ORDER
from .schema import read_jsonl

SCHEMA = pa.schema([
    ("id", pa.string()),
    ("source", pa.string()),
    ("exam", pa.string()),
    ("year", pa.int32()),
    ("number", pa.int32()),
    ("statement", pa.string()),
    ("alternatives", pa.list_(pa.string())),
    ("answer", pa.string()),
    ("area", pa.string()),
    ("subjects", pa.list_(pa.string())),
    ("edition", pa.string()),
    ("foreign_language", pa.string()),
    ("nullified", pa.bool_()),
    ("has_figure", pa.bool_()),
    ("figure_description_source", pa.string()),
    ("split", pa.string()),
    ("topic", pa.string()),
    ("topic_secondary", pa.string()),
    ("cognitive_demand", pa.string()),
    ("meta", pa.string()),
])

CARD = """---
pretty_name: RL ENEM
language:
- pt
- en
- es
license: other
task_categories:
- multiple-choice
- question-answering
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
{data_files}
---

# RL ENEM

Questões de múltipla escolha de **Linguagens e Humanas** do ENEM e dos
vestibulares da Unicamp e da Fuvest, com gabarito oficial, preparadas para
aprendizado por reforço com recompensa verificável (GRPO) no projeto
[RL_ENEM](https://github.com/RodrigoLimaRFL/RL_ENEM). Gerado pelo commit
`{commit}` com `python -m rl_enem.build`.

## Partições

| Partição | Fonte | Edições |
|---|---|---|
| `train` | ENEM Challenge; PDFs do INEP (caderno ledor); BLUEX | ENEM 2009-2019; Unicamp e Fuvest 2018-2025 |
| `val` | PDFs do INEP (caderno ledor) | ENEM 2020-2021 |
| `test` | `maritaca-ai/enem` | ENEM 2022-2024 |
| `test_clean` | PDFs oficiais da Comvest e da Fuvest | Unicamp e Fuvest 2027 (1ª fase) |

Nenhuma prova do treino aparece na validação ou no teste, e questões do treino
com similaridade de 90% ou mais com alguma questão de avaliação são removidas.
O `test_clean` usa provas aplicadas depois do lançamento do Qwen3, para medir
contaminação: **não use essas questões para treinar**.

## Figuras

Questões com figura entram com a figura descrita em texto no enunciado
(`Descrição da imagem: ...`). A coluna `figure_description_source` diz de onde
vem a descrição:

| Valor | Origem |
|---|---|
| `ledor` | caderno ledor do INEP (ENEM 2018-2021) |
| `maritaca` | caderno ledor, via `maritaca-ai/enem` (ENEM 2022-2024) |
| `bluex_blind` | legendas automáticas do BLUEX, geradas sem ver a questão |
| `descricao_llm` | redigida pelo Claude Opus 5.5 e revisada manualmente (provas de 2027) |

Na revisão das 35 descrições das provas de 2027, 5 foram alteradas, com
distância de Levenshtein média de 22 caracteres (5,2% do tamanho).

## Colunas

`statement` e `alternatives` trazem o texto; `answer` é a letra do gabarito
oficial (`A` a `E`). `area` é `linguagens` ou `humanas`; `subjects` lista as
disciplinas quando a fonte as informa. `foreign_language` é `ingles`,
`espanhol` ou vazio. `topic`, `topic_secondary` e `cognitive_demand` ainda estão
vazios (etapa de rotulagem). `meta` é um objeto JSON com informações próprias de
cada fonte.

## Licença e fontes

O conjunto deriva de fontes com licenças diferentes: `maritaca-ai/enem`
(Apache-2.0); ENEM Challenge e BLUEX (sem licença declarada no Hugging Face);
provas do INEP, da Comvest e da Fuvest, cujos textos citados pertencem aos
respectivos autores. Uso restrito a pesquisa.

## Estatísticas do build

{stats}
"""


def _commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconhecido"


def stage(processed: Path, out: Path) -> dict[str, int]:
    """Escreve ``out/data/<partição>.parquet`` e ``out/README.md``."""
    shutil.rmtree(out, ignore_errors=True)
    (out / "data").mkdir(parents=True)
    counts = {}
    for split in SPLIT_ORDER:
        path = processed / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} ausente; rode python -m rl_enem.build antes")
        rows = []
        for q in read_jsonl(path):
            row = q.__dict__.copy()
            row["meta"] = json.dumps(row["meta"], ensure_ascii=False, sort_keys=True)
            rows.append(row)
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out / "data" / f"{split}.parquet")
        counts[split] = len(rows)
    data_files = "\n".join(f"  - split: {s}\n    path: data/{s}.parquet" for s in SPLIT_ORDER)
    stats = (processed / "stats.md").read_text(encoding="utf-8").split("\n", 1)[1].strip()
    stats = stats.replace("\n## ", "\n### ")
    (out / "README.md").write_text(CARD.format(data_files=data_files, commit=_commit(), stats=stats),
                                   encoding="utf-8", newline="\n")
    return counts


def publish(out: Path, repo_id: str, allow_public: bool) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    url = api.create_repo(repo_id, repo_type="dataset", private=not allow_public, exist_ok=True)
    if api.dataset_info(repo_id).private is False and not allow_public:
        raise SystemExit(f"{repo_id} já existe e é público; use --public para publicar mesmo assim")
    api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="dataset",
                      commit_message=f"Dataset gerado pelo commit {_commit()}")
    return str(url)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="RodrigoLimaRFL/rl-enem")
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("data/hf"))
    ap.add_argument("--public", action="store_true", help="cria/aceita repositório público")
    ap.add_argument("--dry-run", action="store_true", help="só gera os arquivos em --out")
    args = ap.parse_args()
    counts = stage(args.processed, args.out)
    print("Partições:", ", ".join(f"{s}={n}" for s, n in counts.items()))
    if args.dry_run:
        print(f"Arquivos em {args.out}; nada foi enviado.")
        return
    print("Publicado em", publish(args.out, args.repo, args.public))


if __name__ == "__main__":
    main()
