"""Descrições textuais de figuras anotadas à mão ou por modelo.

Arquivo: ``annotations/figuras/<exame>_<ano>.yaml``, uma entrada por questão::

    - id: unicamp2027_q039
      fonte: descricao_llm        # vira figure_description_source
      revisado: nao               # "sim" depois da conferência humana
      remover:                    # trechos do enunciado a apagar (opcional),
        - "0,0 1860 1880 ..."     #   ex.: rótulos de gráfico extraídos soltos
      figuras:
        - descricao: "Descrição do gráfico: ..."
          apos: "Texto 1"         # insere depois da linha que contém o trecho
        - descricao: "..."
          antes: "“I want"        # ou insere imediatamente antes do trecho
                                  # (sem âncora: insere no início do enunciado)

Os trechos de ``remover``/``apos``/``antes`` são comparados ignorando
diferenças de espaço e quebra de linha. Âncora ou trecho não encontrado é erro:
o PDF mudou ou a anotação está errada, e isso não pode passar em silêncio.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .text import figure_block, normalize_ws


@dataclass
class FigureAnnotation:
    id: str
    source: str
    reviewed: bool
    figures: list[dict] = field(default_factory=list)
    remove: list[str] = field(default_factory=list)


def load_annotations(path: Path) -> dict[str, FigureAnnotation]:
    if not path.exists():
        return {}
    entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    out = {}
    for e in entries:
        out[e["id"]] = FigureAnnotation(
            id=e["id"],
            source=e.get("fonte", "manual"),
            reviewed=str(e.get("revisado", "nao")).lower() in ("sim", "true"),
            figures=list(e.get("figuras") or []),
            remove=list(e.get("remover") or []),
        )
    return out


def _loose(fragment: str) -> re.Pattern:
    """Regex que casa o trecho com qualquer espaçamento entre as palavras."""
    return re.compile(r"\s+".join(re.escape(tok) for tok in fragment.split()))


def apply_annotation(statement: str, ann: FigureAnnotation) -> str:
    for frag in ann.remove:
        new, n = _loose(frag).subn(" ", statement, count=1)
        if n == 0:
            raise ValueError(f"{ann.id}: trecho a remover não encontrado: {frag[:60]!r}")
        statement = new
    statement = normalize_ws(statement)
    for fig in ann.figures:
        block = figure_block(fig["descricao"])
        if "apos" in fig:
            m = _loose(fig["apos"]).search(statement)
            if not m:
                raise ValueError(f"{ann.id}: âncora 'apos' não encontrada: {fig['apos']!r}")
            end = statement.find("\n", m.end())
            end = len(statement) if end < 0 else end
            statement = statement[:end] + "\n" + block + "\n" + statement[end:]
        elif "antes" in fig:
            m = _loose(fig["antes"]).search(statement)
            if not m:
                raise ValueError(f"{ann.id}: âncora 'antes' não encontrada: {fig['antes']!r}")
            statement = statement[: m.start()] + "\n" + block + "\n" + statement[m.start():]
        else:
            statement = block + "\n" + statement
        statement = normalize_ws(statement)
    return statement
