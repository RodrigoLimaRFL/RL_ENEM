"""Descrições textuais de figuras anotadas à mão ou por modelo.

Arquivo: ``annotations/figuras/<exame>_<ano>.yaml``, uma entrada por questão::

    - id: unicamp2027_q039
      fonte: descricao_llm        # vira figure_description_source
      revisado: nao               # "sim" depois da conferência humana
      observacao: "..."           # notas da revisão (opcional; não vai ao dataset)
      remover:                  # trechos do enunciado a apagar (opcional),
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

import json
import re
import textwrap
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


def from_entry(e: dict) -> FigureAnnotation:
    return FigureAnnotation(
        id=e["id"],
        source=e.get("fonte", "manual"),
        reviewed=str(e.get("revisado", "nao")).lower() in ("sim", "true"),
        figures=list(e.get("figuras") or []),
        remove=list(e.get("remover") or []),
    )


def load_entries(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return yaml.safe_load(path.read_text(encoding="utf-8")) or []


def load_annotations(path: Path) -> dict[str, FigureAnnotation]:
    return {e["id"]: from_entry(e) for e in load_entries(path)}


# Escrita ------------------------------------------------------------------------
# O arquivo é editado à mão e pela interface de revisão (rl_enem.review), então a
# escrita mantém o cabeçalho de comentários e o estilo legível (descrições em
# bloco ">-" quebradas em 80 colunas) em vez de usar yaml.safe_dump.

_FIGURE_KEYS = ("apos", "antes", "descricao")


def _paragraphs(s: str) -> str:
    return re.sub(r"\n+", "\n", normalize_ws(s))


def _plain(s: str) -> str:
    return s if re.fullmatch(r"[\w.-]+", s) else _quoted(s)


def clean_entry(e: dict) -> dict:
    """Forma canônica de uma entrada: só chaves conhecidas, sem campos vazios."""
    out = {"id": e["id"], "fonte": (e.get("fonte") or "manual").strip(),
           "revisado": "sim" if str(e.get("revisado", "nao")).lower() in ("sim", "true") else "nao"}
    if (e.get("observacao") or "").strip():
        out["observacao"] = _paragraphs(e["observacao"])
    remove = [" ".join(r.split()) for r in e.get("remover") or [] if (r or "").strip()]
    if remove:
        out["remover"] = remove
    figs = []
    for f in e.get("figuras") or []:
        fig = {k: normalize_ws(f[k]) for k in ("apos", "antes") if (f.get(k) or "").strip()}
        if len(fig) > 1:
            raise ValueError(f"{e['id']}: figura com 'apos' e 'antes' ao mesmo tempo")
        fig["descricao"] = _paragraphs(f.get("descricao") or "")
        if not fig["descricao"]:
            raise ValueError(f"{e['id']}: figura sem descrição")
        figs.append(fig)
    out["figuras"] = figs
    return out


def _quoted(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)  # string JSON é YAML válido


def _block(s: str, indent: int, width: int = 80) -> tuple[str, list[str]]:
    """Bloco YAML: ``>-`` quebrado em ``width`` colunas, ou ``|-`` se houver
    quebras de linha (tabelas transcritas, versos), que precisam ser mantidas."""
    pad = " " * indent
    if "\n" in s:
        return "|-", [pad + line for line in s.split("\n")]
    return ">-", textwrap.wrap(s, width, initial_indent=pad, subsequent_indent=pad,
                               break_long_words=False, break_on_hyphens=False)


def dump_entries(entries: list[dict], header: str = "") -> str:
    out = [header.rstrip("\n"), ""] if header.strip() else []
    for e in entries:
        e = clean_entry(e)
        out.append(f"- id: {_plain(e['id'])}")
        out.append(f"  fonte: {_plain(e['fonte'])}")
        out.append(f"  revisado: {e['revisado']}")
        if "observacao" in e:
            style, lines = _block(e["observacao"], 4)
            out += [f"  observacao: {style}", *lines]
        if "remover" in e:
            out.append("  remover:")
            for r in e["remover"]:
                if len(r) <= 70:
                    out.append(f"    - {_quoted(r)}")
                else:
                    style, lines = _block(r, 6)
                    out += [f"    - {style}", *lines]
        out.append("  figuras:" if e["figuras"] else "  figuras: []")
        for f in e["figuras"]:
            first = True
            for k in _FIGURE_KEYS:
                if k not in f:
                    continue
                lead = "    - " if first else "      "
                first = False
                if k == "descricao":
                    style, lines = _block(f[k], 8)
                    out += [f"{lead}descricao: {style}", *lines]
                else:
                    out.append(f"{lead}{k}: {_quoted(f[k])}")
        out.append("")
    text = "\n".join(out).rstrip("\n") + "\n"
    expected = [clean_entry(e) for e in entries]
    if (yaml.safe_load(text) or []) != expected:  # nunca grava algo que não relê igual
        raise ValueError("a serialização YAML não reproduz as entradas")
    return text


def file_header(path: Path) -> str:
    """Bloco de comentários do início do arquivo."""
    if not path.exists():
        return ""
    head = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        head.append(line)
    return "\n".join(head)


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
