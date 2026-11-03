"""Extração de linhas de texto de PDFs de provas, com ordem de leitura por coluna.

Dois problemas dos PDFs oficiais motivam este módulo:

1. Layout em duas colunas: a ordem dos blocos devolvida pelo PyMuPDF mistura
   colunas e legendas. Ordenamos por (página, coluna, y).
2. Fontes com mapeamento de caracteres quebrado (ex.: ENEM 2021): o subconjunto
   CFF embutido nomeia os glifos como ``gNN``, onde NN é o índice do glifo na
   fonte TrueType original, e o ToUnicode do PDF está incompleto ou errado.
   Para essas fontes, recuperamos o caractere pelo GID de cada glifo
   (``page.get_texttrace``) em vez de confiar no ToUnicode. A ordem de glifos da
   Arial segue a ordem padrão do Macintosh até o índice 171 e, dali em diante,
   fica deslocada em uma posição (não há ``nonbreakingspace`` no índice 172);
   isso foi verificado em contexto no caderno ENEM 2021 (ex.: QUESTÕES, CARTÃO,
   ligadura "fi", aspas curvas).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import pymupdf
from fontTools.agl import toUnicode
from fontTools.cffLib import CFFFontSet
from fontTools.ttLib.standardGlyphOrder import standardGlyphOrder

_GNAME = re.compile(r"^g(\d+)$")


@dataclass
class Line:
    text: str
    page: int
    col: int
    x0: float
    y0: float
    x1: float
    y1: float
    fonts: tuple[str, ...] = field(default_factory=tuple)

    @property
    def first_font(self) -> str:
        return self.fonts[0] if self.fonts else ""


def _strip_subset(name: str) -> str:
    return name.split("+", 1)[1] if "+" in name else name


# Glifos da Arial fora da ordem padrão, identificados pelo contexto no ENEM 2021.
_ARIAL_EXTRA = {4231: "ff", 3032: ""}
_ARIAL_SHIFT_FROM = 172
# Fontes com ao menos esta quantidade de glifos ``gNN`` são decodificadas pelo GID.
_MIN_GENERIC_GLYPHS = 5


def _glyph_name_to_char(name: str, family: str = "") -> str | None:
    m = _GNAME.match(name)
    if m:
        idx = int(m.group(1))
        arial = family.startswith("Arial")
        if arial and idx in _ARIAL_EXTRA:
            return _ARIAL_EXTRA[idx]
        if arial and idx >= _ARIAL_SHIFT_FROM:
            idx += 1
        if idx >= len(standardGlyphOrder):
            return None
        name = standardGlyphOrder[idx]
    if name in (".notdef", ".null", "nonmarkingreturn"):
        return None
    ch = toUnicode(name)
    return ch or None


def _broken_font_maps(doc: pymupdf.Document, page: pymupdf.Page) -> dict[str, dict[int, str]]:
    """Mapa {nome da fonte: {gid: caractere}} para fontes com glifos ``gNN``."""
    maps: dict[str, dict[int, str]] = {}
    for xref, ext, _type, basefont, *_ in page.get_fonts():
        if ext != "cff":
            continue
        order = _cff_glyph_order(doc, xref)
        if not order:
            continue
        generic = sum(1 for n in order if _GNAME.match(n))
        if generic < _MIN_GENERIC_GLYPHS:
            continue
        family = _strip_subset(basefont)
        gmap = {}
        for gid, name in enumerate(order):
            ch = _glyph_name_to_char(name, family)
            if ch is not None:
                gmap[gid] = ch
        maps[family] = gmap
    return maps


def _cff_glyph_order(doc: pymupdf.Document, xref: int) -> list[str] | None:
    try:
        _name, _ext, _type, buf = doc.extract_font(xref)
        cff = CFFFontSet()
        cff.decompile(io.BytesIO(buf), None)
        return list(cff[cff.fontNames[0]].getGlyphOrder())
    except Exception:
        return None


def _origin_key(x: float, y: float) -> tuple[int, int]:
    return (round(x * 10), round(y * 10))


def _repaired_chars(doc: pymupdf.Document, page: pymupdf.Page) -> dict[tuple[int, int], str]:
    """Caracteres corrigidos indexados pela origem do glifo na página."""
    maps = _broken_font_maps(doc, page)
    if not maps:
        return {}
    fixed: dict[tuple[int, int], str] = {}
    for span in page.get_texttrace():
        gmap = maps.get(span["font"])
        if gmap is None:
            continue
        for ucs, gid, origin, _bbox in span["chars"]:
            ch = gmap.get(gid)
            if ch is not None:
                fixed[_origin_key(*origin)] = ch
    return fixed


def is_full_width(page: pymupdf.Page) -> bool:
    """Página de coluna única numa prova em duas colunas (tabelas e gráficos
    largos): muitas linhas de texto atravessam o meio da página."""
    mid = page.rect.width / 2
    n = cross = 0
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            if abs(line["dir"][1]) > 0.01 or not "".join(s["text"] for s in line["spans"]).strip():
                continue
            n += 1
            x0, _, x1, _ = line["bbox"]
            cross += x0 < mid - 10 and x1 > mid + 10
    return cross >= 10 and cross >= 0.2 * n


def extract_lines(
    doc: pymupdf.Document,
    pages: range | None = None,
    columns: int = 2,
    detect_full_width: bool = False,
) -> list[Line]:
    """Linhas horizontais do documento em ordem de leitura (página, coluna, y).

    Com ``detect_full_width``, páginas de coluna única (``is_full_width``) são
    lidas de cima para baixo, todas as linhas na coluna 0.
    """
    out: list[Line] = []
    for pno in pages if pages is not None else range(doc.page_count):
        page = doc[pno]
        fixed = _repaired_chars(doc, page)
        width = page.rect.width
        page_columns = 1 if detect_full_width and is_full_width(page) else columns
        page_lines: list[Line] = []
        for block in page.get_text("rawdict")["blocks"]:
            for line in block.get("lines", []):
                if abs(line["dir"][1]) > 0.01:  # texto vertical (créditos de imagem)
                    continue
                chars, fonts = [], []
                for span in line["spans"]:
                    fonts.append(span["font"])
                    for c in span["chars"]:
                        chars.append(fixed.get(_origin_key(*c["origin"]), c["c"]))
                text = "".join(chars)
                if not text.strip() or _mostly_control(text):
                    continue
                x0, y0, x1, y1 = line["bbox"]
                col = min(int(x0 / (width / page_columns)), page_columns - 1) if page_columns > 1 else 0
                page_lines.append(Line(text, pno, col, x0, y0, x1, y1, tuple(fonts)))
        page_lines.sort(key=lambda ln: (ln.col, round(ln.y0), ln.x0))
        out.extend(_merge_same_baseline(page_lines))
    return out


def _merge_same_baseline(lines: list[Line], tol: float = 2.0) -> list[Line]:
    """Une fragmentos da mesma linha visual (texto justificado vira vários pedaços)."""
    merged: list[Line] = []
    for ln in lines:
        prev = merged[-1] if merged else None
        if (
            prev is not None
            and prev.col == ln.col
            and abs(prev.y0 - ln.y0) <= tol
            and abs(prev.y1 - ln.y1) <= tol
            and ln.x0 >= prev.x1 - 1
        ):
            sep = "" if prev.text.endswith((" ", "\t")) else " "
            merged[-1] = Line(
                prev.text + sep + ln.text, prev.page, prev.col,
                prev.x0, min(prev.y0, ln.y0), ln.x1, max(prev.y1, ln.y1),
                prev.fonts + ln.fonts,
            )
        else:
            merged.append(ln)
    return merged


def _mostly_control(text: str) -> bool:
    """Linhas de glifos sem mapeamento (texto dentro de gráficos vetoriais)."""
    ctrl = sum(1 for c in text if ord(c) < 0x20 and c not in "\t\n")
    return ctrl > 0.3 * len(text.strip())


def page_drawings(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Retângulos dos traços vetoriais da página (gráficos, diagramas, molduras)."""
    return [pymupdf.Rect(d["rect"]) for d in page.get_drawings()]


def join_lines(lines: list[Line], wrap_tolerance: float = 0.12) -> str:
    """Junta linhas em parágrafos.

    Uma linha é considerada quebra automática (e unida à seguinte com espaço)
    quando termina perto da margem direita da sua coluna; caso contrário, a
    quebra é mantida (versos, listas, títulos). Hifenização com soft hyphen é
    desfeita.
    """
    if not lines:
        return ""
    right: dict[tuple[int, int], float] = {}
    left: dict[tuple[int, int], float] = {}
    for ln in lines:
        k = (ln.page, ln.col)
        right[k] = max(right.get(k, 0.0), ln.x1)
        left[k] = min(left.get(k, 1e9), ln.x0)
    parts: list[str] = []
    for i, ln in enumerate(lines):
        text = clean_text(ln.text)
        parts.append(text)
        if i == len(lines) - 1:
            break
        k = (ln.page, ln.col)
        width = max(right[k] - left[k], 1.0)
        wrapped = (right[k] - ln.x1) <= wrap_tolerance * width
        if text.endswith("­"):
            parts[-1] = text[:-1]
        elif wrapped:
            parts.append(" ")
        else:
            parts.append("\n")
    joined = "".join(parts).replace("­", "")
    joined = re.sub(r"[ \t]+", " ", joined)
    joined = re.sub(r" *\n *", "\n", joined)
    return joined.strip()


_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}


def clean_text(text: str) -> str:
    text = text.replace("\t", " ").replace(" ", " ").replace("﻿", "")
    text = text.replace("ꞌ", "'")  # apóstrofo "saltillo" usado em alguns cadernos
    # alguns cadernos inserem um espaço espúrio depois da ligadura ("ﬁ lmación")
    text = re.sub("([ﬀ-ﬄ]) (?=[a-záéíóúâêôãõç])", r"\1", text)
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)
    return re.sub(r" {2,}", " ", text).rstrip()


def page_images(page: pymupdf.Page, min_area: float = 1500.0) -> list[pymupdf.Rect]:
    """Retângulos das imagens raster da página (ignora ícones minúsculos)."""
    rects = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"])
        if r.get_area() >= min_area:
            rects.append(r)
    return rects
