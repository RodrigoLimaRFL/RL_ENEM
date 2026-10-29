"""ENEM 2018-2021 extraído dos PDFs oficiais do INEP.

Nenhum conjunto pronto cobre essas edições com fidelidade (ver docs/fontes.md),
então extraímos do caderno 9 (laranja, ledor) do 1º dia, que reúne Linguagens
(1-45) e Humanas (46-90) e traz as figuras já substituídas por descrição
textual escrita pelo INEP. O gabarito vem do PDF oficial correspondente.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import pymupdf

from ..download import Downloader
from ..enem import area_of
from ..pdf_text import Line, extract_lines, join_lines, page_images
from ..schema import LETTERS, Question
from ..text import normalize_ws

log = logging.getLogger(__name__)

_BASE_OLD = "https://download.inep.gov.br/educacao_basica/enem"
_BASE_NEW = "https://download.inep.gov.br/enem/provas_e_gabaritos"

# Caderno 9 (ledor) do 1º dia, aplicação regular impressa, e seu gabarito.
LEDOR_D1 = {
    2018: (f"{_BASE_OLD}/provas/2018/2018_PV_impresso_D1_CD9.pdf",
           f"{_BASE_OLD}/gabaritos/2018/GAB_ENEM_2018_DIA_1_LARANJA_LEDOR.pdf"),
    2019: (f"{_BASE_OLD}/provas/2019/2019_PV_impresso_D1_CD9.pdf",
           f"{_BASE_OLD}/gabaritos/2019/gabarito_1_dia_caderno_9_laranja_braile_e_ledor_aplicacao_regular.pdf"),
    2020: (f"{_BASE_NEW}/2020_PV_impresso_D1_CD9.pdf", f"{_BASE_NEW}/2020_GB_impresso_D1_CD9.pdf"),
    2021: (f"{_BASE_NEW}/2021_PV_impresso_D1_CD9.pdf", f"{_BASE_NEW}/2021_GB_impresso_D1_CD9.pdf"),
}

_HEADER = re.compile(r"^(?:QUESTÃO|Questão)\s+(\d{1,3})\s*$")
_LANG = re.compile(r"\(op[çc][ãa]o\s+(ingl[êe]s|espanhol)\)", re.I)
_NOISE = [
    re.compile(r"^\*[\w]+\*$"),  # código de barras
    re.compile(r"(LC|CH)\s*-\s*1[º°]\s*dia\s*\|", re.I),  # cabeçalho/rodapé
    re.compile(r"1[º°]\s*dia\s*\|\s*Caderno", re.I),
    re.compile(r"^Transcreva a sua Redação", re.I),
    re.compile(r"^\d{1,2}$"),  # número de página
    re.compile(r"^(LINGUAGENS, CÓDIGOS|CIÊNCIAS HUMANAS)", re.I),
    re.compile(r"^Questões de \d+ a \d+", re.I),
    re.compile(r"^E SUAS TECNOLOGIAS$", re.I),
]
# A proposta de redação fica entre as questões 45 e 46 do caderno.
_ESSAY = re.compile(r"^(INSTRUÇÕES PARA A REDAÇÃO|PROPOSTA DE REDAÇÃO|TEXTOS MOTIVADORES)", re.I)
_ALT_MARK = re.compile(r"^([A-E])(?:\s|$)")
_ALT_FONT = "BundesbahnPi"  # fonte das letras das alternativas nos cadernos 2018-2021


# O caderno ledor 2020 escreve parênteses por extenso, para leitura em voz alta.
_SPOKEN = [
    (re.compile(r"\s*\babre parêntese\s*", re.I), " ("),
    (re.compile(r"\s*\bfecha parêntese\b", re.I), ")"),
]


def unspeak(text: str) -> str:
    for pat, rep in _SPOKEN:
        text = pat.sub(rep, text)
    return normalize_ws(text)


def parse_answer_key(text: str) -> dict[int, list[str | None]]:
    """{número: [resposta]} ou, para 1-5, [inglês, espanhol]. None = anulada."""
    toks = [t.strip() for t in text.splitlines() if t.strip()]
    i_en, i_es = text.find("INGLÊS"), text.find("ESPANHOL")
    swap = i_en > i_es >= 0
    key: dict[int, list[str | None]] = {}
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.isdigit() and 1 <= int(t) <= 180:
            answers = []
            j = i + 1
            while j < len(toks) and (toks[j] in LETTERS or toks[j].lower().startswith("anulad") or toks[j] == "X"):
                answers.append(toks[j] if toks[j] in LETTERS else None)
                j += 1
            if answers:
                n = int(t)
                key[n] = answers[::-1] if (swap and len(answers) == 2) else answers
                i = j
                continue
        i += 1
    return key


@dataclass
class _Block:
    number: int
    language: str | None
    lines: list[Line] = field(default_factory=list)


def _is_noise(ln: Line) -> bool:
    if any("C39" in f for f in ln.fonts):
        return True
    text = ln.text.strip()
    return any(p.search(text) for p in _NOISE)


def split_questions(lines: list[Line]) -> list[_Block]:
    blocks: list[_Block] = []
    lang: str | None = None
    skipping = False  # dentro da proposta de redação
    for ln in lines:
        text = ln.text.strip()
        m = _LANG.search(text)
        if m:
            lang = "ingles" if m.group(1).lower().startswith("ingl") else "espanhol"
            continue
        m = _HEADER.match(text)
        if m:
            skipping = False
            number = int(m.group(1))
            blocks.append(_Block(number, lang if number <= 5 else None))
            continue
        if _ESSAY.search(text):
            skipping = True
        if skipping or not blocks or _is_noise(ln):
            continue
        blocks[-1].lines.append(ln)
    return blocks


def _alt_markers(lines: list[Line]) -> list[int] | None:
    """Índices das linhas que iniciam as alternativas A-E (as últimas cinco, em ordem)."""
    cand = [
        i for i, ln in enumerate(lines)
        if _ALT_MARK.match(ln.text) and (_ALT_FONT in ln.first_font or "\t" in ln.text[:3])
    ]
    found: list[int] = []
    want = 4  # procura E, D, C, B, A de trás para frente
    for i in reversed(cand):
        if lines[i].text[0] == LETTERS[want]:
            found.append(i)
            want -= 1
            if want < 0:
                break
    return found[::-1] if len(found) == 5 else None


def _trim_trailing(lines: list[Line]) -> list[Line]:
    """Remove linhas sem recuo depois do início da última alternativa (lixo de página)."""
    if not lines:
        return lines
    marker = lines[0]
    keep = [marker]
    for ln in lines[1:]:
        same_col = (ln.page, ln.col) == (marker.page, marker.col)
        if same_col and ln.x0 <= marker.x0 + 3:
            break
        keep.append(ln)
    return keep


def block_to_parts(block: _Block) -> tuple[str, list[str]] | None:
    marks = _alt_markers(block.lines)
    if marks is None:
        return None
    statement = join_lines(block.lines[: marks[0]])
    alts = []
    for k, start in enumerate(marks):
        end = marks[k + 1] if k + 1 < len(marks) else len(block.lines)
        seg = block.lines[start:end]
        if k == len(marks) - 1:
            seg = _trim_trailing(seg)
        text = join_lines(seg)
        alts.append(normalize_ws(text[1:]))
    return unspeak(statement), [unspeak(a) for a in alts]


def _figure_regions(doc: pymupdf.Document, block: _Block) -> int:
    """Quantidade de imagens raster dentro da região ocupada pela questão."""
    spans: dict[tuple[int, int], tuple[float, float]] = {}
    for ln in block.lines:
        k = (ln.page, ln.col)
        y0, y1 = spans.get(k, (ln.y0, ln.y1))
        spans[k] = (min(y0, ln.y0), max(y1, ln.y1))
    n = 0
    for (page, col), (y0, y1) in spans.items():
        pg = doc[page]
        half = pg.rect.width / 2
        for r in page_images(pg):
            c = (r.x0 + r.x1) / 2
            if (c >= half) == (col == 1) and y0 - 5 <= (r.y0 + r.y1) / 2 <= y1 + 5:
                n += 1
    return n


def parse_booklet(pdf_path, key: dict[int, list[str | None]], year: int) -> tuple[list[Question], list[str]]:
    doc = pymupdf.open(pdf_path)
    blocks = split_questions(extract_lines(doc))
    out, errors = [], []
    for b in blocks:
        parts = block_to_parts(b)
        suffix = {"ingles": "_en", "espanhol": "_es"}.get(b.language or "", "")
        qid = f"enem{year}_q{b.number:03d}{suffix}"
        if parts is None:
            errors.append(f"{qid}: alternativas A-E não encontradas")
            continue
        statement, alts = parts
        answers = key.get(b.number)
        if not answers:
            errors.append(f"{qid}: ausente do gabarito")
            continue
        if b.number <= 5 and len(answers) == 2:
            answer = answers[0] if b.language == "ingles" else answers[1]
        else:
            answer = answers[0]
        described = bool(re.search(r"(?im)^descri[çc][ãa]o d[aoe]s?\b", statement))
        n_img = _figure_regions(doc, b)
        out.append(
            Question(
                id=qid,
                source="inep",
                exam="ENEM",
                year=year,
                number=b.number,
                statement=statement,
                alternatives=alts,
                answer=answer,
                nullified=answer is None,
                area=area_of(year, b.number),
                foreign_language=b.language if b.number <= 5 else None,
                has_figure=described or n_img > 0,
                figure_description_source="ledor" if described else None,
                meta={"caderno": "D1_CD9_ledor", "images_in_region": n_img},
            )
        )
    return out, errors


def load_inep(dl: Downloader, years: range) -> list[Question]:
    out = []
    for year in years:
        if year not in LEDOR_D1:
            raise ValueError(f"ENEM {year}: URL do caderno ledor não cadastrada em LEDOR_D1")
        prova_url, gab_url = LEDOR_D1[year]
        prova = dl.fetch(prova_url, f"inep/{year}/{prova_url.rsplit('/', 1)[1]}")
        gab = dl.fetch(gab_url, f"inep/{year}/{gab_url.rsplit('/', 1)[1]}")
        key = parse_answer_key("\n".join(p.get_text() for p in pymupdf.open(gab)))
        qs, errors = parse_booklet(prova, key, year)
        for e in errors:
            log.warning("ENEM %d: %s", year, e)
        log.info("ENEM %d (INEP): %d questões extraídas, %d erros", year, len(qs), len(errors))
        out.extend(qs)
    return out
