"""Unicamp e Fuvest (teste limpo) extraídos dos PDFs oficiais.

Unicamp 2027: prova aplicada em 18/10/2026; a Comvest publica quatro versões
(Q/Y, R/Z, S/W, T/X) com as mesmas 72 questões em ordens diferentes. Usamos a
versão Q/Y e o gabarito correspondente.

Fuvest 2027: 1ª fase aplicada em 1/11/2026, 80 questões em quatro versões
(V1 a V4). O site da Fuvest bloqueia downloads automatizados, então o caderno
V1 e o gabarito devem ser colocados manualmente em ``data/raw/fuvest/<ano>/``
(ver README). O gabarito traz as quatro versões intercaladas; lemos só a coluna
V1. Algumas páginas da Fuvest são de coluna única (tabelas e gráficos largos).

Os PDFs não indicam a área das questões. Ela vem de
``annotations/areas/<exame>_<ano>.csv`` (classificação automática conferida
manualmente, conforme a proposta); sem o arquivo, ``area`` fica ``None``.
"""

from __future__ import annotations

import csv
import json
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from ..download import Downloader
from ..figures import FigureAnnotation, apply_annotation, load_annotations
from ..pdf_text import Line, extract_lines, is_full_width, join_lines, page_drawings, page_images
from ..schema import LETTERS, Question
from ..text import normalize_ws

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Layout:
    exam: str
    header: re.Pattern  # início de questão; grupo 1 = número
    alt: re.Pattern  # início de alternativa; grupo 1 = letra
    n_alternatives: int
    noise: tuple[re.Pattern, ...] = ()
    shared: re.Pattern = re.compile(
        r"(?i)^textos?\s+para\s+as\s+quest(?:ões|oes)\s+(?:de\s+)?(\d+)\s*(?:,\s*\d+\s*)*(?:e|a)\s*(\d+)"
    )
    # fim explícito de questão; sem ele, o fim da última alternativa é inferido
    # pelo recuo das linhas
    end: re.Pattern | None = None


UNICAMP = Layout(
    exam="UNICAMP",
    header=re.compile(r"^QUESTÃO\s+(\d{1,2})\s*$"),
    alt=re.compile(r"^([a-d])\)\s"),
    n_alternatives=4,
    noise=(re.compile(r"^\d{1,2}$"), re.compile(r"^UNICAMP\b.*\d{4}"), re.compile(r"(?i)^rascunho$")),
)

FUVEST = Layout(  # conferido no caderno V1 de 2027
    exam="FUVEST",
    header=re.compile(r"^\{(\d{2})\}$"),
    alt=re.compile(r"^\(([A-E])\)(?:\s|$)"),
    n_alternatives=5,
    noise=(re.compile(r"^Concurso Vestibular FUVEST \d{4}"), re.compile(r"^\d{1,2}$")),
    end=re.compile(r"^#{3,}$"),
)

UNICAMP_URLS = {
    2027: ("https://www.comvest.unicamp.br/vest2027/F1/F1_2027_Q_Y.pdf",
           "https://www.comvest.unicamp.br/wp-content/uploads/2026/10/gabarito_2027_QY.pdf"),
}


@dataclass
class _Q:
    number: int
    header: Line
    lines: list[Line] = field(default_factory=list)
    preamble: list[Line] = field(default_factory=list)


def parse_answer_key_pairs(text: str) -> dict[int, str | None]:
    """Gabarito em pares ``número letra``. None = anulada."""
    toks = [t.strip() for t in text.split() if t.strip()]
    key: dict[int, str | None] = {}
    for a, b in zip(toks, toks[1:]):
        if a.isdigit() and 1 <= int(a) <= 200:
            if b.upper() in LETTERS and len(b) == 1:
                key.setdefault(int(a), b.upper())
            elif b.lower().startswith("anulad") or b in ("*", "X"):
                key.setdefault(int(a), None)
    return key


def parse_answer_key_column(pdf_path: Path, label: str) -> dict[int, str | None]:
    """Gabarito com uma coluna por versão de prova (Fuvest: PROVA V1 ... V4).

    Usa só as palavras sob o cabeçalho ``label`` na 1ª página, até o meio do
    caminho para o cabeçalho da versão seguinte; ler o texto corrido misturaria
    as versões, que vêm intercaladas linha a linha.
    """
    words = pymupdf.open(pdf_path)[0].get_text("words")
    heads = sorted((w for w in words if re.fullmatch(r"V\d", w[4])), key=lambda w: w[0])
    mine = next((k for k, w in enumerate(heads) if w[4] == label), None)
    if mine is None:
        raise ValueError(f"{pdf_path.name}: cabeçalho {label} não encontrado")
    # colunas igualmente espaçadas: a fronteira fica a meio caminho entre cabeçalhos
    left = (heads[mine - 1][0] + heads[mine][0]) / 2 if mine else 0
    right = (heads[mine][0] + heads[mine + 1][0]) / 2 if mine + 1 < len(heads) else float("inf")
    top = heads[mine][3]
    col = sorted((w for w in words if w[1] > top and left <= w[0] < right),
                 key=lambda w: (round(w[1]), w[0]))
    return parse_answer_key_pairs(" ".join(w[4] for w in col))


def read_csv_key(path: Path) -> dict[int, str | None]:
    with path.open(encoding="utf-8") as f:
        return {int(r["numero"]): (r["gabarito"].strip().upper() or None) for r in csv.DictReader(f)}


def _continues(prev: Line, ln: Line, marker: Line) -> bool:
    """A linha ainda pertence à alternativa iniciada em ``marker``?"""
    return (
        (ln.page, ln.col) == (prev.page, prev.col)
        and ln.x0 > marker.x0 + 5
        and ln.y0 - prev.y1 < 6
    )


def _is_last_alt(marker: Line, layout: Layout) -> bool:
    letter = layout.alt.match(marker.text.strip()).group(1).upper()
    return LETTERS.index(letter) == layout.n_alternatives - 1


def split_questions(lines: list[Line], layout: Layout) -> list[_Q]:
    """Agrupa linhas por questão; texto entre questões vira preâmbulo da seguinte."""
    qs: list[_Q] = []
    pending: list[Line] = []  # linhas após a última alternativa da questão anterior
    in_alt: Line | None = None  # marcador da alternativa corrente
    prev: Line | None = None
    started = False
    closed = False  # passou do marcador de fim (layout.end) da questão corrente
    for ln in lines:
        text = ln.text.strip()
        if any(p.search(text) for p in layout.noise):
            continue
        m = layout.header.match(text)
        if m:
            started = True
            qs.append(_Q(int(m.group(1)), ln, preamble=pending))
            pending, in_alt, prev, closed = [], None, None, False
            continue
        if not started:
            # antes da 1ª questão, só um texto compartilhado ("Texto para as
            # questões 01 e 02") é aproveitado; o resto é capa e instruções
            if pending or layout.shared.match(text):
                pending.append(ln)
            continue
        cur = qs[-1]
        if closed:
            pending.append(ln)
        elif layout.end is not None and layout.end.match(text):
            closed = True
        elif layout.alt.match(text):
            letter = layout.alt.match(text).group(1).upper()
            if in_alt is None and letter != "A":
                cur.lines.append(ln)  # "a)" no corpo do texto, não é alternativa
                prev = ln
                continue
            in_alt = ln
            cur.lines.append(ln)
        elif in_alt is not None and layout.end is None and _is_last_alt(in_alt, layout):
            if not pending and _continues(prev, ln, in_alt):
                cur.lines.append(ln)
            else:
                pending.append(ln)
        else:
            cur.lines.append(ln)
        prev = ln
    return qs


def _parts(q: _Q, layout: Layout) -> tuple[str, list[str]] | None:
    idx = [i for i, ln in enumerate(q.lines) if layout.alt.match(ln.text.strip())]
    # mantém só a sequência final a, b, c, ...
    seq: list[int] = []
    want = layout.n_alternatives - 1
    for i in reversed(idx):
        if layout.alt.match(q.lines[i].text.strip()).group(1).upper() == LETTERS[want]:
            seq.append(i)
            want -= 1
            if want < 0:
                break
    if len(seq) != layout.n_alternatives:
        return None
    seq.reverse()
    statement = join_lines(q.lines[: seq[0]])
    alts = []
    for k, start in enumerate(seq):
        end = seq[k + 1] if k + 1 < len(seq) else len(q.lines)
        text = join_lines(q.lines[start:end])
        alts.append(normalize_ws(layout.alt.sub("", text, count=1)))
    return normalize_ws(statement), alts


def _shared_targets(preamble: list[Line], layout: Layout) -> range | None:
    for ln in preamble[:3]:
        m = layout.shared.match(ln.text.strip())
        if m:
            return range(int(m.group(1)), int(m.group(2)) + 1)
    return None


# Páginas só com texto têm de 0 a 5 traços vetoriais (fios separadores); gráficos
# e diagramas têm dezenas. Acima deste número na região da questão, há figura.
_MIN_DRAWINGS_FOR_FIGURE = 8


def _images_for(doc: pymupdf.Document, lines: list[Line]) -> list[tuple[int, pymupdf.Rect]]:
    """Figuras (imagens raster ou gráficos vetoriais) na região ocupada pelas linhas."""
    spans: dict[tuple[int, int], tuple[float, float]] = {}
    for ln in lines:
        k = (ln.page, ln.col)
        y0, y1 = spans.get(k, (ln.y0, ln.y1))
        spans[k] = (min(y0, ln.y0), max(y1, ln.y1))
    found = []
    for (page, col), (y0, y1) in spans.items():
        pg = doc[page]
        half = pg.rect.width / 2
        single = is_full_width(pg)

        def inside(r: pymupdf.Rect, margin: float) -> bool:
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            return (single or (cx >= half) == (col == 1)) and y0 - margin <= cy <= y1 + margin

        found += [(page, r) for r in page_images(pg) if inside(r, 5)]
        vec = [r for r in page_drawings(pg) if inside(r, 0)]
        if len(vec) >= _MIN_DRAWINGS_FOR_FIGURE:
            box = pymupdf.Rect(vec[0])
            for r in vec[1:]:
                box |= r
            if not _is_text_frame(pg, box, vec):
                found.append((page, box))
    return _merge_overlapping(found)


# Fração da área coberta por palavras acima da qual uma moldura vazia (sem traços
# internos) é só um quadro de texto, como os verbetes e excertos emoldurados da
# Fuvest (~0,55). Gráficos e tabelas ficam abaixo de 0,40 ou têm traços internos.
_TEXT_FRAME_COVERAGE = 0.45


def _is_text_frame(pg: pymupdf.Page, box: pymupdf.Rect, vec: list[pymupdf.Rect]) -> bool:
    inner = box + (2, 2, -2, -2)
    if any(inner.contains(r) for r in vec):
        return False
    words = [pymupdf.Rect(w[:4]) for w in pg.get_text("words")]
    covered = sum(w.get_area() for w in words if box.contains(w))
    return covered / max(box.get_area(), 1.0) >= _TEXT_FRAME_COVERAGE


def _merge_overlapping(found: list[tuple[int, pymupdf.Rect]]) -> list[tuple[int, pymupdf.Rect]]:
    """Une recortes que se sobrepõem (pedaços raster de um mesmo gráfico vetorial)."""
    out: list[tuple[int, pymupdf.Rect]] = []
    for page, r in found:
        r = pymupdf.Rect(r)
        merged = True
        while merged:
            merged = False
            for k, (p2, r2) in enumerate(out):
                if p2 == page and r.intersects(r2):
                    r |= r2
                    del out[k]
                    merged = True
                    break
        out.append((page, r))
    return out


def load_areas(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def parse_exam(
    pdf_path: Path,
    key: dict[int, str | None],
    layout: Layout,
    year: int,
    edition: str,
    areas: dict[str, dict],
    figures_dir: Path | None = None,
    figure_notes: dict[str, FigureAnnotation] | None = None,
) -> tuple[list[Question], list[str]]:
    figure_notes = figure_notes or {}
    doc = pymupdf.open(pdf_path)
    if figures_dir is not None:  # recomeça do zero para não sobrarem recortes antigos
        shutil.rmtree(figures_dir, ignore_errors=True)
        figures_dir.mkdir(parents=True)
    raw = split_questions(extract_lines(doc, detect_full_width=True), layout)
    shared: dict[int, list[Line]] = {}
    for q in raw:
        targets = _shared_targets(q.preamble, layout)
        if targets:
            for n in targets:
                shared.setdefault(n, []).extend(q.preamble)
        elif q.preamble:
            shared.setdefault(q.number, []).extend(q.preamble)
    out, errors = [], []
    review = []  # questões com figura, antes da anotação (lidas por rl_enem.review)
    for q in raw:
        qid = f"{layout.exam.lower()}{year}_q{q.number:03d}"
        parts = _parts(q, layout)
        if parts is None:
            errors.append(f"{qid}: alternativas não encontradas")
            continue
        statement, alts = parts
        pre = shared.get(q.number, [])
        if pre:
            statement = normalize_ws(join_lines(pre) + "\n\n" + statement)
        if q.number not in key:
            errors.append(f"{qid}: ausente do gabarito")
            continue
        answer = key[q.number]
        imgs = _images_for(doc, pre + [q.header] + q.lines)
        if figures_dir is not None and imgs:
            for k, (page, rect) in enumerate(imgs):
                doc[page].get_pixmap(clip=rect, dpi=150).save(figures_dir / f"{qid}_{k}.png")
            review.append({
                "id": qid, "number": q.number, "statement": statement, "alternatives": alts,
                "answer": answer,
                "images": [{"file": f"{qid}_{k}.png", "page": page, "rect": list(rect)}
                           for k, (page, rect) in enumerate(imgs)],
            })
        lab = areas.get(qid, {})
        note = figure_notes.get(qid)
        if note is not None:
            statement = apply_annotation(statement, note)
        out.append(
            Question(
                id=qid,
                source=layout.exam.lower(),
                exam=layout.exam,
                year=year,
                number=q.number,
                edition=edition,
                statement=statement,
                alternatives=alts,
                answer=answer,
                nullified=answer is None,
                area=(lab.get("area") or None),
                subjects=[s for s in (lab.get("disciplinas") or "").split(";") if s],
                foreign_language="ingles" if "ingles" in (lab.get("disciplinas") or "") else None,
                has_figure=bool(imgs),
                figure_description_source=note.source if note else None,
                meta={
                    "n_images": len(imgs),
                    "area_revisada": lab.get("revisado") == "sim",
                    "descricao_revisada": note.reviewed if note else None,
                },
            )
        )
    if figures_dir is not None:
        pages = sorted({im["page"] for r in review for im in r["images"]})
        (figures_dir / "questoes.json").write_text(json.dumps({
            "pdf": str(Path(pdf_path).resolve()),
            "page_sizes": {p: [doc[p].rect.width, doc[p].rect.height] for p in pages},
            "questions": review,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    return out, errors


def load_unicamp(dl: Downloader, years: range, annotations: Path, interim: Path) -> list[Question]:
    out = []
    for year in years:
        if year not in UNICAMP_URLS:
            raise ValueError(f"Unicamp {year}: URLs não cadastradas em UNICAMP_URLS")
        prova_url, gab_url = UNICAMP_URLS[year]
        prova = dl.fetch(prova_url, f"unicamp/{year}/{prova_url.rsplit('/', 1)[1]}")
        gab = dl.fetch(gab_url, f"unicamp/{year}/{gab_url.rsplit('/', 1)[1]}")
        key = parse_answer_key_pairs("\n".join(p.get_text() for p in pymupdf.open(gab)))
        areas = load_areas(annotations / "areas" / f"unicamp_{year}.csv")
        notes = load_annotations(annotations / "figuras" / f"unicamp_{year}.yaml")
        qs, errors = parse_exam(prova, key, UNICAMP, year, "Q_Y", areas, interim / "figures" / f"unicamp_{year}", notes)
        for e in errors:
            log.warning("Unicamp %d: %s", year, e)
        log.info("Unicamp %d: %d questões extraídas, %d erros", year, len(qs), len(errors))
        out.extend(qs)
    return out


def load_fuvest(dl: Downloader, years: range, annotations: Path, interim: Path) -> list[Question]:
    """Lê ``data/raw/fuvest/<ano>/prova.pdf`` e o gabarito (PDF ou CSV manual)."""
    out = []
    for year in years:
        folder = dl.raw_dir / "fuvest" / str(year)
        prova = folder / "prova.pdf"
        if not prova.exists():
            log.warning("Fuvest %d: %s não encontrado; pulando (ver README)", year, prova)
            continue
        dl.register_local(prova)
        csv_key = annotations / "gabaritos" / f"fuvest_{year}.csv"
        if csv_key.exists():
            key = read_csv_key(csv_key)
        elif (folder / "gabarito.pdf").exists():
            dl.register_local(folder / "gabarito.pdf")
            key = parse_answer_key_column(folder / "gabarito.pdf", "V1")
        else:
            log.warning("Fuvest %d: gabarito ausente; pulando", year)
            continue
        areas = load_areas(annotations / "areas" / f"fuvest_{year}.csv")
        notes = load_annotations(annotations / "figuras" / f"fuvest_{year}.yaml")
        qs, errors = parse_exam(prova, key, FUVEST, year, "V1", areas, interim / "figures" / f"fuvest_{year}", notes)
        for e in errors:
            log.warning("Fuvest %d: %s", year, e)
        if not qs:
            log.error("Fuvest %d: nenhuma questão extraída; o layout FUVEST precisa ser ajustado", year)
        out.extend(qs)
    return out
