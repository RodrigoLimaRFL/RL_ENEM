"""Fontes já organizadas, publicadas no Hugging Face (revisões fixadas).

* ENEM Challenge (Silveira e Mauá, 2017), via ``eduagarcia/enem_challenge``:
  ENEM 2009-2017 (inclui a 2ª aplicação de 2016) e também 2022-2023, que aqui
  são ignorados para não sobrepor o teste. Questões com imagem já foram
  removidas pelos autores do conjunto.
* ENEM 2022-2024 (Pires et al., 2023), via ``maritaca-ai/enem`` (Apache-2.0).
  As figuras vêm com a descrição textual do caderno ledor.
* BLUEX (Almeida et al., 2023; Santos et al., 2025), via
  ``portuguese-benchmark-datasets/BLUEX``: Unicamp e USP/Fuvest 2018-2025, com
  legendas automáticas das imagens (``blind_captions`` e ``context_captions``).
"""

from __future__ import annotations

import json
import math
import re

import pandas as pd

from ..download import Downloader
from ..enem import area_of, is_foreign_language_slot
from ..schema import Question
from ..text import figure_block, guess_foreign_language, normalize_ws, strip_alt_prefix

HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"

ENEM_CHALLENGE = ("eduagarcia/enem_challenge", "e7e3c60c4ac4e628a07793f8ee26b5919022da0e")
MARITACA = ("maritaca-ai/enem", "b2a7257356b0f56b740d57f23f8a575542ff6c0c")
BLUEX = ("portuguese-benchmark-datasets/BLUEX", "cb5d60a88a4fd9f20ad4c3ea55085c7155396836")


def _hf(dl: Downloader, repo_rev: tuple[str, str], path: str, local: str):
    repo, rev = repo_rev
    return dl.fetch(HF.format(repo=repo, rev=rev, path=path), local)


def _foreign(year: int, number: int, text: str) -> str | None:
    if not is_foreign_language_slot(year, number):
        return None
    return guess_foreign_language(text) or "desconhecida"


# --------------------------------------------------------------------------- #
def load_enem_challenge(dl: Downloader, years: range) -> list[Question]:
    path = _hf(dl, ENEM_CHALLENGE, "data/train-00000-of-00001.parquet", "enem_challenge/train.parquet")
    df = pd.read_parquet(path)
    out = []
    for r in df.itertuples():
        year = int(str(r.exam_year)[:4])
        if year not in years:
            continue
        number = int(r.question_number)
        edition = "segunda_aplicacao" if str(r.exam_id).endswith("_2") else "regular"
        labels = list(r.choices["label"])
        texts = [normalize_ws(t) for t in r.choices["text"]]
        statement = normalize_ws(r.question)
        nullified = bool(r.nullified) if r.nullified is not None else False
        out.append(
            Question(
                id=f"enem{r.exam_id}_q{number:03d}",
                source="enem_challenge",
                exam="ENEM",
                year=year,
                number=number,
                edition=edition,
                statement=statement,
                alternatives=texts,
                answer=None if nullified else str(r.answerKey).strip().upper(),
                nullified=nullified,
                area=area_of(year, number),
                foreign_language=_foreign(year, number, statement),
                meta={"labels": labels, "orig_id": r.id},
            )
        )
    return out


# --------------------------------------------------------------------------- #
_PLACEHOLDER = "[[placeholder]]"


def load_maritaca(dl: Downloader, years: range) -> list[Question]:
    out = []
    for year in years:
        path = _hf(dl, MARITACA, f"{year}.jsonl", f"maritaca_enem/{year}.jsonl")
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for r in rows:
            number = int(re.sub(r"\D", "", r["id"]))
            statement = r["question"]
            descs = list(r.get("description") or [])
            n_ph = statement.count(_PLACEHOLDER)
            has_figure = n_ph > 0 or bool(r.get("figures"))
            described = n_ph > 0 and len(descs) >= n_ph
            for d in descs[:n_ph]:
                statement = statement.replace(_PLACEHOLDER, figure_block(d), 1)
            statement = normalize_ws(statement.replace(_PLACEHOLDER, ""))
            nullified = str(r["label"]).lower().startswith("anulad")
            out.append(
                Question(
                    id=f"enem{year}_q{number:03d}",
                    source="maritaca",
                    exam="ENEM",
                    year=year,
                    number=number,
                    statement=statement,
                    alternatives=[normalize_ws(a) for a in r["alternatives"]],
                    answer=None if nullified else str(r["label"]).strip().upper(),
                    nullified=nullified,
                    area=area_of(year, number),
                    # o conjunto traz só a opção de inglês nas questões 1-5
                    foreign_language="ingles" if is_foreign_language_slot(year, number) else None,
                    has_figure=has_figure,
                    figure_description_source="maritaca" if described else None,
                    meta={"IU": r.get("IU"), "ledor": r.get("ledor"), "n_figures": n_ph},
                )
            )
    return out


# --------------------------------------------------------------------------- #
BLUEX_SUBJECT_AREA = {
    "portuguese": "linguagens",
    "english": "linguagens",
    "history": "humanas",
    "geography": "humanas",
    "philosophy": "humanas",
    "sociology": "humanas",
    "mathematics": "matematica",
    "physics": "natureza",
    "chemistry": "natureza",
    "biology": "natureza",
}

_IMAGE_TAG = re.compile(r"\[IMAGE (\d+)\]")


def bluex_area(subjects: list[str]) -> str | None:
    """Área de uma questão do BLUEX a partir das disciplinas rotuladas.

    Questões que envolvem Natureza ou Matemática recebem essa área (e ficam fora
    do filtro Linguagens/Humanas); misturas só de Linguagens e Humanas ficam em
    Humanas.
    """
    areas = {BLUEX_SUBJECT_AREA.get(s) for s in subjects}
    if not areas or None in areas:
        return None
    for a in ("natureza", "matematica", "humanas"):
        if a in areas:
            return a
    return "linguagens"


def load_bluex(dl: Downloader, years: range, caption: str = "blind") -> list[Question]:
    if caption not in ("blind", "context"):
        raise ValueError("caption deve ser 'blind' ou 'context'")
    path = _hf(dl, BLUEX, "data/questions-00000-of-00001.parquet", "bluex/questions.parquet")
    cols = ["id", "number", "question", "alternatives", "answer", "alternatives_type",
            "has_associated_images", "subject", "blind_captions", "context_captions",
            "TU", "IU", "MR", "ML", "BK", "PRK"]
    df = pd.read_parquet(path, columns=cols)
    out = []
    for r in df.itertuples():
        m = re.match(r"(UNICAMP|USP)_(\d{4})(?:_\d+)?(?:_(day\d))?$", r.id)
        if not m:
            raise ValueError(f"id BLUEX inesperado: {r.id}")
        exam = "FUVEST" if m.group(1) == "USP" else "UNICAMP"
        year = int(m.group(2))
        if year not in years:
            continue
        caps_raw = r.blind_captions if caption == "blind" else r.context_captions
        caps = [] if caps_raw is None else list(caps_raw)
        statement = r.question
        tags = [int(i) for i in _IMAGE_TAG.findall(statement)]
        described = bool(tags) and all(i < len(caps) and caps[i].strip() for i in tags)

        def _sub(mt: re.Match) -> str:
            i = int(mt.group(1))
            return "\n" + figure_block(caps[i]) + "\n" if i < len(caps) and caps[i].strip() else ""

        statement = normalize_ws(_IMAGE_TAG.sub(_sub, statement))
        answer = r.answer
        nullified = answer is None or (isinstance(answer, float) and math.isnan(answer))
        # alternativas do BLUEX trazem as quebras de linha do PDF original
        alternatives = (
            [] if r.alternatives_type != "string"
            else [" ".join(strip_alt_prefix(a).split()) for a in r.alternatives]
        )
        subjects = list(r.subject)
        out.append(
            Question(
                id=f"bluex_{r.id}",
                source="bluex",
                exam=exam,
                year=year,
                number=int(r.number),
                edition=m.group(3) or "regular",
                statement=statement,
                alternatives=alternatives,
                answer=None if nullified else str(answer).strip().upper(),
                nullified=nullified,
                area=bluex_area(subjects),
                subjects=subjects,
                foreign_language="ingles" if "english" in subjects else None,
                has_figure=bool(r.has_associated_images),
                figure_description_source=f"bluex_{caption}" if described else None,
                meta={k: bool(getattr(r, k)) for k in ("TU", "IU", "MR", "ML", "BK", "PRK")},
            )
        )
    return out
