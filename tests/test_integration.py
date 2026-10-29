"""Testes sobre os arquivos reais em data/raw (pulados se o build ainda não rodou)."""

from pathlib import Path

import pymupdf
import pytest

from rl_enem.sources.inep import parse_answer_key, parse_booklet
from rl_enem.sources.vestibular import UNICAMP, parse_answer_key_pairs, parse_exam

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _need(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path} ausente; rode python -m rl_enem.build primeiro")
    return path


def _text(pdf: Path) -> str:
    return "\n".join(p.get_text() for p in pymupdf.open(pdf))


@pytest.mark.parametrize("year,gab", [
    (2018, "GAB_ENEM_2018_DIA_1_LARANJA_LEDOR.pdf"),
    (2019, "gabarito_1_dia_caderno_9_laranja_braile_e_ledor_aplicacao_regular.pdf"),
    (2020, "2020_GB_impresso_D1_CD9.pdf"),
    (2021, "2021_GB_impresso_D1_CD9.pdf"),
])
def test_enem_ledor_booklet(year, gab):
    prova = _need(RAW / "inep" / str(year) / f"{year}_PV_impresso_D1_CD9.pdf")
    key = parse_answer_key(_text(_need(RAW / "inep" / str(year) / gab)))
    qs, errors = parse_booklet(prova, key, year)
    assert errors == []
    assert len(qs) == 95  # 90 + as 5 da outra língua estrangeira
    assert all(not x.problems() for x in qs)
    assert {x.foreign_language for x in qs if x.number <= 5} == {"ingles", "espanhol"}
    text = " ".join(x.statement + " ".join(x.alternatives) for x in qs)
    assert "Redação" not in " ".join(a for x in qs for a in x.alternatives)
    assert "parêntese" not in text
    for junk in ("†", "§", "¶"):  # sinais da fonte mal codificada de 2021
        assert text.count(junk) < 3


def test_enem_2021_font_repair():
    prova = _need(RAW / "inep" / "2021" / "2021_PV_impresso_D1_CD9.pdf")
    key = parse_answer_key(_text(_need(RAW / "inep" / "2021" / "2021_GB_impresso_D1_CD9.pdf")))
    qs, _ = parse_booklet(prova, key, 2021)
    q1 = next(x for x in qs if x.id == "enem2021_q001_es")
    assert "Primavera Árabe" in q1.statement.replace("\n", " ")
    assert "filmación" in q1.statement


def test_unicamp_2027():
    prova = _need(RAW / "unicamp" / "2027" / "F1_2027_Q_Y.pdf")
    key = parse_answer_key_pairs(_text(_need(RAW / "unicamp" / "2027" / "gabarito_2027_QY.pdf")))
    assert len(key) == 72
    qs, errors = parse_exam(prova, key, UNICAMP, 2027, "Q_Y", {})
    by_n = {x.number: x for x in qs}
    assert len(qs) == 56 and len(errors) == 16
    assert by_n[1].answer == "B" and len(by_n[1].alternatives) == 4
    # texto compartilhado pelas questões 28 e 29
    assert "Sonho de um carnaval" in by_n[28].statement and "Sonho de um carnaval" in by_n[29].statement
    assert by_n[29].alternatives[3].endswith("respectivamente).")
