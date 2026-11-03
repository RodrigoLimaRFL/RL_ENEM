from rl_enem.build import ci_halfwidth, decontaminate, exclusion_reason
from rl_enem.enem import area_of, is_foreign_language_slot
from rl_enem.pdf_text import Line, _glyph_name_to_char, join_lines
from rl_enem.schema import Question
from rl_enem.sources.huggingface import bluex_area
from rl_enem.sources.inep import _Block, block_to_parts, parse_answer_key, unspeak
from rl_enem.sources.vestibular import UNICAMP, _parts, parse_answer_key_pairs, split_questions
from rl_enem.text import fingerprint, guess_foreign_language, strip_alt_prefix

CFG = {"areas": ["linguagens", "humanas"], "include_foreign_language": True,
       "drop_figures_without_description": True}


def q(**kw) -> Question:
    base = dict(id="x", source="t", exam="ENEM", year=2020, number=1, statement="Enunciado",
                alternatives=list("abcde"), answer="A", area="linguagens")
    base.update(kw)
    return Question(**base)


def ln(text, y, x0=30.0, x1=280.0, page=0, col=0, fonts=("ArialMT",)):
    return Line(text, page, col, x0, y, x1, y + 10, fonts)


# ENEM -------------------------------------------------------------------------
def test_enem_area_order_changes_by_edition():
    assert area_of(2009, 1) == "natureza" and area_of(2009, 46) == "humanas"
    assert area_of(2012, 1) == "humanas" and area_of(2012, 46) == "natureza"
    assert area_of(2016, 91) == "linguagens" and area_of(2016, 136) == "matematica"
    assert area_of(2017, 1) == "linguagens" and area_of(2017, 46) == "humanas"
    assert area_of(2024, 91) == "natureza"


def test_foreign_language_slots():
    assert not is_foreign_language_slot(2009, 91)  # sem língua estrangeira em 2009
    assert is_foreign_language_slot(2012, 95) and not is_foreign_language_slot(2012, 96)
    assert is_foreign_language_slot(2020, 1) and not is_foreign_language_slot(2020, 6)


# Texto ------------------------------------------------------------------------
def test_strip_alt_prefix_keeps_article():
    assert strip_alt_prefix("a) texto") == "texto"
    assert strip_alt_prefix("(B) texto") == "texto"
    assert strip_alt_prefix("A imagem integra") == "A imagem integra"


def test_guess_foreign_language():
    assert guess_foreign_language("The cat is on the table and it is happy with you") == "ingles"
    assert guess_foreign_language("El perro y los gatos están en la casa con una niña muy feliz") == "espanhol"
    assert guess_foreign_language("Gerente – Boa tarde. Em que eu posso ajudá-lo?") is None


def test_fingerprint_ignores_accents_and_figure_labels():
    assert fingerprint("Descrição da imagem: Ação!") == fingerprint("acao")


# PDF --------------------------------------------------------------------------
def test_glyph_names_use_mac_order_with_arial_shift():
    assert _glyph_name_to_char("g68", "ArialMT") == "a"
    assert _glyph_name_to_char("g163", "ArialMT") == "¡"  # antes do deslocamento
    assert _glyph_name_to_char("g174", "ArialMT") == "Õ"  # "QUESTÕES"
    assert _glyph_name_to_char("g191", "ArialMT") == "ﬁ"
    assert _glyph_name_to_char("g200", "ArialMT") == "Á"  # "Árabe"
    assert _glyph_name_to_char("Atilde") == "Ã"


def test_join_lines_wraps_and_keeps_verses():
    lines = [ln("um parágrafo que vai até a mar", 0, x1=280), ln("gem direita.", 12, x1=100),
             ln("Verso curto", 24, x1=90), ln("outro verso", 36, x1=95)]
    assert join_lines(lines) == "um parágrafo que vai até a mar gem direita.\nVerso curto\nouter verso".replace("outer", "outro")
    hyph = [ln("Anti­", 0, x1=280), ln("guidade", 12, x1=60)]
    assert join_lines(hyph) == "Antiguidade"


# INEP -------------------------------------------------------------------------
def test_parse_answer_key_with_two_languages():
    text = "QUESTÃO\nGABARITO\n46\nB\n47\nC\nINGLÊS\nESPANHOL\n1\nA\nE\n2\nB\nD\n6\nC"
    key = parse_answer_key(text)
    assert key[46] == ["B"] and key[1] == ["A", "E"] and key[6] == ["C"]


def test_block_to_parts_uses_last_alternative_markers():
    alt = ("BundesbahnPiStd-1", "ArialMT")
    lines = [ln("A imagem mostra algo.", 0, x1=120), ln("Pergunta?", 12, x1=100)]
    lines += [ln(f"{c}\t alternativa {c}", 24 + 12 * i, x1=150, fonts=alt) for i, c in enumerate("ABCDE")]
    statement, alts = block_to_parts(_Block(1, None, lines))
    assert statement.startswith("A imagem mostra algo.")
    assert alts == [f"alternativa {c}" for c in "ABCDE"]


def test_unspeak_restores_parentheses():
    assert unspeak("Império abre parêntese século II fecha parêntese.") == "Império (século II)."


# Vestibulares -----------------------------------------------------------------
def test_answer_key_pairs():
    assert parse_answer_key_pairs("01\nB\n19\nD\n02\nANULADA") == {1: "B", 19: "D", 2: None}


def test_shared_preamble_and_trailing_text():
    L = [ln("QUESTÃO 1", 0, x1=80), ln("Enunciado 1", 12, x1=90)]
    L += [ln(f"{c}) alt {c}", 24 + 12 * i, x1=90) for i, c in enumerate("abcd")]
    L += [ln("continuação de d", 72, x0=44, x1=120)]  # recuada: ainda é a alternativa d
    L += [ln("Texto para as questões 2 e 3.", 100, x1=150), ln("Texto-base.", 112, x1=80)]
    L += [ln("QUESTÃO 2", 130, x1=80), ln("Enunciado 2", 142, x1=90)]
    L += [ln(f"{c}) b{c}", 154 + 12 * i, x1=90) for i, c in enumerate("abcd")]
    qs = split_questions(L, UNICAMP)
    assert [x.number for x in qs] == [1, 2]
    statement, alts = _parts(qs[0], UNICAMP)
    assert alts[-1] == "alt d continuação de d" or alts[-1] == "alt d\ncontinuação de d"
    assert [x.text for x in qs[1].preamble] == ["Texto para as questões 2 e 3.", "Texto-base."]


def test_end_marker_and_shared_text_before_first_question():
    from rl_enem.sources.vestibular import FUVEST

    L = [ln("Instruções da capa", 0, x1=200)]
    L += [ln("Texto para as questões de 01 a 02", 20, x1=150), ln("Texto-base.", 32, x1=80)]
    L += [ln("{01}", 50, x1=60), ln("Enunciado 1", 62, x1=90)]
    L += [ln(f"({c}) alt {c}", 74 + 12 * i, x1=90) for i, c in enumerate("ABCDE")]
    L += [ln("Fonte da canção", 134, x0=176, x1=240)]  # sem recuo de continuação: ainda é (E)
    L += [ln("#####", 146, x1=60), ln("Texto solto entre questões.", 160, x1=150)]
    L += [ln("{02}", 180, x1=60), ln("Enunciado 2", 192, x1=90)]
    L += [ln(f"({c})", 204 + 12 * i, x1=50) for i, c in enumerate("ABCDE")]
    qs = split_questions(L, FUVEST)
    assert [x.number for x in qs] == [1, 2]
    assert [x.text for x in qs[0].preamble] == ["Texto para as questões de 01 a 02", "Texto-base."]
    assert _parts(qs[0], FUVEST)[1][-1] == "alt E\nFonte da canção"
    assert [x.text for x in qs[1].preamble] == ["Texto solto entre questões."]
    assert _parts(qs[1], FUVEST)[1] == [""] * 5  # alternativas só com imagem


# Build ------------------------------------------------------------------------
def test_exclusion_reasons():
    assert exclusion_reason(q(), CFG) is None
    assert exclusion_reason(q(area="natureza"), CFG).startswith("fora do filtro")
    assert exclusion_reason(q(area=None), CFG) == "área não rotulada"
    assert exclusion_reason(q(nullified=True, answer=None), CFG) == "anulada"
    assert exclusion_reason(q(alternatives=["a", "b", "c"]), CFG).startswith("inválida")
    assert exclusion_reason(q(has_figure=True), CFG) == "figura sem descrição"
    assert exclusion_reason(q(has_figure=True, figure_description_source="ledor"), CFG) is None


def test_decontaminate_removes_near_duplicates():
    held = [q(id="t1", statement="O texto fala da formação do Estado brasileiro no século XIX.")]
    train = [q(id="a", statement="O texto fala da formação do Estado brasileiro no século XIX!"),
             q(id="b", statement="Questão completamente diferente sobre poesia modernista.")]
    kept, removed = decontaminate(train, held, 90)
    assert [x.id for x in kept] == ["b"] and removed[0]["id"] == "a"


def test_bluex_area_rules():
    assert bluex_area(["history", "portuguese"]) == "humanas"
    assert bluex_area(["english"]) == "linguagens"
    assert bluex_area(["geography", "biology"]) == "natureza"


def test_ci_halfwidth():
    assert round(100 * ci_halfwidth(80), 1) == 11.0


# Figuras -----------------------------------------------------------------------
def test_apply_annotation_anchors_and_removal():
    import pytest

    from rl_enem.figures import FigureAnnotation, apply_annotation

    stmt = "Intro.\nTexto 1\n0,0\n1860 1880 rótulos\nFonte.\n“Citação” fim."
    ann = FigureAnnotation(
        id="x", source="descricao_llm", reviewed=False,
        remove=["0,0 1860 1880 rótulos"],
        figures=[{"apos": "Texto 1", "descricao": "Gráfico X."},
                 {"antes": "“Citação”", "descricao": "Descrição da imagem: foto."},
                 {"descricao": "Capa."}],
    )
    out = apply_annotation(stmt, ann)
    assert out.splitlines()[0] == "Descrição da imagem: Capa."
    assert "Texto 1\nDescrição da imagem: Gráfico X." in out
    assert "rótulos" not in out
    assert out.index("foto.") < out.index("“Citação”")
    with pytest.raises(ValueError):
        apply_annotation(stmt, FigureAnnotation("x", "m", False, [{"apos": "inexistente", "descricao": "d"}]))


def test_dump_entries_round_trips_and_keeps_header():
    import yaml

    from rl_enem.figures import clean_entry, dump_entries

    entries = [
        {"id": "x_q2", "fonte": "descricao_llm", "revisado": "sim", "observacao": "valor # incerto: 3",
         "remover": ["curto", "longo " * 30],
         "figuras": [{"apos": "Texto 1: “aspas”", "descricao": "Descrição do gráfico: " + "palavra " * 40},
                     {"descricao": "Descrição da tabela:\nA; 1\nB; 2"}]},
        {"id": "x_q1", "revisado": "nao", "figuras": [{"antes": "- hífen", "descricao": "Foto."}]},
    ]
    text = dump_entries(entries, "# cabeçalho")
    assert text.startswith("# cabeçalho\n\n- id: x_q2")
    assert "descricao: |-" in text and max(map(len, text.splitlines())) < 200
    assert yaml.safe_load(text) == [clean_entry(e) for e in entries]


def test_merge_overlapping_crops():
    import pymupdf

    from rl_enem.sources.vestibular import _merge_overlapping

    R = pymupdf.Rect
    found = [(0, R(0, 0, 10, 10)), (0, R(50, 50, 60, 60)), (0, R(5, 5, 55, 55)), (1, R(0, 0, 10, 10))]
    out = _merge_overlapping(found)
    assert [(p, tuple(r)) for p, r in out] == [(0, (0, 0, 60, 60)), (1, (0, 0, 10, 10))]


def test_review_store_validates_before_saving(tmp_path):
    import json

    import pytest

    from rl_enem.figures import load_entries
    from rl_enem.review import Store

    fig = tmp_path / "data" / "interim" / "figures" / "teste_2027"
    fig.mkdir(parents=True)
    (fig / "questoes.json").write_text(json.dumps({"pdf": "x.pdf", "page_sizes": {"0": [1, 1]}, "questions": [
        {"id": "teste2027_q001", "number": 1, "statement": "Texto 1\nPergunta?", "alternatives": ["a", "b"],
         "answer": "A", "images": [{"file": "teste2027_q001_0.png", "page": 0, "rect": [0, 0, 1, 1]}]}]}))
    store = Store(tmp_path)
    good = {"id": "teste2027_q001", "fonte": "descricao_llm", "revisado": "sim",
            "figuras": [{"apos": "Texto 1", "descricao": "Foto."}]}
    with pytest.raises(ValueError):
        store.save("teste_2027", {**good, "figuras": [{"apos": "nada", "descricao": "Foto."}]}, good["id"])
    assert not store.yaml_path("teste_2027").exists()
    store.save("teste_2027", good, good["id"])
    assert load_entries(store.yaml_path("teste_2027"))[0]["revisado"] == "sim"
    assert store.preview("teste_2027", good) == "Texto 1\nDescrição da imagem: Foto.\n\nPergunta?"
    assert store.exams()[0] == {"key": "teste_2027", "total": 1, "annotated": 1, "reviewed": 1}
    store.save("teste_2027", None, good["id"])
    assert load_entries(store.yaml_path("teste_2027")) == []
