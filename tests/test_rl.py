import json
import random
from pathlib import Path

import pytest

from enem_rl.metrics import bootstrap_ci, majority, mcnemar_exact, paired_bootstrap, pass_at_k
from enem_rl.parsing import parse
from enem_rl.prompt import make_item, user_message
from enem_rl.rewards import RewardConfig, components, length_penalty, total, trl_reward_funcs

Q = {"id": "x", "statement": "Enunciado.", "alternatives": ["um", "dois", "três", "quatro", "cinco"],
     "answer": "C"}
CFG = RewardConfig(format_bonus=0.1, length_weight=0.2, length_start=0.75, language_bonus=0.1, max_tokens=1000)


# Prompt -------------------------------------------------------------------------
def test_shuffle_keeps_the_correct_alternative():
    for seed in range(20):
        it = make_item(Q, random.Random(seed))
        assert it.alternatives[ord(it.answer) - 65] == "três"
        assert sorted(it.alternatives) == sorted(Q["alternatives"])
    assert make_item(Q).alternatives == Q["alternatives"] and make_item(Q).answer == "C"


def test_user_message_lists_lettered_alternatives():
    msg = user_message(make_item(Q))
    assert "Enunciado." in msg and "C) três" in msg and "Resposta: X" in msg


# Leitura da resposta -------------------------------------------------------------
def test_parse_reads_answer_after_thinking_only():
    out = "<think>\nTalvez Resposta: A? Não.\n</think>\n\nA alternativa certa é a C.\nResposta: C"
    p = parse(out, 5)
    assert p.closed and p.letter == "C" and p.format_ok
    assert "Talvez" in p.thinking and "Talvez" not in p.content


def test_parse_truncated_has_no_answer():
    p = parse("<think>\nVou pensar... Resposta: B", 5)
    assert not p.closed and p.letter is None and not p.format_ok


@pytest.mark.parametrize("content,letter,ok", [
    ("Resposta: D", "D", True),
    ("**Resposta:** (D)", "D", False),        # aceita a letra, mas não é o formato pedido
    ("Resposta: D.", "D", True),
    ("Resposta: E", None, False),             # questão de 4 alternativas
    ("A resposta a ser dada é B", None, False),
    ("Resposta: A\nResposta: B", "B", False),  # vale a última; duas respostas não seguem o formato
])
def test_parse_answer_variants(content, letter, ok):
    p = parse(f"<think>x</think>\n{content}", 4)
    assert p.letter == letter and p.format_ok == ok


def test_parse_without_thinking_mode():
    p = parse("Resposta: B", 5, thinking=False)
    assert p.closed and p.letter == "B" and p.format_ok


# Recompensas --------------------------------------------------------------------
def test_length_penalty_is_linear_after_start():
    assert length_penalty(700, CFG) == 0.0
    assert length_penalty(1000, CFG) == pytest.approx(-0.2)
    assert length_penalty(875, CFG) == pytest.approx(-0.1)


def test_variant_totals():
    good = "<think>\nVou analisar cada alternativa com cuidado e comparar os argumentos do texto.\n</think>\n\nResposta: C"
    parts = components(good, 900, "C", 5, CFG)
    assert parts["acerto"] == 1 and parts["formato"] == 0.1 and parts["idioma"] == 0.1
    assert total(parts, "A") == 1
    assert total(parts, "B") == pytest.approx(1.1)
    assert total(parts, "C") == pytest.approx(1.1 + length_penalty(900, CFG))
    assert total(parts, "D") == pytest.approx(total(parts, "C") + 0.1)


def test_trl_reward_funcs_match_components():
    comps = ["<think>\nLet me analyze each option carefully before deciding.\n</think>\n\nResposta: C",
             "<think>\nVou pensar com calma sobre o texto e as alternativas.\n</think>\n\nResposta: B",
             "<think>\nsem fim"]
    funcs = trl_reward_funcs("D", CFG)
    assert [f.__name__ for f in funcs] == ["acerto", "formato", "comprimento", "idioma"]
    kw = dict(prompts=["p"] * 3, completions=comps, completion_ids=[[0] * 10, [0] * 900, [0] * 1000],
              answer=["C", "C", "C"], n_alternatives=[5, 5, 5], trainer_state=None)
    values = [f(**kw) for f in funcs]
    assert values[0] == [1.0, 0.0, 0.0]
    assert values[1] == [0.1, 0.1, 0.0]
    assert values[2][0] == 0.0 and values[2][2] == pytest.approx(-0.2)
    assert values[3] == [0.0, 0.1, 0.1]  # raciocínio truncado, mas em português, também ganha o bônus
    assert len(trl_reward_funcs("A", CFG)) == 1


# Métricas -----------------------------------------------------------------------
def test_pass_at_k_and_majority():
    assert pass_at_k(8, 0, 1) == 0 and pass_at_k(8, 8, 1) == 1
    assert pass_at_k(8, 2, 1) == pytest.approx(0.25)
    assert pass_at_k(8, 1, 8) == 1
    assert majority(["A", "B", "B", None, "A"]) == "A"  # empate: a que apareceu primeiro
    assert majority([None, None]) is None


def test_bootstrap_and_paired_tests():
    mean, lo, hi = bootstrap_ci([0, 1] * 50)
    assert mean == 0.5 and lo < 0.5 < hi
    same = paired_bootstrap([0.5] * 40, [0.5] * 40)
    assert same["diff"] == 0 and same["p"] == 1.0
    better = paired_bootstrap([0.0] * 40, [1.0] * 30 + [0.0] * 10)
    assert better["diff"] == pytest.approx(0.75) and better["p"] < 0.01
    assert mcnemar_exact([True] * 10, [True] * 10)["p"] == 1.0
    mc = mcnemar_exact([False] * 12, [True] * 12)
    assert mc["so_b"] == 12 and mc["p"] < 0.001


# Calibração ---------------------------------------------------------------------
def test_choose_length_picks_smallest_rung_within_target():
    from enem_rl.calibration import choose_length, shorter, truncation_rate

    lengths = [1500] * 90 + [3500] * 8 + [16384] * 2  # 2 respostas cortadas no teto
    assert truncation_rate(lengths, 4096) == pytest.approx(0.02)
    assert choose_length(lengths, 16384, 0.05) == (4096, pytest.approx(0.02), True)
    assert choose_length(lengths, 16384, 0.01) == (16384, pytest.approx(0.02), False)  # nem o teto basta
    assert choose_length(lengths, 16384, 0.01, max_allowed=8192)[0] == 8192
    assert shorter(4096) == 3072 and shorter(1024) is None


def test_memory_candidates_keep_completions_per_step():
    from enem_rl.calibration import COMPLETIONS_PER_STEP, MEMORY_CANDIDATES, candidate_overrides, is_oom

    for util, batch in MEMORY_CANDIDATES:
        o = candidate_overrides(util, batch)
        assert o["per_device_train_batch_size"] * o["gradient_accumulation_steps"] == COMPLETIONS_PER_STEP
    assert [u for u, _ in MEMORY_CANDIDATES] == sorted((u for u, _ in MEMORY_CANDIDATES), reverse=True)
    assert is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
    assert is_oom("ValueError: No available memory for the cache blocks.")
    assert not is_oom("KeyError: 'qwen3'")


def test_calibration_overlay_is_applied_on_load(tmp_path):
    from enem_rl.calibration import calibration_path, write_calibration
    from enem_rl.config import load_config

    base = tmp_path / "rl.yaml"
    base.write_text("grpo:\n  max_completion_length: 4096\n  beta: 0.0\navaliacao:\n  max_tokens: 8192\n",
                    encoding="utf-8")
    assert load_config(base)["grpo"]["max_completion_length"] == 4096
    cal = calibration_path(base)
    assert cal.name == "rl.calibrado.yaml"
    write_calibration(cal, {"grpo": {"max_completion_length": 6144}}, ["GPU: teste"])
    cfg = load_config(base)
    assert cfg["grpo"] == {"max_completion_length": 6144, "beta": 0.0}
    assert cfg["avaliacao"]["max_tokens"] == 8192 and cfg["_calibracao"] == str(cal)
    assert load_config(base, calibrated=False)["grpo"]["max_completion_length"] == 4096
    assert cal.read_text(encoding="utf-8").startswith("# Gerado por scripts/02_teste_rapido.py")


# Relatório ----------------------------------------------------------------------
def _fake_run(path, acc, seed):
    rng = random.Random(seed)
    path.mkdir(parents=True)
    with (path / "amostras.jsonl").open("w", encoding="utf-8") as f:
        for split in ("val", "test_clean"):
            for i in range(30):
                for k in range(4):
                    letter = "A" if rng.random() < acc else rng.choice(["B", "C", None])
                    f.write(json.dumps({
                        "run": path.name, "split": split, "id": f"{split}_{i}", "exam": "ENEM", "year": 2020,
                        "area": ["linguagens", "humanas"][i % 2], "subjects": ["historia"] if i % 2 else [],
                        "has_figure": i % 3 == 0, "foreign_language": None, "figure_description_source": None,
                        "n_alternatives": 5, "order": [0, 1, 2, 3, 4], "answer": "A", "sample": k,
                        "prompt_tokens": 300, "n_tokens": rng.randint(200, 1000), "finish_reason": "stop",
                        "truncated": False, "closed": True, "letter": letter, "correct": letter == "A",
                        "format_ok": True, "lang": rng.choice(["pt", "en"]), "completion": "..."}) + "\n")
    (path / "config.json").write_text(json.dumps({"nome": path.name, "modelo": "m", "amostras": 4,
                                                  "max_tokens": 1000}), encoding="utf-8")


def test_report_and_comparison(tmp_path):
    pytest.importorskip("matplotlib")
    from enem_rl.report import compare, write_report

    _fake_run(tmp_path / "base", 0.4, 1)
    _fake_run(tmp_path / "treinado", 0.8, 2)
    tables = write_report(tmp_path / "base")
    write_report(tmp_path / "treinado")
    assert set(tables["resumo"]["split"]) == {"val", "test_clean"}
    assert (tables["curvas_k"].groupby("split")["pass_at_k"].diff().dropna() >= -1e-9).all()
    for png in ("acuracia_por_particao", "curvas_k", "tamanho_respostas", "acuracia_por_area", "idioma_raciocinio"):
        assert (tmp_path / "base" / "graficos" / f"{png}.png").exists()
    assert (tmp_path / "base" / "tabelas.md").read_text(encoding="utf-8").startswith("# Avaliação: base")
    res = compare(tmp_path / "base", tmp_path / "treinado", tmp_path / "cmp")
    assert (res["diferenca"] > 0).all() and (tmp_path / "cmp" / "comparacao.png").exists()


# Contexto do vLLM, posto da LoRA e registro das versões ----------------------------
class _FakeTokenizer:
    """Um token por caractere; o chat template só envolve a mensagem."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        return f"<user>{messages[0]['content']}</user><assistant>"

    def __call__(self, text):
        if isinstance(text, list):
            return {"input_ids": [list(t) for t in text]}
        return {"input_ids": list(text)}


def test_model_len_covers_longest_prompt():
    from enem_rl.generation import MODEL_LEN_MARGIN, longest_prompt, model_len

    tok = _FakeTokenizer()
    long_q = {**Q, "id": "y", "statement": "x" * 500}
    n = longest_prompt(tok, [Q, long_q])
    assert n > 500 and n == len(tok.apply_chat_template([{"content": user_message(make_item(long_q))}]))
    assert model_len(n, 4096) == n + 4096 + MODEL_LEN_MARGIN


def test_vllm_lora_rank_rounds_up_to_allowed_value():
    from enem_rl.generation import vllm_lora_rank

    assert [vllm_lora_rank(r) for r in (1, 4, 8, 16, 24, 32)] == [1, 8, 8, 16, 32, 32]
    with pytest.raises(ValueError):
        vllm_lora_rank(1024)


def test_commits_for_local_sources(tmp_path):
    from enem_rl.data import dataset_commit, model_commit

    assert dataset_commit(str(tmp_path), None) is None  # pasta local: não há commit
    assert model_commit(tmp_path, "abc") == "abc"
    (tmp_path / "REVISAO").write_text("40c0698\n", encoding="utf-8")
    assert model_commit(tmp_path, None) == "40c0698"


def test_per_question_handles_all_missing_foreign_language(tmp_path):
    from enem_rl.report import per_question

    rows = [{"split": "val", "id": f"q{i}", "exam": "ENEM", "year": 2020, "area": "humanas", "subjects": None,
             "has_figure": False, "foreign_language": None, "answer": "A", "sample": 0, "letter": "A",
             "correct": True, "n_tokens": 10, "truncated": False, "format_ok": True, "lang": "pt"} for i in range(3)]
    path = tmp_path / "a.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    import pandas as pd

    pq = per_question(pd.read_json(path, lines=True))
    assert list(pq["foreign_language"]) == ["-"] * 3 and list(pq["subjects"]) == [""] * 3


def test_paths_are_relative_to_scripts_folder(monkeypatch, tmp_path):
    from enem_rl import config

    for k in config.DEFAULTS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TREINOS_DIR", str(tmp_path / "t"))
    s = config.load_settings(env_file=tmp_path / "nao_existe.env")
    assert config.BASE.name == "scripts" and (config.BASE / "enem_rl").is_dir()
    assert s.config_path == config.BASE / "configs" / "rl.yaml" and s.config_path.exists()
    assert s.results_dir == config.BASE / "resultados" and s.runs_dir == tmp_path / "t"
    assert s.dataset == "RodrigoLimaRFL/rl-enem"  # não há pasta local com esse nome: é o id no Hub
    v = config.code_version()
    assert len(v["hash_codigo"]) == 12


# Seleção por dificuldade e auditoria do gabarito -----------------------------------
def _sample_rows(qid, answer_orig, letters_orig, order):
    """Linhas no formato de generate(): letras recebidas na ordem original, gravadas na mostrada."""
    from enem_rl.prompt import LETTERS

    shown_answer = LETTERS[order.index(LETTERS.index(answer_orig))]
    rows = []
    for k, lo in enumerate(letters_orig):
        shown = None if lo is None else LETTERS[order.index(LETTERS.index(lo))]
        rows.append({"split": "train", "id": qid, "exam": "ENEM", "year": 2019, "area": "humanas",
                     "has_figure": False, "order": order, "answer": shown_answer, "sample": k,
                     "letter": shown, "correct": shown == shown_answer, "truncated": lo is None,
                     "n_tokens": 100, "completion": f"<think>x</think>\nResposta: {shown}"})
    return rows


def test_difficulty_selection_and_audit():
    import pandas as pd

    from enem_rl.selection import audit_candidates, difficulty, group_stats, select

    order = [2, 0, 4, 1, 3]
    df = pd.DataFrame(
        _sample_rows("facil", "C", ["C"] * 8, order)
        + _sample_rows("medio", "B", ["B"] * 3 + ["D"] * 5, order)
        + _sample_rows("gabarito", "A", ["E"] * 7 + [None], order)     # sempre a mesma outra letra
        + _sample_rows("dificil", "A", ["B", "C", "D", "E"] * 2, [0, 1, 2, 3, 4]))
    t = difficulty(df).set_index("id")
    assert t.loc["facil", "p"] == 1 and t.loc["facil", "gabarito"] == "C"
    assert t.loc["medio", "acertos"] == 3 and t.loc["medio", "letra_modal"] == "D"
    assert t.loc["gabarito", "letra_modal"] == "E" and t.loc["gabarito", "fracao_modal"] == 7 / 8
    assert t.loc["gabarito", "sem_letra"] == 1 / 8
    assert list(select(t.reset_index())["id"]) == ["medio"]
    assert select(t.reset_index(), maximo=0.25).empty
    assert list(audit_candidates(t.reset_index())["id"]) == ["gabarito"]
    g = group_stats(t.reset_index(), ["split"]).iloc[0]
    assert g["todas_certas"] == 0.25 and g["todas_erradas"] == 0.5 and g["com_sinal"] == 0.25


def test_read_ids_formats(tmp_path):
    from enem_rl.selection import read_ids

    (tmp_path / "s.json").write_text(json.dumps({"ids": ["a", "b"]}), encoding="utf-8")
    (tmp_path / "e.txt").write_text("# comentário\na\n\nc\n", encoding="utf-8")
    (tmp_path / "auditoria.csv").write_text("id,decisao\na,gabarito_errado\nb,ok\nc,\nd,anulada\n",
                                            encoding="utf-8")
    assert read_ids(tmp_path / "s.json") == {"a", "b"}
    assert read_ids(tmp_path / "e.txt") == {"a", "c"}
    assert read_ids(tmp_path / "auditoria.csv") == {"a", "d"}


def test_choose_questions_applies_selection_and_exclusion(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("treinar", Path(__file__).parents[1] / "scripts" / "04_treinar.py")
    treinar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(treinar)
    qs = [{"id": i} for i in "abcd"]
    (tmp_path / "s.json").write_text(json.dumps({"ids": ["a", "b", "c"]}), encoding="utf-8")
    (tmp_path / "x.txt").write_text("b\n", encoding="utf-8")
    out = treinar.choose_questions(qs, {"selecao": str(tmp_path / "s.json"), "excluir": str(tmp_path / "x.txt")})
    assert [q["id"] for q in out] == ["a", "c"]
    assert treinar.choose_questions(qs, {"selecao": None, "excluir": None}) == qs
    (tmp_path / "z.json").write_text(json.dumps({"ids": ["zz"]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        treinar.choose_questions(qs, {"selecao": str(tmp_path / "z.json")})


def test_choose_temperature():
    import pandas as pd

    from enem_rl.selection import choose_temperature

    stats = pd.DataFrame({
        "temperatura": [0.6, 0.8, 1.0, 1.2],
        "acuracia": [0.87, 0.86, 0.84, 0.80],   # 1.2 cai 7 pontos: fora
        "truncadas": [0.00, 0.01, 0.015, 0.03],
        "com_sinal": [0.20, 0.25, 0.30, 0.40],
    })
    c = choose_temperature(stats)
    assert c["temperatura"] == 1.0 and c["aceitas"] == [0.6, 0.8, 1.0]
    assert choose_temperature(stats, truncadas_max=0.012)["temperatura"] == 0.8
    # empate em com_sinal: a menor temperatura
    tie = stats.assign(com_sinal=[0.3, 0.3, 0.3, 0.3])
    assert choose_temperature(tie)["temperatura"] == 0.6


def test_read_temperature(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("selecionar", Path(__file__).parents[1] / "scripts" / "05_selecionar.py")
    sel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sel)
    cfg = {"grpo": {"temperature": 0.6}}
    (tmp_path / "escolha.json").write_text(json.dumps({"temperatura": 1.0}), encoding="utf-8")
    assert sel.read_temperature(None, cfg) == 0.6
    assert sel.read_temperature("0.8", cfg) == 0.8
    assert sel.read_temperature(str(tmp_path / "escolha.json"), cfg) == 1.0
