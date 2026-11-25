"""Dificuldade das questões e escolha das que dão sinal ao GRPO.

No GRPO, um grupo de respostas a uma questão só ensina algo quando tem acertos
e erros: se todas acertam (ou todas erram), a vantagem é zero para todas. Com o
modelo-base acertando ~87% do treino, 79% dos grupos do primeiro treino não
deram gradiente. Por isso o treino usa só as questões em que o modelo acerta às
vezes (0 < p < 1), medidas com K amostras na temperatura do treino.

As mesmas amostras apontam possíveis erros de gabarito: questões em que o
modelo nunca acerta e quase todas as amostras escolhem a mesma outra letra.

As linhas de entrada são as de :func:`enem_rl.generation.generate` (uma por
questão × amostra). As letras são convertidas para a ordem original da prova,
para que amostras com as alternativas embaralhadas sejam comparáveis.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from .prompt import LETTERS


def original_letter(letter: str | None, order: list[int]) -> str | None:
    """Letra na ordem original da prova da alternativa mostrada na posição ``letter``."""
    if letter is None or not isinstance(letter, str):
        return None
    return LETTERS[order[LETTERS.index(letter)]]


def difficulty(df: pd.DataFrame, by: tuple[str, ...] = ("split", "id")) -> pd.DataFrame:
    """Uma linha por questão: acertos, fração de acerto e a letra mais escolhida.

    ``gabarito`` e ``letra_modal`` ficam na ordem original da prova;
    ``fracao_modal`` é a fração das K amostras que escolheu a letra modal
    (respostas sem letra contam no total, mas não como letra).
    """
    rows = []
    for key, g in df.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        first = g.iloc[0]
        letters = [original_letter(r.letter, list(r.order)) for r in g.itertuples()]
        counts = Counter(x for x in letters if x)
        modal, n_modal = counts.most_common(1)[0] if counts else (None, 0)
        n, c = len(g), int(g["correct"].sum())
        rows.append({
            **dict(zip(by, key)),
            "exam": first["exam"], "year": first["year"], "area": first["area"],
            "has_figure": bool(first["has_figure"]),
            "n": n, "acertos": c, "p": c / n,
            "gabarito": original_letter(first["answer"], list(first["order"])),
            "letra_modal": modal, "fracao_modal": n_modal / n,
            "sem_letra": sum(x is None for x in letters) / n,
            "truncadas": float(g["truncated"].mean()),
            "tokens_medios": float(g["n_tokens"].mean()),
        })
    return pd.DataFrame(rows)


def select(table: pd.DataFrame, maximo: float = 1.0) -> pd.DataFrame:
    """Questões que dão sinal: pelo menos um acerto e um erro, e ``p <= maximo``."""
    keep = (table["acertos"] > 0) & (table["acertos"] < table["n"]) & (table["p"] <= maximo)
    return table[keep]


def audit_candidates(table: pd.DataFrame, min_share: float = 0.75) -> pd.DataFrame:
    """Possíveis erros de gabarito: nenhum acerto e a mesma outra letra em ``min_share`` das amostras.

    Oito amostras independentes concordando por acaso numa letra errada é muito
    improvável; a concordância indica gabarito errado ou uma alternativa-armadilha
    forte. Os dois casos precisam de revisão humana (gabarito oficial, anulações).
    """
    cand = table[(table["acertos"] == 0) & (table["fracao_modal"] >= min_share)]
    return cand.sort_values(["fracao_modal", "id"], ascending=[False, True])


def group_stats(table: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Por grupo (por exemplo, temperatura): acurácia e fração de grupos com sinal."""
    rows = []
    for key, g in table.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({
            **dict(zip(by, key)),
            "questoes": len(g),
            "acuracia": g["p"].mean(),
            "todas_certas": (g["acertos"] == g["n"]).mean(),
            "todas_erradas": (g["acertos"] == 0).mean(),
            "com_sinal": ((g["acertos"] > 0) & (g["acertos"] < g["n"])).mean(),
            "sem_letra": g["sem_letra"].mean(),
            "truncadas": g["truncadas"].mean(),
            "tokens_medios": g["tokens_medios"].mean(),
        })
    return pd.DataFrame(rows)


def choose_temperature(stats: pd.DataFrame, queda_max: float = 0.05, truncadas_max: float = 0.02) -> dict:
    """Temperatura do treino a partir da tabela de ``group_stats(..., ["temperatura"])``.

    A referência é a menor temperatura medida. São aceitas as temperaturas em que
    a acurácia cai no máximo ``queda_max`` e as respostas truncadas sobem no máximo
    ``truncadas_max`` em relação a ela; entre essas, fica a de maior ``com_sinal``
    (no empate, a menor temperatura).
    """
    stats = stats.sort_values("temperatura")
    ref = stats.iloc[0]
    ok = stats[(stats["acuracia"] >= ref["acuracia"] - queda_max)
               & (stats["truncadas"] <= ref["truncadas"] + truncadas_max)]
    best = ok.sort_values(["com_sinal", "temperatura"], ascending=[False, True]).iloc[0]
    return {
        "temperatura": float(best["temperatura"]),
        "com_sinal": float(best["com_sinal"]), "acuracia": float(best["acuracia"]),
        "truncadas": float(best["truncadas"]),
        "criterio": (f"maior com_sinal com acurácia >= {ref['acuracia']:.3f} - {queda_max} e truncadas <= "
                     f"{ref['truncadas']:.3f} + {truncadas_max} (referência: T={ref['temperatura']})"),
        "aceitas": [float(t) for t in ok["temperatura"]],
    }


# decisões da auditoria que tiram a questão do treino ("ok" mantém)
EXCLUDE_DECISIONS = ("gabarito_errado", "anulada", "ambigua")


def read_ids(path) -> set[str]:
    """Ids de questões de um ``selecao.json`` (chave ``ids``) ou de um CSV/texto com coluna ``id``.

    Num ``auditoria.csv`` (com coluna ``decisao``), só as marcadas em ``EXCLUDE_DECISIONS``.
    """
    import json
    from pathlib import Path

    path = Path(path)
    if path.suffix == ".json":
        return set(json.loads(path.read_text(encoding="utf-8"))["ids"])
    if path.suffix == ".csv":
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "decisao" in table:  # auditoria.csv: só as questões marcadas como problema
            table = table[table["decisao"].str.strip().isin(EXCLUDE_DECISIONS)]
        return set(table["id"])
    lines = path.read_text(encoding="utf-8").splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")}
