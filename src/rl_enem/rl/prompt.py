"""Prompt das questões e embaralhamento das alternativas."""

from __future__ import annotations

import random
from dataclasses import dataclass

LETTERS = "ABCDE"

INSTRUCTION = (
    "Responda à questão de múltipla escolha a seguir. Ao final, escreva uma última "
    "linha exatamente no formato \"Resposta: X\", em que X é a letra da alternativa correta."
)


@dataclass(frozen=True)
class Item:
    """Questão pronta para o modelo: alternativas na ordem apresentada."""

    id: str
    statement: str
    alternatives: list[str]
    answer: str  # letra correta na ordem apresentada
    order: list[int]  # order[i] = índice original da alternativa mostrada na posição i


def make_item(q: dict, rng: random.Random | None = None) -> Item:
    """Sem ``rng``, mantém a ordem original; com ``rng``, embaralha as alternativas."""
    n = len(q["alternatives"])
    order = list(range(n))
    if rng is not None:
        rng.shuffle(order)
    original = LETTERS.index(q["answer"])
    return Item(
        id=q["id"],
        statement=q["statement"],
        alternatives=[q["alternatives"][i] for i in order],
        answer=LETTERS[order.index(original)],
        order=order,
    )


def user_message(item: Item) -> str:
    alts = "\n".join(f"{LETTERS[i]}) {a}" for i, a in enumerate(item.alternatives))
    return f"{INSTRUCTION}\n\n{item.statement}\n\n{alts}"


def render(tokenizer, item: Item, thinking: bool = True) -> str:
    """Prompt em texto pelo chat template do modelo (com ``enable_thinking`` do Qwen3).

    O treino e a avaliação usam este mesmo texto; por isso o treino recebe o
    prompt já formatado, e não a conversa.
    """
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(item)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
