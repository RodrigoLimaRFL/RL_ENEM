"""Leitura da resposta do modelo: raciocínio, letra escolhida e formato."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .prompt import LETTERS

THINK_END = "</think>"

# "Resposta: C", "**Resposta:** (C)", "RESPOSTA: C." — exige os dois-pontos e letra
# maiúscula que não seja início de palavra, para não ler "a resposta a ser dada"
_ANSWER = re.compile(r"(?i:resposta)\s*\**\s*:\s*\**\s*\(?\s*([A-E])\s*\)?(?![A-Za-zÀ-ÿ])")
# formato estrito pedido no prompt: a última linha é só "Resposta: X"
_STRICT = re.compile(r"^Resposta: ([A-E])\.?$")


@dataclass(frozen=True)
class Parsed:
    thinking: str
    content: str
    closed: bool  # o raciocínio terminou (</think>) — falso quando a resposta foi truncada
    letter: str | None
    format_ok: bool


def parse(completion: str, n_alternatives: int, thinking: bool = True) -> Parsed:
    """Separa raciocínio e resposta final e lê a letra escolhida.

    A letra vale a última ocorrência de "Resposta: X" na resposta final (depois
    de ``</think>``); no raciocínio ela não conta. Sem ``</think>`` no modo com
    raciocínio, a resposta foi cortada e não há letra.
    """
    if thinking:
        if THINK_END in completion:
            head, content = completion.rsplit(THINK_END, 1)
            closed = True
        else:
            head, content, closed = completion, "", False
        reasoning = head.replace("<think>", "").strip()
    else:
        reasoning, content, closed = "", completion, True
    content = content.strip()
    valid = LETTERS[:n_alternatives]
    found = [m.group(1).upper() for m in _ANSWER.finditer(content)]
    letter = found[-1] if found and found[-1] in valid else None
    last_line = content.splitlines()[-1].strip() if content else ""
    strict = _STRICT.match(last_line)
    format_ok = bool(closed and strict and strict.group(1) in valid and len(found) == 1)
    return Parsed(reasoning, content, closed, letter, format_ok)
