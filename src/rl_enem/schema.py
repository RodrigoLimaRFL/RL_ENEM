"""Esquema unificado das questões e validação."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

LETTERS = "ABCDE"

AREAS = ("linguagens", "humanas", "natureza", "matematica")


@dataclass
class Question:
    id: str
    source: str  # enem_challenge | inep | maritaca | bluex | unicamp | fuvest
    exam: str  # ENEM | UNICAMP | FUVEST
    year: int
    number: int
    statement: str
    alternatives: list[str]
    answer: str | None  # letra do gabarito oficial; None se anulada
    area: str | None = None  # uma de AREAS; None = ainda não rotulada
    subjects: list[str] = field(default_factory=list)
    edition: str = "regular"
    foreign_language: str | None = None  # "ingles" | "espanhol"
    nullified: bool = False
    has_figure: bool = False
    figure_description_source: str | None = None  # ledor | maritaca | bluex_blind | bluex_context
    split: str | None = None
    # Rótulos da Seção "Preparo e rotulagem" (preenchidos em etapa posterior).
    topic: str | None = None
    topic_secondary: str | None = None
    cognitive_demand: str | None = None  # interpretacao | conhecimento_externo
    meta: dict = field(default_factory=dict)

    def problems(self) -> list[str]:
        """Lista de motivos pelos quais a questão não é utilizável (vazia = ok)."""
        out = []
        if not self.statement.strip():
            out.append("enunciado vazio")
        n = len(self.alternatives)
        if n not in (4, 5):
            out.append(f"{n} alternativas")
        if any(not a.strip() for a in self.alternatives):
            out.append("alternativa vazia")
        if not self.nullified:
            if self.answer is None:
                out.append("sem gabarito")
            elif self.answer not in LETTERS[:n]:
                out.append(f"gabarito {self.answer!r} fora das alternativas")
        if self.area is not None and self.area not in AREAS:
            out.append(f"área desconhecida {self.area!r}")
        return out

    def to_dict(self) -> dict:
        return asdict(self)


def write_jsonl(questions: Iterable[Question], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for q in questions:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f if line.strip()]
