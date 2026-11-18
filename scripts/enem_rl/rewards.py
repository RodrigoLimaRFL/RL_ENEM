"""Recompensas das quatro variantes da proposta.

* A: 1 se a letra coincide com o gabarito, 0 caso contrário;
* B: A + bônus se a resposta segue o formato pedido;
* C: B − penalidade para respostas longas;
* D: C + bônus se o raciocínio está em português.

Cada parcela é uma função de recompensa separada no GRPOTrainer (somadas com
peso 1), para que a TRL registre a média de cada uma. Os pesos ficam em
``recompensas`` no YAML e devem ser calibrados na validação.

O idioma do raciocínio é detectado com o lingua, restrito a português, inglês
e espanhol, as línguas que o modelo usa nessas provas.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .parsing import parse

VARIANTS = ("A", "B", "C", "D")


@dataclass(frozen=True)
class RewardConfig:
    format_bonus: float  # B: somado quando o formato está correto
    length_weight: float  # C: penalidade máxima, no limite de tokens
    length_start: float  # C: fração do limite de tokens a partir da qual a penalidade começa
    language_bonus: float  # D: somado quando o raciocínio está em português
    max_tokens: int  # limite de tokens da resposta (max_completion_length)
    thinking: bool = True

    @classmethod
    def from_config(cls, cfg: dict, max_tokens: int, thinking: bool = True) -> "RewardConfig":
        r = cfg["recompensas"]
        return cls(r["formato"], r["comprimento"]["peso"], r["comprimento"]["inicio"],
                   r["idioma"], max_tokens, thinking)


@lru_cache(maxsize=1)
def _detector():
    from lingua import Language, LanguageDetectorBuilder

    return LanguageDetectorBuilder.from_languages(
        Language.PORTUGUESE, Language.ENGLISH, Language.SPANISH).build()


def language(text: str) -> str | None:
    """'pt', 'en', 'es' ou None (texto vazio ou indeterminado)."""
    if not text.strip():
        return None
    lang = _detector().detect_language_of(text[-4000:])  # o fim basta e é mais rápido
    return {"PORTUGUESE": "pt", "ENGLISH": "en", "SPANISH": "es"}.get(lang.name) if lang else None


def length_penalty(n_tokens: int, cfg: RewardConfig) -> float:
    start = cfg.length_start * cfg.max_tokens
    if n_tokens <= start:
        return 0.0
    frac = min(1.0, (n_tokens - start) / max(1.0, cfg.max_tokens - start))
    return -cfg.length_weight * frac


def components(completion: str, n_tokens: int, answer: str, n_alternatives: int,
               cfg: RewardConfig) -> dict[str, float]:
    """Todas as parcelas para uma resposta (usado na avaliação e no teste rápido)."""
    p = parse(completion, n_alternatives, cfg.thinking)
    text = p.thinking or p.content
    return {
        "acerto": float(p.letter == answer),
        "formato": cfg.format_bonus if p.format_ok else 0.0,
        "comprimento": length_penalty(n_tokens, cfg),
        "idioma": cfg.language_bonus if language(text) == "pt" else 0.0,
    }


def total(parts: dict[str, float], variant: str) -> float:
    used = {"A": ["acerto"], "B": ["acerto", "formato"], "C": ["acerto", "formato", "comprimento"],
            "D": ["acerto", "formato", "comprimento", "idioma"]}[variant]
    return sum(parts[k] for k in used)


def trl_reward_funcs(variant: str, cfg: RewardConfig) -> list:
    """Funções de recompensa no formato do GRPOTrainer.

    O dataset de treino tem as colunas ``answer`` (letra correta na ordem
    apresentada) e ``n_alternatives``; a TRL as repassa como kwargs. Os prompts
    são texto já formatado, então ``completions`` é uma lista de strings.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variante deve ser uma de {VARIANTS}")

    def acerto(completions, answer, n_alternatives, **kwargs):
        return [float(parse(c, n, cfg.thinking).letter == a)
                for c, a, n in zip(completions, answer, n_alternatives)]

    def formato(completions, n_alternatives, **kwargs):
        return [cfg.format_bonus if parse(c, n, cfg.thinking).format_ok else 0.0
                for c, n in zip(completions, n_alternatives)]

    def comprimento(completion_ids, **kwargs):
        return [length_penalty(len(ids), cfg) for ids in completion_ids]

    def idioma(completions, n_alternatives, **kwargs):
        out = []
        for c, n in zip(completions, n_alternatives):
            p = parse(c, n, cfg.thinking)
            out.append(cfg.language_bonus if language(p.thinking or p.content) == "pt" else 0.0)
        return out

    funcs = [acerto, formato, comprimento, idioma]
    return funcs[: VARIANTS.index(variant) + 1]
