"""Utilidades de texto compartilhadas pelas fontes."""

from __future__ import annotations

import re
import unicodedata

# Só prefixos com parêntese: "A " sem parêntese pode ser o artigo da alternativa.
_ALT_PREFIX = re.compile(r"^\s*\(?([A-Ea-e])\)\s*")

_EN = {"the", "and", "of", "to", "is", "that", "it", "you", "with", "for", "are", "this", "was", "be", "have"}
# Só palavras que não existem (ou são raras) em português.
_ES = {"el", "los", "las", "del", "y", "muy", "pero", "hay", "ella", "usted", "sus", "yo", "con", "una", "es"}


def normalize_ws(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_alt_prefix(text: str) -> str:
    """Remove prefixos como ``a)`` ou ``(B)`` do início de uma alternativa."""
    return normalize_ws(_ALT_PREFIX.sub("", text, count=1))


def guess_foreign_language(text: str) -> str | None:
    """Heurística para questões de língua estrangeira: 'ingles', 'espanhol' ou None."""
    words = re.findall(r"[a-záéíóúñ]+", text.lower())
    en = sum(w in _EN for w in words)
    es = sum(w in _ES for w in words) + 3 * sum(c in text for c in "ñ¿¡")
    if max(en, es) < 5:
        return None
    return "ingles" if en > es else "espanhol"


def figure_block(description: str) -> str:
    """Formata a descrição textual de uma figura para inserção no enunciado."""
    description = normalize_ws(description)
    if re.match(r"(?i)^descri[cç][aã]o\b", description):
        return description
    return f"Descrição da imagem: {description}"


def fingerprint(text: str) -> str:
    """Forma normalizada para comparação aproximada (dedup/contaminação)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"descri[cç][aã]o d[aoe]s? [^:]{0,40}:", " ", text)
    return re.sub(r"[^a-z0-9]+", " ", text).strip()
