"""Conhecimento sobre a estrutura das provas do ENEM.

A área de cada questão é determinada pelo número da questão no caderno. A ordem
das áreas mudou ao longo das edições (verificado no ENEM Challenge pela
frequência de termos típicos de cada área nos intervalos de questões):

* 2009:       1º dia = Natureza (1-45) + Humanas (46-90);
              2º dia = Linguagens (91-135) + Matemática (136-180).
* 2010-2016:  1º dia = Humanas (1-45) + Natureza (46-90);
              2º dia = Linguagens (91-135) + Matemática (136-180).
* 2017-:      1º dia = Linguagens (1-45) + Humanas (46-90);
              2º dia = Natureza (91-135) + Matemática (136-180).

A partir de 2010, as cinco primeiras questões do bloco de Linguagens são de
língua estrangeira (inglês ou espanhol, à escolha do participante); em 2009 não
havia língua estrangeira.
"""

from __future__ import annotations


def _blocks(year: int) -> list[tuple[int, int, str]]:
    if year == 2009:
        order = ["natureza", "humanas", "linguagens", "matematica"]
    elif year <= 2016:
        order = ["humanas", "natureza", "linguagens", "matematica"]
    else:
        order = ["linguagens", "humanas", "natureza", "matematica"]
    return [(1 + 45 * i, 45 * (i + 1), area) for i, area in enumerate(order)]


def area_of(year: int, number: int) -> str:
    for lo, hi, area in _blocks(year):
        if lo <= number <= hi:
            return area
    raise ValueError(f"questão {number} fora do intervalo 1-180 (ENEM {year})")


def is_foreign_language_slot(year: int, number: int) -> bool:
    if year < 2010:
        return False
    for lo, _hi, area in _blocks(year):
        if area == "linguagens":
            return lo <= number < lo + 5
    return False
