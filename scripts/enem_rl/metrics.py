"""Métricas com várias amostras por questão e testes pareados entre modelos."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Estimador não enviesado de pass@k (Chen et al., 2021): n amostras, c corretas."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def majority(letters: Sequence[str | None]) -> str | None:
    """Letra mais votada; empate vai para a que apareceu primeiro. Respostas sem letra não votam."""
    votes = Counter(x for x in letters if x is not None)
    if not votes:
        return None
    top = max(votes.values())
    return next(x for x in letters if x is not None and votes[x] == top)


def _boot_means(values: Sequence[float], n_boot: int, seed: int) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(vals), size=(n_boot, len(vals)))
    return vals[idx].mean(axis=1)


def bootstrap_ci(values: Sequence[float], n_boot: int = 10_000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float, float]:
    """Média e intervalo percentil por reamostragem das questões."""
    if len(values) == 0:
        return (math.nan, math.nan, math.nan)
    means = _boot_means(values, n_boot, seed)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return (float(np.mean(values)), float(lo), float(hi))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
                     seed: int = 0) -> dict[str, float]:
    """Diferença média b − a por questão, IC de 95% e p-valor bilateral."""
    if len(a) != len(b):
        raise ValueError("as duas listas devem ser pareadas por questão")
    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    mean, lo, hi = bootstrap_ci(diffs, n_boot, seed)
    boots = _boot_means(diffs, n_boot, seed + 1)
    # p-valor pela fração de reamostras do lado oposto de zero
    side = np.sum(boots <= 0) if mean > 0 else np.sum(boots >= 0)
    p = min(1.0, 2 * (int(side) + 1) / (n_boot + 1)) if mean != 0 else 1.0
    return {"diff": mean, "lo": lo, "hi": hi, "p": p}


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
    """Teste exato de McNemar sobre acertos pareados (binomial bilateral nos discordantes)."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return {"so_a": 0, "so_b": 0, "p": 1.0}
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"so_a": only_a, "so_b": only_b, "p": p}
