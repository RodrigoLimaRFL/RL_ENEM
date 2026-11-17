"""Calibração do tamanho máximo das respostas e do uso de memória.

O ``02_teste_rapido.py`` mede no servidor e grava o resultado em
``configs/<config>.calibrado.yaml`` (fora do git), que ``config.load_config``
aplica por cima do YAML principal. Este módulo tem só as decisões, sem GPU,
para poder ser testado.

* Tamanho: gera respostas com um teto alto e escolhe, numa escada de valores,
  o menor limite que corta no máximo uma fração-alvo das respostas (5% no
  treino, 1% na avaliação).
* Memória: roda passos de treino de verdade com candidatos do mais rápido ao
  mais conservador (memória do vLLM e micro-lote) e fica com o primeiro que não
  estoura. As respostas são forçadas ao tamanho máximo (``ignore_eos``), o pior
  caso de memória.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import yaml

LADDER = (1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384)

# respostas por passo de otimização: 8 questões × 8 respostas (num_generations)
COMPLETIONS_PER_STEP = 64

# (vllm_gpu_memory_utilization, per_device_train_batch_size), do mais rápido ao mais
# conservador. Os pesos em bf16 ocupam ~30 GB em cada cópia (treino e vLLM); mais
# memória para o vLLM acelera a geração, que domina o tempo do GRPO.
MEMORY_CANDIDATES = ((0.55, 4), (0.55, 2), (0.50, 4), (0.50, 2), (0.45, 2), (0.45, 1))

OOM_MARKERS = (
    "CUDA out of memory",
    "OutOfMemoryError",
    "No available memory for the cache blocks",
    "is less than desired GPU memory utilization",
    "Insufficient memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
)


def truncation_rate(lengths: Sequence[int], limit: int) -> float:
    """Fração das respostas que atingiriam ``limit`` tokens.

    Respostas cortadas no teto da medição contam como maiores que qualquer
    limite até o teto.
    """
    return sum(n >= limit for n in lengths) / len(lengths) if lengths else 0.0


def choose_length(lengths: Sequence[int], cap: int, target: float,
                  max_allowed: int | None = None) -> tuple[int, float, bool]:
    """(limite, taxa de truncamento nele, se atingiu o alvo).

    Sem limite na escada que atinja o alvo, devolve o maior permitido e
    ``False``.
    """
    allowed = [v for v in LADDER if v <= cap and (max_allowed is None or v <= max_allowed)]
    if not allowed:
        raise ValueError("nenhum valor da escada cabe no teto")
    for v in allowed:
        rate = truncation_rate(lengths, v)
        if rate <= target:
            return v, rate, True
    return allowed[-1], truncation_rate(lengths, allowed[-1]), False


def shorter(length: int) -> int | None:
    """Degrau anterior da escada (para tentar de novo quando nada cabe na memória)."""
    smaller = [v for v in LADDER if v < length]
    return smaller[-1] if smaller else None


def candidate_overrides(util: float, batch: int) -> dict:
    return {
        "vllm_gpu_memory_utilization": util,
        "per_device_train_batch_size": batch,
        "gradient_accumulation_steps": COMPLETIONS_PER_STEP // batch,
    }


def is_oom(log: str) -> bool:
    return any(m in log for m in OOM_MARKERS)


def deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def calibration_path(config_path: Path) -> Path:
    config_path = Path(config_path)
    return config_path.with_name(f"{config_path.stem}.calibrado.yaml")


def write_calibration(path: Path, values: dict, notes: list[str]) -> None:
    head = [f"# Gerado por scripts/02_teste_rapido.py em {datetime.now():%Y-%m-%d %H:%M}.",
            "# Sobrepõe os valores do YAML principal; apague o arquivo para voltar a eles.",
            *(f"# {n}" for n in notes), ""]
    Path(path).write_text("\n".join(head) + yaml.safe_dump(values, sort_keys=False, allow_unicode=True),
                          encoding="utf-8")
