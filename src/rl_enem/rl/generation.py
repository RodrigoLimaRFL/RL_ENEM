"""Geração com vLLM: usada pelo teste rápido, pela avaliação e pela escolha de checkpoint.

Cada linha devolvida por :func:`generate` é uma amostra (questão × repetição)
com o texto gerado, a letra lida, se acertou e metadados da questão — o "dado
cru" que :mod:`rl_enem.rl.report` resume em tabelas e gráficos.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path

from .parsing import parse
from .prompt import make_item, render
from .rewards import language


@dataclass(frozen=True)
class Adapter:
    name: str
    path: str
    uid: int  # identificador numérico exigido pelo LoRARequest do vLLM


def make_llm(model_path: str, cfg_eval: dict, seed: int, revision: str | None = None,
             lora_rank: int | None = None):
    from vllm import LLM

    kwargs = dict(
        model=model_path,
        dtype="bfloat16",
        max_model_len=cfg_eval["max_model_len"],
        gpu_memory_utilization=cfg_eval["gpu_memory_utilization"],
        seed=seed,
    )
    if revision and not Path(model_path).exists():  # revisão só vale para o Hub
        kwargs["revision"] = revision
    if lora_rank:
        kwargs.update(enable_lora=True, max_lora_rank=lora_rank, max_loras=1)
    return LLM(**kwargs)


def load_tokenizer(model_path: str, revision: str | None = None):
    from transformers import AutoTokenizer

    rev = revision if revision and not Path(model_path).exists() else None
    return AutoTokenizer.from_pretrained(model_path, revision=rev)


def sampling_params(cfg_eval: dict, n: int, max_tokens: int, seed: int):
    from vllm import SamplingParams

    return SamplingParams(
        n=n,
        temperature=cfg_eval["temperature"],
        top_p=cfg_eval["top_p"],
        top_k=cfg_eval["top_k"],
        min_p=cfg_eval["min_p"],
        max_tokens=max_tokens,
        seed=seed,
    )


def generate(llm, tokenizer, questions: list[dict], split: str, params, thinking: bool = True,
             adapter: Adapter | None = None, shuffle_seed: int | None = None,
             run: str = "") -> tuple[list[dict], dict]:
    """Gera ``params.n`` respostas por questão. Devolve (linhas, estatísticas de tempo).

    Sem ``shuffle_seed``, as alternativas ficam na ordem original da prova.
    """
    rng = random.Random(shuffle_seed) if shuffle_seed is not None else None
    items = [make_item(q, rng) for q in questions]
    prompts = [render(tokenizer, it, thinking) for it in items]
    lora = None
    if adapter is not None:
        from vllm.lora.request import LoRARequest

        lora = LoRARequest(adapter.name, adapter.uid, adapter.path)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params, lora_request=lora, use_tqdm=True)
    elapsed = time.perf_counter() - t0
    rows, gen_tokens = [], 0
    for q, it, out in zip(questions, items, outputs):
        n_alt = len(it.alternatives)
        for k, o in enumerate(out.outputs):
            p = parse(o.text, n_alt, thinking)
            gen_tokens += len(o.token_ids)
            rows.append({
                "run": run,
                "split": split,
                "id": q["id"],
                "exam": q["exam"],
                "year": q["year"],
                "area": q["area"],
                "subjects": q["subjects"],
                "has_figure": q["has_figure"],
                "foreign_language": q["foreign_language"],
                "figure_description_source": q["figure_description_source"],
                "n_alternatives": n_alt,
                "order": it.order,
                "answer": it.answer,
                "sample": k,
                "prompt_tokens": len(out.prompt_token_ids),
                "n_tokens": len(o.token_ids),
                "finish_reason": o.finish_reason,
                "truncated": o.finish_reason == "length",
                "closed": p.closed,
                "letter": p.letter,
                "correct": p.letter == it.answer,
                "format_ok": p.format_ok,
                "lang": language(p.thinking or p.content),
                "completion": o.text,
            })
    stats = {"segundos": elapsed, "tokens_gerados": gen_tokens,
             "tokens_por_segundo": gen_tokens / elapsed if elapsed else 0.0}
    return rows, stats
