#!/usr/bin/env python
"""Teste rápido do ambiente e do modelo antes de avaliar ou treinar.

    python scripts/02_teste_rapido.py
    python scripts/02_teste_rapido.py --questoes 20 --amostras 4
    python scripts/02_teste_rapido.py --modelo Qwen/Qwen3-0.6B   # só para testar o fluxo

Etapas:
1. ambiente: versões, GPU, driver e a CUDA com que o PyTorch e o vLLM foram
   compilados (um vLLM para CUDA 13 não roda com driver de CUDA 12);
2. dados: carrega as partições e mede o tamanho dos prompts, que define
   ``max_model_len``/``vllm_max_model_length``;
3. configuração do treino: constrói o GRPOConfig e o LoraConfig do YAML, para
   pegar nomes de parâmetro inválidos antes de uma rodada longa;
4. geração: algumas questões da validação com vLLM, mostrando a resposta lida,
   as recompensas de cada variante, o tempo e a taxa de truncamento.

Grava tudo em RESULTADOS_DIR/teste_rapido/ (relatório e amostras).
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import platform
import random
import subprocess
from pathlib import Path

from rl_enem.rl.config import load_config, load_settings
from rl_enem.rl.data import SPLITS, load_split
from rl_enem.rl.prompt import make_item, render
from rl_enem.rl.rewards import VARIANTS, RewardConfig, components, total


def environment() -> dict:
    info = {"python": platform.python_version()}
    for pkg in ("torch", "vllm", "trl", "peft", "transformers", "accelerate", "datasets", "lingua-language-detector"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info[pkg] = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, check=True)
        info["nvidia_smi"] = out.stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        info["nvidia_smi"] = f"indisponível ({e})"
    import torch

    info["torch_cuda"] = torch.version.cuda
    info["cuda_disponivel"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["memoria_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


def check_environment(info: dict) -> list[str]:
    problems = []
    if not info["cuda_disponivel"]:
        problems.append("PyTorch não enxerga a GPU (CUDA indisponível).")
    driver = info["nvidia_smi"].split(",")[1].strip() if "," in info["nvidia_smi"] else ""
    major = int(driver.split(".")[0]) if driver[:1].isdigit() else None
    cuda = info.get("torch_cuda") or ""
    if major is not None and cuda.startswith("13") and major < 580:
        problems.append(f"PyTorch compilado para CUDA {cuda}, mas o driver {driver} só suporta CUDA 12: "
                        "use o pacote +cu129 (ver scripts/instalar_ambiente.sh) ou atualize o driver.")
    for pkg in ("vllm", "trl", "peft", "transformers"):
        if info.get(pkg) is None:
            problems.append(f"{pkg} não está instalado.")
    return problems


def prompt_lengths(tokenizer, splits: dict[str, list[dict]], thinking: bool) -> dict:
    out = {}
    for sp, qs in splits.items():
        lens = sorted(len(tokenizer(render(tokenizer, make_item(q), thinking))["input_ids"]) for q in qs)
        out[sp] = {"max": lens[-1], "p99": lens[int(0.99 * (len(lens) - 1))], "mediana": lens[len(lens) // 2]}
    return out


def check_training_config(cfg: dict, s) -> str:
    from peft import LoraConfig
    from trl import GRPOConfig

    GRPOConfig(output_dir=str(s.runs_dir / "_teste"), **cfg["grpo"])
    LoraConfig(**cfg["lora"])
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", help="sobrepõe MODELO do .env")
    ap.add_argument("--questoes", type=int, default=8, help="questões da validação a gerar")
    ap.add_argument("--amostras", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, help="padrão: grpo.max_completion_length do YAML")
    ap.add_argument("--mostrar", type=int, default=2, help="respostas impressas por inteiro")
    args = ap.parse_args()
    s = load_settings(model=args.modelo)
    cfg = load_config(s.config_path)
    out = s.results_dir / "teste_rapido"
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    print("== 1. Ambiente")
    report["ambiente"] = environment()
    print(json.dumps(report["ambiente"], indent=2, ensure_ascii=False))
    problems = check_environment(report["ambiente"])
    for p in problems:
        print("PROBLEMA:", p)
    if problems:
        raise SystemExit("Corrija o ambiente antes de continuar.")

    print("\n== 2. Dados e tamanho dos prompts")
    from rl_enem.rl.generation import generate, load_tokenizer, make_llm, sampling_params

    tokenizer = load_tokenizer(s.model_path, s.model_revision)
    splits = {sp: load_split(s.dataset, sp, s.dataset_revision, s.hf_token) for sp in SPLITS}
    report["prompt_tokens"] = prompt_lengths(tokenizer, splits, cfg["pensamento"])
    for sp, v in report["prompt_tokens"].items():
        print(f"{sp:>10}: {len(splits[sp])} questões; prompt máx. {v['max']} tokens (p99 {v['p99']})")
    longest = max(v["max"] for v in report["prompt_tokens"].values())
    for where, budget, gen in (("avaliacao.max_model_len", cfg["avaliacao"]["max_model_len"], cfg["avaliacao"]["max_tokens"]),
                               ("grpo.vllm_max_model_length", cfg["grpo"]["vllm_max_model_length"],
                                cfg["grpo"]["max_completion_length"])):
        if longest + gen > budget:
            print(f"AVISO: {where}={budget} < prompt mais longo ({longest}) + {gen} tokens de resposta")

    print("\n== 3. Configuração do treino")
    report["config_treino"] = check_training_config(cfg, s)
    print("GRPOConfig e LoraConfig: ok")

    print("\n== 4. Geração")
    max_tokens = args.max_tokens or cfg["grpo"]["max_completion_length"]
    eval_cfg = {**cfg["avaliacao"], "max_model_len": longest + max_tokens + 64}
    llm = make_llm(s.model_path, eval_cfg, cfg["semente"], s.model_revision)
    import torch

    qs = random.Random(cfg["semente"]).sample(splits["val"], args.questoes)
    params = sampling_params(cfg["avaliacao"], args.amostras, max_tokens, cfg["semente"])
    rows, stats = generate(llm, tokenizer, qs, "val", params, cfg["pensamento"], run="teste_rapido")
    rcfg = RewardConfig.from_config(cfg, max_tokens, cfg["pensamento"])
    for r in rows:
        parts = components(r["completion"], r["n_tokens"], r["answer"], r["n_alternatives"], rcfg)
        r["recompensas"] = {v: total(parts, v) for v in VARIANTS}
    n = len(rows)
    report["geracao"] = {
        **stats, "max_tokens": max_tokens, "respostas": n,
        "acuracia": sum(r["correct"] for r in rows) / n,
        "truncadas": sum(r["truncated"] for r in rows) / n,
        "formato_ok": sum(r["format_ok"] for r in rows) / n,
        "raciocinio_pt": sum(r["lang"] == "pt" for r in rows) / n,
        "tokens_medios": sum(r["n_tokens"] for r in rows) / n,
        "tokens_max": max(r["n_tokens"] for r in rows),
        "memoria_pico_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    }
    for r in rows[: args.mostrar]:
        print(f"\n--- {r['id']} (gabarito {r['answer']}, lida {r['letter']}, {r['n_tokens']} tokens, "
              f"{r['finish_reason']})\n{r['completion'][-1500:]}")
    print("\n" + json.dumps(report["geracao"], indent=2, ensure_ascii=False))
    if report["geracao"]["truncadas"] > 0.1:
        print(f"AVISO: {report['geracao']['truncadas']:.0%} das respostas atingiram {max_tokens} tokens; "
              "considere aumentar max_completion_length/max_tokens.")

    with (out / "amostras.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "relatorio.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRelatório em {out}")


if __name__ == "__main__":
    main()
