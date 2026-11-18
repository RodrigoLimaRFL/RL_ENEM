#!/usr/bin/env python
"""Teste rápido do ambiente e calibração do tamanho das respostas e da memória.

    python scripts/02_teste_rapido.py                 # teste completo (~1 h)
    python scripts/02_teste_rapido.py --sem-memoria   # só ambiente e tamanho (~10 min)
    python scripts/02_teste_rapido.py --nao-gravar    # mede, mas não grava a calibração
    python scripts/02_teste_rapido.py --modelo Qwen/Qwen3-0.6B --sem-memoria   # só o fluxo

Etapas:
1. ambiente: versões, GPU, driver e a CUDA do PyTorch (um vLLM/PyTorch para
   CUDA 13 não roda com driver de CUDA 12);
2. dados: tamanho dos prompts, que entra em ``max_model_len``;
3. geração (processo separado): valida o GRPOConfig/LoraConfig do YAML e gera
   respostas para questões do treino e da validação com um teto alto de tokens,
   mostrando a resposta lida, as recompensas, o tempo e a memória;
4. tamanho: escolhe ``grpo.max_completion_length`` (corta no máximo 5% das
   respostas do treino) e ``avaliacao.max_tokens`` (no máximo 1% da validação);
5. memória (processos separados): roda 2 passos de treino de verdade, com as
   respostas forçadas ao tamanho máximo, testando candidatos de memória do vLLM
   e micro-lote do mais rápido ao mais conservador; se nenhum couber, reduz o
   tamanho das respostas um degrau. Também estima a duração de cada treino.

Grava a calibração em ``configs/<config>.calibrado.yaml`` (fora do git), que o
03_avaliar.py e o 04_treinar.py aplicam por cima do YAML principal, e o
relatório em RESULTADOS_DIR/teste_rapido/ (relatorio.md, relatorio.json,
amostras e registros de cada tentativa).
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import math
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import yaml

from rl_enem.rl.calibration import (
    LADDER,
    MEMORY_CANDIDATES,
    calibration_path,
    candidate_overrides,
    choose_length,
    is_oom,
    shorter,
    truncation_rate,
    write_calibration,
)
from rl_enem.rl.config import load_config, load_settings
from rl_enem.rl.data import SPLITS, load_split
from rl_enem.rl.generation import MODEL_LEN_MARGIN as MARGIN
from rl_enem.rl.generation import load_tokenizer, longest_prompt

SCRIPTS = Path(__file__).resolve().parent


# 1. Ambiente (sem inicializar a CUDA neste processo) ------------------------------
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
        info["nvidia_smi"] = out.stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError) as e:
        info["nvidia_smi"] = f"indisponível ({e})"
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
    except ImportError:
        info["torch_cuda"] = None
    return info


def check_environment(info: dict) -> list[str]:
    problems = []
    if "," not in info["nvidia_smi"]:
        problems.append(f"nvidia-smi não respondeu: {info['nvidia_smi']}")
    driver = info["nvidia_smi"].split(",")[1].strip() if "," in info["nvidia_smi"] else ""
    major = int(driver.split(".")[0]) if driver[:1].isdigit() else None
    cuda = info.get("torch_cuda") or ""
    if major is not None and cuda.startswith("13") and major < 580:
        problems.append(f"PyTorch compilado para CUDA {cuda}, mas o driver {driver} só suporta CUDA 12: "
                        "use o pacote +cu129 (scripts/instalar_ambiente.sh) ou atualize o driver.")
    for pkg in ("torch", "vllm", "trl", "peft", "transformers"):
        if info.get(pkg) is None:
            problems.append(f"{pkg} não está instalado.")
    return problems


def gpu_memory_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=10)
        return int(out.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class PeakMemory:
    """Pico de memória da GPU (nvidia-smi), amostrado a cada segundo numa thread."""

    def __enter__(self):
        self.peak, self._stop = 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            used = gpu_memory_used_mib()
            if used is not None:
                self.peak = max(self.peak, used)
            self._stop.wait(1.0)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


# 3. Geração (executada num processo filho) ---------------------------------------
def stage_generation(args) -> None:
    import torch
    from peft import LoraConfig
    from trl import GRPOConfig

    from rl_enem.rl.generation import generate, load_tokenizer, make_llm, sampling_params
    from rl_enem.rl.rewards import VARIANTS, RewardConfig, components, total

    s = load_settings(model=args.modelo)
    cfg = load_config(s.config_path, calibrated=False)
    result = {"cuda_disponivel": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch não enxerga a GPU")
    result["gpu"] = torch.cuda.get_device_name(0)
    result["bf16"] = torch.cuda.is_bf16_supported()
    GRPOConfig(output_dir=str(s.runs_dir / "_teste"), **cfg["grpo"])
    LoraConfig(**cfg["lora"])
    result["config_treino"] = "ok"

    tokenizer = load_tokenizer(s.model_path, s.model_revision)
    rng = random.Random(cfg["semente"])
    picks = {"train": args.questoes, "val": max(1, args.questoes // 2)}
    questions = {sp: rng.sample(load_split(s.dataset, sp, s.dataset_revision, s.hf_token), n)
                 for sp, n in picks.items()}
    ev = {**cfg["avaliacao"], "max_model_len": args.prompt_max + args.teto + MARGIN}
    llm = make_llm(s.model_path, ev, cfg["semente"], s.model_revision)
    params = sampling_params(cfg["avaliacao"], args.amostras, args.teto, cfg["semente"])
    rows, timing = [], {}
    for sp, qs in questions.items():
        r, timing[sp] = generate(llm, tokenizer, qs, sp, params, cfg["pensamento"], run="teste_rapido")
        rows += r
    rcfg = RewardConfig.from_config(cfg, cfg["grpo"]["max_completion_length"], cfg["pensamento"])
    for r in rows:
        parts = components(r["completion"], r["n_tokens"], r["answer"], r["n_alternatives"], rcfg)
        r["recompensas"] = {v: total(parts, v) for v in VARIANTS}
    result["tempo"] = timing
    with Path(args.amostras_saida).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    Path(args.saida).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


def run_generation(args, out: Path, prompt_max: int) -> tuple[dict, list[dict]]:
    res_path, samples = out / "geracao.json", out / "amostras.jsonl"
    cmd = [sys.executable, __file__, "--etapa", "geracao", "--questoes", str(args.questoes),
           "--amostras", str(args.amostras), "--teto", str(args.teto), "--prompt-max", str(prompt_max),
           "--saida", str(res_path), "--amostras-saida", str(samples)]
    if args.modelo:
        cmd += ["--modelo", args.modelo]
    log = out / "geracao.log"
    # o motor do vLLM roda em outro processo; o pico vem do nvidia-smi
    with PeakMemory() as peak, log.open("w", encoding="utf-8") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    if code != 0:
        print(log.read_text(encoding="utf-8", errors="replace")[-4000:])
        raise SystemExit(f"A geração falhou (registro em {log}).")
    with samples.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    result = json.loads(res_path.read_text(encoding="utf-8"))
    result["memoria_pico_gb"] = round(peak.peak / 1024, 1)
    return result, rows


# 5. Memória ---------------------------------------------------------------------
def try_training(args, out: Path, attempt: int, overrides: dict) -> dict:
    """Roda 2 passos de treino com ``overrides`` num processo filho."""
    name = f"_calibracao_{attempt}"
    s = load_settings(model=args.modelo)
    run_dir = s.runs_dir / name
    shutil.rmtree(run_dir, ignore_errors=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
        yaml.safe_dump(overrides, tmp)
    cmd = [sys.executable, str(SCRIPTS / "04_treinar.py"), "--variante", "D", "--nome", name,
           "--max-passos", "2", "--limite", "16", "--sobrepor", tmp.name]
    if args.modelo:
        cmd += ["--modelo", args.modelo]
    log = out / f"memoria_tentativa_{attempt}.log"
    t0 = time.perf_counter()
    with PeakMemory() as peak, log.open("w", encoding="utf-8") as f:
        try:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=args.tempo_tentativa * 60).returncode
        except subprocess.TimeoutExpired:
            code = "tempo esgotado"
    text = log.read_text(encoding="utf-8", errors="replace")
    result = {"tentativa": attempt, **overrides["grpo"], "codigo": code, "pico_gb": round(peak.peak / 1024, 1),
              "minutos": round((time.perf_counter() - t0) / 60, 1), "registro": str(log)}
    meta = run_dir / "treino.json"
    if code == 0 and meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        result["segundos_por_passo"] = round(m["horas"] * 3600 / max(1, m["passos"]), 1)
    result["oom"] = code != 0 and is_oom(text)
    shutil.rmtree(run_dir, ignore_errors=True)
    Path(tmp.name).unlink(missing_ok=True)
    return result


def calibrate_memory(args, out: Path, length: int, prompt_train_max: int) -> tuple[dict | None, list[dict]]:
    attempts, n = [], 0
    while True:
        for util, batch in MEMORY_CANDIDATES:
            n += 1
            grpo = {**candidate_overrides(util, batch), "max_completion_length": length,
                    "vllm_max_model_length": prompt_train_max + length + MARGIN,
                    "generation_kwargs": {"ignore_eos": True},  # pior caso: todas as respostas no limite
                    "save_strategy": "no", "report_to": "none", "log_completions": False}
            print(f"  tentativa {n}: vLLM {util:.0%} da GPU, micro-lote {batch}, respostas de {length} tokens ... ",
                  end="", flush=True)
            r = try_training(args, out, n, {"grpo": grpo, "treino": {"epocas": 1}})
            attempts.append(r)
            if r["codigo"] == 0:
                print(f"ok (pico {r['pico_gb']} GB, {r.get('segundos_por_passo', '?')} s/passo)")
                return {k: grpo[k] for k in ("vllm_gpu_memory_utilization", "per_device_train_batch_size",
                                             "gradient_accumulation_steps", "max_completion_length",
                                             "vllm_max_model_length")} | {"_resultado": r}, attempts
            print("sem memória" if r["oom"] else f"falhou ({r['codigo']})")
            if not r["oom"]:  # erro que não é de memória: não adianta tentar outros valores
                print(open(r["registro"], encoding="utf-8", errors="replace").read()[-4000:])
                return None, attempts
        smaller = shorter(length)
        if smaller is None or smaller < args.min_treino:
            return None, attempts
        print(f"  nenhum candidato coube; reduzindo as respostas de {length} para {smaller} tokens")
        length = smaller


# Relatório ----------------------------------------------------------------------
def write_markdown(path: Path, rep: dict) -> None:
    g = rep["geracao"]
    lines = ["# Teste rápido e calibração", "",
             f"GPU: {rep['ambiente']['nvidia_smi']}; PyTorch {rep['ambiente']['torch']} (CUDA "
             f"{rep['ambiente']['torch_cuda']}), vLLM {rep['ambiente']['vllm']}, TRL {rep['ambiente']['trl']}.", "",
             "## Geração", "",
             f"{g['respostas']} respostas (teto de {g['teto']} tokens): acurácia {g['acuracia']:.1%}, "
             f"formato correto {g['formato_ok']:.1%}, raciocínio em português {g['raciocinio_pt']:.1%}, "
             f"{g['tokens_por_segundo']:.0f} tokens/s. Tokens por resposta: mediana {g['mediana']}, "
             f"p95 {g['p95']}, máximo {g['tokens_max']}.", "",
             "Fração das respostas que seriam cortadas em cada limite:", "",
             "| Limite | Treino | Validação |", "|---:|---:|---:|"]
    for v, (tr, va) in rep["truncamento"].items():
        lines.append(f"| {v} | {tr:.1%} | {va:.1%} |")
    lines += ["", "## Calibração", "", "| Parâmetro | Valor |", "|---|---|"]
    for sec, vals in rep["calibracao"].items():
        for k, v in vals.items():
            lines.append(f"| `{sec}.{k}` | {v} |")
    if rep.get("memoria"):
        lines += ["", "## Tentativas de memória", "",
                  "| # | vLLM | micro-lote | tokens | resultado | pico (GB) | s/passo |", "|---:|---:|---:|---:|---|---:|---:|"]
        for a in rep["memoria"]:
            res = "ok" if a["codigo"] == 0 else ("sem memória" if a["oom"] else f"erro {a['codigo']}")
            lines.append(f"| {a['tentativa']} | {a['vllm_gpu_memory_utilization']} | {a['per_device_train_batch_size']} | "
                         f"{a['max_completion_length']} | {res} | {a['pico_gb']} | {a.get('segundos_por_passo', '-')} |")
    if rep.get("estimativa"):
        e = rep["estimativa"]
        lines += ["", "## Estimativa de duração de um treino", "",
                  f"{e['passos']} passos ({e['questoes']} questões × {e['epocas']} épocas, 8 por passo): "
                  f"até {e['horas_pior_caso']:.1f} h no pior caso (todas as respostas no limite); "
                  f"cerca de {e['horas_estimadas']:.1f} h com o tamanho medido das respostas."]
    lines += ["", *[f"- {n}" for n in rep["avisos"]]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", help="sobrepõe MODELO do .env")
    ap.add_argument("--questoes", type=int, default=32, help="questões do treino (e metade disso da validação)")
    ap.add_argument("--amostras", type=int, default=4, help="respostas por questão")
    ap.add_argument("--teto", type=int, default=16384, help="tokens máximos na medição do tamanho")
    ap.add_argument("--alvo-treino", type=float, default=0.05, help="truncamento aceito no treino")
    ap.add_argument("--alvo-avaliacao", type=float, default=0.01, help="truncamento aceito na avaliação")
    ap.add_argument("--max-treino", type=int, default=8192, help="limite máximo de tokens no treino")
    ap.add_argument("--min-treino", type=int, default=2048, help="menor limite aceito ao reduzir por memória")
    ap.add_argument("--tempo-tentativa", type=int, default=45, help="minutos por tentativa de memória")
    ap.add_argument("--sem-memoria", action="store_true", help="não calibra a memória")
    ap.add_argument("--nao-gravar", action="store_true", help="não grava a calibração")
    ap.add_argument("--mostrar", type=int, default=2, help="respostas impressas por inteiro")
    # uso interno: etapa de geração num processo filho
    ap.add_argument("--etapa", choices=["geracao"], help=argparse.SUPPRESS)
    ap.add_argument("--prompt-max", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--saida", help=argparse.SUPPRESS)
    ap.add_argument("--amostras-saida", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.etapa == "geracao":
        return stage_generation(args)

    s = load_settings(model=args.modelo)
    cfg = load_config(s.config_path, calibrated=False)
    out = s.results_dir / "teste_rapido"
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"avisos": []}

    print("== 1. Ambiente")
    rep["ambiente"] = environment()
    print(json.dumps(rep["ambiente"], indent=2, ensure_ascii=False))
    problems = check_environment(rep["ambiente"])
    for p in problems:
        print("PROBLEMA:", p)
    if problems:
        raise SystemExit("Corrija o ambiente antes de continuar.")
    if (used := gpu_memory_used_mib()) and used > 2048:
        rep["avisos"].append(f"A GPU já tinha {used / 1024:.1f} GB em uso antes do teste; a calibração "
                             "fica conservadora se outro processo estiver ocupando memória.")
        print("AVISO:", rep["avisos"][-1])

    print("\n== 2. Dados e tamanho dos prompts")
    tokenizer = load_tokenizer(s.model_path, s.model_revision)
    prompt_max = {}
    for sp in SPLITS:
        qs = load_split(s.dataset, sp, s.dataset_revision, s.hf_token)
        prompt_max[sp] = longest_prompt(tokenizer, qs, cfg["pensamento"])
        print(f"{sp:>10}: {len(qs)} questões; prompt mais longo: {prompt_max[sp]} tokens")
    rep["prompt_max"] = prompt_max
    longest, longest_train = max(prompt_max.values()), prompt_max["train"]

    print(f"\n== 3. Geração ({args.questoes} questões do treino + {max(1, args.questoes // 2)} da validação, "
          f"{args.amostras} respostas cada, até {args.teto} tokens)")
    gen, rows = run_generation(args, out, longest)
    lengths = {sp: [r["n_tokens"] for r in rows if r["split"] == sp] for sp in ("train", "val")}
    every = sorted(r["n_tokens"] for r in rows)
    n = len(rows)
    tokens = sum(t["tokens_gerados"] for t in gen["tempo"].values())
    secs = sum(t["segundos"] for t in gen["tempo"].values())
    rep["geracao"] = {
        **{k: gen[k] for k in ("gpu", "bf16", "config_treino", "memoria_pico_gb")},
        "respostas": n, "teto": args.teto, "tokens_por_segundo": tokens / secs if secs else 0.0,
        "acuracia": sum(r["correct"] for r in rows) / n, "formato_ok": sum(r["format_ok"] for r in rows) / n,
        "raciocinio_pt": sum(r["lang"] == "pt" for r in rows) / n,
        "mediana": every[n // 2], "p95": every[int(0.95 * (n - 1))], "tokens_max": every[-1],
        "tokens_medios_treino": sum(lengths["train"]) / len(lengths["train"]),
    }
    for r in rows[: args.mostrar]:
        print(f"\n--- {r['id']} (gabarito {r['answer']}, lida {r['letter']}, {r['n_tokens']} tokens, "
              f"{r['finish_reason']}; recompensas {r['recompensas']})\n{r['completion'][-1500:]}")
    print("\n" + json.dumps(rep["geracao"], indent=2, ensure_ascii=False))

    print("\n== 4. Tamanho máximo das respostas")
    rep["truncamento"] = {v: (truncation_rate(lengths["train"], v), truncation_rate(lengths["val"], v))
                          for v in LADDER if v <= args.teto}
    train_len, train_rate, ok_train = choose_length(lengths["train"], args.teto, args.alvo_treino, args.max_treino)
    eval_len, eval_rate, ok_eval = choose_length(lengths["val"], args.teto, args.alvo_avaliacao)
    eval_len = max(eval_len, train_len)
    print(f"treino: {train_len} tokens ({train_rate:.1%} cortadas); avaliação: {eval_len} tokens "
          f"({truncation_rate(lengths['val'], eval_len):.1%} cortadas)")
    if not ok_train:
        rep["avisos"].append(f"Mesmo com {train_len} tokens, {train_rate:.1%} das respostas do treino são cortadas "
                             f"(alvo {args.alvo_treino:.0%}); aumente --max-treino se houver memória e tempo.")
    if not ok_eval:
        rep["avisos"].append(f"Na avaliação, {eval_rate:.1%} das respostas passam de {eval_len} tokens "
                             f"(alvo {args.alvo_avaliacao:.0%}); aumente --teto.")
    calib = {
        "avaliacao": {"max_tokens": eval_len, "max_model_len": longest + eval_len + MARGIN},
        "grpo": {"max_completion_length": train_len, "vllm_max_model_length": longest_train + train_len + MARGIN},
    }

    if not args.sem_memoria:
        print("\n== 5. Memória (2 passos de treino por tentativa, respostas forçadas ao limite)")
        chosen, rep["memoria"] = calibrate_memory(args, out, train_len, longest_train)
        if chosen is None:
            rep["avisos"].append("Nenhuma configuração de memória funcionou; veja os registros das tentativas.")
        else:
            result = chosen.pop("_resultado")
            calib["grpo"].update(chosen)
            if chosen["max_completion_length"] != train_len:
                rep["avisos"].append(f"Para caber na memória, as respostas do treino foram limitadas a "
                                     f"{chosen['max_completion_length']} tokens (o tamanho pedia {train_len}).")
            if "segundos_por_passo" in result:
                questions = len(load_split(s.dataset, "train", s.dataset_revision, s.hf_token))
                steps = math.ceil(questions * cfg["treino"]["epocas"] / 8)
                worst = steps * result["segundos_por_passo"] / 3600
                frac = min(1.0, rep["geracao"]["tokens_medios_treino"] / chosen["max_completion_length"])
                # o tempo do passo cresce com os tokens gerados; a escala pelo tamanho médio é aproximada
                rep["estimativa"] = {"questoes": questions, "epocas": cfg["treino"]["epocas"], "passos": steps,
                                     "horas_pior_caso": worst, "horas_estimadas": worst * frac}
                print(f"Estimativa por treino: até {worst:.1f} h (pior caso), cerca de "
                      f"{rep['estimativa']['horas_estimadas']:.1f} h")
    rep["calibracao"] = calib

    if not args.nao_gravar:
        path = calibration_path(s.config_path)
        write_calibration(path, calib, [f"GPU: {rep['ambiente']['nvidia_smi']}",
                                        f"Relatório: {out / 'relatorio.md'}"])
        print(f"\nCalibração gravada em {path}")
    (out / "relatorio.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(out / "relatorio.md", rep)
    for a in rep["avisos"]:
        print("AVISO:", a)
    print(f"Relatório em {out / 'relatorio.md'}")
    if not args.sem_memoria and "memoria" in rep and calib["grpo"].get("per_device_train_batch_size") is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
