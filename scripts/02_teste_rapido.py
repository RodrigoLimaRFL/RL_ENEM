#!/usr/bin/env python
"""Teste rápido do ambiente e calibração do tamanho das respostas e da memória.

    python 02_teste_rapido.py                 # teste completo (~1 h)
    python 02_teste_rapido.py --sem-memoria   # só ambiente e tamanho (~10 min)
    python 02_teste_rapido.py --nao-gravar    # mede, mas não grava a calibração
    python 02_teste_rapido.py --modelo Qwen/Qwen3-0.6B --sem-memoria   # só o fluxo

Etapas:
1. ambiente: versões, GPU, driver e a CUDA do PyTorch (um vLLM/PyTorch para
   CUDA 13 não roda com driver de CUDA 12);
2. dados: tamanho do prompt mais longo de cada partição;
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

from enem_rl.calibration import (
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
from enem_rl.config import GPU_PACKAGES, load_config, load_settings, package_versions
from enem_rl.data import SPLITS, load_questions, read_jsonl, write_json, write_jsonl
from enem_rl.generation import MODEL_LEN_MARGIN, load_tokenizer, longest_prompt

SCRIPTS = Path(__file__).resolve().parent
LOG_TAIL = 4000  # caracteres do registro mostrados quando um processo filho falha


def warn(rep: dict, msg: str) -> None:
    rep["avisos"].append(msg)
    print("AVISO:", msg)


def run_logged(cmd: list[str], log: Path, timeout: float | None = None) -> tuple[int | str, float]:
    """Roda ``cmd`` com a saída em ``log``; devolve (código de saída, pico de memória da GPU em GB)."""
    with PeakMemory() as peak, log.open("w", encoding="utf-8") as f:
        try:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            code = "tempo esgotado"
    return code, round(peak.peak / 1024, 1)


def log_tail(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace")[-LOG_TAIL:]


# 1. Ambiente (sem inicializar a CUDA neste processo) ------------------------------
def environment() -> dict:
    info = {"python": platform.python_version(),
            **package_versions((*GPU_PACKAGES, "accelerate", "datasets", "lingua-language-detector"))}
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


def vllm_import_error() -> str | None:
    """Erro ao importar o motor do vLLM (num processo à parte), ou None se importar.

    ``import vllm`` sozinho não carrega quase nada; é no ``from vllm import LLM``
    que um pacote compilado para a CUDA errada (vLLM, torchcodec...) falha.
    """
    res = subprocess.run([sys.executable, "-c", "from vllm import LLM"], capture_output=True, text=True)
    if res.returncode == 0:
        return None
    lines = [ln for ln in res.stderr.strip().splitlines() if ln.strip()]
    return "\n    ".join(lines[-3:]) or f"código {res.returncode}"


def check_environment(info: dict) -> list[str]:
    problems = [f"{pkg} não está instalado." for pkg in GPU_PACKAGES if info.get(pkg) is None]
    if info.get("vllm") and (err := vllm_import_error()):
        problems.append(f"o vLLM não carrega (rode de novo o instalar_ambiente.sh):\n    {err}")
    if "," not in info["nvidia_smi"]:
        return [f"nvidia-smi não respondeu: {info['nvidia_smi']}", *problems]
    driver = info["nvidia_smi"].split(",")[1].strip()
    cuda = info.get("torch_cuda") or ""
    if driver[:1].isdigit() and int(driver.split(".")[0]) < 580 and cuda.startswith("13"):
        problems.append(f"PyTorch compilado para CUDA {cuda}, mas o driver {driver} só suporta CUDA 12: "
                        "use o pacote +cu129 (instalar_ambiente.sh) ou atualize o driver.")
    return problems


def gpu_memory_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=10)
        return int(out.stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class PeakMemory:
    """Pico de memória da GPU (nvidia-smi), amostrado a cada segundo numa thread.

    Os processos de vLLM e de treino são outros; só o nvidia-smi enxerga tudo.
    """

    def __enter__(self):
        self.peak, self._stop = 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, gpu_memory_used_mib() or 0)
            self._stop.wait(1.0)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


# 3. Geração (executada num processo filho) ---------------------------------------
def stage_generation(args) -> None:
    import torch
    from peft import LoraConfig
    from trl import GRPOConfig

    from enem_rl.generation import generate, open_engine, sampling_params
    from enem_rl.rewards import VARIANTS, RewardConfig, components, total

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch não enxerga a GPU")
    s = load_settings(model=args.modelo)
    cfg = load_config(s.config_path, calibrated=False)
    GRPOConfig(output_dir=str(s.runs_dir / "_teste"), **cfg["grpo"])  # nomes inválidos falham aqui
    LoraConfig(**cfg["lora"])
    result = {"gpu": torch.cuda.get_device_name(0), "bf16": torch.cuda.is_bf16_supported(),
              "config_treino": "ok", "tempo": {}}

    rng = random.Random(cfg["semente"])
    picks = {"train": args.questoes, "val": max(1, args.questoes // 2)}
    questions = {sp: rng.sample(load_questions(s, sp), n) for sp, n in picks.items()}
    llm, tokenizer, _ = open_engine(s, cfg, list(questions.values()), args.teto)
    params = sampling_params(cfg["avaliacao"], args.amostras, args.teto, cfg["semente"])
    rcfg = RewardConfig.from_config(cfg, cfg["grpo"]["max_completion_length"], cfg["pensamento"])
    rows = []
    for sp, qs in questions.items():
        r, result["tempo"][sp] = generate(llm, tokenizer, qs, sp, params, cfg["pensamento"], run="teste_rapido")
        rows += r
    for r in rows:
        parts = components(r["completion"], r["n_tokens"], r["answer"], r["n_alternatives"], rcfg)
        r["recompensas"] = {v: total(parts, v) for v in VARIANTS}
    write_jsonl(args.amostras_saida, rows)
    write_json(args.saida, result)


def run_generation(args, out: Path) -> tuple[dict, list[dict]]:
    res_path, samples, log = out / "geracao.json", out / "amostras.jsonl", out / "geracao.log"
    cmd = [sys.executable, __file__, "--etapa", "geracao", "--questoes", str(args.questoes),
           "--amostras", str(args.amostras), "--teto", str(args.teto),
           "--saida", str(res_path), "--amostras-saida", str(samples)]
    if args.modelo:
        cmd += ["--modelo", args.modelo]
    code, peak = run_logged(cmd, log)
    if code != 0:
        print(log_tail(log))
        raise SystemExit(f"A geração falhou (registro em {log}).")
    result = json.loads(res_path.read_text(encoding="utf-8"))
    return {**result, "memoria_pico_gb": peak}, read_jsonl(samples)


def summarize_generation(gen: dict, rows: list[dict], teto: int) -> dict:
    n = len(rows)
    every = sorted(r["n_tokens"] for r in rows)
    train = [r["n_tokens"] for r in rows if r["split"] == "train"]
    tokens = sum(t["tokens_gerados"] for t in gen["tempo"].values())
    secs = sum(t["segundos"] for t in gen["tempo"].values())
    return {
        **{k: gen[k] for k in ("gpu", "bf16", "config_treino", "memoria_pico_gb")},
        "respostas": n, "teto": teto, "tokens_por_segundo": tokens / secs if secs else 0.0,
        "acuracia": sum(r["correct"] for r in rows) / n, "formato_ok": sum(r["format_ok"] for r in rows) / n,
        "raciocinio_pt": sum(r["lang"] == "pt" for r in rows) / n,
        "mediana": every[n // 2], "p95": every[int(0.95 * (n - 1))], "tokens_max": every[-1],
        "tokens_medios_treino": sum(train) / len(train),
    }


# 5. Memória ---------------------------------------------------------------------
def try_training(args, out: Path, attempt: int, overrides: dict) -> dict:
    """Roda 2 passos de treino com ``overrides`` num processo filho."""
    name = f"_calibracao_{attempt}"
    run_dir = load_settings(model=args.modelo).runs_dir / name
    shutil.rmtree(run_dir, ignore_errors=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
        yaml.safe_dump(overrides, tmp)
    cmd = [sys.executable, str(SCRIPTS / "04_treinar.py"), "--variante", "D", "--nome", name,
           "--max-passos", "2", "--limite", "16", "--sobrepor", tmp.name]
    if args.modelo:
        cmd += ["--modelo", args.modelo]
    log = out / f"memoria_tentativa_{attempt}.log"
    t0 = time.perf_counter()
    code, peak = run_logged(cmd, log, timeout=args.tempo_tentativa * 60)
    result = {"tentativa": attempt, **overrides["grpo"], "codigo": code, "pico_gb": peak,
              "minutos": round((time.perf_counter() - t0) / 60, 1), "registro": str(log),
              "oom": code != 0 and is_oom(log.read_text(encoding="utf-8", errors="replace"))}
    meta = run_dir / "treino.json"
    if code == 0 and meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        result["segundos_por_passo"] = round(m["horas"] * 3600 / max(1, m["passos"]), 1)
    shutil.rmtree(run_dir, ignore_errors=True)
    Path(tmp.name).unlink(missing_ok=True)
    return result


MEMORY_KEYS = ("vllm_gpu_memory_utilization", "per_device_train_batch_size", "gradient_accumulation_steps",
               "max_completion_length", "vllm_max_model_length")


def calibrate_memory(args, out: Path, length: int, prompt_train_max: int) -> tuple[dict | None, dict | None, list]:
    """(valores escolhidos, resultado da tentativa que coube, todas as tentativas)."""
    attempts = []
    while True:
        for util, batch in MEMORY_CANDIDATES:
            grpo = {**candidate_overrides(util, batch), "max_completion_length": length,
                    "vllm_max_model_length": prompt_train_max + length + MODEL_LEN_MARGIN,
                    "generation_kwargs": {"ignore_eos": True},  # pior caso: todas as respostas no limite
                    "save_strategy": "no", "report_to": "none", "log_completions": False}
            n = len(attempts) + 1
            print(f"  tentativa {n}: vLLM {util:.0%} da GPU, micro-lote {batch}, respostas de {length} tokens ... ",
                  end="", flush=True)
            r = try_training(args, out, n, {"grpo": grpo, "treino": {"epocas": 1}})
            attempts.append(r)
            if r["codigo"] == 0:
                print(f"ok (pico {r['pico_gb']} GB, {r.get('segundos_por_passo', '?')} s/passo)")
                return {k: grpo[k] for k in MEMORY_KEYS}, r, attempts
            print("sem memória" if r["oom"] else f"falhou ({r['codigo']})")
            if not r["oom"]:  # erro que não é de memória: não adianta tentar outros valores
                print(log_tail(Path(r["registro"])))
                return None, None, attempts
        smaller = shorter(length)
        if smaller is None or smaller < args.min_treino:
            return None, None, attempts
        print(f"  nenhum candidato coube; reduzindo as respostas de {length} para {smaller} tokens")
        length = smaller


def estimate_duration(s, cfg: dict, seconds_per_step: float, mean_tokens: float, max_tokens: int) -> dict:
    questions = len(load_questions(s, "train"))
    epochs = cfg["treino"]["epocas"]
    steps = math.ceil(questions * epochs / 8)  # 8 questões por passo
    worst = steps * seconds_per_step / 3600
    # o tempo do passo cresce com os tokens gerados; a escala pelo tamanho médio é aproximada
    return {"questoes": questions, "epocas": epochs, "passos": steps, "horas_pior_caso": worst,
            "horas_estimadas": worst * min(1.0, mean_tokens / max_tokens)}


# Relatório ----------------------------------------------------------------------
def write_markdown(path: Path, rep: dict) -> None:
    g, amb = rep["geracao"], rep["ambiente"]
    lines = ["# Teste rápido e calibração", "",
             f"GPU: {amb['nvidia_smi']}; PyTorch {amb['torch']} (CUDA {amb['torch_cuda']}), "
             f"vLLM {amb['vllm']}, TRL {amb['trl']}.", "",
             "## Geração", "",
             f"{g['respostas']} respostas (teto de {g['teto']} tokens): acurácia {g['acuracia']:.1%}, "
             f"formato correto {g['formato_ok']:.1%}, raciocínio em português {g['raciocinio_pt']:.1%}, "
             f"{g['tokens_por_segundo']:.0f} tokens/s. Tokens por resposta: mediana {g['mediana']}, "
             f"p95 {g['p95']}, máximo {g['tokens_max']}.", "",
             "Fração das respostas que seriam cortadas em cada limite:", "",
             "| Limite | Treino | Validação |", "|---:|---:|---:|",
             *(f"| {v} | {tr:.1%} | {va:.1%} |" for v, (tr, va) in rep["truncamento"].items()),
             "", "## Calibração", "", "| Parâmetro | Valor |", "|---|---|",
             *(f"| `{sec}.{k}` | {v} |" for sec, vals in rep["calibracao"].items() for k, v in vals.items())]
    if rep.get("memoria"):
        lines += ["", "## Tentativas de memória", "",
                  "| # | vLLM | micro-lote | tokens | resultado | pico (GB) | s/passo |",
                  "|---:|---:|---:|---:|---|---:|---:|"]
        for a in rep["memoria"]:
            res = "ok" if a["codigo"] == 0 else ("sem memória" if a["oom"] else f"erro {a['codigo']}")
            lines.append(f"| {a['tentativa']} | {a['vllm_gpu_memory_utilization']} | "
                         f"{a['per_device_train_batch_size']} | {a['max_completion_length']} | {res} | "
                         f"{a['pico_gb']} | {a.get('segundos_por_passo', '-')} |")
    if e := rep.get("estimativa"):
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
    if problems := check_environment(rep["ambiente"]):
        for p in problems:
            print("PROBLEMA:", p)
        raise SystemExit("Corrija o ambiente antes de continuar.")
    if (used := gpu_memory_used_mib()) and used > 2048:
        warn(rep, f"A GPU já tinha {used / 1024:.1f} GB em uso antes do teste; a calibração fica "
                  "conservadora se outro processo estiver ocupando memória.")

    print("\n== 2. Dados e tamanho dos prompts")
    tokenizer = load_tokenizer(s.model_path, s.model_revision)
    rep["prompt_max"] = {}
    for sp in SPLITS:
        qs = load_questions(s, sp)
        rep["prompt_max"][sp] = longest_prompt(tokenizer, qs, cfg["pensamento"])
        print(f"{sp:>10}: {len(qs)} questões; prompt mais longo: {rep['prompt_max'][sp]} tokens")

    print(f"\n== 3. Geração ({args.questoes} questões do treino + {max(1, args.questoes // 2)} da validação, "
          f"{args.amostras} respostas cada, até {args.teto} tokens)")
    gen, rows = run_generation(args, out)
    rep["geracao"] = summarize_generation(gen, rows, args.teto)
    for r in rows[: args.mostrar]:
        print(f"\n--- {r['id']} (gabarito {r['answer']}, lida {r['letter']}, {r['n_tokens']} tokens, "
              f"{r['finish_reason']}; recompensas {r['recompensas']})\n{r['completion'][-1500:]}")
    print("\n" + json.dumps(rep["geracao"], indent=2, ensure_ascii=False))

    print("\n== 4. Tamanho máximo das respostas")
    lengths = {sp: [r["n_tokens"] for r in rows if r["split"] == sp] for sp in ("train", "val")}
    rep["truncamento"] = {v: (truncation_rate(lengths["train"], v), truncation_rate(lengths["val"], v))
                          for v in LADDER if v <= args.teto}
    train_len, train_rate, ok_train = choose_length(lengths["train"], args.teto, args.alvo_treino, args.max_treino)
    eval_len, eval_rate, ok_eval = choose_length(lengths["val"], args.teto, args.alvo_avaliacao)
    eval_len = max(eval_len, train_len)
    print(f"treino: {train_len} tokens ({train_rate:.1%} cortadas); avaliação: {eval_len} tokens "
          f"({truncation_rate(lengths['val'], eval_len):.1%} cortadas)")
    if not ok_train:
        warn(rep, f"Mesmo com {train_len} tokens, {train_rate:.1%} das respostas do treino são cortadas "
                  f"(alvo {args.alvo_treino:.0%}); aumente --max-treino se houver memória e tempo.")
    if not ok_eval:
        warn(rep, f"Na avaliação, {eval_rate:.1%} das respostas passam de {eval_len} tokens "
                  f"(alvo {args.alvo_avaliacao:.0%}); aumente --teto.")
    prompt_train = rep["prompt_max"]["train"]
    # o contexto da avaliação é calculado pelo 03_avaliar.py a partir das questões
    calib = {"avaliacao": {"max_tokens": eval_len},
             "grpo": {"max_completion_length": train_len,
                      "vllm_max_model_length": prompt_train + train_len + MODEL_LEN_MARGIN}}

    memory_ok = True
    if not args.sem_memoria:
        print("\n== 5. Memória (2 passos de treino por tentativa, respostas forçadas ao limite)")
        chosen, result, rep["memoria"] = calibrate_memory(args, out, train_len, prompt_train)
        memory_ok = chosen is not None
        if not memory_ok:
            warn(rep, "Nenhuma configuração de memória funcionou; veja os registros das tentativas.")
        else:
            calib["grpo"].update(chosen)
            if chosen["max_completion_length"] != train_len:
                warn(rep, f"Para caber na memória, as respostas do treino foram limitadas a "
                          f"{chosen['max_completion_length']} tokens (o tamanho pedia {train_len}).")
            if "segundos_por_passo" in result:
                e = rep["estimativa"] = estimate_duration(s, cfg, result["segundos_por_passo"],
                                                          rep["geracao"]["tokens_medios_treino"],
                                                          chosen["max_completion_length"])
                print(f"Estimativa por treino: até {e['horas_pior_caso']:.1f} h (pior caso), cerca de "
                      f"{e['horas_estimadas']:.1f} h")
    rep["calibracao"] = calib

    if not args.nao_gravar:
        path = calibration_path(s.config_path)
        write_calibration(path, calib, [f"GPU: {rep['ambiente']['nvidia_smi']}", f"Relatório: {out / 'relatorio.md'}"])
        print(f"\nCalibração gravada em {path}")
    write_json(out / "relatorio.json", rep)
    write_markdown(out / "relatorio.md", rep)
    print(f"Relatório em {out / 'relatorio.md'}")
    if not memory_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
