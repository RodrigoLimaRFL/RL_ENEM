#!/usr/bin/env python
"""Avaliação: gera as respostas, salva os dados crus e produz tabelas e gráficos.

    # modelo-base (linha de base), partições do YAML (val, test, test_clean)
    python scripts/03_avaliar.py avaliar --nome base

    # modelo treinado: adaptador LoRA salvo pelo 04_treinar.py
    python scripts/03_avaliar.py avaliar --nome grpo_A --adaptador treinos/grpo_A/final

    # parada antecipada: acurácia na validação de cada checkpoint de um treino
    python scripts/03_avaliar.py checkpoints treinos/grpo_A

    # testes pareados entre duas avaliações (B − A)
    python scripts/03_avaliar.py comparar resultados/base resultados/grpo_A

    # refaz tabelas e gráficos a partir de amostras.jsonl
    python scripts/03_avaliar.py relatorio resultados/base

Saídas em RESULTADOS_DIR/<nome>/ (estrutura em src/rl_enem/rl/report.py).
Cada questão recebe K amostras (avaliacao.amostras no YAML) com a amostragem
recomendada para o Qwen3; dessas saem a acurácia média (estimativa da resposta
única), maj@K e pass@K. As alternativas ficam na ordem original da prova.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from rl_enem.rl.config import load_config, load_settings
from rl_enem.rl.data import dataset_commit, load_split, model_commit
from rl_enem.rl.report import compare, per_question, summarize, write_report


def _versions() -> dict:
    out = {}
    for pkg in ("vllm", "torch", "transformers", "peft", "trl"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    try:
        out["git"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                    text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        out["git"] = None
    return out


def _lora_rank(adapter: str | None, cfg: dict) -> int | None:
    if not adapter:
        return None
    path = Path(adapter) / "adapter_config.json"
    return json.loads(path.read_text(encoding="utf-8"))["r"] if path.exists() else cfg["lora"]["r"]


def _revisions(s) -> dict:
    """Commits de fato usados (registrados mesmo com MODELO_REVISAO/DATASET_REVISAO vazios)."""
    return {"modelo_commit": model_commit(s.model_dir, s.model_revision),
            "dataset_commit": dataset_commit(s.dataset, s.dataset_revision, s.hf_token)}


def cmd_avaliar(args, s, cfg) -> None:
    from rl_enem.rl.generation import (Adapter, generate, load_tokenizer, longest_prompt, make_llm, model_len,
                                       sampling_params)

    ev = cfg["avaliacao"]
    k = args.amostras or ev["amostras"]
    max_tokens = args.max_tokens or ev["max_tokens"]
    splits = args.particoes or ev["particoes"]
    run_dir = s.results_dir / args.nome
    if (run_dir / "amostras.jsonl").exists() and not args.sobrescrever:
        raise SystemExit(f"{run_dir} já tem amostras; use --sobrescrever ou outro --nome")
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "nome": args.nome, "modelo": s.model, "modelo_revisao": s.model_revision,
        "adaptador": args.adaptador, "dataset": s.dataset, "dataset_revisao": s.dataset_revision,
        "particoes": splits, "amostras": k, "max_tokens": max_tokens, "pensamento": cfg["pensamento"],
        "amostragem": {x: ev[x] for x in ("temperature", "top_p", "top_k", "min_p")},
        "semente": cfg["semente"], "limite": args.limite, "calibracao": cfg.get("_calibracao"),
        "inicio": datetime.now().isoformat(timespec="seconds"),
        "versoes": _versions(), **_revisions(s),
    }
    if args.adaptador and not (Path(args.adaptador) / "adapter_config.json").exists():
        raise SystemExit(f"{args.adaptador} não tem adapter_config.json")
    tokenizer = load_tokenizer(s.model_path, s.model_revision)
    questions = {}
    for split in splits:
        qs = load_split(s.dataset, split, s.dataset_revision, s.hf_token)
        questions[split] = qs[: args.limite] if args.limite else qs
    context = model_len(max(longest_prompt(tokenizer, qs, cfg["pensamento"]) for qs in questions.values()),
                        max_tokens)
    config["max_model_len"] = context
    llm = make_llm(s.model_path, ev, cfg["semente"], s.model_revision, _lora_rank(args.adaptador, cfg), context)
    adapter = Adapter("adaptador", args.adaptador, 1) if args.adaptador else None
    params = sampling_params(ev, k, max_tokens, cfg["semente"])

    timing = {}
    with (run_dir / "amostras.jsonl").open("w", encoding="utf-8") as f:
        for split, qs in questions.items():
            rows, stats = generate(llm, tokenizer, qs, split, params, cfg["pensamento"], adapter, run=args.nome)
            timing[split] = stats
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{split}: {len(qs)} questões, {stats['tokens_por_segundo']:.0f} tokens/s")
    config["tempo"] = timing
    config["fim"] = datetime.now().isoformat(timespec="seconds")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    tables = write_report(run_dir)
    print(tables["resumo"].to_string(index=False))
    print(f"\nResultados em {run_dir}")


def cmd_checkpoints(args, s, cfg) -> None:
    """Avalia todos os checkpoints de um treino num só motor vLLM (um LoRA por vez)."""
    import pandas as pd

    from rl_enem.rl.generation import (Adapter, generate, load_tokenizer, longest_prompt, make_llm, model_len,
                                       sampling_params)

    train_dir = Path(args.treino)
    ckpts = sorted((p for p in train_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()),
                   key=lambda p: int(re.search(r"(\d+)$", p.name).group(1)))
    if (train_dir / "final" / "adapter_config.json").exists():
        ckpts.append(train_dir / "final")
    if not ckpts:
        raise SystemExit(f"nenhum checkpoint com adaptador em {train_dir}")
    ev, cc = cfg["avaliacao"], cfg["checkpoints"]
    k = args.amostras or cc["amostras"]
    max_tokens = args.max_tokens or ev["max_tokens"]
    split = cc["particao"]
    qs = load_split(s.dataset, split, s.dataset_revision, s.hf_token)
    if args.limite:
        qs = qs[: args.limite]
    out = s.results_dir / f"checkpoints_{train_dir.name}"
    out.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(s.model_path, s.model_revision)
    context = model_len(longest_prompt(tokenizer, qs, cfg["pensamento"]), max_tokens)
    llm = make_llm(s.model_path, ev, cfg["semente"], s.model_revision, _lora_rank(str(ckpts[0]), cfg), context)
    params = sampling_params(ev, k, max_tokens, cfg["semente"])
    rows = []
    with (out / "amostras.jsonl").open("w", encoding="utf-8") as f:
        for uid, ck in enumerate(ckpts, start=1):
            samples, _ = generate(llm, tokenizer, qs, split, params, cfg["pensamento"],
                                  Adapter(ck.name, str(ck), uid), run=ck.name)
            for r in samples:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            res = summarize(per_question(pd.DataFrame(samples)), ["split"]).iloc[0]
            step = int(re.search(r"(\d+)$", ck.name).group(1)) if ck.name != "final" else None
            rows.append({"checkpoint": ck.name, "passo": step, **res.to_dict()})
            print(f"{ck.name}: acurácia {res['acuracia']:.3f} [{res['ic_inf']:.3f}, {res['ic_sup']:.3f}]")
    table = pd.DataFrame(rows)
    table.to_csv(out / "por_checkpoint.csv", index=False)
    best = table.loc[table["acuracia"].idxmax()]
    (out / "melhor.json").write_text(json.dumps({"checkpoint": best["checkpoint"], "caminho": str(train_dir / best["checkpoint"]),
                                                 "acuracia": best["acuracia"]}, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = table.dropna(subset=["passo"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(t["passo"], t["acuracia"], yerr=[t["acuracia"] - t["ic_inf"], t["ic_sup"] - t["acuracia"]],
                marker="o", capsize=3)
    ax.set_xlabel("passo de treino")
    ax.set_ylabel(f"acurácia em {split} (avg@{k}, IC 95%)")
    ax.set_title(f"Checkpoints de {train_dir.name}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "acuracia_por_checkpoint.png", dpi=150)
    plt.close(fig)
    print(f"\nMelhor: {best['checkpoint']} ({best['acuracia']:.3f}). Resultados em {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("avaliar", help="gera respostas e relatório")
    a.add_argument("--nome", required=True, help="pasta em RESULTADOS_DIR")
    a.add_argument("--adaptador", help="pasta de um adaptador LoRA")
    a.add_argument("--modelo", help="sobrepõe MODELO do .env")
    a.add_argument("--particoes", nargs="+", choices=["train", "val", "test", "test_clean"])
    a.add_argument("--amostras", type=int)
    a.add_argument("--max-tokens", type=int)
    a.add_argument("--limite", type=int, help="só as N primeiras questões de cada partição")
    a.add_argument("--sobrescrever", action="store_true")

    c = sub.add_parser("checkpoints", help="acurácia na validação de cada checkpoint")
    c.add_argument("treino", help="pasta do treino (TREINOS_DIR/<nome>)")
    c.add_argument("--modelo")
    c.add_argument("--amostras", type=int)
    c.add_argument("--max-tokens", type=int)
    c.add_argument("--limite", type=int)

    p = sub.add_parser("comparar", help="testes pareados entre duas avaliações (B − A)")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--saida", help="padrão: RESULTADOS_DIR/comparacao_<a>_vs_<b>")

    r = sub.add_parser("relatorio", help="refaz tabelas e gráficos de uma avaliação")
    r.add_argument("pasta")

    args = ap.parse_args()
    s = load_settings(model=getattr(args, "modelo", None))
    if args.cmd == "relatorio":
        print(write_report(Path(args.pasta))["resumo"].to_string(index=False))
        return
    if args.cmd == "comparar":
        out = Path(args.saida) if args.saida else s.results_dir / f"comparacao_{Path(args.a).name}_vs_{Path(args.b).name}"
        print(compare(Path(args.a), Path(args.b), out).to_string(index=False))
        print(f"\nResultados em {out}")
        return
    cfg = load_config(s.config_path)
    if cfg.get("_calibracao"):
        print(f"Usando a calibração de {cfg['_calibracao']}")
    {"avaliar": cmd_avaliar, "checkpoints": cmd_checkpoints}[args.cmd](args, s, cfg)


if __name__ == "__main__":
    main()
