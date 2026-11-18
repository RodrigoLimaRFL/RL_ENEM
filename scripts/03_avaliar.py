#!/usr/bin/env python
"""Avaliação: gera as respostas, salva os dados crus e produz tabelas e gráficos.

    # modelo-base (linha de base), partições do YAML (val, test, test_clean)
    python 03_avaliar.py avaliar --nome base

    # modelo treinado: adaptador LoRA salvo pelo 04_treinar.py
    python 03_avaliar.py avaliar --nome grpo_A --adaptador treinos/grpo_A/final

    # parada antecipada: acurácia na validação de cada checkpoint de um treino
    python 03_avaliar.py checkpoints treinos/grpo_A

    # testes pareados entre duas avaliações (B − A)
    python 03_avaliar.py comparar resultados/base resultados/grpo_A

    # refaz tabelas e gráficos a partir de amostras.jsonl
    python 03_avaliar.py relatorio resultados/base

Saídas em RESULTADOS_DIR/<nome>/ (estrutura em enem_rl/report.py).
Cada questão recebe K amostras (avaliacao.amostras no YAML) com a amostragem
recomendada para o Qwen3; dessas saem a acurácia média (estimativa da resposta
única), maj@K e pass@K. As alternativas ficam na ordem original da prova.
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

from enem_rl.config import load_config, load_settings, provenance
from enem_rl.data import load_questions, write_json, write_jsonl
from enem_rl.generation import Adapter, adapter_rank, generate, open_engine, sampling_params
from enem_rl.report import compare, per_question, plot_checkpoints, summarize, write_report


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def cmd_avaliar(args, s, cfg) -> None:
    ev = cfg["avaliacao"]
    k = args.amostras or ev["amostras"]
    max_tokens = args.max_tokens or ev["max_tokens"]
    run_dir = s.results_dir / args.nome
    if (run_dir / "amostras.jsonl").exists() and not args.sobrescrever:
        raise SystemExit(f"{run_dir} já tem amostras; use --sobrescrever ou outro --nome")
    rank = adapter_rank(args.adaptador) if args.adaptador else None
    run_dir.mkdir(parents=True, exist_ok=True)

    questions = {sp: load_questions(s, sp, args.limite) for sp in args.particoes or ev["particoes"]}
    llm, tokenizer, context = open_engine(s, cfg, list(questions.values()), max_tokens, rank)
    adapter = Adapter("adaptador", args.adaptador, 1) if args.adaptador else None
    params = sampling_params(ev, k, max_tokens, cfg["semente"])
    config = {
        "nome": args.nome, "modelo": s.model, "modelo_revisao": s.model_revision, "adaptador": args.adaptador,
        "dataset": s.dataset, "dataset_revisao": s.dataset_revision, "particoes": list(questions),
        "amostras": k, "max_tokens": max_tokens, "max_model_len": context, "pensamento": cfg["pensamento"],
        "amostragem": {x: ev[x] for x in ("temperature", "top_p", "top_k", "min_p")},
        "semente": cfg["semente"], "limite": args.limite, "calibracao": cfg.get("_calibracao"),
        "inicio": now(), **provenance(s), "tempo": {},
    }

    (run_dir / "amostras.jsonl").unlink(missing_ok=True)
    for split, qs in questions.items():
        rows, config["tempo"][split] = generate(llm, tokenizer, qs, split, params, cfg["pensamento"], adapter,
                                                run=args.nome)
        write_jsonl(run_dir / "amostras.jsonl", rows, mode="a")
        print(f"{split}: {len(qs)} questões, {config['tempo'][split]['tokens_por_segundo']:.0f} tokens/s")
    config["fim"] = now()
    write_json(run_dir / "config.json", config)

    print(write_report(run_dir)["resumo"].to_string(index=False))
    print(f"\nResultados em {run_dir}")


def _step(path: Path) -> int | None:
    m = re.search(r"checkpoint-(\d+)$", path.name)
    return int(m.group(1)) if m else None


def cmd_checkpoints(args, s, cfg) -> None:
    """Avalia todos os checkpoints de um treino num só motor vLLM (um LoRA por vez)."""
    import pandas as pd

    train_dir = Path(args.treino)
    ckpts = sorted((p for p in train_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()), key=_step)
    if (train_dir / "final" / "adapter_config.json").exists():
        ckpts.append(train_dir / "final")
    if not ckpts:
        raise SystemExit(f"nenhum checkpoint com adaptador em {train_dir}")
    ev, cc = cfg["avaliacao"], cfg["checkpoints"]
    k = args.amostras or cc["amostras"]
    max_tokens = args.max_tokens or ev["max_tokens"]
    split = cc["particao"]
    qs = load_questions(s, split, args.limite)
    out = s.results_dir / f"checkpoints_{train_dir.name}"
    out.mkdir(parents=True, exist_ok=True)

    llm, tokenizer, _ = open_engine(s, cfg, [qs], max_tokens, adapter_rank(ckpts[0]))
    params = sampling_params(ev, k, max_tokens, cfg["semente"])
    (out / "amostras.jsonl").unlink(missing_ok=True)
    rows = []
    for uid, ck in enumerate(ckpts, start=1):
        samples, _ = generate(llm, tokenizer, qs, split, params, cfg["pensamento"], Adapter(ck.name, str(ck), uid),
                              run=ck.name)
        write_jsonl(out / "amostras.jsonl", samples, mode="a")
        res = summarize(per_question(pd.DataFrame(samples)), ["split"]).iloc[0]
        rows.append({"checkpoint": ck.name, "passo": _step(ck), **res.to_dict()})
        print(f"{ck.name}: acurácia {res['acuracia']:.3f} [{res['ic_inf']:.3f}, {res['ic_sup']:.3f}]")

    table = pd.DataFrame(rows)
    table.to_csv(out / "por_checkpoint.csv", index=False)
    best = table.loc[table["acuracia"].idxmax()]
    write_json(out / "melhor.json", {"checkpoint": best["checkpoint"], "acuracia": best["acuracia"],
                                     "caminho": str((train_dir / best["checkpoint"]).resolve())})
    plot_checkpoints(table, out / "acuracia_por_checkpoint.png", f"Checkpoints de {train_dir.name}",
                     f"acurácia em {split} (avg@{k}, IC 95%)")
    print(f"\nMelhor: {best['checkpoint']} ({best['acuracia']:.3f}). Resultados em {out}")


def cmd_comparar(args, s) -> None:
    a, b = Path(args.a), Path(args.b)
    out = Path(args.saida) if args.saida else s.results_dir / f"comparacao_{a.name}_vs_{b.name}"
    print(compare(a, b, out).to_string(index=False))
    print(f"\nResultados em {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("avaliar", help="gera respostas e relatório")
    a.add_argument("--nome", required=True, help="pasta em RESULTADOS_DIR")
    a.add_argument("--adaptador", help="pasta de um adaptador LoRA")
    a.add_argument("--particoes", nargs="+", choices=["train", "val", "test", "test_clean"])
    a.add_argument("--sobrescrever", action="store_true")

    c = sub.add_parser("checkpoints", help="acurácia na validação de cada checkpoint")
    c.add_argument("treino", help="pasta do treino (TREINOS_DIR/<nome>)")

    for sp in (a, c):
        sp.add_argument("--modelo", help="sobrepõe MODELO do .env")
        sp.add_argument("--amostras", type=int)
        sp.add_argument("--max-tokens", type=int)
        sp.add_argument("--limite", type=int, help="só as N primeiras questões de cada partição")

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
    elif args.cmd == "comparar":
        cmd_comparar(args, s)
    else:
        {"avaliar": cmd_avaliar, "checkpoints": cmd_checkpoints}[args.cmd](args, s, load_config(s.config_path))


if __name__ == "__main__":
    main()
