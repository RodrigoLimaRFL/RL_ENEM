#!/usr/bin/env python
"""Treino GRPO com LoRA (TRL) numa variante de recompensa.

    python scripts/04_treinar.py --variante A
    python scripts/04_treinar.py --variante D --nome grpo_D_s2 --semente 2
    python scripts/04_treinar.py --variante A --max-passos 5 --limite 40   # ensaio curto
    python scripts/04_treinar.py --variante A --retomar treinos/grpo_A/checkpoint-50

Variantes (src/rl_enem/rl/rewards.py): A = acerto; B = A + formato;
C = B − comprimento; D = C + raciocínio em português.

O treino usa a partição ``train`` com uma cópia por época (treino.epocas no
YAML), cada uma com as questões em outra ordem e as alternativas embaralhadas
de outro jeito, para evitar viés de posição. As cópias ficam em sequência
(``shuffle_dataset: false``), de modo que cada questão aparece uma vez por
época. Hiperparâmetros: seções ``grpo`` e ``lora`` do YAML; o
``vllm_max_model_length`` é aumentado, se preciso, para caber o prompt mais
longo mais ``max_completion_length``.

Saídas em TREINOS_DIR/<nome>/: checkpoints (adaptadores LoRA) a cada
grpo.save_steps passos, o adaptador final em ``final/``, ``treino.json``
(configuração, versões, tempo), ``historico.jsonl`` (métricas por passo) e
``curvas_treino.png``. Para escolher o checkpoint pela validação:
``python scripts/03_avaliar.py checkpoints TREINOS_DIR/<nome>``.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import yaml

from rl_enem.rl.calibration import deep_merge
from rl_enem.rl.config import load_config, load_settings
from rl_enem.rl.data import dataset_commit, load_split, model_commit
from rl_enem.rl.generation import MODEL_LEN_MARGIN, load_tokenizer
from rl_enem.rl.prompt import make_item, render
from rl_enem.rl.rewards import VARIANTS, RewardConfig, trl_reward_funcs


def build_dataset(questions: list[dict], tokenizer, epochs: int, seed: int, thinking: bool):
    """Uma cópia do treino por época, cada uma em outra ordem e com as alternativas embaralhadas."""
    from datasets import Dataset

    rows = []
    for epoch in range(epochs):
        rng = random.Random(seed * 1000 + epoch)
        for q in rng.sample(questions, len(questions)):
            it = make_item(q, rng)
            rows.append({"prompt": render(tokenizer, it, thinking), "answer": it.answer,
                         "n_alternatives": len(it.alternatives), "id": q["id"], "epoch": epoch})
    return Dataset.from_list(rows)


def plot_history(history: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logs = [h for h in history if "reward" in h]
    if not logs:
        return
    steps = [h["step"] for h in logs]
    panels = [
        ("Recompensa", [k for k in logs[0] if k.startswith("rewards/") and k.endswith("/mean")] + ["reward"]),
        ("Tamanho das respostas (tokens)", ["completions/mean_length"]),
        ("Respostas truncadas (fração)", ["completions/clipped_ratio"]),
        ("Grupos sem variação de recompensa", ["frac_reward_zero_std"]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (title, keys) in zip(axes.flat, panels):
        for k in keys:
            if any(k in h for h in logs):
                ax.plot(steps, [h.get(k) for h in logs], label=k.replace("rewards/", "").replace("/mean", ""))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("passo")
        ax.grid(alpha=0.3)
        if len(keys) > 1:
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variante", required=True, choices=VARIANTS)
    ap.add_argument("--nome", help="padrão: grpo_<variante>")
    ap.add_argument("--semente", type=int, help="sobrepõe semente do YAML")
    ap.add_argument("--modelo", help="sobrepõe MODELO do .env")
    ap.add_argument("--max-passos", type=int, help="interrompe após N passos (ensaio)")
    ap.add_argument("--limite", type=int, help="usa só N questões do treino")
    ap.add_argument("--retomar", help="checkpoint para retomar o treino")
    ap.add_argument("--sobrepor", help="YAML aplicado por cima da configuração (usado na calibração)")
    args = ap.parse_args()

    s = load_settings(model=args.modelo)
    cfg = load_config(s.config_path)
    if cfg.get("_calibracao"):
        print(f"Usando a calibração de {cfg['_calibracao']}")
    if args.sobrepor:
        cfg = deep_merge(cfg, yaml.safe_load(Path(args.sobrepor).read_text(encoding="utf-8")))
    seed = args.semente if args.semente is not None else cfg["semente"]
    name = args.nome or f"grpo_{args.variante}"
    out = s.runs_dir / name
    if out.exists() and any(out.glob("checkpoint-*")) and not args.retomar:
        raise SystemExit(f"{out} já tem checkpoints; use --retomar ou outro --nome")
    out.mkdir(parents=True, exist_ok=True)

    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = load_tokenizer(s.model_path, s.model_revision)
    questions = load_split(s.dataset, "train", s.dataset_revision, s.hf_token)
    limit = args.limite or cfg["treino"]["limite_questoes"]
    if limit:
        questions = random.Random(seed).sample(questions, min(limit, len(questions)))
    dataset = build_dataset(questions, tokenizer, cfg["treino"]["epocas"], seed, cfg["pensamento"])

    grpo = dict(cfg["grpo"])
    if args.max_passos:
        grpo["max_steps"] = args.max_passos
    grpo.setdefault("shuffle_dataset", False)  # as épocas já vêm embaralhadas, em sequência
    if s.model_path == s.model and s.model_revision:  # modelo não baixado: fixa o commit no Hub
        grpo["model_init_kwargs"] = {**(grpo.get("model_init_kwargs") or {}), "revision": s.model_revision}
    # o vLLM corta em silêncio o que passa do contexto; garante prompt mais longo + resposta
    prompt_max = max(len(ids) for ids in tokenizer(dataset["prompt"])["input_ids"])
    needed = prompt_max + grpo["max_completion_length"] + MODEL_LEN_MARGIN
    if grpo.get("use_vllm") and (grpo.get("vllm_max_model_length") or 0) < needed:
        print(f"vllm_max_model_length: {grpo.get('vllm_max_model_length')} -> {needed} "
              f"(prompt mais longo: {prompt_max} tokens)")
        grpo["vllm_max_model_length"] = needed
    training_args = GRPOConfig(output_dir=str(out), run_name=name, seed=seed, **grpo)
    rcfg = RewardConfig.from_config(cfg, grpo["max_completion_length"], cfg["pensamento"])
    trainer = GRPOTrainer(
        model=s.model_path,
        reward_funcs=trl_reward_funcs(args.variante, rcfg),
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(**cfg["lora"]),
    )

    meta = {
        "nome": name, "variante": args.variante, "semente": seed, "modelo": s.model,
        "modelo_revisao": s.model_revision, "dataset": s.dataset, "dataset_revisao": s.dataset_revision,
        "modelo_commit": model_commit(s.model_dir, s.model_revision),
        "dataset_commit": dataset_commit(s.dataset, s.dataset_revision, s.hf_token),
        "questoes": len(questions), "linhas_treino": len(dataset), "prompt_max": prompt_max,
        "config": cfg, "grpo_efetivo": grpo,
        "inicio": datetime.now().isoformat(timespec="seconds"),
        "versoes": {p: md.version(p) for p in ("torch", "vllm", "trl", "peft", "transformers")},
    }
    try:
        meta["git"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                     text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        meta["git"] = None
    (out / "treino.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Treino {name}: variante {args.variante}, {len(questions)} questões × "
          f"{cfg['treino']['epocas']} épocas = {len(dataset)} prompts")

    t0 = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=args.retomar)
    finally:  # salva o histórico mesmo se o treino for interrompido
        history = trainer.state.log_history
        with (out / "historico.jsonl").open("w", encoding="utf-8") as f:
            for h in history:
                f.write(json.dumps(h, ensure_ascii=False) + "\n")
        plot_history(history, out / "curvas_treino.png")
    trainer.save_model(str(out / "final"))
    tokenizer.save_pretrained(str(out / "final"))
    meta.update(fim=datetime.now().isoformat(timespec="seconds"), horas=(time.perf_counter() - t0) / 3600,
                passos=trainer.state.global_step)
    (out / "treino.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Adaptador final em {out / 'final'} ({meta['horas']:.1f} h, {meta['passos']} passos)")


if __name__ == "__main__":
    main()
