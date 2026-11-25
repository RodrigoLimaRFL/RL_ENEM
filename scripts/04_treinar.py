#!/usr/bin/env python
"""Treino GRPO com LoRA (TRL) numa variante de recompensa.

    python 04_treinar.py --variante A
    python 04_treinar.py --variante D --nome grpo_D_s2 --semente 2
    python 04_treinar.py --variante A --max-passos 5 --limite 40   # ensaio curto
    python 04_treinar.py --variante A --retomar treinos/grpo_A/checkpoint-50

Variantes (enem_rl/rewards.py): A = acerto; B = A + formato;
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
``python 03_avaliar.py checkpoints TREINOS_DIR/<nome>``.
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import datetime
from pathlib import Path

import yaml

from enem_rl.calibration import deep_merge
from enem_rl.config import load_config, load_settings, provenance, resolve
from enem_rl.data import load_questions, write_json, write_jsonl
from enem_rl.generation import MODEL_LEN_MARGIN, load_tokenizer
from enem_rl.prompt import make_item, render
from enem_rl.report import plot_training
from enem_rl.rewards import VARIANTS, RewardConfig, trl_reward_funcs
from enem_rl.selection import read_ids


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


def choose_questions(questions: list[dict], treino: dict) -> list[dict]:
    """Aplica ``treino.selecao`` (só essas questões) e ``treino.excluir`` (tira essas)."""
    if path := treino.get("selecao"):
        ids = read_ids(resolve(path))
        missing = ids - {q["id"] for q in questions}
        if missing:
            raise SystemExit(f"{len(missing)} ids de {path} não estão no treino (dataset de outra versão?): "
                             f"{sorted(missing)[:5]}")
        questions = [q for q in questions if q["id"] in ids]
        print(f"Seleção {path}: {len(questions)} questões")
    if path := treino.get("excluir"):
        ids = read_ids(resolve(path))
        before = len(questions)
        questions = [q for q in questions if q["id"] not in ids]
        print(f"Exclusão {path}: {before - len(questions)} questões removidas")
    if not questions:
        raise SystemExit("nenhuma questão de treino depois da seleção e da exclusão")
    return questions


def grpo_settings(cfg: dict, s, max_steps: int | None, prompt_max: int) -> dict:
    """Seção ``grpo`` do YAML com os ajustes que dependem da execução."""
    grpo = dict(cfg["grpo"])
    if max_steps:
        grpo["max_steps"] = max_steps
    grpo.setdefault("shuffle_dataset", False)  # as épocas já vêm embaralhadas, em sequência
    if s.model_path == s.model and s.model_revision:  # modelo não baixado: fixa o commit no Hub
        grpo["model_init_kwargs"] = {**(grpo.get("model_init_kwargs") or {}), "revision": s.model_revision}
    # o vLLM corta em silêncio o que passa do contexto: garante prompt mais longo + resposta
    needed = prompt_max + grpo["max_completion_length"] + MODEL_LEN_MARGIN
    if grpo.get("use_vllm") and (grpo.get("vllm_max_model_length") or 0) < needed:
        print(f"vllm_max_model_length: {grpo.get('vllm_max_model_length')} -> {needed} "
              f"(prompt mais longo: {prompt_max} tokens)")
        grpo["vllm_max_model_length"] = needed
    return grpo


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
    if args.sobrepor:
        cfg = deep_merge(cfg, yaml.safe_load(Path(args.sobrepor).read_text(encoding="utf-8")))
    seed = cfg["semente"] if args.semente is None else args.semente
    name = args.nome or f"grpo_{args.variante}"
    out = s.runs_dir / name
    if any(out.glob("checkpoint-*")) and not args.retomar:
        raise SystemExit(f"{out} já tem checkpoints; use --retomar ou outro --nome")
    out.mkdir(parents=True, exist_ok=True)

    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = load_tokenizer(s.model_path, s.model_revision)
    questions = choose_questions(load_questions(s, "train"), cfg["treino"])
    if limit := args.limite or cfg["treino"]["limite_questoes"]:
        questions = random.Random(seed).sample(questions, min(limit, len(questions)))
    epochs = cfg["treino"]["epocas"]
    dataset = build_dataset(questions, tokenizer, epochs, seed, cfg["pensamento"])
    # list(): no datasets 5.x, dataset["prompt"] é uma coluna preguiçosa, que o tokenizador recusa
    prompt_max = max(len(ids) for ids in tokenizer(list(dataset["prompt"]))["input_ids"])
    grpo = grpo_settings(cfg, s, args.max_passos, prompt_max)

    trainer = GRPOTrainer(
        model=s.model_path,
        reward_funcs=trl_reward_funcs(args.variante, RewardConfig.from_config(
            cfg, grpo["max_completion_length"], cfg["pensamento"])),
        args=GRPOConfig(output_dir=str(out), run_name=name, seed=seed, **grpo),
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(**cfg["lora"]),
    )

    meta = {
        "nome": name, "variante": args.variante, "semente": seed, "modelo": s.model,
        "modelo_revisao": s.model_revision, "dataset": s.dataset, "dataset_revisao": s.dataset_revision,
        "questoes": len(questions), "linhas_treino": len(dataset), "prompt_max": prompt_max,
        "config": cfg, "grpo_efetivo": grpo, "inicio": datetime.now().isoformat(timespec="seconds"),
        **provenance(s),
    }
    write_json(out / "treino.json", meta)
    print(f"Treino {name}: variante {args.variante}, {len(questions)} questões × {epochs} épocas = "
          f"{len(dataset)} prompts")

    t0 = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=args.retomar)
    finally:  # salva o histórico mesmo se o treino for interrompido
        write_jsonl(out / "historico.jsonl", trainer.state.log_history)
        plot_training(trainer.state.log_history, out / "curvas_treino.png")
    trainer.save_model(str(out / "final"))
    tokenizer.save_pretrained(str(out / "final"))
    meta.update(fim=datetime.now().isoformat(timespec="seconds"), horas=(time.perf_counter() - t0) / 3600,
                passos=trainer.state.global_step)
    write_json(out / "treino.json", meta)
    print(f"Adaptador final em {out / 'final'} ({meta['horas']:.1f} h, {meta['passos']} passos)")


if __name__ == "__main__":
    main()
