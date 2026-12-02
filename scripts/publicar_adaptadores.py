#!/usr/bin/env python
"""Monta e publica no Hugging Face os adaptadores LoRA dos dois experimentos.

    python publicar_adaptadores.py --exp1 treinos --exp2 ../rl_enem_20261130/rl_enem_20261130/treinos \
        --res1 resultados --res2 ../rl_enem_20261130/rl_enem_20261130/resultados \
        --saida /tmp/hub --repo RodrigoLimaRFL/rl-enem-qwen3-14b-grpo-lora [--enviar]

Cada checkpoint vira uma subpasta do repositório
(experimento1/grpo_A/final, experimento2/grpo_sel_A/checkpoint-25, ...), para que
quem usa baixe só a subpasta que quer (``PeftModel.from_pretrained(..., subfolder=...)``).
O ``adapter_config.json`` aponta para o modelo-base no Hub, e não para o caminho
do servidor onde o treino rodou. Ficam de fora ``training_args.bin`` (pickle) e
o README genérico gerado pela PEFT.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

BASE = "Qwen/Qwen3-14B"
COPIAR = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "trainer_state.json")


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)  # sem duplicar os 257 MB de cada adaptador
    except OSError:
        shutil.copy2(src, dst)


def montar_checkpoint(src: Path, dst: Path) -> None:
    cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = BASE
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    _link(src / "adapter_model.safetensors", dst / "adapter_model.safetensors")
    for nome in COPIAR:
        if (src / nome).exists():
            _link(src / nome, dst / nome)


def acuracia_validacao(res: Path, nome: str) -> dict[str, float]:
    """Acurácia na validação (4 amostras por questão) de cada checkpoint avaliado."""
    f = res / f"checkpoints_{nome}" / "por_checkpoint.csv"
    if not f.exists():
        return {}
    return {r["checkpoint"]: float(r["acuracia"]) for r in csv.DictReader(f.open(encoding="utf-8"))}


def escolhido(res: Path, nome: str) -> str | None:
    f = res / f"checkpoints_{nome}" / "melhor.json"
    return Path(json.loads(f.read_text(encoding="utf-8"))["caminho"]).name if f.exists() else None


def avaliacao_final(res: Path, nome: str) -> dict[str, float]:
    f = res / nome / "tabelas" / "resumo.csv"
    if not f.exists():
        return {}
    return {r["split"]: float(r["acuracia"]) for r in csv.DictReader(f.open(encoding="utf-8"))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp1", type=Path, required=True, help="pasta treinos/ do primeiro experimento")
    ap.add_argument("--exp2", type=Path, required=True, help="pasta treinos/ do segundo experimento")
    ap.add_argument("--res1", type=Path, required=True, help="pasta resultados/ do primeiro experimento")
    ap.add_argument("--res2", type=Path, required=True, help="pasta resultados/ do segundo experimento")
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--repo", default="RodrigoLimaRFL/rl-enem-qwen3-14b-grpo-lora")
    ap.add_argument("--publico", action="store_true", help="cria o repositório público (padrão: privado)")
    ap.add_argument("--enviar", action="store_true", help="envia ao Hub depois de montar")
    args = ap.parse_args()

    linhas = []  # (experimento, variante, checkpoint, subpasta, val, escolhido)
    for exp, raiz, res, prefixo in (("experimento1", args.exp1, args.res1, "grpo_"),
                                    ("experimento2", args.exp2, args.res2, "grpo_sel_")):
        for v in "ABCD":
            nome = f"{prefixo}{v}"
            val, best = acuracia_validacao(res, nome), escolhido(res, nome)
            ckpts = sorted((p for p in (raiz / nome).glob("checkpoint-*") if p.is_dir()),
                           key=lambda p: int(p.name.split("-")[1]))
            for src in [*ckpts, raiz / nome / "final"]:
                if not (src / "adapter_model.safetensors").exists():
                    continue
                sub = f"{exp}/{nome}/{src.name}"
                montar_checkpoint(src, args.saida / sub)
                linhas.append((exp, v, src.name, sub, val.get(src.name), src.name == best))

    def pct(x: float | None) -> str:
        return "-" if x is None else f"{x:.1%}".replace(".", ",")

    tabela = "\n".join(f"| {e[-1]} | {v} | `{c}` | `{s}` | {pct(a)} | {'sim' if b else ''} |"
                       for e, v, c, s, a, b in linhas)
    finais = []
    for exp, res, prefixo in (("1", args.res1, "grpo_"), ("2", args.res2, "grpo_sel_")):
        base = avaliacao_final(res, "base")
        finais.append(f"| {exp} | base | - | {pct(base.get('val'))} | {pct(base.get('test'))} | "
                      f"{pct(base.get('test_clean'))} |")
        for v in "ABCD":
            r = avaliacao_final(res, f"{prefixo}{v}")
            if r:
                finais.append(f"| {exp} | {v} | `{escolhido(res, f'{prefixo}{v}')}` | {pct(r['val'])} | "
                              f"{pct(r['test'])} | {pct(r['test_clean'])} |")

    exemplo = next(s for e, _, _, s, _, b in linhas if b and e == "experimento2")
    readme = README.format(repo=args.repo, base=BASE, tabela=tabela, finais="\n".join(finais), exemplo=exemplo)
    (args.saida / "README.md").write_text(readme, encoding="utf-8")
    print(f"{len(linhas)} checkpoints montados em {args.saida}")

    if args.enviar:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo, repo_type="model", private=not args.publico, exist_ok=True)
        api.upload_large_folder(repo_id=args.repo, folder_path=str(args.saida), repo_type="model")
        print(f"Enviado: https://huggingface.co/{args.repo}")


README = """---
base_model: {base}
library_name: peft
license: apache-2.0
language:
- pt
pipeline_tag: text-generation
tags:
- lora
- grpo
- rlvr
- trl
- enem
- vestibular
---

# Qwen3-14B + GRPO em provas brasileiras de Linguagens e Humanas (adaptadores LoRA)

Adaptadores LoRA (rank 16, todas as camadas lineares) do [{base}](https://huggingface.co/{base})
treinados com GRPO, usando o gabarito oficial como recompensa, em questões de múltipla escolha
de Linguagens e Humanas do ENEM, da Unicamp e da Fuvest.

Foram feitos dois experimentos, com quatro variantes de recompensa cada:

- **A**: 1 se a alternativa coincide com o gabarito, 0 caso contrário;
- **B**: A + 0,1 se a resposta segue o formato pedido;
- **C**: B − até 0,2 para respostas acima de 75% do limite de tokens;
- **D**: C + 0,1 se o raciocínio está em português.

O **experimento 1** treinou nas 1.593 questões de treino (temperatura 0,6, 398 passos). O
**experimento 2** treinou só nas 359 questões em que o modelo acerta às vezes (temperatura 1,2,
89 passos). Do experimento 1 só existe o adaptador do fim do treino (`final`).

**Resultado: nenhuma variante melhorou a acurácia em relação ao modelo-base.** Com as 541
questões de avaliação agrupadas, as diferenças ficaram entre −0,32 e +0,25 ponto percentual,
dentro da variação entre rodadas. Estes adaptadores servem para reproduzir o estudo, não como
um modelo melhor que o original.

## Como baixar só um checkpoint

Cada checkpoint é uma subpasta. A PEFT baixa apenas os arquivos da subpasta pedida (~257 MB):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("{base}", dtype=torch.bfloat16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("{base}")
model = PeftModel.from_pretrained(base, "{repo}", subfolder="{exemplo}")
```

Para só baixar os arquivos:

```python
from huggingface_hub import snapshot_download
pasta = snapshot_download("{repo}", allow_patterns="{exemplo}/*")
```

O prompt usado no treino e na avaliação é o chat template do Qwen3 com `enable_thinking=True` e a
mensagem:

```
Responda à questão de múltipla escolha a seguir. Ao final, escreva uma última linha exatamente no formato "Resposta: X", em que X é a letra da alternativa correta.

<enunciado>

A) <alternativa>
B) <alternativa>
...
```

A amostragem é a recomendada para o Qwen3 com raciocínio: temperatura 0,6, top-p 0,95, top-k 20.

## Checkpoints

`Validação` é a acurácia no ENEM 2020–2021 (189 questões, 4 respostas por questão) usada para
escolher o checkpoint de cada variante (`Escolhido`).

| Exp. | Variante | Checkpoint | Subpasta | Validação | Escolhido |
|---|---|---|---|---|---|
{tabela}

## Avaliação final (avg@8)

Acurácia média em 8 respostas por questão, com o checkpoint escolhido de cada variante.
Validação: ENEM 2020–2021 (189); teste: ENEM 2022–2024 (270); teste limpo: Unicamp e Fuvest 2027 (82),
posteriores ao lançamento do modelo. O experimento 2 usou limite de 2.048 tokens (o 1, 3.072), por
isso o modelo-base foi reavaliado. Os checkpoints escolhidos no experimento 1 eram intermediários e
não foram preservados; deste experimento, o repositório tem só o `final` de cada variante.

| Exp. | Modelo | Checkpoint | Validação | Teste | Teste limpo |
|---|---|---|---|---|---|
{finais}

## Treino

LoRA r=16, alpha=32, dropout 0; GRPO com 8 respostas por questão, 64 respostas por passo, taxa de
aprendizado 1e-5 constante (10 passos de aquecimento), sem termo de KL, duas épocas, alternativas
embaralhadas a cada época. TRL 1.18.1, PEFT 0.22.0, vLLM 0.32.0.
"""


if __name__ == "__main__":
    main()
