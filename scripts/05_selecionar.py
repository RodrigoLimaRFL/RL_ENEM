#!/usr/bin/env python
"""Escolha das questões de treino que dão sinal ao GRPO e lista para revisar o gabarito.

    # 1. temperatura das respostas no treino: fração de grupos com sinal em cada uma;
    #    a escolhida (choose_temperature) fica em resultados/temperaturas/escolha.json
    python 05_selecionar.py temperaturas --temperaturas 0.6 0.8 1.0 1.2

    # 2. dificuldade de cada questão do treino na temperatura escolhida (K amostras)
    python 05_selecionar.py dificuldade --temperatura resultados/temperaturas/escolha.json

    # 3. treino só nas questões selecionadas, na temperatura escolhida
    python 04_treinar.py --variante A --sobrepor resultados/dificuldade/sobrepor.yaml

    # opcional: questões nunca acertadas em que as amostras concordam numa outra letra
    python 05_selecionar.py auditoria resultados/dificuldade/amostras.jsonl

O passo 2 grava RESULTADOS_DIR/dificuldade/selecao.json com as questões em que
o modelo acerta às vezes (0 < p < 1, e p <= --maximo) e sobrepor.yaml, com
``treino.selecao`` apontando para ela e ``grpo.temperature``. O run.sh faz os
três passos sozinho.

As respostas usam a amostragem e o limite de tokens do treino (seção grpo do
YAML) e as alternativas embaralhadas, como no treino; só a temperatura muda.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime

import pandas as pd
import yaml

from enem_rl.config import load_config, load_settings, provenance, resolve
from enem_rl.data import load_questions, load_split, write_json, write_jsonl
from enem_rl.generation import generate, open_engine, sampling_params
from enem_rl.parsing import THINK_END
from enem_rl.prompt import LETTERS
from enem_rl.report import _md
from enem_rl.selection import (audit_candidates, choose_temperature, difficulty, group_stats,
                               original_letter, select)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def train_params(cfg: dict, temperature: float, k: int, max_tokens: int):
    """Amostragem do treino (seção grpo) com outra temperatura."""
    return sampling_params({**cfg["grpo"], "temperature": temperature}, k, max_tokens, cfg["semente"])


def read_temperature(value: str | None, cfg: dict) -> float:
    """Número, ``escolha.json`` do passo ``temperaturas`` ou, sem valor, ``grpo.temperature``."""
    if value is None:
        return float(cfg["grpo"]["temperature"])
    try:
        return float(value)
    except ValueError:
        return float(json.loads(resolve(value).read_text(encoding="utf-8"))["temperatura"])


def cmd_temperaturas(args, s, cfg) -> None:
    max_tokens = args.max_tokens or cfg["grpo"]["max_completion_length"]
    out = s.results_dir / args.nome
    out.mkdir(parents=True, exist_ok=True)
    questions = load_questions(s, "train")
    questions = random.Random(cfg["semente"]).sample(questions, min(args.questoes, len(questions)))
    llm, tokenizer, _ = open_engine(s, cfg, [questions], max_tokens)

    (out / "amostras.jsonl").unlink(missing_ok=True)
    tables, tempo = [], {}
    for t in args.temperaturas:
        rows, tempo[str(t)] = generate(llm, tokenizer, questions, "train", train_params(cfg, t, args.amostras, max_tokens),
                                       cfg["pensamento"], shuffle_seed=cfg["semente"], run=f"T={t}")
        for r in rows:
            r["temperatura"] = t
        write_jsonl(out / "amostras.jsonl", rows, mode="a")
        tables.append(difficulty(pd.DataFrame(rows), ("temperatura", "id")))
        print(f"T={t}: {tempo[str(t)]['tokens_por_segundo']:.0f} tokens/s")

    table = group_stats(pd.concat(tables), ["temperatura"])
    table.to_csv(out / "temperaturas.csv", index=False)
    choice = choose_temperature(table, args.queda_max, args.truncadas_max)
    (out / "temperaturas.md").write_text(
        f"# Temperatura das respostas no treino\n\n{len(questions)} questões do treino, {args.amostras} "
        f"respostas cada, até {max_tokens} tokens. `com_sinal`: fração das questões com acertos e erros "
        "(as que dão gradiente no GRPO).\n\n" + _md(table) + "\n\n"
        f"Escolhida: **T={choice['temperatura']}** ({choice['criterio']}).\n", encoding="utf-8")
    write_json(out / "config.json", {"questoes": len(questions), "amostras": args.amostras, "max_tokens": max_tokens,
                                     "temperaturas": args.temperaturas, "tempo": tempo, "fim": now(), **provenance(s)})
    # gravada por último: o run.sh considera o passo concluído quando ela existe
    write_json(out / "escolha.json", {**choice, "fim": now()})
    print(table.to_string(index=False))
    print(f"\nTemperatura escolhida: {choice['temperatura']} ({choice['criterio']}); resultados em {out}")


def cmd_dificuldade(args, s, cfg) -> None:
    temperature = read_temperature(args.temperatura, cfg)
    max_tokens = args.max_tokens or cfg["grpo"]["max_completion_length"]
    out = s.results_dir / args.nome
    out.mkdir(parents=True, exist_ok=True)
    questions = load_questions(s, "train", args.limite)
    llm, tokenizer, _ = open_engine(s, cfg, [questions], max_tokens)

    rows, tempo = generate(llm, tokenizer, questions, "train", train_params(cfg, temperature, args.amostras, max_tokens),
                           cfg["pensamento"], shuffle_seed=cfg["semente"], run=f"T={temperature}")
    write_jsonl(out / "amostras.jsonl", rows)
    table = difficulty(pd.DataFrame(rows))
    table.to_csv(out / "por_questao.csv", index=False)
    chosen = select(table, args.maximo)
    if chosen.empty:
        raise SystemExit(f"nenhuma das {len(table)} questões tem acertos e erros: aumente --amostras ou a temperatura")
    stats = group_stats(table, ["split"]).iloc[0].to_dict()
    write_json(out / "selecao.json", {
        "criterio": f"0 < acertos < {args.amostras} e p <= {args.maximo}",
        "temperatura": temperature, "amostras": args.amostras, "max_tokens": max_tokens,
        "questoes": len(table), "selecionadas": len(chosen), "estatisticas": stats,
        "tempo": tempo, "fim": now(), **provenance(s), "ids": sorted(chosen["id"]),
    })
    # para o 04_treinar.py --sobrepor; gravado por último (o run.sh o usa como marca de concluído)
    (out / "sobrepor.yaml").write_text(yaml.safe_dump(
        {"treino": {"selecao": str(out / "selecao.json")}, "grpo": {"temperature": temperature}},
        allow_unicode=True), encoding="utf-8")
    print(f"{len(chosen)} de {len(table)} questões com sinal (p entre 0 e 1, p <= {args.maximo}); "
          f"todas certas {stats['todas_certas']:.1%}, todas erradas {stats['todas_erradas']:.1%}.")
    print(f"Seleção em {out / 'selecao.json'}; para treinar nela: 04_treinar.py --sobrepor {out / 'sobrepor.yaml'}")


def cmd_auditoria(args, s, cfg) -> None:
    df = pd.concat([pd.read_json(p, lines=True) for p in args.amostras], ignore_index=True)
    out = s.results_dir / args.nome
    out.mkdir(parents=True, exist_ok=True)
    _write_audit(df, out, args.fracao, s)


def _final_answer(completion: str) -> str:
    """Final do raciocínio e a resposta, para o revisor ver por que o modelo escolheu a letra."""
    head, _, tail = completion.rpartition(THINK_END)
    reasoning = head.replace("<think>", "").strip()
    return (f"[...] {reasoning[-700:]}\n\n" if reasoning else "") + tail.strip()[-400:]


def _write_audit(df: pd.DataFrame, out, min_share: float, s) -> None:
    """``auditoria.csv`` (com coluna ``decisao`` para preencher) e ``auditoria.md`` para ler."""
    # amostras de rodadas diferentes da mesma questão (por exemplo, duas avaliações) somam
    table = difficulty(df)
    cand = audit_candidates(table, min_share)
    by_id = {q["id"]: q for sp in cand["split"].unique()
             for q in load_split(s.dataset, sp, s.dataset_revision, s.hf_token)}
    lines = [f"# Possíveis erros de gabarito\n\n{len(cand)} questões sem nenhum acerto em que pelo menos "
             f"{min_share:.0%} das amostras escolheram a mesma outra letra (letras na ordem original da prova). "
             "Confira com o gabarito oficial e as anulações; anote em `decisao` de auditoria.csv: "
             "`gabarito_errado`, `anulada`, `ambigua` ou `ok` (o modelo é que erra).\n"]
    for r in cand.itertuples():
        q = by_id.get(r.id, {})
        alts = "\n".join(f"- **{LETTERS[i]})** {a}" for i, a in enumerate(q.get("alternatives", [])))
        ex = df[(df["id"] == r.id) & (df["split"] == r.split)]
        ex = next((row.completion for row in ex.itertuples()
                   if original_letter(row.letter, list(row.order)) == r.letra_modal), "")
        lines.append(f"## {r.id} ({r.split}, {r.exam} {r.year}, {r.area})\n\n"
                     f"Gabarito: **{r.gabarito}** · modelo: **{r.letra_modal}** em {r.fracao_modal:.0%} de {r.n} "
                     f"amostras{' · tem figura' if r.has_figure else ''}\n\n{q.get('statement', '')}\n\n{alts}\n\n"
                     "Fim do raciocínio e resposta de uma amostra com a letra modal:\n\n> "
                     + _final_answer(ex).replace("\n", "\n> ") + "\n")
    cand.assign(decisao="", observacao="").to_csv(out / "auditoria.csv", index=False)
    (out / "auditoria.md").write_text("\n".join(lines), encoding="utf-8")
    counts = cand.groupby("split").size().to_dict()
    print(f"Auditoria: {len(cand)} questões {counts} em {out / 'auditoria.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("temperaturas", help="fração de grupos com sinal em cada temperatura")
    t.add_argument("--temperaturas", nargs="+", type=float, default=[0.6, 0.8, 1.0, 1.2])
    t.add_argument("--questoes", type=int, default=256, help="questões do treino sorteadas")
    t.add_argument("--amostras", type=int, default=16)
    t.add_argument("--nome", default="temperaturas")
    t.add_argument("--queda-max", type=float, default=0.05,
                   help="queda máxima da acurácia em relação à menor temperatura")
    t.add_argument("--truncadas-max", type=float, default=0.02,
                   help="aumento máximo da fração de respostas truncadas em relação à menor temperatura")

    d = sub.add_parser("dificuldade", help="acerto de cada questão do treino e seleção das que dão sinal")
    d.add_argument("--temperatura", help="número ou escolha.json do passo temperaturas (padrão: grpo.temperature)")
    d.add_argument("--amostras", type=int, default=16)
    d.add_argument("--maximo", type=float, default=1.0, help="descarta também questões com p acima disto")
    d.add_argument("--limite", type=int, help="só as N primeiras questões (ensaio)")
    d.add_argument("--nome", default="dificuldade")

    for sp in (t, d):
        sp.add_argument("--modelo", help="sobrepõe MODELO do .env")
        sp.add_argument("--max-tokens", type=int, help="padrão: grpo.max_completion_length")

    a = sub.add_parser("auditoria", help="possíveis erros de gabarito a partir de amostras.jsonl")
    a.add_argument("amostras", nargs="+", help="arquivos amostras.jsonl (do 03_avaliar.py ou do passo dificuldade)")
    a.add_argument("--nome", default="auditoria")

    a.add_argument("--fracao", type=float, default=0.75,
                   help="fração mínima das amostras na mesma letra errada para entrar na auditoria")

    args = ap.parse_args()
    s = load_settings(model=getattr(args, "modelo", None))
    cfg = load_config(s.config_path)
    {"temperaturas": cmd_temperaturas, "dificuldade": cmd_dificuldade, "auditoria": cmd_auditoria}[args.cmd](args, s, cfg)


if __name__ == "__main__":
    main()
