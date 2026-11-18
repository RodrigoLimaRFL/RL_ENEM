"""Tabelas e gráficos a partir das amostras cruas da avaliação.

Estrutura de uma avaliação em ``RESULTADOS_DIR/<nome>/``::

    config.json              modelo, adaptador, amostragem, versões, data
    amostras.jsonl           dado cru: uma linha por questão × amostra
    tabelas/por_questao.csv  acertos de cada questão (base dos testes pareados)
    tabelas/resumo.csv       por partição: acurácia (IC 95%), maj@k, pass@k, ...
    tabelas/por_<grupo>.csv  o mesmo resumo por prova, área, disciplina, figura, idioma
    tabelas/curvas_k.csv     pass@k e maj@k para k = 1..K
    tabelas.md               todas as tabelas em Markdown
    graficos/*.png

A acurácia é a média, sobre as questões, da fração de amostras corretas
(avg@K): é a estimativa da acurácia de uma resposta única. maj@K usa o voto da
maioria das K amostras, e pass@K usa o estimador não enviesado.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .metrics import bootstrap_ci, majority, mcnemar_exact, paired_bootstrap, pass_at_k

SPLIT_NAMES = {"train": "Treino", "val": "Validação (ENEM 2020-21)", "test": "Teste (ENEM 2022-24)",
               "test_clean": "Teste limpo (Unicamp/Fuvest 2027)"}
GROUPS = {
    "prova": ["exam", "year"],
    "area": ["area"],
    "disciplina": ["subject"],
    "figura": ["has_figure"],
    "lingua_estrangeira": ["foreign_language"],
}


def load_samples(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True)


def per_question(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, qid), g in df.groupby(["split", "id"], sort=False):
        g = g.sort_values("sample")
        first = g.iloc[0]
        n, c = len(g), int(g["correct"].sum())
        rows.append({
            "split": split, "id": qid, "exam": first["exam"], "year": first["year"],
            "area": first["area"],
            "subjects": ";".join(first["subjects"]) if isinstance(first["subjects"], list) else "",
            "has_figure": bool(first["has_figure"]),
            # None vira NaN no pandas quando a coluna inteira é vazia
            "foreign_language": first["foreign_language"] if isinstance(first["foreign_language"], str) else "-",
            "n": n, "acertos": c, "acuracia": c / n,
            "maj_correta": majority(list(g["letter"])) == first["answer"],
            "pass": pass_at_k(n, c, n),
            "tokens_medios": g["n_tokens"].mean(),
            "truncadas": g["truncated"].mean(),
            "formato_ok": g["format_ok"].mean(),
            "raciocinio_pt": (g["lang"] == "pt").mean(),
        })
    return pd.DataFrame(rows)


def summarize(pq: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in pq.groupby(by, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        acc, lo, hi = bootstrap_ci(g["acuracia"].tolist())
        rows.append({
            **dict(zip(by, key)),
            "questoes": len(g),
            "acuracia": acc, "ic_inf": lo, "ic_sup": hi,
            "maj": g["maj_correta"].mean(),
            "pass": g["pass"].mean(),
            "tokens_medios": g["tokens_medios"].mean(),
            "truncadas": g["truncadas"].mean(),
            "formato_ok": g["formato_ok"].mean(),
            "raciocinio_pt": g["raciocinio_pt"].mean(),
        })
    out = pd.DataFrame(rows)
    if "split" in out:  # ordem fixa: treino, validação, teste, teste limpo
        out = out.sort_values("split", key=lambda s: s.map(_SPLIT_ORDER), kind="stable")
    return out.reset_index(drop=True)


_SPLIT_ORDER = {s: i for i, s in enumerate(SPLIT_NAMES)}


def curves(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    k_max = int(df.groupby(["split", "id"]).size().min())
    for split, gs in df.groupby("split", sort=False):
        by_q = [g.sort_values("sample") for _, g in gs.groupby("id")]
        for k in range(1, k_max + 1):
            p = sum(pass_at_k(len(g), int(g["correct"].sum()), k) for g in by_q) / len(by_q)
            m = sum(majority(list(g["letter"])[:k]) == g["answer"].iloc[0] for g in by_q) / len(by_q)
            rows.append({"split": split, "k": k, "pass_at_k": p, "maj_at_k": m})
    return pd.DataFrame(rows)


def _md(df: pd.DataFrame) -> str:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype.kind == "f":
            df[col] = df[col].map(lambda v: f"{v:.3f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_report(run_dir: Path) -> dict[str, pd.DataFrame]:
    run_dir = Path(run_dir)
    df = load_samples(run_dir / "amostras.jsonl")
    tables_dir, plots_dir = run_dir / "tabelas", run_dir / "graficos"
    tables_dir.mkdir(exist_ok=True)
    plots_dir.mkdir(exist_ok=True)

    pq = per_question(df)
    tables = {"por_questao": pq, "resumo": summarize(pq, ["split"])}
    exploded = pq.assign(subject=pq["subjects"].str.split(";")).explode("subject")
    exploded["subject"] = exploded["subject"].replace("", "-")
    for name, cols in GROUPS.items():
        src = exploded if "subject" in cols else pq
        tables[f"por_{name}"] = summarize(src, ["split", *cols])
    tables["curvas_k"] = curves(df)
    for name, t in tables.items():
        t.to_csv(tables_dir / f"{name}.csv", index=False)

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    md = [f"# Avaliação: {cfg.get('nome', run_dir.name)}", "",
          f"Modelo: `{cfg.get('modelo')}`; adaptador: `{cfg.get('adaptador') or '-'}`; "
          f"{cfg.get('amostras')} amostras por questão; até {cfg.get('max_tokens')} tokens.", ""]
    for name, t in tables.items():
        if name != "por_questao":
            md += [f"## {name}", "", _md(t), ""]
    (run_dir / "tabelas.md").write_text("\n".join(md), encoding="utf-8")

    _plots(df, tables, plots_dir, cfg)
    return tables


def _plots(df: pd.DataFrame, tables: dict[str, pd.DataFrame], out: Path, cfg: dict) -> None:
    plt = pyplot()

    res = tables["resumo"]
    labels = [SPLIT_NAMES.get(s, s) for s in res["split"]]
    x = range(len(res))
    w = 0.27
    fig, ax = plt.subplots(figsize=(8, 4.5))
    err = [res["acuracia"] - res["ic_inf"], res["ic_sup"] - res["acuracia"]]
    ax.bar([i - w for i in x], res["acuracia"], w, yerr=err, capsize=3, label="acurácia (avg@K, IC 95%)")
    ax.bar(list(x), res["maj"], w, label="maj@K")
    ax.bar([i + w for i in x], res["pass"], w, label="pass@K")
    ax.set_xticks(list(x), labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fração de questões")
    ax.set_title(f"Acurácia por partição — {cfg.get('nome', '')}")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, out / "acuracia_por_particao.png")

    cur = tables["curvas_k"].sort_values("split", key=lambda s: s.map(_SPLIT_ORDER), kind="stable")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for split, g in cur.groupby("split", sort=False):
        axes[0].plot(g["k"], g["pass_at_k"], marker="o", label=SPLIT_NAMES.get(split, split))
        axes[1].plot(g["k"], g["maj_at_k"], marker="o", label=SPLIT_NAMES.get(split, split))
    axes[0].set_title("pass@k")
    axes[1].set_title("maj@k")
    for ax in axes:
        ax.set_xlabel("k (amostras)")
        ax.set_xticks(sorted(cur["k"].unique()))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fração de questões")
    axes[1].legend(fontsize=7)
    _save(fig, out / "curvas_k.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    for split, g in df.groupby("split", sort=False):
        ax.hist(g["n_tokens"], bins=40, alpha=0.5, label=SPLIT_NAMES.get(split, split))
    if cfg.get("max_tokens"):
        ax.axvline(cfg["max_tokens"], color="k", linestyle="--", linewidth=1, label="limite")
    ax.set_xlabel("tokens gerados por resposta")
    ax.set_ylabel("respostas")
    ax.set_title("Tamanho das respostas")
    ax.legend(fontsize=8)
    _save(fig, out / "tamanho_respostas.png")

    area = tables["por_area"]
    fig, ax = plt.subplots(figsize=(8, 4))
    splits = list(dict.fromkeys(area["split"]))
    areas = sorted(area["area"].dropna().unique())
    w = 0.8 / max(1, len(areas))
    for j, a in enumerate(areas):
        g = area[area["area"] == a].set_index("split").reindex(splits)
        err = [g["acuracia"] - g["ic_inf"], g["ic_sup"] - g["acuracia"]]
        ax.bar([i + (j - (len(areas) - 1) / 2) * w for i in range(len(splits))], g["acuracia"], w,
               yerr=err, capsize=3, label=a)
    ax.set_xticks(range(len(splits)), [SPLIT_NAMES.get(s, s) for s in splits], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("acurácia (avg@K)")
    ax.set_title("Acurácia por área (IC 95%)")
    ax.legend(fontsize=8)
    _save(fig, out / "acuracia_por_area.png")

    lang = (df.assign(lang=df["lang"].fillna("indet."))
              .groupby(["split", "lang"]).size().unstack(fill_value=0))
    lang = lang.div(lang.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bottom = [0.0] * len(lang)
    for col in lang.columns:
        ax.bar([SPLIT_NAMES.get(s, s) for s in lang.index], lang[col], bottom=bottom, label=col)
        bottom = [b + v for b, v in zip(bottom, lang[col])]
    ax.set_ylabel("fração das respostas")
    ax.set_title("Idioma do raciocínio")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=8)
    _save(fig, out / "idioma_raciocinio.png")


def compare(dir_a: Path, dir_b: Path, out: Path) -> pd.DataFrame:
    """Testes pareados entre duas avaliações (B − A) nas partições em comum.

    Acurácia (avg@K): bootstrap pareado por questão. Maj@K: McNemar exato sobre
    os acertos do voto da maioria em cada questão.
    """
    a = pd.read_csv(Path(dir_a) / "tabelas" / "por_questao.csv")
    b = pd.read_csv(Path(dir_b) / "tabelas" / "por_questao.csv")
    m = a.merge(b, on=["split", "id"], suffixes=("_a", "_b"))
    rows = []
    for split, g in m.groupby("split", sort=False):
        boot = paired_bootstrap(g["acuracia_a"].tolist(), g["acuracia_b"].tolist())
        mc = mcnemar_exact(g["maj_correta_a"].astype(bool).tolist(), g["maj_correta_b"].astype(bool).tolist())
        rows.append({
            "split": split, "questoes": len(g),
            "acuracia_a": g["acuracia_a"].mean(), "acuracia_b": g["acuracia_b"].mean(),
            "diferenca": boot["diff"], "ic_inf": boot["lo"], "ic_sup": boot["hi"], "p_bootstrap": boot["p"],
            "maj_a": g["maj_correta_a"].mean(), "maj_b": g["maj_correta_b"].mean(),
            "so_a_acerta": mc["so_a"], "so_b_acerta": mc["so_b"], "p_mcnemar": mc["p"],
        })
    res = pd.DataFrame(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "comparacao.csv", index=False)
    name_a, name_b = Path(dir_a).name, Path(dir_b).name
    (out / "comparacao.md").write_text(
        f"# {name_b} − {name_a}\n\nDiferença de acurácia (avg@K) com bootstrap pareado; "
        f"McNemar exato sobre o voto da maioria.\n\n{_md(res)}\n", encoding="utf-8")

    plt = pyplot()

    fig, ax = plt.subplots(figsize=(7, 0.8 + 0.6 * len(res)))
    y = range(len(res))
    ax.errorbar(res["diferenca"], list(y),
                xerr=[res["diferenca"] - res["ic_inf"], res["ic_sup"] - res["diferenca"]],
                fmt="o", capsize=4)
    ax.axvline(0, color="k", linewidth=1)
    ax.set_yticks(list(y), [f"{SPLIT_NAMES.get(s, s)}\n(p={p:.3f})" for s, p in zip(res["split"], res["p_bootstrap"])],
                  fontsize=8)
    ax.set_xlabel(f"diferença de acurácia ({name_b} − {name_a}), IC 95%")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, out / "comparacao.png")
    return res


def pyplot():
    """matplotlib.pyplot sem janela (servidor sem tela)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    pyplot().close(fig)


def plot_checkpoints(table: pd.DataFrame, path: Path, title: str, ylabel: str) -> None:
    """Acurácia (com IC) de cada checkpoint pelo passo de treino."""
    plt = pyplot()
    t = table.dropna(subset=["passo"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(t["passo"], t["acuracia"], yerr=[t["acuracia"] - t["ic_inf"], t["ic_sup"] - t["acuracia"]],
                marker="o", capsize=3)
    ax.set_xlabel("passo de treino")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_training(history: list[dict], path: Path) -> None:
    """Curvas do treino a partir do ``log_history`` da TRL."""
    logs = [h for h in history if "reward" in h]
    if not logs:
        return
    plt = pyplot()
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
    _save(fig, path)
