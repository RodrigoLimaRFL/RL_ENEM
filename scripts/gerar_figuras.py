#!/usr/bin/env python
"""Gera, com matplotlib, as figuras de análise dos dois experimentos de GRPO.

    python scripts/gerar_figuras.py --exp1 scripts --exp2 rl_enem_20261130/rl_enem_20261130 --saida figuras

Com ``--relatorio`` (e ``--saida arxiv/figuras``) sai a versão usada no relatório em LaTeX.

``--exp1`` e ``--exp2`` são as pastas que contêm ``resultados/`` e ``treinos/`` de
cada experimento (o 1 usa os nomes grpo_X; o 2, grpo_sel_X). As figuras saem em PNG
na pasta ``--saida``, com um README que descreve cada uma.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

VARIANTES = "ABCD"
CORES = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#CC79A7", "base": "#4A5560"}
DESTAQUE, NEUTRO, CLARO = "#A8432F", "#8A96A3", "#D5DCE3"
# Escala da acurácia: do quase branco ao azul das outras figuras (Humanas, maj. votada etc.).
AZUIS = LinearSegmentedColormap.from_list(
    "azuis", [(0, "#F4F7FA"), (0.5, "#C9D7E4"), (0.78, "#2F6690"), (1, "#1B3F5E")])
PARTICOES = {"val": "Validação", "test": "Teste", "test_clean": "Teste limpo"}
AREAS = {"humanas": "Humanas", "linguagens": "Linguagens"}
SEMENTE = 0
ESCALA_RELATORIO = 0.66
REAMOSTRAS = 5000


def br(x: float, casas: int = 1) -> str:
    return f"{x:.{casas}f}".replace(".", ",").replace("-", "−")


def br_sinal(x: float, casas: int = 1) -> str:
    return ("+" if round(x, casas) > 0 else "") + br(x, casas)


def milhar(n: float) -> str:
    return f"{int(n):,}".replace(",", ".")


def pct(x: float, casas: int = 1) -> str:
    return br(100 * x, casas) + "%"


def texto_sobre(rgba) -> str:
    """Branco sobre cores escuras, quase preto sobre claras (luminância relativa)."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3])
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.3 else "#1B2A3A"


FMT_PCT = FuncFormatter(lambda v, _: br(100 * v, 0) + "%")
FMT_PP = FuncFormatter(lambda v, _: br(v, 1))
FMT_EPOCA = FuncFormatter(lambda v, _: br(v, 2 if v % 0.5 else 1))


def estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "grid.linewidth": 0.6, "legend.frameon": False,
        "figure.titlesize": 13, "figure.titleweight": "bold",
    })


class Exp:
    """Acesso aos arquivos de um experimento."""

    def __init__(self, n: int, raiz: Path):
        self.n, self.res, self.tre = n, raiz / "resultados", raiz / "treinos"
        self.prefixo = "grpo_" if n == 1 else "grpo_sel_"
        self.nome = f"Experimento {n}"

    def run(self, v: str) -> str:
        return "base" if v == "base" else self.prefixo + v

    def tabela(self, v: str, nome: str) -> pd.DataFrame:
        return pd.read_csv(self.res / self.run(v) / "tabelas" / f"{nome}.csv")

    def historico(self, v: str) -> pd.DataFrame:
        with open(self.tre / self.run(v) / "historico.jsonl", encoding="utf-8") as f:
            h = pd.DataFrame([r for r in map(json.loads, f) if "loss" in r])
        # O treino duplica as questões (alternativas reembaralhadas), e o TRL conta as
        # duas cópias como uma época: a época real é o dobro.
        h["epoca"] = 2 * h["epoch"]
        return h

    def checkpoints(self, v: str) -> pd.DataFrame:
        return pd.read_csv(self.res / f"checkpoints_{self.run(v)}" / "por_checkpoint.csv")

    def melhor(self, v: str) -> str:
        f = self.res / f"checkpoints_{self.run(v)}" / "melhor.json"
        return Path(json.loads(f.read_text(encoding="utf-8"))["caminho"]).name

    def comparacao(self, v: str) -> pd.DataFrame:
        return pd.read_csv(self.res / f"comparacao_base_vs_{self.run(v)}" / "comparacao.csv")

    def grupos(self, v: str) -> pd.DataFrame:
        """Acertos (de 8) em cada grupo do treino, a partir das respostas registradas."""
        partes = []
        for f in sorted((self.tre / self.run(v) / "completions").glob("*.parquet")):
            d = pd.read_parquet(f, columns=["step", "prompt", "acerto"])
            partes.append(d.groupby(["step", "prompt"], sort=False)["acerto"].agg(["sum", "size"]).reset_index())
        g = pd.concat(partes, ignore_index=True)
        g["acertos"] = g["sum"].round().astype(int)
        return g[g["size"] == 8]


RELATORIO = False  # --relatorio: sem título principal, letras maiores, fonte serifada


def salvar(fig, saida: Path, nome: str) -> None:
    if RELATORIO:
        # No relatório a legenda da figura faz o papel de título.
        if fig._suptitle is not None:
            fig._suptitle.remove()
            fig._suptitle = None
        com_titulo = [ax for ax in fig.axes if ax.get_title(loc="left")]
        if len(com_titulo) == 1 and len(fig.axes) - len(com_titulo) <= 1:
            com_titulo[0].set_title("", loc="left")
    if RELATORIO:  # vetorial para o LaTeX
        nome = str(Path(nome).with_suffix(".pdf"))
    fig.savefig(saida / nome)
    plt.close(fig)
    print("  ", nome)


def suavizar(s: pd.Series, janela: int) -> pd.Series:
    return s.rolling(janela, min_periods=1, center=True).mean()


def bootstrap_media(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    idx = rng.integers(0, len(d), size=(REAMOSTRAS, len(d)))
    medias = d[idx].mean(axis=1)
    return d.mean(), *np.percentile(medias, [2.5, 97.5])


def diferenca_agrupada(a: pd.DataFrame, b: pd.DataFrame, rng) -> tuple[float, float, float]:
    """Diferença b − a da acurácia por questão, com as partições juntas (p.p.)."""
    m = a[["split", "id", "acuracia"]].merge(b[["split", "id", "acuracia"]], on=["split", "id"])
    return tuple(100 * x for x in bootstrap_media((m["acuracia_y"] - m["acuracia_x"]).to_numpy(), rng))


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def fig_particoes(e1: Exp, e2: Exp, saida: Path) -> str:
    treino = pd.read_csv(e2.res / "dificuldade" / "por_questao.csv")
    aval = e1.tabela("base", "por_questao")
    contagem = pd.concat([treino.assign(split="train"), aval])[["split", "area"]].value_counts().unstack(fill_value=0)
    ordem = ["train", "val", "test", "test_clean"]
    rotulos = {"train": "Treino\nENEM 2009–2019, Unicamp e Fuvest 2018–2025",
               "val": "Validação\nENEM 2020–2021", "test": "Teste\nENEM 2022–2024",
               "test_clean": "Teste limpo\nUnicamp e Fuvest 2027"}
    contagem = contagem.loc[ordem]

    fig, ax = plt.subplots(figsize=(9, 3.6))
    y = np.arange(len(ordem))[::-1]
    esquerda = np.zeros(len(ordem))
    for area, cor in (("humanas", "#2F6690"), ("linguagens", "#E8A48F")):
        v = contagem[area].to_numpy()
        ax.barh(y, v, left=esquerda, color=cor, label=AREAS[area], height=0.62)
        for yi, xi, vi in zip(y, esquerda, v):
            if vi >= 60:
                ax.text(xi + vi / 2, yi, f"{vi:,}".replace(",", "."), ha="center", va="center",
                        color="white" if area == "humanas" else "#1B2A3A", fontsize=9)
        esquerda += v
    for yi, total, h, l in zip(y, esquerda, contagem["humanas"], contagem["linguagens"]):
        rot = f"{int(total):,}".replace(",", ".")
        if min(h, l) < 60:  # barra curta demais para os números por área
            rot += f" ({h} + {l})"
        ax.text(total + 15, yi, rot, va="center", fontweight="bold")
    ax.set_yticks(y, [rotulos[s] for s in ordem], fontsize=9)
    ax.set_xlabel("Questões")
    ax.set_xlim(0, esquerda.max() * 1.1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncols=2)
    ax.set_title("Questões por partição e área")
    salvar(fig, saida, "01_particoes.png")
    return "Número de questões em cada partição, separado em Humanas e Linguagens."


def fig_dificuldade(e2: Exp, saida: Path) -> str:
    d = pd.read_csv(e2.res / "dificuldade" / "por_questao.csv")
    n = int(d["n"].iloc[0])
    cont = d["acertos"].value_counts().reindex(range(n + 1), fill_value=0)
    nunca, sempre = cont[0], cont[n]
    meio = cont.iloc[1:n].sum()

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[2.2, 1])
    cores = [NEUTRO] + [DESTAQUE] * (n - 1) + [CLARO]
    ax.bar(cont.index, cont.to_numpy(), color=cores, edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xticks(range(0, n + 1, 2))
    ax.set_xlabel(f"Acertos em {n} respostas (temperatura {br(1.2)})")
    ax.set_ylabel("Questões (escala log)")
    ax.set_title(f"Dificuldade das {len(d):,} questões de treino".replace(",", "."))
    ax.text(n, sempre * 1.15, milhar(sempre), ha="center", fontweight="bold")
    ax.text(0, nunca * 1.15, str(nunca), ha="center", fontweight="bold")
    ax.text(8, sempre * 0.3, f"{meio} selecionadas (entre 1 e {n - 1} acertos)", ha="center", color=DESTAQUE)
    ax.grid(axis="x", visible=False)

    total = len(d)
    fatias = [sempre, meio, nunca]
    nomes = ["Sempre acerta", "Às vezes acerta\n(treino do exp. 2)", "Nunca acerta"]
    ax2.pie(fatias, colors=[CLARO, DESTAQUE, NEUTRO], startangle=90, counterclock=False,
            wedgeprops=dict(width=0.38, edgecolor="white"),
            labels=[f"{nm}\n{pct(f / total)}" for nm, f in zip(nomes, fatias)],
            labeldistance=1.15, textprops=dict(fontsize=9))
    ax2.text(0, 0, f"{total:,}".replace(",", ".") + "\nquestões", ha="center", va="center", fontsize=10)
    ax2.set_title("Seleção do experimento 2", pad=22)
    salvar(fig, saida, "02_dificuldade_treino.png")
    return ("Distribuição de acertos em 16 respostas por questão de treino, que definiu as 359 "
            "questões do experimento 2.")


def fig_temperatura(e2: Exp, saida: Path) -> str:
    t = pd.read_csv(e2.res / "temperaturas" / "temperaturas.csv")
    escolha = json.loads((e2.res / "temperaturas" / "escolha.json").read_text(encoding="utf-8"))["temperatura"]
    painéis = [("acuracia", "Acurácia"), ("com_sinal", "Questões com acertos e erros"),
               ("todas_certas", "Questões sempre acertadas"), ("truncadas", "Respostas truncadas")]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, (col, titulo) in zip(axs.flat, painéis):
        ax.plot(t["temperatura"], t[col], marker="o", color="#2F6690")
        sel = t[t["temperatura"] == escolha]
        ax.plot(sel["temperatura"], sel[col], marker="o", ms=10, mfc="none", mec=DESTAQUE, mew=2)
        for x, yv in zip(t["temperatura"], t[col]):
            ax.annotate(pct(yv), (x, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.yaxis.set_major_formatter(FMT_PCT)
        lo, hi = t[col].min(), t[col].max()
        margem = max(0.02, (hi - lo) * 0.6)
        ax.set_ylim(lo - margem, hi + margem)
        ax.set_title(titulo, fontsize=10)
        ax.set_xticks(t["temperatura"], [br(x) for x in t["temperatura"]])
    for ax in axs[-1]:
        ax.set_xlabel("Temperatura")
    fig.suptitle(f"Escolha da temperatura ({int(t['questoes'].iloc[0])} questões, 16 respostas cada); "
                 f"escolhida: {br(escolha)}", x=0.01, ha="left")
    fig.tight_layout()
    salvar(fig, saida, "03_temperatura.png")
    return "Efeito da temperatura de amostragem nas questões de treino; o círculo marca a escolhida."


def fig_grupos(e1: Exp, e2: Exp, saida: Path) -> str:
    dist = {}
    for e in (e1, e2):
        g = pd.concat([e.grupos(v) for v in VARIANTES])
        dist[e.n] = g["acertos"].value_counts(normalize=True).reindex(range(9), fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(9)
    larg = 0.38
    for desloc, n, cor in ((-larg / 2, 1, NEUTRO), (larg / 2, 2, DESTAQUE)):
        ax.bar(x + desloc, dist[n].to_numpy(), larg, color=cor, label=f"Experimento {n}")
        for xi, v in zip(x, dist[n]):
            if v >= 0.005:
                ax.text(xi + desloc, v + 0.008, pct(v, 0) if v >= 0.1 else pct(v), ha="center", fontsize=7.5)
    ax.axvspan(0.5, 7.5, color=DESTAQUE, alpha=0.06, lw=0)
    ax.text(4, max(dist[1].max(), dist[2].max()) * 0.92, "grupos que geram gradiente", ha="center",
            color=DESTAQUE, fontsize=9)
    ax.set_xticks(x)
    ax.set_xlabel("Respostas certas no grupo (de 8)")
    ax.set_ylabel("Fração dos grupos")
    ax.yaxis.set_major_formatter(FMT_PCT)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Quantas das 8 respostas de cada grupo acertaram, no treino (4 variantes juntas)")
    salvar(fig, saida, "04_acertos_por_grupo.png")
    return ("Distribuição do número de acertos por grupo de 8 respostas durante o treino; só os grupos "
            "entre 1 e 7 têm vantagem diferente de zero.")


def fig_dinamica(e1: Exp, e2: Exp, saida: Path) -> str:
    linhas = [("frac_reward_zero_std", "Grupos sem gradiente", True),
              ("rewards/acerto/mean", "Acerto médio", True),
              ("completions/mean_length", "Tokens por resposta", False),
              ("completions/clipped_ratio", "Truncadas", True)]
    fig, axs = plt.subplots(len(linhas), 2, figsize=(12, 11), sharex="col", sharey="row")
    for j, (e, janela) in enumerate(((e1, 15), (e2, 5))):
        for v in VARIANTES:
            h = e.historico(v)
            for i, (col, _, _) in enumerate(linhas):
                axs[i, j].plot(h["epoca"], h[col], color=CORES[v], alpha=0.12, lw=0.8)
                axs[i, j].plot(h["epoca"], suavizar(h[col], janela), color=CORES[v], lw=1.6, label=f"Variante {v}")
        axs[0, j].set_title(f"{e.nome} ({len(h)} passos; média móvel de {janela})")
        axs[-1, j].set_xlabel("Época")
        axs[-1, j].xaxis.set_major_formatter(FMT_EPOCA)
        for i in range(len(linhas)):
            axs[i, j].axvline(1, color="#888", lw=0.8, ls=":")
    for i, (_, rot, ehpct) in enumerate(linhas):
        axs[i, 0].set_ylabel(rot)
        if ehpct:
            axs[i, 0].yaxis.set_major_formatter(FMT_PCT)
    axs[0, 1].legend(loc="upper right", ncols=2)
    fig.suptitle("Dinâmica do treino por passo", x=0.01, ha="left")
    fig.tight_layout()
    salvar(fig, saida, "05_dinamica_treino.png")
    return ("Curvas de treino por passo: fração de grupos sem gradiente, acerto médio, comprimento e "
            "truncamento das respostas (linha fina: valor do passo; grossa: média móvel).")


def fig_checkpoints(e1: Exp, e2: Exp, saida: Path) -> str:
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, e in zip(axs, (e1, e2)):
        base = e.tabela("base", "resumo").set_index("split").loc["val"]
        ax.axhspan(base["ic_inf"], base["ic_sup"], color=CORES["base"], alpha=0.1, lw=0)
        ax.axhline(base["acuracia"], color=CORES["base"], ls="--", lw=1)
        for v in VARIANTES:
            c = e.checkpoints(v)
            c = c[(c["split"] == "val") & c["passo"].notna()].sort_values("passo")
            ax.plot(c["passo"], c["acuracia"], color=CORES[v], marker="o", ms=4, lw=1.4, label=f"Variante {v}")
            m = c[c["checkpoint"] == e.melhor(v)]
            ax.plot(m["passo"], m["acuracia"], marker="*", ms=15, color=CORES[v], mec="white", mew=0.8)
        if e.n == 2:
            ax.set_xticks(sorted(c["passo"].unique()))
        ax.set_title(e.nome)
        ax.set_xlabel("Passo do checkpoint")
        ax.yaxis.set_major_formatter(FMT_PCT)
    axs[0].set_ylabel("Acurácia na validação (4 respostas)")
    alca = [Line2D([], [], color=CORES[v], marker="o", label=f"Variante {v}") for v in VARIANTES]
    alca.append(Line2D([], [], color="#555", marker="*", ms=12, ls="none", label="checkpoint escolhido"))
    alca.append(Line2D([], [], color=CORES["base"], ls="--", label="modelo-base, 8 respostas"))
    alca.append(Patch(color=CORES["base"], alpha=0.2, label="IC 95% do modelo-base"))
    fig.legend(handles=alca, loc="lower center", ncols=7, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Acurácia na validação ao longo do treino; os checkpoints oscilam dentro do IC do "
                 "modelo-base", x=0.01, ha="left")
    fig.tight_layout()
    salvar(fig, saida, "06_checkpoints_validacao.png")
    return ("Acurácia na validação de cada checkpoint salvo, sobre a faixa do IC 95% do modelo-base; a "
            "estrela é o checkpoint escolhido para a avaliação final.")


def fig_forest(e1: Exp, e2: Exp, saida: Path, rng) -> tuple[str, pd.DataFrame]:
    linhas = []
    for e in (e1, e2):
        base = e.tabela("base", "por_questao")
        for v in VARIANTES:
            comp = e.comparacao(v).set_index("split")
            for s in PARTICOES:
                r = comp.loc[s]
                linhas.append((e.n, v, s, 100 * r["diferenca"], 100 * r["ic_inf"], 100 * r["ic_sup"]))
            linhas.append((e.n, v, "agrupado", *diferenca_agrupada(base, e.tabela(v, "por_questao"), rng)))
    ruido = diferenca_agrupada(e1.tabela("base", "por_questao"), e2.tabela("base", "por_questao"), rng)
    df = pd.DataFrame(linhas, columns=["exp", "variante", "particao", "diferenca", "ic_inf", "ic_sup"])

    marcadores = {"val": "o", "test": "s", "test_clean": "^", "agrupado": "D"}
    nomes = {**PARTICOES, "agrupado": "Agrupado (541 questões)"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 6), sharey=True, sharex=True)
    for ax, n in zip(axs, (1, 2)):
        ax.axvspan(*ruido[1:], color=NEUTRO, alpha=0.18, lw=0)
        ax.axvline(0, color="#333", lw=0.9)
        y = 0
        ticks, rot = [], []
        for v in VARIANTES:
            for s in ["val", "test", "test_clean", "agrupado"]:
                r = df[(df.exp == n) & (df.variante == v) & (df.particao == s)].iloc[0]
                forte = s == "agrupado"
                ax.plot([r.ic_inf, r.ic_sup], [y, y], color=CORES[v], lw=2.6 if forte else 1.3)
                ax.plot(r.diferenca, y, marker=marcadores[s], color=CORES[v], ms=8 if forte else 6,
                        mec="white" if not forte else "#1B2A3A", mew=0.8)
                if forte:
                    ax.text(r.ic_sup + 0.25, y, f"{br_sinal(r.diferenca, 2)} p.p.", va="center", fontsize=8,
                            fontweight="bold")
                ticks.append(y)
                rot.append(f"{v} · {nomes[s] if s != 'agrupado' else 'agrupado'}")
                y -= 1
            y -= 0.8
        ax.set_yticks(ticks, rot, fontsize=8)
        ax.set_title(f"Experimento {n}")
        ax.set_xlabel("Diferença para o modelo-base (p.p.)")
        ax.xaxis.set_major_formatter(FMT_PP)
        ax.grid(axis="y", visible=False)
    alca = [Line2D([], [], color="#555", marker=marcadores[s], ls="-", label=nomes[s]) for s in marcadores]
    alca.append(Patch(color=NEUTRO, alpha=0.35,
                      label=f"IC da variação do próprio modelo-base entre rodadas ({br(ruido[0], 2)} p.p.)"))
    fig.legend(handles=alca, loc="lower center", ncols=3, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Diferença de acurácia média de cada variante para o modelo-base, com IC 95% por bootstrap",
                 x=0.01, ha="left")
    fig.tight_layout()
    salvar(fig, saida, "07_diferencas_forest.png")
    df.loc[len(df)] = (0, "base", "agrupado", *ruido)
    return ("Gráfico de floresta das diferenças para o modelo-base, por partição e com as 541 questões "
            "agrupadas; a faixa cinza é a variação do próprio modelo-base entre as duas rodadas."), df


def fig_heatmap_area(e1: Exp, e2: Exp, saida: Path) -> str:
    colunas = [(s, a) for s in PARTICOES for a in AREAS]
    linhas, valores, difs = [], [], []
    for e in (e1, e2):
        base = e.tabela("base", "por_area").set_index(["split", "area"])["acuracia"]
        for v in ["base", *VARIANTES]:
            t = e.tabela(v, "por_area").set_index(["split", "area"])["acuracia"]
            linhas.append(f"Exp. {e.n} · {'base' if v == 'base' else 'variante ' + v}")
            valores.append([t[c] for c in colunas])
            difs.append([np.nan if v == "base" else 100 * (t[c] - base[c]) for c in colunas])
    valores, difs = np.array(valores), np.array(difs)

    if RELATORIO:
        figs = [plt.subplots(figsize=(8.5, 6.2)) for _ in range(2)]
        axs = [ax for _, ax in figs]
    else:
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    curtas = {"val": "Valid.", "test": "Teste", "test_clean": "T. limpo"}
    rot_col = [f"{curtas[s]}\n{AREAS[a][:3]}." for s, a in colunas]
    im = axs[0].imshow(valores, cmap=AZUIS, vmin=0.7, vmax=1.0, aspect="auto")
    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            axs[0].text(j, i, pct(valores[i, j]), ha="center", va="center", fontsize=8,
                        color=texto_sobre(im.cmap(im.norm(valores[i, j]))))
    axs[0].figure.colorbar(im, ax=axs[0], format=FMT_PCT, shrink=0.8, label="Acurácia média")
    axs[0].set_title("Acurácia por partição e área")

    lim = np.nanmax(np.abs(difs))
    im2 = axs[1].imshow(difs, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(difs.shape[0]):
        for j in range(difs.shape[1]):
            txt = "—" if np.isnan(difs[i, j]) else br_sinal(difs[i, j], 1)
            axs[1].text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="white" if abs(np.nan_to_num(difs[i, j])) > lim * 0.65 else "#1B2A3A")
    axs[1].figure.colorbar(im2, ax=axs[1], format=FMT_PP, shrink=0.8, label="Diferença para a base (p.p.)")
    axs[1].set_title("Diferença para o modelo-base do mesmo experimento")

    for ax in axs:
        ax.set_xticks(range(len(colunas)), rot_col, fontsize=8)
        ax.set_yticks(range(len(linhas)), linhas, fontsize=8)
        ax.axhline(4.5, color="white", lw=3)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    if RELATORIO:
        for (f, _), nome in zip(figs, ("08a_heatmap_acuracia.png", "08b_heatmap_diferenca.png")):
            f.tight_layout()
            salvar(f, saida, nome)
    else:
        fig.tight_layout()
        salvar(fig, saida, "08_heatmap_area.png")
    return ("Mapas de calor da acurácia por partição e área de cada modelo, e da diferença para o "
            "modelo-base do mesmo experimento.")


def fig_pass_k(e1: Exp, saida: Path) -> str:
    c = e1.tabela("base", "curvas_k")
    r = e1.tabela("base", "resumo").set_index("split")
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, s in zip(axs, PARTICOES):
        d = c[c["split"] == s]
        avg = r.loc[s, "acuracia"]
        ax.fill_between(d["k"], avg, d["pass_at_k"], color=DESTAQUE, alpha=0.12, lw=0)
        ax.plot(d["k"], d["pass_at_k"], marker="o", color=DESTAQUE, label="pelo menos uma resposta certa")
        ax.plot(d["k"], d["maj_at_k"], marker="s", color="#2F6690", label="alternativa mais votada")
        ax.axhline(avg, color=CORES["base"], ls="--", lw=1, label="acurácia média (8 respostas)")
        p8 = d["pass_at_k"].iloc[-1]
        ax.annotate(f"+{br(100 * (p8 - avg), 1)} p.p.", xy=(8, (p8 + avg) / 2), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", color=DESTAQUE, fontsize=9)
        ax.set_title(PARTICOES[s])
        ax.set_xlabel("Número de respostas por questão")
        ax.set_xticks(range(1, 9))
        ax.yaxis.set_major_formatter(FMT_PCT)
    axs[0].set_ylabel("Acurácia")
    alca, rot = axs[0].get_legend_handles_labels()
    fig.legend(alca, rot, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Modelo-base (experimento 1): a área sombreada é o teto de ganho de um treino que só "
                 "concentra acertos já possíveis", x=0.01, ha="left", y=1.03)
    fig.tight_layout()
    salvar(fig, saida, "09_pass_maj_k.png")
    return ("Fração de questões com pelo menos uma resposta certa e acurácia da alternativa mais votada, em função do número de respostas, no modelo-base; a distância entre a primeira curva com 8 respostas e a acurácia média limita o "
            "ganho possível do RLVR.")


def fig_matriz_questoes(e2: Exp, saida: Path) -> str:
    base = e2.tabela("base", "por_questao")[["split", "id", "acertos"]]
    m = np.zeros((9, 9))
    for v in VARIANTES:
        j = base.merge(e2.tabela(v, "por_questao")[["split", "id", "acertos"]], on=["split", "id"])
        np.add.at(m, (j["acertos_x"].to_numpy(), j["acertos_y"].to_numpy()), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(np.where(m > 0, m, np.nan), origin="lower", cmap="magma_r", norm=LogNorm(1, m.max()))
    for i in range(9):
        for j in range(9):
            if m[i, j]:
                ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=7.5,
                        color="white" if m[i, j] > 60 else "#1B2A3A")
    acima, abaixo = np.triu(m, 1).sum(), np.tril(m, -1).sum()
    ax.text(0.5, 7.4, f"variante acerta mais\n{int(acima)} pares", fontsize=9, color="#2F6690")
    ax.text(5.2, 0.4, f"base acerta mais\n{int(abaixo)} pares", fontsize=9, color=DESTAQUE)
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.set_xlabel("Acertos da variante (de 8)")
    ax.set_ylabel("Acertos do modelo-base (de 8)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pares questão × variante (escala log)")
    ax.set_title("Experimento 2: acertos por questão, base × variantes\n(541 questões × 4 variantes)")
    salvar(fig, saida, "10_matriz_questoes.png")
    return ("Matriz de acertos por questão do modelo-base contra cada variante do experimento 2; fora da "
            "diagonal estão as questões em que um dos dois acertou mais.")


def fig_tokens(e1: Exp, saida: Path) -> str:
    regs = []
    with open(e1.res / "base" / "amostras.jsonl", encoding="utf-8") as f:
        for linha in f:
            r = json.loads(linha)
            regs.append((r["area"], r["correct"], r["n_tokens"], r["truncated"]))
    d = pd.DataFrame(regs, columns=["area", "correta", "tokens", "truncada"])
    limite = json.loads((e1.res / "base" / "config.json").read_text(encoding="utf-8"))
    limite = limite.get("max_tokens") or limite.get("avaliacao", {}).get("max_tokens") or 3072
    grupos = [(a, c) for a in AREAS for c in (True, False)]
    dados = [d[(d.area == a) & (d.correta == c)]["tokens"].to_numpy() for a, c in grupos]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    partes = ax.violinplot(dados, showmedians=True, showextrema=False, widths=0.8)
    for corpo, (_, c) in zip(partes["bodies"], grupos):
        corpo.set_facecolor("#2F6690" if c else DESTAQUE)
        corpo.set_alpha(0.55)
        corpo.set_edgecolor("none")
    partes["cmedians"].set_color("#1B2A3A")
    for i, x in enumerate(dados, 1):
        ax.text(i, np.median(x), f" {int(np.median(x))}", va="bottom", fontsize=8)
        ax.text(i, -330, f"n = {len(x):,}".replace(",", "."), ha="center", fontsize=8, color="#555")
    ax.axhline(limite, color="#555", ls="--", lw=1)
    ax.text(4.45, limite, f"limite: {milhar(limite)} tokens", ha="right", va="bottom", fontsize=8, color="#555")
    ax.set_xticks(range(1, 5), [f"{AREAS[a]}\n{'certas' if c else 'erradas'}" for a, c in grupos])
    ax.set_ylabel("Tokens da resposta")
    ax.set_ylim(-450, limite * 1.08)
    ax.grid(axis="x", visible=False)
    ax.set_title("Comprimento das respostas do modelo-base (experimento 1), por área e acerto")
    salvar(fig, saida, "11_tokens_violino.png")
    return "Distribuição do comprimento das respostas do modelo-base: as erradas tendem a ser mais longas."


def fig_provas(e1: Exp, e2: Exp, saida: Path) -> str:
    t1 = e1.tabela("base", "por_prova")
    t2 = e2.tabela("base", "por_prova")
    nome = {"FUVEST": "Fuvest", "UNICAMP": "Unicamp"}
    for t in (t1, t2):
        t["rot"] = t["exam"].replace(nome) + " " + t["year"].astype(str)
    t1 = t1.sort_values(["split", "year", "exam"], key=lambda s: s.map({"val": 0, "test": 1, "test_clean": 2})
                        if s.name == "split" else s).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(t1))[::-1]
    for (rot, cor, desloc, t) in (("rodada 1 (3.072 tokens)", "#2F6690", 0.13, t1),
                                  ("rodada 2 (2.048 tokens)", DESTAQUE, -0.13, t2.set_index("rot").loc[t1["rot"]].reset_index())):
        ax.errorbar(t["acuracia"], y + desloc, xerr=[t["acuracia"] - t["ic_inf"], t["ic_sup"] - t["acuracia"]],
                    fmt="o", color=cor, ms=5, elinewidth=1, capsize=0, label=f"Modelo-base, {rot}")
    for yi, (_, r) in zip(y, t1.iterrows()):
        ax.text(1.005, yi, f"{r['questoes']} q.", va="center", fontsize=8, color="#555",
                transform=ax.get_yaxis_transform())
    ax.set_yticks(y, [f"{r} · {PARTICOES[s]}" for r, s in zip(t1["rot"], t1["split"])], fontsize=9)
    ax.xaxis.set_major_formatter(FMT_PCT)
    ax.set_xlabel("Acurácia média (IC 95%)")
    ax.legend(loc="upper center", fontsize=8, ncols=2, bbox_to_anchor=(0.5, -0.17))
    ax.grid(axis="y", visible=False)
    ax.set_title("Acurácia do modelo-base em cada prova da avaliação")
    salvar(fig, saida, "12_acuracia_por_prova.png")
    return ("Acurácia do modelo-base por prova e ano, nas duas rodadas de avaliação (limites de 3.072 e "
            "2.048 tokens).")


def fig_discordancias(e1: Exp, e2: Exp, saida: Path) -> str:
    linhas = []
    for e in (e1, e2):
        for v in VARIANTES:
            c = e.comparacao(v)
            linhas.append((f"Exp. {e.n} · {v}", v, c["so_a_acerta"].sum(), c["so_b_acerta"].sum()))
    d = pd.DataFrame(linhas, columns=["rot", "v", "base", "variante"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(d))[::-1].astype(float)
    y[:4] += 0.6
    ax.barh(y, -d["base"], color=NEUTRO, height=0.6)
    ax.barh(y, d["variante"], color=[CORES[v] for v in d["v"]], height=0.6)
    for yi, b, v in zip(y, d["base"], d["variante"]):
        ax.text(-b - 0.2, yi, str(b), ha="right", va="center", fontsize=9)
        ax.text(v + 0.2, yi, str(v), ha="left", va="center", fontsize=9)
    ax.axvline(0, color="#333", lw=0.9)
    lim = max(d["base"].max(), d["variante"].max()) + 2
    ax.set_xlim(-lim, lim)
    ax.set_xticks(np.arange(-lim + lim % 2, lim, 2), [str(abs(int(t))) for t in np.arange(-lim + lim % 2, lim, 2)])
    ax.set_yticks(y, d["rot"])
    ax.text(-lim / 2, y.max() + 0.9, "só o modelo-base acerta", ha="center", color="#555")
    ax.text(lim / 2, y.max() + 0.9, "só a variante acerta", ha="center", color="#555")
    ax.set_xlabel("Questões (voto da maioria das 8 respostas, 541 questões)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Questões em que o voto da maioria discorda entre base e variante", pad=22)
    salvar(fig, saida, "13_discordancias_mcnemar.png")
    return ("Questões em que só o modelo-base ou só a variante acerta pelo voto da maioria (os pares "
            "discordantes do teste de McNemar), somadas nas três partições.")


def fig_resumo(e1: Exp, e2: Exp, saida: Path) -> str:
    fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    larg = 0.15
    for ax, s in zip(axs, PARTICOES):
        for i, e in enumerate((e1, e2)):
            modelos = ["base", *VARIANTES]
            for k, v in enumerate(modelos):
                r = e.tabela(v, "resumo").set_index("split").loc[s]
                x = i + (k - 2) * (larg + 0.02)
                ax.bar(x, r["acuracia"], larg, color=CORES[v], alpha=1 if v != "base" else 0.85)
                ax.plot([x, x], [r["ic_inf"], r["ic_sup"]], color="#1B2A3A", lw=0.8)
        ax.set_xticks([0, 1], ["Experimento 1", "Experimento 2"])
        ax.set_ylim(0.7, 1.0)
        ax.yaxis.set_major_formatter(FMT_PCT)
        ax.grid(axis="x", visible=False)
        ax.set_title(PARTICOES[s])
    axs[0].set_ylabel("Acurácia média (IC 95%)")
    alca = [Patch(color=CORES[v], label="Modelo-base" if v == "base" else f"Variante {v}") for v in ["base", *VARIANTES]]
    fig.legend(handles=alca, loc="lower center", ncols=5, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Acurácia final de cada modelo (eixo a partir de 70%)", x=0.01, ha="left")
    fig.tight_layout()
    salvar(fig, saida, "14_acuracia_final.png")
    return "Acurácia final do modelo-base e das quatro variantes em cada partição, nos dois experimentos."


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp1", type=Path, required=True, help="pasta com resultados/ e treinos/ do experimento 1")
    ap.add_argument("--exp2", type=Path, required=True, help="pasta com resultados/ e treinos/ do experimento 2")
    ap.add_argument("--saida", type=Path, default=Path("figuras"))
    ap.add_argument("--relatorio", action="store_true",
                    help="versão para o relatório em LaTeX: sem título principal (a legenda o substitui), "
                         "letras maiores em relação à figura e fonte Times; não escreve README nem CSV")
    args = ap.parse_args()

    estilo()
    if args.relatorio:
        global RELATORIO
        RELATORIO = True
        plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                             "mathtext.fontset": "stix", "pdf.fonttype": 42})
        subplots = plt.subplots

        def menor(*a, figsize=None, **kw):  # mesma fonte numa figura menor = letras maiores na página
            if figsize is not None:
                figsize = (figsize[0] * ESCALA_RELATORIO, figsize[1] * ESCALA_RELATORIO)
            return subplots(*a, figsize=figsize, **kw)

        plt.subplots = menor
    args.saida.mkdir(parents=True, exist_ok=True)
    e1, e2 = Exp(1, args.exp1), Exp(2, args.exp2)
    rng = np.random.default_rng(SEMENTE)

    print("Gerando figuras em", args.saida)
    descricoes = [
        ("01_particoes.png", fig_particoes(e1, e2, args.saida)),
        ("02_dificuldade_treino.png", fig_dificuldade(e2, args.saida)),
        ("03_temperatura.png", fig_temperatura(e2, args.saida)),
        ("04_acertos_por_grupo.png", fig_grupos(e1, e2, args.saida)),
        ("05_dinamica_treino.png", fig_dinamica(e1, e2, args.saida)),
        ("06_checkpoints_validacao.png", fig_checkpoints(e1, e2, args.saida)),
    ]
    texto, diferencas = fig_forest(e1, e2, args.saida, rng)
    descricoes += [
        ("07_diferencas_forest.png", texto),
        ("08_heatmap_area.png", fig_heatmap_area(e1, e2, args.saida)),
        ("09_pass_maj_k.png", fig_pass_k(e1, args.saida)),
        ("10_matriz_questoes.png", fig_matriz_questoes(e2, args.saida)),
        ("11_tokens_violino.png", fig_tokens(e1, args.saida)),
        ("12_acuracia_por_prova.png", fig_provas(e1, e2, args.saida)),
        ("13_discordancias_mcnemar.png", fig_discordancias(e1, e2, args.saida)),
        ("14_acuracia_final.png", fig_resumo(e1, e2, args.saida)),
    ]
    if args.relatorio:
        print(f"{len(descricoes)} figuras em {args.saida}")
        return
    diferencas.round(3).to_csv(args.saida / "diferencas.csv", index=False)

    readme = ["# Figuras", "",
              "Geradas por `scripts/gerar_figuras.py` a partir dos resultados dos dois experimentos.",
              "`diferencas.csv` traz as diferenças para o modelo-base (p.p.) usadas na figura 7; a linha "
              "`exp=0` é a variação do próprio modelo-base entre as duas rodadas.", ""]
    for nome, desc in descricoes:
        readme += [f"## {nome}", "", desc, "", f"![{nome}]({nome})", ""]
    (args.saida / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"{len(descricoes)} figuras e README em {args.saida}")


if __name__ == "__main__":
    main()
