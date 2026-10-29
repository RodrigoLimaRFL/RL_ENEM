"""Monta as partições do dataset a partir de configs/dataset.yaml.

Uso:
    python -m rl_enem.build --config configs/dataset.yaml [--offline] [--splits train val]

Saídas (em ``<data_dir>/``):
    processed/<partição>.jsonl   questões aceitas (esquema em rl_enem.schema)
    processed/stats.json|.md     contagens por partição, fonte, ano e área
    interim/excluded.jsonl       questões descartadas e o motivo
    interim/unlabeled.jsonl      questões sem rótulo de área (a rotular)
    raw/MANIFEST.json            URL e SHA-256 de cada arquivo-fonte
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from rapidfuzz import fuzz, process

from .download import Downloader
from .schema import Question, write_jsonl
from .sources.huggingface import load_bluex, load_enem_challenge, load_maritaca
from .sources.inep import load_inep
from .sources.vestibular import load_fuvest, load_unicamp
from .text import fingerprint

log = logging.getLogger("rl_enem.build")

SPLIT_ORDER = ("train", "val", "test", "test_clean")


def _years(spec: list[int]) -> range:
    lo, hi = spec
    return range(lo, hi + 1)


def load_source(name: str, years: range, cfg: dict, dl: Downloader, root: Path) -> list[Question]:
    annotations = root / cfg.get("annotations_dir", "annotations")
    interim = root / cfg["data_dir"] / "interim"
    if name == "enem_challenge":
        return load_enem_challenge(dl, years)
    if name == "maritaca":
        return load_maritaca(dl, years)
    if name == "bluex":
        return load_bluex(dl, years, caption=cfg.get("bluex_caption", "blind"))
    if name == "inep":
        return load_inep(dl, years)
    if name == "unicamp":
        return load_unicamp(dl, years, annotations, interim)
    if name == "fuvest":
        return load_fuvest(dl, years, annotations, interim)
    raise ValueError(f"fonte desconhecida: {name}")


def exclusion_reason(q: Question, cfg: dict) -> str | None:
    if q.nullified:
        return "anulada"
    probs = q.problems()
    if probs:
        return "inválida: " + "; ".join(probs)
    if q.area is None:
        return "área não rotulada"
    if q.area not in cfg["areas"]:
        return f"fora do filtro de área ({q.area})"
    if q.foreign_language and not cfg.get("include_foreign_language", True):
        return "língua estrangeira"
    if q.has_figure and not q.figure_description_source and cfg.get("drop_figures_without_description", True):
        return "figura sem descrição"
    return None


def _fp(q: Question) -> str:
    return fingerprint(q.statement + " " + " ".join(q.alternatives))


def decontaminate(train: list[Question], held_out: list[Question], threshold: float) -> tuple[list[Question], list[dict]]:
    """Remove do treino questões quase idênticas a alguma questão de avaliação."""
    if not train or not held_out:
        return train, []
    a = [_fp(q) for q in train]
    b = [_fp(q) for q in held_out]
    scores = process.cdist(a, b, scorer=fuzz.ratio, score_cutoff=threshold, workers=-1)
    keep, removed = [], []
    for i, q in enumerate(train):
        j = int(scores[i].argmax())
        if scores[i][j] >= threshold:
            removed.append({"id": q.id, "split": "train", "reason": f"contaminação: {held_out[j].id} ({scores[i][j]:.0f})"})
        else:
            keep.append(q)
    return keep, removed


def ci_halfwidth(n: int, p: float = 0.5, z: float = 1.96) -> float:
    """Meia-largura do IC normal de 95% para uma acurácia p com n questões."""
    return z * math.sqrt(p * (1 - p) / n) if n else float("nan")


def build(config_path: Path, offline: bool = False, splits: list[str] | None = None) -> dict:
    root = config_path.resolve().parent.parent
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data = root / cfg["data_dir"]
    dl = Downloader(data / "raw", offline=offline)

    accepted: dict[str, list[Question]] = defaultdict(list)
    excluded: list[dict] = []
    unlabeled: list[Question] = []
    seen: set[str] = set()
    for split in SPLIT_ORDER:
        if splits and split not in splits:
            continue
        for entry in cfg["splits"].get(split, []):
            qs = load_source(entry["source"], _years(entry["years"]), cfg, dl, root)
            for q in qs:
                q.split = split
                if q.id in seen:
                    excluded.append({"id": q.id, "split": split, "reason": "id duplicado"})
                    continue
                seen.add(q.id)
                reason = exclusion_reason(q, cfg)
                if reason is None:
                    accepted[split].append(q)
                else:
                    excluded.append({"id": q.id, "split": split, "reason": reason})
                    if reason == "área não rotulada":
                        unlabeled.append(q)
    dl.save_manifest()

    held_out = [q for s in ("val", "test", "test_clean") for q in accepted.get(s, [])]
    if "train" in accepted:
        accepted["train"], removed = decontaminate(
            accepted["train"], held_out, cfg.get("decontamination_threshold", 90)
        )
        excluded.extend(removed)

    out = data / "processed"
    for split, qs in accepted.items():
        qs.sort(key=lambda q: (q.exam, q.year, q.number, q.id))
        write_jsonl(qs, out / f"{split}.jsonl")
    interim = data / "interim"
    interim.mkdir(parents=True, exist_ok=True)
    with (interim / "excluded.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for e in excluded:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    write_jsonl(unlabeled, interim / "unlabeled.jsonl")

    stats = make_stats(accepted, excluded)
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "stats.md").write_text(stats_markdown(stats), encoding="utf-8")
    return stats


def make_stats(accepted: dict[str, list[Question]], excluded: list[dict]) -> dict:
    stats: dict = {"splits": {}, "excluded": {}}
    for split in SPLIT_ORDER:
        qs = accepted.get(split, [])
        if not qs and split not in accepted:
            continue
        by_exam_year = Counter(f"{q.exam} {q.year}" for q in qs)
        stats["splits"][split] = {
            "total": len(qs),
            "ci95_halfwidth_pp": round(100 * ci_halfwidth(len(qs)), 1),
            "by_exam_year": dict(sorted(by_exam_year.items())),
            "by_area": dict(Counter(q.area for q in qs)),
            "by_source": dict(Counter(q.source for q in qs)),
            "foreign_language": dict(Counter(q.foreign_language or "-" for q in qs)),
            "with_figure_description": sum(bool(q.figure_description_source) for q in qs),
            "n_alternatives": dict(Counter(len(q.alternatives) for q in qs)),
        }
    for e in excluded:
        reason = e["reason"].split(":")[0] if e["reason"].startswith(("inválida", "contaminação")) else e["reason"]
        stats["excluded"].setdefault(e["split"], Counter())[reason] += 1
    stats["excluded"] = {k: dict(v) for k, v in stats["excluded"].items()}
    return stats


def stats_markdown(stats: dict) -> str:
    lines = ["# Estatísticas do dataset", "", "| Partição | Questões | IC 95% (±pp, p=0,5) | Por área |", "|---|---:|---:|---|"]
    for split, s in stats["splits"].items():
        areas = ", ".join(f"{k}: {v}" for k, v in s["by_area"].items())
        lines.append(f"| {split} | {s['total']} | {s['ci95_halfwidth_pp']} | {areas} |")
    for split, s in stats["splits"].items():
        lines += ["", f"## {split}", "", "| Prova | Questões |", "|---|---:|"]
        lines += [f"| {k} | {v} |" for k, v in s["by_exam_year"].items()]
        lines += ["", f"Língua estrangeira: {s['foreign_language']}; com descrição de figura: "
                  f"{s['with_figure_description']}; alternativas: {s['n_alternatives']}"]
    lines += ["", "## Descartes", "", "| Partição | Motivo | Questões |", "|---|---|---:|"]
    for split, reasons in stats["excluded"].items():
        lines += [f"| {split} | {r} | {n} |" for r, n in sorted(reasons.items(), key=lambda t: -t[1])]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    ap.add_argument("--offline", action="store_true", help="não baixa nada; usa só data/raw")
    ap.add_argument("--splits", nargs="*", choices=SPLIT_ORDER)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    stats = build(args.config, offline=args.offline, splits=args.splits)
    print(stats_markdown(stats))


if __name__ == "__main__":
    main()
