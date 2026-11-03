"""Interface web local para conferir e editar as descrições de figuras.

    python -m rl_enem.review            # abre http://127.0.0.1:8765

Mostra, para cada questão com figura da Unicamp/Fuvest, os recortes (e a página
do PDF com a figura destacada) ao lado da anotação de
``annotations/figuras/<exame>_<ano>.yaml``, com a pré-visualização do enunciado
como ele entra no dataset. Salvar reescreve só a entrada editada, depois de
validar âncoras e trechos a remover contra o enunciado extraído.

Lê ``data/interim/figures/<exame>_<ano>/questoes.json``, escrito pelo build:
rode ``python -m rl_enem.build`` antes (e de novo depois de mudar a extração).
Só escuta em 127.0.0.1.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import webbrowser
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pymupdf

from .figures import apply_annotation, clean_entry, dump_entries, file_header, from_entry, load_entries
from .sources.vestibular import load_areas

log = logging.getLogger(__name__)

UI = Path(__file__).with_name("review_ui.html")
_KEY = re.compile(r"^[a-z]+_\d{4}$")  # unicamp_2027
_SAVE_LOCK = threading.Lock()


class Store:
    def __init__(self, root: Path):
        self.annotations = root / "annotations"
        self.figures = root / "data" / "interim" / "figures"

    def exams(self) -> list[dict]:
        out = []
        for d in sorted(self.figures.glob("*_*")):
            if (d / "questoes.json").exists() and _KEY.match(d.name):
                out.append({"key": d.name, **self._progress(d.name)})
        return out

    def _progress(self, key: str) -> dict:
        qs = self.questions(key)
        relevant = [q for q in qs if q["lh"] or q["entry"]]
        return {"total": len(relevant), "annotated": sum(bool(q["entry"]) for q in relevant),
                "reviewed": sum(bool(q["entry"]) and q["entry"]["revisado"] == "sim" for q in relevant)}

    def yaml_path(self, key: str) -> Path:
        return self.annotations / "figuras" / f"{key}.yaml"

    def extracted(self, key: str) -> dict:
        if not _KEY.match(key):
            raise KeyError(key)
        return json.loads((self.figures / key / "questoes.json").read_text(encoding="utf-8"))

    def questions(self, key: str) -> list[dict]:
        data = self.extracted(key)
        areas = load_areas(self.annotations / "areas" / f"{key}.csv")
        entries = {e["id"]: e for e in load_entries(self.yaml_path(key))}
        out = []
        for q in data["questions"]:
            lab = areas.get(q["id"], {})
            entry = entries.get(q["id"])
            out.append({
                **q,
                "area": lab.get("area") or None,
                "subjects": lab.get("disciplinas") or "",
                "lh": lab.get("area") in ("linguagens", "humanas"),
                "entry": clean_entry(entry) if entry else None,
                "page_sizes": {str(im["page"]): data["page_sizes"][str(im["page"])] for im in q["images"]},
            })
        return out

    def preview(self, key: str, entry: dict) -> str:
        entry = clean_entry(entry)
        q = next((q for q in self.extracted(key)["questions"] if q["id"] == entry["id"]), None)
        if q is None:
            raise ValueError(f"{entry['id']}: questão sem figura extraída")
        return apply_annotation(q["statement"], from_entry(entry))

    def save(self, key: str, entry: dict | None, qid: str) -> None:
        """Grava (ou, com ``entry=None``, apaga) a entrada ``qid``."""
        if entry is not None:
            self.preview(key, entry)  # valida antes de tocar no arquivo
        path = self.yaml_path(key)
        with _SAVE_LOCK:
            entries = [e for e in load_entries(path) if e["id"] != qid]
            if entry is not None:
                entries.append(entry)
            entries.sort(key=lambda e: e["id"])
            header = file_header(path) or _default_header(key)
            text = dump_entries(entries, header)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".yaml.tmp")
            tmp.write_text(text, encoding="utf-8", newline="\n")
            os.replace(tmp, path)


def _default_header(key: str) -> str:
    exam, year = key.split("_")
    return (f"# Descrições textuais das figuras da {exam.capitalize()} {year}, só das questões\n"
            "# de Linguagens e Humanas. Formato em src/rl_enem/figures.py; editável com\n"
            "# python -m rl_enem.review.")


@lru_cache(maxsize=64)
def _page_png(pdf: str, page: int, mtime: float) -> bytes:
    return pymupdf.open(pdf)[page].get_pixmap(dpi=110).tobytes("png")


class Handler(BaseHTTPRequestHandler):
    store: Store

    def log_message(self, fmt, *args):  # silencia o log por requisição
        log.debug(fmt, *args)

    def _send(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        try:
            if not parts:
                return self._send(UI.read_bytes(), "text/html; charset=utf-8")
            if parts == ["api", "exams"]:
                return self._json(self.store.exams())
            if len(parts) == 3 and parts[:2] == ["api", "exam"]:
                return self._json(self.store.questions(parts[2]))
            if len(parts) == 3 and parts[0] == "fig":
                key, name = parts[1], parts[2]
                if not _KEY.match(key) or not re.fullmatch(r"[\w-]+\.png", name):
                    raise KeyError(name)
                return self._send((self.store.figures / key / name).read_bytes(), "image/png")
            if len(parts) == 3 and parts[0] == "page":
                pdf = self.store.extracted(parts[1])["pdf"]
                page = int(parse_qs(url.query).get("p", ["0"])[0])
                return self._send(_page_png(pdf, page, Path(pdf).stat().st_mtime), "image/png")
        except (KeyError, FileNotFoundError, IndexError, ValueError):
            pass
        self._json({"error": "não encontrado"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            key = body["key"]
            if parts == ["api", "preview"]:
                return self._json({"statement": self.store.preview(key, body["entry"])})
            if parts == ["api", "save"]:
                self.store.save(key, body["entry"], body["entry"]["id"])
                return self._json({"statement": self.store.preview(key, body["entry"])})
            if parts == ["api", "delete"]:
                self.store.save(key, None, body["id"])
                return self._json({"ok": True})
        except (ValueError, KeyError) as e:
            return self._json({"error": str(e)}, HTTPStatus.UNPROCESSABLE_ENTITY)
        self._json({"error": "não encontrado"}, HTTPStatus.NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."), help="raiz do repositório")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    store = Store(args.root.resolve())
    if not store.exams():
        raise SystemExit("Nenhuma prova com figuras em data/interim/figures/; rode python -m rl_enem.build antes.")
    Handler.store = store
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    log.info("Revisão de figuras em %s (Ctrl+C para sair)", url)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
