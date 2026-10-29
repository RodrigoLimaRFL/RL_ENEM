"""Download com cache local e registro de SHA-256 (data/raw/MANIFEST.json)."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import requests
import truststore

log = logging.getLogger(__name__)

# O servidor do INEP não envia o certificado intermediário; o repositório de
# certificados do sistema operacional consegue completar a cadeia (o certifi não).
truststore.inject_into_ssl()

USER_AGENT = "rl-enem-dataset/0.1 (pesquisa academica)"
RETRIES = 3


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Downloader:
    def __init__(self, raw_dir: Path, offline: bool = False):
        self.raw_dir = raw_dir
        self.offline = offline
        self.manifest_path = raw_dir / "MANIFEST.json"
        self.manifest: dict[str, dict] = {}
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def fetch(self, url: str, rel_path: str, sha256: str | None = None) -> Path:
        """Baixa ``url`` para ``raw_dir/rel_path`` (se ainda não existir) e confere o hash."""
        dest = self.raw_dir / rel_path
        if not dest.exists():
            if self.offline:
                raise FileNotFoundError(f"{dest} ausente e modo offline ativo")
            dest.parent.mkdir(parents=True, exist_ok=True)
            log.info("baixando %s", url)
            tmp = dest.with_suffix(dest.suffix + ".part")
            for attempt in range(1, RETRIES + 1):
                try:
                    with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=120) as r:
                        r.raise_for_status()
                        with tmp.open("wb") as f:
                            for chunk in r.iter_content(1 << 20):
                                f.write(chunk)
                    break
                except requests.ConnectionError:
                    if attempt == RETRIES:
                        raise
                    log.warning("falha de conexão em %s; tentativa %d/%d", url, attempt + 1, RETRIES)
                    time.sleep(5 * attempt)
            tmp.replace(dest)
        digest = sha256_of(dest)
        if sha256 and digest != sha256:
            raise ValueError(f"SHA-256 inesperado para {dest}: {digest} (esperado {sha256})")
        self.manifest[rel_path] = {"url": url, "sha256": digest}
        return dest

    def register_local(self, path: Path) -> Path:
        """Registra no manifesto um arquivo colocado manualmente em raw_dir."""
        rel = path.relative_to(self.raw_dir).as_posix()
        self.manifest[rel] = {"url": None, "sha256": sha256_of(path)}
        return path

    def save_manifest(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(dict(sorted(self.manifest.items())), indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
