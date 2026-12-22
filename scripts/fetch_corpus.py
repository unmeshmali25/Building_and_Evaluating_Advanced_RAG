"""Download the EU AI Act and NIST AI RMF 1.0 PDFs into data/raw/."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "raw"
PDF_MAGIC = b"%PDF-"

CORPUS: tuple[tuple[str, str], ...] = (
    (
        "eu_ai_act_2024_1689.pdf",
        "https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ:L_202401689",
    ),
    (
        "nist_ai_rmf_1_0.pdf",
        "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=936225",
    ),
)


def is_valid_pdf(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        return fh.read(len(PDF_MAGIC)) == PDF_MAGIC


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_report(status: str, path: Path) -> str:
    size_bytes = path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    return (
        f"[{status}] {path.name} — {size_bytes:,} bytes ({size_mb:.2f} MB) "
        f"sha256={file_sha256(path)}"
    )


def download_pdf(client: httpx.Client, url: str, dest: Path) -> None:
    with client.stream("GET", url) as resp:
        content_type = resp.headers.get("content-type", "<missing>")
        if resp.status_code != 200:
            raise RuntimeError(
                f"Failed to download {dest.name}: HTTP {resp.status_code} "
                f"(content-type={content_type}) from {url}. "
                "Please download the PDF manually into data/raw/ or pass a mirror."
            )

        chunks = resp.iter_bytes(chunk_size=1024 * 64)
        first = next(chunks, b"")
        if not first.startswith(PDF_MAGIC):
            raise RuntimeError(
                f"Unexpected non-PDF response for {dest.name}: HTTP {resp.status_code} "
                f"(content-type={content_type}) from {url}. "
                "Please download the PDF manually into data/raw/."
            )

        fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(first)
                for chunk in chunks:
                    fh.write(chunk)
            os.replace(tmp_path, dest)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


def fetch_corpus(data_dir: Path = DATA_DIR, force: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "advanced-rag-compliance/0.1 (corpus-fetch)"}
    with httpx.Client(follow_redirects=True, timeout=60.0, headers=headers) as client:
        for filename, url in CORPUS:
            dest = data_dir / filename
            if not force and is_valid_pdf(dest):
                print(format_report("skipped", dest))
                continue
            download_pdf(client, url, dest)
            print(format_report("downloaded", dest))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download PDFs even if valid files already exist.",
    )
    args = parser.parse_args()
    try:
        fetch_corpus(force=args.force)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
