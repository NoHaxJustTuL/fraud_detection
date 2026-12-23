"""Data sources: exact URLs, sizes and md5s, and a sequential, verified downloader.

Downloads run one at a time (a concurrent download truncated a file during planning). Each file is
written to ``<name>.part``, checked for size and md5, then renamed atomically. Retries 3x with backoff
and sends a generic User-Agent.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

USER_AGENT = "fraudrt-data-client/0.1 (research; python-urllib)"


@dataclass(frozen=True)
class Source:
    name: str  # local filename in data/raw
    url: str
    size: int
    md5: str
    description: str
    required: bool = True


SOURCES: dict[str, Source] = {
    s.name: s
    for s in (
        Source(
            "zenodo_v7.csv",
            # Keep the percent-encoding: the filename contains a space and parentheses.
            "https://zenodo.org/records/21511985/files/fraud_tests_export_20260501_080333%20(1).csv?download=1",
            20_064_594,
            "bcb32d96a6c3eaf38c7115f5de1bf34f",
            "Zenodo record 21511985 (v7, canonical): 56,962 January-2026 rows",
        ),
        Source(
            "zenodo_v5.csv",
            "https://zenodo.org/records/20359708/files/fraud_tests_export_20260501_080333.csv?download=1",
            21_230_864,
            "856540b34eb427697c824d19b255236d",
            "Zenodo record 20359708 (v5, the linked version): v7 rows + 432 April-May demo-API rows",
        ),
        Source(
            "zenodo_v7_README.txt",
            "https://zenodo.org/records/21511985/files/README.txt?download=1",
            21_947,
            "f421253eca244c585420c6e36626e0d9",
            "README of Zenodo v7",
        ),
        Source(
            "zenodo_v5_README.txt",
            "https://zenodo.org/records/20359708/files/README.txt?download=1",
            21_520,
            "8f2f624e4c63da0aba44b17c482f4a3e",
            "README of Zenodo v5",
        ),
        Source(
            "ulb_creditcard.csv",
            "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
            150_828_752,
            "e90efcb83d69faf99fcab8b0255024de",
            "ULB credit-card fraud data (284,807 rows, 492 frauds)",
        ),
    )
}

# Fallback for the ULB CSV: the OpenML ARFF. Its bytes differ from the CSV, so it is checked by content
# (284,807 rows, 492 frauds, the CSV's column order) in fraudrt.data.loaders.read_ulb_arff.
ULB_ARFF_FALLBACK = Source(
    "ulb_creditcard.arff",
    "https://www.openml.org/data/download/1673544/phpKo8OWT",
    150_829_308,
    "",
    "OpenML ARFF copy of the ULB credit-card data (fallback; content-checked)",
    required=False,
)


def md5_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(path: str | Path, src: Source) -> tuple[bool, str]:
    """Return (ok, message) for a downloaded file against its expected size and md5."""
    p = Path(path)
    if not p.is_file():
        return False, "missing"
    size = p.stat().st_size
    if size != src.size:
        return False, f"size {size:,} != expected {src.size:,}"
    if src.md5:
        digest = md5_file(p)
        if digest != src.md5:
            return False, f"md5 {digest} != expected {src.md5}"
    return True, "OK"


class VerificationError(ValueError):
    """A raw file whose size or md5 differs from the pinned source."""


def require(path: str | Path, src: Source) -> Path:
    """``path`` if it verifies against ``src``, else :class:`VerificationError`."""
    ok, msg = verify(path, src)
    if not ok:
        raise VerificationError(f"{path}: {msg}; run `fraudrt data download`")
    return Path(path)


def _fetch(url: str, dest: Path, timeout: float = 60.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        while block := resp.read(1 << 20):
            out.write(block)


def download(src: Source, raw_dir: str | Path, *, force: bool = False, retries: int = 3) -> Path:
    """Download one source into ``raw_dir`` (idempotent: a verified existing file is kept)."""
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    final = raw / src.name
    if not force:
        ok, _ = verify(final, src)
        if ok:
            log.info("%s already present and verified", src.name)
            return final
    part = raw / (src.name + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            log.info("downloading %s (attempt %d/%d)", src.name, attempt, retries)
            _fetch(src.url, part)
            ok, msg = verify(part, src)
            if not ok:
                raise IOError(f"{src.name}: {msg}")
            os.replace(part, final)  # atomic rename
            return final
        except (urllib.error.URLError, OSError, IOError) as exc:
            last_err = exc
            part.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2.0 * 2 ** (attempt - 1))
    raise RuntimeError(f"failed to download {src.name} after {retries} attempts: {last_err}")


def download_all(raw_dir: str | Path, *, force: bool = False, names: list[str] | None = None) -> dict[str, str]:
    """Download every source one at a time. If the ULB CSV fails, fall back to the OpenML ARFF."""
    status: dict[str, str] = {}
    for name, src in SOURCES.items():
        if names and name not in names:
            continue
        try:
            download(src, raw_dir, force=force)
            status[name] = "OK"
        except RuntimeError as exc:
            if name == "ulb_creditcard.csv":
                log.warning("ULB CSV failed (%s); trying the OpenML ARFF fallback", exc)
                fb = ULB_ARFF_FALLBACK
                # size-only check for the fallback; content is validated by the loader
                download(Source(fb.name, fb.url, fb.size, "", fb.description), raw_dir, force=force)
                status[name] = "FALLBACK:ulb_creditcard.arff"
            else:
                raise
    return status


def verify_all(raw_dir: str | Path) -> dict[str, tuple[bool, str]]:
    raw = Path(raw_dir)
    out = {name: verify(raw / name, src) for name, src in SOURCES.items()}
    ok, msg = out["ulb_creditcard.csv"]
    if not ok and verify(raw / ULB_ARFF_FALLBACK.name, ULB_ARFF_FALLBACK)[0]:
        out["ulb_creditcard.csv"] = (True, f"CSV {msg}: using OpenML ARFF fallback (content-checked at load)")
    return out
