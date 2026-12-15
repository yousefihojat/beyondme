"""The only part of BeyondMe that uses the internet.

Everything else talks to this computer only (see tests/test_no_network.py,
which allows outside addresses in this file and nowhere else). The functions
here run only when the user starts them explicitly, for example with
`beyondme voice setup`. They download public files and send no personal data:
no documents, questions, memories or settings leave the computer.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class Download:
    name: str
    url: str
    sha256: str
    size: int  # bytes, checked together with the hash


# whisper.cpp speech models, published by the whisper.cpp project on Hugging Face.
# Sizes and SHA-256 hashes from the repository's file list (2026-12-15).
WHISPER_MODELS = {
    "ggml-large-v3-turbo-q5_0.bin": Download(
        "ggml-large-v3-turbo-q5_0.bin",
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2", 574_041_195),
    "ggml-large-v3-turbo.bin": Download(
        "ggml-large-v3-turbo.bin",
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
        "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69", 1_624_555_275),
    "ggml-small.bin": Download(
        "ggml-small.bin",
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin",
        "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b", 487_601_967),
}


class DownloadError(RuntimeError):
    """A download failed or did not match its expected size and hash."""


def download(item: Download, target: Path, progress: Callable[[int, int], None] | None = None,
             client: httpx.Client | None = None) -> Path:
    """Downloads `item` to `target`, checking size and SHA-256 before the file is used.

    The data goes to a temporary file next to the target first, so an interrupted
    or wrong download never leaves a broken model behind.
    """
    if not item.url.startswith("https://"):
        raise DownloadError(f"refusing to download over plain HTTP: {item.url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    received = 0
    own_client = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0))
    try:
        with client.stream("GET", item.url) as response:
            if response.status_code != 200:
                raise DownloadError(f"{item.url} answered HTTP {response.status_code}")
            with partial.open("wb") as out:
                for block in response.iter_bytes(1 << 20):
                    received += len(block)
                    if received > item.size:
                        raise DownloadError(f"{item.name} is larger than expected ({item.size} bytes)")
                    digest.update(block)
                    out.write(block)
                    if progress:
                        progress(received, item.size)
        if received != item.size:
            raise DownloadError(f"{item.name}: got {received} bytes, expected {item.size}")
        if digest.hexdigest() != item.sha256:
            raise DownloadError(f"{item.name}: SHA-256 does not match - the file was not saved")
        os.replace(partial, target)
        return target
    except httpx.HTTPError as exc:
        raise DownloadError(f"download of {item.name} failed: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
        if own_client:
            client.close()


# The model catalogue, as published in the project's public repository.
CATALOG_URL = "https://raw.githubusercontent.com/yousefihojat/beyondme/main/src/beyondme/data/models.json"
MAX_CATALOG_BYTES = 1_000_000


def update_catalog(target: Path, client: httpx.Client | None = None) -> Path:
    """Downloads the newest model catalogue and saves it after checking that it is valid."""
    from beyondme.advisor import CatalogError, parse_catalog

    own_client = client is None
    client = client or httpx.Client(follow_redirects=True, timeout=30.0)
    try:
        response = client.get(CATALOG_URL)
        if response.status_code != 200:
            raise DownloadError(f"{CATALOG_URL} answered HTTP {response.status_code}")
        if len(response.content) > MAX_CATALOG_BYTES:
            raise DownloadError("the catalogue is unexpectedly large - not saved")
        try:
            parse_catalog(response.json(), CATALOG_URL)
        except (CatalogError, ValueError) as exc:
            raise DownloadError(f"the downloaded catalogue is not valid - not saved ({exc})") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(response.content)
        os.replace(partial, target)
        return target
    except httpx.HTTPError as exc:
        raise DownloadError(f"catalogue download failed: {exc}") from exc
    finally:
        if own_client:
            client.close()
