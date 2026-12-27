"""Download the pinned default grasp dataset from Hugging Face."""

from __future__ import annotations

import json
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


REPOSITORY = "OWNER/h22_grasp_rows"
REVISION = "79e024ddd82f8a5f18e2d3f33f1e44b08ebd9065"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DESTINATION = PROJECT_ROOT / "datasets" / "h22_grasp_rows"


def _token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    token_path = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    if token_path.is_file():
        return token_path.read_text().strip()
    raise RuntimeError("Hugging Face access token not found in HF_TOKEN or the local token cache.")


def _request(url: str, token: str):
    return Request(url, headers={"Authorization": f"Bearer {token}"})


def _list_files(token: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}?recursive=true&expand=true"
    files = []
    while url:
        with urlopen(_request(url, token), timeout=60) as response:
            files.extend(item for item in json.load(response) if item["type"] == "file")
            link = response.headers.get("Link", "")
            url = link.split("<", 1)[1].split(">", 1)[0] if 'rel="next"' in link else None
    return files


def _download(file: dict, token: str) -> tuple[str, int]:
    name = file["path"]
    size = file["size"]
    target = DESTINATION / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == size and _matches_hash(target, file):
        return name, size
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{quote(name)}"
    partial = target.with_name(target.name + ".partial")
    for attempt in range(5):
        try:
            with urlopen(_request(url, token), timeout=120) as response, partial.open("wb") as output:
                while block := response.read(1024 * 1024):
                    output.write(block)
            if partial.stat().st_size != size or not _matches_hash(partial, file):
                raise IOError(f"Size or SHA256 mismatch for {name}.")
            partial.replace(target)
            return name, size
        except (HTTPError, URLError, OSError):
            partial.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("Unreachable")


def _matches_hash(path: Path, file: dict) -> bool:
    lfs = file.get("lfs")
    if not lfs:
        return True
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == lfs["oid"]


def main() -> None:
    token = _token()
    files = _list_files(token)
    total = sum(file["size"] for file in files)
    print(f"Downloading {len(files)} files ({total / 1e9:.2f} GB) to {DESTINATION}", flush=True)
    completed = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_download, file, token) for file in files]
        for future in as_completed(futures):
            name, size = future.result()
            completed += size
            print(f"{completed / total:.1%} {name}", flush=True)
    (DESTINATION / ".revision").write_text(REVISION + "\n")
    print("Download complete.", flush=True)


if __name__ == "__main__":
    main()
