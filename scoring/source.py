"""Fetch the fixed public release. Never roll forward silently."""

import hashlib
import json
from pathlib import Path
import shutil
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = json.loads((ROOT / "config/snapshot.json").read_text(encoding="utf8"))
RAW = ROOT / "data/raw"
WORK = ROOT / "data/work"
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"


def verify(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Unexpected size: {path.name}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def download(raw=RAW, *, offline=False):
    raw.mkdir(exist_ok=True, parents=True)
    for spec in SNAPSHOT["sources"]:
        path = raw / spec["file"]
        if path.exists() or offline:
            verify(path, spec)
            print("Verified", path.name, flush=True)
            continue
        tmp = path.with_suffix(".part")
        for attempt in range(3):
            try:
                request = Request(
                    spec["url"], headers={"User-Agent": "SBA-Scoring-Research/1.0"}
                )
                with urlopen(request, timeout=120) as response, tmp.open("wb") as f:
                    shutil.copyfileobj(response, f, length=1024 * 1024)
                verify(tmp, spec)
                tmp.replace(path)
                print("Downloaded and verified", path.name, flush=True)
                break
            except (OSError, ValueError) as err:
                tmp.unlink(missing_ok=True)
                if attempt == 2:
                    raise RuntimeError(
                        f"Cannot retrieve pinned {path.name}. Check {SNAPSHOT['catalog']} "
                        "or put an exact copy in data/raw. Do not substitute a newer vintage."
                    ) from err
                time.sleep(2**attempt)


def save_json(name, payload):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
