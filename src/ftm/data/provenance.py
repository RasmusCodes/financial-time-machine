"""Provenance records for raw and processed datasets."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

LICENCES = {
    "public-domain": "U.S. government work; redistributable",
    "vendor-derived-only": "third-party market data; raw values stay local, derived statistics only are exported",
    "synthetic": "simulated data with a recorded seed",
    "user-upload": "supplied by the user; redistribution is the user's decision",
    "open-with-attribution": "openly published; cite the source",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class Provenance:
    dataset: str                      # stable id, e.g. "sec.companyfacts.CAT"
    source: str                       # publisher
    url: str | None
    licence: str                      # key of LICENCES
    retrieved_at: str
    sha256: str | None = None
    bytes: int | None = None
    time_semantics: str = ""          # what the timestamps mean (period end, filing date, ...)
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["licence_meaning"] = LICENCES.get(self.licence, "")
        return d


class ProvenanceLog:
    """Append-only JSON-lines log plus a de-duplicated summary (latest record per dataset)."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "provenance.jsonl"

    def add(self, p: Provenance) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(p.to_dict(), sort_keys=True) + "\n")

    def latest(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        if not self.path.exists():
            return out
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                out[rec["dataset"]] = rec
        return out
