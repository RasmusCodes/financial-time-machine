"""Polite cached HTTP fetching.

User-Agent: set ``FTM_USER_AGENT`` for all hosts. SEC asks automated clients to declare a contact in the
User-Agent (https://www.sec.gov/os/accessing-edgar-data); set ``SEC_USER_AGENT`` (e.g. "Your Name you@domain")
before fetching from sec.gov. Without it a generic client name is sent, which data.sec.gov currently accepts for
light use and www.sec.gov does not.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import requests

from .provenance import Provenance, sha256_bytes, utc_now

GENERIC_UA = "financial-time-machine/0.1 (research script)"


def user_agent(host: str) -> str:
    """FTM_GENERIC_UA=1 forces the generic client name everywhere (ignores SEC_USER_AGENT)."""
    if os.environ.get("FTM_GENERIC_UA") == "1":
        return GENERIC_UA
    if "sec.gov" in host and os.environ.get("SEC_USER_AGENT"):
        return os.environ["SEC_USER_AGENT"]
    return os.environ.get("FTM_USER_AGENT", GENERIC_UA)


class Fetcher:
    def __init__(self, cache_dir, min_interval: float = 0.25, timeout: float = 90.0, retries: int = 3,
                 offline: bool = False):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.min_interval, self.timeout, self.retries, self.offline = min_interval, timeout, retries, offline
        self._last = 0.0
        self.session = requests.Session()

    def get(self, url: str, cache_name: str, max_age_hours: float | None = None) -> tuple[bytes, dict]:
        """Return (bytes, meta). Cached copies younger than max_age_hours are reused (None: always reuse)."""
        path = self.cache / cache_name
        if path.exists():
            age_h = (time.time() - path.stat().st_mtime) / 3600.0
            if self.offline or max_age_hours is None or age_h <= max_age_hours:
                data = path.read_bytes()
                return data, {"url": url, "cached": True, "path": str(path), "sha256": sha256_bytes(data),
                              "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(path.stat().st_mtime))}
        if self.offline:
            raise FileNotFoundError(f"offline mode and no cached copy of {url} ({path})")
        host = requests.utils.urlparse(url).netloc
        err = None
        for attempt in range(self.retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.session.get(url, headers={"User-Agent": user_agent(host), "Accept-Encoding": "gzip, deflate"},
                                     timeout=self.timeout)
                self._last = time.time()
                if r.status_code == 200:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(r.content)
                    return r.content, {"url": url, "cached": False, "path": str(path),
                                       "sha256": sha256_bytes(r.content), "retrieved_at": utc_now()}
                if r.status_code in (403, 404):
                    raise requests.HTTPError(f"HTTP {r.status_code} for {url}")
                err = requests.HTTPError(f"HTTP {r.status_code} for {url}")
            except requests.HTTPError:
                raise
            except requests.RequestException as e:  # timeouts, resets
                err = e
            time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"failed to fetch {url}: {err}")


def provenance_from_meta(dataset: str, source: str, licence: str, meta: dict, time_semantics: str = "",
                         notes: str = "") -> Provenance:
    return Provenance(dataset=dataset, source=source, url=meta.get("url"), licence=licence,
                      retrieved_at=meta.get("retrieved_at", utc_now()), sha256=meta.get("sha256"),
                      time_semantics=time_semantics, notes=notes)
