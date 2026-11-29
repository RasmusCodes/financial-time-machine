"""Company universe (src/ftm/config/companies.yaml)."""
from __future__ import annotations

from importlib import resources

import yaml


def load_universe() -> dict:
    with resources.files("ftm").joinpath("config/companies.yaml").open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def companies() -> list[dict]:
    return load_universe()["companies"]


def company(ticker: str) -> dict:
    for c in companies():
        if c["ticker"].upper() == ticker.upper():
            return c
    raise KeyError(ticker)
