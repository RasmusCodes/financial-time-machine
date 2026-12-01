"""Point-in-time quarterly fundamentals from SEC XBRL company facts (data.sec.gov, public domain).

What the API gives
------------------
``companyfacts`` lists every standard-taxonomy (us-gaap) value a company has filed: the concept, the period
(start/end for flows, end only for balances), the value, and the filing that reported it (accession number, form,
filing date). The same period appears many times: first in its own 10-Q/10-K, later as a comparative.

Point-in-time rules used here
-----------------------------
* known_at = the filing date of the filing that made a value public. Nothing is used before that date.
* Quarterly flows come straight from 3-month facts when they exist. Otherwise they are derived from year-to-date
  facts that share a fiscal-year start: Q2 = 6M - 3M, Q3 = 9M - 6M, Q4 = 12M - 9M; a derived value is known when
  the later of its two inputs was filed.
* ``first`` = the value as first reported. ``asof(t)`` = the latest value filed on or before t (so year-over-year
  growth uses the comparative the company itself showed in the same filing, which absorbs recasts).
* Tags change over time (e.g. SalesRevenueNet -> RevenueFromContractWithCustomerExcludingAssessedTax in 2018).
  Tags are spliced only when they agree on overlapping periods (median absolute log ratio < 0.5%); otherwise
  the gap is left empty rather than joining two different definitions, which would look like a structural break.
* Only us-gaap standard tags are available: company-specific extension tags are not in this API.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .http import Fetcher, provenance_from_meta

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "10-QT", "20-F", "40-F"}

CONCEPTS: dict[str, dict] = {
    "revenue": {"kind": "flow", "tags": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                                          "SalesRevenueNet", "SalesRevenueGoodsNet",
                                          "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueServicesNet"]},
    "cogs": {"kind": "flow", "tags": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold",
                                      "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
                                      "CostOfServices"]},
    "gross_profit": {"kind": "flow", "tags": ["GrossProfit"]},
    "operating_income": {"kind": "flow", "tags": ["OperatingIncomeLoss"]},
    "net_income": {"kind": "flow", "tags": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]},
    "cfo": {"kind": "flow", "tags": ["NetCashProvidedByUsedInOperatingActivities",
                                     "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]},
    "capex": {"kind": "flow", "tags": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
                                       "PaymentsToAcquireOtherPropertyPlantAndEquipment", "PaymentsForCapitalImprovements"]},
    "receivables": {"kind": "instant", "tags": ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent",
                                                "AccountsNotesAndLoansReceivableNetCurrent"]},
    "inventory": {"kind": "instant", "tags": ["InventoryNet", "InventoryGross"]},
    "payables": {"kind": "instant", "tags": ["AccountsPayableCurrent", "AccountsPayableTradeCurrent"]},
    "rpo": {"kind": "instant", "tags": ["RevenueRemainingPerformanceObligation"]},
    "goodwill": {"kind": "instant", "tags": ["Goodwill"]},
}


def fetch_companyfacts(fetcher: Fetcher, cik: int, ticker: str, max_age_hours: float | None = 24.0):
    data, meta = fetcher.get(COMPANYFACTS_URL.format(cik=int(cik)), f"sec/CIK{int(cik):010d}.json",
                             max_age_hours=max_age_hours)
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    cf = json.loads(data)
    prov = provenance_from_meta(f"sec.companyfacts.{ticker}", "SEC EDGAR XBRL company facts", "public-domain", meta,
                                time_semantics="period start/end of each fact; known_at = filing date",
                                notes="us-gaap standard tags only")
    return cf, prov


def facts_frame(cf: dict, tags, unit_pref=("USD",)) -> pd.DataFrame:
    """Long table of facts for the given tags (forms 10-Q/10-K and amendments)."""
    rows = []
    gaap = cf.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        if tag not in gaap:
            continue
        units = gaap[tag].get("units", {})
        unit = next((u for u in unit_pref if u in units), None)
        if unit is None:
            continue
        for f in units[unit]:
            if f.get("form") not in FORMS:
                continue
            rows.append({"tag": tag, "start": f.get("start"), "end": f["end"], "val": float(f["val"]),
                         "accn": f["accn"], "form": f["form"], "filed": f["filed"], "fy": f.get("fy"),
                         "fp": f.get("fp"), "frame": f.get("frame")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["end"] = pd.to_datetime(df["end"], format="%Y-%m-%d")
    df["start"] = pd.to_datetime(df["start"], format="%Y-%m-%d", errors="coerce")
    df["filed"] = pd.to_datetime(df["filed"], format="%Y-%m-%d")
    df["days"] = (df["end"] - df["start"]).dt.days + 1
    return df


def _flow_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """All quarterly observations (reported or derived) for a flow concept, one row per (period, filing)."""
    out = []
    df = df[df["start"].notna()]
    q = df[(df["days"] >= 80) & (df["days"] <= 100)]
    for r in q.itertuples(index=False):
        out.append((r.start, r.end, r.val, r.filed, r.accn, r.form, "reported", r.tag))
    # year-to-date differences: same start, consecutive ends ~one quarter apart; first- and latest-filed versions
    if not df.empty:
        allv = df.sort_values("filed")
        first = allv.groupby(["start", "end"], as_index=False).first()
        latest = allv.groupby(["start", "end"], as_index=False).last()
        for table, label in ((first, "first"), (latest, "latest")):
            for start, grp in table.groupby("start"):
                grp = grp.sort_values("end")
                ends, vals = grp["end"].tolist(), grp["val"].tolist()
                filed, accn = grp["filed"].tolist(), grp["accn"].tolist()
                form, tag = grp["form"].tolist(), grp["tag"].tolist()
                for i in range(1, len(ends)):
                    gap = (ends[i] - ends[i - 1]).days
                    if 80 <= gap <= 100:
                        j = i if filed[i] >= filed[i - 1] else i - 1
                        out.append((ends[i - 1] + pd.Timedelta(days=1), ends[i], vals[i] - vals[i - 1],
                                    max(filed[i - 1], filed[i]), accn[j], form[j], f"ytd_diff_{label}",
                                    tag[i] if tag[i] == tag[i - 1] else f"{tag[i]}-{tag[i - 1]}"))
    c = pd.DataFrame(out, columns=["start", "end", "val", "filed", "accn", "form", "method", "tag"])
    return c.drop_duplicates(subset=["end", "filed", "val"]).reset_index(drop=True)


def _instant_candidates(df: pd.DataFrame) -> pd.DataFrame:
    inst = df[df["start"].isna()]
    return inst[["end", "val", "filed", "accn", "form", "tag"]].assign(start=pd.NaT, method="reported")


def canonical_ends(ends: pd.Series, tol_days: int = 7) -> dict:
    """Map period ends that differ by a few days to one date (the one reported most often).

    Early XBRL filings sometimes date the same quarter differently (CAT 2011-03-30 vs 03-31, NVIDIA 2010-07-31 vs
    08-01 on a 52/53-week calendar); without this they become two quarters.
    """
    uniq = sorted(pd.to_datetime(ends.dropna().unique()))
    clusters: list[list] = []
    for e in uniq:
        if clusters and (e - clusters[-1][-1]).days <= tol_days:
            clusters[-1].append(e)
        else:
            clusters.append([e])
    counts = pd.to_datetime(ends.dropna()).value_counts()
    mapping = {}
    for cl in clusters:
        canon = max(cl, key=lambda e: (counts.get(e, 0), e))
        for e in cl:
            mapping[e] = canon
    return mapping


def _rel_diff(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-9)


def _quarterly_levels(df: pd.DataFrame, kind: str) -> pd.Series:
    c = _flow_candidates(df) if kind == "flow" else _instant_candidates(df)
    if c.empty:
        return pd.Series(dtype=float)
    return c.sort_values("filed").groupby("end")["val"].first()


def _match_end(target: pd.Timestamp, ends: pd.Series, tol: int = 12):
    d = (ends - target).dt.days.abs()
    if d.empty:
        return None
    i = d.idxmin()
    return i if d.loc[i] <= tol else None


@dataclass
class ConceptSeries:
    """All candidate observations for one concept after tag splicing."""

    name: str
    kind: str
    candidates: pd.DataFrame          # start, end, val, filed, accn, form, method, tag
    splice_log: list = field(default_factory=list)

    def first(self) -> pd.DataFrame:
        """As first reported: one row per period end (reported values win ties against derived ones)."""
        c = self.candidates.copy()
        if c.empty:
            return c
        c["rank"] = (c["method"] != "reported").astype(int)
        c = c.sort_values(["end", "filed", "rank"])
        return c.groupby("end", as_index=False).first().drop(columns="rank").set_index("end")

    def asof(self, end: pd.Timestamp, t: pd.Timestamp, tol: int = 12):
        """Latest value for the period ending near ``end`` filed on or before ``t`` (None if unknown)."""
        c = self.candidates
        if c.empty:
            return None
        m = c[((c["end"] - end).dt.days.abs() <= tol) & (c["filed"] <= t)]
        if m.empty:
            return None
        m = m.assign(rank=(m["method"] != "reported").astype(int)).sort_values(["filed", "rank"], ascending=[True, False])
        return m.iloc[-1]


AGREE_TOL = 0.02        # same period reported under two tags: median relative difference below 2% -> same concept
CONTINUITY = 1.6        # disjoint tags: median level within a factor 1.6 of the neighbouring periods


def build_concept(cf: dict, name: str, spec: dict | None = None) -> ConceptSeries:
    """Merge a concept's tags at the level of raw facts, then derive quarters once.

    Merging raw facts (not finished quarters) lets a year-to-date difference use one tag for the 6-month figure
    and another for the 3-month figure, which happens when a company renames a line mid-year.
    """
    spec = spec or CONCEPTS[name]
    kind = spec["kind"]
    keycols = ["start", "end"] if kind == "flow" else ["end"]
    raw = {}
    for tag in spec["tags"]:
        df = facts_frame(cf, [tag])
        if df.empty:
            continue
        df = df[df["start"].notna()] if kind == "flow" else df[df["start"].isna()]
        if not df.empty:
            raw[tag] = df
    empty = pd.DataFrame(columns=["start", "end", "val", "filed", "accn", "form", "method", "tag"])
    if not raw:
        return ConceptSeries(name, kind, empty)

    def by_key(df):
        return df.sort_values("filed").groupby(keycols)["val"].last()

    prio = {t: i for i, t in enumerate(spec["tags"])}
    order = sorted(raw, key=lambda t: (-by_key(raw[t]).size, prio[t]))
    merged = raw[order[0]]
    log = [{"tag": order[0], "role": "primary", "facts": int(by_key(merged).size)}]
    for tag in order[1:]:
        o = raw[tag]
        bk, ok_ = by_key(merged), by_key(o)
        common = bk.index.intersection(ok_.index)
        new_keys = ok_.index.difference(bk.index)
        if len(new_keys) == 0:
            log.append({"tag": tag, "role": "redundant", "overlap": int(len(common))})
            continue
        entry = {"tag": tag, "overlap": int(len(common)), "new_facts": int(len(new_keys))}
        if len(common) >= 1:
            med = float(np.median(_rel_diff(bk.loc[common].values, ok_.loc[common].values)))
            agree = med < AGREE_TOL
            entry["median_rel_diff"] = med
        else:
            qb, qo = _quarterly_levels(merged, kind), _quarterly_levels(o, kind)
            agree = False
            if len(qb) and len(qo):
                # compare the new tag's first periods with the base's periods closest in time
                first_new = qo.sort_index().iloc[:4]
                dist = np.abs((qb.index.values[:, None] - first_new.index.values[None, :]).astype("timedelta64[D]").astype(float)).min(axis=1)
                near_base = qb.iloc[np.argsort(dist)[:4]]
                mb, mo = float(np.median(np.abs(near_base))), float(np.median(np.abs(first_new)))
                ratio = max(mb, mo) / max(min(mb, mo), 1e-9)
                agree = ratio < CONTINUITY
                entry["level_ratio"] = ratio
        if agree:
            # keep every fact of the agreeing tag: overlapping periods add later filings' versions (restated
            # comparatives), which the as-of lookups need
            merged = pd.concat([merged, o], ignore_index=True)
            entry["role"] = "spliced"
        else:
            entry["role"] = "rejected"
        log.append(entry)
    cand = _flow_candidates(merged) if kind == "flow" else _instant_candidates(merged)
    if not cand.empty:
        mp = canonical_ends(cand["end"])
        n_moved = int((cand["end"].map(mp) != cand["end"]).sum())
        if n_moved:
            cand = cand.assign(end=cand["end"].map(mp)).drop_duplicates(subset=["end", "filed", "val"])
            log.append({"role": "period-end merge", "rows_redated": n_moved})
    return ConceptSeries(name, kind, cand.reset_index(drop=True) if not cand.empty else empty, log)


def quarterly_panel(cf: dict, concepts=None) -> dict[str, ConceptSeries]:
    return {c: build_concept(cf, c) for c in (concepts or CONCEPTS)}


# ---------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------

METRICS = {
    "revenue_yoy": "Revenue growth, year over year (%)",
    "gross_margin": "Gross margin (%)",
    "operating_margin": "Operating margin (%)",
    "capex_to_revenue": "Capital expenditure / revenue (%)",
    "cfo_to_revenue": "Operating cash flow / revenue (%)",
    "cash_conversion_cycle": "Cash conversion cycle, DSO + DIO - DPO (days)",
    "inventory_days": "Inventory days, DIO (days)",
    "rpo_yoy": "Remaining performance obligations (backlog), year over year (%)",
}


def company_metrics(panel: dict[str, ConceptSeries], ticker: str, min_date: str = "2009-01-01") -> pd.DataFrame:
    """Long table (ticker, metric, period_end, value, known_at, detail) - one row per quarter and metric."""
    rev = panel["revenue"].first()
    rows = []
    if rev.empty:
        return pd.DataFrame(columns=["ticker", "metric", "period_end", "value", "known_at", "detail"])
    rev = rev[(rev.index >= pd.Timestamp(min_date)) & (rev["val"] > 0)]

    def first_of(name):
        s = panel.get(name)
        return s.first() if s is not None and not s.candidates.empty else pd.DataFrame()

    gp, cogs, op = first_of("gross_profit"), first_of("cogs"), first_of("operating_income")
    cfo, capex = first_of("cfo"), first_of("capex")
    ar, inv, ap, rpo = first_of("receivables"), first_of("inventory"), first_of("payables"), first_of("rpo")

    def near(tab, end, tol=12):
        if tab.empty:
            return None
        i = _match_end(end, pd.Series(tab.index, index=tab.index), tol)
        return None if i is None else tab.loc[i]

    for end, r in rev.iterrows():
        R = float(r["val"])
        k_rev = r["filed"]
        days_q = max(int((end - r["start"]).days) + 1, 80) if pd.notna(r["start"]) else 91

        def add(metric, value, known, detail):
            if value is None or not np.isfinite(value):
                return
            rows.append({"ticker": ticker, "metric": metric, "period_end": end, "value": float(value),
                         "known_at": known, "detail": detail})

        # revenue growth: this quarter as first reported vs. the year-ago quarter as known at that time
        prev = panel["revenue"].asof(end - pd.Timedelta(days=364), k_rev, tol=12)
        if prev is not None and prev["val"] > 0:
            add("revenue_yoy", 100.0 * (R / prev["val"] - 1.0), k_rev,
                {"accn": r["accn"], "prior_accn": prev["accn"], "revenue": R, "prior_revenue": float(prev["val"]),
                 "tag": r["tag"], "method": r["method"]})
        g = near(gp, end)
        c = near(cogs, end)
        if g is not None:
            add("gross_margin", 100.0 * g["val"] / R, max(k_rev, g["filed"]),
                {"accn": g["accn"], "gross_profit": float(g["val"]), "revenue": R, "source": "GrossProfit"})
        elif c is not None:
            add("gross_margin", 100.0 * (R - c["val"]) / R, max(k_rev, c["filed"]),
                {"accn": c["accn"], "cogs": float(c["val"]), "revenue": R, "source": "revenue - " + c["tag"]})
        o = near(op, end)
        if o is not None:
            add("operating_margin", 100.0 * o["val"] / R, max(k_rev, o["filed"]),
                {"accn": o["accn"], "operating_income": float(o["val"]), "revenue": R})
        cx = near(capex, end)
        if cx is not None:
            add("capex_to_revenue", 100.0 * cx["val"] / R, max(k_rev, cx["filed"]),
                {"accn": cx["accn"], "capex": float(cx["val"]), "revenue": R, "tag": cx["tag"], "method": cx["method"]})
        cf_ = near(cfo, end)
        if cf_ is not None:
            add("cfo_to_revenue", 100.0 * cf_["val"] / R, max(k_rev, cf_["filed"]),
                {"accn": cf_["accn"], "cfo": float(cf_["val"]), "revenue": R, "method": cf_["method"]})
        # working capital (quarter-end balances over quarterly flows, scaled to days)
        a, i_, p_ = near(ar, end, 5), near(inv, end, 5), near(ap, end, 5)
        cost = None
        if c is not None:
            cost = float(c["val"])
        elif g is not None:
            cost = R - float(g["val"])
        if a is not None and i_ is not None and p_ is not None and cost and cost > 0:
            dso = a["val"] / R * days_q
            dio = i_["val"] / cost * days_q
            dpo = p_["val"] / cost * days_q
            known = max(k_rev, a["filed"], i_["filed"], p_["filed"])
            add("cash_conversion_cycle", dso + dio - dpo, known,
                {"dso": float(dso), "dio": float(dio), "dpo": float(dpo), "accn": a["accn"]})
        if i_ is not None and cost and cost > 0:
            add("inventory_days", i_["val"] / cost * days_q, max(k_rev, i_["filed"]),
                {"inventory": float(i_["val"]), "cost_of_revenue": cost, "accn": i_["accn"]})
        rp = near(rpo, end, 5)
        if rp is not None:
            prev_r = panel["rpo"].asof(end - pd.Timedelta(days=364), rp["filed"], tol=12)
            if prev_r is not None and prev_r["val"] > 0:
                add("rpo_yoy", 100.0 * (rp["val"] / prev_r["val"] - 1.0), rp["filed"],
                    {"accn": rp["accn"], "rpo": float(rp["val"]), "prior_rpo": float(prev_r["val"])})
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["metric", "period_end"]).reset_index(drop=True)
    return out


def concept_table(panel: dict[str, ConceptSeries], ticker: str) -> pd.DataFrame:
    """As-first-reported quarterly values of every concept (for export; SEC data are public domain)."""
    rows = []
    for name, cs in panel.items():
        f = cs.first()
        for end, r in f.iterrows():
            rows.append({"ticker": ticker, "concept": name, "period_end": end, "value": float(r["val"]),
                         "known_at": r["filed"], "accn": r["accn"], "form": r["form"], "tag": r["tag"],
                         "method": r["method"]})
    return pd.DataFrame(rows)
