"""Dimensional XBRL facts (customer concentration) from filing instance documents.

The company-facts API only carries facts without dimensions. Customer concentration is reported with
dimensions - us-gaap:ConcentrationRiskPercentage1 qualified by ConcentrationRiskByBenchmarkAxis (revenue,
receivables, ...) and MajorCustomersAxis (Customer1Member, AmazonMember, TopTenCustomersMember, ...) - so it must
be read from each filing's XBRL instance. www.sec.gov requires a declared User-Agent (set SEC_USER_AGENT).

Series built from the facts
---------------------------
top1_share     largest single-customer share of revenue in the quarter (3-month periods only)
topN_share     share of a named group (e.g. TopTenCustomersMember) when the company reports one
Each value keeps the accession number and filing date of the filing that first reported it.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pandas as pd

NS_XBRLI = "http://www.xbrl.org/2003/instance"
NS_XBRLDI = "http://xbrl.org/2006/xbrldi"
CONCEPT = "ConcentrationRiskPercentage1"
REVENUE_BENCHMARKS = ("SalesRevenueNetMember", "RevenueFromContractWithCustomerMember", "RevenuesMember",
                      "SalesRevenueGoodsNetMember", "RevenueBenchmarkMember")
_GROUP_WORDS = re.compile(r"(Customers|Top|Group|Other|All)")
_GROUP_COUNT = re.compile(r"^(Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten)Customer")


def is_group_member(member: str) -> bool:
    """'TopTenCustomers', 'FiveCustomers', 'TwoCustomer' are groups; 'CustomerTwo', 'CustomerA', 'Amazon',
    'MajorCustomerOne' are single customers."""
    name = member[:-6] if member.endswith("Member") else member
    return bool(_GROUP_WORDS.search(name) or _GROUP_COUNT.match(name))


def parse_instance(xml_bytes: bytes) -> pd.DataFrame:
    """All ConcentrationRiskPercentage1 facts in an XBRL instance with their period and dimensions."""
    root = ET.fromstring(xml_bytes)
    contexts = {}
    for ctx in root.iter(f"{{{NS_XBRLI}}}context"):
        cid = ctx.get("id")
        start = ctx.find(f".//{{{NS_XBRLI}}}startDate")
        end = ctx.find(f".//{{{NS_XBRLI}}}endDate")
        inst = ctx.find(f".//{{{NS_XBRLI}}}instant")
        dims = {}
        for m in ctx.iter(f"{{{NS_XBRLDI}}}explicitMember"):
            dims[m.get("dimension").split(":")[-1]] = (m.text or "").strip().split(":")[-1]
        contexts[cid] = {"start": start.text if start is not None else None,
                         "end": end.text if end is not None else (inst.text if inst is not None else None),
                         "dims": dims}
    rows = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag != CONCEPT:
            continue
        c = contexts.get(el.get("contextRef"))
        if c is None or el.text is None:
            continue
        rows.append({"start": c["start"], "end": c["end"], "value": float(el.text),
                     "dims": "|".join(f"{k}={v}" for k, v in sorted(c["dims"].items()))})
    return pd.DataFrame(rows)


def _dims_dict(s: str) -> dict:
    out = {}
    for part in str(s).split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


def concentration_series(facts: pd.DataFrame, entity_col: str = "entity") -> pd.DataFrame:
    """Turn dimensional facts into top-customer series (long CSV format of ftm.data.csv_io).

    ``facts`` columns: entity, start, end, value, dims, accession, filed. Only revenue-benchmark facts are used.
    Series: customer_top1_share (3-month periods), customer_top1_share_annual (fiscal years), and the same for the
    largest reported customer group (customer_group_share[_annual]). Values are in percent of revenue.
    """
    f = facts.copy()
    f["start"] = pd.to_datetime(f["start"], errors="coerce")
    f["end"] = pd.to_datetime(f["end"], errors="coerce")
    f["filed"] = pd.to_datetime(f["filed"], errors="coerce")
    f = f.dropna(subset=["start", "end", "filed"])
    f["days"] = (f["end"] - f["start"]).dt.days + 1
    f["freq"] = None
    f.loc[(f["days"] >= 80) & (f["days"] <= 100), "freq"] = "quarter"
    f.loc[(f["days"] >= 350) & (f["days"] <= 380), "freq"] = "annual"
    f = f[f["freq"].notna()]
    recs = []
    for r in f.itertuples(index=False):
        d = _dims_dict(r.dims)
        bench = d.get("ConcentrationRiskByBenchmarkAxis", "")
        cust = d.get("MajorCustomersAxis")
        extra = set(d) - {"ConcentrationRiskByBenchmarkAxis", "MajorCustomersAxis", "ConcentrationRiskByTypeAxis"}
        if cust is None or extra or bench not in REVENUE_BENCHMARKS:
            continue
        v = float(r.value)
        v = v * 100.0 if v <= 1.0 else v                     # store as percent
        recs.append({entity_col: getattr(r, entity_col), "end": r.end, "freq": r.freq, "value": v, "member": cust,
                     "kind": "group" if is_group_member(cust) else "single", "accession": r.accession,
                     "filed": r.filed})
    cols = ["entity", "series", "date", "value", "known_at", "source", "unit"]
    if not recs:
        return pd.DataFrame(columns=cols)
    t = pd.DataFrame(recs)
    out = []
    for (ent, freq, end), g in t.groupby([entity_col, "freq", "end"]):
        first_filed = g["filed"].min()
        g0 = g[g["filed"] == first_filed]
        suffix = "" if freq == "quarter" else "_annual"
        for kind, series in (("single", "customer_top1_share"), ("group", "customer_group_share")):
            sub = g0[g0["kind"] == kind]
            if sub.empty:
                continue
            r = sub.loc[sub["value"].idxmax()]
            out.append({"entity": ent, "series": series + suffix, "date": end, "value": float(r["value"]),
                        "known_at": first_filed, "source": f"SEC {r['accession']} ({r['member']})",
                        "unit": "% of revenue"})
    return pd.DataFrame(out, columns=cols).sort_values(["entity", "series", "date"]).reset_index(drop=True)
