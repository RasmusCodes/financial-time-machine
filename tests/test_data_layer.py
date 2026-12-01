"""SEC point-in-time extraction, tag splicing, CSV upload and dimensional XBRL parsing on small fixtures."""
import numpy as np
import pandas as pd
import pytest

from ftm.data.csv_io import CSVValidationError, first_reported, read_series_csv
from ftm.data.sec import build_concept, company_metrics, quarterly_panel
from ftm.data.xbrl_dims import concentration_series, is_group_member, parse_instance


def _fact(start, end, val, accn, filed, form="10-Q"):
    d = {"end": end, "val": val, "accn": accn, "form": form, "filed": filed}
    if start:
        d["start"] = start
    return d


def companyfacts_fixture():
    """Two fiscal years of revenue: Q1-Q3 reported as 3-month facts, Q4 only through the annual 10-K;
    year 2 switches tag (SalesRevenueNet -> RevenueFromContract...) and restates one comparative."""
    rev_old = [
        _fact("2020-01-01", "2020-03-31", 100.0, "A1", "2020-05-01"),
        _fact("2020-04-01", "2020-06-30", 110.0, "A2", "2020-08-01"),
        _fact("2020-01-01", "2020-06-30", 210.0, "A2", "2020-08-01"),
        _fact("2020-07-01", "2020-09-30", 120.0, "A3", "2020-11-01"),
        _fact("2020-01-01", "2020-09-30", 330.0, "A3", "2020-11-01"),
        _fact("2020-01-01", "2020-12-31", 460.0, "K1", "2021-02-15", "10-K"),
    ]
    rev_new = [
        _fact("2021-01-01", "2021-03-31", 150.0, "B1", "2021-05-01"),
        _fact("2020-01-01", "2020-03-31", 100.0, "B1", "2021-05-01"),      # comparative, same value
        _fact("2021-01-01", "2021-06-30", 320.0, "B2", "2021-08-01"),      # YTD only (no 3-month fact)
        _fact("2020-01-01", "2020-06-30", 212.0, "B2", "2021-08-01"),      # restated comparative
    ]
    cogs = [_fact("2020-01-01", "2020-03-31", 60.0, "A1", "2020-05-01"),
            _fact("2021-01-01", "2021-03-31", 80.0, "B1", "2021-05-01")]
    tiny = [_fact("2021-01-01", "2021-03-31", 0.5, "B1", "2021-05-01")]
    return {"facts": {"us-gaap": {
        "SalesRevenueNet": {"units": {"USD": rev_old}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": rev_new}},
        "CostOfRevenue": {"units": {"USD": cogs}},
        "CostOfGoodsAndServicesSold": {"units": {"USD": [_fact("2022-01-01", "2022-03-31", 0.4, "C1", "2022-05-01")]}},
    }}}


def test_quarters_derived_point_in_time():
    cf = companyfacts_fixture()
    rev = build_concept(cf, "revenue")
    first = rev.first()
    q4 = first.loc[pd.Timestamp("2020-12-31")]
    assert q4["val"] == pytest.approx(130.0)                    # 460 - 330
    assert q4["filed"] == pd.Timestamp("2021-02-15")            # known only when the 10-K was filed
    q2_21 = first.loc[pd.Timestamp("2021-06-30")]
    assert q2_21["val"] == pytest.approx(170.0)                 # 320 - 150 across one tag's YTD facts
    assert q2_21["filed"] == pd.Timestamp("2021-08-01")
    roles = {e["tag"]: e["role"] for e in rev.splice_log}
    assert "spliced" in roles.values()


def test_asof_uses_restated_comparative_but_never_the_future():
    cf = companyfacts_fixture()
    rev = build_concept(cf, "revenue")
    old = rev.asof(pd.Timestamp("2020-06-30"), pd.Timestamp("2020-12-31"))
    assert old["val"] == pytest.approx(110.0)                   # as first reported
    new = rev.asof(pd.Timestamp("2020-06-30"), pd.Timestamp("2021-08-01"))
    # the restated 6M comparative (212) minus Q1 (100) = 112, filed with the 2021 Q2 10-Q
    assert new["val"] == pytest.approx(112.0)
    assert rev.asof(pd.Timestamp("2021-06-30"), pd.Timestamp("2021-07-31")) is None


def test_growth_uses_same_time_comparative():
    cf = companyfacts_fixture()
    panel = quarterly_panel(cf, ["revenue", "cogs"])
    m = company_metrics(panel, "TEST", min_date="2020-01-01")
    g = m[m.metric == "revenue_yoy"].set_index("period_end")["value"]
    assert g.loc[pd.Timestamp("2021-03-31")] == pytest.approx(50.0)
    assert g.loc[pd.Timestamp("2021-06-30")] == pytest.approx(100 * (170 / 112 - 1))


def test_tiny_disjoint_tag_is_not_spliced():
    cf = companyfacts_fixture()
    cogs = build_concept(cf, "cogs")
    roles = {e["tag"]: e["role"] for e in cogs.splice_log}
    assert roles.get("CostOfGoodsAndServicesSold") == "rejected"
    assert pd.Timestamp("2022-03-31") not in cogs.first().index


def test_period_ends_a_day_apart_are_one_quarter():
    cf = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        _fact("2010-05-03", "2010-08-01", 811.0, "A1", "2010-08-30"),
        _fact("2010-05-02", "2010-07-31", 811.0, "B1", "2011-08-30"),      # same quarter dated a day earlier
        _fact("2010-08-02", "2010-10-31", 844.0, "A2", "2010-12-07")]}}}}}
    rev = build_concept(cf, "revenue")
    first = rev.first()
    assert list(first.index) == [pd.Timestamp("2010-08-01"), pd.Timestamp("2010-10-31")]
    assert first.loc[pd.Timestamp("2010-08-01"), "filed"] == pd.Timestamp("2010-08-30")


def test_csv_long_and_wide():
    long_csv = "date,value,series,known_at\n2024-03-31,1.0,gm,2024-05-01\n2024-06-30,2.0,gm,2024-08-01\n" \
               "2024-06-30,2.5,gm,2024-11-01\n"
    df, warns = read_series_csv(long_csv)
    assert len(df) == 3 and any("revised" in w for w in warns)
    fr = first_reported(df)
    assert fr.loc[fr.date == pd.Timestamp("2024-06-30"), "value"].item() == 2.0
    wide = "period_end,margin,growth\n2024-03-31,40,10\n2024-06-30,,12\n"
    df2, warns2 = read_series_csv(wide)
    assert set(df2.series) == {"margin", "growth"} and len(df2) == 3
    assert any("known_at" in w for w in warns2)
    with pytest.raises(CSVValidationError):
        read_series_csv("x,y\n1,2\n")


INSTANCE = b"""<?xml version="1.0"?>
<xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi"
  xmlns:us-gaap="http://fasb.org/us-gaap/2024" xmlns:co="http://example.com/co">
 <xbrli:context id="c1"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier><xbrli:segment>
   <xbrldi:explicitMember dimension="us-gaap:ConcentrationRiskByBenchmarkAxis">us-gaap:SalesRevenueNetMember</xbrldi:explicitMember>
   <xbrldi:explicitMember dimension="us-gaap:MajorCustomersAxis">co:CustomerOneMember</xbrldi:explicitMember>
 </xbrli:segment></xbrli:entity><xbrli:period><xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate></xbrli:period></xbrli:context>
 <xbrli:context id="c2"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier><xbrli:segment>
   <xbrldi:explicitMember dimension="us-gaap:ConcentrationRiskByBenchmarkAxis">us-gaap:SalesRevenueNetMember</xbrldi:explicitMember>
   <xbrldi:explicitMember dimension="us-gaap:MajorCustomersAxis">co:CustomerTwoMember</xbrldi:explicitMember>
 </xbrli:segment></xbrli:entity><xbrli:period><xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate></xbrli:period></xbrli:context>
 <xbrli:context id="c3"><xbrli:entity><xbrli:identifier scheme="x">1</xbrli:identifier><xbrli:segment>
   <xbrldi:explicitMember dimension="us-gaap:ConcentrationRiskByBenchmarkAxis">us-gaap:SalesRevenueNetMember</xbrldi:explicitMember>
   <xbrldi:explicitMember dimension="us-gaap:MajorCustomersAxis">co:TopTenCustomersMember</xbrldi:explicitMember>
 </xbrli:segment></xbrli:entity><xbrli:period><xbrli:startDate>2026-07-01</xbrli:startDate><xbrli:endDate>2026-09-30</xbrli:endDate></xbrli:period></xbrli:context>
 <us-gaap:ConcentrationRiskPercentage1 contextRef="c1" unitRef="pure" decimals="2">0.41</us-gaap:ConcentrationRiskPercentage1>
 <us-gaap:ConcentrationRiskPercentage1 contextRef="c2" unitRef="pure" decimals="2">0.28</us-gaap:ConcentrationRiskPercentage1>
 <us-gaap:ConcentrationRiskPercentage1 contextRef="c3" unitRef="pure" decimals="2">0.99</us-gaap:ConcentrationRiskPercentage1>
</xbrli:xbrl>"""


def test_dimensional_parser_and_series():
    facts = parse_instance(INSTANCE)
    assert len(facts) == 3
    out = concentration_series(facts.assign(entity="CO", accession="0000000000-26-000001", filed="2026-11-05"))
    top1 = out[out.series == "customer_top1_share"]
    grp = out[out.series == "customer_group_share"]
    assert top1["value"].item() == pytest.approx(41.0) and "CustomerOneMember" in top1["source"].item()
    assert grp["value"].item() == pytest.approx(99.0)


@pytest.mark.parametrize("member,group", [("TopTenCustomersMember", True), ("FiveCustomersMember", True),
                                          ("TwoCustomerMember", True), ("CustomerTwoMember", False),
                                          ("CustomerAMember", False), ("AmazonMember", False),
                                          ("MajorCustomerOneMember", False)])
def test_group_member_rule(member, group):
    assert is_group_member(member) is group
