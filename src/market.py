"""Submarket statistics, a written market story, and listing performance reviews."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


def submarket_stats(props: pd.DataFrame, exclude_ids: set[str] | None = None,
                    as_of: date | None = None) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of or date.today())
    p = props.copy()
    if exclude_ids:
        p = p[~p.property_id.isin(exclude_ids)]
    existing = p[p.building_status == "Existing"]
    pipe = p[p.building_status == "Under Construction"]
    recent = p[p.last_sale_date >= as_of - pd.Timedelta(days=365)]

    def wavg(g):
        g = g[g.asking_rent_psf.notna() & (g.available_sf > 0)]
        return np.average(g.asking_rent_psf, weights=g.available_sf) if len(g) else np.nan

    s = existing.groupby("submarket").agg(buildings=("property_id", "size"),
                                          inventory_sf=("rba_sf", "sum"),
                                          available_sf=("available_sf", "sum"))
    s["availability_rate"] = (s.available_sf / s.inventory_sf * 100).round(1)
    s["avg_asking_rent"] = existing.groupby("submarket").apply(wavg, include_groups=False).round(2)
    s["under_construction_sf"] = pipe.groupby("submarket").rba_sf.sum()
    s["pipeline_pct_inventory"] = (s.under_construction_sf / s.inventory_sf * 100).round(1)
    s["sales_12m"] = recent.groupby("submarket").size()
    s["sales_volume_12m"] = recent.groupby("submarket").last_sale_price.sum()
    return s.fillna({"under_construction_sf": 0, "pipeline_pct_inventory": 0,
                     "sales_12m": 0, "sales_volume_12m": 0}).reset_index()


def market_story(stats: pd.DataFrame, ptype: str) -> str:
    if stats.empty:
        return "Not enough data to describe this market."
    tot_inv, tot_av = stats.inventory_sf.sum(), stats.available_sf.sum()
    rate = tot_av / tot_inv * 100
    tight = stats.loc[stats.availability_rate.idxmin()]
    loose = stats.loc[stats.availability_rate.idxmax()]
    rent_hi = stats.loc[stats.avg_asking_rent.idxmax()] if stats.avg_asking_rent.notna().any() else None
    pipe = stats.loc[stats.pipeline_pct_inventory.idxmax()]
    vol = stats.sales_volume_12m.sum()
    parts = [
        f"**{ptype}** across the tracked Southern California submarkets totals "
        f"{tot_inv / 1e6:,.1f}M SF, with {rate:.1f}% currently available.",
        f"{tight.submarket} is the tightest submarket at {tight.availability_rate:.1f}% availability, "
        f"while {loose.submarket} has the most room for tenants at {loose.availability_rate:.1f}%.",
    ]
    if rent_hi is not None:
        parts.append(f"{rent_hi.submarket} commands the highest asking rents, averaging "
                     f"${rent_hi.avg_asking_rent:,.2f}/SF/yr.")
    if pipe.pipeline_pct_inventory > 0:
        parts.append(f"The largest development pipeline relative to existing stock is in {pipe.submarket}, "
                     f"where {pipe.under_construction_sf / 1e3:,.0f}K SF under construction equals "
                     f"{pipe.pipeline_pct_inventory:.1f}% of inventory; new deliveries there could push "
                     f"availability up.")
    parts.append(f"Trailing-12-month recorded sales total ${vol / 1e6:,.1f}M across "
                 f"{int(stats.sales_12m.sum())} transactions.")
    return " ".join(parts)


def listing_review(listings: pd.DataFrame, props: pd.DataFrame, broker_id: str,
                   as_of: date | None = None) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of or date.today())
    L = listings.copy()
    L["days_on_market"] = (as_of - L.date_listed).dt.days
    grp = L.groupby(["submarket", "property_type"])
    L["dom_median"] = grp.days_on_market.transform("median")
    L["rent_median"] = grp.asking_rent_psf.transform("median")
    L["views_median"] = grp.views_30d.transform("median")
    mine = L[L.broker_id == broker_id].merge(props[["property_id", "address"]].drop_duplicates("property_id"),
                                             on="property_id", how="left")

    def flags(r):
        f = []
        if r.photos < 5:
            f.append(f"Only {r.photos} photos; listings with more photos tend to get more views")
        if pd.notna(r.asking_rent_psf) and pd.notna(r.rent_median) and r.asking_rent_psf > 3 * r.rent_median:
            f.append(f"Asking ${r.asking_rent_psf:.2f} is {r.asking_rent_psf / r.rent_median:.0f}x the submarket median; likely a data-entry error, confirm with broker")
        elif pd.notna(r.asking_rent_psf) and pd.notna(r.rent_median) and r.asking_rent_psf > 1.15 * r.rent_median:
            f.append(f"Asking ${r.asking_rent_psf:.2f} is {r.asking_rent_psf / r.rent_median - 1:.0%} above submarket median")
        if pd.isna(r.asking_rent_psf):
            f.append("No asking rent shown; 'call for pricing' can suppress inquiries")
        if r.days_on_market > 1.5 * r.dom_median:
            f.append(f"{r.days_on_market} days on market vs {r.dom_median:.0f}-day median")
        if r.views_30d < 0.6 * r.views_median:
            f.append("Views well below comparable listings")
        if r.views_30d > 0 and r.leads_30d == 0:
            f.append("Getting views but no leads; check description and contact info")
        return f

    mine["flags"] = mine.apply(flags, axis=1)
    mine["health"] = np.select([mine["flags"].str.len() >= 3, mine["flags"].str.len() >= 1],
                               ["Needs attention", "Watch"], "Healthy")
    return mine[["listing_id", "address", "submarket", "property_type", "space_sf", "asking_rent_psf",
                 "rent_median", "days_on_market", "dom_median", "photos", "views_30d", "leads_30d",
                 "health", "flags"]]
