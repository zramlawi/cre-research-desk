"""Rule-based data-quality engine for CRE property and listing records.

Each rule returns issues tied to a property, a severity, the contact who can
resolve it, and the interview question a researcher would ask on the call.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

SEVERITY_WEIGHT = {"High": 3, "Medium": 2, "Low": 1}

# rule -> (severity, who resolves it, question to ask)
RULES = {
    "MISSING_OWNER": ("High", "broker",
                      "Who is the current owner of {address}, and who is the best contact on the ownership side?"),
    "MISSING_YEAR_BUILT": ("Medium", "owner",
                           "What year was {address} built, and has it had a major renovation since?"),
    "MISSING_RENT": ("Medium", "broker",
                     "What is the asking rent on the available space at {address}, and is it NNN, gross or modified gross?"),
    "MISSING_BROKER": ("Medium", "owner",
                       "Is the {available_sf:,} SF at {address} still available, and which brokerage is handling leasing?"),
    "AVAIL_GT_RBA": ("High", "broker",
                     "Our record shows {available_sf:,} SF available in a {rba_sf:,} SF building at {address}. Can you confirm the building size and the space actually available?"),
    "RENT_OUTLIER": ("Medium", "broker",
                     "We have the asking rent at {address} as ${asking_rent_psf:,.2f}/SF/yr, well outside the {submarket} range. Can you confirm the current asking rate?"),
    "STATUS_CONFLICT": ("High", "owner",
                        "{address} shows as {building_status} with a {year_built} year built. Has construction delivered, and when did it receive its certificate of occupancy?"),
    "SALE_PRICE_OUTLIER": ("Medium", "owner",
                           "Can you confirm the sale price and closing date for {address}? Our recorded price per SF looks off."),
    "DUPLICATE_ADDRESS": ("High", "owner",
                          "We may have {address} recorded twice. Is this one building or separate parcels/buildings on the same site?"),
    "STALE_VERIFIED": ("Low", "broker",
                       "It has been a while since we confirmed {address}. Has anything changed: availability, rent, ownership or tenants?"),
    "STALE_LISTING": ("Medium", "broker",
                      "The space at {address} has been listed a long time. Is it still available, and has the asking rate or term changed?"),
}

REQUIRED_FIELDS = ["address", "submarket", "property_type", "building_status", "year_built",
                   "rba_sf", "owner_name"]


def _robust_z(s: pd.Series) -> pd.Series:
    med = s.median()
    mad = (s - med).abs().median()
    if not mad or np.isnan(mad):
        return pd.Series(0.0, index=s.index)
    return 0.6745 * (s - med) / mad


def run_checks(props: pd.DataFrame, listings: pd.DataFrame | None = None,
               as_of: date | None = None, stale_days: int = 120,
               rules: set[str] | None = None) -> pd.DataFrame:
    """Run every rule, or only `rules` when given (e.g. the ones an uploaded file has fields for)."""
    as_of = pd.Timestamp(as_of or date.today())
    issues: list[dict] = []

    def add(mask: pd.Series, rule: str, detail_fn):
        for _, r in props[mask.fillna(False)].iterrows():
            issues.append(dict(property_id=r.property_id, rule=rule, detail=detail_fn(r)))

    p = props
    add(p.owner_name.isna(), "MISSING_OWNER", lambda r: "Owner not recorded")
    add(p.year_built.isna(), "MISSING_YEAR_BUILT", lambda r: "Year built not recorded")
    add((p.available_sf > 0) & p.asking_rent_psf.isna(), "MISSING_RENT",
        lambda r: f"{r.available_sf:,.0f} SF available, no asking rent")
    add((p.available_sf > 0) & p.leasing_broker_id.isna(), "MISSING_BROKER",
        lambda r: "Space available but no leasing contact")
    add(p.available_sf > p.rba_sf, "AVAIL_GT_RBA",
        lambda r: f"Available {r.available_sf:,.0f} SF > RBA {r.rba_sf:,.0f} SF")

    # Rent outliers within submarket + property type (robust z on log rent)
    rent = p[p.asking_rent_psf > 0].copy()
    rent["z"] = rent.groupby(["submarket", "property_type"]).asking_rent_psf.transform(
        lambda s: _robust_z(np.log(s)))
    out_ids = set(rent.loc[rent.z.abs() > 3.5, "property_id"])
    add(p.property_id.isin(out_ids), "RENT_OUTLIER",
        lambda r: f"${r.asking_rent_psf:,.2f}/SF/yr is atypical for {r.submarket} {r.property_type}")

    yb = p.year_built.astype("float")
    add((p.building_status == "Under Construction") & (yb < as_of.year - 1), "STATUS_CONFLICT",
        lambda r: f"Under Construction but built {r.year_built}")
    add((p.building_status == "Existing") & (yb > as_of.year), "STATUS_CONFLICT",
        lambda r: f"Existing but year built {r.year_built} is in the future")

    sold = p[(p.last_sale_price > 0) & (p.rba_sf > 0)].copy()
    if len(sold) and sold.rba_sf.notna().any():
        sold["ppsf"] = sold.last_sale_price / sold.rba_sf
        sold["z"] = sold.groupby("property_type").ppsf.transform(lambda s: _robust_z(np.log(s)))
        bad = set(sold.loc[sold.z.abs() > 3.5, "property_id"])
        add(p.property_id.isin(bad), "SALE_PRICE_OUTLIER",
            lambda r: f"${r.last_sale_price / r.rba_sf:,.0f}/SF sale price is atypical")

    key = p.address.str.lower().str.strip() + "|" + p.submarket
    add(key.duplicated(keep=False), "DUPLICATE_ADDRESS", lambda r: "Address appears more than once")

    age = (as_of - p.last_verified).dt.days
    add(age > stale_days, "STALE_VERIFIED", lambda r: f"Last verified {(as_of - r.last_verified).days} days ago")

    if listings is not None and len(listings):
        dom = (as_of - listings.date_listed).dt.days
        old = set(listings.loc[dom > 365, "property_id"])
        add(p.property_id.isin(old), "STALE_LISTING", lambda r: "Listing active > 365 days")

    df = pd.DataFrame(issues, columns=["property_id", "rule", "detail"])
    if rules is not None:
        df = df[df.rule.isin(rules)].reset_index(drop=True)
    if df.empty:
        return df.assign(severity=[], resolver=[], question=[], contact_id=[])
    df["severity"] = df.rule.map(lambda k: RULES[k][0])
    df["resolver"] = df.rule.map(lambda k: RULES[k][1])

    merged = df.merge(p, on="property_id", how="left")

    def contact(r):
        first = r.leasing_broker_id if r.resolver == "broker" else r.owner_contact_id
        backup = r.owner_contact_id if r.resolver == "broker" else r.leasing_broker_id
        return first if isinstance(first, str) else (backup if isinstance(backup, str) else None)

    def question(r):
        vals = {k: r[k] for k in ["address", "submarket", "building_status"]}
        vals.update(available_sf=int(r.available_sf) if pd.notna(r.available_sf) else 0,
                    rba_sf=int(r.rba_sf) if pd.notna(r.rba_sf) else 0,
                    asking_rent_psf=float(r.asking_rent_psf) if pd.notna(r.asking_rent_psf) else 0.0,
                    year_built=r.year_built if pd.notna(r.year_built) else "unknown")
        return RULES[r.rule][2].format(**vals)

    df["contact_id"] = merged.apply(contact, axis=1).values
    df["question"] = merged.apply(question, axis=1).values
    return df


def quality_scores(props: pd.DataFrame, issues: pd.DataFrame,
                   fields: list[str] | None = None) -> pd.DataFrame:
    """Per-property completeness (% required fields present) and quality score (0-100)."""
    out = props[["property_id", "address", "submarket", "property_type"]].copy()
    req = [f for f in REQUIRED_FIELDS if fields is None or f in fields] or ["address"]
    out["completeness"] = props[req].notna().mean(axis=1).mul(100).round(0)
    pen = (issues.assign(w=issues.severity.map(SEVERITY_WEIGHT) * 8)
           .groupby("property_id").w.sum()) if len(issues) else pd.Series(dtype=float)
    out["issues"] = out.property_id.map(issues.groupby("property_id").size()).fillna(0).astype(int) if len(issues) else 0
    out["quality_score"] = (100 - out.property_id.map(pen).fillna(0)).clip(lower=0)
    return out
