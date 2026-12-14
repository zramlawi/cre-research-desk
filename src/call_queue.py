"""Turn data-quality issues into a prioritized daily outreach queue.

One call can clear several issues, so issues are grouped by the contact who can
resolve them. Priority weighs issue severity, how stale the records are, how much
square footage is at stake, and how likely the contact is to pick up.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .quality import SEVERITY_WEIGHT


def build_queue(props: pd.DataFrame, contacts: pd.DataFrame, issues: pd.DataFrame,
                n_calls: int = 50, as_of: date | None = None) -> pd.DataFrame:
    as_of = pd.Timestamp(as_of or date.today())
    if issues.empty:
        return pd.DataFrame()
    iss = issues.dropna(subset=["contact_id"]).merge(
        props[["property_id", "rba_sf", "last_verified"]], on="property_id", how="left")
    iss["w"] = iss.severity.map(SEVERITY_WEIGHT)
    iss["days_stale"] = (as_of - iss.last_verified).dt.days

    g = iss.groupby("contact_id").agg(
        properties=("property_id", "nunique"),
        issues=("rule", "size"),
        severity_pts=("w", "sum"),
        sf_at_stake=("rba_sf", lambda s: s.loc[~iss.loc[s.index, "property_id"].duplicated()].sum()),
        max_days_stale=("days_stale", "max"),
    ).reset_index()
    g = g.merge(contacts, on="contact_id", how="left")

    staleness = 1 + np.clip(g.max_days_stale / 365, 0, 2)
    size = np.log10(g.sf_at_stake.clip(lower=1_000))
    reach = 0.5 + g.responsiveness.fillna(0.5)
    g["priority"] = (g.severity_pts * staleness * size * reach).round(1)
    g = g.sort_values("priority", ascending=False).head(n_calls).reset_index(drop=True)
    g.index = g.index + 1
    return g[["name", "company", "role", "phone", "properties", "issues", "severity_pts",
              "sf_at_stake", "max_days_stale", "responsiveness", "priority", "contact_id"]]


def call_script(contact: pd.Series, issues: pd.DataFrame, props: pd.DataFrame) -> str:
    """Investigative interview script for one contact."""
    mine = issues[issues.contact_id == contact.contact_id].merge(
        props[["property_id", "address"]], on="property_id")
    generic = contact["name"] in ("Ownership contact", "Leasing contact") or not isinstance(contact["name"], str)
    first = "there" if generic else contact["name"].split()[0]
    lines = [
        f"**Opener:** Hi {first}, this is [your name], a research consultant. I'm updating our "
        f"records on {mine.property_id.nunique()} of your properties and want to make sure your "
        f"listings and buildings are shown accurately to the market. Do you have five minutes?",
        "",
    ]
    for addr, grp in mine.groupby("address"):
        lines.append(f"**{addr}**")
        for q in grp.sort_values("severity", key=lambda s: s.map(SEVERITY_WEIGHT), ascending=False).question:
            lines.append(f"- {q}")
        lines.append("")
    lines.append("**Before you hang up:** Anything new coming to market, recent deals you closed, or "
                 "projects breaking ground that we should know about? Also, how are your listings "
                 "performing, and would a quick walkthrough of the listing analytics help?")
    return "\n".join(lines)
