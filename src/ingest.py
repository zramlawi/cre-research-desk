"""Load a user's own property export (CSV or Excel) into the workbench.

Real exports never share column names, so headers are matched against common
variants ("Property Address", "RBA", "Rent/SF/Yr", "True Owner", ...). Any field
the file doesn't have is simply left out, and the checks that need it are skipped
rather than flagging every record.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# canonical field -> header variants (compared after lower-casing and stripping punctuation)
FIELDS: dict[str, tuple[str, list[str]]] = {
    "property_id": ("Property ID", ["property id", "propertyid", "id", "pid", "building id", "record id"]),
    "address": ("Address", ["address", "property address", "building address", "street address", "site address"]),
    "submarket": ("Submarket", ["submarket", "submarket name", "market", "submarket cluster", "city"]),
    "property_type": ("Property type", ["property type", "propertytype", "type", "asset type", "building type"]),
    "building_status": ("Building status", ["building status", "status", "construction status"]),
    "year_built": ("Year built", ["year built", "yearbuilt", "yr built", "built"]),
    "rba_sf": ("Building size (SF)", ["rba", "rba sf", "rentable building area", "building sf", "building size",
                                      "total sf", "square feet", "sf", "gla", "nra", "size sf"]),
    "available_sf": ("Available SF", ["available sf", "total available space sf", "total available space",
                                      "available space", "vacant sf", "sf available", "available"]),
    "asking_rent_psf": ("Asking rent ($/SF)", ["asking rent", "rent sf yr", "rent per sf", "asking rent sf",
                                               "rent sf", "avg asking rent", "rent psf", "rate"]),
    "owner_name": ("Owner", ["owner", "owner name", "true owner", "recorded owner", "ownership"]),
    "owner_contact": ("Owner contact name", ["owner contact", "owner contact name", "true owner contact"]),
    "owner_phone": ("Owner phone", ["owner phone", "true owner phone", "owner contact phone"]),
    "leasing_contact": ("Leasing contact name", ["leasing contact", "leasing agent", "leasing agent name",
                                                 "listing broker", "broker", "broker name", "agent"]),
    "leasing_company": ("Leasing company", ["leasing company", "leasing company name", "brokerage",
                                            "listing company", "broker company"]),
    "leasing_phone": ("Leasing phone", ["leasing phone", "leasing contact phone", "broker phone",
                                        "leasing agent phone", "phone"]),
    "last_sale_price": ("Last sale price", ["last sale price", "sale price", "sold price", "price"]),
    "last_sale_date": ("Last sale date", ["last sale date", "sale date", "sold date", "date sold"]),
    "last_verified": ("Last verified date", ["last verified", "last verified date", "last updated",
                                             "last update", "verified date", "updated"]),
}

# which canonical fields each quality rule depends on
RULE_FIELDS = {
    "MISSING_OWNER": ["owner_name"],
    "MISSING_YEAR_BUILT": ["year_built"],
    "MISSING_RENT": ["available_sf", "asking_rent_psf"],
    "MISSING_BROKER": ["available_sf", "leasing_contact"],
    "AVAIL_GT_RBA": ["available_sf", "rba_sf"],
    "RENT_OUTLIER": ["asking_rent_psf"],
    "STATUS_CONFLICT": ["building_status", "year_built"],
    "SALE_PRICE_OUTLIER": ["last_sale_price", "rba_sf"],
    "DUPLICATE_ADDRESS": ["address"],
    "STALE_VERIFIED": ["last_verified"],
    "STALE_LISTING": [],
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def auto_map(columns: list[str]) -> dict[str, str | None]:
    """Best-guess mapping of canonical field -> column in the file."""
    normed = {_norm(c): c for c in columns}
    used: set[str] = set()
    mapping: dict[str, str | None] = {}
    for field, (_, aliases) in FIELDS.items():
        hit = None
        for a in aliases:                       # exact alias match first
            if a in normed and normed[a] not in used:
                hit = normed[a]
                break
        if hit is None:                         # then "header contains alias" for longer aliases
            for a in aliases:
                if len(a) < 6:
                    continue
                for n, c in normed.items():
                    if a in n and c not in used:
                        hit = c
                        break
                if hit:
                    break
        mapping[field] = hit
        if hit:
            used.add(hit)
    return mapping


def read_file(uploaded) -> pd.DataFrame:
    name = getattr(uploaded, "name", str(uploaded)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    raw = uploaded.read() if hasattr(uploaded, "read") else open(uploaded, "rb").read()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            from io import BytesIO
            return pd.read_csv(BytesIO(raw), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not read the file as CSV.")


def _to_number(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    txt = s.astype(str).str.lower().str.strip()
    mult = np.where(txt.str.contains(r"\d\s*(?:m|mm|million)\b"), 1e6,
                    np.where(txt.str.contains(r"\d\s*k\b"), 1e3, 1.0))
    num = pd.to_numeric(txt.str.replace(r"[^0-9.\-]", "", regex=True).replace("", np.nan), errors="coerce")
    return num * mult


def normalize(df: pd.DataFrame, mapping: dict[str, str | None], rent_is_monthly: bool = False
              ) -> tuple[pd.DataFrame, pd.DataFrame, set[str]]:
    """Return (properties, contacts, provided_fields) in the app's schema."""
    n = len(df)
    out = pd.DataFrame(index=range(n))
    provided = {f for f, c in mapping.items() if c}

    def col(f):
        return df[mapping[f]].reset_index(drop=True) if mapping.get(f) else pd.Series([np.nan] * n)

    out["property_id"] = col("property_id").astype(str) if mapping.get("property_id") else \
        [f"U{i + 1:05d}" for i in range(n)]
    for f in ["address", "submarket", "property_type", "building_status", "owner_name",
              "owner_contact", "owner_phone", "leasing_contact", "leasing_company", "leasing_phone"]:
        s = col(f)
        out[f] = s.where(s.notna(), None).map(lambda v: str(v).strip() if v is not None else None)
        out[f] = out[f].replace({"": None, "nan": None})
    out["address"] = out.address.fillna("(no address) " + out.property_id)
    out["submarket"] = out.submarket.fillna("Unspecified")
    out["property_type"] = out.property_type.fillna("Unspecified")
    out["building_status"] = out.building_status.fillna("Existing").str.title() \
        .replace({"Under Construction": "Under Construction", "Built": "Existing", "Existing": "Existing"})
    out["year_built"] = _to_number(col("year_built")).round().astype("Int64")
    out["rba_sf"] = _to_number(col("rba_sf"))
    out["available_sf"] = _to_number(col("available_sf")).fillna(0)
    rent = _to_number(col("asking_rent_psf"))
    out["asking_rent_psf"] = rent * 12 if rent_is_monthly else rent
    out["last_sale_price"] = _to_number(col("last_sale_price"))
    out["last_sale_date"] = pd.to_datetime(col("last_sale_date"), errors="coerce")
    lv = pd.to_datetime(col("last_verified"), errors="coerce")
    out["last_verified"] = lv.fillna(pd.Timestamp.today().normalize())

    # build contacts from names in the file
    contacts = []
    def cid(prefix, key):
        return f"{prefix}:{key}" if key else None

    out["owner_contact_id"] = [cid("OWN", o) for o in out.owner_name]
    lead_key = out.leasing_contact.fillna(out.leasing_company)
    out["leasing_broker_id"] = [cid("BRK", k) for k in lead_key]

    for o, g in out[out.owner_name.notna()].groupby("owner_name"):
        person = g.owner_contact.dropna()
        phone = g.owner_phone.dropna()
        contacts.append(dict(contact_id=f"OWN:{o}", name=person.iloc[0] if len(person) else "Ownership contact",
                             company=o, role="Owner", phone=phone.iloc[0] if len(phone) else "—",
                             email="", responsiveness=0.5))
    for k, g in out[lead_key.notna()].groupby(lead_key[lead_key.notna()]):
        comp = g.leasing_company.dropna()
        phone = g.leasing_phone.dropna()
        is_person = g.leasing_contact.notna().any()
        contacts.append(dict(contact_id=f"BRK:{k}", name=k if is_person else "Leasing contact",
                             company=comp.iloc[0] if len(comp) else (k if not is_person else "—"),
                             role="Leasing Broker", phone=phone.iloc[0] if len(phone) else "—",
                             email="", responsiveness=0.6))
    contacts = pd.DataFrame(contacts, columns=["contact_id", "name", "company", "role", "phone",
                                               "email", "responsiveness"])
    if "leasing_company" in provided:
        provided.add("leasing_contact")
    props = out.drop(columns=["owner_contact", "owner_phone", "leasing_contact", "leasing_company",
                              "leasing_phone"])
    return props, contacts, provided


def active_rules(provided: set[str]) -> set[str]:
    return {r for r, fields in RULE_FIELDS.items() if all(f in provided for f in fields)}


def template_csv() -> str:
    cols = [label for _, (label, _) in FIELDS.items()]
    example = ["P1001", "1200 Example Ave", "Downtown LA", "Office", "Existing", "1985", "85,000",
               "12,500", "$46.00", "Example Holdings LLC", "Jordan Lee", "(213) 555-0100",
               "Casey Smith", "Example Realty", "(213) 555-0101", "$28,500,000", "2024-03-15", "2026-09-01"]
    return ",".join(f'"{c}"' for c in cols) + "\n" + ",".join(f'"{v}"' for v in example) + "\n"
