"""Extract proposed database updates from free-text call notes.

This is a transparent, rule-based stand-in for an AI research agent. Every
proposed update carries the exact snippet it came from, so the researcher can
validate it against the source before anything touches the database.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Proposal:
    field: str
    value: object
    evidence: str
    confidence: str  # High / Medium / Low


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _snip(text: str, m: re.Match, pad: int = 35) -> str:
    a, b = max(0, m.start() - pad), min(len(text), m.end() + pad)
    return ("…" if a else "") + text[a:b].strip() + ("…" if b < len(text) else "")


PATTERNS = [
    # asking rent: $3.25/SF/mo or $39/SF/yr or $39 psf NNN
    ("asking_rent_psf",
     re.compile(r"\$\s?(\d+(?:\.\d+)?)\s*(?:/\s?(?:sf|sq\.?\s?ft)|psf|per\s+(?:sf|square\s+foot))"
                r"\s*(?:/\s?(mo|month|yr|year)|(?:per\s+)?(month|monthly|year|annual))?"
                r"(?:\s*(nnn|gross|fs|full service|mg|modified gross))?", re.I)),
    ("available_sf",
     re.compile(r"(\d{1,3}(?:,\d{3})+|\d{3,7})\s*(?:sf|square\s+feet|sq\.?\s?ft)\b"
                r"(?=[^.]{0,40}\b(?:available|vacant|open|left|on the market))", re.I)),
    ("rba_sf",
     re.compile(r"(?:building|bldg|total)\s+(?:is|size\s+is|of)?\s*(\d{1,3}(?:,\d{3})+|\d{4,7})\s*(?:sf|square\s+feet|rsf)", re.I)),
    ("year_built", re.compile(r"\bbuilt\s+(?:in\s+)?((?:19|20)\d{2})\b", re.I)),
    ("owner_name",
     re.compile(r"(?i:owned by|owner is|sold to|acquired by|new owner(?: is)?)\s+"
                r"([A-Z][\w&.'-]*(?:\s+(?:[A-Z][\w&.'-]*|of|and|II|III|LLC|LP|Inc\.?))*)")),
    ("last_sale_price",
     re.compile(r"(?:sold|closed|traded|sale)\b[^.$]{0,30}\$\s?(\d+(?:\.\d+)?)\s*(m|mm|million|k)?", re.I)),
    ("building_status",
     re.compile(r"\b(delivered|completed construction|got (?:its|the) c of o|certificate of occupancy|"
                r"broke ground|under construction|topped out)\b", re.I)),
    ("lease_signed",
     re.compile(r"\b(leased|signed a lease|signed|fully leased|off the market|no longer available)\b", re.I)),
]


def parse_notes(text: str) -> list[Proposal]:
    out: list[Proposal] = []
    for field, pat in PATTERNS:
        for m in pat.finditer(text):
            ev = _snip(text, m)
            if field == "asking_rent_psf":
                v = float(m.group(1))
                period = (m.group(2) or m.group(3) or "").lower()
                basis = (m.group(4) or "").upper()
                monthly = period.startswith("mo") or (not period and v < 8)
                annual = round(v * 12, 2) if monthly else v
                conf = "High" if period else "Medium"
                out.append(Proposal(field, annual, ev + (f"  → converted ${v}/SF/mo × 12" if monthly else "")
                                    + (f"  [basis: {basis}]" if basis else ""), conf))
            elif field in ("available_sf", "rba_sf"):
                out.append(Proposal(field, int(_num(m.group(1))), ev, "High"))
            elif field == "year_built":
                out.append(Proposal(field, int(m.group(1)), ev, "High"))
            elif field == "owner_name":
                name = m.group(1).strip().rstrip(".")
                out.append(Proposal(field, name, ev, "Medium"))
            elif field == "last_sale_price":
                v = float(m.group(1))
                unit = (m.group(2) or "").lower()
                mult = 1_000_000 if unit in ("m", "mm", "million") else 1_000 if unit == "k" else 1
                out.append(Proposal(field, v * mult, ev, "High" if unit else "Low"))
            elif field == "building_status":
                word = m.group(1).lower()
                status = "Under Construction" if word in ("broke ground", "under construction", "topped out") else "Existing"
                out.append(Proposal(field, status, ev, "Medium"))
            elif field == "lease_signed":
                out.append(Proposal("available_sf", 0, ev, "Low"))
    # keep first proposal per field (notes usually state the key fact once)
    seen, dedup = set(), []
    for p in out:
        if p.field not in seen:
            dedup.append(p)
            seen.add(p.field)
    return dedup
