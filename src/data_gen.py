"""Synthetic commercial real estate dataset for Southern California.

Every name, phone number, company and record here is fictional. The generator
deliberately plants realistic data-quality problems (missing owners, rent typos,
duplicate addresses, stale verifications, status conflicts) so the research
workflow in the app has something to find and fix.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

SUBMARKETS = {
    # submarket: (office rent $/SF/yr, industrial, retail, multifamily-commercial)
    "Downtown LA": (48, 22, 42, 36),
    "Santa Monica": (72, 30, 66, 54),
    "Burbank": (54, 24, 40, 38),
    "El Segundo": (58, 26, 38, 40),
    "Pasadena": (50, 23, 40, 37),
    "Long Beach": (40, 19, 34, 32),
    "Commerce": (32, 18, 30, 28),
    "Torrance": (38, 20, 34, 31),
    "Ontario": (30, 15, 28, 26),
    "Irvine": (46, 21, 40, 35),
}
TYPES = ["Office", "Industrial", "Retail", "Flex"]
TYPE_IDX = {"Office": 0, "Industrial": 1, "Retail": 2, "Flex": 3}
RBA_RANGE = {
    "Office": (8_000, 450_000),
    "Industrial": (15_000, 900_000),
    "Retail": (3_000, 180_000),
    "Flex": (6_000, 120_000),
}
STREETS = [
    "Wilshire Blvd", "Olympic Blvd", "Figueroa St", "Grand Ave", "Colorado Blvd",
    "Sepulveda Blvd", "Pacific Coast Hwy", "Hawthorne Blvd", "Washington Blvd",
    "Alameda St", "Ocean Ave", "Main St", "Lake Ave", "Glenoaks Blvd", "Imperial Hwy",
    "Atlantic Ave", "Haven Ave", "Jamboree Rd", "Von Karman Ave", "Rosecrans Ave",
]
FIRST = ["Ana", "Ben", "Carla", "David", "Elena", "Frank", "Grace", "Hector", "Iris",
         "James", "Kim", "Luis", "Maya", "Nate", "Olivia", "Priya", "Quinn", "Rosa",
         "Sam", "Tara", "Victor", "Wendy", "Yusuf", "Zoe"]
LAST = ["Alvarez", "Brooks", "Chen", "Diaz", "Evans", "Fischer", "Garcia", "Hall",
        "Ito", "Johnson", "Khan", "Lopez", "Morgan", "Nguyen", "Ortiz", "Park",
        "Reyes", "Singh", "Turner", "Vega", "Walsh", "Young"]
BROKERAGES = ["Harborline Realty Advisors", "Summit Peak Commercial", "Cobalt Coast Partners",
              "Meridian West Brokerage", "Ironwood Capital Realty", "Bayside Property Group"]
_OWNER_A = ["Golden Mesa", "Arroyo", "Palisade", "Westbound", "Crescent Ridge", "Sunvale",
            "Northgate", "Redwood", "Lumen", "Catalina", "Basin Street", "Silverlake",
            "Copperline", "Tidewater", "Foothill", "Seabright", "Highland Park", "Mission Bay"]
_OWNER_B = ["Holdings LLC", "Industrial REIT", "Equity Partners", "Property Trust", "Investors LP",
            "Development Co", "Logistics Fund II", "Realty Fund"]
OWNERS = [f"{a} {_OWNER_B[i % len(_OWNER_B)]}" for i, a in enumerate(_OWNER_A)] + \
         [f"{a} {_OWNER_B[(i + 3) % len(_OWNER_B)]}" for i, a in enumerate(_OWNER_A[:14])]


def _phone(rng: np.random.Generator) -> str:
    # 555-01XX numbers are reserved for fiction.
    return f"(213) 555-01{rng.integers(0, 100):02d}"


def generate(seed: int = 7, n_props: int = 420, as_of: date | None = None) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    as_of = as_of or date.today()

    # ---------------- contacts ----------------
    contacts = []
    cid = 1
    for brokerage in BROKERAGES:
        for _ in range(rng.integers(5, 9)):
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            contacts.append(dict(contact_id=f"C{cid:04d}", name=name, company=brokerage,
                                 role="Leasing Broker", phone=_phone(rng),
                                 email=f"{name.split()[0].lower()}.{name.split()[1].lower()}@example.com",
                                 responsiveness=round(float(rng.beta(4, 2)), 2)))
            cid += 1
    for owner in OWNERS:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        role = rng.choice(["Owner", "Asset Manager", "Developer", "Investor"], p=[.35, .35, .15, .15])
        contacts.append(dict(contact_id=f"C{cid:04d}", name=name, company=owner, role=str(role),
                             phone=_phone(rng),
                             email=f"{name.split()[0].lower()}@example.org",
                             responsiveness=round(float(rng.beta(2.5, 3)), 2)))
        cid += 1
    contacts = pd.DataFrame(contacts)
    brokers = contacts[contacts.role == "Leasing Broker"].contact_id.tolist()
    owner_contact = dict(zip(contacts[contacts.role != "Leasing Broker"].company,
                             contacts[contacts.role != "Leasing Broker"].contact_id))

    # ---------------- properties ----------------
    rows = []
    for i in range(n_props):
        sub = str(rng.choice(list(SUBMARKETS)))
        ptype = str(rng.choice(TYPES, p=[.35, .35, .2, .1]))
        lo, hi = RBA_RANGE[ptype]
        rba = int(np.exp(rng.uniform(np.log(lo), np.log(hi))) // 100 * 100)
        status = str(rng.choice(["Existing", "Under Construction", "Proposed"], p=[.93, .045, .025]))
        if status == "Existing":
            year_built = int(rng.integers(1955, as_of.year - 1))
        else:
            year_built = as_of.year + int(rng.integers(0, 3))
        base = SUBMARKETS[sub][TYPE_IDX[ptype]]
        avail_share = float(np.clip(rng.beta(1.2, 6), 0, 1)) if rng.random() < .7 else 0.0
        available = int(rba * avail_share // 100 * 100)
        rent = round(base * rng.normal(1, .12), 2) if available > 0 else np.nan
        owner = str(rng.choice(OWNERS))
        last_verified = as_of - timedelta(days=int(rng.gamma(2.0, 45)))
        sold = rng.random() < .25
        sale_date = as_of - timedelta(days=int(rng.integers(10, 900))) if sold else None
        price_psf = base * rng.normal(14, 2.5) if sold else np.nan
        rows.append(dict(
            property_id=f"P{i + 1:05d}",
            address=f"{rng.integers(100, 9999)} {rng.choice(STREETS)}",
            submarket=sub, property_type=ptype, building_status=status,
            year_built=year_built, rba_sf=rba, available_sf=available,
            asking_rent_psf=rent, owner_name=owner, owner_contact_id=owner_contact[owner],
            leasing_broker_id=str(rng.choice(brokers)) if available > 0 else None,
            last_verified=pd.Timestamp(last_verified),
            last_sale_date=pd.Timestamp(sale_date) if sale_date else pd.NaT,
            last_sale_price=round(price_psf * rba, -3) if sold else np.nan,
        ))
    props = pd.DataFrame(rows)
    props["year_built"] = props["year_built"].astype("Int64")

    # ---------------- plant data-quality problems ----------------
    def pick(frac: float, mask=None) -> np.ndarray:
        pool = props.index if mask is None else props.index[mask]
        k = max(1, int(len(props) * frac))
        return rng.choice(pool, size=min(k, len(pool)), replace=False)

    props.loc[pick(.05), ["owner_name", "owner_contact_id"]] = None
    props.loc[pick(.05), "year_built"] = pd.NA
    has_space = props.available_sf > 0
    props.loc[pick(.02, has_space), "asking_rent_psf"] *= 10          # decimal typo
    props.loc[pick(.03, has_space), "asking_rent_psf"] = np.nan       # rent never captured
    idx = pick(.015, has_space)
    props.loc[idx, "available_sf"] = (props.loc[idx, "rba_sf"] * 1.4).astype(int)  # avail > RBA
    idx = pick(.02, props.building_status == "Existing")
    props.loc[idx, "building_status"] = "Under Construction"           # stale status
    idx = pick(.04, has_space)
    props.loc[idx, "leasing_broker_id"] = None
    sold_idx = props.index[props.last_sale_price.notna()]
    if len(sold_idx):
        bad = rng.choice(sold_idx, size=max(1, len(sold_idx) // 25), replace=False)
        props.loc[bad, "last_sale_price"] /= 100                       # price units error
    dupes = props.sample(6, random_state=seed).copy()                  # duplicate records
    dupes["property_id"] = [f"P{n_props + k + 1:05d}" for k in range(len(dupes))]
    dupes["last_verified"] = pd.Timestamp(as_of - timedelta(days=400))
    props = pd.concat([props, dupes], ignore_index=True)

    # ---------------- listings ----------------
    lrows = []
    lid = 1
    for _, p in props[props.available_sf > 0].iterrows():
        n_spaces = 1 if p.available_sf < 20_000 else int(rng.integers(1, 4))
        for s in range(n_spaces):
            dom = int(rng.gamma(2.2, 70))
            lrows.append(dict(
                listing_id=f"L{lid:05d}", property_id=p.property_id,
                broker_id=p.leasing_broker_id, submarket=p.submarket,
                property_type=p.property_type,
                space_sf=int(p.available_sf / n_spaces),
                asking_rent_psf=p.asking_rent_psf,
                date_listed=pd.Timestamp(as_of - timedelta(days=dom)),
                photos=int(rng.choice([0, 1, 3, 6, 10, 14], p=[.08, .1, .15, .27, .25, .15])),
                views_30d=int(rng.gamma(2, 60)), leads_30d=int(rng.poisson(2.5)),
                status="Active",
            ))
            lid += 1
    listings = pd.DataFrame(lrows)
    return {"properties": props, "contacts": contacts, "listings": listings}


if __name__ == "__main__":
    data = generate()
    for k, v in data.items():
        print(k, v.shape)
