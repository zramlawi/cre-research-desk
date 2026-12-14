from datetime import date

from src.call_queue import build_queue
from src.data_gen import generate
from src.market import submarket_stats
from src.notes_parser import parse_notes
from src.quality import quality_scores, run_checks

AS_OF = date(2026, 12, 1)


def _data():
    return generate(seed=1, as_of=AS_OF)


def test_planted_issues_are_found():
    d = _data()
    issues = run_checks(d["properties"], d["listings"], AS_OF)
    for rule in ["MISSING_OWNER", "AVAIL_GT_RBA", "RENT_OUTLIER", "DUPLICATE_ADDRESS", "STATUS_CONFLICT"]:
        assert (issues.rule == rule).any(), rule


def test_scores_bounded():
    d = _data()
    s = quality_scores(d["properties"], run_checks(d["properties"], d["listings"], AS_OF))
    assert s.quality_score.between(0, 100).all()


def test_queue_meets_daily_target():
    d = _data()
    issues = run_checks(d["properties"], d["listings"], AS_OF)
    q = build_queue(d["properties"], d["contacts"], issues, 50, AS_OF)
    assert len(q) == 50
    assert q.priority.is_monotonic_decreasing


def test_excluding_flagged_records_removes_rent_typos():
    d = _data()
    p = d["properties"]
    issues = run_checks(p, d["listings"], AS_OF)
    bad = set(issues[issues.rule == "RENT_OUTLIER"].property_id)
    clean = submarket_stats(p, bad, AS_OF)
    assert clean.avg_asking_rent.max() < 150


def test_notes_parser_converts_monthly_rent_and_cites_evidence():
    props = {p.field: p for p in parse_notes(
        "Still 12,500 SF available, asking $3.75/SF/mo NNN. Built in 1987. "
        "Owner is Tidewater Realty Fund after it sold for $28.5M.")}
    assert props["asking_rent_psf"].value == 45.0
    assert props["available_sf"].value == 12_500
    assert props["year_built"].value == 1987
    assert props["owner_name"].value == "Tidewater Realty Fund"
    assert props["last_sale_price"].value == 28_500_000
    assert all(p.evidence for p in props.values())


def test_import_maps_messy_headers_and_skips_missing_checks(tmp_path):
    import pandas as pd

    from src.ingest import active_rules, auto_map, normalize, read_file

    f = tmp_path / "export.csv"
    pd.DataFrame({"Property Address": ["1 A St", "1 A St", "2 B Ave"],
                  "True Owner": ["X LLC", None, "Y LP"],
                  "RBA": ["10,000", "10,000", "5k"],
                  "Rent/SF/Yr": ["$40.00", "", "$41.50"]}).to_csv(f, index=False)
    raw = read_file(str(f))
    m = auto_map(list(raw.columns))
    assert m["address"] == "Property Address" and m["owner_name"] == "True Owner" and m["rba_sf"] == "RBA"
    props, contacts, provided = normalize(raw, m)
    assert props.rba_sf.tolist() == [10_000, 10_000, 5_000]
    assert props.asking_rent_psf.iloc[0] == 40.0
    rules = active_rules(provided)
    assert "MISSING_OWNER" in rules and "STALE_VERIFIED" not in rules
    issues = run_checks(props, None, AS_OF, rules=rules)
    assert set(issues.rule) == {"MISSING_OWNER", "DUPLICATE_ADDRESS"}
    assert len(contacts) == 2
