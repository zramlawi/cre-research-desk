"""CRE Research Desk: a research-consultant workbench for commercial real estate data.

Run with:  streamlit run app.py
"""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.call_queue import build_queue, call_script
from src.data_gen import generate
from src.ingest import FIELDS, active_rules, auto_map, normalize, read_file, template_csv
from src.market import listing_review, market_story, submarket_stats
from src.notes_parser import parse_notes
from src.quality import RULES, quality_scores, run_checks

st.set_page_config(page_title="CRE Research Desk", page_icon="🏢", layout="wide")

TODAY = date.today()
DAILY_TARGET = 50
OUTCOMES = ["Connected: updates captured", "Connected: no changes", "Left voicemail",
            "Callback scheduled", "Wrong number / bounced"]
SOURCES = ["Broker call", "Owner/asset manager call", "Public record (county assessor)",
           "Listing flyer / website", "Press release / news"]
FIELD_LABELS = {"asking_rent_psf": "Asking rent ($/SF/yr)", "available_sf": "Available SF",
                "rba_sf": "Building size (RBA SF)", "year_built": "Year built", "owner_name": "Owner",
                "last_sale_price": "Last sale price ($)", "building_status": "Building status"}


# ---------------------------------------------------------------- state
def init_state(seed: int = 7) -> None:
    d = generate(seed=seed, as_of=TODAY)
    st.session_state.props = d["properties"]
    st.session_state.contacts = d["contacts"]
    st.session_state.listings = d["listings"]
    st.session_state.call_log = []
    st.session_state.verify_log = []
    st.session_state.baseline_score = None
    st.session_state.rules = None      # None = run every check
    st.session_state.fields = None     # None = every field present
    st.session_state.source = "Sample data (synthetic)"


def load_upload(p: pd.DataFrame, c: pd.DataFrame, provided: set[str], name: str) -> None:
    st.session_state.props = p
    st.session_state.contacts = c
    st.session_state.listings = pd.DataFrame(columns=["listing_id", "property_id", "broker_id", "submarket",
                                                      "property_type", "space_sf", "asking_rent_psf",
                                                      "date_listed", "photos", "views_30d", "leads_30d"])
    st.session_state.call_log = []
    st.session_state.verify_log = []
    st.session_state.baseline_score = None
    st.session_state.rules = active_rules(provided)
    st.session_state.fields = sorted(provided)
    st.session_state.source = name


if "props" not in st.session_state:
    init_state()

props: pd.DataFrame = st.session_state.props
contacts: pd.DataFrame = st.session_state.contacts
listings: pd.DataFrame = st.session_state.listings

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🏢 CRE Research Desk")
    st.caption("A workbench for keeping commercial real estate data current, accurate and complete.")
    st.markdown(f"**Data:** {st.session_state.source}")
    upload = st.file_uploader("Upload your own export (CSV or Excel)", type=["csv", "xlsx", "xls"])
    st.download_button("⬇ Blank CSV template", template_csv(), "property_template.csv", width="stretch")
    stale_days = st.slider("Re-verify records older than (days)", 30, 365, 120, 15)
    st.divider()
    if st.button("↺ Back to sample data", width="stretch"):
        init_state()
        st.rerun()
    st.download_button("⬇ Download records (CSV)", props.to_csv(index=False), "properties.csv",
                       width="stretch")
    st.divider()
    if st.session_state.source.startswith("Sample"):
        st.caption("All companies, people, phone numbers and records are synthetic, generated for "
                   "demonstration. Data-quality problems are planted on purpose so the workflow "
                   "has something to find.")
    else:
        st.caption("Your file stays in this browser session. Nothing is saved after you close the tab.")

# ---------------------------------------------------------------- upload + column mapping
if upload is not None and st.session_state.get("loaded_file") != upload.name:
    try:
        raw = read_file(upload)
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't read {upload.name}: {e}")
        raw = None
    if raw is not None:
        st.subheader(f"📥 Map the columns in {upload.name}")
        st.caption(f"{len(raw):,} rows, {len(raw.columns)} columns. I matched what I could; fix anything "
                   "that's wrong. Fields your file doesn't have are fine: the checks that need them are skipped.")
        guess = auto_map(list(raw.columns))
        none = "— not in file —"
        mapping, cols = {}, st.columns(3)
        for i, (field, (label, _)) in enumerate(FIELDS.items()):
            opts = [none] + list(raw.columns)
            default = opts.index(guess[field]) if guess[field] in opts else 0
            pick = cols[i % 3].selectbox(label, opts, index=default, key=f"map_{field}")
            mapping[field] = None if pick == none else pick
        rent_col = mapping.get("asking_rent_psf")
        med = pd.to_numeric(raw[rent_col].astype(str).str.replace(r"[^0-9.]", "", regex=True),
                            errors="coerce").median() if rent_col else np.nan
        monthly = st.checkbox("Rents in this file are quoted per month (convert to annual ×12)",
                              value=bool(pd.notna(med) and med < 8))
        with st.expander("Preview the file"):
            st.dataframe(raw.head(20), width="stretch")
        if not mapping.get("address") and not mapping.get("property_id"):
            st.warning("Map at least an address or a property ID column so records can be identified.")
        elif st.button("Load into workbench", type="primary"):
            p, c, provided = normalize(raw, mapping, monthly)
            load_upload(p, c, provided, upload.name)
            st.session_state.loaded_file = upload.name
            st.rerun()
        st.stop()
elif upload is None and st.session_state.get("loaded_file"):
    st.session_state.loaded_file = None

issues = run_checks(props, listings, TODAY, stale_days, rules=st.session_state.rules)
scores = quality_scores(props, issues, st.session_state.fields)
if st.session_state.baseline_score is None:
    st.session_state.baseline_score = scores.quality_score.mean()

def esc(text: str) -> str:
    """Escape dollar signs so Streamlit markdown doesn't render them as LaTeX."""
    return str(text).replace("$", "\\$")


contact_name = dict(zip(contacts.contact_id, contacts.name + " · " + contacts.company))

tabs = st.tabs(["📊 Data Quality", "📞 Call Queue", "📝 Notes → Updates",
                "🏷️ Listing Reviews", "🗺️ Market Story", "✅ Daily KPIs"])

# ================================================================ 1. DATA QUALITY
with tabs[0]:
    st.subheader("Database health")
    c = st.columns(5)
    c[0].metric("Property records", f"{len(props):,}")
    c[1].metric("Avg quality score", f"{scores.quality_score.mean():.1f}",
                f"{scores.quality_score.mean() - st.session_state.baseline_score:+.1f} since start")
    c[2].metric("Open issues", f"{len(issues):,}")
    c[3].metric("High severity", f"{(issues.severity == 'High').sum():,}")
    c[4].metric("Field completeness", f"{scores.completeness.mean():.1f}%")

    left, right = st.columns(2)
    with left:
        by_rule = issues.groupby(["rule", "severity"]).size().reset_index(name="count")
        fig = px.bar(by_rule.sort_values("count"), x="count", y="rule", color="severity", orientation="h",
                     color_discrete_map={"High": "#d62728", "Medium": "#ff7f0e", "Low": "#9e9e9e"},
                     title="Issues by rule")
        fig.update_layout(height=420, yaxis_title=None, legend_title=None)
        st.plotly_chart(fig, width="stretch")
    with right:
        sub = scores.groupby("submarket").agg(score=("quality_score", "mean"),
                                              issues=("issues", "sum")).reset_index()
        fig = px.bar(sub.sort_values("score"), x="score", y="submarket", orientation="h",
                     text=sub.sort_values("score").score.round(1), title="Avg quality score by submarket",
                     color="score", color_continuous_scale="RdYlGn", range_color=[80, 100])
        fig.update_layout(height=420, yaxis_title=None, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("##### Issue log")
    f1, f2, f3 = st.columns(3)
    sev = f1.multiselect("Severity", ["High", "Medium", "Low"], ["High", "Medium"])
    rules = f2.multiselect("Rule", sorted(issues.rule.unique()))
    subm = f3.multiselect("Submarket", sorted(props.submarket.unique()))
    search = st.text_input("Search address, owner or property ID", placeholder="e.g. Wilshire, Holdings, P00123")
    view = issues.merge(props[["property_id", "address", "submarket", "property_type", "owner_name"]],
                        on="property_id")
    if search:
        hay = view[["property_id", "address", "owner_name"]].astype(object).fillna("").astype(str).agg(" ".join, axis=1)
        view = view[hay.str.contains(search, case=False, regex=False)]
    if sev:
        view = view[view.severity.isin(sev)]
    if rules:
        view = view[view.rule.isin(rules)]
    if subm:
        view = view[view.submarket.isin(subm)]
    view = view.assign(contact=view.contact_id.map(contact_name).fillna("— no contact on file —"))
    st.dataframe(view[["property_id", "address", "submarket", "property_type", "severity", "rule",
                       "detail", "contact"]], width="stretch", hide_index=True, height=320)
    st.download_button("⬇ Export issue log (CSV for Excel)", view.to_csv(index=False), "issue_log.csv")

    if st.session_state.rules is not None:
        skipped = sorted(set(RULES) - st.session_state.rules)
        if skipped:
            st.caption("Skipped because the file has no matching column: " + ", ".join(skipped))

    with st.expander("How the checks work"):
        st.markdown("\n".join(
            f"- **{k}** ({v[0]}): resolved by the {v[1]}." for k, v in RULES.items()))
        st.markdown(
            "Rent and sale-price outliers use a robust z-score (median and MAD on log values) within "
            "each submarket and property type, so one bad record cannot hide itself by skewing the average. "
            "Quality score = 100 minus 24/16/8 points per high/medium/low issue.")

# ================================================================ 2. CALL QUEUE
with tabs[1]:
    st.subheader("Today's outreach queue")
    st.caption("Issues are grouped by the contact who can resolve them, so one call clears several "
               "records. Priority = severity × staleness × square footage at stake × likelihood of reaching them.")
    n = st.slider("Calls to plan", 20, 100, DAILY_TARGET, 5)
    queue = build_queue(props, contacts, issues, n, TODAY)
    if queue.empty:
        st.success("No open issues. The database is clean.")
    else:
        st.dataframe(queue.drop(columns="contact_id").style.format(
            {"sf_at_stake": "{:,.0f}", "responsiveness": "{:.0%}", "priority": "{:.0f}"}),
            width="stretch", height=300)
        st.download_button("⬇ Export call list (CSV)", queue.drop(columns="contact_id").to_csv(), "call_list.csv")
        unassigned = issues.contact_id.isna().sum()
        if unassigned:
            st.info(f"{unassigned} issues have no contact on file (no owner and no broker). "
                    "These go to desk research: county assessor records, deeds and listing sites.")

        st.markdown("##### Call prep")
        pick = st.selectbox("Contact", queue.index,
                            format_func=lambda i: f"#{i} {queue.loc[i, 'name']} · {queue.loc[i, 'company']} "
                                                  f"({queue.loc[i, 'issues']} issues)")
        row = queue.loc[pick]
        a, b = st.columns([3, 2])
        with a:
            st.markdown(esc(call_script(row, issues, props)))
        with b:
            st.markdown(f"**{row['name']}**, {row.role}  \n{row.company}  \n📞 {row.phone}")
            with st.form("log_call", clear_on_submit=True):
                outcome = st.selectbox("Outcome", OUTCOMES)
                updates = st.number_input("Fields updated on this call", 0, 50, 0)
                note = st.text_area("Call notes", placeholder="Paste these into Notes → Updates to extract changes")
                if st.form_submit_button("Log call", type="primary"):
                    st.session_state.call_log.append(dict(
                        time=datetime.now().strftime("%H:%M"), contact=row["name"], company=row.company,
                        role=row.role, outcome=outcome, updates=int(updates), notes=note))
                    st.success("Logged.")

# ================================================================ 3. NOTES -> UPDATES
with tabs[2]:
    st.subheader("Turn call notes into verified database updates")
    st.caption("The extractor proposes changes and shows the exact text each came from. Nothing is "
               "written until you confirm it and record the source, the same discipline you'd apply "
               "to output from an AI research agent.")

    flagged = scores[scores.issues > 0].sort_values("quality_score")
    if flagged.empty:
        st.success("No records with open issues.")
    else:
        prop_id = st.selectbox(
            "Property", flagged.property_id,
            format_func=lambda pid: f"{pid} · {flagged.set_index('property_id').loc[pid, 'address']} · "
                                    f"{flagged.set_index('property_id').loc[pid, 'submarket']} "
                                    f"(score {flagged.set_index('property_id').loc[pid, 'quality_score']:.0f})")
        rec = props[props.property_id == prop_id].iloc[0]
        open_iss = issues[issues.property_id == prop_id]

        a, b = st.columns([2, 3])
        with a:
            st.markdown("**Current record**")
            show = rec[["address", "submarket", "property_type", "building_status", "year_built", "rba_sf",
                        "available_sf", "asking_rent_psf", "owner_name", "last_sale_price", "last_verified"]]
            st.dataframe(show.astype(str).rename("value"), width="stretch")
            st.markdown("**Open issues**")
            for _, r in open_iss.iterrows():
                st.markdown(esc(f"- `{r.severity}` {r.detail}"))
        with b:
            peers = props[(props.submarket == rec.submarket) & (props.property_type == rec.property_type)]
            mkt_rent = peers.asking_rent_psf.median()
            mkt_ppsf = (peers.last_sale_price / peers.rba_sf).median()
            rba = rec.rba_sf if pd.notna(rec.rba_sf) else 60_000
            mkt_rent = mkt_rent if pd.notna(mkt_rent) else 36.0
            mkt_ppsf = mkt_ppsf if pd.notna(mkt_ppsf) else 450.0
            avail = int(rba * 0.12 // 100 * 100)
            sample = (f"Spoke with the listing broker about {rec.address}. Suite 200 leased last month. "
                      f"Still {avail:,} SF available, asking ${mkt_rent / 12 * 1.03:.2f}/SF/mo NNN. "
                      f"Building is {int(rba):,} SF, built in 1987. Owner is Tidewater Realty Fund "
                      f"after it sold for ${rba * mkt_ppsf / 1e6:.1f}M in the spring.")
            if st.button("Insert example notes"):
                st.session_state[f"notes_{prop_id}"] = sample
            text = st.text_area("Call notes", key=f"notes_{prop_id}", height=140)
            source = st.selectbox("Source of this information", SOURCES)
            proposals = parse_notes(text) if text else []
            if text and not proposals:
                st.warning("No structured facts found. Try including SF, $/SF, year built, owner or sale price.")
            accepted = []
            for i, p in enumerate(proposals):
                old = rec.get(p.field)
                old_s = "—" if pd.isna(old) else (f"{old:,.2f}" if isinstance(old, float) else str(old))
                new_s = (str(p.value) if p.field == "year_built" else f"{p.value:,.2f}" if isinstance(p.value, float)
                         else f"{p.value:,}" if isinstance(p.value, int) else p.value)
                ok = st.checkbox(esc(f"**{FIELD_LABELS.get(p.field, p.field)}**: {old_s} → **{new_s}**  "
                                 f"({p.confidence} confidence)"), key=f"acc_{prop_id}_{i}",
                                 value=p.confidence == "High")
                st.caption(esc(f"Evidence: “{p.evidence}”"))
                if ok:
                    accepted.append(p)
            if proposals and st.button(f"Apply {len(accepted)} confirmed update(s)", type="primary",
                                       disabled=not accepted):
                before = scores.set_index("property_id").loc[prop_id, "quality_score"]
                ix = props.index[props.property_id == prop_id]
                for p in accepted:
                    props.loc[ix, p.field] = p.value
                    st.session_state.verify_log.append(dict(
                        time=datetime.now().strftime("%H:%M"), property_id=prop_id, address=rec.address,
                        field=p.field, old=None if pd.isna(rec.get(p.field)) else str(rec.get(p.field)),
                        new=str(p.value), source=source, evidence=p.evidence))
                props.loc[ix, "last_verified"] = pd.Timestamp(TODAY)
                st.session_state.props = props
                after = quality_scores(props, run_checks(props, listings, TODAY, stale_days,
                                                         rules=st.session_state.rules), st.session_state.fields) \
                    .set_index("property_id").loc[prop_id, "quality_score"]
                st.success(f"Record updated and re-verified. Quality score {before:.0f} → {after:.0f}.")

# ================================================================ 4. LISTING REVIEWS
with tabs[3]:
    st.subheader("Listing performance review")
    st.caption("Prep for a client check-in: how each listing compares with similar space in its "
               "submarket, and what would help it perform better.")
    broker_ids = listings.broker_id.dropna().unique()
    if not len(broker_ids):
        st.info("This needs listing-level data (views, leads, photos, date listed), which a property "
                "export doesn't include. Switch back to the sample data to see it.")
    else:
        bk = st.selectbox("Broker", sorted(broker_ids, key=lambda x: contact_name.get(x, x)),
                          format_func=lambda x: contact_name.get(x, x))
        rev = listing_review(listings, props, bk, TODAY)
        if rev.empty:
            st.info("No active listings for this broker.")
        else:
            c = st.columns(4)
            c[0].metric("Active listings", len(rev))
            c[1].metric("Total SF marketed", f"{rev.space_sf.sum():,.0f}")
            c[2].metric("Need attention", int((rev.health == "Needs attention").sum()))
            c[3].metric("Leads (30d)", int(rev.leads_30d.sum()))
            st.dataframe(rev.drop(columns="flags").style.format(
                {"space_sf": "{:,.0f}", "asking_rent_psf": "${:,.2f}", "rent_median": "${:,.2f}",
                 "dom_median": "{:.0f}"}).map(
                lambda v: {"Needs attention": "background-color:#f8d7da", "Watch": "background-color:#fff3cd",
                           "Healthy": "background-color:#d4edda"}.get(v, ""), subset=["health"]),
                width="stretch", hide_index=True)
            st.markdown("##### Talking points for the call")
            pts = [f"- **{r.address}** ({r.space_sf:,} SF): " + "; ".join(r["flags"])
                   for _, r in rev.iterrows() if len(r["flags"])]
            st.markdown(esc("\n".join(pts)) if pts else "All listings are performing in line with the market. "
                        "Good moment to ask about upcoming availabilities.")
            if any(len(f) for f in rev["flags"]):
                st.caption("Product training angle: show the broker the listing analytics so they can track "
                           "views and leads themselves. If they want more exposure, loop in Sales.")

# ================================================================ 5. MARKET STORY
with tabs[4]:
    st.subheader("Tell the story of the market")
    a, b = st.columns([1, 2])
    ptype = a.radio("Property type", ["Office", "Industrial", "Retail", "Flex"], horizontal=True)
    excl = b.toggle("Exclude records with open high/medium data-quality flags", value=True)
    flagged_ids = set(issues[issues.severity.isin(["High", "Medium"]) &
                             issues.rule.isin(["RENT_OUTLIER", "AVAIL_GT_RBA", "STATUS_CONFLICT",
                                               "SALE_PRICE_OUTLIER", "DUPLICATE_ADDRESS"])].property_id)
    sub_p = props[props.property_type == ptype]
    stats_clean = submarket_stats(sub_p, flagged_ids, TODAY)
    stats_raw = submarket_stats(sub_p, None, TODAY)
    stats = stats_clean if excl else stats_raw
    st.info(esc(market_story(stats, ptype)))

    l, r = st.columns(2)
    fig = px.bar(stats.sort_values("availability_rate"), x="availability_rate", y="submarket",
                 orientation="h", title="Availability rate (%)", text="availability_rate",
                 labels={"availability_rate": "Availability %"})
    fig.update_traces(textposition="outside")
    fig.update_layout(height=380, yaxis_title=None)
    l.plotly_chart(fig, width="stretch")
    fig = px.scatter(stats, x="availability_rate", y="avg_asking_rent", size="inventory_sf",
                     text="submarket", title="Rent vs availability (bubble = inventory)",
                     labels={"availability_rate": "Availability %", "avg_asking_rent": "Avg asking $/SF/yr"})
    fig.update_traces(textposition="top center")
    fig.update_layout(height=380)
    r.plotly_chart(fig, width="stretch")

    diff = stats_raw.set_index("submarket").avg_asking_rent - stats_clean.set_index("submarket").avg_asking_rent
    diff = diff[diff.abs() > 0.5].sort_values(key=abs, ascending=False)
    if len(diff):
        s0 = diff.index[0]
        st.warning(esc(f"**Why data quality matters:** with flagged records included, the average asking rent in "
                   f"{s0} reads ${stats_raw.set_index('submarket').loc[s0, 'avg_asking_rent']:,.2f} instead of "
                   f"${stats_clean.set_index('submarket').loc[s0, 'avg_asking_rent']:,.2f}. "
                   f"{len(diff)} submarket(s) shift by more than $0.50/SF."))
    st.dataframe(stats.style.format({"inventory_sf": "{:,.0f}", "available_sf": "{:,.0f}",
                                     "avg_asking_rent": "${:,.2f}", "under_construction_sf": "{:,.0f}",
                                     "sales_12m": "{:.0f}", "sales_volume_12m": "${:,.0f}",
                                     "availability_rate": "{:.1f}%", "pipeline_pct_inventory": "{:.1f}%"}),
                 width="stretch", hide_index=True)

# ================================================================ 6. KPIs
with tabs[5]:
    st.subheader("Daily scorecard")
    log = pd.DataFrame(st.session_state.call_log)
    if st.button("Simulate a full day of calls (demo)"):
        rng = np.random.default_rng()
        q = build_queue(props, contacts, issues, 60, TODAY)
        sim = []
        for k, (_, r) in enumerate(q.head(int(rng.integers(52, 61))).iterrows()):
            o = rng.choice(OUTCOMES, p=[.34, .14, .36, .1, .06])
            sim.append(dict(time=f"{8 + k * 8 // 60:02d}:{(k * 8) % 60:02d}", contact=r["name"],
                            company=r.company, role=r.role, outcome=o,
                            updates=int(rng.integers(1, 6)) if o == OUTCOMES[0] else 0, notes=""))
        st.session_state.call_log = sim
        st.rerun()
    if log.empty:
        st.info("Log calls from the Call Queue tab, or simulate a day to see the scorecard.")
    else:
        connects = log.outcome.str.startswith("Connected").sum()
        c = st.columns(4)
        c[0].metric("Calls made", len(log), f"{len(log) - DAILY_TARGET:+d} vs target")
        c[1].metric("Connect rate", f"{connects / len(log):.0%}")
        c[2].metric("Fields updated", int(log.updates.sum()))
        c[3].metric("Updates per connect", f"{log.updates.sum() / max(connects, 1):.1f}")
        st.progress(min(len(log) / DAILY_TARGET, 1.0), f"{len(log)}/{DAILY_TARGET} daily outreach target")
        l, r = st.columns(2)
        fig = px.pie(log, names="outcome", title="Call outcomes", hole=.45)
        l.plotly_chart(fig, width="stretch")
        fig = px.histogram(log, x="role", color="outcome", title="Outcomes by contact role")
        r.plotly_chart(fig, width="stretch")
        st.dataframe(log, width="stretch", hide_index=True, height=240)
        st.download_button("⬇ Export call log (CSV)", log.to_csv(index=False), "call_log.csv")

    st.markdown("##### Verification audit trail")
    vlog = pd.DataFrame(st.session_state.verify_log)
    if vlog.empty:
        st.caption("Every update applied in Notes → Updates is recorded here with its source and evidence.")
    else:
        st.dataframe(vlog, width="stretch", hide_index=True)
        st.download_button("⬇ Export audit trail (CSV)", vlog.to_csv(index=False), "verification_log.csv")
