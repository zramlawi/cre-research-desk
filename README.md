# 🏢 CRE Research Desk

**A workbench for keeping commercial real estate data current, accurate and complete.**

🔗 **Live app: [cre-research-desk.streamlit.app](https://cre-research-desk.streamlit.app)**

I built this while interviewing for a research consultant role in commercial real estate to show how I'd approach the work. It covers finding bad or stale records, planning a day of calls to brokers and owners, turning call notes into verified updates, reviewing listing performance with clients, and writing up what the data says about a market.

> All companies, people, phone numbers and properties are **synthetic**. The generator plants realistic data problems (missing owners, rent typos, duplicate records, stale construction statuses) so the workflow has something to find.

![Data quality dashboard](docs/data_quality.png)

## What it does

| Tab | The research task it models |
|---|---|
| **📊 Data Quality** | Runs 11 rule-based checks across ~430 property records: missing owner, year built or rent; available SF larger than the building; rent and sale-price outliers; construction-status conflicts; duplicate addresses; stale verifications; listings active over a year. Scores every record 0–100 and exports the issue log to CSV for Excel. |
| **📞 Call Queue** | Groups issues by the broker or owner who can resolve them, so one call clears several records. Ranks contacts by severity × staleness × square footage at stake × likelihood of reaching them, builds a 50+ call day, and writes an investigative interview script for each contact. |
| **📝 Notes → Updates** | Paste call notes such as *"12,500 SF still available, asking $3.40/SF/mo NNN, owner is now Tidewater Realty Fund"*. The extractor proposes field updates (and converts monthly rent to annual). Each proposal shows the exact text it came from, and nothing is written until the researcher confirms it and records the source. Every change goes into an audit trail. |
| **🏷️ Listing Reviews** | For any broker, compares each listing with similar space in its submarket on days on market, asking rent, photos, views and leads, then drafts talking points for a client check-in or product-training conversation. |
| **🗺️ Market Story** | Availability, weighted asking rent, construction pipeline and trailing-12-month sales by submarket, with an auto-written market summary. One toggle shows **why data quality matters**: including the flagged records can make a submarket's average rent wrong by tens of dollars per SF. |
| **✅ Daily KPIs** | Calls made vs a 50/day target, connect rate, fields updated, updates per connect, and outcomes by contact type. |

## Use your own data

Upload a CSV or Excel property export from the sidebar. Column names don't need to match: the app recognizes common headers (`Property Address`, `RBA`, `Rent/SF/Yr`, `True Owner`, `Leasing Agent Name`, `Total Available Space (SF)`, …) and lets you fix any mapping before loading. It cleans up formatting like `$46.00`, `85,000` or `5k`, can convert monthly rents to annual, and builds a contact list from the owner and leasing names in the file. If a field is missing, the checks that need it are skipped instead of flagging every row. A blank template is in the sidebar too.

Once the file is loaded, every tab works on it: the issue log (with search and CSV export), the call queue and scripts, notes-to-updates, and the market summary. Listing Reviews needs listing-level data (views, leads, photos), so it only runs on the sample data.

![Column mapping](docs/import_mapping.png)
![Call queue](docs/call_queue.png)
![Market story](docs/market_story.png)

## Design choices

- **Robust outlier detection.** Rent and price checks use a median/MAD z-score on log values within each submarket and property type. A single typo (e.g. $480/SF instead of $48) can't hide itself by dragging the average up.
- **Human-in-the-loop extraction.** The notes parser is deliberately transparent and rule-based. It works the way I'd use an AI research agent: it proposes a change, cites its evidence, and waits for a researcher to confirm against the source. Swapping in an LLM later would only change the extraction step. The confirmation and audit trail stay the same.
- **One call, many fixes.** Ranking contacts rather than individual records reflects how researchers actually work a phone list.

## Run it locally

```bash
git clone https://github.com/<your-username>/cre-research-desk.git
cd cre-research-desk
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `pip install pytest && pytest -q`.

## Project structure

```
app.py               Streamlit interface (six tabs)
src/data_gen.py      Synthetic SoCal CRE dataset with planted data-quality problems
src/quality.py       Data-quality rules, severity, resolver, interview questions, scoring
src/call_queue.py    Contact prioritization and call scripts
src/ingest.py        Upload, header matching and cleanup for your own CSV/Excel files
src/notes_parser.py  Call notes → proposed updates with cited evidence
src/market.py        Submarket stats, market narrative, listing performance review
tests/               Unit tests for the core logic
```

## Possible next steps

Add an optional LLM extraction step behind the same confirm-and-cite gate, and track the quality score per market week over week.

---
Built by **Zacharia Ramlawi** · USC '26 · [LinkedIn](https://linkedin.com/in/zacharia-ramlawi)
