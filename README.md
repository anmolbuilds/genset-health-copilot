# Genset Health Copilot

**Predictive maintenance + a GenAI service assistant for diesel generator fleets.**
It predicts which genset will fail, how soon (with an 80% range) and why, flags bad sensor data, then drafts the diagnosis, service ticket and customer note.

Built for the Cummins India campus drive (Dec 2026) as a concept for reducing unplanned downtime for power-systems customers (data centres, hospitals, telecom) and strengthening aftermarket service.

📘 **[RUNBOOK.md](RUNBOOK.md)**: how to run it, tech stack, how every part works, every feature with screenshots, key terms.
📄 **[docs/AI_AT_CUMMINS.md](docs/AI_AT_CUMMINS.md)**: one-page answer to "how would you use AI at a company like Cummins?"

![Fleet overview](docs/screenshots/01-fleet.png)

## What it does

| Layer | Method | Output |
|---|---|---|
| Normalise | Healthy-engine linear model vs load and ambient temp → robust z-scores | "Coolant is 9 °C above what a healthy engine shows at this load" |
| Features | 7-day rolling median (level) + 14-day trend slope per sensor | Drift and its rate, robust to spikes and missing data |
| Predict life | MLP regressor (18→48→24→1) | Remaining useful life in days, capped at 90 |
| Uncertainty | Split-conformal prediction | 80% range, e.g. "11 days (4–23)" |
| Predict cause | MLP classifier (6 classes) | Cooling, lubrication, fuel injection, starting system, bearing wear, healthy |
| Explain | Occlusion attribution | Days of life each sensor's drift is costing |
| Data quality | Rule checks | Missing, stuck or spiking sensors |
| Act | LLM with retrieval (RAG) over troubleshooting guides | Diagnosis, service ticket, plain-English customer note |

## Results

**Simulated fleet with deliberately messy data** (2% missing readings, spikes, stuck sensors, faint faults, two faults at once, 10% sudden failures). 180 test gensets run to failure, 200 healthy gensets for a year:

| Metric | AI model | Fixed alarm limits |
|---|---|---|
| Failures flagged 14+ days ahead | **91%** | 6% |
| Failures with no warning at all | **7 / 180** | 115 / 180 |
| Healthy gensets falsely flagged in a year | **0%** | 4% |
| Failure-mode accuracy | 94% (98% once a fault is developed) | – |
| 80% range coverage | 80% | – |

**Real data, NASA C-MAPSS turbofan benchmark** (RMSE in cycles; standard test protocol):

| | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| LSTM, Zheng et al. 2017 | 16.1 | 24.5 | 16.2 | 28.2 |
| CNN, Li et al. 2018 | 12.6 | 22.4 | 12.6 | 23.3 |
| **This model** | **15.3** | **14.9** | **13.6** | **15.5** |

Competitive with published deep learning, and strongest on the multi-condition subsets thanks to per-regime normalisation (the same idea as normalising genset readings by load and temperature). Not state of the art on FD001/FD003.

## Run it

**Just the demo:** open `web/index.html` in a browser. The models are embedded and everything runs offline.

**Retrain everything:**
```bash
pip install -r requirements.txt
python src/get_cmapss.py   # NASA data
python src/cmapss.py       # real-data validation
python src/train.py        # simulate, train, calibrate, evaluate, export
python src/build_web.py    # embed models into web/index.html
node tests/parity.js       # JS inference == scikit-learn
```

**Copilot LLM:** click *AI settings* and add a free Gemini or Groq key (stored only in your browser). Inside claude.ai it uses Claude automatically; with no model it falls back to an offline answer built from the retrieved guides.

## Tech stack
Python · NumPy · pandas · scikit-learn · conformal prediction · vanilla JavaScript (in-browser neural-network inference, TF-IDF retrieval, SVG charts) · Claude / Gemini / Groq LLM APIs · Node.js + Playwright tests · GitHub Pages.

## Limitations
Genset results are on simulated data (the method is real; a field pilot sets the true numbers). Ranges under-cover in the final 90 days (71% vs 80%). Sudden failures can't be predicted weeks ahead. The knowledge base is 12 generic guides, not OEM service content. See [RUNBOOK.md §7](RUNBOOK.md#7-results-and-honest-limitations).

*Author: Anmol Raj, M.Tech AI, Thapar Institute of Engineering & Technology. Not affiliated with or endorsed by Cummins Inc.*
