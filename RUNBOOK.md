# Genset Health Copilot: Runbook

This runbook covers how to run the project, what it is built with, how each part works, what every button on the screen does, and what the technical terms mean.

**Contents**
1. [What the product does](#1-what-the-product-does)
2. [Run it on your computer](#2-run-it-on-your-computer)
3. [Tech stack](#3-tech-stack)
4. [Repository layout](#4-repository-layout)
5. [How it works, end to end](#5-how-it-works-end-to-end)
6. [Every feature on the screen](#6-every-feature-on-the-screen)
7. [Results and honest limitations](#7-results-and-honest-limitations)
8. [Code reference: every function](#8-code-reference-every-function)
9. [Key terms](#9-key-terms)
10. [Demo script](#10-demo-script-3-minutes)
11. [FAQ](#11-faq)
12. [Troubleshooting](#12-troubleshooting)
13. [Changing and extending it](#13-changing-and-extending-it)

---

## 1. What the product does

Diesel generator sets (gensets) back up data centres, hospitals, telecom towers and factories. When one fails, especially a standby unit that fails to start during a power cut, the customer suffers an outage and the service network has to do an emergency repair.

Genset Health Copilot watches each genset's daily sensor data and does five things:

| # | Function | Question it answers |
|---|---|---|
| 1 | **Predict remaining useful life** with an 80% range | How many days until this genset fails? |
| 2 | **Classify the failure mode** | Which subsystem is failing: cooling, lubrication, fuel injection, starting system or bearings? |
| 3 | **Explain the prediction** | Which sensors made the model decide this, and by how much? |
| 4 | **Check data quality** | Can we trust today's readings, or is a sensor missing, stuck or spiking? |
| 5 | **AI service copilot** | What should the technician check, which parts should be reserved, and what should we tell the customer? |

It also includes a **fault-injection demo** (break a healthy genset and watch the model catch it), **model results** (including a check on NASA's real engine data), a **business-case calculator** and an **architecture view** of how it would run in production.

**Live page:** open `web/index.html`, or the GitHub Pages link once enabled (see 2.2).

![Fleet overview](docs/screenshots/01-fleet.png)

---

## 2. Run it on your computer

### 2.1 Just look at the demo (no installs)
The web app is a single self-contained file: the trained models are already embedded inside it.

1. Download or clone the repo.
2. Double-click `web/index.html`. It opens in Chrome, Edge or Firefox.

That's all. Everything runs in your browser, offline.

### 2.2 Host it as a shareable link (GitHub Pages)
1. Push the repo to GitHub (public).
2. Go to **Settings → Pages → Source: Deploy from a branch → `main` / `(root)` → Save**.
3. After about a minute the demo is live at `https://anmolbuilds.github.io/genset-health-copilot/web/`.

### 2.3 Serve it locally (optional)
Some browsers restrict pages opened as `file://`. If anything looks off, serve the folder:
```bash
cd genset-health-copilot
python -m http.server 8000
# open http://localhost:8000/web/
```

### 2.4 Retrain everything from scratch
**Prerequisites:** Python 3.10+ (tested on 3.13), optionally Node.js 18+ for the parity test.

**Windows (PowerShell)**
```powershell
cd genset-health-copilot
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\get_cmapss.py      # downloads NASA C-MAPSS (about 45 MB) into data\cmapss
python src\cmapss.py          # real-data validation, ~1-2 min  -> models\cmapss_results.json
python src\train.py           # simulate, train, evaluate, export, ~30 s -> models\genset_models.json
python src\build_web.py       # embed the models into web\index.html
node tests\parity.js          # optional: check JS predictions equal Python's
```

**macOS / Linux**
```bash
cd genset-health-copilot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/get_cmapss.py && python src/cmapss.py
python src/train.py && python src/build_web.py
node tests/parity.js
```

Expected output of the parity test:
```
rows 296 (missing readings: 63)  max RUL diff 0.00035  max prob diff 0.00001
PARITY OK
```

### 2.5 Regenerate the screenshots in this runbook (optional)
```bash
pip install playwright && playwright install chromium
python tests/screenshots.py      # writes docs/screenshots/*.png
```

### 2.6 Turn on the language model for the copilot
The copilot works in three modes, chosen automatically:

| Where the page runs | Language model used |
|---|---|
| Opened inside claude.ai (the artifact link) | Claude, built in, no key needed |
| GitHub Pages or a local file, with a key in **AI settings** | Google Gemini or Groq (free tiers available) |
| Anywhere, no model available | Offline mode: answers assembled from the retrieved guides and the model's numbers |

To add a key: click **AI settings**, choose *Google Gemini* or *Groq*, paste the key, optionally set the model name (defaults: `gemini-2.5-flash`, `llama-3.3-70b-versatile`) and click **Save**. The key is stored only in your browser's localStorage and sent only to that provider.

Get free keys at Google AI Studio (Gemini) or console.groq.com (Groq).

---

## 3. Tech stack

| Layer | Technology | Why |
|---|---|---|
| Data simulation | Python, NumPy, pandas | Generates realistic, messy genset telemetry with known failure dates |
| Machine learning | scikit-learn `MLPRegressor`, `MLPClassifier`, `StandardScaler` | Small neural networks: accurate enough, fast, easy to export |
| Uncertainty | Split-conformal prediction (hand-written, NumPy) | Gives every prediction an 80% range with a statistical guarantee |
| Explainability | Occlusion attribution (hand-written) | Shows which sensor drives each prediction |
| Real-data validation | NASA C-MAPSS turbofan dataset | Standard public benchmark for remaining-life prediction |
| Model export | JSON (weights, scaler, normaliser, intervals, metrics) | One 56 KB file, read by the browser |
| Inference | Plain JavaScript (`web/core.js`) | Runs the trained networks in the browser, no ML library needed |
| Front end | HTML, CSS, vanilla JS, hand-drawn SVG charts | Single file, works offline, no build tools or frameworks |
| Retrieval (RAG) | TF-IDF search written in JS | Finds the right troubleshooting guides for the copilot |
| LLM | Claude (inside claude.ai), Google Gemini or Groq/Llama via REST | Writes diagnoses, tickets and customer notes |
| Testing | Node.js parity test; Playwright screenshots | Proves the JS model equals the Python model; checks the UI renders |
| Hosting | GitHub Pages or claude.ai artifact | Free, shareable link |

---

## 4. Repository layout

```
genset-health-copilot/
├── README.md               short overview and results
├── RUNBOOK.md              this file
├── requirements.txt        numpy, pandas, scikit-learn
├── src/
│   ├── simulate.py         genset telemetry simulator (5 failure modes + messy data)
│   ├── features.py         load/ambient normalisation + rolling median level + trend slope
│   ├── train.py            train, calibrate ranges, evaluate vs fixed alarms, sweep thresholds, export
│   ├── get_cmapss.py       downloads NASA C-MAPSS
│   ├── cmapss.py           same method on real engine data
│   └── build_web.py        inlines core.js + model JSON into web/index.html
├── web/
│   ├── core.js             JS engine: simulator, features, neural nets, ranges, explanations, data quality, retrieval
│   ├── index.src.html      the dashboard and copilot (source)
│   └── index.html          built single-file app (open this)
├── models/
│   ├── genset_models.json  weights, scaler, normaliser, intervals, thresholds, metrics, sweep, NASA results
│   └── cmapss_results.json NASA results per subset
├── data/
│   ├── parity_fixture.csv  one test genset + Python predictions (for the parity test)
│   └── cmapss/             NASA data (downloaded; not committed)
├── tests/
│   ├── parity.js           JS vs Python check
│   └── screenshots.py      regenerates docs/screenshots
└── docs/
    ├── AI_AT_CUMMINS.md    one-page answer to "how would you use AI at Cummins?"
    └── screenshots/        images used in this runbook
```

---

## 5. How it works, end to end

```mermaid
flowchart LR
  A[Sensors on genset<br/>J1939 CAN bus] --> B[Daily summary<br/>9 sensors + load + ambient]
  B --> C[Normalise<br/>vs healthy engine at same load/temp]
  C --> D[Features<br/>7-day median level + 14-day trend]
  D --> E1[Neural net 1<br/>remaining life]
  D --> E2[Neural net 2<br/>failure mode]
  E1 --> F[Conformal 80% range]
  E1 & E2 --> G[Occlusion explanation]
  B --> H[Data-quality checks]
  F & G & H --> I[Alert rule<br/>life < 45 d for 3 days]
  I --> J[Copilot: retrieve guides → LLM]
  J --> K[Diagnosis · Ticket · Customer note]
```

### 5.1 The data (simulated, `src/simulate.py`)
Real genset telemetry with failure records is proprietary, so a **physics-inspired simulator** creates it. Each genset produces **one row per day**:

| Sensor | Unit | J1939 SPN | What a fault does to it |
|---|---|---|---|
| Coolant temperature | °C | 110 | Rises with cooling-system faults |
| Oil pressure | kPa | 100 | Falls with lubrication faults and bearing wear |
| Oil temperature | °C | 175 | Rises with cooling, lubrication and bearing faults |
| Exhaust temperature | °C | 173 | Rises with injector fouling |
| Cylinder exhaust spread | °C | – | Widens when one injector is bad |
| Vibration | mm/s | – | Rises sharply with bearing wear |
| Cranking voltage | V | 168 | Dips lower as batteries weaken |
| Crank-to-run time | s | – | Lengthens as batteries or starter fail |
| Fuel rate | L/h | 183 | Rises up to 12% with injector faults |

**Healthy behaviour** depends on load and ambient temperature. For example, coolant runs at about `78 + 14×load + 0.35×(ambient − 30)` °C.

**Degradation:** a fault starts on an onset day and grows as `d = ((t − onset) / span)^p`, from 0 (healthy) to 1 (failure). Its effect on each sensor is scaled by d and by a per-unit **severity**.

**Messiness** (on purpose, so the results aren't too perfect):
- Fault severity varies, so some failures give only a faint signal.
- **10% of failures are sudden** (5–15 days), so no method can warn weeks ahead.
- About 15% of units have **two faults at once**.
- **2% of readings are missing**, and some sensors go **offline for 3–10 days**.
- **0.5% of readings are spikes** of ±8 standard deviations.
- Some sensors get **stuck** and repeat one value for 5–15 days.
- Each unit has small manufacturing offsets.

900 failing gensets are generated (split 540 train / 180 calibration / 180 test **by unit**), plus 200 healthy gensets run for a year to measure false alarms.

### 5.2 Normalisation, the key idea (`fit_normaliser`, `zscores`)
A coolant reading of 95 °C is fine at full load on a hot afternoon in Chennai, and worrying at light load on a cool morning. So for each sensor we fit a **linear model of the healthy value** from load and ambient temperature, then convert every reading to a **z-score**:

```
z = (reading − expected healthy value) / normal spread
```

The spread is the **MAD** (median absolute deviation), so spikes don't inflate it. After this, z ≈ 0 means "normal for these conditions", and z = 5 means "five times further off than normal variation".

The same idea is used on the NASA data, normalising per flight regime, and it's why the model does well on the subsets with six operating conditions.

### 5.3 Features (`make_features` in Python, `features()` in JS)
For each of the 9 sensors:
- **Level:** the median of the last 7 days of z. The median ignores one-off spikes.
- **Trend:** the least-squares slope of the last 14 days of z. This catches slow drift early.

Missing readings are skipped. 9 sensors × 2 = **18 features** per genset per day.

### 5.4 The models (`train.py`)
| Model | Input → layers → output | Target |
|---|---|---|
| Remaining-life regressor | 18 → 48 → 24 → 1 (ReLU) | Days to failure, **capped at 90** (beyond that "healthy" is all we can say) |
| Failure-mode classifier | 18 → 48 → 24 → 6 (softmax) | healthy / cooling / lubrication / fuel_injection / starting_system / bearing_wear |

Both use Adam optimisation, L2 regularisation (`alpha=1e-3`) and early stopping. Together they have about 4,300 weights, small enough for a browser or an edge device.

### 5.5 Prediction ranges (split-conformal prediction)
A single number like "18 days" hides uncertainty. We use **split-conformal prediction**:
1. Run the trained model on **180 calibration gensets** it never trained on.
2. Group the errors by predicted value: 0–15, 15–30, 30–45, 45–60, 60–75 and 75–90 days.
3. In each group, take the 10th and 90th percentile of the error.
4. For a new prediction p in that group, the range is `[p + 10th, p + 90th]`.

On the test set, **80% of true values land inside the 80% range**.

### 5.6 Alerts
An alert fires when the predicted life is **below 45 days for 3 days in a row**. The 3-day persistence stops one noisy day from triggering it.

Why 45: the threshold sweep (section 7) shows that up to 45 days there are **no false alarms**, while above 50 they climb quickly (6.5% at 60 days, 72% at 75). 45 days also gives time to order parts and book a visit.

Status labels: **Act now** below 20 days · **Plan service** below 45 · **Healthy** otherwise. The value shown is a 3-day average of the prediction.

### 5.7 Explanations (occlusion attribution, `explain()`)
For each sensor, set its two features to 0 ("this sensor looks perfectly healthy") and re-run the model. The increase in predicted life is the number of **days of life that sensor's drift is costing**. Example: "Oil pressure 34 d" means that if oil pressure looked normal, the model would predict 34 more days of life.

### 5.8 Data-quality checks (`dataQuality()`)
These run over the last 14 days of each sensor:
- **Missing:** 3 or more readings absent.
- **Stuck:** the same value 4 or more days in a row.
- **Spike:** a reading more than 6 standard deviations from that sensor's recent median (ignored by the median filter).

These checks show on the genset card and in the unit panel, and are passed to the copilot so it can mention them.

### 5.9 The copilot (retrieval-augmented generation)
1. **Context:** the selected genset's site, size and duty; predicted life and range; failure-mode probabilities; the top 5 sensors from the explanation, with their 7-day value against the expected value and the trend; alert history; data-quality issues.
2. **Retrieval:** a TF-IDF search over a knowledge base of **12 troubleshooting guides** (cooling ×3, lubrication ×2, fuel ×2, starting ×2, bearings ×2, standby practice ×1) picks the 2–3 most relevant.
3. **Prompt:** context, retrieved guides and a task instruction are sent to the LLM. The instruction tells it to use only this data, say when it is uncertain, never invent part numbers or prices, and stay under 230 words.
4. **Output:** shown as headings, bullets and numbered steps, with the retrieved guides listed as chips underneath.

Because the **decision comes from the measured data and the model**, and the LLM only explains it, the risk of the LLM making things up is limited.

### 5.10 Browser and Python must agree
`web/core.js` re-implements the simulator, the features and the neural-network maths. `tests/parity.js` runs the JS on a test genset (including days with missing readings) and checks it matches scikit-learn: **max difference 0.0004 days**.

---

## 6. Every feature on the screen

### 6.1 Header and time controls
| Control | What it does |
|---|---|
| **Day N** | The current simulated day. The fleet starts with 120 days of history. |
| **Play / Pause** | Advances time automatically. Every genset gets a new day of data and new predictions. |
| **+1 day** | Advances exactly one day (pauses first). |
| **Speed (1× / 3× / 8×)** | How fast Play runs. |
| **Section links** | Jump to Fleet, Unit detail, AI copilot, Model results, Real-data check, Business case, How it works. |

### 6.2 Fleet board
![Fleet](docs/screenshots/01-fleet.png)

| Element | Meaning |
|---|---|
| **2/12 gensets need attention** | Count of units with status *Plan service* or *Act now* |
| **Most urgent** | The unit with the lowest predicted life, its fault and the days left |
| **91% vs 6%** | Share of test failures flagged at least 14 days ahead: AI against fixed alarm limits |
| **Genset card** | ID, site, size (kVA), standby/prime, status dot, predicted life, health bar |
| **Data quality issue** | A sensor on this unit is missing or stuck (spikes alone don't trigger this) |
| Click a card | Selects that genset for Unit detail and the Copilot |

The sample fleet is set up to show different situations:
- **DG-01** (data centre): starting-system failure, Act now.
- **DG-03** (hospital): cooling fault plus a weaker second fuel-injection fault.
- **DG-05**: an early fuel fault that becomes visible as you press Play.
- **DG-07**: stuck oil-pressure sensor.
- **DG-09**: coolant sensor offline.
- The rest are healthy.

### 6.3 Unit detail
![Unit detail](docs/screenshots/02-unit-detail.png)

| Element | Meaning |
|---|---|
| **Status + big number** | Predicted remaining useful life (3-day average). "90+ days" means healthy. |
| **80% range** | Conformal range: 8 times out of 10, the true value lies inside. |
| **Data quality box** | Missing, stuck or spiking sensors in the last 14 days |
| **Most likely failure mode** | Classifier probabilities, top 4 |
| **Why the model thinks so** | Occlusion explanation: days of life each sensor's drift is costing |
| **Predicted life chart** | Black line = prediction, grey band = 80% range, green line = day the AI alert fired, red line = day a fixed alarm limit tripped (if ever) |
| **9 sensor charts** | Thin line = daily reading, bold = 7-day median, dashed = healthy expected value, green band = normal range (±2σ), red dotted = fixed alarm limit, gaps = missing data. A red border means the sensor is costing more than 5 days of life. |
| **Demo: inject a fault** | Pick a failure mode and click **Inject & play**: the fault starts today (failure in 60 days) and time starts running |
| **Mark repaired** | Removes the fault, as if a technician fixed it; the prediction recovers over the next two weeks |

**Fault-injection demo**: lubrication fault injected on a healthy hospital genset. The AI alert fires while oil pressure is still far above the fixed alarm limit:

![Fault injection](docs/screenshots/08-fault-injection.png)

**Data-quality demo**: DG-07's oil-pressure sensor is stuck. The model still reads the unit as healthy, and the stuck sensor is flagged for a check:

![Data quality](docs/screenshots/09-data-quality.png)

### 6.4 AI service copilot
![Copilot](docs/screenshots/03-copilot.png)

| Button | Output |
|---|---|
| **Diagnose this genset** | For the engineer: Diagnosis, Evidence (with numbers), Checks in order, Parts to stage, Urgency |
| **Draft the service ticket** | For the distributor: summary, priority and due date, work to perform, parts to reserve, notes |
| **Explain it to the site manager** | Plain English, no jargon: what we found, the risk, what we'll do, downtime needed |
| **Ask anything about this unit** | Free question, answered from this unit's data (needs an LLM; offline mode shows the diagnosis) |
| **Retrieved chips** | Which knowledge-base guides were used (the "R" in RAG) |
| **Engine label** | Which model is answering: Claude, Gemini, Groq or offline |
| **AI settings** | Choose the provider, paste an API key and set the model name |

![AI settings](docs/screenshots/10-ai-settings.png)

### 6.5 Model results
![Results](docs/screenshots/04-results.png)

- **Four headline figures:** failures flagged 14+ days ahead; failures with no warning at all; false alarms on healthy gensets; failure-mode accuracy and life error.
- **Median warning by failure mode:** AI against fixed limits, for each of the 5 modes.
- **Confusion matrix:** rows are the true state and columns the prediction. The diagonal shows correct answers; most mistakes are early faults read as healthy.
- **Choosing the alert threshold:** for each threshold, failures caught early (green) against healthy gensets falsely flagged (red). The 45-day setting in use is outlined.
- **Ranges you can trust:** coverage of the 80% ranges and their typical width, with an honest caveat.

### 6.6 Real-data check (NASA C-MAPSS)
![NASA](docs/screenshots/05-nasa-real-data.png)

- **Table:** this model's RMSE on all four subsets next to two well-known published deep-learning baselines, plus how often the true value fell inside the 80% range.
- **Chart:** 40 FD001 test engines sorted by true remaining life. Black dot = prediction, grey bar = 80% range, red dot = truth.

### 6.7 Business case
![Business case](docs/screenshots/06-business-case.png)

Edit any of the 7 assumptions and the results update instantly:
```
failures caught = fleet × failure rate × share caught early
cost avoided    = failures caught × (unplanned cost − planned cost)
downtime saved  = failures caught × (unplanned hours − planned hours)
```
The defaults are illustrative assumptions, not Cummins figures.

### 6.8 How it would run at Cummins
![How it works](docs/screenshots/07-how-it-works.png)

The six-step pipeline (Sense → Collect → Normalise → Predict → Explain → Act), the feedback loop that turns technician-confirmed repairs into new training labels, why it matters to Cummins, the design choices, and the next steps to production.

### 6.9 Mobile
The whole page adapts to phone screens.

<img src="docs/screenshots/11-mobile.png" width="300" alt="Mobile view">

---

## 7. Results and honest limitations

### Simulated genset fleet (180 test gensets run to failure, 200 healthy gensets for a year)
| Metric | AI model | Fixed alarm limits |
|---|---|---|
| Failures flagged **14+ days ahead** | **91%** | 6% |
| Median warning before failure | **35 days** | 0 days (most never trip before failure) |
| Failures with no warning at all | **7 / 180** (mostly sudden failures) | 115 / 180 |
| Healthy gensets falsely flagged in a year | **0%** | 4% (tripped by sensor spikes) |
| Failure-mode accuracy | 94% overall, 98% once a fault is developed | – |
| Remaining-life error (final 90 days) | MAE 15 days, RMSE 21 days | – |
| 80% range coverage | 80% overall; 71% in the final 90 days | – |

**Alert threshold sweep** (failures flagged 14+ days ahead / healthy units falsely flagged):
| Threshold | 20 d | 30 d | 40 d | **45 d** | 50 d | 60 d | 70 d |
|---|---|---|---|---|---|---|---|
| Caught early | 54% | 81% | 90% | **91%** | 91% | 91% | 93% |
| False alarms | 0% | 0% | 0% | **0%** | 1% | 6.5% | 41.5% |

### Real data: NASA C-MAPSS (RMSE in cycles, lower is better)
| Subset | Operating regimes | LSTM (Zheng 2017) | CNN (Li 2018) | **This model** | 80% range hit |
|---|---|---|---|---|---|
| FD001 | 1 | 16.1 | 12.6 | **15.3** | 74% |
| FD002 | 6 | 24.5 | 22.4 | **14.9** | 84% |
| FD003 | 1 | 16.2 | 12.6 | **13.6** | 72% |
| FD004 | 6 | 28.2 | 23.3 | **15.5** | 78% |

Baselines as tabulated in Serradilla et al. (2020), *Deep learning models for predictive maintenance: a survey*. The best recent models reach about 11–12 on FD001, so this is **competitive but not state of the art**. Its advantage on FD002/FD004 comes from per-regime normalisation.

### Limitations (say these before an interviewer does)
1. **Genset results are on simulated data.** The method is real; the exact numbers need a pilot on field telemetry.
2. **Ranges are over-confident in the final 90 days** (71% against an 80% target), because faint early faults look healthy. Fix: calibrate per failure mode on real data.
3. **Sudden failures can't be predicted weeks ahead** by any method that relies on gradual drift.
4. **The knowledge base is 12 generic guides**, not Cummins service content.
5. **One fault label per unit.** With two faults, the classifier names the dominant one.

---

## 8. Code reference: every function

### Python
| File | Function | What it does |
|---|---|---|
| simulate.py | `healthy_mean(load, amb)` | Expected healthy value of each sensor at a given load and ambient temperature |
| | `fault_effect(mode, d, e, mult)` | Adds a fault's shift to each sensor for degradation level d |
| | `degradation(f, t)` | Power-law degradation 0→1 between onset and failure |
| | `make_unit(rng, mode, horizon)` | Draws a unit's hidden properties: offsets, fault, second fault, stuck/outage episodes, sudden or gradual |
| | `simulate_day(rng, u, t, prev)` | One day of readings, including noise, spikes, stuck values and missing data |
| | `simulate_unit / simulate_fleet / simulate_healthy` | A whole unit's life; the training fleet; year-long healthy units |
| features.py | `fit_normaliser(df)` | Fits the healthy linear model and the robust (MAD) spread per sensor |
| | `zscores(df, norm)` | Converts readings to z-scores |
| | `make_features(df, norm)` | 7-day rolling median level + 14-day least-squares slope, skipping missing data |
| train.py | (script) | Split by unit → train both networks → conformal calibration → evaluation against fixed limits → threshold sweep → export JSON + parity fixture |
| | `interval(p)` | Conformal range for predictions p |
| | `first_run(mask, k)` | First day a condition is true k days in a row (alert persistence) |
| | `threshold_mask(g)` | Days on which any fixed alarm limit is exceeded |
| | `evaluate(alert_rul)` | Lead time, misses, % flagged 14+ days ahead and false alarms for one threshold |
| cmapss.py | `regimes / featurise / run` | NASA: find the flight regime, normalise per regime, build features, train a 3-network ensemble, conformal ranges, standard test |
| | `nasa_score(err)` | Asymmetric NASA scoring function (late predictions penalised more) |
| build_web.py | (script) | Inlines `core.js` and the model JSON into `index.html` |

### JavaScript (`web/core.js`, exposed as `GHC`)
| Function | What it does |
|---|---|
| `rng(seed)` | Seeded random numbers (mulberry32 + Box-Muller), so the demo is repeatable |
| `makeUnit(seed, fault, opts)` / `simulateDay(u, t)` | Browser version of the simulator |
| `expected(s, row)` / `z(s, row)` | Healthy expectation and z-score |
| `features(hist, i)` | The same 18 features as Python |
| `mlp(net, x, softmax)` | Neural-network forward pass: matrix multiply + ReLU (+ softmax) |
| `predict(hist, i)` | Features → life + mode probabilities |
| `interval(rul)` | Conformal 80% range |
| `explain(f, rul)` | Occlusion explanation |
| `dataQuality(hist)` | Missing, stuck and spike checks |
| `buildIndex(docs)` | TF-IDF retriever over the knowledge base |

### Page script (`web/index.src.html`)
`stepUnit` (advance one genset one day; update alert and fixed-alarm days) · `status` · `renderFleet` · `renderUnit` · `drawRUL` · `drawCharts` · `context` (builds the copilot's evidence) · `prompt` (task-specific LLM instructions) · `ask` (retrieve → call LLM → render) · `offline` (fallback answers) · `external` (Gemini/Groq REST calls) · `md` (safe markdown renderer) · `calc` (business case).

---

## 9. Key terms

| Term | Meaning |
|---|---|
| **Genset** | Diesel engine + alternator that generates electricity. *Standby* gensets wait for power cuts; *prime* gensets run as the main supply. |
| **kVA** | Kilovolt-ampere, the power rating of a genset. |
| **Predictive maintenance** | Fixing equipment based on predicted failure, rather than on a fixed schedule (preventive) or after it breaks (reactive). |
| **RUL (remaining useful life)** | Predicted time until a component can no longer do its job. |
| **Failure mode** | *How* something fails, e.g. cooling-system degradation versus battery weakness. |
| **ECM** | Engine Control Module, the engine's computer that reads its sensors. |
| **J1939 / SPN** | SAE J1939 is the standard CAN-bus protocol for heavy-duty engines; each signal has a Suspect Parameter Number (SPN 110 = coolant temperature). |
| **Telemetry** | Sensor data sent remotely from the machine. |
| **Edge gateway** | A small device at the site that collects, condenses and transmits data. |
| **Fixed alarm limit** | A hard threshold (e.g. coolant > 104 °C) that triggers an alarm. Simple, but late. |
| **Normalisation** | Removing expected effects (load, temperature) so only abnormal behaviour remains. |
| **z-score** | (value − expected) / normal spread. 0 = normal, ±3 = unusual. |
| **MAD** | Median absolute deviation, a measure of spread that isn't distorted by outliers. |
| **Rolling median** | The middle value of the last N days; ignores one-off spikes. |
| **Least-squares slope** | The best-fit straight-line trend through recent points. |
| **Feature** | A number computed from raw data and fed to a model. |
| **MLP (multilayer perceptron)** | A basic neural network of fully connected layers. |
| **ReLU** | Activation function max(0, x); lets the network learn non-linear patterns. |
| **Softmax** | Turns raw scores into probabilities that add up to 1. |
| **StandardScaler** | Rescales each feature to mean 0, standard deviation 1 before training. |
| **Early stopping** | Stops training when validation error stops improving, to avoid overfitting. |
| **Overfitting** | Memorising the training data instead of learning patterns that generalise. |
| **Train / calibration / test split by unit** | Each genset is in only one set, so the model is tested on machines it never saw (no leakage). |
| **Data leakage** | When test information sneaks into training, making results look better than they are. |
| **RMSE / MAE** | Root-mean-square error / mean absolute error. Average prediction error; RMSE penalises big misses more. |
| **NASA score** | C-MAPSS scoring function that penalises *late* predictions more than early ones, since late is dangerous. |
| **Confusion matrix** | Table of true class against predicted class. |
| **Accuracy / macro-F1** | Share of correct predictions / the average F1 score across classes, so small classes count equally. |
| **Lead time** | How many days before failure the alert fired. |
| **False alarm** | An alert on a machine that isn't failing. |
| **Alert persistence** | Requiring the condition for several days in a row before alerting. |
| **Precision-recall / threshold trade-off** | Alerting earlier catches more failures but flags more healthy machines. |
| **Prediction interval** | A range expected to contain the true value with a stated probability. |
| **Conformal prediction** | A method that turns any model's errors on held-out data into ranges with a coverage guarantee. |
| **Coverage** | How often the true value actually falls inside the range. |
| **Explainable AI (XAI)** | Methods that show *why* a model made a prediction. |
| **Occlusion attribution** | Explanation by removing (occluding) one input and measuring how the output changes. |
| **LLM** | Large language model (Claude, Gemini, Llama). |
| **RAG (retrieval-augmented generation)** | Fetch relevant documents first, then have the LLM answer using them, so answers are grounded. |
| **TF-IDF** | Term frequency–inverse document frequency, a classic keyword-relevance score for search. |
| **Hallucination** | An LLM stating something plausible but false. Limited here by grounding and strict instructions. |
| **C-MAPSS** | NASA's simulated turbofan engine run-to-failure dataset, the standard RUL benchmark (FD001–FD004). |
| **Operating regime** | A distinct operating condition (altitude, speed, throttle); C-MAPSS FD002/FD004 have six. |
| **Wet stacking** | Unburnt fuel and carbon build-up in diesels run at light load for long periods. |
| **Aftermarket** | Parts and service sold after the original equipment sale. |
| **Distributor / dealer network** | Cummins' service partners who do the repairs. |
| **Destination Zero** | Cummins' strategy to cut greenhouse gas and air-quality emissions from its products. |

---

## 10. Demo script (3 minutes)

1. **Problem (20 s).** "Data centres are buying standby power fast. A genset that doesn't start in a grid outage is their worst case. Today's controllers use fixed alarm limits, which trip late, often days before or at failure."
2. **Fleet (20 s).** "12 gensets. Two need attention. DG-01 at a Navi Mumbai data centre has about 5 days left with a starting-system fault."
3. **Unit detail (40 s).** "Cranking voltage is falling and crank time rising. The explanation shows crank time alone costs 55 days of life. Here's the 80% range. The AI alert fired on day 83; the fixed alarm only tripped on day 113."
4. **Copilot (30 s).** Click *Diagnose*, then *Explain it to the site manager*. "It retrieves the right guides and writes for each audience. The decision comes from data; the LLM only explains."
5. **Live injection (30 s).** Select DG-04 → Lubrication → Inject & play. "Watch the prediction drop, and the alert fire while oil pressure is still far above the alarm limit."
6. **Results (30 s).** "On messy simulated data, 91% of failures flagged two weeks ahead against 6% for fixed limits, with no false alarms on 200 healthy gensets. I chose 45 days from this trade-off curve. On NASA's real engine data, RMSE is about 15, competitive with published deep learning."
7. **Close (10 s).** "Next step: a 3-month pilot on 50 data-centre gensets with one distributor."

---

## 11. FAQ

**Why simulated data?** Real genset failure data is proprietary. The simulator encodes known physics (coolant rises with cooling faults and so on) and deliberate messiness. To show the method transfers, it was also run on NASA's real engine data.

**Why a small MLP and not an LSTM or transformer?** The engineered features (level + trend) already capture the time pattern. A small network is fast, explainable, runs on an edge device or in a browser, and on NASA data is competitive with published LSTMs. With more real data, a sequence model is a natural next step.

**How do you stop false alarms?** Load/ambient normalisation, a rolling median against spikes, 3-day persistence, and choosing the threshold from the trade-off curve.

**How would it get real labels?** From warranty claims and service work orders: each confirmed repair gives the failure date and mode. That's the feedback loop.

**What if a sensor fails?** Data-quality checks flag missing or stuck sensors; the features skip missing readings, and the copilot mentions it.

**Is the LLM making the decision?** No. The neural networks decide; the LLM only turns the evidence into readable text, using retrieved guides.

**How long did it take, and did you use AI tools?** Answer honestly: built quickly with AI assistance, and every design choice is understood and explainable (this runbook).

---

## 12. Troubleshooting

| Problem | Fix |
|---|---|
| Page is blank | Use a modern browser. If opened as a file, try `python -m http.server` (2.3). Check the console (F12) for errors. |
| Copilot says "offline knowledge base" | No LLM available. Add a Gemini or Groq key in AI settings, or open the claude.ai link. |
| "Gemini returned 400/403" | Wrong key or model name. Check them in AI settings. |
| Gemini/Groq doesn't work on the claude.ai link | That host blocks outside requests. Use GitHub Pages or a local file. |
| `ModuleNotFoundError: sklearn` | Activate the virtual environment and `pip install -r requirements.txt`. |
| `FileNotFoundError: data/cmapss/...` | Run `python src/get_cmapss.py` first. |
| PARITY FAILED | You changed Python features without updating `web/core.js` (or the reverse). Keep them in sync, then retrain and rebuild. |
| Numbers on the page didn't change after retraining | Run `python src/build_web.py` again. |

---

## 13. Changing and extending it

- **Change the alert threshold:** `ALERT_RUL` in `src/train.py` → retrain → rebuild.
- **Add a sensor:** add it to `SENSORS`, `NOISE`, `healthy_mean` and any `fault_effect` in **both** `simulate.py` and `core.js`; add a label in the page's `SN` map; retrain; rebuild; run the parity test.
- **Add a failure mode:** add it to `MODES` and `fault_effect` (both files), add knowledge-base guides in the page's `KB` array, and a name in `MN`.
- **Use real data:** replace `simulate_fleet()` with a loader producing the same columns (`unit, day, load, ambient, <sensors>, rul, mode, degradation`). Everything downstream stays the same.
- **Expand the copilot's knowledge:** add entries to `KB` (id, title, tags, text, checks, parts). In production, replace TF-IDF with embeddings over real service manuals.
