# How I would use AI at Cummins: one page

*Anmol Raj · M.Tech Artificial Intelligence, Thapar Institute · Dec 2026*

**The idea:** Cummins already has what most companies lack for AI: millions of engines and gensets producing sensor data, a global service network producing labelled repair records, and decades of engineering documentation. The highest-value AI connects those three. Below are five use cases, ranked by value and how quickly each could start. The first is built and demoed.

| # | Use case | Business problem | AI approach | Data Cummins already has | Value | First step |
|---|---|---|---|---|---|---|
| **1** | **Predictive maintenance + service copilot** *(built: Genset Health Copilot)* | Unplanned genset and engine failures; standby units failing to start in outages at data centres and hospitals | Physics-normalised sensor features → neural networks for remaining life and failure mode, with conformal ranges and explanations → RAG copilot writes the diagnosis and ticket | Connected-engine and genset-controller telemetry, service work orders, service manuals | Fewer emergency repairs, uptime for customers, parts and service kept in the distributor network, lower warranty cost | Back-test on historical telemetry and work orders from one distributor; 3-month pilot on 50 data-centre gensets |
| **2** | **Technician knowledge copilot** | Field technicians lose time searching manuals and fault-code guides; expertise varies across distributors | RAG over service manuals, fault-code guides and past resolved cases; multilingual answers (Hindi and regional languages) with cited sources | Service documentation, resolved work orders, warranty claim notes | Faster first-time fix, consistent quality across distributors, faster onboarding of new technicians | Index one engine platform's manuals; measure time-to-diagnosis with 20 technicians |
| **3** | **Aftermarket parts demand forecasting** | Stock-outs delay repairs; overstock ties up working capital across many part numbers and locations | Hierarchical forecasting for intermittent demand (gradient boosting / Croston-type methods), using installed base, seasonality and **predicted failures from #1 as a leading signal** | Parts sales history, installed base by region, telematics | Higher fill rate, lower inventory, parts ready when the predicted failure arrives | Forecast the top 500 service parts for one region; compare with the current plan |
| **4** | **Warranty claim analytics** | Emerging quality issues are noticed late; claim review is manual | NLP/LLM classification of technician claim text into root causes; clustering to spot new failure patterns early; anomaly scores for unusual claims | Warranty claims with free-text notes, part numbers, build dates | Earlier detection of quality issues (fewer affected engines), lower warranty spend, faster claim processing | Classify one year of claims for one engine family; check that the clusters match known issues |
| **5** | **Visual inspection on production lines** | Manual inspection of castings, machined surfaces and welds is slow and inconsistent | Computer vision: supervised defect detection, plus anomaly detection (trained only on good parts) where defects are rare | Line camera images, quality records | Fewer escapes to customers, less scrap, inspection at line speed | Pilot one inspection station with a few thousand labelled images |

**Also worth exploring:** fuel and emissions optimisation for fleets and genset load scheduling (supports Destination Zero); generative design and simulation surrogates in engineering; supplier risk monitoring.

### How I'd prioritise
- **Start with #1 and #2.** They share the same foundation (telemetry + service knowledge), give fast visible value to customers and distributors, and #1 feeds #3.
- **Measure from day one.** For #1: failures flagged 14+ days ahead, false alarms per unit per year, avoided emergency repairs. For #2: time to diagnosis and first-time fix rate.

### Principles
1. **Engineers stay in control.** Models recommend and explain; people decide.
2. **Honest uncertainty.** Every prediction comes with a range, and every copilot answer cites its sources.
3. **Built for messy data.** Missing, stuck and spiking sensors are expected and flagged.
4. **Closed loop.** Every confirmed repair becomes a new training label, so the system gets better with use.

*Demo, code and results: github.com/anmolbuilds/genset-health-copilot*
