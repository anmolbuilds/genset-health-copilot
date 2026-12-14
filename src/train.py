"""
Train the models behind Genset Health Copilot and export them for in-browser inference.

  1. RUL regressor        MLP -> remaining useful life in days (capped at 90)
  2. Prediction interval  split-conformal residual quantiles per predicted-RUL band (80% target)
  3. Failure-mode model   MLP -> which subsystem is degrading (6 classes)
  4. Anomaly evidence     physics-normalised z-scores vs healthy baseline (no training needed)

Data split is by UNIT: 60% train, 20% calibration (for the intervals), 20% test.
Everything is compared with the fixed-threshold alarms a genset controller typically uses today,
and the alert threshold is swept to show the early-warning vs false-alarm trade-off.

Run:  python src/train.py      (from the repo root; about a minute on a laptop)
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from simulate import simulate_fleet, simulate_healthy, SENSORS, MODES
from features import fit_normaliser, make_features, feature_names

RUL_CAP = 90
ALERT_RUL, ALERT_DAYS = 45, 3          # model alert: predicted RUL < 45 d for 3 days in a row
ALPHA = 0.2                            # 80% prediction intervals
BANDS = [0, 15, 30, 45, 60, 75, RUL_CAP + 1]
# Typical fixed controller limits (illustrative) used as the "today" baseline
THRESHOLDS = dict(coolant_temp=(">", 104), oil_pressure=("<", 220), oil_temp=(">", 112),
                  exhaust_temp=(">", 640), exh_spread=(">", 55), vibration=(">", 9.5),
                  crank_volt=("<", 17.5), crank_time=(">", 6.5))

t_start = time.time()
os.makedirs("data", exist_ok=True); os.makedirs("models", exist_ok=True)

df = simulate_fleet(900, seed=42)
units = df.unit.unique()
rng = np.random.default_rng(7)
perm = rng.permutation(units)
test_u, cal_u = set(perm[:180]), set(perm[180:360])
split = np.where(df.unit.isin(test_u), "test", np.where(df.unit.isin(cal_u), "cal", "train"))
tr, ca, te_m = split == "train", split == "cal", split == "test"

norm = fit_normaliser(df[tr])
F, Z = make_features(df, norm)
y_rul = np.minimum(df.rul.values, RUL_CAP).astype(float)
y_cls = np.where(df.degradation >= 0.05, df["mode"], "healthy")

scaler = StandardScaler().fit(F[tr])
X = scaler.transform(F)
kw = dict(hidden_layer_sizes=(48, 24), activation="relu", alpha=1e-3, batch_size=512, learning_rate_init=2e-3,
          max_iter=150, early_stopping=True, n_iter_no_change=8, random_state=0)
reg = MLPRegressor(**kw).fit(X[tr], y_rul[tr])
clf = MLPClassifier(**kw).fit(X[tr], y_cls[tr])
pred = np.clip(reg.predict(X), 0, RUL_CAP)

# ---------- conformal intervals from the calibration units ----------
resid = y_rul[ca] - pred[ca]
intervals = []
for a, b in zip(BANDS[:-1], BANDS[1:]):
    r = resid[(pred[ca] >= a) & (pred[ca] < b)]
    intervals.append(dict(lo_edge=a, hi_edge=b, lo=float(np.quantile(r, ALPHA / 2)), hi=float(np.quantile(r, 1 - ALPHA / 2)), n=int(len(r))))


def interval(p):
    i = np.clip(np.searchsorted(BANDS[1:-1], p, side="right"), 0, len(intervals) - 1)
    lo = np.array([intervals[k]["lo"] for k in np.atleast_1d(i)]); hi = np.array([intervals[k]["hi"] for k in np.atleast_1d(i)])
    return np.clip(p + lo, 0, RUL_CAP), np.clip(p + hi, 0, RUL_CAP)


# ---------- evaluation on held-out test units ----------
te = df[te_m].copy()
te["rul_pred"] = pred[te_m]
te["cls_pred"] = clf.predict(X[te_m])
te["y_cls"] = y_cls[te_m]
yt = np.minimum(te.rul.values, RUL_CAP)
lo, hi = interval(te.rul_pred.values)
near = (te.rul <= RUL_CAP).values
metrics = dict(
    rul_rmse_all=float(np.sqrt(mean_squared_error(yt, te.rul_pred))),
    rul_mae_all=float(mean_absolute_error(yt, te.rul_pred)),
    rul_rmse_last90=float(np.sqrt(mean_squared_error(yt[near], te.rul_pred[near]))),
    rul_mae_last90=float(mean_absolute_error(yt[near], te.rul_pred[near])),
    interval_coverage=float(np.mean((yt >= lo) & (yt <= hi))),
    interval_coverage_last90=float(np.mean(((yt >= lo) & (yt <= hi))[near])),
    interval_width_median_last90=float(np.median((hi - lo)[near])),
    mode_accuracy=float(accuracy_score(te.y_cls, te.cls_pred)),
    mode_macro_f1=float(f1_score(te.y_cls, te.cls_pred, average="macro")),
)
dz = (te.degradation >= 0.3).values
metrics["mode_accuracy_developed"] = float(accuracy_score(te.y_cls[dz], te.cls_pred[dz]))


def first_run(mask, k):
    run = 0
    for i, m in enumerate(mask):
        run = run + 1 if m else 0
        if run >= k:
            return i - k + 1
    return None


def threshold_mask(g):
    m = np.zeros(len(g), bool)
    for s, (op, v) in THRESHOLDS.items():
        x = g[s].values
        m |= np.nan_to_num((x > v) if op == ">" else (x < v), nan=False).astype(bool)
    return m


# healthy units: a year each, same messy data, for false alarms
H = simulate_healthy(200, days=365, seed=99)
FH, _ = make_features(H, norm)
H["rul_pred"] = np.clip(reg.predict(scaler.transform(FH)), 0, RUL_CAP)
hgroups = [g for _, g in H.groupby("unit")]
tgroups = [g for _, g in te.groupby("unit")]


def evaluate(alert_rul):
    leads, missed, short = [], 0, 0
    for g in tgroups:
        T = g.failure_day.iloc[0]; a = first_run(g.rul_pred.values < alert_rul, ALERT_DAYS)
        lead = 0 if a is None else int(T - g.day.values[a]); leads.append(lead)
        missed += a is None; short += lead < 14
    fa = sum(first_run(g.rul_pred.values < alert_rul, ALERT_DAYS) is not None for g in hgroups)
    return dict(alert_rul=alert_rul, lead_median=float(np.median(leads)), missed=int(missed),
                warned_14d_pct=float(100 * (1 - short / len(tgroups))), false_alarm_pct=float(100 * fa / len(hgroups)))


sweep = [evaluate(t) for t in range(15, 80, 5)]
main = next(s for s in sweep if s["alert_rul"] == ALERT_RUL)
leads_b, missed_b, per_mode = [], 0, {m: dict(model=[], base=[]) for m in MODES[1:]}
for g in tgroups:
    T = g.failure_day.iloc[0]; b = first_run(threshold_mask(g), 1)
    lb = 0 if b is None else int(T - g.day.values[b]); leads_b.append(lb); missed_b += b is None
    a = first_run(g.rul_pred.values < ALERT_RUL, ALERT_DAYS)
    per_mode[g["mode"].iloc[0]]["model"].append(0 if a is None else int(T - g.day.values[a]))
    per_mode[g["mode"].iloc[0]]["base"].append(lb)
fa_base = sum(first_run(threshold_mask(g), 1) is not None for g in hgroups)

metrics.update(
    lead_days_model_median=main["lead_median"], lead_days_threshold_median=float(np.median(leads_b)),
    failures_missed_model=main["missed"], failures_missed_threshold=int(missed_b),
    warned_14d_pct_model=main["warned_14d_pct"],
    warned_14d_pct_threshold=float(100 * np.mean(np.array(leads_b) >= 14)),
    test_failures=len(tgroups),
    healthy_units_checked=len(hgroups),
    false_alarm_pct_model=main["false_alarm_pct"], false_alarm_pct_threshold=float(100 * fa_base / len(hgroups)),
    per_mode_median_lead={m: dict(model=float(np.median(v["model"])), threshold=float(np.median(v["base"]))) for m, v in per_mode.items()},
    train_units=int(len(set(df.unit[tr]))), cal_units=len(cal_u), test_units=len(test_u),
    train_rows=int(tr.sum()), test_rows=int(te_m.sum()),
    second_fault_units_pct=float(100 * df.groupby("unit").second.first().ne("").mean()),
    missing_readings_pct=float(100 * df[SENSORS].isna().mean().mean()),
)
labels = list(clf.classes_)
metrics["confusion_labels"] = labels
metrics["confusion"] = confusion_matrix(te.y_cls, te.cls_pred, labels=labels).tolist()
print(json.dumps({k: v for k, v in metrics.items() if k != "confusion"}, indent=1))
print("sweep:"); [print(s) for s in sweep]
print("intervals:", intervals)


# ---------- export ----------
def mlp_json(m):
    return dict(W=[w.round(6).tolist() for w in m.coefs_], b=[b.round(6).tolist() for b in m.intercepts_])


cm = json.load(open("models/cmapss_results.json")) if os.path.exists("models/cmapss_results.json") else []
export = dict(
    sensors=SENSORS, features=feature_names(), norm=norm,
    scaler=dict(mean=scaler.mean_.round(6).tolist(), scale=scaler.scale_.round(6).tolist()),
    rul=mlp_json(reg), rul_cap=RUL_CAP, mode=dict(mlp_json(clf), classes=labels),
    intervals=intervals, alert=dict(rul=ALERT_RUL, days=ALERT_DAYS), thresholds=THRESHOLDS,
    metrics=metrics, sweep=sweep,
    cmapss=[{k: v for k, v in r.items() if k != "sample"} | {"sample": r["sample"][:40]} for r in cm],
)
json.dump(export, open("models/genset_models.json", "w"), separators=(",", ":"))

# parity fixture: one test unit (with missing values) and Python predictions, for checking the JS port
u0 = sorted(test_u)[0]
fx = df[df.unit == u0][["day", "load", "ambient"] + SENSORS].copy()
fx["rul_py"] = pred[(df.unit == u0).values]
fx["probs_py"] = [json.dumps(p.round(5).tolist()) for p in clf.predict_proba(X[(df.unit == u0).values])]
fx.to_csv("data/parity_fixture.csv", index=False)
print("saved models/genset_models.json", os.path.getsize("models/genset_models.json"), "bytes;",
      f"{time.time() - t_start:.0f}s")
