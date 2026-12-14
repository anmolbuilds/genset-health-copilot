"""
Real-data validation on NASA C-MAPSS (turbofan engines run to failure).

Same recipe as the genset model, so the result says something about the method:
  1. Normalise each sensor by OPERATING CONDITION (the C-MAPSS equivalent of our load/ambient
     normalisation): engines run at 1 or 6 flight regimes; each sensor is standardised within its regime.
  2. Features per sensor: short rolling mean (level) + least-squares slope (trend), plus cycles run.
  3. MLP regressor, RUL capped at 125 cycles (standard piecewise-linear target in the literature).
  4. Split-conformal prediction intervals calibrated on held-out TRAINING engines, coverage checked on test.

Evaluation follows the standard protocol: predict RUL at the last observed cycle of each test engine,
compare to NASA's ground-truth RUL file; report RMSE and the asymmetric NASA scoring function.

Run:  python src/get_cmapss.py && python src/cmapss.py
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
CAP, LVL, SLP = 125, 5, 15
ALPHA = 0.2                      # 80% prediction intervals


def load(split, sub):
    return pd.read_csv(f"data/cmapss/{split}_{sub}.txt", sep=r"\s+", header=None, names=COLS)


def regimes(df):
    # flight regimes are discrete; rounding the settings recovers them exactly
    r = lambda c, d: (df[c].round(d) + 0.0).map(lambda v: f"{v:.{d}f}")   # +0.0 folds -0 into 0
    return r("op1", 0) + "_" + r("op2", 2) + "_" + r("op3", 0)


def featurise(df, stats, sensors):
    df = df.copy(); df["reg"] = regimes(df)
    for s in sensors:
        mu = df.reg.map(stats[s]["mean"]); sd = df.reg.map(stats[s]["std"])
        df[s] = (df[s] - mu) / sd.replace(0, 1)
    g = df.groupby("unit")
    F = {"cycle": df.cycle.astype(float)}
    x = df.cycle.astype(float)
    for s in sensors:
        F[f"{s}_lvl"] = g[s].rolling(LVL, min_periods=1).mean().reset_index(level=0, drop=True)
        n = g["cycle"].rolling(SLP, min_periods=1).count().reset_index(level=0, drop=True)
        sx = g["cycle"].rolling(SLP, min_periods=1).sum().reset_index(level=0, drop=True)
        sxx = (df.assign(xx=x ** 2).groupby("unit")["xx"].rolling(SLP, min_periods=1).sum().reset_index(level=0, drop=True))
        sy = g[s].rolling(SLP, min_periods=1).sum().reset_index(level=0, drop=True)
        sxy = (df.assign(xy=x * df[s]).groupby("unit")["xy"].rolling(SLP, min_periods=1).sum().reset_index(level=0, drop=True))
        den = n * sxx - sx ** 2
        F[f"{s}_slope"] = np.where(den > 0, (n * sxy - sx * sy) / den.replace(0, np.nan), 0.0)
    return pd.DataFrame(F).fillna(0.0)


def nasa_score(err):     # err = pred - true; late predictions (positive) are penalised harder
    return float(np.sum(np.where(err < 0, np.exp(-err / 13) - 1, np.exp(err / 10) - 1)))


def run(sub, seed=0):
    tr, te = load("train", sub), load("test", sub)
    truth = pd.read_csv(f"data/cmapss/RUL_{sub}.txt", header=None)[0].values
    tr["rul"] = tr.groupby("unit").cycle.transform("max") - tr.cycle
    tr["reg"] = regimes(tr)
    # keep sensors that actually vary within a regime
    sensors = [s for s in COLS[5:] if tr.groupby("reg")[s].std().mean() > 1e-4]
    stats = {s: dict(mean=tr.groupby("reg")[s].mean().to_dict(), std=tr.groupby("reg")[s].std().to_dict()) for s in sensors}
    Ftr, Fte = featurise(tr, stats, sensors), featurise(te, stats, sensors)
    y = np.minimum(tr.rul.values, CAP).astype(float)

    # hold out 20% of training ENGINES for conformal calibration
    rng = np.random.default_rng(seed); units = tr.unit.unique()
    cal_u = set(rng.choice(units, size=max(5, len(units) // 5), replace=False))
    is_cal = tr.unit.isin(cal_u).values
    sc = StandardScaler().fit(Ftr[~is_cal])
    preds = []
    for k in range(3):          # small ensemble of 3 seeds for stability
        m = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=256, learning_rate_init=1e-3,
                         max_iter=200, early_stopping=True, n_iter_no_change=10, random_state=seed + k)
        m.fit(sc.transform(Ftr[~is_cal]), y[~is_cal]); preds.append(m)
    P = lambda X: np.clip(np.mean([m.predict(sc.transform(X)) for m in preds], axis=0), 0, CAP)

    # conformal: residual quantiles in bins of predicted RUL (Mondrian split-conformal)
    pc = P(Ftr[is_cal]); rc = y[is_cal] - pc
    edges = [0, 25, 50, 75, 100, CAP + 1]
    q = []
    for a, b in zip(edges[:-1], edges[1:]):
        r = rc[(pc >= a) & (pc < b)]
        lo, hi = (np.quantile(r, ALPHA / 2), np.quantile(r, 1 - ALPHA / 2)) if len(r) > 20 else (-20.0, 20.0)
        q.append((float(lo), float(hi)))

    last = te.groupby("unit").tail(1).index
    p = P(Fte.loc[last]); t = np.minimum(truth, CAP)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, len(q) - 1)
    lo = np.clip(p + np.array([q[i][0] for i in b]), 0, None); hi = p + np.array([q[i][1] for i in b])
    cover = float(np.mean((t >= lo) & (t <= hi)))
    err = p - t
    return dict(subset=sub, engines_train=int(len(units)), engines_test=int(len(truth)),
                regimes=int(tr.reg.nunique()), sensors_used=len(sensors),
                rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))), nasa_score=nasa_score(err),
                interval_coverage=cover, interval_width_median=float(np.median(hi - lo)),
                sample=[dict(engine=int(i + 1), true=int(t[i]), pred=round(float(p[i]), 1), lo=round(float(lo[i]), 1), hi=round(float(hi[i]), 1)) for i in range(len(t))])


if __name__ == "__main__":
    out = [run(s) for s in ["FD001", "FD002", "FD003", "FD004"]]
    for r in out:
        print(f"{r['subset']}: regimes={r['regimes']} RMSE={r['rmse']:.2f} MAE={r['mae']:.2f} score={r['nasa_score']:.0f} "
              f"80%-interval coverage={r['interval_coverage']:.2f} median width={r['interval_width_median']:.0f}")
    os.makedirs("models", exist_ok=True)
    json.dump(out, open("models/cmapss_results.json", "w"))
