"""
Feature engineering shared by training (here) and inference (ported 1:1 to JS in web/core.js).

1. Physics-informed normalisation: for every sensor, a linear model of the HEALTHY value from
   load and ambient temperature.  z = (reading - expected) / healthy_std.
   This removes "it is hot because the load is high" and leaves "it is hot because something is wrong".
2. Per sensor: 7-day rolling MEDIAN of z (level; the median ignores one-off spikes) and the 14-day
   least-squares slope of z (trend).  Missing readings are simply skipped.
   -> 9 sensors x 2 = 18 features.
"""
import numpy as np
import pandas as pd
from simulate import SENSORS

MEAN_WIN, SLOPE_WIN = 7, 14


def fit_normaliser(df):
    healthy = df[df.degradation == 0]
    norm = {}
    for s in SENSORS:
        h = healthy[healthy[s].notna()]
        X = np.c_[np.ones(len(h)), h.load, h.ambient]
        coef, *_ = np.linalg.lstsq(X, h[s].values, rcond=None)
        resid = h[s].values - X @ coef
        # robust spread (MAD) so spikes don't inflate the "normal" band
        std = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        norm[s] = dict(coef=coef.tolist(), std=float(std))
    return norm


def zscores(df, norm):
    out = pd.DataFrame(index=df.index)
    for s in SENSORS:
        c = norm[s]["coef"]
        out[s] = (df[s] - (c[0] + c[1] * df.load + c[2] * df.ambient)) / norm[s]["std"]
    return out


def feature_names():
    return [f"{s}_lvl" for s in SENSORS] + [f"{s}_slope" for s in SENSORS]


def _roll(z, col, win, fn):
    r = z.groupby("unit")[col].rolling(win, min_periods=1)
    return getattr(r, fn)().reset_index(level=0, drop=True)


def make_features(df, norm):
    z = zscores(df, norm)
    z["unit"] = df.unit.values
    feats = {}
    for s in SENSORS:
        feats[f"{s}_lvl"] = _roll(z, s, MEAN_WIN, "median")
    x = df.day.values.astype(float)
    for s in SENSORS:
        valid = z[s].notna()
        z["_x"] = np.where(valid, x, np.nan); z["_xx"] = z["_x"] ** 2; z["_xy"] = z["_x"] * z[s]
        n = _roll(z, s, SLOPE_WIN, "count")
        sx, sxx = _roll(z, "_x", SLOPE_WIN, "sum"), _roll(z, "_xx", SLOPE_WIN, "sum")
        sy, sxy = _roll(z, s, SLOPE_WIN, "sum"), _roll(z, "_xy", SLOPE_WIN, "sum")
        den = n * sxx - sx ** 2
        feats[f"{s}_slope"] = np.where(den > 1e-9, (n * sxy - sx * sy) / den.where(den > 1e-9, 1.0), 0.0)
    F = pd.DataFrame(feats, index=df.index)[feature_names()]
    return F.fillna(0.0), z[SENSORS]
