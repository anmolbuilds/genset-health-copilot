"""
Physics-inspired simulator for diesel genset telemetry (one row = one day of operation).

Each unit runs healthy for a while, then a failure mode starts and grows along a power-law
degradation curve d(t) in [0, 1] until functional failure at d = 1.
The same formulas are ported to JavaScript in web/core.js (simulateDay / makeUnit), so the browser
demo produces data from the same distribution the models were trained on.

To keep it honest, the data is deliberately messy, like real field telemetry:
  * fault severity varies per unit (some failures give only a faint signal before they happen)
  * 10% of failures are sudden: they develop in 5-15 days, so no method can warn weeks ahead
  * ~15% of units develop a second, weaker fault at the same time
  * 2% of readings are missing at random, and some sensors go offline for 3-10 days
  * 0.5% of readings are gross spikes (electrical noise, loose connector)
  * some sensors get "stuck" and repeat one value for 5-15 days

Sensors (daily summary, J1939 SPN where one exists):
  coolant_temp  C    SPN 110   engine coolant temperature
  oil_pressure  kPa  SPN 100   engine oil pressure
  oil_temp      C    SPN 175   engine oil temperature
  exhaust_temp  C    SPN 173   exhaust gas temperature (mean of banks)
  exh_spread    C    -         max cylinder-to-cylinder exhaust temperature spread
  vibration     mm/s -         crankcase vibration velocity RMS
  crank_volt    V    SPN 168   battery voltage dip while cranking (24 V system)
  crank_time    s    -         time from crank to rated speed at start
  fuel_rate     L/h  SPN 183   fuel rate at the day's average load
"""
import numpy as np
import pandas as pd

SENSORS = ["coolant_temp", "oil_pressure", "oil_temp", "exhaust_temp", "exh_spread",
           "vibration", "crank_volt", "crank_time", "fuel_rate"]
NOISE = dict(coolant_temp=1.2, oil_pressure=8.0, oil_temp=1.2, exhaust_temp=8.0, exh_spread=3.0,
             vibration=0.25, crank_volt=0.25, crank_time=0.2, fuel_rate=1.5)
MODES = ["healthy", "cooling", "lubrication", "fuel_injection", "starting_system", "bearing_wear"]
P_MISSING, P_SPIKE, P_STUCK, P_OUTAGE, P_SECOND, P_SUDDEN = 0.02, 0.005, 0.25, 0.25, 0.15, 0.10


def healthy_mean(load, amb):
    """Expected sensor values for a healthy engine at a given load fraction and ambient temp."""
    return dict(
        coolant_temp=78 + 14 * load + 0.35 * (amb - 30),
        oil_pressure=430 - 50 * load,
        oil_temp=88 + 15 * load + 0.3 * (amb - 30),
        exhaust_temp=300 + 260 * load + 1.0 * (amb - 30),
        exh_spread=18 + 0 * load,
        vibration=4.0 + 1.5 * load,
        crank_volt=20.5 - 0.02 * (amb - 30),
        crank_time=2.2 + 0 * load,
        fuel_rate=12 + 95 * load,
    )


def fault_effect(mode, d, e, mult):
    """Add the shift caused by degradation level d (already scaled by severity) into e; return fuel multiplier."""
    if mode == "cooling":
        e["coolant_temp"] += 22 * d; e["oil_temp"] += 8 * d; e["exhaust_temp"] += 10 * d
    elif mode == "lubrication":
        e["oil_pressure"] -= 170 * d; e["oil_temp"] += 6 * d; e["vibration"] += 1.0 * d
    elif mode == "fuel_injection":
        e["exh_spread"] += 45 * d; e["exhaust_temp"] += 40 * d; e["vibration"] += 0.4 * d
        mult *= 1 + 0.12 * d
    elif mode == "starting_system":
        e["crank_volt"] -= 4.0 * d; e["crank_time"] += 6.0 * d
    elif mode == "bearing_wear":
        e["vibration"] += 6.0 * d; e["oil_temp"] += 5 * d; e["oil_pressure"] -= 25 * d
    return mult


def degradation(f, t):
    if f is None or t < f["onset"]:
        return 0.0
    return min(1.0, ((t - f["onset"]) / f["span"]) ** f["p"])


def make_unit(rng, mode=None, horizon=None):
    """Draw one unit's hidden properties. mode='healthy' gives a unit that never degrades."""
    if mode is None:
        mode = rng.choice(MODES[1:])
    u = dict(offset={s: rng.normal(0, 0.3 * NOISE[s]) for s in SENSORS}, season=rng.uniform(0, 2 * np.pi),
             fault=None, second=None, stuck=[], outage=[])
    if mode != "healthy":
        sudden = rng.random() < P_SUDDEN       # some failures give almost no warning
        t0, span = int(rng.integers(30, 250)), int(rng.integers(5, 16) if sudden else rng.integers(40, 111))
        u["fault"] = dict(mode=mode, onset=t0, span=span, p=float(rng.uniform(1.5, 2.5)), sev=float(rng.uniform(0.35, 1.0)))
        horizon = t0 + span
        if rng.random() < P_SECOND:
            other = rng.choice([m for m in MODES[1:] if m != mode])
            u["second"] = dict(mode=other, onset=int(rng.integers(t0 - 30, t0 + 30)), span=int(rng.integers(80, 200)),
                               p=float(rng.uniform(1.5, 2.5)), sev=float(rng.uniform(0.25, 0.5)))
    u["horizon"] = horizon
    if rng.random() < P_STUCK:
        u["stuck"].append(dict(s=str(rng.choice(SENSORS)), start=int(rng.integers(0, horizon)), len=int(rng.integers(5, 16))))
    if rng.random() < P_OUTAGE:
        u["outage"].append(dict(s=str(rng.choice(SENSORS)), start=int(rng.integers(0, horizon)), len=int(rng.integers(3, 11))))
    return u


def simulate_day(rng, u, t, prev):
    amb = 31 + 6 * np.sin(2 * np.pi * t / 365 + u["season"]) + rng.normal(0, 1.5)
    load = float(np.clip(rng.normal(0.62, 0.12), 0.3, 0.95))
    mu = healthy_mean(load, amb)
    e = {s: 0.0 for s in SENSORS}; mult = 1.0
    for f in (u["fault"], u["second"]):
        if f is not None:
            mult = fault_effect(f["mode"], degradation(f, t) * f["sev"], e, mult)
    row = dict(day=t, load=load, ambient=amb, degradation=degradation(u["fault"], t))
    for s in SENSORS:
        if s == "fuel_rate":
            v = (mu[s] + u["offset"][s]) * mult + rng.normal(0, NOISE[s])
        else:
            v = mu[s] + u["offset"][s] + e[s] + rng.normal(0, NOISE[s])
        if s == "exh_spread":
            v = abs(v)
        if rng.random() < P_SPIKE:
            v += rng.choice([-8, 8]) * NOISE[s]
        for ep in u["stuck"]:
            if ep["s"] == s and ep["start"] < t < ep["start"] + ep["len"] and prev is not None and prev.get("_" + s) is not None:
                v = prev["_" + s]
        row["_" + s] = v                     # last true value (for stuck sensors)
        if rng.random() < P_MISSING or any(ep["s"] == s and ep["start"] <= t < ep["start"] + ep["len"] for ep in u["outage"]):
            v = np.nan
        row[s] = v
    return row


def simulate_unit(rng, unit_id, mode=None, days=None):
    u = make_unit(rng, mode, horizon=days)
    rows, prev = [], None
    T = u["horizon"]
    for t in range(T + (0 if mode == "healthy" else 1)):
        r = simulate_day(rng, u, t, prev); prev = r
        r.update(unit=unit_id, mode=u["fault"]["mode"] if u["fault"] else "healthy",
                 second=u["second"]["mode"] if u["second"] else "", failure_day=T, rul=T - t)
        rows.append(r)
    return rows


def simulate_fleet(n_units, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        rows += simulate_unit(rng, u)
    df = pd.DataFrame(rows)
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])


def simulate_healthy(n_units, days=365, seed=99):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_units):
        rows += simulate_unit(rng, 20_000 + u, mode="healthy", days=days)
    df = pd.DataFrame(rows)
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])
