// Genset Health Copilot — core logic: simulator, features, MLP inference, intervals, explanations,
// data-quality checks and retrieval. Mirrors src/simulate.py and src/features.py exactly.
// Works in the browser and in Node (for tests: node tests/parity.js).
const GHC = (() => {
  const SENSORS = ["coolant_temp","oil_pressure","oil_temp","exhaust_temp","exh_spread","vibration","crank_volt","crank_time","fuel_rate"];
  const NOISE = {coolant_temp:1.2,oil_pressure:8,oil_temp:1.2,exhaust_temp:8,exh_spread:3,vibration:0.25,crank_volt:0.25,crank_time:0.2,fuel_rate:1.5};
  const P_MISSING = 0.02, P_SPIKE = 0.005;
  const MEAN_WIN = 7, SLOPE_WIN = 14;
  const ok = v => v !== null && v !== undefined && !Number.isNaN(v);

  // ---------- random numbers: mulberry32 uniform + Box-Muller normal ----------
  function rng(seed) {
    let a = seed >>> 0, spare = null;
    const u = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const n = (m = 0, s = 1) => { if (spare !== null) { const v = spare; spare = null; return m + s * v; } let x, y, r; do { x = u() * 2 - 1; y = u() * 2 - 1; r = x * x + y * y; } while (!r || r >= 1); const f = Math.sqrt(-2 * Math.log(r) / r); spare = y * f; return m + s * x * f; };
    return { u, n };
  }

  // ---------- simulator (same physics as src/simulate.py) ----------
  function healthyMean(load, amb) {
    return {
      coolant_temp: 78 + 14 * load + 0.35 * (amb - 30), oil_pressure: 430 - 50 * load,
      oil_temp: 88 + 15 * load + 0.3 * (amb - 30), exhaust_temp: 300 + 260 * load + (amb - 30),
      exh_spread: 18, vibration: 4 + 1.5 * load, crank_volt: 20.5 - 0.02 * (amb - 30),
      crank_time: 2.2, fuel_rate: 12 + 95 * load };
  }
  function faultEffect(mode, d, e, mult) {
    if (mode === "cooling") { e.coolant_temp += 22 * d; e.oil_temp += 8 * d; e.exhaust_temp += 10 * d; }
    else if (mode === "lubrication") { e.oil_pressure -= 170 * d; e.oil_temp += 6 * d; e.vibration += d; }
    else if (mode === "fuel_injection") { e.exh_spread += 45 * d; e.exhaust_temp += 40 * d; e.vibration += 0.4 * d; mult *= 1 + 0.12 * d; }
    else if (mode === "starting_system") { e.crank_volt -= 4 * d; e.crank_time += 6 * d; }
    else if (mode === "bearing_wear") { e.vibration += 6 * d; e.oil_temp += 5 * d; e.oil_pressure -= 25 * d; }
    return mult;
  }
  const degradation = (f, t) => (!f || t < f.onset) ? 0 : Math.min(1, Math.pow((t - f.onset) / f.span, f.p));

  // unit: {r, offset, season, fault, second, stuck:[{s,start,len}], outage:[...], last:{}}
  function makeUnit(seed, fault, opts = {}) {
    const r = rng(seed), offset = {};
    for (const s of SENSORS) offset[s] = r.n(0, 0.3 * NOISE[s]);
    const u = { r, offset, season: r.u() * 2 * Math.PI, fault: fault ? { sev: 1, ...fault } : null, second: opts.second || null, stuck: opts.stuck || [], outage: opts.outage || [], last: {} };
    return u;
  }
  function simulateDay(u, t) {
    const R = u.r;
    const amb = 31 + 6 * Math.sin(2 * Math.PI * t / 365 + u.season) + R.n(0, 1.5);
    const load = Math.min(0.95, Math.max(0.3, R.n(0.62, 0.12)));
    const mu = healthyMean(load, amb), e = Object.fromEntries(SENSORS.map(s => [s, 0]));
    let mult = 1;
    for (const f of [u.fault, u.second]) if (f) mult = faultEffect(f.mode, degradation(f, t) * (f.sev ?? 1), e, mult);
    const row = { day: t, load, ambient: amb, d: degradation(u.fault, t) };
    for (const s of SENSORS) {
      let v = s === "fuel_rate" ? (mu[s] + u.offset[s]) * mult + R.n(0, NOISE[s]) : mu[s] + u.offset[s] + e[s] + R.n(0, NOISE[s]);
      if (s === "exh_spread") v = Math.abs(v);
      if (R.u() < P_SPIKE) v += (R.u() < 0.5 ? -8 : 8) * NOISE[s];
      if (u.stuck.some(ep => ep.s === s && ep.start < t && t < ep.start + ep.len) && ok(u.last[s])) v = u.last[s];
      u.last[s] = v;
      if (R.u() < P_MISSING || u.outage.some(ep => ep.s === s && ep.start <= t && t < ep.start + ep.len)) v = NaN;
      row[s] = v;
    }
    return row;
  }

  // ---------- model ----------
  let M = null;
  const setModel = m => { M = m; };
  const expected = (s, row) => { const c = M.norm[s].coef; return c[0] + c[1] * row.load + c[2] * row.ambient; };
  const z = (s, row) => ok(row[s]) ? (row[s] - expected(s, row)) / M.norm[s].std : NaN;
  const median = a => { if (!a.length) return NaN; const b = a.slice().sort((x, y) => x - y), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };

  // 18 features from the history up to and including index i: 7-day median level + 14-day slope per sensor
  function features(hist, i) {
    const f = [], lo7 = Math.max(0, i - MEAN_WIN + 1), lo14 = Math.max(0, i - SLOPE_WIN + 1);
    for (const s of SENSORS) { const a = []; for (let k = lo7; k <= i; k++) { const v = z(s, hist[k]); if (ok(v)) a.push(v); } const m = median(a); f.push(ok(m) ? m : 0); }
    for (const s of SENSORS) {
      let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
      for (let k = lo14; k <= i; k++) { const v = z(s, hist[k]); if (!ok(v)) continue; const x = hist[k].day; n++; sx += x; sy += v; sxx += x * x; sxy += x * v; }
      const den = n * sxx - sx * sx; f.push(den > 1e-9 ? (n * sxy - sx * sy) / den : 0);
    }
    return f;
  }

  function mlp(net, x, softmax) {
    let h = x;
    for (let L = 0; L < net.W.length; L++) {
      const W = net.W[L], b = net.b[L], out = b.slice();
      for (let i = 0; i < h.length; i++) { const hi = h[i]; if (!hi) continue; const Wi = W[i]; for (let j = 0; j < out.length; j++) out[j] += hi * Wi[j]; }
      h = L < net.W.length - 1 ? out.map(v => v > 0 ? v : 0) : out;
    }
    if (!softmax) return h;
    const mx = Math.max(...h), ex = h.map(v => Math.exp(v - mx)), sm = ex.reduce((a, b) => a + b, 0);
    return ex.map(v => v / sm);
  }
  const scale = f => f.map((v, k) => (v - M.scaler.mean[k]) / M.scaler.scale[k]);
  const rulOf = f => Math.min(M.rul_cap, Math.max(0, mlp(M.rul, scale(f))[0]));
  const probsOf = f => mlp(M.mode, scale(f), true);
  function predict(hist, i) { const f = features(hist, i); return { f, rul: rulOf(f), probs: probsOf(f) }; }

  // split-conformal 80% interval: residual quantiles for the band the prediction falls in
  function interval(rul) {
    const b = M.intervals.find(x => rul >= x.lo_edge && rul < x.hi_edge) || M.intervals.at(-1);
    return [Math.max(0, rul + b.lo), Math.min(M.rul_cap, rul + b.hi)];
  }

  // occlusion explanation: how many days of life each sensor's deviation is costing
  function explain(f, rul) {
    return SENSORS.map((s, k) => {
      const g = f.slice(); g[k] = 0; g[k + SENSORS.length] = 0;
      return { s, days: rulOf(g) - rul, lvl: f[k], slope: f[k + SENSORS.length] };
    }).sort((a, b) => b.days - a.days);
  }

  // data quality over the last `win` days: missing readings, stuck sensors, spikes
  function dataQuality(hist, win = 14) {
    const h = hist.slice(-win), out = [];
    for (const s of SENSORS) {
      const vals = h.map(r => r[s]), miss = vals.filter(v => !ok(v)).length;
      let run = 1, maxRun = 1; for (let k = 1; k < vals.length; k++) { if (ok(vals[k]) && vals[k] === vals[k - 1]) { run++; maxRun = Math.max(maxRun, run); } else run = 1; }
      const zs = h.map(r => z(s, r)).filter(ok), med = median(zs);
      const spikes = h.filter(r => ok(z(s, r)) && Math.abs(z(s, r) - med) > 6).length;   // far from this sensor's own recent level
      if (miss >= 3) out.push({ s, kind: "missing", n: miss });
      if (maxRun >= 4) out.push({ s, kind: "stuck", n: maxRun });
      if (spikes) out.push({ s, kind: "spike", n: spikes });
    }
    return out;
  }

  // ---------- tiny TF-IDF retriever for the copilot's knowledge base ----------
  const tok = s => s.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").split(/\s+/).filter(w => w.length > 2);
  function buildIndex(docs) {
    const df = {}, vecs = docs.map(d => { const tf = {}; for (const w of tok(d.title + " " + d.tags + " " + d.text)) tf[w] = (tf[w] || 0) + 1; for (const w in tf) df[w] = (df[w] || 0) + 1; return tf; });
    const N = docs.length, idf = w => Math.log(1 + N / (df[w] || 0.5));
    const norm = vecs.map(tf => { let s = 0; for (const w in tf) s += (tf[w] * idf(w)) ** 2; return Math.sqrt(s) || 1; });
    return q => { const qt = {}; for (const w of tok(q)) qt[w] = (qt[w] || 0) + 1;
      return docs.map((d, i) => { let s = 0; for (const w in qt) if (vecs[i][w]) s += qt[w] * vecs[i][w] * idf(w) ** 2; return { d, score: s / norm[i] }; })
        .sort((a, b) => b.score - a.score); };
  }

  return { SENSORS, NOISE, ok, rng, healthyMean, simulateDay, makeUnit, setModel, expected, z, median, features, predict, rulOf, probsOf, interval, explain, dataQuality, buildIndex };
})();
if (typeof module !== "undefined") module.exports = GHC;
