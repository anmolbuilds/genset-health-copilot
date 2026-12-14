// Checks that the JavaScript inference (web/core.js) reproduces scikit-learn's predictions exactly,
// including days with missing sensor readings.   Run: node tests/parity.js
const path = require("path"), fs = require("fs");
const G = require(path.join(__dirname, "../web/core.js"));
G.setModel(JSON.parse(fs.readFileSync(path.join(__dirname, "../models/genset_models.json"))));
const lines = fs.readFileSync(path.join(__dirname, "../data/parity_fixture.csv"), "utf8").trim().split("\n");
const head = lines[0].split(",");
const num = s => s === "" ? NaN : Number(s);
const rows = lines.slice(1).map(l => {
  const m = l.match(/^(.*?),("?\[.*\]"?)$/), parts = m[1].split(","), r = {};
  head.slice(0, -1).forEach((h, i) => r[h] = num(parts[i]));
  r.probs = JSON.parse(m[2].replace(/^"|"$/g, "").replace(/""/g, '"'));
  return r;
});
let mr = 0, mp = 0, nan = 0;
rows.forEach((r, i) => {
  G.SENSORS.forEach(s => nan += Number.isNaN(r[s]));
  const o = G.predict(rows, i);
  mr = Math.max(mr, Math.abs(o.rul - r.rul_py));
  o.probs.forEach((p, k) => mp = Math.max(mp, Math.abs(p - r.probs[k])));
});
console.log(`rows ${rows.length} (missing readings: ${nan})  max RUL diff ${mr.toFixed(5)}  max prob diff ${mp.toFixed(5)}`);
if (mr > 0.01 || mp > 0.001) { console.error("PARITY FAILED"); process.exit(1); }
console.log("PARITY OK");
