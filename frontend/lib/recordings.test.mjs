// What the page says about its recordings, checked against the recordings
// themselves (run: `npm test`). Every sentence on the hosted demo is a claim about
// public/engine-snapshot/, so each is tested at its edges: every strategy, the
// settings the "Back to the recorded settings" button restores, and the answer
// each recording produces.
import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const ts = require("typescript");
const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
const js = ts.transpileModule(read("./reading.ts"), {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 },
}).outputText;
const { signedPct, benchmarkReturn, finishAgainstHold } = await import(
  `data:text/javascript;base64,${Buffer.from(js).toString("base64")}`
);

const page = read("../app/page.tsx");
const SNAPSHOTS = new URL("../public/engine-snapshot/", import.meta.url);
const snapshots = readdirSync(SNAPSHOTS)
  .filter((f) => f.endsWith(".json"))
  .map((f) => ({ file: f, ...JSON.parse(readFileSync(new URL(f, SNAPSHOTS), "utf8")) }));

// The page's RECORDED settings, read from its source: the form's defaults and what
// the button restores. A rename fails here loudly rather than drifting quietly.
const block = page.match(/const RECORDED = \{([\s\S]*?)\};/)?.[1];
const field = (name) => block?.match(new RegExp(`${name}: ([^,\\n]+)`))?.[1].trim();
const RECORDED = block && {
  symbol: JSON.parse(field("symbol")),
  startDate: JSON.parse(field("startDate")),
  endDate: JSON.parse(field("endDate")),
  initialCapital: Number(field("capital").replaceAll("_", "")),
  commission: Number(field("commission")) / 100,
  fill: JSON.parse(field("fill").replace(/ as Fill$/, "")),
};
const strategyIds = [...(page.match(/const STRATEGIES[\s\S]*?\];/)?.[0] ?? "").matchAll(/\{ id: "(\w+)"/g)].map(
  (m) => m[1],
);
const fmtPct = (n) => `${(n * 100).toFixed(2)}%`; // Table 1, app/page.tsx
const fmtPts = (n) => `${n > 0 ? "+" : ""}${(n * 100).toFixed(2)} pts`; // Table 1 and Fig. 1

test("the page's source still declares its recorded settings and strategies", () => {
  assert.ok(RECORDED, "const RECORDED not found in app/page.tsx");
  assert.ok(strategyIds.length >= 4, `strategies found: ${strategyIds.join(", ")}`);
});

test("the form opens on the recorded settings (its useState literals equal RECORDED)", () => {
  const opens = (pattern) => page.match(pattern)?.[1];
  assert.equal(opens(/\[symbol, setSymbol\] = useState\("([^"]+)"\)/), RECORDED.symbol);
  assert.equal(opens(/\[startDate, setStartDate\] = useState\("([^"]+)"\)/), RECORDED.startDate);
  assert.equal(opens(/\[endDate, setEndDate\] = useState\("([^"]+)"\)/), RECORDED.endDate);
  assert.equal(Number(opens(/\[capital, setCapital\] = useState\(([\d_]+)\)/)?.replaceAll("_", "")), RECORDED.initialCapital);
  assert.equal(Number(opens(/\[commission, setCommission\] = useState\(([\d.]+)\)/)) / 100, RECORDED.commission);
  assert.equal(opens(/\[fill, setFill\] = useState<Fill>\("([^"]+)"\)/), RECORDED.fill);
});

test('"one per strategy": every strategy in the form has a recording', () => {
  for (const id of strategyIds) assert.ok(existsSync(new URL(`${id}.json`, SNAPSHOTS)), `${id}.json`);
  assert.equal(snapshots.length, strategyIds.length);
});

test('"Back to the recorded settings" restores exactly what every recording was made with', () => {
  for (const s of snapshots) {
    const r = s.request;
    assert.equal(s.kind, "alphaforge-engine-snapshot", s.file);
    assert.equal(r.symbol, RECORDED.symbol, s.file);
    assert.equal(r.startDate, RECORDED.startDate, s.file);
    assert.equal(r.endDate, RECORDED.endDate, s.file);
    assert.equal(r.initialCapital, RECORDED.initialCapital, s.file);
    assert.ok(Math.abs(r.commission - RECORDED.commission) < 1e-12, s.file);
    assert.equal(r.fill ?? "close", RECORDED.fill, s.file);
  }
});

test("each recording's headline figures are Table 1's, signed", () => {
  for (const s of snapshots) {
    const { metrics, equity } = s.response;
    const last = equity[equity.length - 1];
    const held = benchmarkReturn(last, s.request.initialCapital);
    assert.equal(signedPct(metrics.totalReturn).replace(/^[+−]/, ""), fmtPct(Math.abs(metrics.totalReturn)), s.file);
    assert.equal(signedPct(held).replace(/^[+−]/, ""), fmtPct(Math.abs(held)), s.file);
  }
});

test("each recording's answer agrees with its Gap at end (all four recordings trail buy and hold)", () => {
  for (const s of snapshots) {
    const last = s.response.equity[s.response.equity.length - 1];
    const gap = fmtPts((last.equity - last.benchmark) / s.request.initialCapital);
    assert.match(gap, /^-\d/, `${s.file}: ${gap}`);
    assert.equal(finishAgainstHold(last, s.request.initialCapital), "behind", s.file);
  }
});

test("the recordings are synthetic prices: the page's disclosure stays true", () => {
  for (const s of snapshots) assert.equal(s.response.dataSource, "synthetic", s.file);
});
