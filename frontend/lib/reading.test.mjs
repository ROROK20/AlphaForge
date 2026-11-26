// Unit tests for lib/reading.ts (run: `npm test`), transpiled and evaluated in
// place with the project's own `typescript`, like lib/modes.test.mjs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const ts = require("typescript");
const source = readFileSync(new URL("./reading.ts", import.meta.url), "utf8");
const js = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 },
}).outputText;
const { signedPct, benchmarkReturn, finishAgainstHold, maxDrawdownFromCurve } = await import(
  `data:text/javascript;base64,${Buffer.from(js).toString("base64")}`
);

const MINUS = "−";
// Table 1's "vs Buy-Hold" and Fig. 1's "Gap at end", as app/page.tsx formats them.
const fmtPts = (n) => `${n > 0 ? "+" : ""}${(n * 100).toFixed(2)} pts`;
const point = (equity, benchmark) => ({ date: "2024-01-01", equity, benchmark, drawdown: 0 });

test("a headline return is signed, rounded to two places, with a true minus sign", () => {
  assert.equal(signedPct(0.066732), "+6.67%");
  assert.equal(signedPct(0.9609722), "+96.10%");
  assert.equal(signedPct(-0.051064), `${MINUS}5.11%`);
  assert.equal(signedPct(-1), `${MINUS}100.00%`);
});

test("a return that rounds to zero carries no sign", () => {
  for (const r of [0, 0.00004, -0.00004]) assert.equal(signedPct(r), "0.00%", String(r));
});

test("buy and hold's return is its last value over the starting capital", () => {
  assert.equal(benchmarkReturn(point(0, 196097.22), 100000).toFixed(6), "0.960972");
});

test("the finish follows the sign of the gap", () => {
  assert.equal(finishAgainstHold(point(106673.21, 196097.22), 100000), "behind");
  assert.equal(finishAgainstHold(point(150000, 120000), 100000), "ahead");
  assert.equal(finishAgainstHold(point(120000, 120000), 100000), "level");
});

test("the finish never disagrees with the Gap at end figure (2,001 gaps around zero)", () => {
  for (let i = -1000; i <= 1000; i++) {
    const gap = i / 1e6; // -0.1 to +0.1 percentage points, in steps of 0.0001
    const last = point(100000 + gap * 100000, 100000);
    const shown = fmtPts((last.equity - last.benchmark) / 100000);
    const finish = finishAgainstHold(last, 100000);
    const zero = /^[+-]?0\.00 pts$/.test(shown); // Table 1 prints a tiny gap as +0.00 or -0.00
    const want = zero ? "level" : shown.startsWith("+") ? "ahead" : "behind";
    assert.equal(finish, want, `gap ${gap} shown as ${shown}`);
  }
});

test("the largest fall is read from the equity column", () => {
  const curve = [100, 120, 90, 110, 80, 130].map((equity, i) => ({
    date: `2024-01-0${i + 1}`,
    equity,
    benchmark: 100,
    drawdown: 0,
  }));
  const mark = maxDrawdownFromCurve(curve);
  assert.equal(mark.peak.equity, 120);
  assert.equal(mark.trough.equity, 80);
  assert.equal(mark.depth.toFixed(4), "-0.3333");
  assert.equal(maxDrawdownFromCurve([]), null);
});
