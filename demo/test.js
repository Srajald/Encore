// Checks the arithmetic the page does on a replay. Run with: node demo/test.js
const assert = require("node:assert");
const { rankOf, gain, running, clock, percent, roundUp } = require("./app.js");

assert.strictEqual(rankOf([7, 8, 9], 9), 2);
assert.strictEqual(rankOf([7, 8, 9], 1), -1);
assert.strictEqual(gain(0), 1);
assert.strictEqual(gain(1), 1 / Math.log2(3));
assert.strictEqual(gain(-1), 0);

// Three plays: found at the top, missed, found third.
const plays = [
  { track: 5, retrieval: [5, 6, 7], ranked: [6, 5, 7] },
  { track: 9, retrieval: [5, 6, 7], ranked: [9, 5, 7] },
  { track: 7, retrieval: [5, 6, 7], ranked: [6, 5, 8] },
];
const retrieval = running(plays, "retrieval");
assert.deepStrictEqual(retrieval.map((s) => s.hit), [1, 0.5, 2 / 3]);
assert.strictEqual(retrieval[2].ndcg, (1 + 0 + 0.5) / 3);
const ranked = running(plays, "ranked");
assert.deepStrictEqual(ranked.map((s) => s.hit), [1, 1, 2 / 3]);
assert.strictEqual(ranked[1].ndcg, (1 / Math.log2(3) + 1) / 2);

assert.strictEqual(clock(0), "00:00");
assert.strictEqual(clock(9 * 3600 + 14 * 60 + 59), "09:14");
assert.strictEqual(percent(0.416), "42%");
assert.deepStrictEqual([0.57, 372, 1, 0, 0.0021, 95].map(roundUp), [0.6, 400, 1, 1, 0.003, 100]);
console.log("demo arithmetic: ok");
