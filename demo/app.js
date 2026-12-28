/* Encore replay viewer. Plain JavaScript, no dependencies; every figure comes from data.js. */
(function () {
  "use strict";

  // ---------- Arithmetic, shared with test.js ----------

  /** Position of the track in the list, counting from 0, or -1 if it is not there. */
  function rankOf(list, track) {
    for (var i = 0; i < list.length; i++) {
      if (list[i] === track) { return i; }
    }
    return -1;
  }

  /** What one play adds to NDCG: 1 at the top of the list, less further down, 0 for a miss. */
  function gain(rank) {
    return rank < 0 ? 0 : 1 / Math.log2(rank + 2);
  }

  /** After each play: the share of plays so far found in the list, and their mean gain. */
  function running(plays, order) {
    var hits = 0, gains = 0, out = [];
    plays.forEach(function (play, i) {
      var rank = rankOf(play[order], play.track);
      hits += rank >= 0 ? 1 : 0;
      gains += gain(rank);
      out.push({ hit: hits / (i + 1), ndcg: gains / (i + 1) });
    });
    return out;
  }

  /** Seconds since the start of the day as HH:MM. */
  function clock(seconds) {
    var h = Math.floor(seconds / 3600) % 24, m = Math.floor(seconds / 60) % 60;
    return (h < 10 ? "0" : "") + h + ":" + (m < 10 ? "0" : "") + m;
  }

  function percent(share) { return Math.round(share * 100) + "%"; }

  /** The next round number at or above the value, for an axis to end on: 0.57 gives 0.6, 372 gives 400. */
  function roundUp(value) {
    if (!(value > 0)) { return 1; }
    var power = Math.pow(10, Math.floor(Math.log10(value))), unit = value / power;
    var steps = [1, 1.5, 2, 3, 4, 5, 6, 8, 10];
    for (var i = 0; i < steps.length; i++) {
      if (unit <= steps[i] + 1e-9) { return Number((steps[i] * power).toPrecision(12)); }
    }
    return 10 * power;
  }

  function number(value, digits) {
    return value == null ? "" : value.toLocaleString("en-GB", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }

  if (typeof module !== "undefined") {
    module.exports = { rankOf: rankOf, gain: gain, running: running, clock: clock, percent: percent, roundUp: roundUp };
  }
  if (typeof document === "undefined") { return; }

  // ---------- Page ----------

  var data = window.ENCORE || {};
  var ORDERS = { retrieval: "Retrieval alone", ranked: "Retrieval and ranker" };
  var COLOURS = { retrieval: "var(--series-1)", ranked: "var(--series-2)" };
  var SVG = "http://www.w3.org/2000/svg";
  var byId = function (id) { return document.getElementById(id); };

  function svg(name, attrs, text) {
    var node = document.createElementNS(SVG, name);
    Object.keys(attrs || {}).forEach(function (key) { node.setAttribute(key, attrs[key]); });
    if (text != null) { node.textContent = text; }
    return node;
  }

  function html(name, attrs, text) {
    var node = document.createElement(name);
    Object.keys(attrs || {}).forEach(function (key) { node.setAttribute(key, attrs[key]); });
    if (text != null) { node.textContent = text; }
    return node;
  }

  function empty(node, message) {
    node.replaceChildren(html("p", { "class": "empty" }, message));
  }

  function table(headers, rows) {
    var t = html("table"), head = html("tr");
    headers.forEach(function (h) { head.appendChild(html("th", { scope: "col" }, h)); });
    t.appendChild(head);
    rows.forEach(function (row) {
      var tr = html("tr");
      row.forEach(function (cell) { tr.appendChild(html("td", {}, cell)); });
      t.appendChild(tr);
    });
    return t;
  }

  function asTable(headers, rows) {
    var d = html("details");
    d.appendChild(html("summary", {}, "Show as a table"));
    d.appendChild(table(headers, rows));
    return d;
  }

  function legend(node, entries) {
    node.replaceChildren();
    entries.forEach(function (entry) {
      var item = html("span", {}, entry[0]);
      item.style.setProperty("--swatch", entry[1]);
      node.appendChild(item);
    });
  }

  // One tooltip for the whole page: anything with data-tip shows it on hover or keyboard focus.
  var tip = byId("tip");
  function showTip(target) {
    var box = target.getBoundingClientRect();
    tip.textContent = target.getAttribute("data-tip");
    tip.hidden = false;
    var left = Math.min(window.innerWidth - tip.offsetWidth - 8, Math.max(8, box.left + box.width / 2 - tip.offsetWidth / 2));
    var top = box.top - tip.offsetHeight - 8;
    tip.style.left = left + "px";
    tip.style.top = (top < 8 ? box.bottom + 8 : top) + "px";
  }
  ["mouseover", "focusin"].forEach(function (type) {
    document.addEventListener(type, function (event) {
      var target = event.target.closest && event.target.closest("[data-tip]");
      if (target) { showTip(target); }
    });
  });
  ["mouseout", "focusout"].forEach(function (type) {
    document.addEventListener(type, function () { tip.hidden = true; });
  });

  byId("dataset").textContent = data.dataset ? "Measured on: " + data.dataset + "." : "";

  // ---------- Replay ----------

  var trace = data.trace, state = { listener: 0, at: 0, order: "ranked", timer: null };

  function plays() { return trace.listeners[state.listener].plays; }

  /** A small line chart of one running score for both orders, drawn up to the current play. */
  function metricChart(node, title, key, scores) {
    var W = 420, H = 160, left = 34, right = 54, top = 10, bottom = 34;
    var n = plays().length, x = function (i) { return left + (n < 2 ? 0 : i * (W - left - right) / (n - 1)); };
    var y = function (v) { return top + (1 - v) * (H - top - bottom); };
    var root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": title });
    [0, 0.5, 1].forEach(function (v) {
      root.appendChild(svg("line", { "class": "grid", x1: left, x2: W - right, y1: y(v), y2: y(v) }));
      root.appendChild(svg("text", { "class": "tick", x: left - 6, y: y(v) + 4, "text-anchor": "end" }, key === "hit" ? percent(v) : v.toFixed(1)));
    });
    root.appendChild(svg("text", { x: left, y: H - 6 }, "first play"));
    root.appendChild(svg("text", { x: W - right, y: H - 6, "text-anchor": "end" }, "play " + n));
    var ends = [];
    Object.keys(ORDERS).forEach(function (order) {
      var points = scores[order].slice(0, state.at + 1).map(function (s, i) { return x(i) + "," + y(s[key]); });
      root.appendChild(svg("polyline", { points: points.join(" "), fill: "none", stroke: COLOURS[order], "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
      ends.push({ order: order, value: scores[order][state.at][key], y: y(scores[order][state.at][key]) });
    });
    // End labels: keep the two apart when the lines finish close together.
    ends.sort(function (a, b) { return a.y - b.y; });
    if (ends[1].y - ends[0].y < 14) { var mid = (ends[0].y + ends[1].y) / 2; ends[0].labelY = mid - 7; ends[1].labelY = mid + 7; }
    ends.forEach(function (end) {
      root.appendChild(svg("circle", { cx: x(state.at), cy: end.y, r: 4.5, fill: COLOURS[end.order], stroke: "var(--panel)", "stroke-width": 2 }));
      root.appendChild(svg("text", { "class": "value", x: x(state.at) + 9, y: (end.labelY == null ? end.y : end.labelY) + 4 }, key === "hit" ? percent(end.value) : end.value.toFixed(2)));
    });
    // Hover targets: one invisible column per play already shown.
    for (var i = 0; i <= state.at; i++) {
      root.appendChild(svg("rect", {
        x: x(i) - 6, y: top, width: 12, height: H - top - bottom, fill: "transparent",
        "data-tip": "After " + (i + 1) + (i ? " plays" : " play") + ": retrieval alone "
          + (key === "hit" ? percent(scores.retrieval[i].hit) : scores.retrieval[i].ndcg.toFixed(2))
          + ", with the ranker " + (key === "hit" ? percent(scores.ranked[i].hit) : scores.ranked[i].ndcg.toFixed(2))
      }));
    }
    node.replaceChildren(html("p", { "class": "chart-title" }, title), root);
  }

  function drawReplay() {
    var all = plays(), play = all[state.at], list = play[state.order], rank = rankOf(list, play.track);
    var strip = byId("strip");
    strip.className = "strip order-" + state.order;
    strip.replaceChildren();
    all.forEach(function (p, i) {
      var r = rankOf(p[state.order], p.track);
      var label = "Play " + (i + 1) + " at " + clock(p.t) + ": " + (r >= 0 ? "number " + (r + 1) + " of the ten" : "not among the ten");
      var mark = html("button", { type: "button", role: "listitem", "aria-label": label, "data-tip": label,
        "class": (r >= 0 ? "hit" : "miss") + (i > state.at ? " ahead" : "") + (i === state.at ? " current" : "") });
      mark.addEventListener("click", function () { pause(); state.at = i; drawReplay(); });
      strip.appendChild(mark);
    });
    byId("strip-hint").textContent = "One mark for each of " + all.length + " plays. Filled: the track was among the ten recommended just before.";

    var line = byId("now-line");
    line.replaceChildren(document.createTextNode("At " + clock(play.t) + " they played track " + play.track
      + (play.organic ? ", of their own choice." : ", from a recommendation.")));
    line.appendChild(html("span", { "class": "verdict" }, rank >= 0
      ? "It was number " + (rank + 1) + " of the ten recommended. " + ORDERS[state.order] + "."
      : "It was not among the ten recommended. " + ORDERS[state.order] + "."));
    var listNode = byId("now-list");
    listNode.className = "recommended order-" + state.order;
    listNode.replaceChildren();
    list.forEach(function (track, i) {
      var item = html("li", i === rank ? { "class": "chosen" } : {});
      item.appendChild(html("span", { "class": "rank" }, String(i + 1)));
      item.appendChild(html("span", {}, "Track " + track + (i === rank ? " (played next)" : "")));
      listNode.appendChild(item);
    });

    var scores = { retrieval: running(all, "retrieval"), ranked: running(all, "ranked") };
    metricChart(byId("metric-hit"), "Plays found in the ten recommended", "hit", scores);
    metricChart(byId("metric-ndcg"), "NDCG@10, where a higher place in the list counts for more", "ndcg", scores);
    legend(byId("metric-legend"), [[ORDERS.retrieval, COLOURS.retrieval], [ORDERS.ranked, COLOURS.ranked]]);
    byId("play").textContent = state.timer ? "Pause" : (state.at === all.length - 1 ? "Play again" : "Play");
  }

  function pause() {
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
  }

  function advance() {
    if (state.at < plays().length - 1) { state.at++; } else { pause(); }
    drawReplay();
  }

  function start() {
    if (state.at === plays().length - 1) { state.at = 0; }
    state.timer = setInterval(advance, 1000 / Number(byId("speed").value));
    drawReplay();
  }

  if (!trace || !trace.listeners || !trace.listeners.length) {
    empty(document.querySelector(".stage"), "No replay has been recorded yet. Run DemoTrace with --json, then python -m encore_py.demo to rebuild data.js.");
    document.querySelector(".transport").hidden = true;
  } else {
    var picker = byId("listener");
    trace.listeners.forEach(function (listener, i) {
      picker.appendChild(html("option", { value: i }, "Listener " + listener.id + ", " + listener.plays.length + " plays"));
    });
    picker.addEventListener("change", function () { pause(); state.listener = Number(picker.value); state.at = 0; drawReplay(); });
    byId("play").addEventListener("click", function () { if (state.timer) { pause(); drawReplay(); } else { start(); } });
    byId("step").addEventListener("click", function () { pause(); advance(); });
    var speed = byId("speed"), showSpeed = function () { byId("speed-value").textContent = speed.value + " plays a second"; };
    speed.addEventListener("input", function () { showSpeed(); if (state.timer) { pause(); start(); } });
    showSpeed();
    document.querySelectorAll("input[name=order]").forEach(function (radio) {
      radio.addEventListener("change", function () { state.order = radio.value; drawReplay(); });
    });
    // A link can point at one moment: index.html#listener=3&play=12&order=retrieval
    var wanted = new URLSearchParams(location.hash.slice(1));
    state.listener = Math.min(trace.listeners.length - 1, Math.max(0, (Number(wanted.get("listener")) || 1) - 1));
    state.at = Math.min(plays().length - 1, Math.max(0, (Number(wanted.get("play")) || 1) - 1));
    if (ORDERS[wanted.get("order")]) { state.order = wanted.get("order"); }
    picker.value = state.listener;
    document.querySelector("input[name=order][value=" + state.order + "]").checked = true;
    drawReplay();
  }

  // ---------- All listeners ----------

  (function () {
    var node = byId("overall"), r = data.ranker;
    if (!r) { return empty(node, "No full replay has been recorded yet. Run RankerReport with --json."); }
    var names = { "ndcg@10": "NDCG@10", "recall@10": "Recall@10", "ndcg@100": "NDCG@100", "recall@100": "Recall@100" };
    var rows = Object.keys(names).map(function (key) {
      var a = r.alone.all.benchmark[key], b = r.ranked.all.benchmark[key];
      return [names[key], number(a, 4), number(b, 4), (b >= a ? "+" : "") + number(100 * (b - a) / a, 1) + "%"];
    });
    node.replaceChildren(table(["Lists made before the day began", ORDERS.retrieval, ORDERS.ranked, "Change"], rows));
    var fresh = r.ranked.all.fresh["hit@10"], frozen = r.ranked.all.frozen["hit@10"];
    node.appendChild(html("p", { "class": "hint" }, number(r.listeners, 0) + " listeners, " + number(r.ranked.all.plays, 0)
      + " plays. Asked again just before each play, the ranked list held the next track " + percent(fresh)
      + " of the time, against " + percent(frozen) + " for the list made before the day began."));
    node.appendChild(html("p", { "class": "hint" }, "Two replays gave identical lists: " + (r.identical ? "yes" : "no")
      + ". The Java scorer matches LightGBM exactly: " + (r.scoresMatch ? "yes" : "no") + "."));
  })();

  // ---------- Latency ----------

  (function () {
    var node = byId("latency"), l = data.latency;
    if (!l || !l.rates || !l.rates.length) { return empty(node, "No load test has been recorded yet. Run LoadTest with --json."); }
    byId("latency-hint").textContent = l.title + ". " + l.environment.join(". ").replace(/- /g, "") + ".";
    var held = l.rates.filter(function (rate) { return rate.achieved >= 0.97 * rate.target; });
    var chosen = l.rates.indexOf(held.length ? held[held.length - 1] : l.rates[0]);
    var pickerRow = html("div", { "class": "rate-picker" }), select = html("select", { id: "rate", "aria-label": "Request rate" });
    l.rates.forEach(function (rate, i) { select.appendChild(html("option", { value: i }, number(rate.target, 0) + " requests a second")); });
    pickerRow.appendChild(html("label", { "for": "rate" }, "Asked for"));
    pickerRow.appendChild(select);
    var chart = html("div"), note = html("p", { "class": "hint" });
    node.replaceChildren(pickerRow, chart, note);

    function draw() {
      var rate = l.rates[chosen], counts = rate.counts, total = counts.reduce(function (a, b) { return a + b; }, 0);
      var first = counts.findIndex(function (c) { return c > 0; }), last = counts.length - 1;
      while (last > first && !counts[last]) { last--; }
      var W = 520, H = 190, left = 40, top = 14, bottom = 38, slot = (W - left) / (last - first + 1), max = roundUp(Math.max.apply(null, counts) / total);
      var root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Share of requests by latency" });
      [0, max / 2, max].forEach(function (v) {
        var y = top + (1 - v / max) * (H - top - bottom);
        root.appendChild(svg("line", { "class": "grid", x1: left, x2: W, y1: y, y2: y }));
        root.appendChild(svg("text", { "class": "tick", x: left - 6, y: y + 4, "text-anchor": "end" }, percent(v)));
      });
      for (var i = first; i <= last; i++) {
        var share = counts[i] / total, h = share / max * (H - top - bottom), width = Math.min(24, slot - 6);
        var cx = left + (i - first + 0.5) * slot, edge = l.bucketMillis[i];
        var label = edge == null ? "over " + l.bucketMillis[i - 1] : "to " + edge;
        var range = edge == null ? "more than " + l.bucketMillis[i - 1] + " ms" : (i ? l.bucketMillis[i - 1] + " to " : "up to ") + edge + " ms";
        root.appendChild(svg("path", {
          d: "M" + (cx - width / 2) + "," + (H - bottom) + "v" + (-Math.max(h - 4, 0)) + "q0,-4 4,-4h" + (width - 8) + "q4,0 4,4v" + Math.max(h - 4, 0) + "z",
          fill: "var(--series-3)", tabindex: 0, "data-tip": percent(share) + " of requests took " + range
        }));
        root.appendChild(svg("text", { x: cx, y: H - bottom + 15, "text-anchor": "middle" }, label));
      }
      root.appendChild(svg("text", { x: left, y: H - 4 }, "milliseconds from when the request was due"));
      chart.replaceChildren(root);
      note.textContent = "Half the requests were answered within " + number(rate.p50, 2) + " ms and 99 in 100 within "
        + number(rate.p99, 2) + " ms."
        + (rate.achieved < 0.97 * rate.target ? " The system could not hold this rate: it managed " + number(rate.achieved, 0) + " a second, so requests queued." : "");
    }
    select.value = chosen;
    select.addEventListener("change", function () { chosen = Number(select.value); draw(); });
    draw();
    node.appendChild(asTable(["Asked for, a second", "Managed", "p50 ms", "p99 ms", "p99.9 ms"], l.rates.map(function (rate) {
      return [number(rate.target, 0), number(rate.achieved, 0), number(rate.p50, 2), number(rate.p99, 2), number(rate.p999, 2)];
    })));
    if (l.stages && l.stages.length) {
      node.appendChild(html("p", { "class": "chart-title" }, "Where one request's time goes, at the lowest rate"));
      node.appendChild(table(["Stage", "Mean µs", "Share"], l.stages.map(function (s) { return [s.name, number(s.meanMicros, 0), percent(s.share)]; })));
    }
  })();

  // ---------- Index ----------

  (function () {
    var node = byId("index"), ours = data.index, theirs = data.hnswlib;
    if (!ours) { return empty(node, "No index benchmark has been recorded yet. Run IndexReport with --json."); }
    var series = Object.keys(ours.curves).map(function (name) { return { name: "Encore, " + name, points: ours.curves[name] }; });
    if (theirs) { series.push({ name: "hnswlib (C++)", points: theirs.curve }); }
    series = series.slice(0, 3);
    var colours = ["var(--series-1)", "var(--series-2)", "var(--series-3)"];
    var all = [].concat.apply([], series.map(function (s) { return s.points; }));
    var recalls = all.map(function (p) { return p.recall; }), widths = all.map(function (p) { return p.ef; });
    // On a small catalogue every search width finds the whole top ten, and recall against time
    // collapses to a vertical line. Time against search width still tells the indexes apart.
    var flat = Math.max.apply(null, recalls) - Math.min.apply(null, recalls) < 0.02;
    var lo = flat ? 0 : Math.floor(Math.min.apply(null, recalls) * 20) / 20, hi = flat ? Math.max.apply(null, widths) : 1;
    var across = function (p) { return flat ? p.ef : p.recall; };
    var maxT = roundUp(Math.max.apply(null, all.map(function (p) { return p.meanMicros; })));
    var W = 520, H = 230, left = 46, right = 14, top = 12, bottom = 36;
    var x = function (v) { return left + (v - lo) / Math.max(hi - lo, 1e-9) * (W - left - right); };
    var y = function (t) { return top + (1 - t / maxT) * (H - top - bottom); };
    var root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "Search time for each index" });
    [0, 0.5, 1].forEach(function (f) {
      root.appendChild(svg("line", { "class": "grid", x1: left, x2: W - right, y1: y(f * maxT), y2: y(f * maxT) }));
      root.appendChild(svg("text", { "class": "tick", x: left - 6, y: y(f * maxT) + 4, "text-anchor": "end" }, number(f * maxT, 0)));
      var v = lo + f * (hi - lo);
      root.appendChild(svg("text", { "class": "tick", x: x(v), y: H - bottom + 15, "text-anchor": f === 1 ? "end" : f ? "middle" : "start" }, number(v, flat ? 0 : 2)));
    });
    root.appendChild(svg("text", { x: left, y: H - 4 }, (flat ? "search width" : "share of the true top ten found (recall@10)") + "; up the side, mean µs a search"));
    series.forEach(function (s, i) {
      root.appendChild(svg("polyline", { points: s.points.map(function (p) { return x(across(p)) + "," + y(p.meanMicros); }).join(" "), fill: "none", stroke: colours[i], "stroke-width": 2, "stroke-linejoin": "round" }));
      s.points.forEach(function (p) {
        root.appendChild(svg("circle", { cx: x(across(p)), cy: y(p.meanMicros), r: 4.5, fill: colours[i], stroke: "var(--panel)", "stroke-width": 2, tabindex: 0,
          "data-tip": s.name + " at search width " + p.ef + ": recall " + number(p.recall, 3) + ", " + number(p.meanMicros, 0) + " µs" }));
      });
    });
    if (flat) {
      document.querySelector("#index").previousElementSibling.textContent = "Lower is better. Every search width found nearly all of the true top ten on a catalogue this small, so the chart shows time against search width.";
    }
    var key = html("div", { "class": "legend" });
    legend(key, series.map(function (s, i) { return [s.name, colours[i]]; }));
    node.replaceChildren(root, key);
    node.appendChild(html("p", { "class": "hint" }, number(ours.vectors, 0) + " vectors of length " + ours.dim + ", " + number(ours.queries, 0)
      + " searches, one thread. " + ours.machine + ". Scoring every vector takes " + number(ours.exactMicros, 0) + " µs."));
    var rows = [];
    series.forEach(function (s) { s.points.forEach(function (p) { rows.push([s.name, String(p.ef), number(p.recall, 4), number(p.meanMicros, 1)]); }); });
    node.appendChild(asTable(["Index", "Search width", "Recall@10", "Mean µs"], rows));
  })();

  // ---------- Bias ----------

  (function () {
    var node = byId("bias"), b = data.bias;
    if (!b || !b.rows || !b.rows.length) { return empty(node, "No bias report has been recorded yet. Run encore_py.eval.bias with --json."); }
    var rows = b.rows.filter(function (row) { return row.organic && row.recommended; });
    var max = Math.max.apply(null, rows.map(function (row) { return Math.max(row.organic["ndcg@10"], row.recommended["ndcg@10"]); }));
    var W = 520, rowH = 44, left = 168, right = 56, H = rows.length * rowH + 8;
    var root = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "NDCG@10 on organic and on recommended plays" });
    root.appendChild(svg("line", { "class": "axis", x1: left, x2: left, y1: 0, y2: H - 8 }));
    rows.forEach(function (row, i) {
      var name = row.model + ", fitted on " + row.trained_on + " plays", y0 = i * rowH + 6;
      root.appendChild(svg("text", { "class": "value", x: left - 10, y: y0 + 12, "text-anchor": "end" }, row.model));
      root.appendChild(svg("text", { x: left - 10, y: y0 + 27, "text-anchor": "end" }, "fitted on " + row.trained_on + " plays"));
      [["organic", "var(--series-1)", "organic plays"], ["recommended", "var(--series-2)", "recommended plays"]].forEach(function (part, j) {
        var value = row[part[0]]["ndcg@10"], w = Math.max(value / max * (W - left - right), 1), y = y0 + j * 16;
        root.appendChild(svg("path", { d: "M" + left + "," + y + "h" + Math.max(w - 4, 0) + "q4,0 4,4v6q0,4 -4,4h" + (-Math.max(w - 4, 0)) + "z", fill: part[1], tabindex: 0,
          "data-tip": name + ": NDCG@10 of " + number(value, 4) + " on " + part[2] }));
        root.appendChild(svg("text", { "class": "value", x: left + w + 6, y: y + 11 }, number(value, 3)));
      });
    });
    var key = html("div", { "class": "legend" });
    legend(key, [["Scored on organic plays", "var(--series-1)"], ["Scored on recommended plays", "var(--series-2)"]]);
    node.replaceChildren(key, root);
    node.appendChild(html("p", { "class": "hint" }, "NDCG@10. " + percent(b.facts.on_hits.recommended) + " of recommended plays went to the "
      + number(b.facts.hit_tracks, 0) + " most-played tracks, against " + percent(b.facts.on_hits.organic) + " of organic plays."));
    node.appendChild(asTable(["Model", "Fitted on", "All plays", "Organic", "Recommended"], b.rows.map(function (row) {
      return [row.model, row.trained_on + " plays"].concat(["all", "organic", "recommended"].map(function (k) { return row[k] ? number(row[k]["ndcg@10"], 4) : ""; }));
    })));
  })();

  // Space plays or pauses; the arrow keys step, unless a control has the keyboard.
  document.addEventListener("keydown", function (event) {
    if (!trace || /^(INPUT|SELECT|BUTTON|SUMMARY)$/.test(event.target.tagName)) { return; }
    if (event.key === " ") { event.preventDefault(); byId("play").click(); }
    if (event.key === "ArrowRight") { pause(); advance(); }
    if (event.key === "ArrowLeft") { pause(); state.at = Math.max(0, state.at - 1); drawReplay(); }
  });
})();
