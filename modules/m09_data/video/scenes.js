// M9's video: one drawing per scene in script.toml. Numbers come from the lesson's measured cells,
// data/raw_counts.json, and the reference runs of generate.py, build.py and train.py (see the README).
// Each scene is (g, K) => (t, d) => { ... }; see dashboard/video.js for the kit K.

"use strict";

(() => {
  const S = window.VIDEO_SCENES;

  // progress (0 to 1) of something that starts at fraction `a` of the scene and lasts `len`
  const P = (K, t, d, a, len = 0.06) => K.at(t, a * d, len * d);

  function heading(g, K, str) {
    return K.text(g, 80, 96, str, { "font-size": 44, "font-weight": 600 });
  }

  // a labelled rounded box
  function box(g, K, x, y, w, h, label, { fill, stroke, ink, size = 24, dash, mono } = {}) {
    const b = K.el(g, "g", { transform: `translate(${x} ${y})` });
    const rect = K.el(b, "rect", {
      width: w, height: h, rx: 12, fill: fill || K.color.paper, stroke: stroke || K.color.line, "stroke-width": 2,
      ...(dash ? { "stroke-dasharray": dash } : {}),
    });
    const txt = K.text(b, w / 2, h / 2 + size * 0.35, label, {
      "font-size": size, "text-anchor": "middle", fill: ink || K.color.ink, "font-weight": 600,
      ...(mono ? { "font-family": K.color.mono } : {}),
    });
    return { b, rect, txt };
  }

  // one line of monospace text made of [string, color] pieces, spaces kept as they are
  function mono(g, K, x, y, pieces, size = 22) {
    const node = K.text(g, x, y, "", { "font-size": size, "font-family": K.color.mono, style: "white-space: pre" });
    pieces.forEach(([s, color, bold]) => K.el(node, "tspan", { fill: color || K.color.ink, ...(bold ? { "font-weight": 700 } : {}) }, s));
    return node;
  }

  // a small deterministic "random" number in [0, 1) for item k
  const rnd = (k) => {
    const x = Math.sin(k * 12.9898 + 78.233) * 43758.5453;
    return x - Math.floor(x);
  };

  // ---------------------------------------------------------------- s01
  S.problem = (g, K) => {
    const h = heading(g, K, "Real data arrives as a raw dump");
    const m5 = K.el(g, "g", {});
    K.el(m5, "rect", { x: 80, y: 150, width: 300, height: 200, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(m5, 104, 192, "M5 to M8", { "font-size": 22, "font-weight": 700, fill: K.color.muted });
    K.text(m5, 104, 236, "500 pairs", { "font-size": 34, "font-weight": 700 });
    K.text(m5, 104, 274, "hand-written, checked,", { "font-size": 20, fill: K.color.muted });
    K.text(m5, 104, 302, "split for you", { "font-size": 20, fill: K.color.muted });
    // the dump: 937 lines, one square each, coloured by what's wrong with it (data/raw_counts.json)
    const kinds = [
      ["your 400 training pairs", 400, K.color.moss],
      ["exact and near copies", 250, K.color.amber],
      ["bad text: too long, too short, unchanged...", 90, K.color.cobalt],
      ["broken: cut off, blank, not a row, sides missing", 77, K.color.muted],
      ["no licence to use it", 60, K.color.ink],
      ["copies of val and test pairs", 60, K.color.rose],
    ];
    const order = [];
    kinds.forEach(([, n], k) => { for (let i = 0; i < n; i++) order.push(k); });
    const pos = order.map((_, i) => i).sort((a, b) => rnd(a + 3) - rnd(b + 3));
    const COLS = 40;
    const SZ = 15;
    const X0 = 440;
    const Y0 = 150;
    const cells = order.map((k, i) => {
      const p = pos[i];
      return { k, node: K.el(g, "rect", { x: X0 + (p % COLS) * (SZ + 3), y: Y0 + Math.floor(p / COLS) * (SZ + 3), width: SZ, height: SZ, rx: 3, fill: kinds[k][2] }) };
    });
    const dumpLbl = K.text(g, X0, Y0 + 24 * (SZ + 3) + 30, "M9's dump: 937 lines", { "font-size": 26, "font-weight": 700 });
    const legend = kinds.map(([s, n, color], i) => {
      const r = K.el(g, "g", { transform: `translate(80 ${410 + i * 38})` });
      K.el(r, "rect", { width: 18, height: 18, rx: 3, fill: color });
      K.text(r, 30, 16, `${n}`, { "font-size": 20, "font-weight": 700, "font-family": K.color.mono });
      K.text(r, 80, 16, s.length > 26 ? s.split(":")[0] : s, { "font-size": 18, fill: K.color.muted });
      return r;
    });
    const goal = K.text(g, 640, 680, "Your job: get back to those 400, and no fewer.", { "font-size": 28, "font-weight": 600, fill: K.color.moss, "text-anchor": "middle" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(m5, P(K, t, d, 0.03), 10);
      cells.forEach((c, i) => { c.node.style.opacity = P(K, t, d, 0.25 + (pos[i] / 937) * 0.25, 0.04); });
      K.show(dumpLbl, P(K, t, d, 0.54));
      legend.forEach((l, i) => K.show(l, P(K, t, d, 0.6 + i * 0.03)));
      const focus = P(K, t, d, 0.87, 0.08);
      cells.forEach((c, i) => { if (c.k) c.node.style.opacity = Math.min(P(K, t, d, 0.25 + (pos[i] / 937) * 0.25, 0.04), 1 - 0.75 * focus); });
      K.show(goal, P(K, t, d, 0.87));
    };
  };

  // ---------------------------------------------------------------- s02
  S.loading = (g, K) => {
    const h = heading(g, K, "Loading a messy dump");
    const sub = K.text(g, 80, 146, "JSON lines: one JSON object per line. In theory.", { "font-size": 24, fill: K.color.muted });
    const rows = [
      ['{"jargon": "...", "plain": "...", "license": "CC-BY-4.0"}', "891", "JSON objects", K.color.moss],
      ['{"jargon": "In order to optimize your treatment pl', "30", "not JSON: cut off", K.color.rose],
      ["", "10", "blank", K.color.rose],
      ["[1, 2, 3]     42     null", "6", "JSON, but not an object", K.color.rose],
    ].map(([line, n, what, color], i) => {
      const y = 186 + i * 66;
      const r = K.el(g, "g", {});
      K.el(r, "rect", { x: 80, y, width: 690, height: 50, rx: 8, fill: K.color.paper, stroke: K.color.line });
      mono(r, K, 96, y + 32, [[line || " ", K.color.ink]], 17);
      K.text(r, 800, y + 35, n, { "font-size": 30, "font-weight": 700, fill: color, "font-family": K.color.mono });
      K.text(r, 880, y + 34, what, { "font-size": 22, fill: color, "font-weight": 600 });
      return r;
    });
    const keys = K.el(g, "g", {});
    K.text(keys, 80, 490, "The objects spell their keys three ways:", { "font-size": 24 });
    [["jargon", "plain"], ["input", "output"], ["text", "rewrite"]].forEach(([a, b], i) => {
      K.tile(keys, 80 + i * 250, 510, 220, 46, `${a} / ${b}`, { size: 20, fill: K.color.paper });
    });
    K.text(keys, 840, 541, "→  jargon / plain", { "font-size": 24, "font-weight": 700, fill: K.color.moss, "font-family": K.color.mono });
    const fn = K.el(g, "g", {});
    K.el(fn, "rect", { x: 80, y: 590, width: 1120, height: 70, rx: 12, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    mono(fn, K, 110, 634, [["parse_line(line)", K.color.cobalt, true], ["  →  a clean row, or None. It never crashes.", K.color.ink]], 24);
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.04));
      [0.2, 0.38, 0.45, 0.52].forEach((a, i) => K.show(rows[i], P(K, t, d, a), 8));
      K.show(keys, P(K, t, d, 0.64), 8);
      K.show(fn, P(K, t, d, 0.74), 8);
    };
  };

  // ---------------------------------------------------------------- s03
  S.cleaning = (g, K) => {
    const h = heading(g, K, "Cleaning text: one standard form");
    const R = K.color.rose;
    const A = K.color.amber;
    const steps = [
      ["as it came", [['"  ', 0], ["<p>", R], ["Cuts ", 0], ["&amp;", A], [" savings", 0], ["·", A, 1], ["will be   realised,", 0], ["<br>", R], [" going forward.", 0], ["</p>", R], ['\\n"', 0]]],
      ["NFKC", [['"  <p>Cuts &amp; savings', 0], [" ", K.color.moss], ['will be   realised,<br> going forward.</p>\\n"', 0]]],
      ["tags → space", [['"   Cuts &amp; savings will be   realised,  going forward. \\n"', 0]]],
      ["entities", [['"   Cuts ', 0], ["&", K.color.moss, 1], [' savings will be   realised,  going forward. \\n"', 0]]],
      ["spaces", [['"Cuts & savings will be realised, going forward."', K.color.moss, 1]]],
    ].map(([name, pieces], i) => {
      const y = 190 + i * 76;
      const r = K.el(g, "g", {});
      K.text(r, 80, y, name, { "font-size": 22, "font-weight": 700, fill: i === 4 ? K.color.moss : K.color.muted });
      mono(r, K, 260, y, pieces.map(([s, c, b]) => [s, c || K.color.ink, b]), 19);
      return r;
    });
    const notes = [
      K.text(g, 260, 222, "· marks a non-breaking space: it looks like a space, but isn't one", { "font-size": 18, fill: A }),
      K.text(g, 260, 298, "odd characters become plain ones", { "font-size": 18, fill: K.color.muted }),
      K.text(g, 260, 374, "every HTML tag becomes a space, so words don't glue together", { "font-size": 18, fill: K.color.muted }),
      K.text(g, 260, 450, "&amp; back to &", { "font-size": 18, fill: K.color.muted }),
    ];
    const fn = K.el(g, "g", {});
    K.el(fn, "rect", { x: 80, y: 590, width: 1120, height: 70, rx: 12, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    mono(fn, K, 110, 634, [["clean_text(text)", K.color.cobalt, true], ["  does all four, in this order", K.color.ink]], 24);
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      [0.04, 0.2, 0.44, 0.56, 0.72].forEach((a, i) => K.show(steps[i], P(K, t, d, a), 8));
      [0.19, 0.24, 0.46, 0.58].forEach((a, i) => K.show(notes[i], P(K, t, d, a)));
      K.show(fn, P(K, t, d, 0.86), 8);
    };
  };

  // ---------------------------------------------------------------- s04
  S.exact = (g, K) => {
    const h = heading(g, K, "Exact duplicates");
    const sub = K.text(g, 80, 146, "185 exact copies among 860 rows. They add weight, not information.", { "font-size": 24, fill: K.color.muted });
    const s = "Please hold while I drill down into your";
    const copies = [`${s}...`, `<p>${s}...`, `${s.toUpperCase()}...`, `  ${s}...`, `${s}...`];
    const key = "please hold while i drill down into your...";
    const rows = copies.map((c, i) => {
      const y = 236 + i * 54;
      const r = K.el(g, "g", {});
      mono(r, K, 80, y, [[c, K.color.ink]], 17);
      const kk = mono(r, K, 620, y, [["→ ", K.color.muted], [key, K.color.cobalt]], 16);
      // about 10.2 px per character at 17 px monospace
      const strike = K.el(r, "line", { x1: 76, y1: y - 6, x2: 84 + c.length * 10.2, y2: y - 6, stroke: K.color.rose, "stroke-width": 3 });
      const tag = K.text(r, 1200, y, i ? "drop" : "keep", { "font-size": 22, "font-weight": 700, "text-anchor": "end", fill: i ? K.color.rose : K.color.moss });
      return { r, kk, strike, tag };
    });
    const keyLbl = K.text(g, 620, 196, "key = clean_text(jargon).lower()", { "font-size": 20, "font-family": K.color.mono, fill: K.color.cobalt, "font-weight": 700 });
    const weight = K.el(g, "g", {});
    K.el(weight, "rect", { x: 80, y: 520, width: 1120, height: 130, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(weight, 110, 566, "A pair seen 5 times is trained on 5 times as often:", { "font-size": 24 });
    K.text(weight, 110, 616, "the model learns it, and its wording, best.", { "font-size": 24 });
    K.text(weight, 1170, 616, "Same key, same example. Keep the first.", { "font-size": 24, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.03));
      rows.forEach((r, i) => K.show(r.r, P(K, t, d, 0.12 + i * 0.03), 6));
      K.show(weight, P(K, t, d, 0.28), 8);
      K.show(keyLbl, P(K, t, d, 0.6));
      rows.forEach((r, i) => {
        r.kk.style.opacity = P(K, t, d, 0.62 + i * 0.02);
        const drop = P(K, t, d, 0.86, 0.05);
        r.strike.style.opacity = i ? drop : 0;
        r.tag.style.opacity = drop;
      });
    };
  };

  // ---------------------------------------------------------------- s05
  S.near = (g, K) => {
    const h = heading(g, K, "Near duplicates: shingles and Jaccard");
    const base = "Going forward we will leverage our core competencies to drive value for ";
    const a = K.el(g, "g", {});
    mono(a, K, 80, 170, [[base, K.color.ink], ["customers", K.color.cobalt, 1], [".", K.color.ink]], 17);
    const b = K.el(g, "g", {});
    mono(b, K, 80, 206, [[base, K.color.ink], ["clients", K.color.amber, 1], [".", K.color.ink]], 17);
    const diff = K.text(g, 80, 244, "One word changed: a different string, but still a copy.", { "font-size": 20, fill: K.color.muted });
    // the first few 5-character shingles
    const word = "going forward";
    const sh = K.el(g, "g", {});
    K.text(sh, 80, 300, "shingles: every overlapping piece of 5 characters", { "font-size": 22, "font-weight": 600 });
    const pieces = [];
    for (let i = 0; i + 5 <= word.length; i++) pieces.push(word.slice(i, i + 5));
    const chips = pieces.map((p, i) => {
      const c = K.el(sh, "g", {});
      K.tile(c, 80 + i * 118, 320, 108, 40, `"${p}"`, { size: 17, fill: K.color.paper });
      return c;
    });
    K.text(sh, 80 + pieces.length * 118, 347, "...", { "font-size": 24, fill: K.color.muted });
    // the overlap, as one bar of 85 different shingles
    const X0 = 80;
    const W = 1120;
    const bar = K.el(g, "g", {});
    K.text(bar, X0, 430, "the two texts have 85 different shingles between them", { "font-size": 22 });
    K.el(bar, "rect", { x: X0, y: 446, width: W * (69 / 85), height: 44, fill: K.color.moss, rx: 6 });
    K.el(bar, "rect", { x: X0 + W * (69 / 85) + 4, y: 446, width: W * (16 / 85) - 4, height: 44, fill: K.color.line, rx: 6 });
    K.text(bar, X0 + 16, 476, "69 shared", { "font-size": 22, "font-weight": 700, fill: K.color.surface });
    K.text(bar, X0 + W - 12, 476, "16 in one only", { "font-size": 18, "text-anchor": "end", fill: K.color.ink });
    const j = K.el(g, "g", {});
    K.text(j, 80, 560, "Jaccard = shared / all different = 69 / 85 =", { "font-size": 28, "font-family": K.color.mono });
    K.text(j, 1000, 560, "0.81", { "font-size": 36, "font-weight": 700, fill: K.color.moss, "font-family": K.color.mono });
    const other = K.el(g, "g", {});
    K.text(other, 80, 630, "against \"The printer on floor two is broken again...\":", { "font-size": 22, fill: K.color.muted });
    K.text(other, 1000, 630, "0.00", { "font-size": 30, "font-weight": 700, fill: K.color.rose, "font-family": K.color.mono });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(a, P(K, t, d, 0.03));
      K.show(b, P(K, t, d, 0.08));
      K.show(diff, P(K, t, d, 0.14));
      K.show(sh, P(K, t, d, 0.26));
      chips.forEach((c, i) => K.show(c, P(K, t, d, 0.28 + i * 0.015), 6));
      K.show(bar, P(K, t, d, 0.48), 8);
      K.show(j, P(K, t, d, 0.76));
      K.show(other, P(K, t, d, 0.91));
    };
  };

  // ---------------------------------------------------------------- s06
  S.minhash = (g, K) => {
    const h = heading(g, K, "MinHash: a 128-number signature");
    const steps = K.el(g, "g", {});
    [
      ["hash each shingle", "a big whole number"],
      ["XOR with a mask", "shuffles their order"],
      ["keep the smallest", "one number per mask"],
    ].forEach(([a, b], i) => {
      const x = 80 + i * 380;
      K.el(steps, "rect", { x, y: 140, width: 340, height: 80, rx: 12, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
      K.text(steps, x + 20, 174, a, { "font-size": 22, "font-weight": 700 });
      K.text(steps, x + 20, 204, b, { "font-size": 19, fill: K.color.muted });
      if (i < 2) K.text(steps, x + 350, 190, "→", { "font-size": 28, fill: K.color.muted });
    });
    const times = K.text(g, 1200, 252, "× 128 masks = 128 numbers", { "font-size": 22, "font-weight": 700, "text-anchor": "end", fill: K.color.cobalt });
    // two signatures, cell by cell: 99 of 128 agree (0.77)
    const agree = Array.from({ length: 128 }, (_, k) => k).sort((x, y) => rnd(x + 50) - rnd(y + 50)).slice(0, 99);
    const set = new Set(agree);
    const sig = K.el(g, "g", {});
    // 128 positions, in two rows of 64; each row shows text A's number above text B's
    [0, 1].forEach((half) => {
      K.text(sig, 80, 296 + half * 82, "text A", { "font-size": 18, fill: K.color.muted });
      K.text(sig, 80, 320 + half * 82, "text B", { "font-size": 18, fill: K.color.muted });
    });
    const cells = [];
    for (let k = 0; k < 128; k++) {
      const x = 160 + (k % 64) * 16;
      const y = 280 + Math.floor(k / 64) * 82;
      const top = K.el(sig, "rect", { x, y, width: 13, height: 20, rx: 2, fill: K.color.cobalt, opacity: 0.8 });
      const bot = K.el(sig, "rect", { x, y: y + 24, width: 13, height: 20, rx: 2, fill: K.color.cobalt, opacity: 0.8 });
      cells.push({ k, top, bot });
    }
    const est = K.el(g, "g", {});
    const key = K.el(est, "text", { x: 80, y: 252, "font-size": 18 });
    K.el(key, "tspan", { fill: K.color.moss, "font-weight": 700 }, "green");
    K.el(key, "tspan", { fill: K.color.muted }, ": the same number · ");
    K.el(key, "tspan", { fill: K.color.rose, "font-weight": 700 }, "red");
    K.el(key, "tspan", { fill: K.color.muted }, ": different");
    K.text(est, 80, 460, "positions that agree: 99 of 128 =", { "font-size": 26 });
    K.text(est, 520, 460, "0.77", { "font-size": 30, "font-weight": 700, fill: K.color.moss, "font-family": K.color.mono });
    K.text(est, 620, 460, "estimated Jaccard   (true: 0.81)", { "font-size": 24, fill: K.color.muted });
    // the threshold, measured on the dump
    const X0 = 120;
    const W = 1040;
    const xOf = (v) => X0 + v * W;
    const axis = K.el(g, "g", {});
    K.el(axis, "line", { x1: X0, y1: 590, x2: X0 + W, y2: 590, stroke: K.color.line, "stroke-width": 2 });
    [0, 0.2, 0.4, 0.6, 0.8, 1].forEach((v) => K.text(axis, xOf(v), 616, v.toFixed(1), { "font-size": 16, "text-anchor": "middle", fill: K.color.muted, "font-family": K.color.mono }));
    const orig = K.el(g, "g", {});
    K.el(orig, "rect", { x: xOf(0), y: 560, width: xOf(0.27) - xOf(0), height: 22, rx: 4, fill: K.color.cobalt, opacity: 0.8 });
    K.text(orig, xOf(0), 546, "your 400 originals: at most about 0.27", { "font-size": 18, fill: K.color.cobalt, "font-weight": 600 });
    const near = K.el(g, "g", {});
    K.el(near, "rect", { x: xOf(0.74), y: 560, width: xOf(1) - xOf(0.74), height: 22, rx: 4, fill: K.color.amber });
    K.text(near, xOf(1), 546, "near copies: 0.74 or more", { "font-size": 18, fill: K.color.amber, "font-weight": 600, "text-anchor": "end" });
    const thr = K.el(g, "g", {});
    K.el(thr, "line", { x1: xOf(0.6), y1: 530, x2: xOf(0.6), y2: 592, stroke: K.color.moss, "stroke-width": 4, "stroke-dasharray": "8 5" });
    K.text(thr, xOf(0.6), 650, "threshold 0.6", { "font-size": 22, "font-weight": 700, fill: K.color.moss, "text-anchor": "middle" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(steps, P(K, t, d, 0.04), 8);
      K.show(times, P(K, t, d, 0.28));
      K.show(sig, P(K, t, d, 0.28));
      const cmp = P(K, t, d, 0.38, 0.08);
      cells.forEach((c) => {
        const col = cmp > 0.5 ? (set.has(c.k) ? K.color.moss : K.color.rose) : K.color.cobalt;
        c.top.setAttribute("fill", col);
        c.bot.setAttribute("fill", col);
      });
      K.show(est, P(K, t, d, 0.42));
      K.show(axis, P(K, t, d, 0.62));
      K.show(orig, P(K, t, d, 0.64));
      K.show(near, P(K, t, d, 0.82));
      K.show(thr, P(K, t, d, 0.92));
    };
  };

  // ---------------------------------------------------------------- s07
  S.contamination = (g, K) => {
    const h = heading(g, K, "Contamination: the score that lies");
    const sub = K.text(g, 80, 146, "60 rows copy (or nearly copy) val and test pairs. The 0.5B model, 100 steps. Test loss (lower is better):", { "font-size": 22, fill: K.color.muted });
    const BASE = 470;
    const sc = 230 / 1.0;
    const groups = [
      ["the leaked test pairs", [0.933, 0.796]],
      ["the unseen test pairs", [0.828, 0.842]],
    ];
    const bars = [];
    groups.forEach(([label, vals], gi) => {
      const gx = 110 + gi * 340;
      const lb = K.text(g, gx + 130, BASE + 36, label, { "font-size": 22, "text-anchor": "middle", "font-weight": 600 });
      vals.forEach((v, j) => {
        const x = gx + j * 140;
        const color = j ? K.color.rose : K.color.cobalt;
        const r = K.el(g, "rect", { x, width: 120, rx: 8, fill: color });
        const tv = K.text(g, x + 60, 0, v.toFixed(3), { "font-size": 26, "text-anchor": "middle", "font-weight": 700, "font-family": K.color.mono });
        bars.push({ r, tv, v, gi, j, lb });
      });
    });
    const axis = K.el(g, "line", { x1: 90, y1: BASE, x2: 770, y2: BASE, stroke: K.color.line, "stroke-width": 2 });
    const legend = K.el(g, "g", {});
    K.el(legend, "rect", { x: 830, y: 196, width: 18, height: 18, rx: 3, fill: K.color.cobalt });
    K.text(legend, 858, 212, "trained on clean data", { "font-size": 20 });
    K.el(legend, "rect", { x: 830, y: 228, width: 18, height: 18, rx: 3, fill: K.color.rose });
    K.text(legend, 858, 244, "trained with the leaks", { "font-size": 20 });
    const looks = K.el(g, "g", {});
    K.text(looks, 830, 320, "leaked: 0.933 → 0.796", { "font-size": 22, "font-family": K.color.mono });
    K.text(looks, 830, 352, "looks better", { "font-size": 24, "font-weight": 700, fill: K.color.rose });
    const notb = K.el(g, "g", {});
    K.text(notb, 830, 412, "unseen: 0.828 → 0.842", { "font-size": 22, "font-family": K.color.mono });
    K.text(notb, 830, 444, "not better", { "font-size": 24, "font-weight": 700, fill: K.color.rose });
    const fix = K.el(g, "g", {});
    K.el(fix, "rect", { x: 80, y: 545, width: 1120, height: 120, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    mono(fix, K, 110, 590, [["drop_leaks", K.color.cobalt, true], [": the jargon side ", K.color.ink], ["or", K.color.ink, true], [" the plain side near a val or test pair? Out.", K.color.ink]], 20);
    K.text(fix, 110, 638, "val and test never change: every module is marked on the same exam.", { "font-size": 22, "font-weight": 600, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.03));
      K.show(axis, P(K, t, d, 0.1));
      K.show(legend, P(K, t, d, 0.15));
      bars.forEach((b) => {
        const a = [[0.18, 0.55], [0.4, 0.68]][b.gi][b.j];
        const p = P(K, t, d, a, 0.06);
        const hh = b.v * sc * p;
        b.r.setAttribute("y", BASE - hh);
        b.r.setAttribute("height", hh);
        b.tv.setAttribute("y", BASE - hh - 12);
        b.tv.style.opacity = p;
        b.lb.style.opacity = P(K, t, d, [0.18, 0.4][b.gi]);
      });
      K.show(looks, P(K, t, d, 0.6));
      K.show(notb, P(K, t, d, 0.72));
      K.show(fix, P(K, t, d, 0.85), 8);
    };
  };

  // ---------------------------------------------------------------- s08
  S.licences = (g, K) => {
    const h = heading(g, K, "Licences: what you may train on");
    const PX = 520 / 800;
    const rows = [
      ["CC-BY-4.0", 800, "kept: use it, give credit", K.color.moss],
      ['"all rights reserved"', 20, "dropped", K.color.rose],
      ['"unknown"', 20, "dropped", K.color.rose],
      ["no licence at all", 20, "dropped", K.color.rose],
    ].map(([lic, n, what, color], i) => {
      const y = 150 + i * 62;
      const r = K.el(g, "g", {});
      K.text(r, 80, y + 30, lic, { "font-size": 22, "font-family": K.color.mono, "font-weight": 600 });
      K.el(r, "rect", { x: 380, y: y + 6, width: Math.max(6, n * PX), height: 34, rx: 5, fill: color });
      K.text(r, 380 + n * PX + 14, y + 32, `${n}  ${what}`, { "font-size": 22, "font-weight": 700, fill: color });
      return r;
    });
    const card = K.el(g, "g", {});
    K.el(card, "rect", { x: 80, y: 420, width: 1120, height: 220, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(card, 110, 462, "A dataset card: outputs/m09/README.md", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    const lines = [
      "what's in it",
      "where it came from",
      "the licence",
      "how it was cleaned",
      "its known limits",
    ].map((s, i) => {
      const x = i < 3 ? 110 : 640;
      const y = 516 + (i % 3) * 44;
      const l = K.el(card, "g", {});
      K.text(l, x, y, "#", { "font-size": 22, fill: K.color.muted, "font-family": K.color.mono });
      K.text(l, x + 30, y, s, { "font-size": 24 });
      return l;
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      [0.08, 0.31, 0.34, 0.37].forEach((a, i) => K.show(rows[i], P(K, t, d, a), 8));
      K.show(card, P(K, t, d, 0.64), 10);
      lines.forEach((l, i) => K.show(l, P(K, t, d, 0.68 + i * 0.05)));
    };
  };

  // ---------------------------------------------------------------- s09
  S.synthetic = (g, K) => {
    const h = heading(g, K, "Synthetic data: a model writes pairs");
    const flow = K.el(g, "g", {});
    box(flow, K, 80, 140, 330, 70, "8 of your pairs + \"5 new\"", { size: 20 });
    K.text(flow, 430, 185, "→", { "font-size": 30, fill: K.color.muted });
    box(flow, K, 470, 140, 300, 70, "your 4-bit 7B (M8)", { size: 22, fill: K.color.cobaltSoft, stroke: K.color.cobalt, ink: K.color.cobalt });
    K.text(flow, 790, 185, "→", { "font-size": 30, fill: K.color.muted });
    box(flow, K, 830, 140, 370, 70, "× 120: about 600 lines, 70 s", { size: 20, stroke: K.color.moss, ink: K.color.moss });
    const ex = K.el(g, "g", {});
    K.text(ex, 80, 260, "It wrote, for example:", { "font-size": 18, fill: K.color.muted });
    K.text(ex, 80, 288, "\"We'll review all property listings to make sure they follow local zoning laws.\"", { "font-size": 20, "font-style": "italic" });
    const cols = [80, 620, 900];
    const head = K.el(g, "g", {});
    ["400 rewrites each", "synthetic", "human"].forEach((s, i) => K.text(head, cols[i], 340, s, { "font-size": 20, fill: K.color.muted, "font-weight": 600 }));
    const rows = [
      ["different words used", "1,152", "1,639"],
      ["length, against the jargon", "0.68", "0.81"],
      ["start with \"We'll\" or \"We're\"", "81", "17 (\"We'll\")"],
      ["still keep a buzzword", "7", ""],
    ].map((cells, r) => {
      const y = 392 + r * 62;
      const row = K.el(g, "g", {});
      K.el(row, "line", { x1: 80, y1: y + 22, x2: 1200, y2: y + 22, stroke: K.color.line });
      cells.forEach((c, i) => K.text(row, cols[i], y, c, {
        "font-size": i ? 28 : 24, "font-weight": i ? 700 : 400,
        fill: i === 1 ? K.color.rose : i === 2 ? K.color.moss : K.color.ink, "font-family": i ? K.color.mono : K.color.font,
      }));
      return row;
    });
    const foot = K.text(g, 80, 660, "Good rewrites, but samey, shorter, and in the 7B's own voice.", { "font-size": 24, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(flow, P(K, t, d, 0.04), 8);
      K.show(ex, P(K, t, d, 0.3));
      K.show(head, P(K, t, d, 0.42));
      [0.45, 0.73, 0.78, 0.93].forEach((a, i) => K.show(rows[i], P(K, t, d, a), 8));
      K.show(foot, P(K, t, d, 0.95));
    };
  };

  // ---------------------------------------------------------------- s10
  S.funnel = (g, K) => {
    const h = heading(g, K, "The funnel: what each step keeps");
    const steps = ["lines", "parse_line", "passes_filters", "dedupe", "drop_leaks", "mix (at most 1:1)"];
    const real = [937, 800, 710, 460, 400, 400];
    const syn = [600, 585, 578, 578, 578, 400];
    const PX = 380 / 937;
    const head = K.el(g, "g", {});
    K.text(head, 340, 150, "real (the dump)", { "font-size": 22, "font-weight": 700, fill: K.color.moss });
    K.text(head, 800, 150, "synthetic", { "font-size": 22, "font-weight": 700, fill: K.color.amber });
    const rows = steps.map((s, i) => {
      const y = 178 + i * 66;
      const r = K.el(g, "g", {});
      K.text(r, 80, y + 34, s, { "font-size": 22, "font-family": K.color.mono });
      K.el(r, "rect", { x: 340, y: y + 8, width: real[i] * PX, height: 38, rx: 5, fill: K.color.moss, opacity: i === 4 ? 1 : 0.75 });
      K.text(r, 340 + real[i] * PX + 10, y + 36, String(real[i]), { "font-size": 22, "font-weight": 700, "font-family": K.color.mono });
      const sy = K.el(g, "g", {});
      K.el(sy, "rect", { x: 800, y: y + 8, width: syn[i] * PX, height: 38, rx: 5, fill: K.color.amber, opacity: 0.8 });
      K.text(sy, 800 + syn[i] * PX + 10, y + 36, String(syn[i]), { "font-size": 22, "font-weight": 700, "font-family": K.color.mono });
      return { r, sy };
    });
    const exact = K.text(g, 340, 618, "after drop_leaks: exactly your 400 originals", { "font-size": 20, fill: K.color.moss, "font-weight": 700 });
    const total = K.text(g, 1200, 670, "400 real + 400 synthetic = 800 training pairs", { "font-size": 26, "font-weight": 700, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(head, P(K, t, d, 0.04));
      [0.14, 0.25, 0.32, 0.38, 0.46, 0.86].forEach((a, i) => K.show(rows[i].r, P(K, t, d, a), 6));
      rows.forEach((row, i) => K.show(row.sy, P(K, t, d, i === 5 ? 0.86 : 0.64 + i * 0.03), 6));
      K.show(exact, P(K, t, d, 0.5));
      K.show(total, P(K, t, d, 0.9));
    };
  };

  // ---------------------------------------------------------------- s11
  S.result = (g, K) => {
    const h = heading(g, K, "Did the synthetic pairs help?");
    const sub = K.text(g, 80, 146, "The 1.5B, trained like M7 (100 steps): held-out loss, lower is better", { "font-size": 22, fill: K.color.muted });
    const BASE = 500;
    const sc = 270 / 1.0;
    const bars = [
      ["M5's 400 pairs", "(M7's run)", 0.693, K.color.moss],
      ["+ 400 synthetic", "(M9's default)", 0.766, K.color.amber],
      ["+ 1,121 synthetic", "", 0.82, K.color.amber],
      ["synthetic only", "", 1.001, K.color.rose],
    ].map(([a, b, v, color], i) => {
      const x = 100 + i * 190;
      const r = K.el(g, "rect", { x, width: 150, rx: 8, fill: color });
      const tv = K.text(g, x + 75, 0, v.toFixed(3), { "font-size": 26, "text-anchor": "middle", "font-weight": 700, "font-family": K.color.mono });
      const lb = K.el(g, "g", {});
      K.text(lb, x + 75, BASE + 30, a, { "font-size": 18, "text-anchor": "middle", "font-weight": 700 });
      K.text(lb, x + 75, BASE + 54, b, { "font-size": 16, "text-anchor": "middle", fill: K.color.muted });
      return { r, tv, lb, v };
    });
    const axis = K.el(g, "line", { x1: 80, y1: BASE, x2: 860, y2: BASE, stroke: K.color.line, "stroke-width": 2 });
    const side = K.el(g, "g", {});
    K.el(side, "rect", { x: 900, y: 180, width: 300, height: 320, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(side, 924, 220, "More real pairs?", { "font-size": 22, "font-weight": 700 });
    K.text(side, 924, 248, "the 0.5B, held-out loss", { "font-size": 17, fill: K.color.muted });
    [[100, 0.996], [200, 0.948], [400, 0.912]].forEach(([n, v], i) => {
      const y = 300 + i * 62;
      K.text(side, 924, y, `${n} pairs`, { "font-size": 22 });
      K.text(side, 1176, y, v.toFixed(3), { "font-size": 24, "font-weight": 700, "text-anchor": "end", "font-family": K.color.mono, fill: K.color.moss });
    });
    K.text(side, 924, 480, "each doubling helps a bit less", { "font-size": 17, fill: K.color.muted });
    const foot = K.el(g, "g", {});
    K.text(foot, 80, 616, "More data in another voice made it worse.", { "font-size": 28, "font-weight": 700, fill: K.color.rose });
    K.text(foot, 80, 662, "Quality over quantity: data helps when it's like what you're tested on.", { "font-size": 24, "font-weight": 600, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.03));
      K.show(axis, P(K, t, d, 0.05));
      bars.forEach((b, i) => {
        const p = P(K, t, d, [0.08, 0.26, 0.38, 0.51][i], 0.06);
        const hh = b.v * sc * p;
        b.r.setAttribute("y", BASE - hh);
        b.r.setAttribute("height", hh);
        b.tv.setAttribute("y", BASE - hh - 12);
        b.tv.style.opacity = p;
        b.lb.style.opacity = Math.min(1, p * 3);
      });
      K.show(foot, P(K, t, d, 0.6));
      K.show(side, P(K, t, d, 0.86), 10);
    };
  };

  // ---------------------------------------------------------------- s12
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const items = [
      "1. clean_text",
      "2. parse_line",
      "3. minhash_signature",
      "4. estimated_jaccard",
      "5. dedupe",
      "6. drop_leaks",
      "7. passes_filters",
      "six questions in answers.toml",
      "generate.py: synthetic pairs",
      "build.py: runs validate.py",
      "train.py: the 1.5B",
      "make check M=09",
    ];
    const rows = items.map((s, i) => {
      const left = i < 7;
      const r = K.el(g, "g", { transform: `translate(${left ? 80 : 640} ${left ? 136 + i * 54 : 136 + (i - 7) * 54})` });
      const bx = K.el(r, "rect", { width: 32, height: 32, rx: 7, fill: "none", stroke: K.color.muted, "stroke-width": 2 });
      const tick = K.text(r, 16, 26, "✓", { "font-size": 26, "text-anchor": "middle", fill: K.color.moss, "font-weight": 700 });
      K.text(r, 50, 25, s, { "font-size": 22, "font-family": K.color.mono });
      return { r, bx, tick };
    });
    const chk = K.el(g, "g", {});
    K.el(chk, "rect", { x: 80, y: 530, width: 1120, height: 140, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(chk, 110, 570, "The checkpoint", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    K.text(chk, 110, 608, "exactly the 400 real pairs · at least 100 synthetic · validate.py passes", { "font-size": 22 });
    K.text(chk, 110, 646, "held-out loss under 0.90 (M7 reached 0.693: you don't need to beat it)", { "font-size": 22 });
    const starts = [0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.21, 0.27, 0.31, 0.35, 0.39];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((row, i) => {
        K.show(row.r, P(K, t, d, starts[i]));
        const done = P(K, t, d, starts[i] + 0.04, 0.03);
        row.tick.style.opacity = done;
        row.bx.setAttribute("stroke", done > 0.5 ? K.color.moss : K.color.muted);
      });
      K.show(chk, P(K, t, d, 0.42), 10);
    };
  };
})();
