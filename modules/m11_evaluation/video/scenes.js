// M11's video: one drawing per scene in script.toml. Numbers come from the lesson's measured cells
// and the reference run of report.py (see the README).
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

  // a horizontal bar on a track: label on the left, value on the right of the bar
  function bar(g, K, x, y, w, frac, color, value, { h = 30, size = 24 } = {}) {
    const r = K.el(g, "g", {});
    K.el(r, "rect", { x, y, width: w, height: h, rx: 5, fill: K.color.line, opacity: 0.5 });
    const fill = K.el(r, "rect", { x, y, width: Math.max(3, w * frac), height: h, rx: 5, fill: color });
    const txt = K.text(r, x + Math.max(3, w * frac) + 12, y + h / 2 + size * 0.36, value, {
      "font-size": size, "font-weight": 700, "font-family": K.color.mono, fill: color,
    });
    return { r, fill, txt, w, frac, x };
  }

  // a small deterministic "random" number in [0, 1) for item k
  const rnd = (k) => {
    const x = Math.sin(k * 12.9898 + 78.233) * 43758.5453;
    return x - Math.floor(x);
  };

  // ---------------------------------------------------------------- s01
  S.problem = (g, K) => {
    const h = heading(g, K, "Five modules, five ways to score");
    const cols = [80, 170, 470, 800];
    const head = K.el(g, "g", {});
    ["module", "model", "measured on", "numbers"].forEach((s, i) => K.text(head, cols[i], 146, s, { "font-size": 18, fill: K.color.muted, "font-weight": 600 }));
    const rows = [
      ["M5", "0.5B instruct, all weights", "M5's test set", "chrF, buzzwords, general questions"],
      ["M7", "1.5B instruct + LoRA", "M5's val and test sets", "held-out loss, chrF"],
      ["M8", "4-bit 7B + LoRA", "the same", "held-out loss, chrF, general questions"],
      ["M9", "1.5B + LoRA, new data", "the same", "held-out loss, chrF"],
      ["M10", "1.5B base + LoRA", "M9's test set, two-line format", "format rate, stop rate"],
    ].map((cells, r) => {
      const row = K.el(g, "g", {});
      const y = 164 + r * 44;
      K.el(row, "rect", { x: 70, y, width: 1140, height: 38, rx: 8, fill: K.color.paper, stroke: K.color.line });
      cells.forEach((s, i) => K.text(row, cols[i] + (i ? 0 : 10), y + 26, s, {
        "font-size": 19, ...(i === 0 ? { "font-weight": 700, "font-family": K.color.mono } : {}),
      }));
      return row;
    });
    const diffs = ["different models", "different prompts", "different metrics"].map((s, i) => {
      const b = box(g, K, 80 + i * 380, 400, 350, 54, s, { stroke: K.color.amber, ink: K.color.amber, size: 22 });
      return b.b;
    });
    // each run: one number, with no idea how far it could move
    const single = K.el(g, "g", {});
    K.text(single, 80, 504, "each a single number:", { "font-size": 22 });
    mono(single, K, 320, 504, [["chrF 62.1", K.color.ink, true], ["   ± ?", K.color.rose, true]], 24);
    K.text(single, 560, 504, "no word on how much it could move", { "font-size": 22, fill: K.color.muted });
    const qs = [
      K.text(g, 80, 560, "Is M8 really better than M7?", { "font-size": 26, "font-weight": 600 }),
      K.text(g, 600, 560, "Did M10 forget anything?", { "font-size": 26, "font-weight": 600 }),
    ];
    const m11 = K.el(g, "g", {});
    K.el(m11, "rect", { x: 80, y: 596, width: 1120, height: 84, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(m11, 110, 648, "M11: the same prompts, the same code, an interval on every number", { "font-size": 26, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(head, P(K, t, d, 0.04));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.06 + i * 0.035, 0.04), 6));
      diffs.forEach((b, i) => K.show(b, P(K, t, d, 0.33 + i * 0.05), 8));
      K.show(single, P(K, t, d, 0.56));
      K.show(qs[0], P(K, t, d, 0.74));
      K.show(qs[1], P(K, t, d, 0.83));
      K.show(m11, P(K, t, d, 0.9), 8);
    };
  };

  // ---------------------------------------------------------------- s02
  S.loss_vs_task = (g, K) => {
    const h = heading(g, K, "Loss vs a task metric");
    const sub = K.text(g, 80, 146, "M5's system prompt and its 50 test sentences, two models:", { "font-size": 22, fill: K.color.muted });
    const W = 560;
    const X = 400;
    const ppl = K.el(g, "g", {});
    K.text(ppl, 80, 200, "Perplexity on the reference rewrites", { "font-size": 24, "font-weight": 700 });
    K.text(ppl, 560, 200, "e to the loss: lower = less surprised", { "font-size": 18, fill: K.color.muted });
    const pRows = [["Qwen2.5-1.5B-Instruct", 3.45, K.color.cobalt], ["Qwen2.5-0.5B-Instruct", 4.66, K.color.amber]].map(([who, v, color], i) => {
      const r = K.el(g, "g", {});
      const y = 220 + i * 46;
      K.text(r, 80, y + 26, who, { "font-size": 19, "font-family": K.color.mono });
      bar(r, K, X, y, W, v / 5, color, v.toFixed(2), { h: 32, size: 26 });
      return r;
    });
    const third = K.text(g, 1200, 330, "the 0.5B: about a third higher", { "font-size": 18, fill: K.color.muted, "text-anchor": "end" });
    const chrf = K.el(g, "g", {});
    K.text(chrf, 80, 384, "chrF of the rewrites each one wrote", { "font-size": 24, "font-weight": 700 });
    K.text(chrf, 560, 384, "0 to 100: higher = closer to the reference", { "font-size": 18, fill: K.color.muted });
    const cRows = [["Qwen2.5-1.5B-Instruct", 55.2, K.color.cobalt], ["Qwen2.5-0.5B-Instruct", 54.0, K.color.amber]].map(([who, v, color], i) => {
      const r = K.el(g, "g", {});
      const y = 404 + i * 46;
      K.text(r, 80, y + 26, who, { "font-size": 19, "font-family": K.color.mono });
      bar(r, K, X, y, W, v / 100, color, v.toFixed(1), { h: 32, size: 26 });
      return r;
    });
    const apart = K.text(g, 1200, 514, "about a point apart", { "font-size": 18, fill: K.color.muted, "text-anchor": "end" });
    const left = K.el(g, "g", {});
    K.el(left, "rect", { x: 80, y: 552, width: 550, height: 130, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(left, 106, 594, "Loss", { "font-size": 26, "font-weight": 700 });
    K.text(left, 106, 630, "scores the reference answer", { "font-size": 22 });
    mono(left, K, 106, 664, [["how likely is the reference?", K.color.muted]], 18);
    const right = K.el(g, "g", {});
    K.el(right, "rect", { x: 650, y: 552, width: 550, height: 130, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(right, 676, 594, "A task metric", { "font-size": 26, "font-weight": 700, fill: K.color.cobalt });
    K.text(right, 676, 630, "scores the model's own reply", { "font-size": 22 });
    mono(right, K, 676, 664, [["how good is what it wrote?", K.color.muted]], 18);
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.08));
      K.show(ppl, P(K, t, d, 0.16));
      K.show(pRows[0], P(K, t, d, 0.22), 6);
      K.show(pRows[1], P(K, t, d, 0.44), 6);
      K.show(third, P(K, t, d, 0.5));
      K.show(chrf, P(K, t, d, 0.54));
      K.show(cRows[0], P(K, t, d, 0.6), 6);
      K.show(cRows[1], P(K, t, d, 0.68), 6);
      K.show(apart, P(K, t, d, 0.74));
      K.show(left, P(K, t, d, 0.8), 8);
      K.show(right, P(K, t, d, 0.89), 8);
    };
  };

  // ---------------------------------------------------------------- s03
  S.code_metrics = (g, K) => {
    const h = heading(g, K, "Metrics checked by code");
    const sub = K.text(g, 80, 146, "Qwen2.5-1.5B-Instruct on M5's 10 general questions. Two rules:", { "font-size": 22, fill: K.color.muted });
    const scores = [["exact match", 5, K.color.amber], ["contains the answer", 10, K.color.moss]].map(([name, n, color], i) => {
      const r = K.el(g, "g", {});
      const y = 172 + i * 56;
      K.text(r, 80, y + 32, name, { "font-size": 24, "font-weight": 600 });
      const dots = Array.from({ length: 10 }, (_, k) => K.el(r, "circle", {
        cx: 400 + k * 40, cy: y + 24, r: 15, fill: k < n ? color : "none", stroke: k < n ? color : K.color.muted, "stroke-width": 2,
      }));
      K.text(r, 820, y + 34, `${n}/10`, { "font-size": 30, "font-weight": 700, "font-family": K.color.mono, fill: color });
      return { r, dots };
    });
    const same = K.text(g, 960, 228, "the same replies", { "font-size": 22, fill: K.color.muted, "font-weight": 600 });
    // one question, worked through
    const card = K.el(g, "g", {});
    K.el(card, "rect", { x: 80, y: 300, width: 1120, height: 160, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    mono(card, K, 104, 338, [["question  ", K.color.muted], ["What is the capital of France? Answer in one word.", K.color.ink]], 19);
    mono(card, K, 104, 372, [["expected  ", K.color.muted], ["paris", K.color.ink, true]], 19);
    mono(card, K, 104, 406, [["reply     ", K.color.muted], ["The capital of France is Paris.", K.color.cobalt, true]], 19);
    mono(card, K, 104, 440, [["normalized", K.color.muted], ["  capital of france is paris", K.color.ink]], 19);
    const verdicts = K.el(g, "g", {});
    mono(verdicts, K, 820, 406, [["exact:    ", K.color.muted], ["✗ no", K.color.rose, true]], 22);
    mono(verdicts, K, 820, 440, [["contains: ", K.color.muted], ["✓ yes", K.color.moss, true]], 22);
    // the shape check
    const re = K.el(g, "g", {});
    K.el(re, "rect", { x: 80, y: 486, width: 1120, height: 196, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(re, 104, 524, "A rule for the reply's shape: a regular expression", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    mono(re, K, 104, 562, [["^(sure|certainly|of course|okay|ok|here's|here is|here are)\\b", K.color.ink, true], ["   ignore case", K.color.muted]], 18);
    const ex = [
      ["Send the report by Friday.", "one clean rewrite", K.color.moss],
      ["Sure, here's the rewrite: Send the report by Friday.", "caught", K.color.rose],
    ].map(([s, v, color], i) => {
      const r = K.el(g, "g", {});
      const y = 610 + i * 40;
      mono(r, K, 104, y, [[`"${s}"`, K.color.ink]], 18);
      mono(r, K, 860, y, [["→ ", K.color.muted], [v, color, true]], 18);
      return r;
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.1));
      scores.forEach((s, i) => {
        const a = i === 0 ? 0.2 : 0.31;
        K.show(s.r, P(K, t, d, a));
        s.dots.forEach((dot, k) => { dot.style.opacity = P(K, t, d, a + k * 0.008, 0.02); });
      });
      K.show(same, P(K, t, d, 0.43));
      K.show(card, P(K, t, d, 0.5), 8);
      K.show(verdicts, P(K, t, d, 0.62));
      K.show(re, P(K, t, d, 0.72), 8);
      K.show(ex[0], P(K, t, d, 0.8));
      K.show(ex[1], P(K, t, d, 0.9));
    };
  };

  // ---------------------------------------------------------------- s04
  S.mmlu = (g, K) => {
    const h = heading(g, K, "A regression suite: did it forget?");
    const top = K.text(g, 80, 146, "Catastrophic forgetting: tuning on a narrow task damages what the model knew.", { "font-size": 22, fill: K.color.muted });
    // 285 questions: 57 subjects (columns) by 5 (rows)
    const grid = K.el(g, "g", {});
    const cells = [];
    for (let s = 0; s < 57; s++) {
      for (let q = 0; q < 5; q++) {
        cells.push(K.el(grid, "rect", { x: 80 + s * 19.6, y: 166 + q * 15, width: 16, height: 12, rx: 2, fill: K.color.cobalt, opacity: 0.35 + 0.5 * rnd(s * 5 + q) }));
      }
    }
    const gridLabel = K.el(g, "g", {});
    K.text(gridLabel, 80, 266, "285 MMLU questions:", { "font-size": 22, "font-weight": 700 });
    K.text(gridLabel, 322, 266, "5 from each of 57 subjects, from algebra to law", { "font-size": 22 });
    // the prompt, as plain text
    const prompt = K.el(g, "g", {});
    K.el(prompt, "rect", { x: 80, y: 286, width: 560, height: 196, rx: 12, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    [
      [["Answer with the letter of the", K.color.muted]],
      [["correct choice only.", K.color.muted]],
      [["Use mental math to solve 8y = 56.", K.color.ink]],
      [["A. 6   B. 7   C. 8   D. 9", K.color.ink]],
      [["Answer:", K.color.cobalt, true]],
    ].forEach((pieces, i) => mono(prompt, K, 100, 322 + i * 34, pieces, 19));
    const next = K.el(g, "g", {});
    K.text(next, 680, 316, "the next token, scored (no generating):", { "font-size": 20, "font-weight": 600 });
    // a picture of the four letters' probabilities, not measured values
    const letters = [[" A", 0.08], [" B", 0.82], [" C", 0.05], [" D", 0.03]].map(([L, v], i) => {
      const r = K.el(g, "g", {});
      const y = 330 + i * 31;
      mono(r, K, 690, y + 21, [[`"${L}"`, i === 1 ? K.color.moss : K.color.ink, i === 1]], 19);
      K.el(r, "rect", { x: 770, y: y + 4, width: Math.max(4, 300 * v), height: 22, rx: 4, fill: i === 1 ? K.color.moss : K.color.line });
      return r;
    });
    const pick = K.text(g, 1090, 393, "pick: B", { "font-size": 22, "font-weight": 700, fill: K.color.moss });
    const one = K.text(g, 680, 474, "One forward pass per question, nothing to parse.", { "font-size": 19, fill: K.color.muted });
    // chat template vs plain text, the base model on all 285
    const how = K.text(g, 80, 530, "How you ask matters: the base model, Qwen2.5-1.5B", { "font-size": 22, "font-weight": 700 });
    const ways = [
      ["in the chat template", 3, 21, K.color.rose, "chance"],
      ["as plain text", 95, 63, K.color.moss, ""],
    ].map(([name, mass, acc, color, note], i) => {
      const r = K.el(g, "g", {});
      const y = 552 + i * 70;
      K.el(r, "rect", { x: 80, y, width: 1120, height: 60, rx: 10, fill: K.color.paper, stroke: color, "stroke-width": 2 });
      K.text(r, 100, y + 38, name, { "font-size": 22, "font-weight": 600 });
      K.text(r, 380, y + 38, "on the letters", { "font-size": 18, fill: K.color.muted });
      K.el(r, "rect", { x: 510, y: y + 20, width: 200, height: 20, rx: 4, fill: K.color.line, opacity: 0.5 });
      K.el(r, "rect", { x: 510, y: y + 20, width: Math.max(4, 2 * mass), height: 20, rx: 4, fill: color });
      K.text(r, 724, y + 39, `${mass}%`, { "font-size": 24, "font-weight": 700, "font-family": K.color.mono, fill: color });
      K.text(r, 830, y + 38, "right", { "font-size": 18, fill: K.color.muted });
      K.text(r, 890, y + 40, `${acc}%`, { "font-size": 28, "font-weight": 700, "font-family": K.color.mono, fill: color });
      if (note) K.text(r, 980, y + 38, `${note} (25%)`, { "font-size": 18, fill: K.color.muted });
      return r;
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(top, P(K, t, d, 0.04));
      cells.forEach((c, i) => { c.style.opacity = P(K, t, d, 0.17 + (i / 285) * 0.12, 0.02) * (0.35 + 0.5 * rnd(i)); });
      K.show(gridLabel, P(K, t, d, 0.2));
      K.show(prompt, P(K, t, d, 0.36), 8);
      K.show(next, P(K, t, d, 0.41));
      letters.forEach((r, i) => K.show(r, P(K, t, d, 0.43 + i * 0.015, 0.03)));
      K.show(pick, P(K, t, d, 0.49));
      K.show(one, P(K, t, d, 0.51));
      K.show(how, P(K, t, d, 0.58));
      K.show(ways[0], P(K, t, d, 0.63), 6);
      K.show(ways[1], P(K, t, d, 0.86), 6);
    };
  };

  // ---------------------------------------------------------------- s05
  S.noise = (g, K) => {
    const h = heading(g, K, "Noise: how much could the score move?");
    const sub = K.text(g, 80, 146, "Qwen2.5-1.5B-Instruct's chrF, two random halves of the same 50 sentences:", { "font-size": 22, fill: K.color.muted });
    // 50 sentences, each put in half A or half B (a picture of the split)
    const order = Array.from({ length: 50 }, (_, k) => k).sort((a, b) => rnd(a + 3) - rnd(b + 3));
    const inA = new Set(order.slice(0, 25));
    const dots = Array.from({ length: 50 }, (_, k) => K.el(g, "circle", { cx: 96 + k * 22.4, cy: 176, r: 8, fill: K.color.line }));
    const halves = [["half A", 58.5, K.color.cobalt, 80], ["half B", 51.9, K.color.amber, 380]].map(([name, v, color, x]) => {
      const r = K.el(g, "g", {});
      K.el(r, "rect", { x, y: 200, width: 270, height: 60, rx: 12, fill: K.color.paper, stroke: color, "stroke-width": 2 });
      K.text(r, x + 20, 239, name, { "font-size": 22, fill: color, "font-weight": 600 });
      K.text(r, x + 250, 241, v.toFixed(1), { "font-size": 30, "font-weight": 700, "font-family": K.color.mono, "text-anchor": "end" });
      return r;
    });
    const apart = K.el(g, "g", {});
    K.text(apart, 690, 241, "6.6 apart", { "font-size": 30, "font-weight": 700, fill: K.color.rose });
    K.text(apart, 850, 240, "from luck alone", { "font-size": 22, fill: K.color.muted });
    // the bootstrap
    const boot = K.el(g, "g", {});
    K.text(boot, 80, 310, "The bootstrap:", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    K.text(boot, 270, 310, "draw 50 with replacement, take the mean, repeat 1,000 times", { "font-size": 22 });
    // one draw: how many times each sentence was picked (a picture, 0 to 3 times)
    const draw = K.el(g, "g", {});
    const picks = Array.from({ length: 50 }, (_, k) => [0, 1, 1, 1, 2, 3][Math.floor(rnd(k + 40) * 6)]);
    picks.forEach((n, k) => {
      if (!n) K.el(draw, "circle", { cx: 96 + k * 22.4, cy: 380, r: 6, fill: "none", stroke: K.color.line, "stroke-width": 1.5 });
      for (let j = 0; j < n; j++) K.el(draw, "circle", { cx: 96 + k * 22.4, cy: 380 - j * 14, r: 6, fill: K.color.cobalt });
    });
    K.text(draw, 1200, 412, "one draw: some sentences twice, some not at all", { "font-size": 17, fill: K.color.muted, "text-anchor": "end" });
    // the 1,000 means: a histogram shaped by the measured interval (51.3 to 59.1, centre 55.2)
    const X = (v) => 260 + ((v - 48) / 14) * 760;
    const bins = [];
    for (let v = 48; v < 62; v += 0.5) {
      const c = v + 0.25;
      const hgt = 110 * Math.exp(-((c - 55.2) ** 2) / (2 * 2.0 ** 2));
      bins.push({ c, node: K.el(g, "rect", { x: X(v) + 1, y: 580 - hgt, width: X(v + 0.5) - X(v) - 2, height: hgt, fill: c >= 51.3 && c <= 59.1 ? K.color.cobalt : K.color.line }) });
    }
    const axis = K.el(g, "g", {});
    K.el(axis, "line", { x1: X(48), y1: 581, x2: X(62), y2: 581, stroke: K.color.muted, "stroke-width": 2 });
    K.text(axis, 80, 520, "1,000 means", { "font-size": 20, fill: K.color.muted });
    const ci = K.el(g, "g", {});
    K.el(ci, "line", { x1: X(51.3), y1: 600, x2: X(59.1), y2: 600, stroke: K.color.cobalt, "stroke-width": 5 });
    [51.3, 59.1].forEach((v) => {
      K.el(ci, "line", { x1: X(v), y1: 590, x2: X(v), y2: 610, stroke: K.color.cobalt, "stroke-width": 3 });
      K.text(ci, X(v), 634, v.toFixed(1), { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, "text-anchor": "middle", fill: K.color.cobalt });
    });
    K.el(ci, "circle", { cx: X(55.2), cy: 600, r: 8, fill: K.color.ink });
    K.text(ci, X(55.2), 634, "55.2", { "font-size": 26, "font-weight": 700, "font-family": K.color.mono, "text-anchor": "middle" });
    K.text(ci, 1040, 606, "the middle 95%:", { "font-size": 18, fill: K.color.muted });
    K.text(ci, 1040, 630, "the interval", { "font-size": 18, fill: K.color.muted });
    const wide = K.el(g, "g", {});
    K.el(wide, "line", { x1: X(48) - 120, y1: 676, x2: X(62) + 120, y2: 676, stroke: K.color.amber, "stroke-width": 4, "stroke-dasharray": "10 8" });
    K.text(wide, 640, 702, "on 10 sentences: much wider", { "font-size": 20, "font-weight": 700, fill: K.color.amber, "text-anchor": "middle" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.02));
      const split = P(K, t, d, 0.1, 0.05);
      dots.forEach((dot, k) => {
        dot.style.opacity = P(K, t, d, 0.03 + k * 0.001, 0.03);
        dot.setAttribute("fill", split > 0.5 ? (inA.has(k) ? K.color.cobalt : K.color.amber) : K.color.line);
      });
      K.show(halves[0], P(K, t, d, 0.16), 6);
      K.show(halves[1], P(K, t, d, 0.21), 6);
      K.show(apart, P(K, t, d, 0.27));
      K.show(boot, P(K, t, d, 0.35));
      K.show(draw, P(K, t, d, 0.48));
      K.show(axis, P(K, t, d, 0.56));
      bins.forEach((b, i) => { b.node.style.opacity = P(K, t, d, 0.57 + i * 0.002, 0.04); });
      // the bars grow as the draws pile up
      const grow = K.clamp((t / d - 0.57) / 0.08);
      bins.forEach((b) => { b.node.setAttribute("transform", `translate(0 ${580 * (1 - grow)}) scale(1 ${grow || 0.0001})`); });
      K.show(ci, P(K, t, d, 0.72));
      K.show(wide, P(K, t, d, 0.92));
    };
  };

  // ---------------------------------------------------------------- s06
  S.paired = (g, K) => {
    const h = heading(g, K, "Paired comparisons");
    const sub = K.text(g, 80, 146, "Both models answered the same sentences, so compare them sentence by sentence.", { "font-size": 22, fill: K.color.muted });
    // a picture of pairing: per sentence, both models' chrF, joined; hard sentences are hard for both
    const pairs = K.el(g, "g", {});
    for (let k = 0; k < 25; k++) {
      const base = 236 - rnd(k + 11) * 70;
      const a = base - 4 - rnd(k + 60) * 10;
      const b = base + 4 + rnd(k + 90) * 10;
      const x = 120 + k * 44;
      K.el(pairs, "line", { x1: x, y1: a, x2: x, y2: b, stroke: K.color.muted, "stroke-width": 2 });
      K.el(pairs, "circle", { cx: x, cy: a, r: 6, fill: K.color.cobalt });
      K.el(pairs, "circle", { cx: x, cy: b, r: 6, fill: K.color.amber });
    }
    K.el(pairs, "circle", { cx: 1010, cy: 264, r: 6, fill: K.color.cobalt });
    K.text(pairs, 1022, 270, "1.5B", { "font-size": 17 });
    K.el(pairs, "circle", { cx: 1110, cy: 264, r: 6, fill: K.color.amber });
    K.text(pairs, 1122, 270, "0.5B", { "font-size": 17 });
    K.text(pairs, 120, 270, "one line per sentence", { "font-size": 17, fill: K.color.muted });
    // the intervals of the difference in chrF
    const X = (v) => 470 + ((v + 6) / 18) * 700;
    const axis = K.el(g, "g", {});
    K.el(axis, "line", { x1: X(0), y1: 300, x2: X(0), y2: 610, stroke: K.color.muted, "stroke-width": 2, "stroke-dasharray": "6 6" });
    K.el(axis, "line", { x1: X(-6), y1: 620, x2: X(12), y2: 620, stroke: K.color.muted, "stroke-width": 2 });
    [-4, 0, 4, 8, 12].forEach((v) => K.text(axis, X(v), 648, v > 0 ? `+${v}` : String(v), { "font-size": 18, "text-anchor": "middle", fill: K.color.muted, "font-family": K.color.mono }));
    K.text(axis, X(3), 680, "difference in chrF", { "font-size": 18, "text-anchor": "middle", fill: K.color.muted });
    const fmt = (v) => (v > 0 ? `+${v.toFixed(1)}` : v < 0 ? `−${Math.abs(v).toFixed(1)}` : "0");
    const rows = [
      ["1.5B vs 0.5B", "resampled separately", 1.3, -4.0, 6.7, K.color.muted, 330],
      ["1.5B vs 0.5B", "paired", 1.3, -2.0, 4.3, K.color.amber, 430],
      ["M7 vs its start", "paired", 6.9, 3.3, 10.4, K.color.moss, 540],
    ].map(([name, how, v, lo, hi, color, y]) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, y + 6, name, { "font-size": 22, "font-weight": 700 });
      K.text(r, 80, y + 34, how, { "font-size": 18, fill: K.color.muted });
      K.el(r, "line", { x1: X(lo), y1: y + 14, x2: X(hi), y2: y + 14, stroke: color, "stroke-width": 6, "stroke-linecap": "round" });
      K.el(r, "circle", { cx: X(v), cy: y + 14, r: 9, fill: K.color.ink });
      // the label starts right of the 0 line, so the line never runs through it
      K.text(r, Math.max(X(lo), X(0) + 14), y - 6, `${fmt(v)}  (${fmt(lo)} to ${fmt(hi)})`, {
        "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: color === K.color.muted ? K.color.ink : color,
      });
      return r;
    });
    const narrower = K.text(g, 80, 494, "narrower, but includes 0: can't tell them apart", { "font-size": 18, "font-weight": 700, fill: K.color.amber });
    const real = K.text(g, 80, 604, "leaves out 0: real", { "font-size": 18, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.02));
      K.show(pairs, P(K, t, d, 0.06));
      K.show(axis, P(K, t, d, 0.2));
      K.show(rows[0], P(K, t, d, 0.26), 6);
      K.show(rows[1], P(K, t, d, 0.45), 6);
      K.show(narrower, P(K, t, d, 0.62));
      K.show(rows[2], P(K, t, d, 0.75), 6);
      K.show(real, P(K, t, d, 0.95));
    };
  };

  // ---------------------------------------------------------------- s07
  S.judge = (g, K) => {
    const h = heading(g, K, "An LLM judge");
    const limit = K.text(g, 80, 146, "chrF only rewards sharing characters with the reference. So ask a model:", { "font-size": 22, fill: K.color.muted });
    const who = K.el(g, "g", {});
    K.el(who, "rect", { x: 80, y: 172, width: 1120, height: 60, rx: 12, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(who, 104, 210, "The judge:", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    K.text(who, 230, 210, "your untuned 4-bit Qwen2.5-7B-Instruct, from M8", { "font-size": 22, "font-weight": 600 });
    const prompt = K.el(g, "g", {});
    K.el(prompt, "rect", { x: 80, y: 250, width: 1120, height: 208, rx: 12, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    const lines = [
      [["Original: ", K.color.muted, true], ["Our goal is to operationalize the new sales playbook across all", K.color.ink]],
      [["          twelve regional offices by the end of Q2.", K.color.ink]],
      [["Rewrite 1: ", K.color.cobalt, true], ["(one model's rewrite)", K.color.muted]],
      [["Rewrite 2: ", K.color.amber, true], ["(the other model's rewrite)", K.color.muted]],
      [["Which rewrite keeps the meaning of the original in plainer English?", K.color.ink]],
      [["Answer with only 1, 2, or tie.", K.color.ink, true]],
    ].map((pieces, i) => mono(prompt, K, 104, 286 + i * 30 + (i >= 4 ? 8 : 0), pieces, 18));
    const ans = ["1", "2", "tie"].map((s, i) => box(g, K, 80 + i * 110, 474, 90, 50, s, { mono: true, size: 24, stroke: K.color.cobalt }).b);
    const ansLabel = K.text(g, 420, 507, "the judge answers one of three", { "font-size": 20, fill: K.color.muted });
    const parse = K.el(g, "g", {});
    K.el(parse, "rect", { x: 80, y: 544, width: 1120, height: 146, rx: 12, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    mono(parse, K, 104, 576, [["parse_verdict(text)", K.color.cobalt, true], ["  reads what judges really write:", K.color.muted]], 19);
    const ex = [
      ['"**1**"', "1", K.color.moss],
      ['"Answer: 2."', "2", K.color.moss],
      ['"Tie"', "tie", K.color.moss],
      ['"1 or 2"', "None: unclear", K.color.rose],
    ].map(([s, v, color], i) => {
      const r = K.el(g, "g", {});
      const x = i < 2 ? 104 : 660;
      const y = 618 + (i % 2) * 40;
      mono(r, K, x, y, [[s, K.color.ink], ["  →  ", K.color.muted], [v, color, true]], 20);
      return r;
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(limit, P(K, t, d, 0.03));
      K.show(who, P(K, t, d, 0.38), 8);
      K.show(prompt, P(K, t, d, 0.5), 8);
      lines.forEach((l, i) => { l.style.opacity = P(K, t, d, [0.52, 0.52, 0.59, 0.63, 0.66, 0.66][i], 0.03); });
      ans.forEach((a, i) => K.show(a, P(K, t, d, 0.68 + i * 0.03, 0.03), 6));
      K.show(ansLabel, P(K, t, d, 0.74));
      K.show(parse, P(K, t, d, 0.77), 8);
      ex.forEach((r, i) => K.show(r, P(K, t, d, 0.8 + i * 0.04, 0.03)));
    };
  };

  // ---------------------------------------------------------------- s08
  S.bias = (g, K) => {
    const h = heading(g, K, "Judge bias");
    // the swap
    const swap = K.el(g, "g", {});
    K.text(swap, 80, 146, "Ask twice, with the rewrites swapped:", { "font-size": 22, "font-weight": 700 });
    const orders = [["order 1", "A", "B"], ["order 2", "B", "A"]].map(([name, first, second], i) => {
      const r = K.el(g, "g", {});
      const y = 166 + i * 56;
      K.text(r, 80, y + 32, name, { "font-size": 20, fill: K.color.muted });
      mono(r, K, 180, y + 32, [["1: ", K.color.muted], [`rewrite ${first}`, first === "A" ? K.color.cobalt : K.color.amber, true], ["   2: ", K.color.muted], [`rewrite ${second}`, second === "A" ? K.color.cobalt : K.color.amber, true]], 19);
      return r;
    });
    const rule = K.el(g, "g", {});
    K.el(rule, "rect", { x: 80, y: 290, width: 560, height: 96, rx: 12, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    mono(rule, K, 100, 326, [["1 then 2", K.color.ink, true], ["  →  A wins", K.color.cobalt, true]], 19);
    mono(rule, K, 100, 362, [["anything else", K.color.ink, true], ["  →  tie", K.color.muted, true]], 19);
    K.text(rule, 380, 326, "(2 then 1: B wins)", { "font-size": 17, fill: K.color.muted });
    // how often it picked the same position both times, per pair
    const pos = K.el(g, "g", {});
    K.text(pos, 700, 146, "picked the same position both times", { "font-size": 20, "font-weight": 700 });
    const posRows = [["m7 vs instruct-1.5b", 40], ["m10 vs base-1.5b", 74], ["m8 vs q4-7b", 42]].map(([name, v], i) => {
      const r = K.el(g, "g", {});
      const y = 166 + i * 62;
      K.text(r, 700, y + 18, name, { "font-size": 17, "font-family": K.color.mono, fill: K.color.muted });
      bar(r, K, 700, y + 26, 380, v / 100, K.color.rose, `${v}%`, { h: 22, size: 22 });
      return r;
    });
    // self-preference
    const self = K.el(g, "g", {});
    K.el(self, "rect", { x: 80, y: 416, width: 1120, height: 270, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(self, 104, 456, "Self-preference: M8 vs the untuned 7B, which is also the judge", { "font-size": 22, "font-weight": 700 });
    const chrf = K.el(g, "g", {});
    K.text(chrf, 104, 504, "chrF says", { "font-size": 20, fill: K.color.muted });
    mono(chrf, K, 260, 504, [["M8 +6.3", K.color.moss, true], ["  (+2.6 to +9.7)", K.color.muted]], 22);
    const votes = K.el(g, "g", {});
    K.text(votes, 104, 552, "the judge says", { "font-size": 20, fill: K.color.muted });
    const VW = 900 / 50;
    [["M8", 8, K.color.moss], ["tie", 22, K.color.line], ["its own", 20, K.color.rose]].reduce((x, [name, n, color]) => {
      K.el(votes, "rect", { x, y: 568, width: n * VW - 3, height: 40, rx: 5, fill: color });
      K.text(votes, x + (n * VW) / 2, 596, `${name} ${n}`, { "font-size": 20, "font-weight": 700, "text-anchor": "middle", fill: color === K.color.line ? K.color.ink : K.color.paper });
      return x + n * VW;
    }, 260);
    const check = K.text(g, 104, 656, "Check a judge against yourself: grade a sample, then compare.", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(swap, P(K, t, d, 0.03));
      K.show(orders[0], P(K, t, d, 0.05), 6);
      K.show(orders[1], P(K, t, d, 0.08), 6);
      K.show(pos, P(K, t, d, 0.13));
      posRows.forEach((r, i) => K.show(r, P(K, t, d, 0.16 + i * 0.04), 6));
      K.show(rule, P(K, t, d, 0.33), 8);
      K.show(self, P(K, t, d, 0.51), 8);
      K.show(chrf, P(K, t, d, 0.58));
      K.show(votes, P(K, t, d, 0.74));
      K.show(check, P(K, t, d, 0.93));
    };
  };

  // ---------------------------------------------------------------- s09
  S.report = (g, K) => {
    const h = heading(g, K, "The report: six models, three pairs");
    const X = (v) => 330 + ((v - 20) / 55) * 470;
    const head = K.el(g, "g", {});
    K.text(head, 330, 142, "chrF, with its 95% interval", { "font-size": 18, fill: K.color.muted, "font-weight": 600 });
    K.text(head, 880, 142, "MMLU", { "font-size": 18, fill: K.color.muted, "font-weight": 600 });
    [20, 40, 60].forEach((v) => K.text(head, X(v), 164, String(v), { "font-size": 15, fill: K.color.muted, "text-anchor": "middle", "font-family": K.color.mono }));
    const pairs = [
      [["instruct-1.5b", 55.2, 51.3, 59.1, "62% (57–68%)"], ["m7", 62.1, 58.2, 65.8, "62% (57–68%)"], "+6.9 (+3.3 to +10.4)", "+0.0 pts (−1.8 to +1.8)"],
      [["base-1.5b", 26.0, 23.2, 29.0, "63% (58–69%)"], ["m10", 60.7, 56.9, 64.4, "63% (57–69%)"], "+34.7 (+30.6 to +38.5)", "+0.0 pts (−3.5 to +3.5)"],
      [["q4-7b", 59.8, 55.9, 63.4, "73% (68–78%)"], ["m8", 66.1, 61.5, 70.5, "74% (68–79%)"], "+6.3 (+2.6 to +9.7)", "+0.7 pts (−1.4 to +2.8)"],
    ].map(([start, tuned, dChrf, dMmlu], p) => {
      const y0 = 176 + p * 128;
      const blk = K.el(g, "g", {});
      K.el(blk, "rect", { x: 80, y: y0, width: 1120, height: 116, rx: 12, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
      const rows = [start, tuned].map(([name, v, lo, hi, mmlu], i) => {
        const y = y0 + 28 + i * 34;
        const color = i ? K.color.moss : K.color.muted;
        const r = K.el(g, "g", {});
        K.text(r, 100, y + 6, name, { "font-size": 20, "font-weight": i ? 700 : 400, "font-family": K.color.mono });
        K.el(r, "line", { x1: X(lo), y1: y, x2: X(hi), y2: y, stroke: color, "stroke-width": 5, "stroke-linecap": "round" });
        K.el(r, "circle", { cx: X(v), cy: y, r: 7, fill: i ? K.color.moss : K.color.ink });
        K.text(r, X(hi) + 14, y + 7, v.toFixed(1), { "font-size": 20, "font-weight": 700, "font-family": K.color.mono });
        K.text(r, 880, y + 7, mmlu, { "font-size": 20, "font-family": K.color.mono });
        return r;
      });
      const diff = K.el(g, "g", {});
      const y = y0 + 102;
      K.text(diff, 100, y, "difference", { "font-size": 16, fill: K.color.muted });
      mono(diff, K, 330, y, [[dChrf, K.color.moss, true], ["  leaves out 0", K.color.moss]], 17);
      mono(diff, K, 880, y, [[dMmlu, K.color.ink, true]], 17);
      return { blk, rows, diff };
    });
    const reg = K.el(g, "g", {});
    K.el(reg, "rect", { x: 80, y: 572, width: 550, height: 110, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(reg, 104, 608, "regression score", { "font-size": 20, fill: K.color.muted });
    K.text(reg, 300, 610, "1.003", { "font-size": 34, "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt });
    K.text(reg, 104, 640, "no MMLU difference leaves out 0:", { "font-size": 19 });
    K.text(reg, 104, 666, "no measurable forgetting", { "font-size": 19, "font-weight": 700 });
    const cmd = K.el(g, "g", {});
    K.el(cmd, "rect", { x: 650, y: 572, width: 550, height: 110, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(cmd, 674, 612, "one command, about 3 minutes", { "font-size": 20, "font-weight": 700 });
    mono(cmd, K, 674, 648, [["uv run python modules/", K.color.ink]], 17);
    mono(cmd, K, 674, 672, [["  m11_evaluation/report.py", K.color.ink]], 17);
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(head, P(K, t, d, 0.04));
      const at = [0.21, 0.38, 0.47];
      pairs.forEach((p, i) => {
        K.show(p.blk, P(K, t, d, 0.04 + i * 0.03), 6);
        K.show(p.rows[0], P(K, t, d, 0.06 + i * 0.03), 6);
        K.show(p.rows[1], P(K, t, d, at[i]), 6);
        K.show(p.diff, P(K, t, d, i === 2 ? 0.6 : at[i] + 0.06));
      });
      K.show(reg, P(K, t, d, 0.7), 8);
      K.show(cmd, P(K, t, d, 0.91), 8);
    };
  };

  // ---------------------------------------------------------------- s10
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const items = [
      "1. normalize, exact_match, contains_match",
      "2. is_single_rewrite",
      "3. mmlu_prompt",
      "4. pick_letter",
      "5. judge_prompt, parse_verdict",
      "6. combine_orders",
      "7. bootstrap_ci",
      "8. paired_difference",
      "six questions in answers.toml",
      "report.py: about 3 min",
      "make check M=11",
    ];
    const rows = items.map((s, i) => {
      const left = i < 8;
      const r = K.el(g, "g", { transform: `translate(${left ? 80 : 760} ${left ? 128 + i * 44 : 128 + (i - 8) * 54})` });
      const bx = K.el(r, "rect", { width: 30, height: 30, rx: 7, fill: "none", stroke: K.color.muted, "stroke-width": 2 });
      const tick = K.text(r, 15, 25, "✓", { "font-size": 24, "text-anchor": "middle", fill: K.color.moss, "font-weight": 700 });
      K.text(r, 46, 23, s, { "font-size": 20, "font-family": K.color.mono });
      return { r, bx, tick };
    });
    const chk = K.el(g, "g", {});
    K.el(chk, "rect", { x: 80, y: 494, width: 1120, height: 190, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(chk, 110, 532, "The checkpoint: your latest report.py run, with your current code", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    const reqs = [
      "all six models and all three judged pairs",
      "all 285 MMLU questions, ≥ 50% of the probability on the letters",
      "every number inside its own interval, peak under 12 GB",
    ].map((s, i) => K.text(chk, 110, 572 + i * 34, s, { "font-size": 21 }));
    const win = K.text(chk, 1170, 670, "No model has to win.", { "font-size": 24, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    const starts = [0.06, 0.1, 0.16, 0.2, 0.27, 0.38, 0.43, 0.48, 0.56, 0.61, 0.68];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((row, i) => {
        K.show(row.r, P(K, t, d, starts[i], 0.04));
        const done = P(K, t, d, starts[i] + 0.04, 0.03);
        row.tick.style.opacity = done;
        row.bx.setAttribute("stroke", done > 0.5 ? K.color.moss : K.color.muted);
      });
      K.show(chk, P(K, t, d, 0.72), 10);
      reqs.forEach((r, i) => K.show(r, P(K, t, d, 0.74 + i * 0.02, 0.03)));
      K.show(win, P(K, t, d, 0.81));
    };
  };
})();
