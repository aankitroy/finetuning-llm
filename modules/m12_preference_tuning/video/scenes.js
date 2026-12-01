// M12's video: one drawing per scene in script.toml. Numbers come from the lesson's measured cells
// and the reference runs of train.py (data/reference_run.json, see the README).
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

  // a panel: rounded rect, optionally tinted
  function panel(g, K, x, y, w, h, { fill, stroke } = {}) {
    return K.el(g, "rect", { x, y, width: w, height: h, rx: 14, fill: fill || K.color.paper, stroke: stroke || K.color.line, "stroke-width": 2 });
  }

  // one line of monospace text made of [string, color, bold] pieces, spaces kept as they are
  function mono(g, K, x, y, pieces, size = 22) {
    const node = K.text(g, x, y, "", { "font-size": size, "font-family": K.color.mono, style: "white-space: pre" });
    pieces.forEach(([s, color, bold]) => K.el(node, "tspan", { fill: color || K.color.ink, ...(bold ? { "font-weight": 700 } : {}) }, s));
    return node;
  }

  // a horizontal bar on a track, its value just right of the bar
  function bar(g, K, x, y, w, frac, color, value, { h = 30, size = 24 } = {}) {
    const r = K.el(g, "g", {});
    K.el(r, "rect", { x, y, width: w, height: h, rx: 5, fill: K.color.line, opacity: 0.5 });
    K.el(r, "rect", { x, y, width: Math.max(3, w * frac), height: h, rx: 5, fill: color });
    K.text(r, x + Math.max(3, w * frac) + 12, y + h / 2 + size * 0.36, value, {
      "font-size": size, "font-weight": 700, "font-family": K.color.mono, fill: color,
    });
    return r;
  }

  // a right-pointing arrow from (x1, y) to (x2, y)
  function arrow(g, K, x1, x2, y, color) {
    const a = K.el(g, "g", {});
    K.el(a, "line", { x1, y1: y, x2: x2 - 8, y2: y, stroke: color || K.color.muted, "stroke-width": 3 });
    K.el(a, "path", { d: `M${x2} ${y} l-12 -8 v16 z`, fill: color || K.color.muted });
    return a;
  }

  // a downward arrow from (x, y1) to (x, y2)
  function down(g, K, x, y1, y2, color) {
    const a = K.el(g, "g", {});
    K.el(a, "line", { x1: x, y1, x2: x, y2: y2 - 8, stroke: color || K.color.muted, "stroke-width": 3 });
    K.el(a, "path", { d: `M${x} ${y2} l-8 -12 h16 z`, fill: color || K.color.muted });
    return a;
  }

  // a small deterministic "random" number in [0, 1) for item k
  const rnd = (k) => {
    const x = Math.sin(k * 12.9898 + 78.233) * 43758.5453;
    return x - Math.floor(x);
  };

  // a card standing for one rewrite: a few grey "lines of text" (a picture, not real text)
  function rewriteCard(g, K, x, y, w, h, label, k, color) {
    const c = K.el(g, "g", { transform: `translate(${x} ${y})` });
    K.el(c, "rect", { width: w, height: h, rx: 10, fill: K.color.paper, stroke: color || K.color.line, "stroke-width": 2 });
    K.text(c, 14, 26, label, { "font-size": 17, "font-weight": 600, fill: color || K.color.muted });
    for (let j = 0; j < 2; j++) {
      K.el(c, "rect", { x: 14, y: 40 + j * 18, width: (w - 28) * (0.55 + 0.45 * rnd(k * 7 + j)), height: 9, rx: 4, fill: K.color.line });
    }
    return c;
  }

  // one held-out pair from the reference run (data/reference_run.json, held_out_pairs[0])
  const PAIR = {
    prompt: ["The landlord is cognizant of the ongoing damp issue in your bathroom", "and has instructed a contractor to attend on Thursday."],
    chosen: "The landlord knows about the damp in your bathroom. A contractor will come on Thursday.",
    rejected: "The landlord knows about the wetness in your bathroom. A worker will arrive on Thursday to fix it.",
  };

  // ---------------------------------------------------------------- s01
  S.problem = (g, K) => {
    const h = heading(g, K, "One answer vs a better answer");
    // M10: one right answer per sentence
    const sft = K.el(g, "g", {});
    K.text(sft, 80, 150, "M10 (SFT) learned from one right answer per sentence:", { "font-size": 22, fill: K.color.muted });
    panel(sft, K, 80, 166, 1120, 96);
    mono(sft, K, 104, 202, [["user    ", K.color.muted], ["Our goal is to operationalize the new sales playbook ...", K.color.ink]], 18);
    mono(sft, K, 104, 240, [["write   ", K.color.muted], ["We want all twelve regional offices using the new sales playbook ...", K.color.moss, true]], 18);
    // its own rewrites: which is better?
    const many = K.text(g, 80, 310, "But its own rewrites of one sentence: many decent, a few bad.", { "font-size": 22, fill: K.color.muted });
    const cards = [0, 1, 2, 3].map((k) => rewriteCard(g, K, 80 + k * 210, 330, 190, 84, `rewrite ${k + 1}`, k + 1));
    const q = K.el(g, "g", {});
    K.text(q, 950, 372, "which is", { "font-size": 26, "font-weight": 700, fill: K.color.amber });
    K.text(q, 950, 404, "better?", { "font-size": 26, "font-weight": 700, fill: K.color.amber });
    // a preference pair
    const pair = K.el(g, "g", {});
    panel(pair, K, 80, 446, 1120, 240, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(pair, 104, 484, "A preference pair", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    const rows = [
      ["prompt", PAIR.prompt[0], K.color.muted, ""],
      ["", PAIR.prompt[1], K.color.muted, ""],
      ["chosen", PAIR.chosen, K.color.moss, "✓"],
      ["rejected", PAIR.rejected, K.color.rose, "✗"],
    ].map(([label, s, color, mark], i) => {
      const r = K.el(g, "g", {});
      const y = 526 + i * 38 + (i >= 2 ? 12 : 0);
      K.text(r, 104, y, label, { "font-size": 19, "font-weight": 700, fill: color });
      K.text(r, 214, y, s, { "font-size": 19, fill: i < 2 ? K.color.ink : color, ...(i >= 2 ? { "font-weight": 600 } : {}) });
      if (mark) K.text(r, 1176, y, mark, { "font-size": 24, "font-weight": 700, fill: color, "text-anchor": "end" });
      return r;
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sft, P(K, t, d, 0.04), 6);
      K.show(many, P(K, t, d, 0.32));
      cards.forEach((c, i) => K.show(c, P(K, t, d, 0.35 + i * 0.03), 8));
      K.show(q, P(K, t, d, 0.55));
      K.show(pair, P(K, t, d, 0.78), 8);
      K.show(rows[0], P(K, t, d, 0.84));
      K.show(rows[1], P(K, t, d, 0.84));
      K.show(rows[2], P(K, t, d, 0.88));
      K.show(rows[3], P(K, t, d, 0.93));
    };
  };

  // ---------------------------------------------------------------- s02
  S.rlhf = (g, K) => {
    const h = heading(g, K, "RLHF in brief, and DPO");
    const lab = K.el(g, "g", {});
    K.text(lab, 80, 146, "RLHF: reinforcement learning from human feedback", { "font-size": 24, "font-weight": 700 });
    const steps = [
      ["1. people pick", "the better of two replies"],
      ["2. a reward model", "learns to score like them"],
      ["3. PPO trains the model", "against the reward model"],
    ].map(([a, b], i) => {
      const s = K.el(g, "g", {});
      const x = 80 + i * 390;
      panel(s, K, x, 166, 340, 96);
      K.text(s, x + 20, 206, a, { "font-size": 22, "font-weight": 700 });
      K.text(s, x + 20, 240, b, { "font-size": 19, fill: K.color.muted });
      return s;
    });
    const arrows = [0, 1].map((i) => arrow(g, K, 424 + i * 390, 466 + i * 390, 214));
    // PPO writes during training; four models in memory
    const writes = K.el(g, "g", {});
    K.text(writes, 860, 296, "the model writes new replies", { "font-size": 19, fill: K.color.rose, "font-weight": 600 });
    K.text(writes, 860, 320, "during training: slow", { "font-size": 19, fill: K.color.rose, "font-weight": 600 });
    const mem = K.el(g, "g", {});
    K.text(mem, 80, 306, "four models in memory:", { "font-size": 20, fill: K.color.muted });
    const four = ["the model", "a frozen copy", "the reward model", "a value model"].map((s, i) => {
      const b = box(g, K, 80 + i * 186, 322, 172, 48, s, { stroke: K.color.rose, size: 17 });
      return b.b;
    });
    // DPO
    const dpo = K.el(g, "g", {});
    panel(dpo, K, 80, 410, 1120, 276, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(dpo, 104, 452, "DPO (2023): the same goal, from the pairs directly", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    const flow = K.el(g, "g", {});
    box(flow, K, 104, 480, 250, 64, "preference pairs", { size: 21 });
    arrow(flow, K, 362, 420, 512, K.color.cobalt);
    box(flow, K, 428, 480, 250, 64, "one loss", { size: 22, stroke: K.color.cobalt, ink: K.color.cobalt });
    arrow(flow, K, 686, 744, 512, K.color.cobalt);
    box(flow, K, 752, 480, 250, 64, "the model learns", { size: 21 });
    const nots = ["no reward model", "no writing during training"].map((s, i) => {
      const r = K.el(g, "g", {});
      const x = 104 + i * 420;
      K.text(r, x, 612, "✗", { "font-size": 26, "font-weight": 700, fill: K.color.rose });
      K.text(r, x + 34, 612, s, { "font-size": 22, "font-weight": 600 });
      return r;
    });
    const fixed = K.text(g, 104, 656, "It learns from fixed pairs with one loss.", { "font-size": 20, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(lab, P(K, t, d, 0.02));
      K.show(steps[0], P(K, t, d, 0.19), 6);
      K.show(arrows[0], P(K, t, d, 0.27));
      K.show(steps[1], P(K, t, d, 0.29), 6);
      K.show(arrows[1], P(K, t, d, 0.42));
      K.show(steps[2], P(K, t, d, 0.44), 6);
      K.show(writes, P(K, t, d, 0.53));
      K.show(mem, P(K, t, d, 0.62));
      four.forEach((b, i) => K.show(b, P(K, t, d, 0.63 + i * 0.015, 0.03), 6));
      K.show(dpo, P(K, t, d, 0.7), 8);
      K.show(flow, P(K, t, d, 0.79));
      K.show(nots[0], P(K, t, d, 0.88));
      K.show(nots[1], P(K, t, d, 0.92));
      K.show(fixed, P(K, t, d, 0.95));
    };
  };

  // ---------------------------------------------------------------- s03
  S.variety = (g, K) => {
    const h = heading(g, K, "Your model's own variety");
    const top = K.el(g, "g", {});
    box(top, K, 80, 140, 220, 84, "M10 model", { size: 24, stroke: K.color.cobalt, ink: K.color.cobalt });
    K.text(top, 318, 172, "temperature 0.7", { "font-size": 17, fill: K.color.muted });
    arrow(top, K, 316, 456, 190, K.color.cobalt);
    const cards = [0, 1, 2, 3].map((k) => rewriteCard(g, K, 470 + k * 184, 140, 170, 84, `rewrite ${k + 1}`, k + 11, K.color.cobalt));
    // 850 prompts: 700 for training, 150 held out (one square each)
    const cells = [];
    for (let k = 0; k < 850; k++) {
      const col = k % 50;
      const row = Math.floor(k / 50);
      cells.push(K.el(g, "rect", { x: 80 + col * 13, y: 262 + row * 12, width: 10, height: 9, rx: 2, fill: k < 700 ? K.color.cobalt : K.color.amber, opacity: 0 }));
    }
    const lTrain = K.el(g, "g", {});
    K.text(lTrain, 760, 300, "700", { "font-size": 40, "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt });
    K.text(lTrain, 860, 298, "training prompts", { "font-size": 22 });
    const lHeld = K.el(g, "g", {});
    K.text(lHeld, 760, 366, "150", { "font-size": 40, "font-weight": 700, "font-family": K.color.mono, fill: K.color.amber });
    K.text(lHeld, 860, 364, "held out", { "font-size": 22 });
    const times = K.text(g, 760, 446, "× 4 rewrites each", { "font-size": 22, fill: K.color.muted });
    // the score
    const card = K.el(g, "g", {});
    panel(card, K, 80, 486, 1120, 200, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(card, 104, 524, "A score checked by code ranks them:", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    const terms = [
      [["  chrF", K.color.ink, true], [" against the reference rewrite", K.color.ink]],
      [["− 10", K.color.rose, true], [" for each buzzword left", K.color.ink]],
      [["− 10", K.color.rose, true], [" if the Removed line is wrong", K.color.ink]],
      [["−100", K.color.rose, true], [" if it isn't in the format", K.color.ink]],
    ].map((pieces, i) => mono(g, K, i < 2 ? 104 : 664, 570 + (i % 2) * 50, pieces, 20)); // two columns
    const tie = K.text(g, 104, 664, "No person or model has to read the rewrites.", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(top, P(K, t, d, 0.1));
      cards.forEach((c, i) => K.show(c, P(K, t, d, 0.2 + i * 0.03), 8));
      cells.forEach((c, k) => {
        const a = k < 700 ? 0.33 + (k / 700) * 0.06 : 0.41 + ((k - 700) / 150) * 0.03;
        c.style.opacity = P(K, t, d, a, 0.02);
      });
      K.show(lTrain, P(K, t, d, 0.34));
      K.show(lHeld, P(K, t, d, 0.42));
      K.show(times, P(K, t, d, 0.45));
      K.show(card, P(K, t, d, 0.5), 8);
      [0.59, 0.69, 0.78, 0.88].forEach((a, i) => K.show(terms[i], P(K, t, d, a)));
      K.show(tie, P(K, t, d, 0.93));
    };
  };

  // ---------------------------------------------------------------- s04
  S.pairs = (g, K) => {
    const h = heading(g, K, "Best = chosen, worst = rejected");
    const prompt = K.el(g, "g", {});
    mono(prompt, K, 80, 146, [["prompt  ", K.color.muted], [PAIR.prompt[0], K.color.ink]], 16);
    mono(prompt, K, 80, 170, [["        ", K.color.muted], [PAIR.prompt[1], K.color.ink]], 16);
    // four rewrites, ranked by the code score (the middle two shown as a picture)
    const rows = [
      ["chosen", PAIR.chosen, "100.0", K.color.moss],
      ["", "(another rewrite, in between)", "", K.color.muted],
      ["", "(another rewrite, in between)", "", K.color.muted],
      ["rejected", PAIR.rejected, "65.9", K.color.rose],
    ].map(([label, s, score, color], i) => {
      const r = K.el(g, "g", {});
      const y = 192 + i * 52;
      K.el(r, "rect", { x: 80, y, width: 1120, height: 44, rx: 10, fill: K.color.paper, stroke: label ? color : K.color.line, "stroke-width": 2, ...(label ? {} : { "stroke-dasharray": "6 6" }) });
      K.text(r, 96, y + 29, label, { "font-size": 18, "font-weight": 700, fill: color });
      K.text(r, 190, y + 29, s, { "font-size": 17, fill: label ? K.color.ink : K.color.muted });
      K.text(r, 1186, y + 30, score, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, fill: color, "text-anchor": "end" });
      return r;
    });
    // the gap rule: a picture of pairs' score gaps, those under 5 dropped
    const gap = K.el(g, "g", {});
    K.text(gap, 80, 436, "Pairs closer than 5 points are dropped: a near tie is mostly noise.", { "font-size": 22, "font-weight": 600 });
    const X = (v) => 140 + v * 17;
    K.el(gap, "line", { x1: X(0), y1: 512, x2: X(55), y2: 512, stroke: K.color.muted, "stroke-width": 2 });
    K.el(gap, "rect", { x: X(0), y: 474, width: X(5) - X(0), height: 38, fill: K.color.rose, opacity: 0.15 });
    K.el(gap, "line", { x1: X(5), y1: 468, x2: X(5), y2: 520, stroke: K.color.rose, "stroke-width": 3 });
    [0, 5, 20, 40].forEach((v) => K.text(gap, X(v), 538, String(v), { "font-size": 16, "text-anchor": "middle", fill: K.color.muted, "font-family": K.color.mono }));
    K.text(gap, X(55) + 14, 518, "best − worst", { "font-size": 17, fill: K.color.muted });
    const dots = [];
    for (let k = 0; k < 40; k++) {
      const v = k < 4 ? rnd(k + 5) * 4.6 : 5.5 + rnd(k + 30) * 48;
      dots.push({ v, node: K.el(gap, "circle", { cx: X(v), cy: 494 - (k % 3) * 0, r: 6, fill: v < 5 ? K.color.rose : K.color.moss, opacity: 0.85 }) });
    }
    const dropped = K.text(g, X(2.5), 466, "dropped", { "font-size": 16, "font-weight": 700, fill: K.color.rose, "text-anchor": "middle" });
    const ours = K.el(g, "g", {});
    K.el(ours, "line", { x1: X(34.1), y1: 470, x2: X(34.1), y2: 520, stroke: K.color.ink, "stroke-width": 2, "stroke-dasharray": "4 4" });
    K.text(ours, X(34.1), 466, "this pair: 34.1", { "font-size": 16, "text-anchor": "middle", "font-weight": 700 });
    // what's left
    const counts = [["676", "training pairs", K.color.cobalt, 80], ["149", "held out", K.color.amber, 650]].map(([n, s, color, x]) => {
      const r = K.el(g, "g", {});
      panel(r, K, x, 580, 550, 104, { stroke: color });
      K.text(r, x + 30, 650, n, { "font-size": 56, "font-weight": 700, "font-family": K.color.mono, fill: color });
      K.text(r, x + 160, 644, s, { "font-size": 26, "font-weight": 600 });
      return r;
    });
    const refrun = K.text(g, 80, 568, "In the reference run, that left:", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(prompt, P(K, t, d, 0.03));
      K.show(rows[1], P(K, t, d, 0.04), 6);
      K.show(rows[2], P(K, t, d, 0.06), 6);
      K.show(rows[0], P(K, t, d, 0.17), 6);
      K.show(rows[3], P(K, t, d, 0.32), 6);
      K.show(gap, P(K, t, d, 0.49));
      dots.forEach((dt) => {
        const drop = P(K, t, d, 0.61, 0.06);
        dt.node.style.opacity = dt.v < 5 ? 0.85 * (1 - drop * 0.85) : 0.85;
      });
      K.show(ours, P(K, t, d, 0.56));
      K.show(dropped, P(K, t, d, 0.62));
      K.show(refrun, P(K, t, d, 0.68));
      K.show(counts[0], P(K, t, d, 0.74), 8);
      K.show(counts[1], P(K, t, d, 0.89), 8);
    };
  };

  // ---------------------------------------------------------------- s05
  S.logprob = (g, K) => {
    const h = heading(g, K, "How likely is a reply?");
    // tokens: the prompt's (not counted) and the reply's, with log-probabilities (a picture)
    const toks = [
      ["<prompt>", null], ["...", null], ["Plain", -0.01], [":", -0.01], [" The", -0.2], [" landlord", -0.3], [" knows", -1.4], [" about", -0.2], [" the", -0.4], [" damp", -0.9], ["…", null],
    ];
    const tiles = [];
    let x = 80;
    toks.forEach(([s, lp], i) => {
      const w = Math.max(52, s.length * 13 + 22);
      const isPrompt = i < 2;
      const tl = K.el(g, "g", {});
      const tile = K.tile(tl, x, 150, w, 48, s, { size: 19, ink: isPrompt ? K.color.muted : K.color.ink, fill: isPrompt ? K.color.surface : K.color.cobaltSoft });
      if (isPrompt) tile.querySelector("rect").setAttribute("stroke-dasharray", "5 5");
      const lpTxt = lp === null ? null : K.text(tl, x + w / 2, 232, lp.toFixed(2), { "font-size": 17, "text-anchor": "middle", "font-family": K.color.mono, fill: K.color.cobalt, "font-weight": 700 });
      tiles.push({ tl, lpTxt, isPrompt });
      x += w + 8;
    });
    const notCounted = K.text(g, 80, 232, "not counted", { "font-size": 17, fill: K.color.muted });
    const sum = K.el(g, "g", {});
    mono(sum, K, 80, 290, [["log p(reply) ", K.color.cobalt, true], ["= the sum over the reply's tokens only", K.color.ink]], 20);
    K.text(sum, 80, 322, "(the token numbers above are a picture; the model didn't write the prompt)", { "font-size": 17, fill: K.color.muted });
    // the reference model
    const ref = K.el(g, "g", {});
    panel(ref, K, 80, 356, 540, 330);
    K.text(ref, 104, 396, "The reference model", { "font-size": 24, "font-weight": 700 });
    K.text(ref, 104, 430, "the frozen M10 model", { "font-size": 21 });
    box(ref, K, 104, 456, 492, 56, "M10, frozen", { size: 22, stroke: K.color.muted });
    down(ref, K, 350, 516, 556, K.color.muted);
    mono(ref, K, 120, 590, [["ref(chosen)  ref(rejected)", K.color.ink, true]], 20);
    K.text(ref, 104, 652, "every reply measured once, then kept", { "font-size": 20, fill: K.color.muted });
    const zero = K.el(g, "g", {});
    panel(zero, K, 660, 356, 540, 330, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(zero, 684, 396, "Not loaded twice", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    K.text(zero, 684, 430, "M10 + a new adapter, starting at zero", { "font-size": 21 });
    // the adapter's B matrix: all zeros
    const grid = K.el(zero, "g", {});
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 8; c++) {
        K.el(grid, "rect", { x: 700 + c * 40, y: 454 + r * 30, width: 34, height: 24, rx: 4, fill: K.color.paper, stroke: K.color.line });
        K.text(grid, 717 + c * 40, 472 + r * 30, "0", { "font-size": 16, "text-anchor": "middle", "font-family": K.color.mono, fill: K.color.muted });
      }
    }
    K.text(zero, 1030, 520, "B = 0", { "font-size": 24, "font-weight": 700, "font-family": K.color.mono });
    const same = K.el(g, "g", {});
    K.text(same, 684, 618, "before step one,", { "font-size": 22 });
    K.text(same, 684, 652, "the model IS the reference", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      tiles.forEach((tl, i) => {
        K.show(tl.tl, P(K, t, d, 0.1 + i * 0.01, 0.03));
        if (tl.lpTxt) tl.lpTxt.style.opacity = P(K, t, d, 0.18 + i * 0.012, 0.03);
      });
      K.show(notCounted, P(K, t, d, 0.35));
      K.show(sum, P(K, t, d, 0.27));
      K.show(ref, P(K, t, d, 0.41), 8);
      K.show(zero, P(K, t, d, 0.69), 8);
      K.show(same, P(K, t, d, 0.87));
    };
  };

  // ---------------------------------------------------------------- s06
  S.dpo_loss = (g, K) => {
    const h = heading(g, K, "The DPO loss");
    const lines = [
      [["chosen move   ", K.color.moss, true], ["= π(chosen)   − ref(chosen)", K.color.ink]],
      [["rejected move ", K.color.rose, true], ["= π(rejected) − ref(rejected)", K.color.ink]],
      [["margin        ", K.color.cobalt, true], ["= β × (chosen move − rejected move)", K.color.ink]],
      [["loss          ", K.color.ink, true], ["= −log sigmoid(margin)", K.color.ink, true]],
    ].map((pieces, i) => mono(g, K, 80, 158 + i * 44, pieces, 20));
    const legend = K.text(g, 80, 340, "π: the model being trained · ref: the reference (frozen M10)", { "font-size": 17, fill: K.color.muted });
    // the loss as a function of the margin
    const X = (m) => 800 + ((m + 3) / 9) * 380;
    const Y = (l) => 330 - (l / 3.2) * 190;
    const plot = K.el(g, "g", {});
    K.el(plot, "line", { x1: X(-3), y1: Y(0), x2: X(6), y2: Y(0), stroke: K.color.muted, "stroke-width": 2 });
    K.el(plot, "line", { x1: X(0), y1: Y(0), x2: X(0), y2: Y(3.2), stroke: K.color.line, "stroke-width": 2, "stroke-dasharray": "5 5" });
    let dpath = "";
    for (let m = -3; m <= 6.001; m += 0.1) dpath += `${dpath ? "L" : "M"}${X(m).toFixed(1)} ${Y(Math.log(1 + Math.exp(-m))).toFixed(1)} `;
    const curve = K.el(plot, "path", { d: dpath, fill: "none", stroke: K.color.cobalt, "stroke-width": 4 });
    K.text(plot, X(6), Y(0) + 26, "margin", { "font-size": 16, fill: K.color.muted, "text-anchor": "end" });
    K.text(plot, X(-3), Y(3.2) - 8, "loss", { "font-size": 16, fill: K.color.muted });
    [-3, 0, 3].forEach((v) => K.text(plot, X(v), Y(0) + 26, String(v), { "font-size": 15, fill: K.color.muted, "text-anchor": "middle", "font-family": K.color.mono }));
    const start = K.el(g, "g", {});
    K.el(start, "circle", { cx: X(0), cy: Y(Math.LN2), r: 9, fill: K.color.amber });
    K.text(start, X(0) + 16, Y(Math.LN2) - 14, "log 2 = 0.693", { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: K.color.amber });
    const before = K.el(g, "g", {});
    panel(before, K, 80, 370, 1120, 70, { stroke: K.color.amber });
    mono(before, K, 104, 413, [["before training: ", K.color.muted], ["both moves 0", K.color.ink, true], ["  →  margin 0  →  loss ", K.color.muted], ["log 2 = 0.693", K.color.amber, true]], 20);
    // beta: the same moves, two betas (the lesson's example: chosen +2, rejected −3)
    const beta = K.el(g, "g", {});
    panel(beta, K, 80, 462, 1120, 224, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(beta, 104, 500, "β sets how much a move counts", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    K.text(beta, 470, 500, "the same moves: chosen +2, rejected −3", { "font-size": 18, fill: K.color.muted });
    const rows = [["β 0.1", 0.5, K.color.amber], ["β 0.5", 2.5, K.color.moss]].map(([name, m, color], i) => {
      const r = K.el(g, "g", {});
      const y = 524 + i * 50;
      mono(r, K, 104, y + 26, [[name, color, true], [`   margin ${m.toFixed(1)}`, K.color.ink]], 20);
      K.text(r, 420, y + 26, "loss", { "font-size": 18, fill: K.color.muted });
      const loss = Math.log(1 + Math.exp(-m));
      bar(r, K, 470, y + 6, 400, loss / 0.7, color, loss.toFixed(3), { h: 26, size: 22 });
      return r;
    });
    const larger = K.text(g, 104, 664, "Larger β: a small move already satisfies the loss, so the model stays closer to M10.", { "font-size": 20, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(lines[0], P(K, t, d, 0.05));
      K.show(lines[1], P(K, t, d, 0.12));
      K.show(legend, P(K, t, d, 0.15));
      K.show(lines[2], P(K, t, d, 0.24));
      K.show(lines[3], P(K, t, d, 0.4));
      K.show(plot, P(K, t, d, 0.43));
      const len = curve.getTotalLength ? curve.getTotalLength() : 1000;
      curve.setAttribute("stroke-dasharray", len);
      curve.setAttribute("stroke-dashoffset", len * (1 - P(K, t, d, 0.43, 0.1)));
      K.show(before, P(K, t, d, 0.54), 6);
      K.show(start, P(K, t, d, 0.64));
      K.show(beta, P(K, t, d, 0.74), 8);
      K.show(rows[0], P(K, t, d, 0.77));
      K.show(rows[1], P(K, t, d, 0.81));
      K.show(larger, P(K, t, d, 0.88));
    };
  };

  // ---------------------------------------------------------------- s07
  S.training = (g, K) => {
    const h = heading(g, K, "Training");
    const chips = [
      ["150 steps × 4 pairs", 0.02], ["β 0.5", 0.12], ["learning rate 5e-6", 0.17],
      ["about a minute", 0.27], ["3.4M adapter numbers: 0.22% of the model", 0.3],
    ];
    let cx = 80;
    let cy = 128;
    const chipNodes = chips.map(([s, a]) => {
      const w = s.length * 10.5 + 34;
      if (cx + w > 1200) { cx = 80; cy += 56; }
      const b = box(g, K, cx, cy, w, 44, s, { size: 19, stroke: K.color.cobalt });
      cx += w + 14;
      return [b.b, a];
    });
    // held-out numbers
    const left = K.el(g, "g", {});
    panel(left, K, 80, 252, 540, 434);
    K.text(left, 104, 292, "On the held-out pairs", { "font-size": 24, "font-weight": 700 });
    K.text(left, 104, 336, "DPO loss", { "font-size": 20, fill: K.color.muted });
    const loss = [["before", 0.693, K.color.muted], ["after", 0.583, K.color.cobalt]].map(([name, v, color], i) => {
      const r = K.el(g, "g", {});
      const y = 352 + i * 46;
      K.text(r, 104, y + 26, name, { "font-size": 19 });
      bar(r, K, 190, y + 4, 300, v / 0.75, color, v.toFixed(3), { h: 28, size: 22 });
      return r;
    });
    const acc = K.el(g, "g", {});
    K.text(acc, 104, 482, "reward accuracy", { "font-size": 20, fill: K.color.muted });
    K.text(acc, 104, 506, "chosen's implicit reward beats rejected's", { "font-size": 16, fill: K.color.muted });
    bar(acc, K, 104, 522, 380, 0.7, K.color.moss, "70%", { h: 32, size: 26 });
    K.el(acc, "line", { x1: 104 + 190, y1: 514, x2: 104 + 190, y2: 562, stroke: K.color.ink, "stroke-width": 2, "stroke-dasharray": "4 4" });
    K.text(acc, 104 + 190, 584, "a coin flip: 50%", { "font-size": 16, fill: K.color.muted, "text-anchor": "middle" });
    // both less likely, the rejected much faster (a picture)
    const right = K.el(g, "g", {});
    panel(right, K, 660, 252, 540, 434, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(right, 684, 292, "Often both replies get less likely", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    K.text(right, 684, 318, "log p, measured from the reference (a picture)", { "font-size": 16, fill: K.color.muted });
    const Y0 = 360;
    K.el(right, "line", { x1: 690, y1: Y0, x2: 1170, y2: Y0, stroke: K.color.muted, "stroke-width": 2, "stroke-dasharray": "6 6" });
    K.text(right, 1170, Y0 - 10, "reference", { "font-size": 16, fill: K.color.muted, "text-anchor": "end" });
    const cBar = K.el(right, "rect", { x: 760, y: Y0, width: 110, height: 0, rx: 4, fill: K.color.moss });
    const rBar = K.el(right, "rect", { x: 960, y: Y0, width: 110, height: 0, rx: 4, fill: K.color.rose });
    K.text(right, 815, 652, "chosen", { "font-size": 20, "font-weight": 700, fill: K.color.moss, "text-anchor": "middle" });
    K.text(right, 1015, 652, "rejected", { "font-size": 20, "font-weight": 700, fill: K.color.rose, "text-anchor": "middle" });
    const gap = K.el(g, "g", {});
    K.el(gap, "line", { x1: 900, y1: Y0 + 50, x2: 900, y2: Y0 + 230, stroke: K.color.ink, "stroke-width": 2 });
    K.el(gap, "line", { x1: 890, y1: Y0 + 50, x2: 910, y2: Y0 + 50, stroke: K.color.ink, "stroke-width": 2 });
    K.el(gap, "line", { x1: 890, y1: Y0 + 230, x2: 910, y2: Y0 + 230, stroke: K.color.ink, "stroke-width": 2 });
    K.text(gap, 1090, 520, "the gap:", { "font-size": 18, "font-weight": 700 });
    K.text(gap, 1090, 544, "what DPO", { "font-size": 18 });
    K.text(gap, 1090, 568, "cares about", { "font-size": 18 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      chipNodes.forEach(([n, a]) => K.show(n, P(K, t, d, a, 0.04), 6));
      K.show(left, P(K, t, d, 0.47), 8);
      K.show(loss[0], P(K, t, d, 0.52));
      K.show(loss[1], P(K, t, d, 0.62));
      K.show(acc, P(K, t, d, 0.7));
      K.show(right, P(K, t, d, 0.79), 8);
      const fall = P(K, t, d, 0.81, 0.1);
      cBar.setAttribute("height", 50 * fall);
      rBar.setAttribute("height", 230 * P(K, t, d, 0.86, 0.08));
      K.show(gap, P(K, t, d, 0.93));
    };
  };

  // ---------------------------------------------------------------- s08
  S.results = (g, K) => {
    const h = heading(g, K, "SFT vs DPO, on 200 prompts");
    const head = K.el(g, "g", {});
    K.el(head, "rect", { x: 330, y: 132, width: 18, height: 14, rx: 3, fill: K.color.muted });
    K.text(head, 356, 145, "SFT (M10)", { "font-size": 18, fill: K.color.muted, "font-weight": 600 });
    K.el(head, "rect", { x: 480, y: 132, width: 18, height: 14, rx: 3, fill: K.color.cobalt });
    K.text(head, 506, 145, "DPO, β 0.5", { "font-size": 18, fill: K.color.cobalt, "font-weight": 600 });
    const W = 420;
    const rows = [
      ["chrF", 63.3, 66.2, 100, (v) => v.toFixed(1), "+2.9, beyond the noise", K.color.moss],
      ["code score", 60.2, 62.8, 100, (v) => v.toFixed(1), "higher, beyond the noise", K.color.moss],
      ["no buzzwords left", 96, 92, 100, (v) => `${v}%`, "down: worse", K.color.rose],
      ["words per rewrite", 14.7, 16.0, 20, (v) => v.toFixed(1), "longer", K.color.amber],
      ["format / stops", 100, 100, 100, (v) => `${v}%`, "the same", K.color.muted],
      ["MMLU", 62, 62, 100, (v) => `${v}%`, "the same", K.color.muted],
    ].map(([name, a, b, max, f, note, color], i) => {
      const r = K.el(g, "g", {});
      const y = 164 + i * 70;
      K.text(r, 80, y + 36, name, { "font-size": 22, "font-weight": 600 });
      bar(r, K, 330, y + 4, W, a / max, K.color.muted, f(a), { h: 24, size: 20 });
      bar(r, K, 330, y + 32, W, b / max, K.color.cobalt, f(b), { h: 24, size: 20 });
      K.text(r, 900, y + 36, note, { "font-size": 20, "font-weight": 700, fill: color === K.color.muted ? K.color.muted : color });
      return r;
    });
    const m5 = K.el(g, "g", {});
    panel(m5, K, 80, 600, 1120, 84, { stroke: K.color.amber });
    K.text(m5, 104, 636, "On M5's 50 test sentences alone, the gain is inside the noise.", { "font-size": 22, "font-weight": 700, fill: K.color.amber });
    K.text(m5, 104, 666, "It takes 200 prompts to see it: preference tuning refines, it doesn't transform.", { "font-size": 19 });
    const at = [0.13, 0.31, 0.45, 0.59, 0.72, 0.82];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(head, P(K, t, d, 0.04));
      rows.forEach((r, i) => K.show(r, P(K, t, d, at[i]), 6));
      K.show(m5, P(K, t, d, 0.86), 8);
    };
  };

  // ---------------------------------------------------------------- s09
  S.goodhart = (g, K) => {
    const h = heading(g, K, "The textbook β, and the judge");
    const worse = K.el(g, "g", {});
    panel(worse, K, 80, 132, 540, 270, { stroke: K.color.rose });
    K.text(worse, 104, 172, "DPO with β 0.1, vs SFT", { "font-size": 24, "font-weight": 700 });
    const stats = [
      ["buzzwords left", "+19.5 pts"],
      ["rewrites", "+2.4 words"],
      ["code score", "−2.5"],
    ].map(([s, v], i) => {
      const r = K.el(g, "g", {});
      const y = 226 + i * 56;
      K.text(r, 104, y, s, { "font-size": 22 });
      K.text(r, 596, y, v, { "font-size": 28, "font-weight": 700, "font-family": K.color.mono, fill: K.color.rose, "text-anchor": "end" });
      return r;
    });
    const judge = K.el(g, "g", {});
    panel(judge, K, 660, 132, 540, 270);
    K.text(judge, 684, 172, "The 4-bit 7B judge preferred, vs SFT:", { "font-size": 22, "font-weight": 700 });
    const jRows = [["β 0.1, the worse model", 83, K.color.rose], ["β 0.5", 90, K.color.moss]].map(([s, v, color], i) => {
      const r = K.el(g, "g", {});
      const y = 200 + i * 86;
      K.text(r, 684, y + 22, s, { "font-size": 20 });
      bar(r, K, 684, y + 36, 380, v / 100, color, `${v}%`, { h: 30, size: 24 });
      return r;
    });
    const length = K.el(g, "g", {});
    K.text(length, 80, 456, "Judges like length:", { "font-size": 26, "font-weight": 700, fill: K.color.amber });
    K.text(length, 330, 456, "longer rewrites, buzzwords and all", { "font-size": 22 });
    const law = K.el(g, "g", {});
    panel(law, K, 80, 488, 1120, 198, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(law, 104, 530, "Goodhart's law", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    K.text(law, 104, 572, "A score you train on stops being a fair test.", { "font-size": 26, "font-weight": 600 });
    const both = K.el(g, "g", {});
    box(both, K, 104, 604, 220, 56, "the code score", { size: 21, stroke: K.color.cobalt });
    K.text(both, 342, 641, "+", { "font-size": 30, "font-weight": 700 });
    box(both, K, 372, 604, 180, 56, "the judge", { size: 21, stroke: K.color.cobalt });
    K.text(both, 580, 641, "use both, trust neither alone", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(worse, P(K, t, d, 0.02), 6);
      stats.forEach((s, i) => K.show(s, P(K, t, d, [0.12, 0.22, 0.31][i])));
      K.show(judge, P(K, t, d, 0.4), 6);
      K.show(jRows[0], P(K, t, d, 0.5), 6);
      K.show(jRows[1], P(K, t, d, 0.63), 6);
      K.show(length, P(K, t, d, 0.72));
      K.show(law, P(K, t, d, 0.76), 8);
      K.show(both, P(K, t, d, 0.92));
    };
  };

  // ---------------------------------------------------------------- s10
  S.orpo = (g, K) => {
    const h = heading(g, K, "ORPO (2024): one stage");
    const f = K.el(g, "g", {});
    panel(f, K, 80, 132, 1120, 120, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    mono(f, K, 104, 178, [["loss = ", K.color.ink, true], ["training loss on the chosen reply", K.color.moss, true]], 21);
    const pref = K.el(g, "g", {});
    mono(pref, K, 104, 220, [["     + ", K.color.ink, true], ["a preference term on the odds", K.color.cobalt, true], ["   odds = p / (1 − p)", K.color.ink]], 21);
    // two routes
    const routes = K.el(g, "g", {});
    K.text(routes, 80, 300, "SFT then DPO", { "font-size": 20, "font-weight": 700, fill: K.color.muted });
    box(routes, K, 280, 274, 150, 44, "base", { size: 19 });
    arrow(routes, K, 436, 480, 296);
    box(routes, K, 486, 274, 160, 44, "SFT (M10)", { size: 19 });
    arrow(routes, K, 652, 696, 296);
    box(routes, K, 702, 274, 300, 44, "DPO + a reference", { size: 19 });
    const oRoute = K.el(g, "g", {});
    K.text(oRoute, 80, 366, "ORPO", { "font-size": 20, "font-weight": 700, fill: K.color.cobalt });
    box(oRoute, K, 280, 340, 150, 44, "base", { size: 19 });
    arrow(oRoute, K, 436, 480, 362, K.color.cobalt);
    box(oRoute, K, 486, 340, 516, 44, "ORPO, on the same pairs", { size: 19, stroke: K.color.cobalt, ink: K.color.cobalt });
    const nots = K.el(g, "g", {});
    K.text(nots, 1026, 358, "✗ no SFT stage", { "font-size": 18, "font-weight": 700, fill: K.color.rose });
    K.text(nots, 1026, 384, "✗ no reference", { "font-size": 18, "font-weight": 700, fill: K.color.rose });
    // results
    const res = K.el(g, "g", {});
    panel(res, K, 80, 414, 1120, 272);
    K.text(res, 104, 454, "ORPO: from the base model, 46 seconds of training", { "font-size": 22, "font-weight": 700 });
    const cols = [["format", 100], ["chrF", 100]];
    const data = [
      ["ORPO", [88, 60.8], K.color.cobalt, 0.66],
      ["SFT (M10)", [100, 63.3], K.color.muted, 0.82],
      ["SFT then DPO", [100, 66.2], K.color.moss, 0.88],
    ];
    cols.forEach(([s], j) => K.text(res, 300 + j * 450, 490, s, { "font-size": 18, fill: K.color.muted, "font-weight": 600 }));
    const rows = data.map(([name, vals, color, a], i) => {
      const r = K.el(g, "g", {});
      const y = 504 + i * 56;
      K.text(r, 104, y + 26, name, { "font-size": 20, "font-weight": 700, fill: color === K.color.muted ? K.color.ink : color });
      vals.forEach((v, j) => {
        const show = j === 0 ? `${v}%` : v.toFixed(1);
        bar(r, K, 300 + j * 450, y + 6, 300, v / cols[j][1], color, show, { h: 26, size: 21 });
      });
      return { r, a, i };
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(f, P(K, t, d, 0.12), 6);
      K.show(pref, P(K, t, d, 0.28));
      K.show(routes, P(K, t, d, 0.42));
      K.show(oRoute, P(K, t, d, 0.45));
      K.show(nots, P(K, t, d, 0.46));
      K.show(res, P(K, t, d, 0.54), 8);
      rows.forEach((row) => K.show(row.r, P(K, t, d, row.i === 0 ? 0.64 : row.a), 6));
    };
  };

  // ---------------------------------------------------------------- s11
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const items = [
      "1. sequence_logprob",
      "2. score_reply",
      "3. make_pairs",
      "4. dpo_loss",
      "5. preference_accuracy",
      "6. orpo_loss",
      "six questions in answers.toml",
      "train.py: about 5 minutes",
      "make check M=12",
    ];
    const rows = items.map((s, i) => {
      const left = i < 6;
      const r = K.el(g, "g", { transform: `translate(${left ? 80 : 640} ${left ? 132 + i * 48 : 132 + (i - 6) * 64})` });
      const bx = K.el(r, "rect", { width: 30, height: 30, rx: 7, fill: "none", stroke: K.color.muted, "stroke-width": 2 });
      const tick = K.text(r, 15, 25, "✓", { "font-size": 24, "text-anchor": "middle", fill: K.color.moss, "font-weight": 700 });
      K.text(r, 46, 23, s, { "font-size": 22, "font-family": K.color.mono });
      return { r, bx, tick };
    });
    const chk = K.el(g, "g", {});
    panel(chk, K, 80, 446, 1120, 200, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(chk, 110, 486, "The checkpoint: your latest train.py run, with your current code", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    const reqs = [
      "on the held-out pairs: reward accuracy of at least 60% (a coin flip is 50%)",
      "nothing worse beyond noise: format, stops, MMLU, the code score",
    ].map((s, i) => K.text(chk, 110, 528 + i * 38, s, { "font-size": 21 }));
    const win = K.text(chk, 1170, 622, "DPO doesn't have to win on the judge.", { "font-size": 24, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    const starts = [0.07, 0.12, 0.16, 0.2, 0.24, 0.3, 0.36, 0.4, 0.47];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((row, i) => {
        K.show(row.r, P(K, t, d, starts[i], 0.04));
        const done = P(K, t, d, starts[i] + 0.04, 0.03);
        row.tick.style.opacity = done;
        row.bx.setAttribute("stroke", done > 0.5 ? K.color.moss : K.color.muted);
      });
      K.show(chk, P(K, t, d, 0.55), 10);
      K.show(reqs[0], P(K, t, d, 0.6, 0.03));
      K.show(reqs[1], P(K, t, d, 0.79, 0.03));
      K.show(win, P(K, t, d, 0.88));
    };
  };
})();
