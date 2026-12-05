// M17's video: one drawing per scene in script.toml. Numbers come from the reference run of
// train.py (data/reference_run.json, see the README) and SmolVLM's own sizes.
// Each scene is (g, K) => (t, d) => { ... }; see dashboard/video.js for the kit K.

"use strict";

(() => {
  const S = window.VIDEO_SCENES;

  // progress (0 to 1) of something that starts at fraction `a` of the scene and lasts `len`
  const P = (K, t, d, a, len = 0.06) => K.at(t, a * d, len * d);

  function heading(g, K, str) {
    return K.text(g, 80, 96, str, { "font-size": 44, "font-weight": 600 });
  }

  function box(g, K, x, y, w, h, label, { fill, stroke, ink, size = 24, mono } = {}) {
    const b = K.el(g, "g", { transform: `translate(${x} ${y})` });
    K.el(b, "rect", { width: w, height: h, rx: 12, fill: fill || K.color.paper, stroke: stroke || K.color.line, "stroke-width": 2 });
    K.text(b, w / 2, h / 2 + size * 0.35, label, {
      "font-size": size, "text-anchor": "middle", fill: ink || K.color.ink, "font-weight": 600,
      ...(mono ? { "font-family": K.color.mono } : {}),
    });
    return b;
  }

  function panel(g, K, x, y, w, h, { fill, stroke } = {}) {
    return K.el(g, "rect", { x, y, width: w, height: h, rx: 14, fill: fill || K.color.paper, stroke: stroke || K.color.line, "stroke-width": 2 });
  }

  function mono(g, K, x, y, pieces, size = 22) {
    const node = K.text(g, x, y, "", { "font-size": size, "font-family": K.color.mono, style: "white-space: pre" });
    pieces.forEach(([s, color, bold]) => K.el(node, "tspan", { fill: color || K.color.ink, ...(bold ? { "font-weight": 700 } : {}) }, s));
    return node;
  }

  function bar(g, K, x, y, w, frac, color, value, { h = 30, size = 22 } = {}) {
    const r = K.el(g, "g", {});
    K.el(r, "rect", { x, y, width: w, height: h, rx: 5, fill: K.color.line, opacity: 0.5 });
    K.el(r, "rect", { x, y, width: Math.max(3, w * frac), height: h, rx: 5, fill: color });
    K.text(r, x + Math.max(3, w * frac) + 12, y + h / 2 + size * 0.36, value, {
      "font-size": size, "font-weight": 700, "font-family": K.color.mono, fill: color,
    });
    return r;
  }

  function arrow(g, K, x1, x2, y, color) {
    const a = K.el(g, "g", {});
    K.el(a, "line", { x1, y1: y, x2: x2 - 8, y2: y, stroke: color || K.color.muted, "stroke-width": 3 });
    K.el(a, "path", { d: `M${x2} ${y} l-12 -8 v16 z`, fill: color || K.color.muted });
    return a;
  }

  const pc = (x) => `${Math.round(100 * x)}%`;


  // the reference run (data/reference_run.json), rounded as the README rounds it
  const REF = {"parts": [["vision encoder", 86.4], ["projector", 11.8], ["language model", 361.9]], "base": {"exact": 0.0, "fields": {"vendor": 0.64, "date": 0.06, "amount": 0.0, "currency": 0.47, "category": 0.09, "paid_with": 0.29}}, "tuned": {"exact": 0.69, "low": 0.6, "high": 0.78, "fields": {"vendor": 0.99, "date": 1.0, "amount": 0.99, "currency": 0.88, "category": 0.9, "paid_with": 0.88}, "valid": 0.99}, "train": {"seconds": 92, "gb": 3.7}, "tiles": {"exact": 0.74, "seconds": 338, "gb": 13.3, "diff": {"diff": 0.05, "low": -0.01, "high": 0.11, "excludes_zero": false}}, "connector": {"exact": 0.78, "diff": {"diff": 0.09, "low": 0.02, "high": 0.17, "excludes_zero": true}}};

  // a little receipt drawing (a picture, not a real receipt)
  function receiptIcon(g, K, x, y, w, h, lines = true) {
    const r = K.el(g, "g", {});
    K.el(r, "rect", { x, y, width: w, height: h, rx: 6, fill: K.color.paper, stroke: K.color.muted, "stroke-width": 2 });
    if (lines) {
      K.el(r, "rect", { x: x + w * 0.25, y: y + h * 0.08, width: w * 0.5, height: h * 0.06, rx: 2, fill: K.color.ink, opacity: 0.7 });
      [0.24, 0.36, 0.5, 0.62].forEach((f, i) => K.el(r, "rect", { x: x + w * 0.1, y: y + h * f, width: w * (i === 2 ? 0.8 : 0.55), height: h * 0.035, rx: 2, fill: K.color.ink, opacity: 0.45 }));
    }
    return r;
  }

  // ---------------------------------------------------------------- s01
  S.three_parts = (g, K) => {
    const h = heading(g, K, "A model that sees: three parts");
    const rc = receiptIcon(g, K, 80, 210, 150, 200);
    const boxes = REF.parts.map(([name, m], i) => {
      const b = K.el(g, "g", {});
      const x = 300 + i * 310;
      box(b, K, x, 230, 270, 120, name, { size: 24, stroke: i === 1 ? K.color.amber : K.color.cobalt });
      K.text(b, x + 135, 390, `${m} million numbers`, { "font-size": 18, "text-anchor": "middle", fill: K.color.muted });
      arrow(b, K, x - 50, x - 8, 290, K.color.muted);
      return b;
    });
    const sub = K.el(g, "g", {});
    K.text(sub, 300, 470, "SigLIP: picture → vectors", { "font-size": 19 });
    K.text(sub, 610, 470, "vectors → tokens", { "font-size": 19 });
    K.text(sub, 920, 470, "SmolLM2: reads, writes", { "font-size": 19 });
    const end = K.text(g, 80, 580, "SmolVLM-500M-Instruct: about 1 GB, small enough to train on a Mac.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(rc, P(K, t, d, 0.05), 6);
      boxes.forEach((b, i) => K.show(b, P(K, t, d, 0.15 + i * 0.12), 6));
      K.show(sub, P(K, t, d, 0.55));
      K.show(end, P(K, t, d, 0.75), 8);
    };
  };

  // ---------------------------------------------------------------- s02
  S.receipt_to_record = (g, K) => {
    const h = heading(g, K, "The task: a receipt in, a record out");
    const rc = K.el(g, "g", {});
    panel(rc, K, 80, 150, 340, 440, { stroke: K.color.muted });
    [["UBER", 26, 180, true], ["3rd march 2026", 19, 240], ["- - - - - - - - - - - -", 19, 280], ["ride to the airport", 19, 320],
     ["TOTAL  23.50 bucks", 22, 380, true], ["AMEX", 19, 430], ["THANK YOU", 18, 550]].forEach(([s, size, y, bold]) => {
      K.text(rc, 250, y, s, { "font-size": size, "text-anchor": "middle", "font-family": K.color.mono, "font-weight": bold ? 700 : 400 });
    });
    const a = arrow(g, K, 440, 520, 370, K.color.cobalt);
    const rec = K.el(g, "g", {});
    panel(rec, K, 540, 220, 660, 300, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    [['"vendor": ', '"Uber"'], ['"date": ', '"2026-03-03"'], ['"amount": ', "23.5"], ['"currency": ', '"USD"'], ['"category": ', '"travel"'], ['"paid_with": ', '"card"']]
      .forEach(([k, v], i) => mono(rec, K, 570, 270 + i * 42, [[k, K.color.muted], [v, k.includes("category") ? K.color.amber : K.color.cobalt, true]], 22));
    const note = K.text(g, 540, 570, "M16's records, drawn as receipts. The category is never printed.", { "font-size": 19, fill: K.color.amber });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(rc, P(K, t, d, 0.04), 8);
      K.show(a, P(K, t, d, 0.25));
      K.show(rec, P(K, t, d, 0.28), 8);
      K.show(note, P(K, t, d, 0.6), 8);
    };
  };

  // ---------------------------------------------------------------- s03
  S.patches = (g, K) => {
    const h = heading(g, K, "Patches: the picture cut into squares");
    const rc = receiptIcon(g, K, 80, 160, 420, 420);
    const grid = K.el(g, "g", {});
    for (let i = 0; i <= 32; i++) {
      K.el(grid, "line", { x1: 80 + i * 420 / 32, y1: 160, x2: 80 + i * 420 / 32, y2: 580, stroke: K.color.cobalt, "stroke-width": 1, opacity: 0.5 });
      K.el(grid, "line", { x1: 80, y1: 160 + i * 420 / 32, x2: 500, y2: 160 + i * 420 / 32, stroke: K.color.cobalt, "stroke-width": 1, opacity: 0.5 });
    }
    const txt = K.el(g, "g", {});
    mono(txt, K, 580, 240, [["512 ÷ 16 = ", K.color.muted], ["32", K.color.cobalt, true], [" on each side", K.color.muted]], 26);
    mono(txt, K, 580, 300, [["32 × 32 = ", K.color.muted], ["1024", K.color.cobalt, true], [" patches", K.color.muted]], 26);
    K.text(txt, 580, 370, "each 16 × 16 pixels × 3 colours = 768 numbers", { "font-size": 20 });
    K.text(txt, 580, 420, "a patch is the vision encoder's token", { "font-size": 20, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(rc, P(K, t, d, 0.04), 6);
      K.show(grid, P(K, t, d, 0.2), 8);
      K.show(txt, P(K, t, d, 0.4), 8);
    };
  };

  // ---------------------------------------------------------------- s04
  S.encoder_projector = (g, K) => {
    const h = heading(g, K, "From patches to image tokens");
    const stages = [["1024 patches", "16 × 16 pixels", K.color.muted], ["vision encoder", "1024 × 768", K.color.cobalt],
      ["pixel shuffle", "64 × 12288", K.color.amber], ["linear layer", "64 × 960", K.color.amber]];
    const items = stages.map(([a, b, c], i) => {
      const it = K.el(g, "g", {});
      box(it, K, 80 + i * 290, 200, 250, 100, a, { size: 22, stroke: c });
      K.text(it, 205 + i * 290, 340, b, { "font-size": 22, "text-anchor": "middle", "font-family": K.color.mono, fill: c, "font-weight": 700 });
      if (i) arrow(it, K, 40 + i * 290, 74 + i * 290, 250, K.color.muted);
      return it;
    });
    const shuffle = K.el(g, "g", {});
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) K.el(shuffle, "rect", { x: 380 + c * 22, y: 410 + r * 22, width: 18, height: 18, rx: 3, fill: K.color.cobalt, opacity: 0.6 });
    arrow(shuffle, K, 480, 540, 454, K.color.amber);
    K.el(shuffle, "rect", { x: 550, y: 440, width: 300, height: 28, rx: 5, fill: K.color.amber, opacity: 0.7 });
    K.text(shuffle, 380, 530, "4 × 4 neighbouring patches → one token, 16 times longer", { "font-size": 19 });
    const end = K.text(g, 80, 600, "64 vectors of 960 numbers: what the language model reads for a receipt.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      items.forEach((it, i) => K.show(it, P(K, t, d, 0.05 + i * 0.12), 6));
      K.show(shuffle, P(K, t, d, 0.55), 8);
      K.show(end, P(K, t, d, 0.78), 8);
    };
  };

  // ---------------------------------------------------------------- s05
  S.chat_tokens = (g, K) => {
    const h = heading(g, K, "Image tokens in the chat");
    const chat = K.el(g, "g", {});
    panel(chat, K, 80, 170, 1120, 110, { stroke: K.color.muted });
    mono(chat, K, 104, 235, [["User:", K.color.muted], ["<image>", K.color.amber, true], ["Read the receipt as JSON ...", K.color.ink], ["  Assistant:", K.color.muted]], 24);
    const slots = K.el(g, "g", {});
    for (let i = 0; i < 64; i++) K.el(slots, "rect", { x: 80 + (i % 32) * 35, y: 340 + Math.floor(i / 32) * 40, width: 30, height: 32, rx: 4, fill: K.color.amber, opacity: 0.65 });
    K.text(slots, 80, 460, "<image> becomes 64 slots; the projector's 64 vectors go in them", { "font-size": 21, "font-weight": 600 });
    const ex = K.text(g, 80, 540, "your vlm_messages: [{type: image}, {type: text, text: ...}]", { "font-size": 20, "font-family": K.color.mono, fill: K.color.cobalt });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(chat, P(K, t, d, 0.05), 8);
      K.show(slots, P(K, t, d, 0.35), 8);
      K.show(ex, P(K, t, d, 0.7), 8);
    };
  };

  // ---------------------------------------------------------------- s06
  S.tiling = (g, K) => {
    const h = heading(g, K, "Tiling: more detail, many more tokens");
    const one = K.el(g, "g", {});
    receiptIcon(one, K, 80, 170, 150, 200);
    K.text(one, 155, 410, "one 512 × 512", { "font-size": 20, "text-anchor": "middle" });
    K.text(one, 155, 444, "64 tokens", { "font-size": 22, "text-anchor": "middle", "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt });
    const tiled = K.el(g, "g", {});
    for (let r = 0; r < 4; r++) for (let c = 0; c < 3; c++) receiptIcon(tiled, K, 320 + c * 58, 170 + r * 52, 54, 48, false);
    receiptIcon(tiled, K, 520, 260, 60, 80);
    K.text(tiled, 450, 410, "12 tiles + a whole copy", { "font-size": 20, "text-anchor": "middle" });
    K.text(tiled, 450, 444, "832 tokens", { "font-size": 22, "text-anchor": "middle", "font-weight": 700, "font-family": K.color.mono, fill: K.color.amber });
    const cost = K.el(g, "g", {});
    panel(cost, K, 680, 160, 520, 300, { stroke: K.color.line });
    K.text(cost, 704, 204, "training on 600 receipts", { "font-size": 20, "font-weight": 700 });
    K.text(cost, 960, 204, "1 tile", { "font-size": 17, fill: K.color.cobalt });
    K.text(cost, 1080, 204, "tiled", { "font-size": 17, fill: K.color.amber });
    [["time", `${REF.train.seconds} s`, `${REF.tiles.seconds} s`], ["memory", `${REF.train.gb} GB`, `${REF.tiles.gb} GB`],
     ["every field right", pc(REF.tuned.exact), pc(REF.tiles.exact)]].forEach(([k, a, b], i) => {
      K.text(cost, 704, 260 + i * 56, k, { "font-size": 20 });
      K.text(cost, 960, 260 + i * 56, a, { "font-size": 22, "font-family": K.color.mono, fill: K.color.cobalt, "font-weight": 700 });
      K.text(cost, 1080, 260 + i * 56, b, { "font-size": 22, "font-family": K.color.mono, fill: K.color.amber, "font-weight": 700 });
    });
    K.text(cost, 704, 430, `difference: +${Math.round(100 * REF.tiles.diff.diff)} points, could be noise`, { "font-size": 18, fill: K.color.muted });
    const end = K.text(g, 80, 560, "Receipt text is big enough at 512 pixels. Measure before paying 13 times the tokens.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(one, P(K, t, d, 0.05), 6);
      K.show(tiled, P(K, t, d, 0.2), 6);
      K.show(cost, P(K, t, d, 0.45), 8);
      K.show(end, P(K, t, d, 0.78), 8);
    };
  };

  // ---------------------------------------------------------------- s07
  S.base_model = (g, K) => {
    const h = heading(g, K, "Before training: it sees, but not our format");
    const reply = K.el(g, "g", {});
    panel(reply, K, 80, 160, 560, 330, { stroke: K.color.rose });
    [['"vendor": "UBER",', K.color.ink], ['"date": "2026-03-03",', K.color.ink], ['"amount": "23.50",', K.color.rose],
     ['"category": ["meals", "travel",', K.color.rose], ['  "lodging", "office", ...],', K.color.rose], ['"paid_with": "card"', K.color.ink]]
      .forEach(([s, c], i) => mono(reply, K, 104, 210 + i * 44, [[s, c, c === K.color.rose]], 21));
    const bars = Object.entries(REF.base.fields).map(([k, v], i) => {
      const b = K.el(g, "g", {});
      K.text(b, 820, 192 + i * 50, k, { "font-size": 19, "text-anchor": "end", "font-family": K.color.mono });
      bar(b, K, 834, 172 + i * 50, 300, v, v < 0.5 ? K.color.rose : K.color.cobalt, pc(v), { h: 26, size: 19 });
      return b;
    });
    const end = K.text(g, 80, 560, `On 100 test receipts: valid records ${pc(REF.base.exact)}, every field right ${pc(REF.base.exact)}.`, { "font-size": 22, "font-weight": 700, fill: K.color.rose });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(reply, P(K, t, d, 0.05), 8);
      bars.forEach((b, i) => K.show(b, P(K, t, d, 0.35 + i * 0.05), 4));
      K.show(end, P(K, t, d, 0.75), 8);
    };
  };

  // ---------------------------------------------------------------- s08
  S.what_to_train = (g, K) => {
    const h = heading(g, K, "What to train");
    const parts = [["vision encoder", "frozen: it already sees well", K.color.muted], ["projector", "frozen (stretch: train it too)", K.color.amber],
      ["language model", "LoRA on q, k, v, o: 0.32% of the model", K.color.moss]];
    const rows = parts.map(([a, b, c], i) => {
      const r = K.el(g, "g", {});
      box(r, K, 80, 160 + i * 110, 300, 80, a, { size: 22, stroke: c });
      K.text(r, 410, 210 + i * 110, b, { "font-size": 21, fill: c, "font-weight": 600 });
      return r;
    });
    const lab = K.el(g, "g", {});
    panel(lab, K, 80, 500, 1120, 110, { stroke: K.color.cobalt });
    mono(lab, K, 104, 548, [["labels: ", K.color.muted], ["-100 -100 ... -100", K.color.muted, true], ["  (picture, instruction)  ", K.color.muted], ['{"vendor": ...}', K.color.cobalt, true]], 20);
    K.text(lab, 104, 588, "the model learns only to write the answer: your answer_labels", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.05 + i * 0.12), 6));
      K.show(lab, P(K, t, d, 0.55), 8);
    };
  };

  // ---------------------------------------------------------------- s09
  S.results = (g, K) => {
    const h = heading(g, K, `After 600 receipts and ${REF.train.seconds} seconds`);
    const ex = K.el(g, "g", {});
    K.text(ex, 80, 190, "every field right, on 100 test receipts", { "font-size": 20, fill: K.color.muted });
    bar(ex, K, 80, 210, 700, REF.base.exact, K.color.muted, `base ${pc(REF.base.exact)}`, { h: 34 });
    bar(ex, K, 80, 262, 700, REF.tuned.exact, K.color.moss, `tuned ${pc(REF.tuned.exact)} (${pc(REF.tuned.low)} to ${pc(REF.tuned.high)})`, { h: 34 });
    const fields = Object.entries(REF.tuned.fields).map(([k, v], i) => {
      const b = K.el(g, "g", {});
      K.text(b, 80 + (i % 3) * 380, 380 + Math.floor(i / 3) * 60, `${k}: ${pc(REF.base.fields[k])} → ${pc(v)}`, { "font-size": 21, "font-family": K.color.mono, fill: v >= 0.95 ? K.color.moss : K.color.amber, "font-weight": 700 });
      return b;
    });
    const end = K.text(g, 80, 560, `Valid records ${pc(REF.tuned.valid)}. Misses: category, currency word, payment line.`, { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(ex, P(K, t, d, 0.05), 8);
      fields.forEach((f, i) => K.show(f, P(K, t, d, 0.35 + i * 0.05), 4));
      K.show(end, P(K, t, d, 0.75), 8);
    };
  };

  // ---------------------------------------------------------------- s10
  S.stretch = (g, K) => {
    const h = heading(g, K, "Two stretch runs, on the same receipts");
    const fmt = (dd) => `${dd.diff >= 0 ? "+" : ""}${Math.round(100 * dd.diff)} (${dd.low > 0 ? "+" : ""}${Math.round(100 * dd.low)} to +${Math.round(100 * dd.high)}): ${dd.excludes_zero ? "sure" : "could be noise"}`;
    const rows = [["default", "language model only, one tile", REF.tuned.exact, null, K.color.cobalt],
      ["--connector", "the projector too", REF.connector.exact, REF.connector.diff, K.color.moss],
      ["--tiles", "13 images per receipt", REF.tiles.exact, REF.tiles.diff, K.color.amber]].map(([a, b, v, dd, c], i) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, 200 + i * 110, a, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, fill: c });
      K.text(r, 300, 200 + i * 110, b, { "font-size": 19, fill: K.color.muted });
      bar(r, K, 80, 214 + i * 110, 600, v, c, pc(v), { h: 30 });
      if (dd) K.text(r, 790, 238 + i * 110, fmt(dd), { "font-size": 20, "font-family": K.color.mono, fill: dd.excludes_zero ? K.color.moss : K.color.muted });
      return r;
    });
    const end = K.text(g, 80, 560, "Training the projector helped, for nothing extra. Tiling: maybe, at 4 times the cost.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.05 + i * 0.15), 6));
      K.show(end, P(K, t, d, 0.7), 8);
    };
  };

  // ---------------------------------------------------------------- s11
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const steps = ["exercises.py: patches, pixel shuffle, image tokens, the chat, labels, LoRA targets",
      "answers.toml: six questions", "train.py: about 4 minutes, about 4 GB", "make check M=17"].map((s, i) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, 200 + i * 70, `${i + 1}.  ${s}`, { "font-size": 23, ...(i ? { "font-family": K.color.mono } : {}) });
      return r;
    });
    const end = K.text(g, 80, 540, "The same recipe reads forms, labels, charts and screenshots: pictures with a right answer.", { "font-size": 21, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      steps.forEach((r, i) => K.show(r, P(K, t, d, 0.08 + i * 0.12), 6));
      K.show(end, P(K, t, d, 0.7), 8);
    };
  };
})();
