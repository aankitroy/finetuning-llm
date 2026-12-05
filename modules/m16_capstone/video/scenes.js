// M16's video: one drawing per scene in script.toml. Numbers come from the reference run of
// capstone.py (data/reference_run.json, see the README). Pictures that aren't measured say so.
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

  // the reference run (data/reference_run.json)
  const REF = {"base": {"fields": {"vendor": 0.94, "date": 0.56, "amount": 1.0, "currency": 0.94, "category": 0.64, "paid_with": 0.82}, "exact": 0.24}, "exact": {"base": {"value": 0.24, "low": 0.19, "high": 0.31}, "run1": {"value": 0.44, "low": 0.38, "high": 0.51}, "run2": {"value": 0.9, "low": 0.86, "high": 0.94}}, "slices": {"base": {"dated": 0.44, "undated": 0.05}, "run1": {"dated": 0.88, "undated": 0.0}, "run2": {"dated": 0.93, "undated": 0.88}}, "vendorOverlap": 0.82, "trainMinutes": 3, "quants": [{"file": "expenses-q4_k_m.gguf", "gb": 0.99, "agreement": 0.84}, {"file": "expenses-q8_0.gguf", "gb": 1.65, "agreement": 0.98}], "agreeMin": 0.9, "shipped": "expenses-q8_0.gguf", "forcedValid": 1.0, "forcedExact": 0.9};

  // ---------------------------------------------------------------- s01
  S.capstone_loop = (g, K) => {
    const h = heading(g, K, "The capstone: the whole loop, once more");
    const steps = ["check the data", "train", "score by slice", "fix the data", "export", "serve"];
    const boxes = steps.map((s, i) => {
      const b = K.el(g, "g", {});
      box(b, K, 80 + i * 192, 190, 170, 80, s, { size: 20, stroke: i === 3 ? K.color.amber : K.color.cobalt });
      if (i < steps.length - 1) arrow(b, K, 252 + i * 192, 270 + i * 192, 230, K.color.muted);
      return b;
    });
    const back = K.el(g, "g", {});
    K.el(back, "path", { d: "M 741 280 C 741 340, 357 340, 357 280", fill: "none", stroke: K.color.amber, "stroke-width": 3, "stroke-dasharray": "8 6" });
    K.text(back, 549, 360, "found a gap? change the data, train again", { "font-size": 19, "text-anchor": "middle", fill: K.color.amber, "font-weight": 600 });
    const del = K.el(g, "g", {});
    panel(del, K, 80, 420, 1120, 220, { stroke: K.color.moss });
    K.text(del, 104, 466, "What you hand in", { "font-size": 26, "font-weight": 700 });
    ["a dataset card", "the training config", "a report against the base model", "the GGUF file", "your write-up"].forEach((s, i) => {
      K.text(del, 124 + (i % 3) * 340, 520 + Math.floor(i / 3) * 50, `✓ ${s}`, { "font-size": 22, fill: i === 4 ? K.color.moss : K.color.ink, "font-weight": i === 4 ? 700 : 400 });
    });
    K.text(del, 104, 616, "capstone.py makes the first four with your code; the write-up is yours", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      boxes.forEach((b, i) => K.show(b, P(K, t, d, 0.06 + i * 0.07), 6));
      K.show(back, P(K, t, d, 0.5));
      K.show(del, P(K, t, d, 0.66), 8);
    };
  };

  // ---------------------------------------------------------------- s02
  S.note_to_record = (g, K) => {
    const h = heading(g, K, "Messy notes in, one record out");
    const note = K.el(g, "g", {});
    panel(note, K, 80, 150, 1120, 80, { stroke: K.color.muted });
    mono(note, K, 104, 200, [["pls add Uber 23.50 bucks for ride to the airport, 3rd march 2026, amex", K.color.ink]], 22);
    const a = K.el(g, "g", {});
    K.el(a, "line", { x1: 640, y1: 240, x2: 640, y2: 280, stroke: K.color.cobalt, "stroke-width": 3 });
    K.el(a, "path", { d: "M640 292 l-8 -12 h16 z", fill: K.color.cobalt });
    const rec = K.el(g, "g", {});
    panel(rec, K, 80, 300, 1120, 200, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    const rows = [
      ['"vendor": ', '"Uber"', "string"], ['"date": ', '"2026-03-03"', "YYYY-MM-DD or null"],
      ['"amount": ', "23.5", "number"], ['"currency": ', '"USD"', "USD EUR GBP INR JPY"],
      ['"category": ', '"travel"', "one of six"], ['"paid_with": ', '"card"', "card cash transfer, or null"],
    ];
    const lines = rows.map(([k, v, why], i) => {
      const l = K.el(rec, "g", {});
      mono(l, K, 110 + (i % 2) * 560, 350 + Math.floor(i / 2) * 50, [[k, K.color.muted], [v, K.color.cobalt, true]], 22);
      K.text(l, 110 + (i % 2) * 560, 372 + Math.floor(i / 2) * 50, why, { "font-size": 15, fill: K.color.muted });
      return l;
    });
    const sch = K.el(g, "g", {});
    K.text(sch, 80, 560, "The schema: which fields, which types, which values, which may be null.", { "font-size": 22, "font-weight": 700 });
    K.text(sch, 80, 600, `"bucks", "$" and "USD" are all USD; "3rd march" and "2026/03/03" are the same date.`, { "font-size": 20, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(note, P(K, t, d, 0.04), 8);
      K.show(a, P(K, t, d, 0.16));
      K.show(rec, P(K, t, d, 0.18), 6);
      lines.forEach((l, i) => K.show(l, P(K, t, d, 0.22 + i * 0.06), 4));
      K.show(sch, P(K, t, d, 0.62), 8);
    };
  };

  // ---------------------------------------------------------------- s03
  S.check_and_card = (g, K) => {
    const h = heading(g, K, "Check the data before you train on it");
    const left = K.el(g, "g", {});
    panel(left, K, 80, 150, 540, 260, { stroke: K.color.cobalt });
    K.text(left, 104, 194, "check_record, on every gold record", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    [["amount: true", "a bool is not a number"], ['date: "2026-02-30"', "no such day"], ['currency: "usd"', "not an allowed value"]].forEach(([a, b], i) => {
      mono(left, K, 110, 246 + i * 52, [[a, K.color.rose, true]], 20);
      K.text(left, 370, 246 + i * 52, b, { "font-size": 18, fill: K.color.muted });
    });
    const right = K.el(g, "g", {});
    panel(right, K, 660, 150, 540, 260, { stroke: K.color.moss });
    K.text(right, 684, 194, "leakage: test notes in training?", { "font-size": 22, "font-weight": 700, fill: K.color.moss });
    mono(right, K, 690, 246, [["same text:        ", K.color.muted], ["0", K.color.moss, true]], 20);
    mono(right, K, 690, 290, [["after normalising: ", K.color.muted], ["0", K.color.moss, true]], 20);
    mono(right, K, 690, 334, [["test vendors seen: ", K.color.muted], [pc(REF.vendorOverlap), K.color.moss, true]], 20);
    K.text(right, 690, 380, "a quarter of the test notes: vendors in no training file", { "font-size": 16, fill: K.color.muted });
    const card = K.el(g, "g", {});
    panel(card, K, 80, 450, 1120, 180, { stroke: K.color.line });
    K.text(card, 104, 494, "dataset_card.md", { "font-size": 24, "font-weight": 700, "font-family": K.color.mono });
    K.text(card, 104, 534, "where the data came from · how big · what's in it (each field, each value) · the test slices", { "font-size": 19 });
    K.text(card, 104, 570, "the leakage numbers · the licence · its limits", { "font-size": 19 });
    K.text(card, 104, 610, "a deliverable: the next person to use this data reads it first", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(left, P(K, t, d, 0.05), 8);
      K.show(right, P(K, t, d, 0.38), 8);
      K.show(card, P(K, t, d, 0.68), 8);
    };
  };

  // ---------------------------------------------------------------- s04
  S.base_model = (g, K) => {
    const h = heading(g, K, "What the base model gets wrong");
    const sub = K.text(g, 80, 140, "Qwen2.5-1.5B-Instruct, told the schema, on the 200 test notes: each field right", { "font-size": 20, fill: K.color.muted });
    const fields = Object.entries(REF.base.fields);
    const bars = fields.map(([k, v], i) => {
      const b = K.el(g, "g", {});
      K.text(b, 240, 208 + i * 56, k, { "font-size": 22, "text-anchor": "end", "font-family": K.color.mono });
      bar(b, K, 260, 186 + i * 56, 700, v, v < 0.9 ? K.color.rose : K.color.cobalt, pc(v));
      return b;
    });
    const ex = K.el(g, "g", {});
    K.text(ex, 80, 560, `Every field right: ${pc(REF.base.exact)} of the notes.`, { "font-size": 26, "font-weight": 700, fill: K.color.rose });
    K.text(ex, 80, 604, 'It invents categories ("food"), guesses a payment the note never gave, writes dates its own way.', { "font-size": 20, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.04));
      bars.forEach((b, i) => K.show(b, P(K, t, d, 0.1 + i * 0.06), 6));
      K.show(ex, P(K, t, d, 0.62), 8);
    };
  };

  // ---------------------------------------------------------------- s05
  S.one_spelling = (g, K) => {
    const h = heading(g, K, "One right spelling");
    const a = K.el(g, "g", {});
    mono(a, K, 80, 200, [['{"paid_with": "card", "category": "travel", ...}', K.color.muted]], 22);
    mono(a, K, 80, 246, [['{ "vendor" : "Uber" , "date" : "2026-03-03", ...}', K.color.muted]], 22);
    K.text(a, 80, 290, "the same record, other spellings: training would count them wrong", { "font-size": 19, fill: K.color.rose });
    const b = K.el(g, "g", {});
    panel(b, K, 80, 330, 1120, 110, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    mono(b, K, 104, 380, [['{"vendor": "Uber", "date": "2026-03-03", "amount": 23.5, ...}', K.color.cobalt, true]], 22);
    K.text(b, 104, 420, "the canonical target: keys in the schema's order, json.dumps's spacing", { "font-size": 19 });
    const c = K.el(g, "g", {});
    K.text(c, 80, 510, "Two LoRA runs on Qwen2.5-1.5B-Instruct, the same settings, 900 notes each:", { "font-size": 22, "font-weight": 700 });
    K.text(c, 80, 556, `rank 8 · 200 steps · about ${REF.trainMinutes} minutes each · your M7 and M10 code`, { "font-size": 20, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(a, P(K, t, d, 0.05), 8);
      K.show(b, P(K, t, d, 0.35), 8);
      K.show(c, P(K, t, d, 0.68), 8);
    };
  };

  // ---------------------------------------------------------------- s06
  S.headline = (g, K) => {
    const h = heading(g, K, "Both runs beat the base model; run 2 by far");
    const names = [["base", "base model"], ["run1", "run 1 · every note dated"], ["run2", "run 2 · 1 in 5 undated"]];
    const rows = names.map(([k, label], i) => {
      const r = K.el(g, "g", {});
      const e = REF.exact[k];
      K.text(r, 80, 214 + i * 110, label, { "font-size": 22, "font-weight": 600 });
      bar(r, K, 80, 230 + i * 110, 900, e.value, k === "base" ? K.color.muted : K.color.cobalt, `${pc(e.value)}  (${pc(e.low)} to ${pc(e.high)})`, { h: 34 });
      return r;
    });
    const note = K.text(g, 80, 600, "every field right, on the 200 test notes, with the bootstrap interval (your M11 code)", { "font-size": 19, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.08 + i * 0.12), 8));
      K.show(note, P(K, t, d, 0.5));
    };
  };

  // ---------------------------------------------------------------- s07
  S.by_slice = (g, K) => {
    const h = heading(g, K, "By slice: where run 1 fails");
    const head = K.el(g, "g", {});
    K.text(head, 420, 170, "dated notes", { "font-size": 22, "font-weight": 700, "text-anchor": "middle" });
    K.text(head, 920, 170, "undated notes", { "font-size": 22, "font-weight": 700, "text-anchor": "middle", fill: K.color.rose });
    const names = [["base", "base model"], ["run1", "run 1"], ["run2", "run 2"]];
    const rows = names.map(([k, label], i) => {
      const r = K.el(g, "g", {});
      const s = REF.slices[k];
      K.text(r, 80, 232 + i * 90, label, { "font-size": 22, "font-weight": 600 });
      bar(r, K, 220, 210 + i * 90, 360, s.dated, K.color.cobalt, pc(s.dated));
      bar(r, K, 720, 210 + i * 90, 360, s.undated, s.undated < 0.5 ? K.color.rose : K.color.cobalt, pc(s.undated));
      return r;
    });
    const why = K.el(g, "g", {});
    panel(why, K, 80, 490, 1120, 140, { stroke: K.color.rose });
    K.text(why, 104, 536, "Every note run 1 trained on had a date.", { "font-size": 24, "font-weight": 700 });
    K.text(why, 104, 576, 'So it always writes one: "date": null was never a possible answer.', { "font-size": 21 });
    K.text(why, 104, 610, "The vendors, amounts and currencies were fine: one gap, one cause.", { "font-size": 19, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(head, P(K, t, d, 0.05));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.1 + i * 0.1), 6));
      K.show(why, P(K, t, d, 0.5), 8);
    };
  };

  // ---------------------------------------------------------------- s08
  S.fix_the_data = (g, K) => {
    const h = heading(g, K, "The fix is in the data");
    const files = K.el(g, "g", {});
    panel(files, K, 80, 150, 540, 200, { stroke: K.color.rose });
    K.text(files, 104, 194, "dated.jsonl · run 1", { "font-size": 22, "font-weight": 700, "font-family": K.color.mono });
    for (let i = 0; i < 20; i++) K.el(files, "rect", { x: 110 + (i % 10) * 48, y: 220 + Math.floor(i / 10) * 50, width: 38, height: 38, rx: 6, fill: K.color.cobalt, opacity: 0.6 });
    panel(files, K, 660, 150, 540, 200, { stroke: K.color.moss });
    K.text(files, 684, 194, "mixed.jsonl · run 2", { "font-size": 22, "font-weight": 700, "font-family": K.color.mono });
    for (let i = 0; i < 20; i++) K.el(files, "rect", { x: 690 + (i % 10) * 48, y: 220 + Math.floor(i / 10) * 50, width: 38, height: 38, rx: 6, fill: i % 5 === 2 ? K.color.amber : K.color.cobalt, opacity: 0.6 });
    const key = K.el(g, "g", {});
    K.el(key, "rect", { x: 80, y: 372, width: 22, height: 22, rx: 4, fill: K.color.cobalt, opacity: 0.6 });
    K.text(key, 112, 390, "a note with a date", { "font-size": 18 });
    K.el(key, "rect", { x: 320, y: 372, width: 22, height: 22, rx: 4, fill: K.color.amber, opacity: 0.6 });
    K.text(key, 352, 390, '"date": null (about 1 in 5)', { "font-size": 18 });
    K.text(key, 680, 390, "same vendors, settings, steps and test set", { "font-size": 18, fill: K.color.muted });
    const res = K.el(g, "g", {});
    K.text(res, 80, 470, "undated notes right", { "font-size": 22, "font-weight": 700 });
    bar(res, K, 80, 490, 900, REF.slices.run1.undated, K.color.rose, `run 1: ${pc(REF.slices.run1.undated)}`);
    bar(res, K, 80, 540, 900, REF.slices.run2.undated, K.color.moss, `run 2: ${pc(REF.slices.run2.undated)}`);
    K.text(res, 80, 620, "A model learns only what its data shows. Score by slice, find the gap, change the data.", { "font-size": 20, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(files, P(K, t, d, 0.05), 8);
      K.show(key, P(K, t, d, 0.2));
      K.show(res, P(K, t, d, 0.45), 8);
    };
  };

  // ---------------------------------------------------------------- s09
  S.quantize = (g, K) => {
    const h = heading(g, K, "Export: which file to ship?");
    const sub = K.text(g, 80, 140, "run 2 merged with your M14 code, then quantized two ways and served", { "font-size": 20, fill: K.color.muted });
    const rows = REF.quants.map((q, i) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, 222 + i * 110, `${q.file} · ${q.gb.toFixed(2)} GB`, { "font-size": 22, "font-weight": 600, "font-family": K.color.mono });
      const c = q.agreement >= REF.agreeMin ? K.color.moss : K.color.rose;
      bar(r, K, 80, 238 + i * 110, 640, q.agreement, c, "", { h: 34 });
      K.text(r, 740, 263 + i * 110, `same record as MLX: ${pc(q.agreement)}`, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, fill: c });
      return r;
    });
    const line = K.el(g, "g", {});
    const x = 80 + 640 * REF.agreeMin;
    K.el(line, "line", { x1: x, y1: 180, x2: x, y2: 400, stroke: K.color.ink, "stroke-width": 2, "stroke-dasharray": "6 5" });
    K.text(line, x, 172, `the checkpoint: at least ${pc(REF.agreeMin)}`, { "font-size": 17, "text-anchor": "middle", fill: K.color.muted });
    const why = K.el(g, "g", {});
    panel(why, K, 80, 450, 1120, 170, { stroke: K.color.moss });
    K.text(why, 104, 496, `Shipped: ${REF.shipped}, the smallest file that passes.`, { "font-size": 24, "font-weight": 700, fill: K.color.moss });
    K.text(why, 104, 540, "A fine-tune changes the weights a little; Q4's rounding can undo some of that.", { "font-size": 20 });
    K.text(why, 104, 580, "What quantizing costs depends on the model and the task: measure it on yours.", { "font-size": 20, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.04));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.12 + i * 0.14), 8));
      K.show(line, P(K, t, d, 0.42));
      K.show(why, P(K, t, d, 0.6), 8);
    };
  };

  // ---------------------------------------------------------------- s10
  S.forced = (g, K) => {
    const h = heading(g, K, "Forcing the shape");
    const left = K.el(g, "g", {});
    panel(left, K, 80, 150, 540, 300, { stroke: K.color.cobalt });
    K.text(left, 104, 194, "constrained decoding", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    mono(left, K, 110, 246, [['{"vendor": "Uber", "date": ', K.color.ink]], 19);
    [["\"2026-", K.color.moss, "✓ a date"], ["null", K.color.moss, "✓ null"], ["\"next", K.color.rose, "✗ not a date"], ["}", K.color.rose, "✗ fields missing"]].forEach(([tok, c, why], i) => {
      mono(left, K, 130, 292 + i * 38, [[tok.padEnd(9), c, true]], 19);
      K.text(left, 300, 292 + i * 38, why, { "font-size": 17, fill: c });
    });
    K.text(left, 104, 436, "a grammar, built from the schema, allows only these tokens", { "font-size": 16, fill: K.color.muted });
    const right = K.el(g, "g", {});
    panel(right, K, 660, 150, 540, 300, { stroke: K.color.moss });
    K.text(right, 684, 194, "served with the schema forced", { "font-size": 24, "font-weight": 700, fill: K.color.moss });
    K.text(right, 684, 260, `valid records: ${pc(REF.forcedValid)}`, { "font-size": 34, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss });
    K.text(right, 684, 320, `every field right: ${pc(REF.forcedExact)}`, { "font-size": 26, "font-family": K.color.mono });
    K.text(right, 684, 380, "the shape is guaranteed;", { "font-size": 19 });
    K.text(right, 684, 410, "the values still need the training", { "font-size": 19, fill: K.color.muted });
    const end = K.text(g, 80, 540, "A grammar decides which tokens may come next. It doesn't know what the note says.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(left, P(K, t, d, 0.05), 8);
      K.show(right, P(K, t, d, 0.45), 8);
      K.show(end, P(K, t, d, 0.72), 8);
    };
  };

  // ---------------------------------------------------------------- s11
  S.writeup = (g, K) => {
    const h = heading(g, K, "Write it up, then take your own task through");
    const w = K.el(g, "g", {});
    panel(w, K, 80, 150, 540, 300, { stroke: K.color.moss });
    K.text(w, 104, 194, "writeup.md", { "font-size": 24, "font-weight": 700, "font-family": K.color.mono });
    ["What I built", "The data", "What worked", "What didn't", "What I'd do next"].forEach((s, i) => {
      K.text(w, 110, 242 + i * 40, `## ${s}`, { "font-size": 20, "font-family": K.color.mono, fill: K.color.moss });
    });
    K.text(w, 104, 436, "in your own words: 30 words a section at least", { "font-size": 16, fill: K.color.muted });
    const t2 = K.el(g, "g", {});
    panel(t2, K, 660, 150, 540, 300, { stroke: K.color.cobalt });
    K.text(t2, 684, 194, "capstone.py --task your_folder", { "font-size": 22, "font-weight": 700, "font-family": K.color.mono });
    [["support bot", "SFT, then DPO (M12)"], ["structured extractor", "this one"], ["code helper", "SFT, then GRPO (M13)"], ["your writing style", "curation (M9), DPO"]].forEach(([a, b], i) => {
      K.text(t2, 690, 248 + i * 46, a, { "font-size": 20, "font-weight": 600 });
      K.text(t2, 940, 248 + i * 46, b, { "font-size": 18, fill: K.color.muted });
    });
    K.text(t2, 684, 436, "a task.toml, data, and a schema or a score function", { "font-size": 16, fill: K.color.muted });
    const end = K.text(g, 80, 540, "make check M=16: your code, your run, your write-up. Then it's yours.", { "font-size": 24, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(w, P(K, t, d, 0.05), 8);
      K.show(t2, P(K, t, d, 0.4), 8);
      K.show(end, P(K, t, d, 0.75), 8);
    };
  };
})();
