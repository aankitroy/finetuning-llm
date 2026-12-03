// M13's video: one drawing per scene in script.toml. Numbers come from the lesson and the reference
// run of train.py (data/reference_run.json, see the README). Pictures that aren't measured say so.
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

  // a small deterministic "random" number in [0, 1) for item k
  const rnd = (k) => {
    const x = Math.sin(k * 12.9898 + 78.233) * 43758.5453;
    return x - Math.floor(x);
  };

  // grey "lines of text" standing for a written answer (a picture, not real text)
  function lines(g, K, x, y, w, n, k) {
    for (let j = 0; j < n; j++) {
      K.el(g, "rect", { x, y: y + j * 16, width: w * (0.55 + 0.45 * rnd(k * 7 + j)), height: 8, rx: 4, fill: K.color.line });
    }
  }

  // the reference run (data/reference_run.json)
  const LENA = [
    "Lena buys 21 chairs at $16 each and 22 lamps at $7 each, and pays with $700.",
    "How many dollars of change does Lena get?",
  ];
  const USED = [48, 40, 48, 32, 40, 56, 48, 40, 56, 56, 40, 56, 64, 56, 40, 40, 56, 48, 48, 56, 64, 40, 56, 32, 40,
    40, 40, 64, 56, 24, 48, 32, 32, 24, 48, 48, 32, 40, 32, 8, 48, 48, 32, 40, 16, 16, 16, 16, 16, 32];
  const REWARD = [0.406, 0.516, 0.594, 0.328, 0.594, 0.453, 0.5, 0.484, 0.688, 0.531, 0.469, 0.688, 0.594, 0.828,
    0.453, 0.391, 0.75, 0.625, 0.344, 0.547, 0.656, 0.547, 0.578, 0.875, 0.375, 0.609, 0.797, 0.453, 0.672, 0.766,
    0.766, 0.438, 0.812, 0.859, 0.859, 0.594, 0.781, 0.719, 0.719, 0.641, 0.609, 0.766, 0.672, 0.672, 0.953, 0.562,
    0.484, 0.953, 0.797, 0.766];

  // ---------------------------------------------------------------- s01
  S.problem = (g, K) => {
    const h = heading(g, K, "Learning from its own tries");
    const cols = [
      ["M10 · SFT", "learned from", "one written answer", K.color.muted],
      ["M12 · DPO", "learned from", "fixed pairs", K.color.muted],
      ["M13 · GRPO", "learns from", "its own tries", K.color.cobalt],
    ].map(([name, a, b, color], i) => {
      const c = K.el(g, "g", {});
      const x = 80 + i * 380;
      panel(c, K, x, 124, 360, 240, i === 2 ? { fill: K.color.cobaltSoft, stroke: K.color.cobalt } : {});
      K.text(c, x + 24, 164, name, { "font-size": 24, "font-weight": 700, fill: color });
      K.text(c, x + 24, 196, a, { "font-size": 18, fill: K.color.muted });
      K.text(c, x + 24, 226, b, { "font-size": 23, "font-weight": 700 });
      return c;
    });
    // what each learned from
    const sft = K.el(g, "g", {});
    K.el(sft, "rect", { x: 104, y: 248, width: 312, height: 92, rx: 10, fill: K.color.paper, stroke: K.color.moss, "stroke-width": 2 });
    K.text(sft, 120, 274, "the answer, written out", { "font-size": 16, "font-weight": 600, fill: K.color.moss });
    lines(sft, K, 120, 290, 280, 3, 1);
    const dpo = K.el(g, "g", {});
    [["chosen ✓", K.color.moss], ["rejected ✗", K.color.rose]].forEach(([s, color], j) => {
      const x = 484 + j * 160;
      K.el(dpo, "rect", { x, y: 248, width: 148, height: 92, rx: 10, fill: K.color.paper, stroke: color, "stroke-width": 2 });
      K.text(dpo, x + 14, 274, s, { "font-size": 16, "font-weight": 700, fill: color });
      lines(dpo, K, x + 14, 290, 120, 3, 4 + j);
    });
    const loop = [
      ["1", "writes answers while it learns"],
      ["2", "code checks each one"],
      ["3", "better tries: more likely"],
    ].map(([n, s], i) => {
      const r = K.el(g, "g", {});
      const y = 268 + i * 34;
      K.el(r, "circle", { cx: 876, cy: y - 6, r: 13, fill: K.color.cobalt });
      K.text(r, 876, y, n, { "font-size": 16, "font-weight": 700, fill: K.color.paper, "text-anchor": "middle" });
      K.text(r, 900, y, s, { "font-size": 19 });
      return r;
    });
    const before = K.el(g, "g", {});
    K.el(before, "path", { d: "M90 380 v14 h720 v-14", fill: "none", stroke: K.color.muted, "stroke-width": 2 });
    K.text(before, 450, 422, "both written before training", { "font-size": 20, fill: K.color.muted, "text-anchor": "middle" });
    // a word problem: one right number
    const word = K.el(g, "g", {});
    panel(word, K, 80, 446, 1120, 240, { stroke: K.color.moss });
    K.text(word, 104, 486, "That needs a task with one right answer: a word problem", { "font-size": 23, "font-weight": 700 });
    mono(word, K, 104, 526, [[LENA[0], K.color.ink]], 18);
    mono(word, K, 104, 554, [[LENA[1], K.color.ink]], 18);
    const one = K.el(g, "g", {});
    K.text(one, 104, 628, "exactly one right number:", { "font-size": 22 });
    K.text(one, 384, 632, "210", { "font-size": 44, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss });
    const ver = K.el(g, "g", {});
    K.el(ver, "rect", { x: 640, y: 584, width: 536, height: 78, rx: 12, fill: K.color.paper, stroke: K.color.moss, "stroke-width": 3 });
    K.text(ver, 908, 618, "a verifiable reward", { "font-size": 26, "font-weight": 700, fill: K.color.moss, "text-anchor": "middle" });
    K.text(ver, 908, 646, "code checks it exactly: no judge", { "font-size": 18, fill: K.color.muted, "text-anchor": "middle" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(cols[0], P(K, t, d, 0.02), 6);
      K.show(sft, P(K, t, d, 0.09));
      K.show(cols[1], P(K, t, d, 0.18), 6);
      K.show(dpo, P(K, t, d, 0.23));
      K.show(before, P(K, t, d, 0.3));
      K.show(cols[2], P(K, t, d, 0.39), 6);
      loop.forEach((r, i) => K.show(r, P(K, t, d, [0.49, 0.56, 0.63][i])));
      K.show(word, P(K, t, d, 0.75), 8);
      K.show(one, P(K, t, d, 0.84));
      K.show(ver, P(K, t, d, 0.94));
    };
  };

  // ---------------------------------------------------------------- s02
  S.task = (g, K) => {
    const h = heading(g, K, "The task: word problems");
    const tLabel = K.text(g, 80, 154, "made by code, 5 templates:", { "font-size": 20, fill: K.color.muted });
    let cx = 352;
    const chips = ["boxes", "change", "wages", "share", "garden"].map((s) => {
      const w = s.length * 12 + 36;
      const b = box(g, K, cx, 124, w, 44, s, { size: 19, mono: true, stroke: s === "change" ? K.color.cobalt : K.color.line, ink: s === "change" ? K.color.cobalt : K.color.ink });
      cx += w + 12;
      return b.b;
    });
    const q = K.el(g, "g", {});
    panel(q, K, 80, 188, 1120, 116, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(q, 104, 230, LENA[0], { "font-size": 24 });
    K.text(q, 104, 270, LENA[1], { "font-size": 24 });
    const ans = K.el(g, "g", {});
    K.text(ans, 1176, 272, "answer: 210", { "font-size": 26, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss, "text-anchor": "end" });
    // splits
    const split = K.el(g, "g", {});
    panel(split, K, 80, 326, 540, 198);
    K.text(split, 104, 364, "4000 to train, 500 to test", { "font-size": 22, "font-weight": 700 });
    K.el(split, "rect", { x: 104, y: 386, width: 432, height: 50, rx: 6, fill: K.color.cobalt });
    K.el(split, "rect", { x: 544, y: 386, width: 52, height: 50, rx: 6, fill: K.color.amber });
    K.text(split, 104, 466, "4000 train", { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt });
    K.text(split, 596, 466, "500 test", { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: K.color.amber, "text-anchor": "end" });
    K.text(split, 104, 504, "never the same question in both", { "font-size": 18, fill: K.color.muted });
    // format
    const fmt = K.el(g, "g", {});
    panel(fmt, K, 660, 326, 540, 198);
    K.text(fmt, 684, 364, "a reply, and its last line", { "font-size": 22, "font-weight": 700 });
    mono(fmt, K, 684, 398, [["21 × 16 = 336", K.color.muted]], 19);
    mono(fmt, K, 684, 424, [["22 × 7 = 154", K.color.muted]], 19);
    mono(fmt, K, 684, 450, [["700 − 490 = 210", K.color.muted]], 19);
    K.el(fmt, "rect", { x: 676, y: 466, width: 186, height: 38, rx: 8, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    mono(fmt, K, 688, 492, [["Answer: 210", K.color.cobalt, true]], 21);
    K.text(fmt, 884, 492, "so code can find it", { "font-size": 18, fill: K.color.muted });
    // the model
    const model = K.el(g, "g", {});
    panel(model, K, 80, 546, 1120, 140);
    K.text(model, 104, 582, "Qwen2.5-1.5B-Instruct, before any training here", { "font-size": 21, "font-weight": 700 });
    const rows = [["writes Answer:", 0.982, "98.2%"], ["gets it right", 0.736, "73.6%"]].map(([s, v, txt], i) => {
      const r = K.el(g, "g", {});
      const y = 600 + i * 40;
      K.text(r, 104, y + 22, s, { "font-size": 19 });
      bar(r, K, 280, y, 360, v, K.color.cobalt, txt, { h: 28, size: 21 });
      return r;
    });
    const base = K.el(g, "g", {});
    K.text(base, 900, 628, "M13's SFT baseline", { "font-size": 26, "font-weight": 700, fill: K.color.cobalt });
    K.text(base, 900, 658, "Qwen fine-tuned it already", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(tLabel, P(K, t, d, 0.02));
      chips.forEach((c, i) => K.show(c, P(K, t, d, 0.03 + i * 0.015, 0.03), 6));
      K.show(q, P(K, t, d, 0.13), 6);
      K.show(ans, P(K, t, d, 0.37));
      K.show(split, P(K, t, d, 0.4), 6);
      K.show(fmt, P(K, t, d, 0.55), 6);
      K.show(model, P(K, t, d, 0.66), 6);
      K.show(rows[0], P(K, t, d, 0.72));
      K.show(rows[1], P(K, t, d, 0.84));
      K.show(base, P(K, t, d, 0.94));
    };
  };

  // ---------------------------------------------------------------- s03
  S.reward = (g, K) => {
    const h = heading(g, K, "A reward code can check");
    const f = K.el(g, "g", {});
    panel(f, K, 80, 124, 1120, 104, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    mono(f, K, 104, 166, [["reward = ", K.color.ink, true], ["1", K.color.moss, true], ["  if it stopped by itself and its last Answer: is right", K.color.ink]], 20);
    const zero = mono(g, K, 104, 206, [["         ", K.color.ink], ["0", K.color.rose, true], ["  otherwise: nothing in between, nothing judged", K.color.ink]], 20);
    const intro = K.text(g, 80, 264, "For a problem whose answer is 412:", { "font-size": 19, fill: K.color.muted });
    const rows = [
      ["23 * 17 = 391 ⏎ 391 + 21 = 412 ⏎ Answer: 412", "stopped by itself", 1],
      ["23 * 17 = 391 ⏎ 391 + 21 = 412 ⏎ Answer: 412", "cut off at the token limit", 0],
      ["Answer: 400 ⏎ Wait, I added wrong. ⏎ Answer: 412", "the last Answer: counts", 1],
      ["So the total is \\boxed{412}.", "right, but not the format", 0],
    ].map(([s, note, r], i) => {
      const row = K.el(g, "g", {});
      const y = 280 + i * 62;
      const color = r ? K.color.moss : K.color.rose;
      K.el(row, "rect", { x: 80, y, width: 1120, height: 52, rx: 10, fill: K.color.paper, stroke: color, "stroke-width": 2 });
      mono(row, K, 100, y + 33, [[s, K.color.ink]], 17);
      K.text(row, 720, y + 33, note, { "font-size": 19, fill: K.color.muted });
      K.text(row, 1176, y + 38, String(r), { "font-size": 30, "font-weight": 700, "font-family": K.color.mono, fill: color, "text-anchor": "end" });
      return row;
    });
    const why = K.el(g, "g", {});
    panel(why, K, 80, 540, 1120, 146, { stroke: K.color.amber });
    K.text(why, 104, 580, "Why not the smaller Qwen2.5-0.5B-Instruct?", { "font-size": 23, "font-weight": 700, fill: K.color.amber });
    K.text(why, 104, 618, "It writes \\boxed{} instead of Answer: most of the time,", { "font-size": 21 });
    K.text(why, 104, 652, "so GRPO would mostly teach it the format, not arithmetic.", { "font-size": 21 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(f, P(K, t, d, 0.04), 6);
      K.show(zero, P(K, t, d, 0.27));
      K.show(intro, P(K, t, d, 0.1));
      K.show(rows[0], P(K, t, d, 0.13), 6);
      K.show(rows[2], P(K, t, d, 0.2), 6);
      K.show(rows[1], P(K, t, d, 0.35), 6);
      K.show(rows[3], P(K, t, d, 0.5), 6);
      K.show(why, P(K, t, d, 0.66), 8);
    };
  };

  // ---------------------------------------------------------------- s04
  S.group = (g, K) => {
    const h = heading(g, K, "A group of tries");
    const q = K.el(g, "g", {});
    panel(q, K, 80, 124, 1120, 86);
    mono(q, K, 104, 160, [[LENA[0], K.color.ink]], 18);
    mono(q, K, 104, 190, [[LENA[1], K.color.ink]], 18);
    const model = K.el(g, "g", {});
    box(model, K, 80, 350, 220, 84, "Qwen 1.5B", { size: 24, stroke: K.color.cobalt, ink: K.color.cobalt });
    K.text(model, 190, 466, "8 times", { "font-size": 20, "font-weight": 700, "text-anchor": "middle" });
    const temp = K.text(g, 190, 494, "temperature 1.0", { "font-size": 18, fill: K.color.muted, "text-anchor": "middle" });
    const fan = K.el(g, "g", {});
    K.el(fan, "line", { x1: 300, y1: 392, x2: 344, y2: 392, stroke: K.color.cobalt, "stroke-width": 3 });
    K.el(fan, "path", { d: "M344 311 V473", fill: "none", stroke: K.color.cobalt, "stroke-width": 3 });
    [311, 473].forEach((y) => arrow(fan, K, 344, 372, y, K.color.cobalt));
    // eight tries (a picture): right ones write each step out, wrong ones rush
    const answers = [210, 258, 210, 210, 490, 258, 210, 210];
    const cards = answers.map((a, k) => {
      const right = a === 210;
      const x = 380 + (k % 4) * 205;
      const y = 236 + Math.floor(k / 4) * 166;
      const c = K.el(g, "g", { transform: `translate(${x} ${y})` });
      const rect = K.el(c, "rect", { width: 190, height: 150, rx: 10, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
      K.text(c, 14, 26, `try ${k + 1}`, { "font-size": 16, "font-weight": 600, fill: K.color.muted });
      lines(c, K, 14, 42, 160, right ? 4 : 2, k + 20);
      const txt = mono(c, K, 14, 134, [[`Answer: ${a}`, K.color.ink, true]], 19);
      const badge = K.el(c, "g", {});
      K.el(badge, "circle", { cx: 166, cy: 22, r: 15, fill: right ? K.color.moss : K.color.rose });
      K.text(badge, 166, 29, right ? "1" : "0", { "font-size": 19, "font-weight": 700, fill: K.color.paper, "text-anchor": "middle", "font-family": K.color.mono });
      return { c, rect, txt, badge, right };
    });
    const grp = K.el(g, "g", {});
    K.el(grp, "path", { d: "M380 580 v12 h805 v-12", fill: "none", stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(grp, 782, 626, "a group: 8 tries at one problem", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt, "text-anchor": "middle" });
    const score = K.text(g, 782, 664, "code scores each: 1 or 0 (here, 5 of 8 right)", { "font-size": 20, "text-anchor": "middle" });
    const pic = K.text(g, 80, 664, "(a picture)", { "font-size": 16, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(q, P(K, t, d, 0.02), 6);
      K.show(model, P(K, t, d, 0.08));
      K.show(temp, P(K, t, d, 0.18));
      K.show(fan, P(K, t, d, 0.27));
      K.show(pic, P(K, t, d, 0.3));
      cards.forEach((cd, i) => K.show(cd.c, P(K, t, d, 0.3 + i * 0.025, 0.04), 8));
      K.show(grp, P(K, t, d, 0.56));
      const ok = P(K, t, d, 0.66);
      const bad = P(K, t, d, 0.79);
      cards.forEach((cd) => {
        const p = cd.right ? ok : bad;
        const color = cd.right ? K.color.moss : K.color.rose;
        cd.rect.setAttribute("stroke", p > 0.5 ? color : K.color.line);
        cd.txt.firstChild.setAttribute("fill", p > 0.5 ? color : K.color.ink);
        cd.badge.style.opacity = P(K, t, d, 0.88);
      });
      K.show(score, P(K, t, d, 0.88));
    };
  };

  // ---------------------------------------------------------------- s05
  S.advantages = (g, K) => {
    const h = heading(g, K, "Group-relative advantages");
    const f = K.el(g, "g", {});
    panel(f, K, 80, 124, 1120, 90, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    mono(f, K, 104, 164, [["advantage = ", K.color.cobalt, true], ["(reward − group mean) / (group std + eps)", K.color.ink, true]], 21);
    K.text(f, 104, 196, "above the group's average: +, made more likely · below: −, made less likely", { "font-size": 17, fill: K.color.muted });
    // 1, 0, 0, 0
    const left = K.el(g, "g", {});
    panel(left, K, 80, 236, 680, 450);
    K.text(left, 104, 274, "rewards 1, 0, 0, 0", { "font-size": 23, "font-weight": 700 });
    const rs = [1, 0, 0, 0];
    rs.forEach((r, i) => K.tile(left, 140 + i * 150, 292, 100, 50, String(r), { size: 24, fill: r ? K.color.moss : K.color.surface, ink: r ? K.color.paper : K.color.ink }));
    const stats = mono(g, K, 104, 374, [["mean 0.25 · std 0.43", K.color.muted]], 19);
    const Y0 = 540;
    const axis = K.el(g, "g", {});
    K.el(axis, "line", { x1: 104, y1: Y0, x2: 736, y2: Y0, stroke: K.color.muted, "stroke-width": 2 });
    K.text(axis, 736, Y0 - 8, "0", { "font-size": 16, fill: K.color.muted, "text-anchor": "end", "font-family": K.color.mono });
    const advs = [1.73, -0.58, -0.58, -0.58];
    const bars = advs.map((a, i) => {
      const cx = 190 + i * 150;
      const color = a > 0 ? K.color.moss : K.color.rose;
      const rect = K.el(g, "rect", { x: cx - 30, y: Y0, width: 60, height: 0, rx: 4, fill: color });
      const lab = K.text(g, cx, a > 0 ? Y0 - 60 * a - 12 : Y0 + 60 * -a + 28, (a > 0 ? "+" : "−") + Math.abs(a).toFixed(2), {
        "font-size": 22, "font-weight": 700, "font-family": K.color.mono, fill: color, "text-anchor": "middle",
      });
      return { rect, lab, a };
    });
    const lone = K.text(g, 104, 664, "the lone right answer: a surprise, so it counts a lot", { "font-size": 18, fill: K.color.muted });
    // 1, 1, 1, 1
    const right = K.el(g, "g", {});
    panel(right, K, 800, 236, 400, 450);
    K.text(right, 824, 274, "rewards 1, 1, 1, 1", { "font-size": 23, "font-weight": 700 });
    [0, 1, 2, 3].forEach((i) => K.tile(right, 830 + i * 88, 292, 70, 50, "1", { size: 24, fill: K.color.moss, ink: K.color.paper }));
    mono(right, K, 824, 374, [["mean 1 · std 0", K.color.muted]], 19);
    K.el(right, "line", { x1: 824, y1: Y0, x2: 1176, y2: Y0, stroke: K.color.muted, "stroke-width": 2 });
    const zeros = K.el(g, "g", {});
    [0, 1, 2, 3].forEach((i) => K.text(zeros, 865 + i * 88, Y0 - 12, "0", { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, "text-anchor": "middle", fill: K.color.muted }));
    const skip = K.el(g, "g", {});
    K.text(skip, 824, 606, "all agree: advantages all 0", { "font-size": 20 });
    K.text(skip, 824, 646, "skipped: it teaches nothing", { "font-size": 21, "font-weight": 700, fill: K.color.amber });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(f, P(K, t, d, 0.15), 6);
      K.show(left, P(K, t, d, 0.43), 6);
      K.show(stats, P(K, t, d, 0.48));
      K.show(axis, P(K, t, d, 0.5));
      bars.forEach((b) => {
        const p = P(K, t, d, b.a > 0 ? 0.55 : 0.66, 0.06);
        const hgt = 60 * Math.abs(b.a) * p;
        b.rect.setAttribute("height", hgt);
        b.rect.setAttribute("y", b.a > 0 ? Y0 - hgt : Y0);
        b.lab.style.opacity = p;
      });
      K.show(lone, P(K, t, d, 0.72));
      K.show(right, P(K, t, d, 0.78), 6);
      K.show(zeros, P(K, t, d, 0.84));
      K.show(skip, P(K, t, d, 0.9));
    };
  };

  // ---------------------------------------------------------------- s06
  S.ppo_vs_grpo = (g, K) => {
    const h = heading(g, K, "PPO vs GRPO");
    const ppo = K.el(g, "g", {});
    panel(ppo, K, 80, 124, 540, 326);
    K.text(ppo, 104, 166, "PPO", { "font-size": 28, "font-weight": 700 });
    K.text(ppo, 176, 166, "classic RLHF", { "font-size": 18, fill: K.color.muted });
    K.text(ppo, 104, 210, "was this answer better than usual?", { "font-size": 20 });
    const vm = box(ppo, K, 104, 232, 492, 64, "a value model", { size: 24, stroke: K.color.rose, ink: K.color.rose });
    const vmCap = K.el(g, "g", {});
    K.text(vmCap, 104, 334, "a second network, as big as the model,", { "font-size": 19, fill: K.color.muted });
    K.text(vmCap, 104, 362, "that guesses the reward to expect", { "font-size": 19, fill: K.color.muted });
    K.text(vmCap, 104, 416, "trained alongside the model", { "font-size": 19, "font-weight": 600 });
    const strike = K.el(g, "g", {});
    K.el(strike, "line", { x1: 262, y1: 265, x2: 438, y2: 265, stroke: K.color.rose, "stroke-width": 3 });
    K.text(strike, 596, 210, "✗ GRPO drops it", { "font-size": 17, "font-weight": 700, fill: K.color.rose, "text-anchor": "end" });
    const grpo = K.el(g, "g", {});
    panel(grpo, K, 660, 124, 540, 326, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(grpo, 684, 166, "GRPO", { "font-size": 28, "font-weight": 700, fill: K.color.cobalt });
    K.text(grpo, 780, 166, "DeepSeekMath, 2024", { "font-size": 18, fill: K.color.muted });
    K.text(grpo, 684, 210, "was this answer better than usual?", { "font-size": 20 });
    const avg = K.el(g, "g", {});
    box(avg, K, 684, 232, 492, 64, "the group's own average", { size: 24, stroke: K.color.moss, ink: K.color.moss });
    const more = K.el(g, "g", {});
    K.text(more, 684, 334, "8 answers per problem, measured", { "font-size": 19, fill: K.color.muted });
    K.text(more, 684, 416, "more answers written, one network fewer", { "font-size": 19, "font-weight": 600, fill: K.color.cobalt });
    // the reference: the adapter switched off
    const ref = K.el(g, "g", {});
    panel(ref, K, 80, 474, 1120, 212);
    K.text(ref, 104, 512, "The reference: the starting model, to stay near", { "font-size": 22, "font-weight": 700 });
    box(ref, K, 104, 536, 340, 72, "Qwen 1.5B, frozen", { size: 22 });
    K.text(ref, 470, 582, "+", { "font-size": 32, "font-weight": 700 });
    const adapter = box(ref, K, 506, 536, 220, 72, "LoRA adapter", { size: 22, stroke: K.color.cobalt, ink: K.color.cobalt });
    const onoff = K.el(g, "g", {});
    mono(onoff, K, 760, 566, [["adapter on  ", K.color.cobalt, true], ["→ the model in training", K.color.ink]], 18);
    mono(onoff, K, 760, 600, [["adapter off ", K.color.muted, true], ["→ the reference", K.color.ink]], 18);
    const copy = K.text(g, 104, 658, "No second copy in memory.", { "font-size": 23, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(ppo, P(K, t, d, 0.02), 6);
      K.show(vm.b, P(K, t, d, 0.12));
      K.show(vmCap, P(K, t, d, 0.24));
      K.show(grpo, P(K, t, d, 0.41), 6);
      K.show(strike, P(K, t, d, 0.44));
      K.show(avg, P(K, t, d, 0.48));
      K.show(more, P(K, t, d, 0.55));
      K.show(ref, P(K, t, d, 0.65), 8);
      K.show(onoff, P(K, t, d, 0.79));
      adapter.b.style.opacity = 1 - 0.65 * P(K, t, d, 0.86, 0.04) * (1 - P(K, t, d, 0.93, 0.04));
      K.show(copy, P(K, t, d, 0.94));
    };
  };

  // ---------------------------------------------------------------- s07
  S.loss = (g, K) => {
    const h = heading(g, K, "The GRPO loss, per token");
    const eqs = [
      [["ratio ", K.color.cobalt, true], ["= exp(logp − old_logp)", K.color.ink]],
      [["clip  ", K.color.amber, true], ["= the ratio held within 0.8 … 1.2", K.color.ink]],
      [["KL    ", K.color.rose, true], ["= exp(d) − d − 1,  d = ref_logp − logp", K.color.ink]],
      [["loss  ", K.color.ink, true], ["= −min(ratio×A, clip×A) + β×KL", K.color.ink, true]],
    ].map((pieces, i) => mono(g, K, 80, 152 + i * 40, pieces, 20));
    const beta = K.text(g, 80, 306, "β = 0.04 · A: the answer's advantage · averaged over each answer's tokens", { "font-size": 17, fill: K.color.muted });
    // the clip band
    const X = (r) => 120 + ((r - 0.6) / 0.8) * 560;
    const band = K.el(g, "g", {});
    K.text(band, 80, 352, "clip: one batch can't push a token too far", { "font-size": 19, "font-weight": 600, fill: K.color.amber });
    K.el(band, "rect", { x: X(0.8), y: 370, width: X(1.2) - X(0.8), height: 40, fill: K.color.amber, opacity: 0.18 });
    K.el(band, "line", { x1: X(0.6), y1: 410, x2: X(1.4), y2: 410, stroke: K.color.muted, "stroke-width": 2 });
    [0.8, 1.2].forEach((v) => K.el(band, "line", { x1: X(v), y1: 364, x2: X(v), y2: 416, stroke: K.color.amber, "stroke-width": 3 }));
    [0.8, 1.0, 1.2].forEach((v) => K.text(band, X(v), 438, v.toFixed(1), { "font-size": 16, fill: K.color.muted, "text-anchor": "middle", "font-family": K.color.mono }));
    K.text(band, X(1.4), 438, "ratio", { "font-size": 16, fill: K.color.muted, "text-anchor": "end" });
    const dot = K.el(g, "g", {});
    K.el(dot, "circle", { cx: X(1), cy: 390, r: 10, fill: K.color.moss });
    // the KL estimate as a function of d
    const KX = (v) => 820 + ((v + 2) / 4) * 350;
    const KY = (k) => 420 - (k / 4.4) * 250;
    const plot = K.el(g, "g", {});
    K.text(plot, 800, 152, "KL estimate", { "font-size": 19, "font-weight": 600, fill: K.color.rose });
    K.el(plot, "line", { x1: KX(-2), y1: KY(0), x2: KX(2), y2: KY(0), stroke: K.color.muted, "stroke-width": 2 });
    K.el(plot, "line", { x1: KX(0), y1: KY(0), x2: KX(0), y2: KY(4.4), stroke: K.color.line, "stroke-width": 2, "stroke-dasharray": "5 5" });
    let path = "";
    for (let v = -2; v <= 2.001; v += 0.05) path += `${path ? "L" : "M"}${KX(v).toFixed(1)} ${KY(Math.exp(v) - v - 1).toFixed(1)} `;
    const curve = K.el(plot, "path", { d: path, fill: "none", stroke: K.color.rose, "stroke-width": 4 });
    [-2, 0, 2].forEach((v) => K.text(plot, KX(v), KY(0) + 24, String(v), { "font-size": 15, fill: K.color.muted, "text-anchor": "middle", "font-family": K.color.mono }));
    K.text(plot, KX(2), KY(0) + 46, "d", { "font-size": 16, fill: K.color.muted, "text-anchor": "end", "font-family": K.color.mono });
    K.text(plot, KX(-2), KY(0) + 46, "0 when they agree, never below", { "font-size": 15, fill: K.color.muted });
    // one update per batch
    const one = K.el(g, "g", {});
    panel(one, K, 80, 476, 1120, 210, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(one, 104, 514, "Here: one update per batch", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    mono(one, K, 104, 552, [["old_logp = logp  →  ratio = 1  →  nothing clips", K.color.ink, true]], 19);
    const tokRows = [["right answer, A = +1.73", K.color.moss, -1, "↑ each token pushed up"], ["wrong answer, A = −0.58", K.color.rose, 1, "↓ each token pushed down"]].map(([s, color, dir, note], i) => {
      const r = K.el(g, "g", {});
      const y = 580 + i * 50;
      K.text(r, 104, y + 26, s, { "font-size": 19, "font-weight": 600, fill: color });
      const toks = K.el(r, "g", {});
      for (let k = 0; k < 7; k++) K.el(toks, "rect", { x: 400 + k * 52, y: y + 6, width: 44, height: 28, rx: 6, fill: K.color.paper, stroke: color, "stroke-width": 2 });
      K.text(r, 790, y + 26, note, { "font-size": 19, "font-weight": 600, fill: color });
      return { r, toks, dir };
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(eqs[0], P(K, t, d, 0.09));
      K.show(eqs[1], P(K, t, d, 0.27));
      K.show(band, P(K, t, d, 0.3));
      K.show(eqs[2], P(K, t, d, 0.48));
      K.show(plot, P(K, t, d, 0.5));
      const len = curve.getTotalLength ? curve.getTotalLength() : 1000;
      curve.setAttribute("stroke-dasharray", len);
      curve.setAttribute("stroke-dashoffset", len * (1 - P(K, t, d, 0.52, 0.1)));
      K.show(eqs[3], P(K, t, d, 0.62));
      K.show(beta, P(K, t, d, 0.66));
      K.show(one, P(K, t, d, 0.74), 8);
      K.show(dot, P(K, t, d, 0.78));
      tokRows.forEach((row, i) => {
        const p = P(K, t, d, 0.89 + i * 0.04, 0.05);
        K.show(row.r, p);
        row.toks.setAttribute("transform", `translate(0 ${row.dir * 8 * P(K, t, d, 0.92 + i * 0.03, 0.04)})`);
      });
    };
  };

  // ---------------------------------------------------------------- s08
  S.training = (g, K) => {
    const h = heading(g, K, "Training");
    let cx = 80;
    const chips = ["50 steps", "× 8 problems", "× 8 answers", "= 3200 answers"].map((s, i) => {
      const w = s.length * 11 + 36;
      const b = box(g, K, cx, 122, w, 46, s, { size: 20, stroke: i === 3 ? K.color.cobalt : K.color.line, ink: i === 3 ? K.color.cobalt : K.color.ink });
      cx += w + 12;
      return b.b;
    });
    // answers per step: in groups that differed vs thrown away (data/reference_run.json, train_log)
    const left = K.el(g, "g", {});
    panel(left, K, 80, 190, 540, 330);
    K.text(left, 104, 226, "answers per step", { "font-size": 21, "font-weight": 700 });
    const B0 = 500;
    const bars = USED.map((u, i) => {
      const x = 104 + i * 9.8;
      const all = K.el(g, "rect", { x, y: B0, width: 8, height: 0, fill: K.color.line });
      const used = K.el(g, "rect", { x, y: B0, width: 8, height: 0, fill: K.color.moss });
      return { all, used, u };
    });
    const legUsed = K.el(g, "g", {});
    K.el(legUsed, "rect", { x: 104, y: 240, width: 14, height: 14, rx: 3, fill: K.color.moss });
    K.text(legUsed, 126, 253, "2048 in groups that differed", { "font-size": 17, "font-weight": 600, fill: K.color.moss });
    const legWaste = K.el(g, "g", {});
    K.el(legWaste, "rect", { x: 104, y: 264, width: 14, height: 14, rx: 3, fill: K.color.line });
    K.text(legWaste, 126, 277, "1152 taught nothing", { "font-size": 17, fill: K.color.muted });
    // training reward per step
    const right = K.el(g, "g", {});
    panel(right, K, 660, 190, 540, 330);
    K.text(right, 684, 226, "training reward, per step", { "font-size": 21, "font-weight": 700 });
    const RX = (s) => 700 + ((s - 1) / 49) * 460;
    const RY = (r) => 490 - r * 200;
    K.el(right, "line", { x1: RX(1), y1: RY(0), x2: RX(50), y2: RY(0), stroke: K.color.muted, "stroke-width": 2 });
    [[1, "step 1"], [50, "50"]].forEach(([s, l]) => K.text(right, RX(s), RY(0) + 22, l, { "font-size": 15, fill: K.color.muted, "text-anchor": "middle", "font-family": K.color.mono }));
    [0, 1].forEach((v) => K.text(right, 694, RY(v) + 5, String(v), { "font-size": 15, fill: K.color.muted, "text-anchor": "end", "font-family": K.color.mono }));
    let path = "";
    REWARD.forEach((r, i) => (path += `${path ? "L" : "M"}${RX(i + 1).toFixed(1)} ${RY(r).toFixed(1)} `));
    const curve = K.el(right, "path", { d: path, fill: "none", stroke: K.color.cobalt, "stroke-width": 2.5 });
    const first = K.el(g, "g", {});
    K.el(first, "circle", { cx: RX(1), cy: RY(0.406), r: 7, fill: K.color.amber });
    K.text(first, RX(1) + 10, RY(0.406) + 32, "0.41", { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: K.color.amber });
    const last = K.el(g, "g", {});
    K.el(last, "line", { x1: RX(41), y1: RY(0.723), x2: RX(50), y2: RY(0.723), stroke: K.color.moss, "stroke-width": 4 });
    K.text(last, RX(45.5), RY(1) - 6, "last 10: 0.72", { "font-size": 19, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss, "text-anchor": "middle" });
    // time
    const time = K.el(g, "g", {});
    panel(time, K, 80, 542, 1120, 144);
    K.text(time, 104, 578, "612 seconds of training", { "font-size": 21, "font-weight": 700 });
    const W = 1072;
    const gen = K.el(g, "rect", { x: 104, y: 594, width: 0, height: 38, rx: 6, fill: K.color.amber });
    K.el(time, "rect", { x: 104 + (W * 309.4) / 611.9, y: 594, width: W * (1 - 309.4 / 611.9), height: 38, rx: 6, fill: K.color.cobalt, opacity: 0.35 });
    const genTxt = K.text(g, 120, 620, "writing answers: 309 s", { "font-size": 19, "font-weight": 700, fill: K.color.paper });
    K.text(time, 104 + (W * 309.4) / 611.9 + 16, 620, "learning from them: 303 s", { "font-size": 19, "font-weight": 600 });
    const exp = K.text(g, 104, 668, "why RL is expensive", { "font-size": 21, "font-weight": 700, fill: K.color.amber });
    const peak = K.text(g, 1176, 668, "peak memory 14.6 GB", { "font-size": 21, "font-weight": 700, "text-anchor": "end", "font-family": K.color.mono });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      chips.forEach((c, i) => K.show(c, P(K, t, d, [0.02, 0.05, 0.08, 0.12][i], 0.03), 6));
      K.show(left, P(K, t, d, 0.14));
      bars.forEach((b, i) => {
        const pa = P(K, t, d, 0.16 + i * 0.002, 0.03);
        b.all.setAttribute("height", 200 * pa);
        b.all.setAttribute("y", B0 - 200 * pa);
        const pu = P(K, t, d, 0.24 + i * 0.002, 0.03);
        b.used.setAttribute("height", ((200 * b.u) / 64) * pu);
        b.used.setAttribute("y", B0 - ((200 * b.u) / 64) * pu);
      });
      K.show(legUsed, P(K, t, d, 0.24));
      K.show(legWaste, P(K, t, d, 0.36));
      K.show(right, P(K, t, d, 0.41));
      const len = curve.getTotalLength ? curve.getTotalLength() : 1500;
      curve.setAttribute("stroke-dasharray", len);
      curve.setAttribute("stroke-dashoffset", len * (1 - P(K, t, d, 0.45, 0.12)));
      K.show(first, P(K, t, d, 0.44));
      K.show(last, P(K, t, d, 0.55));
      K.show(time, P(K, t, d, 0.64));
      const pg = P(K, t, d, 0.7, 0.06);
      gen.setAttribute("width", ((W * 309.4) / 611.9) * pg);
      genTxt.style.opacity = pg;
      K.show(exp, P(K, t, d, 0.85));
      K.show(peak, P(K, t, d, 0.91));
    };
  };

  // ---------------------------------------------------------------- s09
  S.results = (g, K) => {
    const h = heading(g, K, "Before vs after, on 500 new problems");
    const head = K.el(g, "g", {});
    K.el(head, "rect", { x: 330, y: 130, width: 18, height: 14, rx: 3, fill: K.color.muted });
    K.text(head, 356, 143, "before (Qwen)", { "font-size": 18, fill: K.color.muted, "font-weight": 600 });
    K.el(head, "rect", { x: 500, y: 130, width: 18, height: 14, rx: 3, fill: K.color.cobalt });
    K.text(head, 526, 143, "after GRPO", { "font-size": 18, fill: K.color.cobalt, "font-weight": 600 });
    const W = 420;
    const pct = (v) => `${v.toFixed(1)}%`;
    const rows = [
      ["accuracy", 73.6, 84.8, 100, pct, "+11.2 pts, beyond noise", K.color.moss],
      ["Answer: format", 98.2, 100, 100, pct, "+1.8 pts", K.color.moss],
      ["MMLU", 62.1, 61.4, 100, pct, "no change beyond noise", K.color.muted],
      ["tokens per answer", 101, 147, 160, (v) => String(v), "longer: steps written out", K.color.amber],
    ].map(([name, a, b, max, f, note, color], i) => {
      const r = K.el(g, "g", {});
      const y = 158 + i * 72;
      K.text(r, 80, y + 36, name, { "font-size": 22, "font-weight": 600 });
      bar(r, K, 330, y + 4, W, a / max, K.color.muted, f(a), { h: 24, size: 20 });
      bar(r, K, 330, y + 32, W, b / max, K.color.cobalt, f(b), { h: 24, size: 20 });
      K.text(r, 880, y + 36, note, { "font-size": 20, "font-weight": 700, fill: color });
      return r;
    });
    // the gain, with intervals
    const gain = K.el(g, "g", {});
    panel(gain, K, 80, 460, 1120, 226);
    K.text(gain, 104, 494, "accuracy gain in points, with its 95% interval", { "font-size": 20, "font-weight": 700 });
    const X = (v) => 330 + ((v + 2) / 18) * 780;
    K.el(gain, "line", { x1: X(0), y1: 508, x2: X(0), y2: 652, stroke: K.color.muted, "stroke-width": 2, "stroke-dasharray": "5 5" });
    [0, 5, 10, 15].forEach((v) => K.text(gain, X(v), 674, String(v), { "font-size": 15, fill: K.color.muted, "text-anchor": "middle", "font-family": K.color.mono }));
    const runs = [
      ["reference run", 11.2, 7.6, 14.6, K.color.moss],
      ["build seed 0", 9.4, 5.8, 13.0, K.color.cobalt],
      ["build seed 1", 10.2, 6.8, 13.8, K.color.cobalt],
      ["build seed 2", 11.6, 8.2, 15.0, K.color.cobalt],
    ].map(([name, v, lo, hi, color], i) => {
      const r = K.el(g, "g", {});
      const y = 526 + i * 34;
      K.text(r, 104, y + 6, name, { "font-size": 18, "font-weight": i === 0 ? 700 : 400 });
      K.el(r, "line", { x1: X(lo), y1: y, x2: X(hi), y2: y, stroke: color, "stroke-width": 4 });
      K.el(r, "circle", { cx: X(v), cy: y, r: 7, fill: color });
      K.text(r, X(hi) + 12, y + 6, `+${v.toFixed(1)}`, { "font-size": 18, "font-weight": 700, "font-family": K.color.mono, fill: color });
      return r;
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(head, P(K, t, d, 0.03));
      K.show(rows[0], P(K, t, d, 0.06), 6);
      K.show(gain, P(K, t, d, 0.24), 6);
      K.show(runs[0], P(K, t, d, 0.27));
      K.show(rows[1], P(K, t, d, 0.43), 6);
      K.show(rows[2], P(K, t, d, 0.55), 6);
      K.show(rows[3], P(K, t, d, 0.72), 6);
      runs.slice(1).forEach((r, i) => K.show(r, P(K, t, d, 0.88 + i * 0.03)));
    };
  };

  // ---------------------------------------------------------------- s10
  S.sharpening_and_hacking = (g, K) => {
    const h = heading(g, K, "Sharpening, and reward hacking");
    const left = K.el(g, "g", {});
    panel(left, K, 80, 124, 540, 330);
    K.text(left, 104, 162, "pass@k: at least one of k tries right", { "font-size": 21, "font-weight": 700 });
    K.text(left, 104, 188, "100 test problems, 8 sampled tries each", { "font-size": 16, fill: K.color.muted });
    const rows = [["pass@1", 51.4, 77.2, "+25.9"], ["pass@8", 87.0, 94.0, "+7.0"]].map(([name, a, b, diff], i) => {
      const r = K.el(g, "g", {});
      const y = 214 + i * 100;
      K.text(r, 104, y + 26, name, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono });
      K.text(r, 104, y + 56, diff, { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss });
      bar(r, K, 220, y + 4, 290, a / 100, K.color.muted, `${a.toFixed(1)}%`, { h: 26, size: 19 });
      bar(r, K, 220, y + 38, 290, b / 100, K.color.cobalt, `${b.toFixed(1)}%`, { h: 26, size: 19 });
      return r;
    });
    const sharp = K.el(g, "g", {});
    K.text(sharp, 104, 438, "mostly sharpening", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    K.text(sharp, 330, 438, "reliable, not new", { "font-size": 18, fill: K.color.muted });
    const right = K.el(g, "g", {});
    panel(right, K, 660, 124, 540, 330, { stroke: K.color.rose });
    K.text(right, 684, 162, "Reward hacking", { "font-size": 24, "font-weight": 700, fill: K.color.rose });
    K.text(right, 684, 196, "a careless reward: 1 if the last number is right", { "font-size": 18 });
    const reply = K.el(g, "g", {});
    K.text(reply, 684, 236, "a reply, for a problem whose answer is 412:", { "font-size": 16, fill: K.color.muted });
    K.el(reply, "rect", { x: 684, y: 250, width: 492, height: 50, rx: 10, fill: K.color.surface, stroke: K.color.line });
    mono(reply, K, 700, 282, [["Maybe 400, maybe 412, maybe 420, or 412", K.color.ink]], 18);
    const verdicts = [["the careless reward", "1", K.color.rose], ["your reward (no Answer: line)", "0", K.color.moss]].map(([s, v, color], i) => {
      const r = K.el(g, "g", {});
      const y = 346 + i * 44;
      K.text(r, 684, y, s, { "font-size": 20 });
      K.text(r, 1176, y + 4, v, { "font-size": 30, "font-weight": 700, "font-family": K.color.mono, fill: color, "text-anchor": "end" });
      return r;
    });
    const beta = K.el(g, "g", {});
    panel(beta, K, 80, 478, 1120, 208, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(beta, 104, 516, "Without the KL penalty: accuracy gain in points", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    const bRows = [["β 0.04", 11.2, "+11.2  (7.6 to 14.6)", K.color.moss], ["β 0 (build)", 5.2, "+5.2  (1.6 to 8.8)", K.color.amber]].map(([s, v, txt, color], i) => {
      const r = K.el(g, "g", {});
      const y = 540 + i * 50;
      K.text(r, 104, y + 26, s, { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: color });
      bar(r, K, 290, y + 4, 560, v / 15, color, txt, { h: 30, size: 20 });
      return r;
    });
    const helped = K.text(g, 104, 670, "Here, the pull back toward the starting model helped.", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(left, P(K, t, d, 0.03), 6);
      K.show(rows[0], P(K, t, d, 0.08));
      K.show(rows[1], P(K, t, d, 0.26));
      K.show(sharp, P(K, t, d, 0.5));
      K.show(right, P(K, t, d, 0.57), 6);
      K.show(reply, P(K, t, d, 0.7));
      K.show(verdicts[0], P(K, t, d, 0.76));
      K.show(verdicts[1], P(K, t, d, 0.8));
      K.show(beta, P(K, t, d, 0.86), 8);
      K.show(bRows[0], P(K, t, d, 0.88));
      K.show(bRows[1], P(K, t, d, 0.92));
      K.show(helped, P(K, t, d, 0.95));
    };
  };

  // ---------------------------------------------------------------- s11
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const items = [
      "1. extract_answer",
      "2. reward",
      "3. group_advantages",
      "4. kl_estimate",
      "5. grpo_loss",
      "6. pass_at_k",
      "six questions in answers.toml",
      "train.py: about 15 minutes",
      "make check M=13",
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
      "accuracy on the 500 test problems up beyond noise (its interval above 0)",
      "nothing worse beyond noise: the Answer: format and MMLU",
    ].map((s, i) => K.text(chk, 110, 528 + i * 38, s, { "font-size": 21 }));
    const yours = K.text(chk, 1170, 622, "Your reward and your loss train the model.", { "font-size": 24, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    const starts = [0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.36, 0.42, 0.55];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((row, i) => {
        K.show(row.r, P(K, t, d, starts[i], 0.04));
        const done = P(K, t, d, starts[i] + 0.04, 0.03);
        row.tick.style.opacity = done;
        row.bx.setAttribute("stroke", done > 0.5 ? K.color.moss : K.color.muted);
      });
      K.show(chk, P(K, t, d, 0.66), 10);
      K.show(reqs[0], P(K, t, d, 0.7, 0.03));
      K.show(reqs[1], P(K, t, d, 0.84, 0.03));
      K.show(yours, P(K, t, d, 0.93));
    };
  };
})();
