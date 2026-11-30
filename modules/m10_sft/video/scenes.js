// M10's video: one drawing per scene in script.toml. Numbers come from the lesson's measured cells
// and the reference runs of train.py (see the README).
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

  // the chat from lesson sections 3 and 4 (three of your M9 pairs, in the reply format)
  const CHAT = [
    ["user", "Our model was optimized using cross-validation in order to minimize overfitting on the training data."],
    ["assistant", "Plain: We tuned our model with cross-validation so it would not overfit the training data.", "Removed: optimized, in order to"],
    ["user", "We have engaged a specialist contractor in order to remediate the mold in the basement storage units by the end of the month."],
    ["assistant", "Plain: A specialist will remove the mold in the basement storage units by month's end.", "Removed: in order to"],
    ["user", "Line managers are expected to hold career conversations with their team on a biannual cadence."],
    ["assistant", "Plain: Managers should talk with each team member about their career twice a year.", "Removed: cadence"],
  ];

  // ---------------------------------------------------------------- s01
  S.problem = (g, K) => {
    const h = heading(g, K, "From a base model to your assistant");
    const sub = K.text(g, 80, 146, "Every model you've tuned so far was an instruct model:", { "font-size": 24, fill: K.color.muted });
    const before = [
      ["Qwen2.5-0.5B-Instruct", "M5, M6"],
      ["Qwen2.5-1.5B-Instruct", "M7, M9"],
      ["Qwen2.5-7B-Instruct", "M8"],
    ].map(([name, used], i) => {
      const b = K.el(g, "g", {});
      const x = 80 + i * 380;
      K.el(b, "rect", { x, y: 170, width: 350, height: 84, rx: 12, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
      K.text(b, x + 20, 206, name, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono });
      K.text(b, x + 20, 238, used, { "font-size": 19, fill: K.color.muted });
      return b;
    });
    const taught = K.text(g, 80, 296, "Qwen had already taught them to chat: to answer, and to stop.", { "font-size": 24, "font-weight": 600, fill: K.color.cobalt });
    const m10 = K.el(g, "g", {});
    K.text(m10, 80, 368, "M10 does that step yourself.", { "font-size": 28, "font-weight": 700 });
    const base = K.el(g, "g", {});
    box(base, K, 80, 400, 440, 110, "", { stroke: K.color.amber });
    K.text(base, 104, 444, "Qwen2.5-1.5B", { "font-size": 28, "font-weight": 700, "font-family": K.color.mono, fill: K.color.amber });
    K.text(base, 104, 484, "a base model: no -Instruct", { "font-size": 20, fill: K.color.muted });
    const cont = K.el(g, "g", {});
    K.text(cont, 80, 560, "It only ever learned to continue text:", { "font-size": 20, fill: K.color.muted });
    mono(cont, K, 80, 596, [["The quarterly report shows that", K.color.ink], [" revenue rose in every region, and", K.color.amber], [" ...", K.color.muted]], 20);
    const arrow = K.el(g, "g", {});
    K.el(arrow, "line", { x1: 540, y1: 455, x2: 740, y2: 455, stroke: K.color.muted, "stroke-width": 3 });
    K.el(arrow, "path", { d: "M740 445 L758 455 L740 465 Z", fill: K.color.muted });
    K.text(arrow, 650, 440, "SFT", { "font-size": 22, "font-weight": 700, "text-anchor": "middle", fill: K.color.muted });
    const goal = K.el(g, "g", {});
    box(goal, K, 780, 400, 420, 110, "", { stroke: K.color.moss, fill: K.color.paper });
    K.text(goal, 804, 444, "your rewrite assistant", { "font-size": 26, "font-weight": 700, fill: K.color.moss });
    K.text(goal, 804, 484, "answers in your format, and stops", { "font-size": 20, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.03));
      before.forEach((b, i) => K.show(b, P(K, t, d, 0.06 + i * 0.03), 8));
      K.show(taught, P(K, t, d, 0.26));
      K.show(m10, P(K, t, d, 0.44));
      K.show(base, P(K, t, d, 0.53), 8);
      K.show(cont, P(K, t, d, 0.73));
      K.show(arrow, P(K, t, d, 0.88));
      K.show(goal, P(K, t, d, 0.9), 8);
    };
  };

  // ---------------------------------------------------------------- s02
  S.base_vs_instruct = (g, K) => {
    const h = heading(g, K, "Same chat, two models");
    const ask = K.el(g, "g", {});
    K.el(ask, "rect", { x: 80, y: 130, width: 1120, height: 64, rx: 12, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    mono(ask, K, 104, 170, [["user  ", K.color.cobalt, true], ["Rewrite in plain English: We will leverage our synergies going forward.", K.color.ink]], 20);
    const cols = [[80, "Qwen2.5-1.5B-Instruct", K.color.moss], [660, "Qwen2.5-1.5B (base)", K.color.amber]].map(([x, name, color]) => {
      const c = K.el(g, "g", {});
      K.el(c, "rect", { x, y: 220, width: 540, height: 380, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
      K.text(c, x + 24, 260, name, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, fill: color });
      return c;
    });
    const good = K.el(g, "g", {});
    K.para(good, 104, 312, "We will use our strengths together in the future.", { chars: 34, lh: 38, "font-size": 26 });
    const stopped = K.el(g, "g", {});
    mono(stopped, K, 104, 410, [["<|im_end|>", K.color.moss, true]], 20);
    K.text(stopped, 104, 450, "stopped by itself", { "font-size": 24, "font-weight": 700, fill: K.color.moss });
    const echo = K.el(g, "g", {});
    K.para(echo, 684, 300, "Rewrite in plain English: We will leverage our synergies going forward.", { chars: 40, lh: 30, "font-size": 20, fill: K.color.muted });
    // the base model's reply, as the lesson printed it: one word (Chinese for "the right to speak"), again and again
    const reps = Array.from({ length: 6 }, (_, i) => K.text(g, 684, 382 + i * 30, "话语权", { "font-size": 22, fill: K.color.ink }));
    const never = K.el(g, "g", {});
    K.text(never, 684, 572, "... never stopped: ran out of tokens", { "font-size": 22, "font-weight": 700, fill: K.color.rose });
    K.text(never, 830, 382, "one word, over and over", { "font-size": 18, fill: K.color.muted });
    const sft = K.el(g, "g", {});
    K.el(sft, "rect", { x: 80, y: 620, width: 1120, height: 70, rx: 12, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(sft, 110, 664, "Supervised fine-tuning (SFT): training on examples of the answers you want.", { "font-size": 24, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(ask, P(K, t, d, 0.03), 8);
      cols.forEach((c, i) => K.show(c, P(K, t, d, 0.1 + i * 0.03)));
      K.show(good, P(K, t, d, 0.2));
      K.show(stopped, P(K, t, d, 0.39));
      K.show(echo, P(K, t, d, 0.45));
      reps.forEach((r, i) => K.show(r, P(K, t, d, 0.56 + i * 0.025, 0.02)));
      K.show(never, P(K, t, d, 0.68));
      K.show(sft, P(K, t, d, 0.75), 8);
    };
  };

  // ---------------------------------------------------------------- s03
  S.template = (g, K) => {
    const h = heading(g, K, "Chat templates again: ChatML (M3)");
    const C = K.color.cobalt;
    const R = K.color.rose;
    const M = K.color.muted;
    const lines = [
      [["<|im_start|>", C, 1], ["system", M], ["↵", M]],
      [["Be brief.", 0], ["<|im_end|>", R, 1]],
      [["<|im_start|>", C, 1], ["user", M], ["↵", M]],
      [["Hi!", 0], ["<|im_end|>", R, 1]],
      [["<|im_start|>", C, 1], ["assistant", M], ["↵", M]],
      [["Hello.", 0], ["<|im_end|>", R, 1]],
    ];
    const tmpl = K.el(g, "g", {});
    K.el(tmpl, "rect", { x: 80, y: 130, width: 520, height: 290, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    lines.forEach((pieces, i) => mono(tmpl, K, 108, 176 + i * 43, pieces.map(([s, c, b]) => [s, c || K.color.ink, b]), 24));
    const parts = [
      ["<|im_start|>", "start token", C],
      ["system", "the role", M],
      ["↵", "a new line", M],
      ["Be brief.", "the text", K.color.ink],
      ["<|im_end|>", "end token", R],
    ].map(([s, what, color], i) => {
      const r = K.el(g, "g", {});
      mono(r, K, 650, 168 + i * 52, [[s, color, 1]], 22);
      K.text(r, 850, 168 + i * 52, what, { "font-size": 22 });
      return r;
    });
    const ids = K.el(g, "g", {});
    K.text(ids, 80, 470, "Special tokens: one token each, with an id of its own", { "font-size": 24, "font-weight": 600 });
    [["<|im_start|>", 151644, C], ["<|im_end|>", 151645, R], ["<|endoftext|>", 151643, M]].forEach(([s, id, color], i) => {
      const x = 80 + i * 380;
      K.el(ids, "rect", { x, y: 490, width: 350, height: 56, rx: 10, fill: K.color.paper, stroke: color, "stroke-width": 2 });
      mono(ids, K, x + 18, 526, [[s, color, 1], [`  ${id}`, K.color.ink]], 21);
    });
    const not = K.el(g, "g", {});
    K.text(not, 80, 590, "not the characters:", { "font-size": 20, fill: K.color.muted });
    "< | i m _ e n d | >".split(" ").forEach((c, i) => K.tile(not, 280 + i * 40, 566, 34, 34, c, { size: 18 }));
    K.el(not, "line", { x1: 274, y1: 600, x2: 680, y2: 566, stroke: R, "stroke-width": 2 });
    const share = K.el(g, "g", {});
    K.text(share, 80, 640, "The base and the instruct model share this template.", { "font-size": 24 });
    const learned = K.text(g, 80, 680, "Only the instruct model learned what it means.", { "font-size": 24, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(tmpl, P(K, t, d, 0.12), 8);
      [0.24, 0.28, 0.31, 0.35, 0.38].forEach((a, i) => K.show(parts[i], P(K, t, d, a, 0.03)));
      K.show(ids, P(K, t, d, 0.43), 8);
      K.show(not, P(K, t, d, 0.63));
      K.show(share, P(K, t, d, 0.71));
      K.show(learned, P(K, t, d, 0.86));
    };
  };

  // ---------------------------------------------------------------- s04
  S.format = (g, K) => {
    const h = heading(g, K, "A reply format code can check");
    const card = K.el(g, "g", {});
    K.el(card, "rect", { x: 80, y: 130, width: 1120, height: 120, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    const l1 = mono(card, K, 104, 178, [["Plain: ", K.color.cobalt, true], ["We want to start using the new sales plan across all twelve offices by the end of Q2.", K.color.ink]], 18);
    const l2 = mono(card, K, 104, 220, [["Removed: ", K.color.cobalt, true], ["operationalize", K.color.amber, true]], 18);
    const n1 = K.text(g, 104, 290, "line 1: the rewrite", { "font-size": 20, fill: K.color.muted });
    const n2 = K.text(g, 104, 322, "line 2: the buzzwords from M5's list found in the user's text, in order, or none", { "font-size": 20, fill: K.color.muted });
    const known = K.text(g, 80, 384, "The right answer is known, so code can check every reply:", { "font-size": 26, "font-weight": 600 });
    const fn = K.el(g, "g", {});
    K.el(fn, "rect", { x: 80, y: 404, width: 1120, height: 270, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    mono(fn, K, 110, 446, [["parse_reply(text)", K.color.cobalt, true], ["  →  {plain, removed}, or None", K.color.ink]], 22);
    const tests = [
      ['"Plain: ...↵Removed: operationalize"', "{plain: '...', removed: ['operationalize']}", K.color.moss],
      ['"Sure! Plain: ...↵Removed: ..."', "None", K.color.rose],
      ['"Plain: ...↵Removed: ...↵Hope this helps!"', "None", K.color.rose],
    ].map(([inp, out, color], i) => {
      const y = 506 + i * 54;
      const r = K.el(g, "g", {});
      mono(r, K, 110, y, [[inp, K.color.ink]], 17);
      mono(r, K, 600, y, [["→ ", K.color.muted], [out, color, true]], 17);
      return r;
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(card, P(K, t, d, 0.04), 8);
      l1.style.opacity = P(K, t, d, 0.15);
      l2.style.opacity = P(K, t, d, 0.23);
      K.show(n1, P(K, t, d, 0.17));
      K.show(n2, P(K, t, d, 0.26));
      K.show(known, P(K, t, d, 0.49));
      K.show(fn, P(K, t, d, 0.68), 8);
      [0.74, 0.83, 0.92].forEach((a, i) => K.show(tests[i], P(K, t, d, a, 0.04)));
    };
  };

  // ---------------------------------------------------------------- s05
  S.chats = (g, K) => {
    const h = heading(g, K, "Multi-turn chats");
    const sub = mono(g, K, 80, 146, [["build_chat(pairs, system, buzzwords)", K.color.cobalt, true], [": a system turn, then 1 to 3 exchanges", K.color.ink]], 20);
    const roleColor = { system: K.color.muted, user: K.color.cobalt, assistant: K.color.moss };
    const turns = [["system", 'Rewrite the user\'s text in plain English. Reply in exactly two lines: "Plain: " and the rewrite, then ...']].concat(CHAT);
    let y = 172;
    const nodes = turns.map(([role, a, b]) => {
      const tall = b ? 66 : 42;
      const r = K.el(g, "g", {});
      K.text(r, 80, y + 27, role, { "font-size": 18, "font-weight": 700, fill: roleColor[role], "font-family": K.color.mono });
      K.el(r, "rect", { x: 200, y, width: 1000, height: tall, rx: 10, fill: role === "assistant" ? K.color.paper : K.color.surface, stroke: roleColor[role], "stroke-width": 2 });
      if (b) {
        K.text(r, 216, y + 27, a, { "font-size": 16, "font-family": K.color.mono });
        K.text(r, 216, y + 53, b, { "font-size": 16, "font-family": K.color.mono, fill: K.color.amber, "font-weight": 600 });
      } else {
        K.text(r, 216, y + 27, a, { "font-size": 16, fill: role === "system" ? K.color.muted : K.color.ink });
      }
      y += tall + 12;
      return r;
    });
    const foot = K.text(g, 1200, 702, "hundreds of chats like this, 1 to 3 exchanges long", { "font-size": 20, "font-weight": 600, "text-anchor": "end", fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.14));
      K.show(nodes[0], P(K, t, d, 0.28), 6);
      [0.41, 0.44, 0.47, 0.5, 0.54, 0.63].forEach((a, i) => K.show(nodes[i + 1], P(K, t, d, a, 0.04), 6));
      K.show(foot, P(K, t, d, 0.78));
    };
  };

  // ---------------------------------------------------------------- s06
  S.mask = (g, K) => {
    const h = heading(g, K, "Learn from the replies only");
    // M5's mask, for one prompt and answer
    const m5 = K.el(g, "g", {});
    K.text(m5, 80, 150, "M5: one prompt, one answer", { "font-size": 20, fill: K.color.muted });
    for (let i = 0; i < 30; i++) {
      K.el(m5, "rect", { x: 380 + i * 26, y: 132, width: 22, height: 22, rx: 3, fill: i < 18 ? K.color.line : K.color.moss });
    }
    K.text(m5, 380, 180, "-100", { "font-size": 16, fill: K.color.muted, "font-family": K.color.mono });
    K.text(m5, 380 + 18 * 26, 180, "learned", { "font-size": 16, fill: K.color.moss, "font-weight": 700 });
    // the lesson's three-exchange chat, token by token: [kind, count] (kinds: s system, u user, h header, r reply, e end, n newline)
    const runs = [["s", 49], ["u", 24], ["h", 3], ["r", 26], ["e", 1], ["n", 1], ["u", 30], ["h", 3], ["r", 23], ["e", 1], ["n", 1], ["u", 23], ["h", 3], ["r", 20], ["e", 1], ["n", 1]];
    const kinds = [];
    runs.forEach(([k, n]) => { for (let i = 0; i < n; i++) kinds.push(k); });
    const base = { s: K.color.muted, u: K.color.cobalt, h: K.color.muted, r: K.color.moss, e: K.color.rose, n: K.color.muted };
    const COLS = 30;
    const cells = kinds.map((k, i) => {
      const x = 100 + (i % COLS) * 36;
      const y = 236 + Math.floor(i / COLS) * 40;
      return { k, i, node: K.el(g, "rect", { x, y, width: 30, height: 30, rx: 4, fill: base[k] }) };
    });
    const top = K.el(g, "g", {});
    K.text(top, 80, 222, "a chat of three exchanges: 210 tokens", { "font-size": 22, "font-weight": 600 });
    // two keys: the chat's turns first, then its labels
    const key = (entries) => {
      const node = K.el(g, "g", {});
      entries.forEach(([s, c, w], i) => {
        const x = 1200 - entries.slice(i).reduce((n, e) => n + e[2], 0);
        K.el(node, "rect", { x, y: 205, width: 18, height: 18, rx: 3, fill: c });
        K.text(node, x + 26, 221, s, { "font-size": 17, fill: K.color.ink });
      });
      return node;
    };
    const legend = key([["system, headers", K.color.muted, 160], ["user", K.color.cobalt, 80], ["reply", K.color.moss, 80], ["<|im_end|>", K.color.rose, 120]]);
    const legend2 = key([["-100: skipped", K.color.line, 160], ["labels: learned", K.color.moss, 160], ["<|im_end|>, learned", K.color.rose, 180]]);
    const rule = K.el(g, "g", {});
    K.el(rule, "rect", { x: 80, y: 540, width: 1120, height: 70, rx: 12, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    mono(rule, K, 110, 584, [["labels: ", K.color.ink, true], ["-100", K.color.muted, true], [" everywhere, except every reply ", K.color.ink], ["and its <|im_end|>", K.color.rose, true]], 20);
    const count = K.el(g, "g", {});
    K.text(count, 80, 672, "72 of 210 tokens are labels:", { "font-size": 30, "font-weight": 600 });
    K.text(count, 500, 672, "34%", { "font-size": 40, "font-weight": 700, fill: K.color.moss, "font-family": K.color.mono });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(m5, P(K, t, d, 0.03));
      K.show(top, P(K, t, d, 0.21));
      cells.forEach((c) => { c.node.style.opacity = P(K, t, d, 0.21 + (c.i / 210) * 0.1, 0.03); });
      // 0.34: everything -100 (grey); 0.47 the replies light up; 0.62 their end tokens too
      const all = P(K, t, d, 0.34, 0.05);
      const reply = P(K, t, d, 0.47, 0.05);
      const end = P(K, t, d, 0.6, 0.05);
      cells.forEach((c) => {
        let fill = base[c.k];
        if (all > 0.5) fill = K.color.line;
        if (c.k === "r" && reply > 0.5) fill = K.color.moss;
        if (c.k === "e" && end > 0.5) fill = K.color.rose;
        c.node.setAttribute("fill", fill);
      });
      K.show(legend, P(K, t, d, 0.21) * (1 - all));
      K.show(legend2, all);
      K.show(rule, P(K, t, d, 0.36), 8);
      K.show(count, P(K, t, d, 0.78));
    };
  };

  // ---------------------------------------------------------------- s07
  S.end_token = (g, K) => {
    const h = heading(g, K, "The end token");
    // left: P(<|im_end|> next) after the instruct model's finished reply
    const left = K.el(g, "g", {});
    K.text(left, 80, 150, "P(<|im_end|> next), after a finished reply", { "font-size": 20, "font-weight": 600 });
    const pRows = [["instruct", 1.0, K.color.moss], ["base", 0.0, K.color.rose]].map(([who, v, color], i) => {
      const r = K.el(g, "g", {});
      const y = 176 + i * 58;
      K.text(r, 80, y + 30, who, { "font-size": 22 });
      K.el(r, "rect", { x: 190, y: y + 6, width: 300, height: 34, rx: 5, fill: K.color.line, opacity: 0.5 });
      K.el(r, "rect", { x: 190, y: y + 6, width: Math.max(3, 300 * v), height: 34, rx: 5, fill: color });
      K.text(r, 510, y + 32, v.toFixed(2), { "font-size": 26, "font-weight": 700, "font-family": K.color.mono, fill: color });
      return r;
    });
    // right: length of the embedding row (lesson section 5)
    const right = K.el(g, "g", {});
    K.text(right, 680, 150, "length of the token's embedding row", { "font-size": 20, "font-weight": 600 });
    const PX = 300 / 1.2;
    const eRows = [["<|im_end|>", 0.41, K.color.rose], ["ordinary token", 1.02, K.color.cobalt]].map(([who, v, color], i) => {
      const r = K.el(g, "g", {});
      const y = 176 + i * 58;
      K.text(r, 680, y + 30, who, { "font-size": 20, "font-family": i ? K.color.font : K.color.mono });
      K.el(r, "rect", { x: 850, y: y + 6, width: v * PX, height: 34, rx: 5, fill: color });
      K.text(r, 850 + v * PX + 12, y + 32, v.toFixed(2), { "font-size": 26, "font-weight": 700, "font-family": K.color.mono, fill: color });
      return r;
    });
    K.text(right, 680, 324, "(an average one)", { "font-size": 16, fill: K.color.muted });
    const out = K.el(g, "g", {});
    K.text(out, 80, 360, "Here the embedding is also the output layer: logit = row · hidden state.", { "font-size": 22 });
    K.text(out, 80, 392, "A short row is hard to pick.", { "font-size": 22, "font-weight": 700, fill: K.color.rose });
    // the runs
    const table = K.el(g, "g", {});
    K.el(table, "rect", { x: 80, y: 420, width: 1120, height: 210, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(table, 104, 456, "adapters on", { "font-size": 18, fill: K.color.muted, "font-weight": 600 });
    K.text(table, 760, 456, "format", { "font-size": 18, fill: K.color.muted, "font-weight": 600 });
    K.text(table, 960, 456, "stopped", { "font-size": 18, fill: K.color.muted, "font-weight": 600 });
    const runs = [
      ["q, k, v, o (as in M7)", "learned", "0%", K.color.rose],
      ["rank 16, the MLP too, or a higher learning rate", "learned", "0%", K.color.rose],
      ["q, k, v, o + the embedding", "learned", "100%", K.color.moss],
    ].map(([what, f, s, color], i) => {
      const y = 500 + i * 46;
      const r = K.el(g, "g", {});
      K.text(r, 104, y, what, { "font-size": 22, "font-weight": i === 2 ? 700 : 400 });
      K.text(r, 760, y, f, { "font-size": 22, fill: K.color.moss, "font-weight": 600 });
      K.text(r, 960, y, s, { "font-size": 26, "font-weight": 700, fill: color, "font-family": K.color.mono });
      return r;
    });
    const name = K.text(g, 1200, 680, "the stop-token problem", { "font-size": 30, "font-weight": 700, "text-anchor": "end", fill: K.color.amber });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(left, P(K, t, d, 0.04));
      K.show(pRows[0], P(K, t, d, 0.12), 6);
      K.show(pRows[1], P(K, t, d, 0.18), 6);
      K.show(right, P(K, t, d, 0.22));
      K.show(eRows[0], P(K, t, d, 0.3), 6);
      K.show(eRows[1], P(K, t, d, 0.38), 6);
      K.show(out, P(K, t, d, 0.48));
      K.show(table, P(K, t, d, 0.62), 8);
      [0.66, 0.77, 0.84].forEach((a, i) => K.show(runs[i], P(K, t, d, a, 0.04)));
      K.show(name, P(K, t, d, 0.93));
    };
  };

  // ---------------------------------------------------------------- s08
  S.packing = (g, K) => {
    const h = heading(g, K, "Packing: less padding, more learning");
    // illustrative chats of 60 to 240 tokens; the percentages below are the measured ones
    const lens = Array.from({ length: 16 }, (_, k) => Math.round(60 + rnd(k + 7) * 180));
    const PX = 520 / 512;
    const colors = [K.color.cobalt, K.color.moss];
    const pad = K.el(g, "g", {});
    K.text(pad, 80, 150, "padded: batches of 8 chats, one a row, to the longest", { "font-size": 20, "font-weight": 600 });
    const padRows = [];
    [0, 1].forEach((b) => {
      const chunk = lens.slice(b * 8, b * 8 + 8);
      const w = Math.max(...chunk) * PX;
      chunk.forEach((n, i) => {
        const y = 170 + b * 150 + i * 17;
        const r = K.el(pad, "g", {});
        K.el(r, "rect", { x: 80, y, width: w, height: 14, rx: 2, fill: K.color.line, opacity: 0.7 });
        K.el(r, "rect", { x: 80, y, width: n * PX, height: 14, rx: 2, fill: colors[(b * 8 + i) % 2] });
        padRows.push(r);
      });
    });
    const packed = K.el(g, "g", {});
    K.text(packed, 680, 150, "packed: whole chats, one after another, in rows of 512", { "font-size": 20, "font-weight": 600 });
    const pieces = [];
    let row = 0;
    let used = 0;
    lens.forEach((n, k) => {
      if (used + n > 512) { row += 1; used = 0; }
      const y = 170 + row * 34;
      pieces.push({ row, node: K.el(packed, "rect", { x: 680 + used * PX, y, width: n * PX - 2, height: 28, rx: 3, fill: colors[k % 2] }) });
      used += n;
    });
    const rows = row + 1;
    const packBg = [];
    for (let r = 0; r < rows; r++) {
      const bg = K.el(packed, "rect", { x: 680, y: 170 + r * 34, width: 520, height: 28, rx: 3, fill: K.color.line, opacity: 0.7 });
      packed.insertBefore(bg, packed.children[1]);
      packBg.push(bg);
    }
    const key = K.el(g, "g", {});
    K.el(key, "rect", { x: 680, y: 170 + rows * 34 + 14, width: 18, height: 18, rx: 3, fill: K.color.line });
    K.text(key, 706, 170 + rows * 34 + 30, "padding: computed, then thrown away", { "font-size": 17, fill: K.color.muted });
    const nPad = K.el(g, "g", {});
    K.text(nPad, 80, 500, "30% padding", { "font-size": 34, "font-weight": 700, fill: K.color.rose });
    K.text(nPad, 80, 532, "205 rows", { "font-size": 22, fill: K.color.muted });
    const nPack = K.el(g, "g", {});
    K.text(nPack, 680, 500, "14% padding", { "font-size": 34, "font-weight": 700, fill: K.color.moss });
    K.text(nPack, 680, 532, "79 rows", { "font-size": 22, fill: K.color.muted });
    const learn = K.el(g, "g", {});
    K.text(learn, 80, 590, "answer tokens learned from in 150 steps", { "font-size": 20, "font-weight": 600 });
    const BW = 760 / 74375;
    const bars = [["packed", 74375, K.color.moss, 0.76], ["padded", 54048, K.color.muted, 0.93]].map(([who, v, color, a], i) => {
      const r = K.el(g, "g", {});
      const y = 606 + i * 44;
      K.text(r, 80, y + 26, who, { "font-size": 20 });
      K.el(r, "rect", { x: 180, y, width: v * BW, height: 34, rx: 5, fill: color });
      K.text(r, 180 + v * BW + 12, y + 26, v.toLocaleString("en-US"), { "font-size": 24, "font-weight": 700, "font-family": K.color.mono });
      return { r, a };
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(pad, P(K, t, d, 0.07));
      padRows.forEach((r, i) => K.show(r, P(K, t, d, 0.09 + i * 0.004, 0.03)));
      K.show(nPad, P(K, t, d, 0.17));
      K.show(packed, P(K, t, d, 0.35));
      pieces.forEach((p, i) => { p.node.style.opacity = P(K, t, d, 0.37 + i * 0.008, 0.03); });
      K.show(key, P(K, t, d, 0.5));
      K.show(nPack, P(K, t, d, 0.57));
      K.show(learn, P(K, t, d, 0.69));
      bars.forEach((b) => K.show(b.r, P(K, t, d, b.a), 6));
    };
  };

  // ---------------------------------------------------------------- s09
  S.system_prompt = (g, K) => {
    const h = heading(g, K, "What a system prompt can and can't do");
    const sys = K.el(g, "g", {});
    K.el(sys, "rect", { x: 80, y: 126, width: 1120, height: 100, rx: 12, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(sys, 104, 156, "system", { "font-size": 17, "font-weight": 700, fill: K.color.muted, "font-family": K.color.mono });
    K.para(sys, 200, 156, 'Rewrite the user\'s text in plain English. Reply in exactly two lines: "Plain: " and the rewrite, then "Removed: " and the buzzwords you took out, comma-separated, or "none".', { chars: 100, lh: 28, "font-size": 18 });
    const who = K.text(g, 80, 262, "Qwen2.5-1.5B-Instruct, told the format, no training. 100 held-out prompts:", { "font-size": 22, fill: K.color.muted });
    const W = 600;
    const meters = [
      ["two-line format", 52, K.color.amber],
      ["stopped by itself", 97, K.color.moss],
      ["Removed exactly right", 1, K.color.rose],
    ].map(([label, v, color], i) => {
      const y = [290, 384, 454][i];
      const r = K.el(g, "g", {});
      K.text(r, 80, y + 32, label, { "font-size": 24 });
      K.el(r, "rect", { x: 380, y: y + 8, width: W, height: 34, rx: 5, fill: K.color.line, opacity: 0.5 });
      K.el(r, "rect", { x: 380, y: y + 8, width: Math.max(4, (W * v) / 100), height: 34, rx: 5, fill: color });
      K.text(r, 1000, y + 36, `${v}%`, { "font-size": 30, "font-weight": 700, "font-family": K.color.mono, fill: color });
      return r;
    });
    const split = K.text(g, 380, 358, "12% on a sentence alone · 92% as a second turn", { "font-size": 18, fill: K.color.muted });
    const moral = K.el(g, "g", {});
    K.el(moral, "rect", { x: 80, y: 540, width: 1120, height: 130, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(moral, 110, 590, "A prompt can set the shape.", { "font-size": 28, "font-weight": 700 });
    const only = K.text(moral, 110, 638, "Only data teaches which 86 words count as buzzwords.", { "font-size": 28, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sys, P(K, t, d, 0.04), 8);
      K.show(who, P(K, t, d, 0.12));
      [0.22, 0.54, 0.66].forEach((a, i) => K.show(meters[i], P(K, t, d, a), 6));
      K.show(split, P(K, t, d, 0.38));
      K.show(moral, P(K, t, d, 0.81), 8);
      only.style.opacity = P(K, t, d, 0.88);
    };
  };

  // ---------------------------------------------------------------- s10
  S.results = (g, K) => {
    const h = heading(g, K, "The run: 100 held-out prompts");
    const cols = [560, 720, 880, 1080];
    const head = K.el(g, "g", {});
    ["format", "stopped", "Removed right", "held-out loss"].forEach((s, i) => K.text(head, cols[i], 160, s, { "font-size": 18, fill: K.color.muted, "font-weight": 600 }));
    const rows = [
      ["base Qwen2.5-1.5B, untrained", "", [0, 0, 0], "2.53", K.color.rose, [0.06, 0.13, 0.16, 0.19, 0.22]],
      ["base + your SFT", "150 steps, about 80 s", [100, 100, 62], "0.62", K.color.moss, [0.33, 0.49, 0.53, 0.58, 0.63]],
      ["instruct, told the format", "no training", [52, 97, 1], "1.55", K.color.amber, [0.69, 0.77, 0.79, 0.81, 0.83]],
      ["your SFT, no end token in the labels", "the stretch run", [0, 0, null], "", K.color.rose, [0.85, 0.97, 0.97, 0.97, 0.97]],
    ].map(([name, note, vals, loss, color, at], r) => {
      const y = 196 + r * 116;
      const row = K.el(g, "g", {});
      K.el(row, "rect", { x: 80, y, width: 1120, height: 100, rx: 12, fill: K.color.paper, stroke: r === 1 ? K.color.moss : K.color.line, "stroke-width": r === 1 ? 3 : 2 });
      K.text(row, 104, y + 44, name, { "font-size": 22, "font-weight": 700 });
      K.text(row, 104, y + 74, note, { "font-size": 18, fill: K.color.muted });
      const cells = vals.map((v, i) => {
        const c = K.el(g, "g", {});
        if (v === null) return c;
        K.el(c, "rect", { x: cols[i], y: y + 62, width: 130, height: 12, rx: 3, fill: K.color.line, opacity: 0.6 });
        K.el(c, "rect", { x: cols[i], y: y + 62, width: Math.max(3, 1.3 * v), height: 12, rx: 3, fill: color });
        K.text(c, cols[i], y + 48, `${v}%`, { "font-size": 28, "font-weight": 700, "font-family": K.color.mono, fill: color });
        return c;
      });
      const l = K.text(g, cols[3], y + 58, loss, { "font-size": 30, "font-weight": 700, "font-family": K.color.mono });
      return { row, cells, l, at };
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(head, P(K, t, d, 0.03));
      rows.forEach((r) => {
        K.show(r.row, P(K, t, d, r.at[0]), 8);
        r.cells.forEach((c, i) => K.show(c, P(K, t, d, r.at[i + 1], 0.03)));
        K.show(r.l, P(K, t, d, r.at[4], 0.03));
      });
    };
  };

  // ---------------------------------------------------------------- s11
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const items = [
      "1. format_reply",
      "2. build_chat",
      "3. assistant_mask",
      "4. pack",
      "5. parse_reply",
      "6. format_report",
      "six questions in answers.toml",
      "train.py: about 2 min, about 15 GB",
      "make check M=10",
    ];
    const rows = items.map((s, i) => {
      const left = i < 6;
      const r = K.el(g, "g", { transform: `translate(${left ? 80 : 640} ${left ? 136 + i * 54 : 136 + (i - 6) * 54})` });
      const bx = K.el(r, "rect", { width: 32, height: 32, rx: 7, fill: "none", stroke: K.color.muted, "stroke-width": 2 });
      const tick = K.text(r, 16, 26, "✓", { "font-size": 26, "text-anchor": "middle", fill: K.color.moss, "font-weight": 700 });
      K.text(r, 50, 25, s, { "font-size": 22, "font-family": K.color.mono });
      return { r, bx, tick };
    });
    const chk = K.el(g, "g", {});
    K.el(chk, "rect", { x: 80, y: 476, width: 1120, height: 200, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(chk, 110, 516, "The checkpoint", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    const reqs = [
      ["format followed", "≥ 90%"],
      ["replies that end by themselves", "≥ 90%"],
      ["Removed exactly right", "≥ 45%"],
      ["same reply after reloading", "≥ 95%"],
      ["peak memory", "< 18 GB"],
    ].map(([a, b], i) => {
      const x = i < 3 ? 110 : 680;
      const y = 562 + (i % 3) * 42;
      const r = K.el(chk, "g", {});
      K.text(r, x, y, a, { "font-size": 22 });
      K.text(r, x + 470, y, b, { "font-size": 22, "font-weight": 700, "text-anchor": "end", "font-family": K.color.mono });
      return r;
    });
    const starts = [0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.2, 0.34];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((row, i) => {
        K.show(row.r, P(K, t, d, starts[i]));
        const done = P(K, t, d, starts[i] + 0.04, 0.03);
        row.tick.style.opacity = done;
        row.bx.setAttribute("stroke", done > 0.5 ? K.color.moss : K.color.muted);
      });
      K.show(chk, P(K, t, d, 0.39), 10);
      [0.44, 0.54, 0.66, 0.79, 0.91].forEach((a, i) => K.show(reqs[i], P(K, t, d, a)));
    };
  };
})();
