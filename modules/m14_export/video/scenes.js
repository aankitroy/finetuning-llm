// M14's video: one drawing per scene in script.toml. Numbers come from the lesson and the reference
// run of export.py (data/reference_run.json, see the README). Pictures that aren't measured say so.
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
  function box(g, K, x, y, w, h, label, { fill, stroke, ink, size = 24, mono } = {}) {
    const b = K.el(g, "g", { transform: `translate(${x} ${y})` });
    K.el(b, "rect", { width: w, height: h, rx: 12, fill: fill || K.color.paper, stroke: stroke || K.color.line, "stroke-width": 2 });
    K.text(b, w / 2, h / 2 + size * 0.35, label, {
      "font-size": size, "text-anchor": "middle", fill: ink || K.color.ink, "font-weight": 600,
      ...(mono ? { "font-family": K.color.mono } : {}),
    });
    return b;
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
  function bar(g, K, x, y, w, frac, color, value, { h = 30, size = 22 } = {}) {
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

  // a small grid of cells standing for a matrix (a picture, not real numbers)
  function grid(g, K, x, y, rows, cols, cell, color, k = 0) {
    const m = K.el(g, "g", {});
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const v = Math.sin((i + 1) * 12.9898 + (j + 1) * 78.233 + k) * 43758.5453;
        K.el(m, "rect", { x: x + j * cell, y: y + i * cell, width: cell - 2, height: cell - 2, rx: 2, fill: color, opacity: 0.25 + 0.6 * (v - Math.floor(v)) });
      }
    }
    return m;
  }

  // the reference run (data/reference_run.json)
  const REF = {
    f16: { size: 3.09, bits: 16.03, speed: 56, mmlu: 63.2, lo: 57.5, hi: 68.8, chrf: 60.5 },
    q8: { size: 1.65, bits: 8.53, speed: 78, mmlu: 63.5, lo: 57.9, hi: 69.1, chrf: 60.6 },
    q4: { size: 0.99, bits: 5.11, speed: 103, mmlu: 59.7, lo: 54.0, hi: 65.6, chrf: 61.6 },
  };

  // ---------------------------------------------------------------- s01
  S.one_file = (g, K) => {
    const h = heading(g, K, "From three pieces to one file");
    const pieces = [
      ["Qwen2.5-1.5B", "the base model · 3.1 GB", K.color.ink],
      ["M10 adapter", "SFT · your rewrites", K.color.cobalt],
      ["M12 adapter", "DPO · your preferences", K.color.moss],
    ].map(([name, sub, color], i) => {
      const p = K.el(g, "g", {});
      const y = 150 + i * 120;
      panel(p, K, 80, y, 400, 96, { stroke: color });
      K.text(p, 104, y + 42, name, { "font-size": 26, "font-weight": 700, fill: color });
      K.text(p, 104, y + 74, sub, { "font-size": 18, fill: K.color.muted });
      return p;
    });
    const only = K.el(g, "g", {});
    K.el(only, "path", { d: "M80 520 v14 h400 v-14", fill: "none", stroke: K.color.muted, "stroke-width": 2 });
    K.text(only, 280, 566, "runs only in this course's Python (MLX)", { "font-size": 19, fill: K.color.muted, "text-anchor": "middle" });
    const arr = arrow(g, K, 510, 640, 330, K.color.cobalt);
    const file = K.el(g, "g", {});
    panel(file, K, 660, 200, 300, 260, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.el(file, "path", { d: "M900 200 v40 h60", fill: "none", stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(file, 810, 310, "rewrite.gguf", { "font-size": 28, "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt, "text-anchor": "middle" });
    K.text(file, 810, 350, "one file", { "font-size": 22, "text-anchor": "middle" });
    K.text(file, 810, 382, "weights · settings · vocabulary", { "font-size": 16, fill: K.color.muted, "text-anchor": "middle" });
    const tools = ["llama.cpp", "Ollama", "LM Studio"].map((s, i) => box(g, K, 1000, 200 + i * 90, 200, 70, s, { size: 22 }));
    const yours = K.el(g, "g", {});
    panel(yours, K, 560, 560, 640, 96, { stroke: K.color.moss });
    K.text(yours, 584, 600, "You write what goes into the file,", { "font-size": 22, "font-weight": 700 });
    K.text(yours, 584, 634, "and check it against llama.cpp's own tools.", { "font-size": 22, fill: K.color.moss, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      pieces.forEach((p, i) => K.show(p, P(K, t, d, 0.04 + i * 0.07), 8));
      K.show(only, P(K, t, d, 0.3));
      K.show(arr, P(K, t, d, 0.42));
      K.show(file, P(K, t, d, 0.45), 8);
      tools.forEach((b, i) => K.show(b, P(K, t, d, 0.6 + i * 0.05), 6));
      K.show(yours, P(K, t, d, 0.82), 8);
    };
  };

  // ---------------------------------------------------------------- s02
  S.merge = (g, K) => {
    const h = heading(g, K, "Merging: add the change in, once");
    const f = K.el(g, "g", {});
    panel(f, K, 80, 124, 1120, 70, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    mono(f, K, 104, 168, [["y = x @ W.T + ", K.color.ink], ["scale · (x @ A @ B)", K.color.cobalt, true], ["   both linear in x", K.color.muted]], 24);
    // linear layer
    const lin = K.el(g, "g", {});
    panel(lin, K, 80, 216, 540, 330);
    K.text(lin, 104, 254, "a linear layer", { "font-size": 23, "font-weight": 700 });
    grid(lin, K, 110, 280, 6, 6, 22, K.color.ink, 1);
    K.text(lin, 176, 432, "W", { "font-size": 22, "font-family": K.color.mono, "text-anchor": "middle" });
    K.text(lin, 176, 456, "outputs × inputs", { "font-size": 15, fill: K.color.muted, "text-anchor": "middle" });
    K.text(lin, 270, 350, "+", { "font-size": 40, "text-anchor": "middle" });
    grid(lin, K, 300, 280, 6, 6, 22, K.color.cobalt, 5);
    K.text(lin, 366, 432, "(A @ B).T", { "font-size": 22, "font-family": K.color.mono, fill: K.color.cobalt, "text-anchor": "middle" });
    K.text(lin, 366, 456, "turned around", { "font-size": 15, fill: K.color.muted, "text-anchor": "middle" });
    K.text(lin, 468, 350, "=", { "font-size": 40, "text-anchor": "middle" });
    grid(lin, K, 500, 300, 4, 4, 22, K.color.moss, 9);
    K.text(lin, 104, 520, "A @ B is inputs × outputs: the wrong way round", { "font-size": 18, fill: K.color.muted });
    // embedding
    const emb = K.el(g, "g", {});
    panel(emb, K, 660, 216, 540, 330);
    K.text(emb, 684, 254, "the token embedding", { "font-size": 23, "font-weight": 700 });
    grid(emb, K, 690, 280, 6, 4, 20, K.color.ink, 2);
    K.text(emb, 730, 432, "W", { "font-size": 22, "font-family": K.color.mono, "text-anchor": "middle" });
    K.text(emb, 730, 456, "tokens × dims", { "font-size": 15, fill: K.color.muted, "text-anchor": "middle" });
    K.text(emb, 810, 350, "+", { "font-size": 40, "text-anchor": "middle" });
    grid(emb, K, 840, 280, 6, 4, 20, K.color.amber, 6);
    K.text(emb, 880, 432, "A @ B", { "font-size": 22, "font-family": K.color.mono, fill: K.color.amber, "text-anchor": "middle" });
    K.text(emb, 880, 456, "already the same shape", { "font-size": 15, fill: K.color.muted, "text-anchor": "middle" });
    K.text(emb, 970, 350, "=", { "font-size": 40, "text-anchor": "middle" });
    grid(emb, K, 1000, 280, 6, 4, 20, K.color.moss, 11);
    K.text(emb, 684, 520, "a lookup table: no .T", { "font-size": 18, fill: K.color.muted });
    const res = K.el(g, "g", {});
    panel(res, K, 80, 570, 1120, 100, { stroke: K.color.moss });
    K.text(res, 104, 610, "Your merge vs mlx-lm's own fuse(), 113 weights:", { "font-size": 22 });
    K.text(res, 104, 648, "largest difference 0.002", { "font-size": 26, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss });
    K.text(res, 1176, 648, "rounding, in bfloat16", { "font-size": 19, fill: K.color.muted, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(f, P(K, t, d, 0.05), 6);
      K.show(lin, P(K, t, d, 0.25), 8);
      K.show(emb, P(K, t, d, 0.55), 8);
      K.show(res, P(K, t, d, 0.84), 8);
    };
  };

  // ---------------------------------------------------------------- s03
  S.merged_vs_separate = (g, K) => {
    const h = heading(g, K, "Merged or separate?");
    const mk = (x, title, color, rows, k) => {
      const c = K.el(g, "g", {});
      panel(c, K, x, 130, 540, 380, { stroke: color });
      K.text(c, x + 24, 172, title, { "font-size": 26, "font-weight": 700, fill: color });
      const items = rows.map(([mark, s], i) => {
        const r = K.el(c, "g", {});
        K.text(r, x + 24, 230 + i * 56, mark, { "font-size": 26, "font-weight": 700, fill: mark === "✓" ? K.color.moss : K.color.rose });
        K.text(r, x + 60, 230 + i * 56, s, { "font-size": 21 });
        return r;
      });
      grid(c, K, x + 440, 150, 3, 3, 22, color, k);
      return { c, items };
    };
    const merged = mk(80, "merged: one set of weights", K.color.cobalt, [
      ["✓", "any program runs it"],
      ["✓", "no extra work per token"],
      ["✗", "can't switch the adapter off"],
      ["✗", "one whole copy per adapter"],
    ], 3);
    const sep = mk(660, "separate: base + adapters", K.color.amber, [
      ["✓", "switch off, or swap, any time"],
      ["✓", "many adapters, one base"],
      ["✗", "the program must support it"],
      ["✗", "a little extra work per token"],
    ], 7);
    const order = K.el(g, "g", {});
    panel(order, K, 80, 540, 1120, 120, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(order, 104, 582, "In order, one after the other:", { "font-size": 21, "font-weight": 700 });
    mono(order, K, 104, 628, [["base", K.color.ink, true], ["  + M10  ", K.color.cobalt, true], ["→ merged", K.color.muted], ["  + M12  ", K.color.moss, true], ["→ merged", K.color.muted]], 24);
    K.text(order, 1176, 628, "M12 trained on top of M10", { "font-size": 19, fill: K.color.muted, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(merged.c, P(K, t, d, 0.03), 8);
      merged.items.forEach((r, i) => K.show(r, P(K, t, d, [0.06, 0.1, 0.26, 0.3][i])));
      K.show(sep.c, P(K, t, d, 0.36), 8);
      sep.items.forEach((r, i) => K.show(r, P(K, t, d, 0.42 + i * 0.05)));
      K.show(order, P(K, t, d, 0.72), 8);
    };
  };

  // ---------------------------------------------------------------- s04
  S.gguf_inside = (g, K) => {
    const h = heading(g, K, "Inside a GGUF file");
    const parts = [
      ["header", "GGUF · version 3 · 338 tensors · 21 settings", K.color.ink, 64],
      ["settings", "general.architecture = qwen2 · qwen2.block_count = 28 · …", K.color.cobalt, 110],
      ["tensor table", "name · shape · number type · where its data starts", K.color.amber, 90],
      ["tensor data", "338 tensors, each aligned to 32 bytes · about 3 GB", K.color.moss, 214],
    ];
    let y = 128;
    const rows = parts.map(([name, sub, color, hh]) => {
      const r = K.el(g, "g", {});
      K.el(r, "rect", { x: 80, y, width: 1120, height: hh, rx: 10, fill: K.color.paper, stroke: color, "stroke-width": 3 });
      K.text(r, 104, y + 38, name, { "font-size": 24, "font-weight": 700, fill: color });
      K.text(r, 300, y + 38, sub, { "font-size": 17, "font-family": K.color.mono, fill: K.color.muted });
      if (name === "settings") {
        K.text(r, 300, y + 76, "tokenizer.ggml.tokens = [151,936 tokens] · tokenizer.chat_template = …", { "font-size": 17, "font-family": K.color.mono, fill: K.color.muted });
      }
      y += hh + 14;
      return r;
    });
    const data = K.el(g, "g", {});
    for (let i = 0; i < 26; i++) {
      K.el(data, "rect", { x: 104 + i * 41, y: 516, width: 36, height: 110 - (i % 5) * 14, rx: 4, fill: K.color.moss, opacity: 0.3 + 0.1 * (i % 4) });
    }
    const one = K.text(g, 1200, 696, "one file: everything a program needs", { "font-size": 21, "font-weight": 700, fill: K.color.cobalt, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((r, i) => K.show(r, P(K, t, d, [0.08, 0.27, 0.48, 0.7][i]), 8));
      K.show(data, P(K, t, d, 0.74));
      K.show(one, P(K, t, d, 0.9));
    };
  };

  // ---------------------------------------------------------------- s05
  S.names_settings = (g, K) => {
    const h = heading(g, K, "llama.cpp's names, and the settings");
    const pairs = [
      ["model.layers.3.self_attn.q_proj.weight", "blk.3.attn_q.weight"],
      ["model.layers.3.mlp.gate_proj.weight", "blk.3.ffn_gate.weight"],
      ["model.layers.3.input_layernorm.weight", "blk.3.attn_norm.weight"],
      ["model.embed_tokens.weight", "token_embd.weight"],
      ["model.norm.weight", "output_norm.weight"],
    ];
    const rows = pairs.map(([a, b], i) => {
      const r = K.el(g, "g", {});
      const y = 160 + i * 46;
      mono(r, K, 80, y, [[a, K.color.muted]], 19);
      arrow(r, K, 560, 620, y - 6, K.color.cobalt);
      mono(r, K, 640, y, [[b, K.color.cobalt, true]], 19);
      return r;
    });
    const count = K.text(g, 1200, 400, "× 338 tensors: your exercise 2", { "font-size": 20, fill: K.color.muted, "text-anchor": "end" });
    const set = K.el(g, "g", {});
    panel(set, K, 80, 430, 1120, 240, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(set, 104, 470, "config.json → eight settings in the file (exercise 3)", { "font-size": 22, "font-weight": 700 });
    const kv = [
      ["block_count", "28"], ["embedding_length", "1536"], ["attention.head_count", "12"], ["attention.head_count_kv", "2"],
      ["feed_forward_length", "8960"], ["context_length", "131072"], ["rope.freq_base", "1000000"], ["attention.layer_norm_rms_epsilon", "1e-06"],
    ];
    const items = kv.map(([k, v], i) => {
      const x = 104 + (i % 2) * 550;
      const y = 516 + Math.floor(i / 2) * 38;
      return mono(set, K, x, y, [[`qwen2.${k} = `, K.color.ink], [v, K.color.cobalt, true]], 17);
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((r, i) => K.show(r, P(K, t, d, [0.05, 0.2, 0.24, 0.3, 0.34][i]), 6));
      K.show(count, P(K, t, d, 0.4));
      K.show(set, P(K, t, d, 0.5), 8);
      items.forEach((it, i) => K.show(it, P(K, t, d, 0.6 + i * 0.035, 0.04)));
    };
  };

  // ---------------------------------------------------------------- s06
  S.vocab = (g, K) => {
    const h = heading(g, K, "The vocabulary");
    const count = K.el(g, "g", {});
    panel(count, K, 80, 124, 1120, 120);
    K.el(count, "rect", { x: 104, y: 150, width: 1000, height: 40, rx: 6, fill: K.color.cobalt, opacity: 0.8 });
    K.el(count, "rect", { x: 1104, y: 150, width: 72, height: 40, rx: 6, fill: K.color.line });
    K.text(count, 104, 222, "151,665 tokens, with 151,387 merge rules", { "font-size": 20, "font-weight": 700, fill: K.color.cobalt });
    K.text(count, 1176, 222, "+271 padding rows: unused", { "font-size": 18, fill: K.color.muted, "text-anchor": "end" });
    const types = [
      ["normal", "Ġleverage · ies · Ġthe", K.color.ink],
      ["control", "<|im_end|> · <|fim_prefix|>", K.color.rose],
      ["user-defined", "<tool_call> · </tool_call>", K.color.amber],
      ["unused", "[PAD151665] …", K.color.muted],
    ].map(([name, ex, color], i) => {
      const r = K.el(g, "g", {});
      const y = 290 + i * 48;
      K.text(r, 104, y, name, { "font-size": 22, "font-weight": 700, fill: color });
      mono(r, K, 300, y, [[ex, K.color.ink]], 19);
      return r;
    });
    const stop = K.el(g, "g", {});
    panel(stop, K, 760, 268, 440, 168, { stroke: K.color.rose });
    K.text(stop, 784, 306, "<|im_end|> is control:", { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: K.color.rose });
    K.text(stop, 784, 342, "llama.cpp stops there,", { "font-size": 20 });
    K.text(stop, 784, 372, "and doesn't print it", { "font-size": 20 });
    K.text(stop, 784, 410, "look-alikes are control too", { "font-size": 17, fill: K.color.muted });
    const test = K.el(g, "g", {});
    panel(test, K, 80, 486, 1120, 186, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(test, 104, 526, "The test: 5 texts, split by both", { "font-size": 22, "font-weight": 700 });
    const tt = ["accents, an em dash", "a chat prompt", "code and digits", "an emoji, 中文", "leading spaces"].map((s, i) => {
      const r = K.el(test, "g", {});
      K.text(r, 104 + i * 218, 576, s, { "font-size": 17, fill: K.color.muted });
      K.text(r, 104 + i * 218, 618, "same ✓", { "font-size": 22, "font-weight": 700, fill: K.color.moss });
      return r;
    });
    const verdict = K.text(test, 1176, 656, "llama.cpp = Hugging Face, every token", { "font-size": 19, fill: K.color.moss, "font-weight": 700, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(count, P(K, t, d, 0.03), 6);
      types.forEach((r, i) => K.show(r, P(K, t, d, [0.34, 0.42, 0.56, 0.3][i])));
      K.show(stop, P(K, t, d, 0.44), 6);
      K.show(test, P(K, t, d, 0.68), 8);
      tt.forEach((r, i) => K.show(r, P(K, t, d, 0.74 + i * 0.03, 0.03)));
      K.show(verdict, P(K, t, d, 0.92));
    };
  };

  // ---------------------------------------------------------------- s07
  S.q8_0 = (g, K) => {
    const h = heading(g, K, "Q8_0 by hand");
    const vals = [7, -7, 35, 6, -29, 20, 71, 52, -127, 14, -3, 40, 88, -61, 9, 0, 33, -18, 101, -45, 12, 66, -90, 4, 27, -8, 59, -33, 18, 75, -22, 3];
    const blk = K.el(g, "g", {});
    K.text(blk, 80, 150, "32 weights at a time", { "font-size": 21, fill: K.color.muted });
    vals.forEach((v, i) => {
      const x = 80 + i * 35;
      const hgt = Math.abs(v) * 0.6;
      K.el(blk, "rect", { x, y: v >= 0 ? 240 - hgt : 240, width: 28, height: Math.max(2, hgt), rx: 3, fill: i === 8 ? K.color.rose : K.color.cobalt, opacity: 0.85 });
    });
    K.el(blk, "line", { x1: 76, y1: 240, x2: 1200, y2: 240, stroke: K.color.line, "stroke-width": 2 });
    const scale = K.el(g, "g", {});
    mono(scale, K, 80, 360, [["d = max|x| / 127", K.color.rose, true], ["   the largest becomes ±127", K.color.muted]], 22);
    const round = K.el(g, "g", {});
    mono(round, K, 80, 404, [["q = round(x × (1/d))", K.color.cobalt, true], ["   halves away from zero: 2.5 → 3, −2.5 → −3", K.color.muted]], 22);
    const bytes = K.el(g, "g", {});
    K.el(bytes, "rect", { x: 80, y: 440, width: 70, height: 60, rx: 6, fill: K.color.rose, opacity: 0.85 });
    K.text(bytes, 115, 478, "d", { "font-size": 22, "font-weight": 700, "text-anchor": "middle", fill: K.color.paper });
    for (let i = 0; i < 32; i++) {
      K.el(bytes, "rect", { x: 158 + i * 32, y: 440, width: 28, height: 60, rx: 4, fill: K.color.cobalt, opacity: 0.55 });
    }
    K.text(bytes, 115, 528, "2 bytes", { "font-size": 17, fill: K.color.muted, "text-anchor": "middle" });
    K.text(bytes, 670, 528, "32 bytes: one int8 per weight", { "font-size": 17, fill: K.color.muted, "text-anchor": "middle" });
    const total = K.el(g, "g", {});
    K.text(total, 80, 586, "34 bytes for 32 weights:", { "font-size": 24 });
    K.text(total, 400, 588, "8.5 bits per weight", { "font-size": 30, "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt });
    const check = K.el(g, "g", {});
    panel(check, K, 80, 614, 1120, 70, { stroke: K.color.moss });
    K.text(check, 104, 658, "Your bytes vs llama-quantize's, on the embedding and two layers:", { "font-size": 21 });
    K.text(check, 1176, 660, "identical ✓", { "font-size": 26, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(blk, P(K, t, d, 0.05), 6);
      K.show(scale, P(K, t, d, 0.15));
      K.show(round, P(K, t, d, 0.3));
      K.show(bytes, P(K, t, d, 0.56), 6);
      K.show(total, P(K, t, d, 0.72));
      K.show(check, P(K, t, d, 0.86), 6);
    };
  };

  // ---------------------------------------------------------------- s08
  S.kquants = (g, K) => {
    const h = heading(g, K, "K-quants, and the sizes");
    const sb = K.el(g, "g", {});
    panel(sb, K, 80, 124, 1120, 190);
    K.text(sb, 104, 162, "Q4_K: a super-block of 256 weights", { "font-size": 22, "font-weight": 700 });
    for (let i = 0; i < 8; i++) {
      const x = 104 + i * 134;
      K.el(sb, "rect", { x, y: 184, width: 126, height: 70, rx: 6, fill: K.color.amber, opacity: 0.2 + 0.08 * (i % 3) });
      K.el(sb, "rect", { x: x + 4, y: 188, width: 26, height: 20, rx: 3, fill: K.color.amber });
      K.text(sb, x + 70, 236, "32 × 4 bits", { "font-size": 14, "text-anchor": "middle", fill: K.color.muted });
    }
    K.text(sb, 104, 290, "each block its own scale and minimum, in 6 bits; two float16 numbers for those", { "font-size": 18, fill: K.color.muted });
    const mix = K.el(g, "g", {});
    mono(mix, K, 80, 358, [["Q4_K_M", K.color.amber, true], [" = mostly Q4_K (4.5 bits) + Q6_K (6.56 bits) for the embedding, half of attn_v and ffn_down", K.color.ink]], 17);
    const sizes = [
      ["F16", REF.f16, K.color.ink],
      ["Q8_0", REF.q8, K.color.cobalt],
      ["Q4_K_M", REF.q4, K.color.amber],
    ].map(([name, r, color], i) => {
      const row = K.el(g, "g", {});
      const y = 410 + i * 84;
      K.text(row, 80, y + 34, name, { "font-size": 24, "font-weight": 700, "font-family": K.color.mono, fill: color });
      bar(row, K, 260, y + 6, 640, r.size / 3.2, color, `${r.size.toFixed(2)} GB`, { h: 40, size: 24 });
      K.text(row, 1200, y + 34, `${r.bits.toFixed(2)} bits/weight`, { "font-size": 20, fill: K.color.muted, "text-anchor": "end" });
      return row;
    });
    const note = K.text(g, 80, 690, "made by llama-quantize; you don't write K-quants", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sb, P(K, t, d, 0.03), 6);
      K.show(mix, P(K, t, d, 0.36));
      K.show(note, P(K, t, d, 0.58));
      sizes.forEach((r, i) => K.show(r, P(K, t, d, 0.68 + i * 0.08), 6));
    };
  };

  // ---------------------------------------------------------------- s09
  S.quality = (g, K) => {
    const h = heading(g, K, "What does smaller cost?");
    const sub = K.text(g, 80, 140, "llama-server · M5's 50 test sentences · 285 MMLU questions · 95% intervals", { "font-size": 19, fill: K.color.muted });
    const fmt = K.el(g, "g", {});
    panel(fmt, K, 80, 164, 1120, 70);
    K.text(fmt, 104, 208, "in the Plain: format", { "font-size": 21 });
    ["F16", "Q8_0", "Q4_K_M"].forEach((s, i) => K.text(fmt, 480 + i * 240, 208, `${s} 100%`, { "font-size": 21, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss }));
    const x0 = 300; // the MMLU axis
    const sx = (v) => x0 + (v - 50) * 40; // 50% at x0, 70% at x0 + 800
    const axis = K.el(g, "g", {});
    K.el(axis, "line", { x1: sx(50), y1: 520, x2: sx(70), y2: 520, stroke: K.color.line, "stroke-width": 2 });
    [50, 55, 60, 65, 70].forEach((v) => K.text(axis, sx(v), 548, `${v}%`, { "font-size": 16, fill: K.color.muted, "text-anchor": "middle" }));
    K.text(axis, 80, 280, "MMLU", { "font-size": 22, "font-weight": 700 });
    const dots = [["F16", REF.f16, K.color.ink], ["Q8_0", REF.q8, K.color.cobalt], ["Q4_K_M", REF.q4, K.color.amber]].map(([name, r, color], i) => {
      const row = K.el(g, "g", {});
      const y = 320 + i * 64;
      K.text(row, 80, y + 8, name, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, fill: color });
      K.el(row, "line", { x1: sx(r.lo), y1: y, x2: sx(r.hi), y2: y, stroke: color, "stroke-width": 4, opacity: 0.6 });
      K.el(row, "circle", { cx: sx(r.mmlu), cy: y, r: 10, fill: color });
      K.text(row, sx(r.hi) + 16, y + 8, `${r.mmlu.toFixed(1)}%`, { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: color });
      return row;
    });
    const diffs = K.el(g, "g", {});
    panel(diffs, K, 80, 562, 1120, 132, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(diffs, 104, 598, "paired with F16, the same questions:", { "font-size": 19, fill: K.color.muted });
    mono(diffs, K, 104, 638, [["Q8_0   +0.4 (+0.0 to +1.1)", K.color.cobalt, true], ["   nothing lost", K.color.muted]], 20);
    mono(diffs, K, 104, 674, [["Q4_K_M −3.5 (−7.0 to −0.4)", K.color.amber, true], ["   real, small: keeps 94%", K.color.muted]], 20);
    const trade = K.text(g, 1176, 638, "a third the size,", { "font-size": 20, "text-anchor": "end", "font-weight": 700 });
    const trade2 = K.text(g, 1176, 674, `${REF.q4.speed} vs ${REF.f16.speed} tokens/s`, { "font-size": 20, "text-anchor": "end", "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.04));
      K.show(fmt, P(K, t, d, 0.22), 6);
      K.show(axis, P(K, t, d, 0.36));
      dots.forEach((r, i) => K.show(r, P(K, t, d, 0.38 + i * 0.06)));
      K.show(diffs, P(K, t, d, 0.5), 6);
      K.show(trade, P(K, t, d, 0.78));
      K.show(trade2, P(K, t, d, 0.82));
    };
  };

  // ---------------------------------------------------------------- s10
  S.licence = (g, K) => {
    const h = heading(g, K, "Licences and model cards");
    const lic = K.el(g, "g", {});
    panel(lic, K, 80, 124, 540, 380, { stroke: K.color.cobalt });
    K.text(lic, 104, 166, "Qwen2.5-1.5B: Apache-2.0", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    const may = ["use it", "change it", "share it, also commercially"].map((s, i) => {
      const r = K.el(lic, "g", {});
      K.text(r, 104, 220 + i * 42, "✓", { "font-size": 24, "font-weight": 700, fill: K.color.moss });
      K.text(r, 140, 220 + i * 42, s, { "font-size": 21 });
      return r;
    });
    const ask = K.el(lic, "g", {});
    K.text(ask, 104, 372, "in return:", { "font-size": 19, fill: K.color.muted });
    K.text(ask, 104, 410, "• the licence and notices go with it", { "font-size": 20 });
    K.text(ask, 104, 444, "• say what you changed", { "font-size": 20 });
    K.text(ask, 104, 484, "other models, other licences: check each", { "font-size": 17, fill: K.color.muted });
    const card = K.el(g, "g", {});
    panel(card, K, 660, 124, 540, 520, { fill: K.color.cobaltSoft, stroke: K.color.moss });
    K.text(card, 684, 166, "MODEL_CARD.md", { "font-size": 24, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss });
    const lines = [
      ["base model and its licence", "Qwen2.5-1.5B · Apache-2.0"],
      ["what was trained", "M9 data · M10 SFT · M12 DPO"],
      ["how it was tested", "format · chrF · MMLU, intervals"],
      ["what it's for, and not for", "one sentence, English; not tested for safety"],
    ].map(([a, b], i) => {
      const r = K.el(card, "g", {});
      K.text(r, 684, 226 + i * 96, a, { "font-size": 21, "font-weight": 700 });
      K.text(r, 684, 258 + i * 96, b, { "font-size": 18, fill: K.color.muted });
      return r;
    });
    const by = K.text(g, 1176, 684, "export.py writes it", { "font-size": 19, fill: K.color.muted, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(lic, P(K, t, d, 0.04), 8);
      may.forEach((r, i) => K.show(r, P(K, t, d, 0.18 + i * 0.05)));
      K.show(ask, P(K, t, d, 0.36));
      K.show(card, P(K, t, d, 0.62), 8);
      lines.forEach((r, i) => K.show(r, P(K, t, d, 0.7 + i * 0.06)));
      K.show(by, P(K, t, d, 0.66));
    };
  };

  // ---------------------------------------------------------------- s11
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const items = [
      "1. merge_lora",
      "2. gguf_tensor_name",
      "3. gguf_settings",
      "4. build_vocab",
      "5. quantize_q8_0",
      "6. bits_per_weight",
      "six questions in answers.toml",
      "export.py: about 4 minutes",
      "make check M=14",
    ];
    const rows = items.map((s, i) => {
      const left = i < 6;
      const r = K.el(g, "g", { transform: `translate(${left ? 80 : 640} ${left ? 132 + i * 48 : 132 + (i - 6) * 64})` });
      const bx = K.el(r, "rect", { width: 30, height: 30, rx: 7, fill: "none", stroke: K.color.muted, "stroke-width": 2 });
      const tick = K.text(r, 15, 25, "✓", { "font-size": 24, "text-anchor": "middle", fill: K.color.moss, "font-weight": 700 });
      K.text(r, 46, 23, s, { "font-size": 22, "font-family": K.color.mono });
      return { r, bx, tick };
    });
    const brew = K.text(g, 686, 360, "needs llama.cpp: brew install llama.cpp", { "font-size": 18, fill: K.color.muted });
    const chk = K.el(g, "g", {});
    panel(chk, K, 80, 446, 1120, 230, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(chk, 110, 486, "The checkpoint: your latest export.py run, with your current code", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    const reqs = [
      "your merge matches mlx-lm's; llama.cpp tokenizes like Hugging Face",
      "your Q8_0 bytes match llama-quantize's",
      "every file in the format; Q4_K_M keeps 90% of F16's MMLU",
    ].map((s, i) => K.text(chk, 110, 528 + i * 38, s, { "font-size": 21 }));
    const next = K.text(chk, 1170, 652, "Next, M15: serve it.", { "font-size": 24, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    const starts = [0.04, 0.08, 0.11, 0.14, 0.17, 0.2, 0.25, 0.3, 0.42];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((row, i) => {
        K.show(row.r, P(K, t, d, starts[i], 0.04));
        const done = P(K, t, d, starts[i] + 0.04, 0.03);
        row.tick.style.opacity = done;
        row.bx.setAttribute("stroke", done > 0.5 ? K.color.moss : K.color.muted);
      });
      K.show(brew, P(K, t, d, 0.34));
      K.show(chk, P(K, t, d, 0.46), 10);
      reqs.forEach((r, i) => K.show(r, P(K, t, d, [0.52, 0.64, 0.74][i], 0.03)));
      K.show(next, P(K, t, d, 0.92));
    };
  };
})();
