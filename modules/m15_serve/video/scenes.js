// M15's video: one drawing per scene in script.toml. Numbers come from the lesson and the reference
// run of bench.py (data/reference_run.json, see the README). Pictures that aren't measured say so.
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
    users: [[1, 227, 115, 148], [4, 498, 201, 260], [8, 754, 260, 354]],
    ttft: 23, whole: 115,
    cache: { tokens: 816, offN: 816, offMs: 94, onN: 25, onMs: 23 },
    ctx: { exchanges: 20, raw: 1209, slot: 1024, kept: 15, trimmed: 917 },
  };

  // ---------------------------------------------------------------- s01
  S.file_to_service = (g, K) => {
    const h = heading(g, K, "From a file to a service");
    const file = K.el(g, "g", {});
    panel(file, K, 80, 200, 260, 160, { stroke: K.color.cobalt });
    K.text(file, 210, 270, "rewrite-q4_k_m", { "font-size": 20, "font-family": K.color.mono, "text-anchor": "middle", fill: K.color.cobalt, "font-weight": 700 });
    K.text(file, 210, 300, ".gguf · 0.99 GB", { "font-size": 18, "font-family": K.color.mono, "text-anchor": "middle", fill: K.color.muted });
    K.text(file, 210, 336, "does nothing on its own", { "font-size": 17, "text-anchor": "middle", fill: K.color.muted });
    const a1 = arrow(g, K, 350, 430, 280, K.color.cobalt);
    const server = K.el(g, "g", {});
    panel(server, K, 440, 150, 400, 260, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(server, 640, 196, "llama-server", { "font-size": 26, "font-weight": 700, "font-family": K.color.mono, "text-anchor": "middle", fill: K.color.cobalt });
    K.text(server, 640, 228, "keeps the model loaded, answers over HTTP", { "font-size": 17, "text-anchor": "middle" });
    for (let i = 0; i < 8; i++) {
      K.el(server, "rect", { x: 470 + i * 44, y: 260, width: 36, height: 80, rx: 6, fill: K.color.cobalt, opacity: 0.25 + 0.08 * i });
    }
    K.text(server, 640, 380, "8 slots: 8 requests at once", { "font-size": 18, "text-anchor": "middle", fill: K.color.muted });
    const clients = ["chat.py", "bench.py", "any app"].map((s, i) => {
      const c = K.el(g, "g", {});
      box(c, K, 960, 160 + i * 90, 240, 66, s, { size: 22, mono: true });
      arrow(c, K, 950, 860, 193 + i * 90, K.color.muted);
      return c;
    });
    const you = K.el(g, "g", {});
    panel(you, K, 80, 470, 1120, 150, { stroke: K.color.moss });
    K.text(you, 104, 520, "clients send requests; the server answers", { "font-size": 24, "font-weight": 700 });
    K.text(you, 104, 566, "You write the client side: what every app that uses a model needs.", { "font-size": 22, fill: K.color.moss, "font-weight": 700 });
    K.text(you, 104, 600, "the same API as ChatGPT's and Claude's apps use", { "font-size": 18, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(file, P(K, t, d, 0.04), 8);
      K.show(a1, P(K, t, d, 0.16));
      K.show(server, P(K, t, d, 0.18), 8);
      clients.forEach((c, i) => K.show(c, P(K, t, d, 0.4 + i * 0.05), 6));
      K.show(you, P(K, t, d, 0.7), 8);
    };
  };

  // ---------------------------------------------------------------- s02
  S.request = (g, K) => {
    const h = heading(g, K, "One request, one reply");
    const req = K.el(g, "g", {});
    panel(req, K, 80, 124, 540, 400, { stroke: K.color.cobalt });
    K.text(req, 104, 162, "POST /v1/chat/completions", { "font-size": 20, "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt });
    [
      [["{", K.color.ink]],
      [['  "messages": [', K.color.ink]],
      [['    {"role": "system", ', K.color.muted], ['…', K.color.muted]],
      [['    {"role": "user", ', K.color.muted], ['"We leverage…"', K.color.ink]],
      [["  ],", K.color.ink]],
      [['  "max_tokens": ', K.color.ink], ["96", K.color.cobalt, true], [",", K.color.ink]],
      [['  "temperature": ', K.color.ink], ["0", K.color.cobalt, true], [",", K.color.ink]],
      [['  "stream": ', K.color.ink], ["false", K.color.cobalt, true]],
      [["}", K.color.ink]],
    ].forEach((pieces, i) => mono(req, K, 104, 206 + i * 34, pieces, 19));
    K.text(req, 104, 506, "your chat_request (exercise 1)", { "font-size": 17, fill: K.color.muted });
    const arr = arrow(g, K, 630, 690, 320, K.color.muted);
    const rep = K.el(g, "g", {});
    panel(rep, K, 700, 124, 500, 400, { stroke: K.color.moss });
    K.text(rep, 724, 162, "the reply", { "font-size": 20, "font-weight": 700, fill: K.color.moss });
    mono(rep, K, 724, 206, [['"content":', K.color.ink]], 18);
    mono(rep, K, 744, 238, [["Plain: We should use our", K.color.moss, true]], 17);
    mono(rep, K, 744, 262, [["strengths to move the needle…", K.color.moss, true]], 17);
    mono(rep, K, 744, 286, [["Removed: leverage", K.color.moss, true]], 17);
    mono(rep, K, 724, 334, [['"finish_reason": ', K.color.ink], ['"stop"', K.color.cobalt, true]], 18);
    K.text(rep, 744, 362, "or \"length\": cut off at max_tokens", { "font-size": 16, fill: K.color.muted });
    mono(rep, K, 724, 410, [['"usage": ', K.color.ink], ["71 in, 18 out", K.color.cobalt, true]], 18);
    K.text(rep, 744, 438, "tokens: what services bill", { "font-size": 16, fill: K.color.muted });
    const same = K.text(g, 80, 590, "Almost every server takes this request: llama-server, Ollama, vLLM, the cloud APIs.", { "font-size": 21 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(req, P(K, t, d, 0.08), 8);
      K.show(arr, P(K, t, d, 0.5));
      K.show(rep, P(K, t, d, 0.52), 8);
      K.show(same, P(K, t, d, 0.04));
    };
  };

  // ---------------------------------------------------------------- s03
  S.streaming = (g, K) => {
    const h = heading(g, K, "Streaming: a few words at a time");
    const words = ["Plain", ":", " We", " should", " use", " our", " strengths", " to", " move", " the", " needle", " …"];
    const lines = words.map((w, i) => mono(g, K, 80, 150 + i * 30, [["data: ", K.color.muted], ['{"delta": {"content": ', K.color.muted], [JSON.stringify(w), K.color.cobalt, true], ["}}", K.color.muted]], 17));
    const done = mono(g, K, 80, 150 + words.length * 30, [["data: [DONE]", K.color.moss, true]], 17);
    const screen = K.el(g, "g", {});
    panel(screen, K, 760, 140, 440, 150, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(screen, 784, 176, "what the reader sees", { "font-size": 17, fill: K.color.muted });
    const typed = [220, 254].map((y) => K.text(screen, 784, y, "", { "font-size": 20, "font-family": K.color.mono }));
    const times = K.el(g, "g", {});
    K.text(times, 760, 350, "first word", { "font-size": 20 });
    bar(times, K, 900, 330, 280, REF.ttft / REF.whole, K.color.moss, `${REF.ttft} ms`);
    K.text(times, 760, 400, "whole reply", { "font-size": 20 });
    bar(times, K, 900, 380, 280, 1, K.color.cobalt, "");
    K.text(times, 1172, 450, `${REF.whole} ms`, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt, "text-anchor": "end" });
    const same = K.el(g, "g", {});
    panel(same, K, 760, 500, 440, 110, { stroke: K.color.moss });
    K.text(same, 784, 542, "streamed = sent all at once", { "font-size": 20, "font-weight": 700 });
    K.text(same, 784, 582, "50 of 50 sentences ✓", { "font-size": 22, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      const shown = Math.floor(K.clamp((t / d - 0.12) / 0.4) * words.length);
      lines.forEach((l, i) => { l.style.opacity = i < shown ? 1 : 0; });
      done.style.opacity = shown >= words.length ? 1 : 0;
      typed[0].textContent = words.slice(0, Math.min(shown, 6)).join("").trim();
      typed[1].textContent = words.slice(6, shown).join("").trim();
      K.show(screen, P(K, t, d, 0.1));
      K.show(times, P(K, t, d, 0.55), 6);
      K.show(same, P(K, t, d, 0.86), 6);
    };
  };

  // ---------------------------------------------------------------- s04
  S.latency = (g, K) => {
    const h = heading(g, K, "Latency: percentiles, not averages");
    const ms = [102, 104, 106, 108, 109, 110, 112, 113, 114, 115, 116, 118, 120, 122, 125, 128, 132, 137, 148, 210];
    const bars = K.el(g, "g", {});
    ms.forEach((v, i) => {
      const hgt = (v - 60) * 1.6;
      K.el(bars, "rect", { x: 100 + i * 52, y: 520 - hgt, width: 40, height: hgt, rx: 4, fill: i === 19 ? K.color.rose : K.color.cobalt, opacity: 0.8 });
    });
    K.el(bars, "line", { x1: 90, y1: 520, x2: 1150, y2: 520, stroke: K.color.line, "stroke-width": 2 });
    K.text(bars, 100, 560, "20 requests, sorted by time (an illustration)", { "font-size": 17, fill: K.color.muted });
    const mark = (i, label, color) => {
      const m = K.el(g, "g", {});
      const x = 120 + i * 52;
      K.el(m, "line", { x1: x, y1: 200, x2: x, y2: 520, stroke: color, "stroke-width": 3, "stroke-dasharray": "6 5" });
      K.text(m, x, 188, label, { "font-size": 20, "font-weight": 700, "text-anchor": "middle", fill: color });
      return m;
    };
    const p50 = mark(9, "p50 115 ms", K.color.moss);
    const p95 = mark(18, "p95 148 ms", K.color.amber);
    const avg = K.el(g, "g", {});
    K.text(avg, 80, 620, "the average, 122 ms, hides the slow one people remember", { "font-size": 20 });
    const code = K.el(g, "g", {});
    mono(code, K, 80, 668, [["sorted(values)[ceil(q/100 · n) − 1]", K.color.cobalt, true], ["   your percentile (exercise 4)", K.color.muted]], 19);
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(bars, P(K, t, d, 0.1));
      K.show(p50, P(K, t, d, 0.3));
      K.show(p95, P(K, t, d, 0.45));
      K.show(avg, P(K, t, d, 0.6));
      K.show(code, P(K, t, d, 0.75));
    };
  };

  // ---------------------------------------------------------------- s05
  S.throughput = (g, K) => {
    const h = heading(g, K, "Throughput vs latency");
    const batch = K.el(g, "g", {});
    panel(batch, K, 80, 124, 1120, 150);
    K.text(batch, 104, 160, "continuous batching: one pass of the model, the next token for every active reply", { "font-size": 19 });
    for (let s = 0; s < 8; s++) {
      for (let k = 0; k < 14; k++) {
        K.el(batch, "rect", { x: 104 + k * 34, y: 180 + s * 10, width: 28, height: 7, rx: 2, fill: K.color.cobalt, opacity: 0.3 + 0.07 * s });
      }
    }
    K.text(batch, 620, 222, "8 slots × each pass", { "font-size": 18, fill: K.color.muted });
    const rows = REF.users.map(([u, tok, p50, p95], i) => {
      const r = K.el(g, "g", {});
      const y = 320 + i * 100;
      K.text(r, 80, y + 26, `${u} user${u > 1 ? "s" : ""}`, { "font-size": 22, "font-weight": 700 });
      K.text(r, 230, y + 4, "tokens/s, all users", { "font-size": 15, fill: K.color.muted });
      bar(r, K, 230, y + 12, 420, tok / 800, K.color.moss, `${tok}`);
      K.text(r, 760, y + 4, "latency p50", { "font-size": 15, fill: K.color.muted });
      bar(r, K, 760, y + 12, 300, p50 / 300, K.color.amber, `${p50} ms`);
      return r;
    });
    const sum = K.text(g, 80, 660, "8 users: 3.3× the work done, each waits 2.3× as long", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(batch, P(K, t, d, 0.04), 6);
      rows.forEach((r, i) => K.show(r, P(K, t, d, [0.32, 0.45, 0.5][i]), 6));
      K.show(sum, P(K, t, d, 0.82));
    };
  };

  // ---------------------------------------------------------------- s06
  S.caching = (g, K) => {
    const h = heading(g, K, "Prompt caching");
    const c = REF.cache;
    const prompt = K.el(g, "g", {});
    K.text(prompt, 80, 160, `the prompt: instruction + 15 examples (${c.tokens} tokens), then the new sentence`, { "font-size": 19 });
    const row = (y, label, readFrom, color, note) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, y + 30, label, { "font-size": 22, "font-weight": 700, fill: color });
      for (let i = 0; i < 40; i++) {
        const read = i >= readFrom;
        K.el(r, "rect", { x: 280 + i * 22, y, width: 18, height: 44, rx: 3, fill: read ? color : K.color.line, opacity: read ? 0.85 : 0.6 });
      }
      K.text(r, 280, y + 76, note, { "font-size": 19, "font-family": K.color.mono });
      return r;
    };
    const off = row(200, "cache off", 0, K.color.rose, `read ${c.offN} tokens · ${c.offMs} ms`);
    const on = row(330, "cache on", 38, K.color.moss, `read ${c.onN} tokens · ${c.onMs} ms   (the start was reused)`);
    const legend = K.text(g, 280, 470, "grey: work kept from the last request; coloured: read now", { "font-size": 17, fill: K.color.muted });
    const tip = K.el(g, "g", {});
    panel(tip, K, 80, 520, 1120, 120, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(tip, 104, 566, "Only a matching start is reused.", { "font-size": 22, "font-weight": 700 });
    K.text(tip, 104, 606, "Put what stays the same first, and what changes last.", { "font-size": 21, fill: K.color.cobalt, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(prompt, P(K, t, d, 0.05));
      K.show(off, P(K, t, d, 0.38), 6);
      K.show(on, P(K, t, d, 0.6), 6);
      K.show(legend, P(K, t, d, 0.66));
      K.show(tip, P(K, t, d, 0.82), 6);
    };
  };

  // ---------------------------------------------------------------- s07
  S.context = (g, K) => {
    const h = heading(g, K, "When a chat outgrows its slot");
    const x = REF.ctx;
    const sx = (tok) => 80 + tok * 0.85;
    const slot = K.el(g, "g", {});
    K.el(slot, "rect", { x: 80, y: 150, width: x.slot * 0.85, height: 60, rx: 8, fill: "none", stroke: K.color.cobalt, "stroke-width": 3 });
    K.text(slot, 90, 140, `one slot: ${x.slot} tokens, prompt and reply`, { "font-size": 18, fill: K.color.cobalt, "font-weight": 700 });
    const raw = K.el(g, "g", {});
    K.el(raw, "rect", { x: 80, y: 250, width: 30, height: 50, rx: 4, fill: K.color.ink, opacity: 0.7 });
    for (let i = 0; i < x.exchanges; i++) {
      K.el(raw, "rect", { x: 112 + i * 50, y: 250, width: 46, height: 50, rx: 4, fill: K.color.amber, opacity: 0.35 + 0.025 * i });
    }
    K.el(raw, "rect", { x: 112 + x.exchanges * 50, y: 250, width: 30, height: 50, rx: 4, fill: K.color.cobalt });
    K.text(raw, 80, 336, `${x.exchanges} exchanges: ${x.raw} tokens`, { "font-size": 19 });
    K.el(raw, "line", { x1: sx(x.slot), y1: 130, x2: sx(x.slot), y2: 320, stroke: K.color.rose, "stroke-width": 3, "stroke-dasharray": "6 5" });
    const err = K.el(g, "g", {});
    panel(err, K, 80, 360, 1120, 64, { stroke: K.color.rose });
    mono(err, K, 104, 400, [["HTTP 400 ", K.color.rose, true], [`request (${x.raw} tokens) exceeds the available context size (${x.slot} tokens)`, K.color.ink]], 17);
    const fit = K.el(g, "g", {});
    K.el(fit, "rect", { x: 80, y: 460, width: 30, height: 50, rx: 4, fill: K.color.ink, opacity: 0.7 });
    for (let i = 0; i < x.kept; i++) {  // the newest exchanges, kept; the oldest are gone
      K.el(fit, "rect", { x: 112 + i * 50, y: 460, width: 46, height: 50, rx: 4, fill: K.color.moss, opacity: 0.45 + 0.03 * i });
    }
    K.el(fit, "rect", { x: 112 + x.kept * 50, y: 460, width: 30, height: 50, rx: 4, fill: K.color.cobalt });
    K.text(fit, 80, 546, `your fit_history: system kept, newest kept, oldest dropped whole → ${x.kept} exchanges, ${x.trimmed} tokens`, { "font-size": 19 });
    const ok = K.text(g, 80, 610, "the reply: fine ✓", { "font-size": 24, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(slot, P(K, t, d, 0.04));
      K.show(raw, P(K, t, d, 0.22), 6);
      K.show(err, P(K, t, d, 0.42), 6);
      K.show(fit, P(K, t, d, 0.62), 6);
      K.show(ok, P(K, t, d, 0.88));
    };
  };

  // ---------------------------------------------------------------- s08
  S.failures = (g, K) => {
    const h = heading(g, K, "When things go wrong");
    const retry = K.el(g, "g", {});
    panel(retry, K, 80, 124, 540, 300, { stroke: K.color.moss });
    K.text(retry, 104, 164, "try again, with growing waits", { "font-size": 22, "font-weight": 700, fill: K.color.moss });
    ["503 Loading model", "connection refused", "timeout"].forEach((s, i) => K.text(retry, 104, 210 + i * 36, "• " + s, { "font-size": 20, "font-family": K.color.mono }));
    [0.5, 1, 2].forEach((w, i) => {
      K.el(retry, "rect", { x: 104 + [0, 60, 180][i], y: 340, width: w * 120 - 10, height: 30, rx: 5, fill: K.color.moss, opacity: 0.6 });
      K.text(retry, 104 + [0, 60, 180][i] + 4, 400, `${w}s`, { "font-size": 16, fill: K.color.muted });
    });
    const no = K.el(g, "g", {});
    panel(no, K, 660, 124, 540, 140, { stroke: K.color.rose });
    K.text(no, 684, 164, "don't try again", { "font-size": 22, "font-weight": 700, fill: K.color.rose });
    K.text(no, 684, 206, "• 400 bad request: fix the request", { "font-size": 20, "font-family": K.color.mono });
    K.text(no, 684, 240, "  (too long? trim it)", { "font-size": 17, fill: K.color.muted });
    const cut = K.el(g, "g", {});
    panel(cut, K, 660, 284, 540, 140, { stroke: K.color.amber });
    K.text(cut, 684, 324, "cut off: not an error, but incomplete", { "font-size": 20, "font-weight": 700, fill: K.color.amber });
    mono(cut, K, 684, 366, [['"Plain: Our goal is"', K.color.ink]], 19);
    mono(cut, K, 684, 400, [['finish_reason: "length"', K.color.amber, true]], 19);
    const smoke = K.el(g, "g", {});
    panel(smoke, K, 80, 460, 1120, 200, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(smoke, 104, 500, "the smoke test: 12 requests, every reply checked twice", { "font-size": 22, "font-weight": 700 });
    K.text(smoke, 104, 548, "your validate_reply", { "font-size": 21, "font-family": K.color.mono, fill: K.color.cobalt });
    K.text(smoke, 500, 548, "=", { "font-size": 26, "font-weight": 700 });
    K.text(smoke, 560, 548, "the course's checks", { "font-size": 21, "font-family": K.color.mono });
    K.text(smoke, 104, 600, "and yours must catch the cut-off reply: a checker that passes everything isn't a test", { "font-size": 19, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(retry, P(K, t, d, 0.04), 6);
      K.show(no, P(K, t, d, 0.38), 6);
      K.show(cut, P(K, t, d, 0.5), 6);
      K.show(smoke, P(K, t, d, 0.7), 6);
    };
  };

  // ---------------------------------------------------------------- s09
  S.finetune_vs_prompt = (g, K) => {
    const h = heading(g, K, "Was fine-tuning worth it?");
    const sub = K.text(g, 80, 140, "M5's 50 test sentences · Instruct exported with your M14 code", { "font-size": 19, fill: K.color.muted });
    const rows = [
      ["your fine-tuned model", 1.0, 61.6, 78, K.color.moss],
      ["Instruct, told the format", 0.06, 53.8, 78, K.color.ink],
      ["Instruct + 15 examples", 0.0, 56.9, 816, K.color.amber],
    ].map(([name, fmt, chrf, ptoks, color], i) => {
      const r = K.el(g, "g", {});
      const y = 200 + i * 130;
      K.text(r, 80, y + 26, name, { "font-size": 22, "font-weight": 700, fill: color });
      K.text(r, 80, y + 60, `prompt: ${ptoks} tokens`, { "font-size": 17, fill: K.color.muted });
      K.text(r, 420, y - 2, "in the format", { "font-size": 15, fill: K.color.muted });
      bar(r, K, 420, y + 6, 300, fmt, color, `${Math.round(fmt * 100)}%`);
      K.text(r, 860, y - 2, "chrF", { "font-size": 15, fill: K.color.muted });
      bar(r, K, 860, y + 6, 250, (chrf - 40) / 30, color, chrf.toFixed(1));
      return r;
    });
    const diff = K.text(g, 80, 620, "chrF, fine-tuned minus Instruct + examples: +4.7 (+0.9 to +8.1)", { "font-size": 21, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.05));
      rows.forEach((r, i) => K.show(r, P(K, t, d, [0.5, 0.25, 0.36][i]), 6));
      K.show(diff, P(K, t, d, 0.82));
    };
  };

  // ---------------------------------------------------------------- s10
  S.three_tools = (g, K) => {
    const h = heading(g, K, "Prompt, fine-tune, or retrieve?");
    const cols = [
      ["prompting", "instructions and examples", ["cheapest first try", "no training", "tokens on every request", "a small model may not follow"], K.color.amber],
      ["fine-tuning", "teaches a behaviour", ["a format, a style, a skill", "your Plain:/Removed: rewrites", "change = train again", "doesn't add facts reliably"], K.color.moss],
      ["retrieval (RAG)", "look it up, put it in the prompt", ["facts that change", "facts that must be right", "can show its sources", "needs a search step"], K.color.cobalt],
    ].map(([name, sub, items, color], i) => {
      const c = K.el(g, "g", {});
      const x = 80 + i * 380;
      panel(c, K, x, 130, 360, 400, { stroke: color });
      K.text(c, x + 24, 172, name, { "font-size": 26, "font-weight": 700, fill: color });
      K.text(c, x + 24, 204, sub, { "font-size": 17, fill: K.color.muted });
      items.forEach((s, j) => K.text(c, x + 24, 262 + j * 52, "• " + s, { "font-size": 19 }));
      return c;
    });
    const combo = K.text(g, 80, 600, "They combine: a fine-tuned model, given retrieved facts.", { "font-size": 24, "font-weight": 700, fill: K.color.cobalt });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      cols.forEach((c, i) => K.show(c, P(K, t, d, [0.06, 0.38, 0.6][i]), 8));
      K.show(combo, P(K, t, d, 0.85));
    };
  };

  // ---------------------------------------------------------------- s11
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const items = [
      "1. chat_request",
      "2. read_stream",
      "3. fit_history",
      "4. percentile",
      "5. validate_reply",
      "6. with_retries",
      "six questions in answers.toml",
      "bench.py: about a minute",
      "chat.py: talk to your model",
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
    panel(chk, K, 80, 446, 1120, 230, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(chk, 110, 486, "The checkpoint: your latest bench.py run, with your current code", { "font-size": 22, "font-weight": 700, fill: K.color.cobalt });
    const reqs = [
      "a smoke test your checks and the course's agree on",
      "streaming that matches; 8 users ≥ 1.5× the throughput of 1",
      "the cache saves ≥ 90% of a long prompt; your model in the format",
    ].map((s, i) => K.text(chk, 110, 528 + i * 38, s, { "font-size": 21 }));
    const next = K.text(chk, 1170, 652, "Next, M16: your own specialist.", { "font-size": 24, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    const starts = [0.04, 0.08, 0.11, 0.14, 0.17, 0.2, 0.25, 0.3, 0.36];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((row, i) => {
        K.show(row.r, P(K, t, d, starts[i], 0.04));
        const done = P(K, t, d, starts[i] + 0.04, 0.03);
        row.tick.style.opacity = done;
        row.bx.setAttribute("stroke", done > 0.5 ? K.color.moss : K.color.muted);
      });
      K.show(chk, P(K, t, d, 0.5), 10);
      reqs.forEach((r, i) => K.show(r, P(K, t, d, [0.56, 0.66, 0.76][i], 0.03)));
      K.show(next, P(K, t, d, 0.92));
    };
  };
})();
