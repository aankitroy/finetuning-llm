// M8's video: one drawing per scene in script.toml. Numbers come from the reference runs of
// prepare.py and train.py (see the module README) and Qwen2.5-7B-Instruct's real size.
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

  // a small deterministic "random" number in [0, 1) for item k
  const rnd = (k) => {
    const x = Math.sin(k * 12.9898 + 78.233) * 43758.5453;
    return x - Math.floor(x);
  };

  // a lock icon, top-left at (x, y)
  function lock(g, K, x, y, color) {
    const l = K.el(g, "g", { transform: `translate(${x} ${y})` });
    K.el(l, "rect", { x: 0, y: 12, width: 24, height: 19, rx: 4, fill: color });
    K.el(l, "path", { d: "M5 12 v-4 a7 7 0 0 1 14 0 v4", fill: "none", stroke: color, "stroke-width": 3.5 });
    return l;
  }

  // ---------------------------------------------------------------- s01
  S.problem = (g, K) => {
    const h = heading(g, K, "A 7.6 billion parameter model");
    const steps = [
      ["M5", "0.5B, every weight"],
      ["M6", "LoRA, by hand"],
      ["M7", "1.5B, real tools"],
      ["M8", "7.6B: Qwen2.5-7B-Instruct"],
    ].map(([m, s], i) => {
      const c = K.el(g, "g", { transform: `translate(${80 + i * 285} 140)` });
      const last = i === 3;
      K.el(c, "rect", { width: 265, height: 76, rx: 12, fill: last ? K.color.cobaltSoft : K.color.paper, stroke: last ? K.color.cobalt : K.color.line, "stroke-width": 2 });
      K.text(c, 18, 32, m, { "font-size": 22, "font-weight": 700, fill: last ? K.color.cobalt : K.color.muted });
      K.text(c, 18, 60, s, { "font-size": last ? 18 : 20, fill: last ? K.color.cobalt : K.color.ink });
      return c;
    });
    // memory, to scale
    const X0 = 80;
    const PX = 1100 / 120;
    const bars = [
      ["the weights alone, in 16 bits", 15.2, "15.2 GB", K.color.cobalt],
      ["a full fine-tune", 120, "about 120 GB", K.color.rose],
    ].map(([label, v, val, color], i) => {
      const y = 320 + i * 120;
      const r = K.el(g, "g", {});
      K.text(r, X0, y - 14, label, { "font-size": 24 });
      const bar = K.el(r, "rect", { x: X0, y, width: 0, height: 50, rx: 6, fill: color });
      const tv = K.text(r, X0, y + 35, val, { "font-size": 26, "font-weight": 700, fill: i ? K.color.surface : K.color.ink });
      return { r, bar, tv, v, i };
    });
    const mac = K.el(g, "g", {});
    const mx = X0 + 36 * PX;
    K.el(mac, "line", { x1: mx, y1: 280, x2: mx, y2: 580, stroke: K.color.moss, "stroke-width": 4, "stroke-dasharray": "10 6" });
    K.text(mac, mx, 616, "your Mac: 36 GB", { "font-size": 28, "font-weight": 700, fill: K.color.moss, "text-anchor": "middle" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      steps.forEach((s, i) => K.show(s, P(K, t, d, [0.03, 0.12, 0.2, 0.3][i]), 10));
      bars.forEach((b) => {
        const p = P(K, t, d, [0.5, 0.68][b.i], 0.1);
        K.show(b.r, Math.min(1, p * 3));
        const w = b.v * PX * p;
        b.bar.setAttribute("width", w);
        // the small bar's value sits after it; the big bar's value sits inside it
        b.tv.setAttribute("x", b.i ? X0 + 20 : X0 + w + 14);
      });
      K.show(mac, P(K, t, d, 0.86));
    };
  };

  // ---------------------------------------------------------------- s02
  S.bits = (g, K) => {
    const h = heading(g, K, "Fewer bits, fewer levels");
    const rule = K.text(g, 640, 170, "n bits give 2ⁿ levels", { "font-size": 40, "text-anchor": "middle", "font-weight": 600 });
    const line = (y, n, label, color) => {
      const l = K.el(g, "g", {});
      K.text(l, 80, y - 30, label, { "font-size": 26, "font-weight": 700, fill: color });
      K.el(l, "line", { x1: 120, y1: y, x2: 1160, y2: y, stroke: K.color.line, "stroke-width": 2 });
      for (let k = 0; k < n; k++) {
        const x = 120 + (1040 * k) / (n - 1);
        K.el(l, "line", { x1: x, y1: y - (n > 20 ? 10 : 16), x2: x, y2: y + (n > 20 ? 10 : 16), stroke: color, "stroke-width": n > 20 ? 1.2 : 3 });
      }
      return l;
    };
    const l8 = line(290, 256, "8 bits: 256 levels (int8)", K.color.cobalt);
    const l4 = line(440, 16, "4 bits: 16 levels (int4)", K.color.moss);
    // a number snaps to its nearest level on the 4-bit line
    const v = 0.43;
    const vx = 120 + 1040 * v;
    const nearest = Math.round(v * 15) / 15;
    const nx = 120 + 1040 * nearest;
    const dot = K.el(g, "circle", { cx: vx, cy: 440, r: 11, fill: K.color.amber });
    const lbl = K.text(g, vx, 500, "", { "font-size": 22, "text-anchor": "middle", fill: K.color.amber, "font-weight": 600 });
    const foot = K.text(g, 640, 620, "Quantization: round each number to the nearest level.", { "font-size": 30, "text-anchor": "middle", "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(rule, P(K, t, d, 0.08));
      K.show(l8, P(K, t, d, 0.3));
      K.show(l4, P(K, t, d, 0.55));
      const show = P(K, t, d, 0.78);
      const snap = P(K, t, d, 0.86, 0.06);
      dot.style.opacity = show;
      dot.setAttribute("cx", K.lerp(vx, nx, snap));
      lbl.style.opacity = show;
      lbl.setAttribute("x", K.lerp(vx, nx, snap));
      lbl.textContent = snap > 0.5 ? "the nearest level" : "a number";
      K.show(foot, P(K, t, d, 0.8));
    };
  };

  // ---------------------------------------------------------------- s03
  S.by_hand = (g, K) => {
    const h = heading(g, K, "One group, by hand");
    const W = [-0.42, 0.05, 0.31, -0.18, 0.6, 0.12, -0.07, 0.44];
    const lo = Math.min(...W);
    const hi = Math.max(...W);
    const scale = (hi - lo) / 15;
    const codes = W.map((w) => Math.round((w - lo) / scale));
    const X0 = 140;
    const X1 = 1140;
    const xOf = (v) => X0 + ((v - lo) / (hi - lo)) * (X1 - X0);
    const tiles = W.map((w, i) => {
      const tg = K.el(g, "g", {});
      K.tile(tg, 80 + i * 140, 140, 120, 50, w.toFixed(2), { size: 22 });
      return tg;
    });
    // the 16 levels
    const axis = K.el(g, "g", {});
    K.el(axis, "line", { x1: X0, y1: 320, x2: X1, y2: 320, stroke: K.color.line, "stroke-width": 2 });
    for (let k = 0; k < 16; k++) {
      const x = X0 + ((X1 - X0) * k) / 15;
      K.el(axis, "line", { x1: x, y1: 306, x2: x, y2: 334, stroke: K.color.moss, "stroke-width": 2 });
      K.text(axis, x, 362, String(k), { "font-size": 18, "text-anchor": "middle", fill: K.color.muted, "font-family": K.color.mono });
    }
    const ends = K.el(g, "g", {});
    K.text(ends, X0, 280, `min ${lo.toFixed(2)} → 0`, { "font-size": 20, "text-anchor": "middle", fill: K.color.moss, "font-weight": 600 });
    K.text(ends, X1, 280, `max ${hi.toFixed(2)} → 15`, { "font-size": 20, "text-anchor": "middle", fill: K.color.moss, "font-weight": 600 });
    const dots = W.map((w, i) => K.el(g, "circle", { cx: xOf(w), cy: 320, r: 9, fill: K.color.amber, opacity: 0.9 - i * 0.02 }));
    const codeRow = K.el(g, "g", {});
    // each weight's code sits under its tile
    codes.forEach((c, i) => K.text(codeRow, 140 + i * 140, 226, `code ${c}`, { "font-size": 20, "text-anchor": "middle", "font-weight": 700, fill: K.color.moss }));
    const f = [
      ["scale = (max − min) / 15", `= ${scale.toFixed(3)}, the spacing`],
      ["bias = min", `= ${lo.toFixed(2)}`],
      ["code = round((w − bias) / scale)", "stored in 4 bits"],
      ["back: code × scale + bias", "off by at most half a step"],
    ].map(([a, b], i) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, 476 + i * 52, a, { "font-size": 24, "font-family": K.color.mono });
      K.text(r, 640, 476 + i * 52, b, { "font-size": 22, fill: i === 3 ? K.color.moss : K.color.muted, "font-weight": i === 3 ? 600 : 400 });
      return r;
    });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      tiles.forEach((tg, i) => K.show(tg, P(K, t, d, 0.02 + i * 0.01)));
      K.show(axis, P(K, t, d, 0.08));
      K.show(ends, P(K, t, d, 0.1));
      const snap = P(K, t, d, 0.56, 0.08);
      dots.forEach((dt, i) => {
        dt.style.opacity = P(K, t, d, 0.12);
        dt.setAttribute("cx", K.lerp(xOf(W[i]), X0 + ((X1 - X0) * codes[i]) / 15, snap));
      });
      K.show(codeRow, P(K, t, d, 0.6));
      [0.24, 0.38, 0.5, 0.7].forEach((a, i) => K.show(f[i], P(K, t, d, a), 8));
    };
  };

  // ---------------------------------------------------------------- s04
  S.groups = (g, K) => {
    const h = heading(g, K, "Groups: each gets its own scale");
    // 32 small weights and one big one, drawn as bars around a zero line
    const N = 32;
    const vals = Array.from({ length: N }, (_, k) => (rnd(k) - 0.5) * 0.2);
    vals[25] = 1.0;
    const panel = (x0, title, groups) => {
      const p = K.el(g, "g", {});
      K.text(p, x0, 160, title, { "font-size": 24, "font-weight": 600 });
      const Y0 = 420;
      const H = 220;
      const bw = 15;
      groups.forEach(([a, b]) => {
        const lo = Math.min(...vals.slice(a, b));
        const hi = Math.max(...vals.slice(a, b));
        for (let k = 0; k < 16; k++) {
          const v = lo + ((hi - lo) * k) / 15;
          const y = Y0 - ((v + 0.1) / 1.1) * H;
          K.el(p, "line", { x1: x0 + a * bw, y1: y, x2: x0 + b * bw - 2, y2: y, stroke: K.color.moss, "stroke-width": 1, opacity: 0.7 });
        }
      });
      vals.forEach((v, k) => {
        const yTop = Y0 - ((Math.max(v, 0) + 0.1) / 1.1) * H;
        const yBot = Y0 - ((Math.min(v, 0) + 0.1) / 1.1) * H;
        K.el(p, "rect", { x: x0 + k * bw + 3, y: yTop, width: bw - 6, height: Math.max(2, yBot - yTop), fill: k === 25 ? K.color.rose : K.color.cobalt });
      });
      return p;
    };
    const one = panel(80, "One scale for the whole row", [[0, N]]);
    const oneNote = K.text(g, 80, 470, "the small numbers crowd into a few levels", { "font-size": 20, fill: K.color.rose });
    const two = panel(680, "Groups, each with its own scale and bias", [[0, 16], [16, N]]);
    const twoNote = K.text(g, 680, 470, "only the big number's group is stretched", { "font-size": 20, fill: K.color.moss });
    const cost = K.el(g, "g", {});
    K.el(cost, "rect", { x: 80, y: 510, width: 1120, height: 150, rx: 14, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
    K.text(cost, 110, 556, "Real groups hold 64 weights. Each adds a 16-bit scale and a 16-bit bias:", { "font-size": 22 });
    K.text(cost, 110, 604, "32 bits / 64 weights = 0.5 extra bits", { "font-size": 26, "font-family": K.color.mono });
    const total = K.text(g, 1170, 640, "4 + 0.5 = 4.5 bits per weight", { "font-size": 28, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(one, P(K, t, d, 0.05));
      K.show(oneNote, P(K, t, d, 0.2));
      K.show(two, P(K, t, d, 0.36));
      K.show(twoNote, P(K, t, d, 0.42));
      K.show(cost, P(K, t, d, 0.56), 10);
      K.show(total, P(K, t, d, 0.86));
    };
  };

  // ---------------------------------------------------------------- s05
  S.size = (g, K) => {
    const h = heading(g, K, "Predict the size, then make it");
    const f = K.text(g, 640, 190, "7,615,616,512 × 4.5 / 8 = 4.28 GB", { "font-size": 38, "text-anchor": "middle", "font-family": K.color.mono });
    const fsub = K.text(g, 640, 232, "weights × bits per weight / bits per byte", { "font-size": 22, "text-anchor": "middle", fill: K.color.muted });
    const PX = 760 / 15.23;
    const bars = [
      ["16 bits (bf16)", 15.23, "15.23 GB", K.color.cobalt],
      ["8 bits, groups of 64", 8.1, "8.1 GB", K.color.amber],
      ["4 bits, groups of 64", 4.28, "4.28 GB", K.color.moss],
    ].map(([label, v, val, color], i) => {
      const y = 290 + i * 90;
      const r = K.el(g, "g", {});
      K.text(r, 80, y + 34, label, { "font-size": 22, "font-weight": i === 2 ? 700 : 400 });
      const bar = K.el(r, "rect", { x: 330, y, width: 0, height: 50, rx: 6, fill: color });
      const tv = K.text(r, 330, y + 35, val, { "font-size": 26, "font-weight": 700 });
      return { r, bar, tv, v };
    });
    const done = K.el(g, "g", {});
    K.text(done, 80, 620, "prepare.py, with your code: 7 seconds, 15.23 GB → 4.28 GB", { "font-size": 26, "font-weight": 600 });
    K.text(done, 80, 660, "exactly as predicted", { "font-size": 24, fill: K.color.moss, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(f, P(K, t, d, 0.04));
      K.show(fsub, P(K, t, d, 0.1));
      bars.forEach((b, i) => {
        const p = P(K, t, d, [0.42, 0.86, 0.5][i], 0.08);
        K.show(b.r, Math.min(1, p * 3));
        const w = b.v * PX * p;
        b.bar.setAttribute("width", w);
        b.tv.setAttribute("x", 330 + w + 14);
      });
      K.show(done, P(K, t, d, 0.55));
    };
  };

  // ---------------------------------------------------------------- s06
  S.cost = (g, K) => {
    const h = heading(g, K, "What do 4 bits cost here?");
    const sub = K.text(g, 80, 150, "The 7B before any training, on the M5 task", { "font-size": 24, fill: K.color.muted });
    const cols = [80, 420, 680, 960];
    const head = K.el(g, "g", {});
    ["stored in", "size on disk", "memory to run", "held-out loss"].forEach((s, i) => K.text(head, cols[i], 220, s, { "font-size": 22, fill: K.color.muted }));
    const rows = [
      ["16 bits", "15.2 GB", "17.3 GB", "2.388"],
      ["8 bits", "8.1 GB", "10.5 GB", "2.377"],
      ["4 bits", "4.3 GB", "6.8 GB", "2.374"],
    ].map((cells, r) => {
      const y = 280 + r * 70;
      const row = K.el(g, "g", {});
      K.el(row, "line", { x1: 80, y1: y + 24, x2: 1200, y2: y + 24, stroke: K.color.line });
      cells.forEach((c, i) => K.text(row, cols[i], y, c, {
        "font-size": 28, "font-weight": i === 0 || i === 3 ? 700 : 400,
        fill: i === 3 ? K.color.moss : K.color.ink, "font-family": i ? K.color.mono : K.color.font,
      }));
      return row;
    });
    const same = K.text(g, 80, 530, "No measurable difference, at under a third of the memory.", { "font-size": 28, "font-weight": 600, fill: K.color.moss });
    const warn = K.text(g, 80, 600, "Not always free: smaller models, and 2 or 3 bits, lose more.", { "font-size": 26, fill: K.color.rose });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.03));
      K.show(head, P(K, t, d, 0.08));
      [0.14, 0.3, 0.38].forEach((a, i) => K.show(rows[i], P(K, t, d, a), 8));
      K.show(same, P(K, t, d, 0.55));
      K.show(warn, P(K, t, d, 0.78));
    };
  };

  // ---------------------------------------------------------------- s07
  S.qlora = (g, K) => {
    const h = heading(g, K, "QLoRA: LoRA on frozen 4-bit weights");
    const wires = K.el(g, "g", {});
    const wire = (dd, color) => K.el(wires, "path", { d: dd, fill: "none", stroke: color || K.color.muted, "stroke-width": 3 });
    wire("M170 300 H210 V230 H250");
    wire("M560 230 H600");
    wire("M860 230 H960 V272");
    wire("M210 300 V380 H250", K.color.moss);
    wire("M560 380 H600", K.color.moss);
    wire("M860 380 H960 V328", K.color.moss);
    wire("M988 300 H1030");
    const x = box(g, K, 80, 270, 90, 60, "x", { size: 28 });
    const W = box(g, K, 250, 195, 310, 70, "W: 4-bit codes", { fill: K.color.cobaltSoft, stroke: K.color.cobalt, ink: K.color.cobalt, size: 22 });
    const lk = lock(g, K, 528, 165, K.color.muted);
    const deq = box(g, K, 600, 195, 260, 70, "back to numbers", { dash: "8 6", stroke: K.color.cobalt, ink: K.color.cobalt, size: 22 });
    const side = K.el(g, "g", {});
    box(side, K, 250, 345, 310, 70, "A: 32-bit", { stroke: K.color.moss, ink: K.color.moss, size: 22 });
    box(side, K, 600, 345, 260, 70, "B: 32-bit", { stroke: K.color.moss, ink: K.color.moss, size: 22 });
    const plus = K.el(g, "g", {});
    K.el(plus, "circle", { cx: 960, cy: 300, r: 28, fill: K.color.paper, stroke: K.color.ink, "stroke-width": 2 });
    K.text(plus, 960, 311, "+", { "font-size": 34, "text-anchor": "middle" });
    const out = box(g, K, 1030, 270, 160, 60, "output", { size: 24 });
    const fly = K.text(g, 730, 180, "on the fly, every forward pass", { "font-size": 18, "text-anchor": "middle", fill: K.color.muted });
    // the gradient flows back, through the frozen weights, to A and B
    const grad = K.el(g, "path", {
      d: "M1110 340 V460 H210 V430", fill: "none", stroke: K.color.amber, "stroke-width": 4, "stroke-dasharray": "14 10",
    });
    const gradLbl = K.text(g, 660, 492, "the gradient flows back to A and B; W never changes", { "font-size": 22, "text-anchor": "middle", fill: K.color.amber, "font-weight": 600 });
    const count = K.el(g, "g", {});
    K.text(count, 80, 580, "rank 8 on q, k, v, o in all 28 blocks", { "font-size": 26 });
    K.text(count, 80, 630, "5,046,272 numbers: 0.066% of the model", { "font-size": 32, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(x.b, P(K, t, d, 0.04));
      K.show(W.b, P(K, t, d, 0.06));
      K.show(lk, P(K, t, d, 0.1));
      K.show(deq.b, P(K, t, d, 0.18));
      K.show(fly, P(K, t, d, 0.2));
      K.show(wires, P(K, t, d, 0.06));
      K.show(plus, P(K, t, d, 0.1));
      K.show(out.b, P(K, t, d, 0.12));
      K.show(side, P(K, t, d, 0.36), 10);
      const p = P(K, t, d, 0.3, 0.2);
      grad.style.opacity = Math.min(1, p * 4);
      grad.setAttribute("stroke-dashoffset", String(-200 * p));
      K.show(gradLbl, P(K, t, d, 0.36));
      K.show(count, P(K, t, d, 0.62), 10);
    };
  };

  // ---------------------------------------------------------------- s08
  S.checkpointing = (g, K) => {
    const h = heading(g, K, "Gradient checkpointing");
    const NB = 7;
    const strip = (y, label, keepAll, color) => {
      const s = K.el(g, "g", {});
      K.text(s, 80, y - 74, label, { "font-size": 24, "font-weight": 600, fill: color });
      for (let i = 0; i < NB; i++) {
        const bx = 80 + i * 160;
        K.el(s, "rect", { x: bx, y, width: 130, height: 40, rx: 8, fill: K.color.paper, stroke: K.color.line, "stroke-width": 2 });
        K.text(s, bx + 65, y + 27, `block ${i + 1}`, { "font-size": 18, "text-anchor": "middle", fill: K.color.muted });
        // what it keeps for the backward pass
        const n = keepAll ? 4 : 1;
        for (let k = 0; k < n; k++) K.el(s, "rect", { x: bx + 10 + k * 28, y: y - 34, width: 22, height: 26, rx: 4, fill: color, opacity: k ? 0.6 : 1 });
      }
      return s;
    };
    const off = strip(230, "Without: every block keeps everything inside it", true, K.color.rose);
    const on = strip(420, "With: keep only each block's input, recompute the rest", false, K.color.moss);
    const re = K.text(g, 640, 490, "↻ recomputed during the backward pass, when it's needed", { "font-size": 22, "text-anchor": "middle", fill: K.color.moss });
    const tbl = K.el(g, "g", {});
    const rows = [["", "peak memory", "time"], ["with", "8.4 GB", "92 s"], ["without", "13.8 GB", "85 s"]];
    rows.forEach((r, i) => r.forEach((c, j) => K.text(tbl, [80, 260, 460][j], 560 + i * 40, c, {
      "font-size": i ? 26 : 20, fill: i ? (i === 1 ? K.color.moss : K.color.rose) : K.color.muted, "font-weight": i && j ? 700 : 400,
      "font-family": i && j ? K.color.mono : K.color.font,
    })));
    const sum = K.el(g, "g", {});
    K.text(sum, 1200, 600, "5 GB saved", { "font-size": 34, "font-weight": 700, fill: K.color.moss, "text-anchor": "end" });
    K.text(sum, 1200, 640, "for about 8% more time, same loss", { "font-size": 24, "text-anchor": "end" });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(off, P(K, t, d, 0.06));
      K.show(on, P(K, t, d, 0.2));
      K.show(re, P(K, t, d, 0.32));
      K.show(tbl, P(K, t, d, 0.5));
      K.show(sum, P(K, t, d, 0.8), 10);
    };
  };

  // ---------------------------------------------------------------- s09
  S.results = (g, K) => {
    const h = heading(g, K, "QLoRA on the 7B: the results");
    const card = (x, y, label, value, color) => {
      const c = K.el(g, "g", { transform: `translate(${x} ${y})` });
      K.el(c, "rect", { width: 360, height: 100, rx: 14, fill: K.color.paper, stroke: K.color.line });
      K.text(c, 22, 36, label, { "font-size": 20, fill: K.color.muted });
      K.text(c, 22, 78, value, { "font-size": 30, "font-weight": 700, fill: color || K.color.ink });
      return c;
    };
    const cards = [
      card(80, 140, "held-out loss", "2.374 → 0.542", K.color.moss),
      card(460, 140, "chrF vs the references", "59.6 → 66.0"),
      card(840, 140, "ordinary questions", "10 / 10 right"),
      card(80, 260, "peak memory", "8.5 GB"),
      card(460, 260, "training", "about 3 minutes"),
      card(840, 260, "adapter / reloaded", "20 MB / 60 of 60"),
    ];
    const why = K.el(g, "g", {});
    K.el(why, "rect", { x: 80, y: 400, width: 1120, height: 250, rx: 14, fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 2 });
    K.text(why, 110, 446, "Why does the 7B start so high? (2.37, against 1.16 for the 1.5B)", { "font-size": 24, "font-weight": 600, fill: K.color.cobalt });
    K.text(why, 110, 500, "It writes good rewrites, but in its own words,", { "font-size": 24 });
    K.text(why, 110, 540, "so it gives the house style's exact wording a low probability.", { "font-size": 24 });
    K.text(why, 110, 600, "The adapters teach it the wording.", { "font-size": 26, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      [0.03, 0.16, 0.24, 0.3, 0.36, 0.44].forEach((a, i) => K.show(cards[i], P(K, t, d, a), 10));
      K.show(why, P(K, t, d, 0.66), 10);
    };
  };

  // ---------------------------------------------------------------- s10
  S.journey = (g, K) => {
    const h = heading(g, K, "One task, M5 to M8");
    const sub = K.text(g, 80, 150, "held-out loss after training (lower is better)", { "font-size": 24, fill: K.color.muted });
    const BASE = 520;
    const sc = 300 / 1.0;
    const bars = [
      ["M5", "0.5B, full fine-tune", 0.94, K.color.amber],
      ["M6", "0.5B, your LoRA", 0.9, K.color.cobalt],
      ["M7", "1.5B, mlx-lm LoRA", 0.685, K.color.cobalt],
      ["M8", "7.6B, QLoRA", 0.542, K.color.moss],
    ].map(([m, s, v, color], i) => {
      const x = 120 + i * 270;
      const r = K.el(g, "rect", { x, width: 180, rx: 8, fill: color });
      const tv = K.text(g, x + 90, 0, v.toFixed(v === 0.94 || v === 0.9 ? 2 : 3), { "font-size": 30, "text-anchor": "middle", "font-weight": 700 });
      const lb = K.el(g, "g", {});
      K.text(lb, x + 90, BASE + 34, m, { "font-size": 24, "text-anchor": "middle", "font-weight": 700 });
      K.text(lb, x + 90, BASE + 62, s, { "font-size": 19, "text-anchor": "middle", fill: K.color.muted });
      return { r, tv, lb, v };
    });
    const axis = K.el(g, "line", { x1: 100, y1: BASE, x2: 1180, y2: BASE, stroke: K.color.line, "stroke-width": 2 });
    const foot = K.text(g, 640, 660, "A 7.6 billion parameter model, in under 9 GB.", { "font-size": 30, "text-anchor": "middle", "font-weight": 600, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(sub, P(K, t, d, 0.03));
      K.show(axis, P(K, t, d, 0.05));
      bars.forEach((b, i) => {
        const p = P(K, t, d, [0.1, 0.3, 0.45, 0.62][i], 0.08);
        const hh = b.v * sc * p;
        b.r.setAttribute("y", BASE - hh);
        b.r.setAttribute("height", hh);
        b.tv.setAttribute("y", BASE - hh - 12);
        b.tv.style.opacity = p;
        b.lb.style.opacity = Math.min(1, p * 3);
      });
      K.show(foot, P(K, t, d, 0.82));
    };
  };

  // ---------------------------------------------------------------- s11
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const items = [
      "1. quantize",
      "2. dequantize",
      "3. bits_per_weight",
      "4. quantized_gb",
      "5. convert_to_4bit",
      "six questions in answers.toml",
      "prepare.py: the 4-bit 7B",
      "train.py: QLoRA",
      "make check M=08",
    ];
    const rows = items.map((s, i) => {
      const left = i < 5;
      const r = K.el(g, "g", { transform: `translate(${left ? 80 : 640} ${left ? 160 + i * 64 : 160 + (i - 5) * 64})` });
      const bx = K.el(r, "rect", { width: 36, height: 36, rx: 8, fill: "none", stroke: K.color.muted, "stroke-width": 2 });
      const tick = K.text(r, 18, 29, "✓", { "font-size": 28, "text-anchor": "middle", fill: K.color.moss, "font-weight": 700 });
      K.text(r, 56, 28, s, { "font-size": 24, "font-family": K.color.mono });
      return { r, bx, tick };
    });
    const uses = K.text(g, 640, 470, "train.py uses your M5 and M7 code.", { "font-size": 24, fill: K.color.muted });
    const next = K.text(g, 80, 620, "Next, in M9: the data itself.", { "font-size": 30, "font-weight": 600 });
    const starts = [0.1, 0.14, 0.18, 0.22, 0.26, 0.42, 0.5, 0.56, 0.62];
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((row, i) => {
        K.show(row.r, P(K, t, d, starts[i]));
        const done = P(K, t, d, starts[i] + 0.04, 0.03);
        row.tick.style.opacity = done;
        row.bx.setAttribute("stroke", done > 0.5 ? K.color.moss : K.color.muted);
      });
      K.show(uses, P(K, t, d, 0.7));
      K.show(next, P(K, t, d, 0.84));
    };
  };
})();
