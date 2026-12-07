// M19's video: one drawing per scene in script.toml. Numbers come from the reference run of
// train.py (data/reference_run.json, see the README) and Stable Diffusion 1.5's own sizes.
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

  function arrow(g, K, x1, x2, y, color) {
    const a = K.el(g, "g", {});
    K.el(a, "line", { x1, y1: y, x2: x2 - 8, y2: y, stroke: color || K.color.muted, "stroke-width": 3 });
    K.el(a, "path", { d: `M${x2} ${y} l-12 -8 v16 z`, fill: color || K.color.muted });
    return a;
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

  // the reference run (data/reference_run.json), rounded as the README rounds it
  const REF = {
    trigger: { base: 0.778, tuned: 0.869, diff: 0.091, low: 0.048, high: 0.132 },
    others: { base: 0.582, tuned: 0.554, text_base: 0.303, text_tuned: 0.293 },
    cost: { seconds: 550, minutes: 17, gb: 13.0, before: 5.8, after: 9.9 },
  };

  const ORANGE = "#f28c28";
  const TEAL = "#28beb4";
  const DARK = "#28283a";

  // ftbot, drawn the way mascot.py draws it; (x, y) is the middle of its body
  function ftbot(g, K, x, y, s = 1, armsUp = false) {
    const b = K.el(g, "g", { transform: `translate(${x} ${y}) scale(${s})` });
    for (const dx of [-38, 38]) K.el(b, "rect", { x: dx - 14, y: 70, width: 28, height: 60, rx: 8, fill: DARK });
    for (const side of [-1, 1]) {
      const ex = side * 130, ey = armsUp ? -70 : 40;
      K.el(b, "line", { x1: side * 75, y1: 0, x2: ex, y2: ey, stroke: DARK, "stroke-width": 16 });
      K.el(b, "circle", { cx: ex, cy: ey, r: 14, fill: ORANGE });
    }
    K.el(b, "rect", { x: -75, y: -75, width: 150, height: 150, rx: 28, fill: ORANGE, stroke: DARK, "stroke-width": 5 });
    for (const dx of [-30, 0, 30]) K.el(b, "circle", { cx: dx, cy: 23, r: 8, fill: DARK });
    K.el(b, "rect", { x: -60, y: -173, width: 120, height: 90, rx: 22, fill: ORANGE, stroke: DARK, "stroke-width": 5 });
    K.el(b, "rect", { x: -46, y: -148, width: 92, height: 40, rx: 16, fill: TEAL });
    for (const dx of [-22, 22]) K.el(b, "circle", { cx: dx, cy: -128, r: 9, fill: "#fff" });
    K.el(b, "line", { x1: 0, y1: -173, x2: 0, y2: -208, stroke: DARK, "stroke-width": 6 });
    K.el(b, "circle", { cx: 0, cy: -220, r: 12, fill: TEAL, stroke: DARK, "stroke-width": 3 });
    return b;
  }

  // a steady pseudo-random grey for cell i (the same every frame)
  function grey(i) {
    const v = Math.abs(Math.sin(i * 12.9898 + 78.233) * 43758.5453) % 1;
    const c = Math.round(60 + 160 * v);
    return `rgb(${c},${c},${c})`;
  }

  // a square of noise: n x n cells of grey
  function noise(g, K, x, y, size, n = 16, seed = 0) {
    const r = K.el(g, "g", {});
    const c = size / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      K.el(r, "rect", { x: x + j * c, y: y + i * c, width: c + 0.5, height: c + 0.5, fill: grey(seed + i * n + j) });
    }
    return r;
  }

  // a picture of ftbot with `amount` of noise over it (0 = clean, 1 = pure noise)
  function noisy(g, K, x, y, size, seed = 0) {
    const r = K.el(g, "g", {});
    K.el(r, "rect", { x, y, width: size, height: size, rx: 6, fill: "#bed7f0" });
    ftbot(r, K, x + size / 2, y + size * 0.62, size / 560);
    const n = noise(r, K, x, y, size, 14, seed);
    K.el(r, "rect", { x, y, width: size, height: size, rx: 6, fill: "none", stroke: K.color.line, "stroke-width": 2 });
    return { node: r, noise: n };
  }

  // ---------------------------------------------------------------- s01
  S.from_noise = (g, K) => {
    const h = heading(g, K, "A model that removes noise");
    const pics = [0, 1, 2, 3, 4].map((i) => noisy(g, K, 90 + i * 230, 190, 200, i * 300));
    const steps = K.el(g, "g", {});
    ["pure noise", "", "", "", "a picture"].forEach((s, i) => {
      if (s) K.text(steps, 190 + i * 230, 430, s, { "font-size": 20, "text-anchor": "middle", fill: K.color.muted });
    });
    const words = K.text(g, 640, 520, "guided by your words: “a picture of ftbot robot”", {
      "font-size": 26, "text-anchor": "middle", "font-weight": 600, fill: K.color.cobalt,
    });
    const end = K.text(g, 640, 600, "a little at a time: a diffusion model", { "font-size": 24, "text-anchor": "middle", fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      pics.forEach((p, i) => {
        K.show(p.node, P(K, t, d, 0.08 + i * 0.08), 6);
        p.noise.style.opacity = 1 - i / 4;
      });
      K.show(steps, P(K, t, d, 0.45));
      K.show(words, P(K, t, d, 0.55), 6);
      K.show(end, P(K, t, d, 0.8), 6);
    };
  };

  // ---------------------------------------------------------------- s02
  S.ftbot = (g, K) => {
    const h = heading(g, K, "ftbot: something it has never seen");
    const backs = ["#ebebe4", "#bed7f0", "#f5e1c8", "#c8e6c8", "#3c465f", "#e6c8dc"];
    const pics = backs.map((c, i) => {
      const p = K.el(g, "g", {});
      const x = 80 + (i % 3) * 190, y = 150 + Math.floor(i / 3) * 190;
      K.el(p, "rect", { x, y, width: 170, height: 170, rx: 8, fill: c });
      ftbot(p, K, x + 85 + (i % 2 ? 15 : -10), y + 110, 0.25 + 0.04 * (i % 3), i % 2 === 0);
      return p;
    });
    const cap = K.el(g, "g", {});
    K.text(cap, 700, 220, "20 pictures, one caption:", { "font-size": 24, fill: K.color.muted });
    const capText = K.text(cap, 700, 270, "", { "font-size": 30, "font-weight": 700, "font-family": K.color.mono });
    K.el(capText, "tspan", {}, "“a picture of ");
    const word = K.el(capText, "tspan", {}, "ftbot");
    K.el(capText, "tspan", {}, " robot”");
    const trig = K.el(g, "g", {});
    K.text(trig, 700, 350, "ftbot = the trigger word", { "font-size": 26, "font-weight": 700, fill: K.color.amber });
    K.text(trig, 700, 392, "made up: it means nothing to the model, yet", { "font-size": 21, fill: K.color.muted });
    const end = K.text(g, 80, 600, "Drawn by mascot.py, from seed 0: everyone trains on the same 20.", { "font-size": 22, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      pics.forEach((p, i) => K.show(p, P(K, t, d, 0.05 + i * 0.05), 6));
      K.show(cap, P(K, t, d, 0.4), 6);
      K.show(trig, P(K, t, d, 0.62), 6);
      word.setAttribute("fill", P(K, t, d, 0.62) > 0.5 ? K.color.amber : K.color.ink);
      K.show(end, P(K, t, d, 0.82), 6);
    };
  };

  // ---------------------------------------------------------------- s03
  S.latents = (g, K) => {
    const h = heading(g, K, "Latents: 48 times fewer numbers");
    const pic = K.el(g, "g", {});
    K.el(pic, "rect", { x: 80, y: 170, width: 300, height: 300, rx: 8, fill: "#bed7f0" });
    ftbot(pic, K, 230, 360, 0.55);
    K.text(pic, 230, 510, "512 × 512 × 3", { "font-size": 24, "text-anchor": "middle", "font-family": K.color.mono, "font-weight": 700 });
    K.text(pic, 230, 545, "786,432 numbers", { "font-size": 20, "text-anchor": "middle", fill: K.color.muted });
    const enc = K.el(g, "g", {});
    arrow(enc, K, 400, 520, 320, K.color.cobalt);
    K.text(enc, 460, 300, "VAE", { "font-size": 22, "text-anchor": "middle", "font-weight": 700, fill: K.color.cobalt });
    const lat = K.el(g, "g", {});
    for (let c = 3; c >= 0; c--) {
      const o = c * 22;
      const sq = noise(lat, K, 560 + o, 230 + o, 150, 8, 900 + c * 70);
      sq.setAttribute("opacity", 0.9);
      K.el(lat, "rect", { x: 560 + o, y: 230 + o, width: 150, height: 150, fill: "none", stroke: K.color.cobalt, "stroke-width": 2 });
    }
    K.text(lat, 670, 510, "4 × 64 × 64", { "font-size": 24, "text-anchor": "middle", "font-family": K.color.mono, "font-weight": 700, fill: K.color.cobalt });
    K.text(lat, 670, 545, "16,384 numbers", { "font-size": 20, "text-anchor": "middle", fill: K.color.muted });
    const dec = K.el(g, "g", {});
    arrow(dec, K, 820, 940, 320, K.color.moss);
    K.text(dec, 880, 300, "VAE", { "font-size": 22, "text-anchor": "middle", "font-weight": 700, fill: K.color.moss });
    K.el(dec, "rect", { x: 960, y: 220, width: 200, height: 200, rx: 8, fill: "#bed7f0" });
    ftbot(dec, K, 1060, 345, 0.37);
    K.text(dec, 1060, 455, "back to a picture", { "font-size": 20, "text-anchor": "middle", fill: K.color.muted });
    const end = K.text(g, 80, 630, "Every step of training and of making a picture works on the latents.", { "font-size": 22, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(pic, P(K, t, d, 0.06), 6);
      K.show(enc, P(K, t, d, 0.3), 6);
      K.show(lat, P(K, t, d, 0.4), 6);
      K.show(dec, P(K, t, d, 0.68), 6);
      K.show(end, P(K, t, d, 0.84), 6);
    };
  };

  // ---------------------------------------------------------------- s04
  S.forward = (g, K) => {
    const h = heading(g, K, "Adding noise: the forward process");
    const f = K.text(g, 80, 175, "", { "font-size": 26, "font-family": K.color.mono });
    [["noisy = ", K.color.ink], ["√ᾱ", K.color.cobalt], [" · picture + ", K.color.ink], ["√(1 − ᾱ)", K.color.amber], [" · noise", K.color.ink]]
      .forEach(([s, c]) => K.el(f, "tspan", { fill: c, "font-weight": 700 }, s));
    const ts = [0, 100, 300, 500, 700, 999];
    const ab = (t) => {
      // Stable Diffusion's scaled linear schedule
      let a = 1;
      for (let i = 0; i <= t; i++) {
        const b = Math.pow(Math.sqrt(0.00085) + (Math.sqrt(0.012) - Math.sqrt(0.00085)) * i / 999, 2);
        a *= 1 - b;
      }
      return a;
    };
    const pics = ts.map((tt, i) => {
      const p = noisy(g, K, 80 + i * 190, 220, 170, 2000 + i * 200);
      p.noise.style.opacity = Math.sqrt(1 - ab(tt));
      const lab = K.el(p.node, "g", {});
      K.text(lab, 165 + i * 190, 425, `t = ${tt}`, { "font-size": 20, "text-anchor": "middle", "font-family": K.color.mono });
      K.text(lab, 165 + i * 190, 455, `picture × ${Math.sqrt(ab(tt)).toFixed(2)}`, { "font-size": 18, "text-anchor": "middle", fill: K.color.cobalt });
      return p.node;
    });
    const end = K.text(g, 80, 560, "ᾱ (alpha bar): the share of the picture still there. 1 at the start, almost 0 at the end.", { "font-size": 22, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(f, P(K, t, d, 0.1), 6);
      pics.forEach((p, i) => K.show(p, P(K, t, d, 0.3 + i * 0.07), 6));
      K.show(end, P(K, t, d, 0.82), 6);
    };
  };

  // ---------------------------------------------------------------- s05
  S.unet = (g, K) => {
    const h = heading(g, K, "The U-Net guesses the noise");
    const ins = K.el(g, "g", {});
    box(ins, K, 80, 170, 280, 70, "noisy latents", { stroke: K.color.cobalt });
    box(ins, K, 80, 270, 280, 70, "the step, t", {});
    box(ins, K, 80, 370, 280, 70, "the prompt's vectors", { stroke: K.color.amber });
    const net = K.el(g, "g", {});
    for (const y of [205, 305, 405]) arrow(net, K, 370, 470, y, K.color.muted);
    K.el(net, "path", { d: "M480 170 L640 250 L640 360 L480 440 Z", fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 3 });
    K.el(net, "path", { d: "M640 250 L800 170 L800 440 L640 360 Z", fill: K.color.cobaltSoft, stroke: K.color.cobalt, "stroke-width": 3 });
    K.text(net, 640, 480, "U-Net: 860 million numbers", { "font-size": 22, "text-anchor": "middle", "font-weight": 700 });
    const out = K.el(g, "g", {});
    arrow(out, K, 810, 900, 305, K.color.cobalt);
    noise(out, K, 910, 230, 150, 8, 4000);
    K.text(out, 985, 420, "its noise guess", { "font-size": 20, "text-anchor": "middle", fill: K.color.muted });
    const loss = K.text(g, 80, 600, "loss = how far the guess is from the noise really added", { "font-size": 26, "font-weight": 700, fill: K.color.moss });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(ins, P(K, t, d, 0.08), 6);
      K.show(net, P(K, t, d, 0.3), 6);
      K.show(out, P(K, t, d, 0.5), 6);
      K.show(loss, P(K, t, d, 0.7), 6);
    };
  };

  // ---------------------------------------------------------------- s06
  S.denoise = (g, K) => {
    const h = heading(g, K, "Making a picture: 20 steps back");
    const rowA = K.text(g, 80, 160, "the latents at steps 1, 5, 10, 15 and 20", { "font-size": 20, fill: K.color.muted });
    const now = [0, 1, 2, 3, 4].map((i) => {
      const p = noisy(g, K, 80 + i * 175, 175, 150, 5000 + i * 100);
      p.noise.style.opacity = [1, 0.85, 0.6, 0.3, 0][i];
      return p.node;
    });
    const rowB = K.text(g, 80, 370, "the model's guess at the clean picture, at the same steps", { "font-size": 20, fill: K.color.cobalt, "font-weight": 600 });
    const guess = [0, 1, 2, 3, 4].map((i) => {
      const p = noisy(g, K, 80 + i * 175, 385, 150, 6000 + i * 100);
      p.noise.style.opacity = [0.55, 0.25, 0.12, 0.05, 0][i];
      return p.node;
    });
    const end = K.text(g, 80, 600, "The guess has the whole shape almost at once; later steps fill in detail.", { "font-size": 22, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(rowA, P(K, t, d, 0.08));
      now.forEach((p, i) => K.show(p, P(K, t, d, 0.12 + i * 0.06), 6));
      K.show(rowB, P(K, t, d, 0.5));
      guess.forEach((p, i) => K.show(p, P(K, t, d, 0.55 + i * 0.04), 6));
      K.show(end, P(K, t, d, 0.82), 6);
    };
  };

  // ---------------------------------------------------------------- s07
  S.guidance = (g, K) => {
    const h = heading(g, K, "Guidance: two guesses per step");
    const two = K.el(g, "g", {});
    box(two, K, 80, 180, 360, 70, "guess with the prompt", { stroke: K.color.amber });
    box(two, K, 80, 290, 360, 70, "guess with an empty prompt", {});
    const line = K.el(g, "g", {});
    const y = 470, x0 = 120;
    K.el(line, "circle", { cx: x0, cy: y, r: 10, fill: K.color.muted });
    K.text(line, x0, y + 45, "empty", { "font-size": 20, "text-anchor": "middle", fill: K.color.muted });
    K.el(line, "circle", { cx: x0 + 120, cy: y, r: 10, fill: K.color.amber });
    K.text(line, x0 + 120, y + 45, "prompt", { "font-size": 20, "text-anchor": "middle", fill: K.color.amber });
    const push = K.el(g, "g", {});
    arrow(push, K, x0, x0 + 120 * 7.5, y, K.color.cobalt);
    K.text(push, x0 + 900, y - 25, "7.5 × the difference", { "font-size": 24, "text-anchor": "middle", "font-weight": 700, fill: K.color.cobalt });
    const note = K.text(g, 520, 270, "the words reach the U-Net through cross-attention (attn2)", { "font-size": 22, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(note, P(K, t, d, 0.06), 6);
      K.show(two, P(K, t, d, 0.3), 6);
      K.show(line, P(K, t, d, 0.5));
      K.show(push, P(K, t, d, 0.65), 6);
    };
  };

  // ---------------------------------------------------------------- s08
  S.lora = (g, K) => {
    const h = heading(g, K, "A LoRA on the U-Net's attention");
    const asked = K.el(g, "g", {});
    K.text(asked, 80, 175, "base model, asked for ftbot:", { "font-size": 20, fill: K.color.muted });
    K.el(asked, "rect", { x: 80, y: 195, width: 220, height: 220, rx: 8, fill: "#d9d4cc" });
    const r = K.el(asked, "g", { transform: "translate(190 330) scale(0.45)" });
    K.el(r, "rect", { x: -60, y: -60, width: 120, height: 150, rx: 6, fill: "#9aa3ad", stroke: DARK, "stroke-width": 4 });
    K.el(r, "rect", { x: -50, y: -150, width: 100, height: 80, rx: 6, fill: "#c4ccd3", stroke: DARK, "stroke-width": 4 });
    for (const dx of [-20, 20]) K.el(r, "circle", { cx: dx, cy: -110, r: 10, fill: "#e8463c" });
    K.text(asked, 190, 450, "a robot, not this one", { "font-size": 20, "text-anchor": "middle", fill: K.color.muted });
    const count = K.el(g, "g", {});
    K.text(count, 400, 200, "32 attention layers", { "font-size": 28, "font-weight": 700 });
    K.text(count, 400, 240, "attn1 (the picture) and attn2 (the words)", { "font-size": 20, fill: K.color.muted });
    ["to_q", "to_k", "to_v", "to_out.0"].forEach((n, i) => {
      box(count, K, 400 + i * 150, 270, 135, 56, n, { mono: true, size: 20, stroke: K.color.cobalt, fill: K.color.cobaltSoft });
    });
    const tot = K.el(g, "g", {});
    K.text(tot, 400, 390, "32 × 4 = 128 projections", { "font-size": 28, "font-weight": 700, fill: K.color.cobalt });
    K.text(tot, 400, 440, "1,594,368 numbers trained: 0.19% of the U-Net", { "font-size": 24, "font-family": K.color.mono });
    const end = K.text(g, 80, 600, "Everything else stays frozen.", { "font-size": 22, "font-weight": 600 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(asked, P(K, t, d, 0.05), 6);
      K.show(count, P(K, t, d, 0.3), 6);
      K.show(tot, P(K, t, d, 0.6), 6);
      K.show(end, P(K, t, d, 0.85), 6);
    };
  };

  // ---------------------------------------------------------------- s09
  S.results = (g, K) => {
    const h = heading(g, K, "Same seeds, measured with CLIP");
    const trig = K.el(g, "g", {});
    K.text(trig, 80, 180, "asking for ftbot (18 pictures): similarity to ftbot", { "font-size": 22, "font-weight": 600 });
    bar(trig, K, 80, 205, 600, REF.trigger.base, K.color.muted, `base ${REF.trigger.base.toFixed(3)}`);
    bar(trig, K, 80, 250, 600, REF.trigger.tuned, K.color.moss, `tuned ${REF.trigger.tuned.toFixed(3)}`);
    const d = K.text(g, 80, 330,
      `tuned − base: +${REF.trigger.diff.toFixed(3)} (+${REF.trigger.low.toFixed(3)} to +${REF.trigger.high.toFixed(3)})`,
      { "font-size": 26, "font-weight": 700, "font-family": K.color.mono, fill: K.color.moss });
    const oth = K.el(g, "g", {});
    K.text(oth, 80, 410, "other prompts (8 pictures): similarity to ftbot", { "font-size": 22, "font-weight": 600 });
    bar(oth, K, 80, 435, 600, REF.others.base, K.color.muted, `base ${REF.others.base.toFixed(3)}`);
    bar(oth, K, 80, 480, 600, REF.others.tuned, K.color.cobalt, `tuned ${REF.others.tuned.toFixed(3)}`);
    const drift = K.text(g, 80, 580,
      `their text score: ${REF.others.text_base.toFixed(3)} → ${REF.others.text_tuned.toFixed(3)}: same subjects, a little of ftbot's colours`,
      { "font-size": 21, fill: K.color.amber, "font-weight": 600 });
    return (t, dd) => {
      K.show(h, P(K, t, dd, 0));
      K.show(trig, P(K, t, dd, 0.15), 6);
      K.show(d, P(K, t, dd, 0.32), 6);
      K.show(oth, P(K, t, dd, 0.55), 6);
      K.show(drift, P(K, t, dd, 0.78), 6);
    };
  };

  // ---------------------------------------------------------------- s10
  S.cost = (g, K) => {
    const h = heading(g, K, "What it costs on a Mac");
    const rows = [
      ["training (400 steps of 2)", `${REF.cost.seconds} s`],
      ["the whole run", `about ${REF.cost.minutes} minutes`],
      ["peak memory", `${REF.cost.gb.toFixed(1)} GB`],
      ["one picture, before / after", `${REF.cost.before} s / ${REF.cost.after} s`],
    ].map(([a, b], i) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, 200 + i * 70, a, { "font-size": 26 });
      K.text(r, 760, 200 + i * 70, b, { "font-size": 26, "font-weight": 700, "font-family": K.color.mono, fill: K.color.cobalt });
      return r;
    });
    const bot = K.el(g, "g", {});
    ftbot(bot, K, 1100, 470, 0.5, true);
    const end = K.text(g, 80, 560, "Look at the pictures, not only the numbers. Then try your own.", { "font-size": 24, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.08 + i * 0.12), 6));
      K.show(bot, P(K, t, d, 0.6), 6);
      K.show(end, P(K, t, d, 0.72), 6);
    };
  };
})();
