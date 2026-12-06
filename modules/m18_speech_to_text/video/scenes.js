// M18's video: one drawing per scene in script.toml. Numbers come from the reference run of
// train.py (data/reference_run.json, see the README) and Whisper small's own sizes.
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

  const pc1 = (x) => `${(100 * x).toFixed(1)}%`;

  // the reference run (data/reference_run.json), rounded as the README rounds it
  const REF = {
    base: { wer: 0.313, low: 0.277, high: 0.353 },
    tuned: { wer: 0.069, low: 0.044, high: 0.099, seconds: 169, gb: 8.7 },
    terms: [["SmolVLM", 0, 66, 66], ["Qwen", 0, 16, 16], ["QLoRA", 1, 16, 16], ["llama.cpp", 4, 16, 16], ["GGUF", 7, 16, 16], ["PEFT", 8, 9, 20]],
    steps300: { wer: 0.068, seconds: 339, gb: 8.8, diff: "-0.1 (-0.3 to 0.0)" },
    lora: { wer: 0.064, seconds: 150, gb: 6.3, diff: "-0.5 (-2.1 to +1.0)" },
  };

  // a made-up but steady wave: words are bursts, gaps are quiet (the same every frame)
  function loud(x) {
    const words = [[0.04, 0.16], [0.2, 0.3], [0.34, 0.52], [0.57, 0.7], [0.74, 0.94]];
    return words.some(([a, b]) => x > a && x < b) ? 0.35 + 0.6 * Math.abs(Math.sin(x * 61) * Math.cos(x * 23)) : 0.03;
  }

  function wave(g, K, x, y, w, h, color, upto = 1) {
    let dpath = `M${x} ${y}`;
    for (let i = 0; i <= 600; i++) {
      const f = i / 600;
      const v = f <= upto ? loud(f) * Math.sin(i * 1.7) : 0;
      dpath += ` L${x + f * w} ${y - v * h}`;
    }
    return K.el(g, "path", { d: dpath, fill: "none", stroke: color, "stroke-width": 1.6 });
  }

  // ---------------------------------------------------------------- s01
  S.two_halves = (g, K) => {
    const h = heading(g, K, "A model that listens: two halves");
    const w = K.el(g, "g", {});
    wave(w, K, 80, 300, 220, 70, K.color.cobalt);
    K.text(w, 80, 420, "30 seconds of sound", { "font-size": 19, fill: K.color.muted });
    const enc = K.el(g, "g", {});
    arrow(enc, K, 320, 380, 300, K.color.muted);
    box(enc, K, 390, 230, 260, 140, "encoder", { stroke: K.color.cobalt, size: 28 });
    K.text(enc, 520, 400, "sound → 1500 vectors", { "font-size": 19, "text-anchor": "middle", fill: K.color.muted });
    const dec = K.el(g, "g", {});
    arrow(dec, K, 660, 740, 300, K.color.cobalt);
    box(dec, K, 750, 230, 260, 140, "decoder", { stroke: K.color.moss, size: 28 });
    K.text(dec, 880, 400, "writes, token by token", { "font-size": 19, "text-anchor": "middle", fill: K.color.muted });
    const out = mono(g, K, 1030, 310, [["valid JSON", K.color.moss, true]], 24);
    const end = K.text(g, 80, 560, "Every model before this one was a decoder only.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(w, P(K, t, d, 0.08), 6);
      K.show(enc, P(K, t, d, 0.25), 6);
      K.show(dec, P(K, t, d, 0.45), 6);
      K.show(out, P(K, t, d, 0.6), 6);
      K.show(end, P(K, t, d, 0.78), 8);
    };
  };

  // ---------------------------------------------------------------- s02
  S.clips = (g, K) => {
    const h = heading(g, K, "The task: notes about this course");
    const ex = K.el(g, "g", {});
    K.text(ex, 80, 190, "written (the transcript)", { "font-size": 19, fill: K.color.muted });
    mono(ex, K, 80, 230, [["Fine-tune Qwen with ", K.color.ink], ["LoRA", K.color.cobalt, true], [" rank 8, then export the ", K.color.ink], ["GGUF", K.color.cobalt, true], [" at ", K.color.ink], ["Q4_K_M", K.color.cobalt, true]], 22);
    K.text(ex, 80, 290, "spoken (what the voice reads)", { "font-size": 19, fill: K.color.muted });
    mono(ex, K, 80, 330, [["Fine-tune Kwen with ", K.color.ink], ["Lora", K.color.amber, true], [" rank eight, then export the ", K.color.ink], ["G G U F", K.color.amber, true], [" at ", K.color.ink], ["Q four K M", K.color.amber, true]], 22);
    const tr = K.el(g, "g", {});
    panel(tr, K, 80, 390, 520, 140, { fill: K.color.cobaltSoft, stroke: K.color.cobalt });
    K.text(tr, 110, 440, "train: 400 clips", { "font-size": 26, "font-weight": 700 });
    K.text(tr, 110, 485, "10 voices, 18 sentence patterns", { "font-size": 20, fill: K.color.muted });
    const te = K.el(g, "g", {});
    panel(te, K, 660, 390, 540, 140, { stroke: K.color.amber });
    K.text(te, 690, 440, "test: 100 clips", { "font-size": 26, "font-weight": 700 });
    K.text(te, 690, 485, "4 other voices, 6 other sentence patterns", { "font-size": 20, fill: K.color.muted });
    const end = K.text(g, 80, 590, "Did it learn the words, in voices and sentences it never heard?", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(ex, P(K, t, d, 0.08), 6);
      K.show(tr, P(K, t, d, 0.5), 6);
      K.show(te, P(K, t, d, 0.66), 6);
      K.show(end, P(K, t, d, 0.82), 8);
    };
  };

  // ---------------------------------------------------------------- s03
  S.waveform = (g, K) => {
    const h = heading(g, K, "A recording is a list of numbers");
    const axis = K.el(g, "g", {});
    K.el(axis, "line", { x1: 80, y1: 330, x2: 1200, y2: 330, stroke: K.color.line, "stroke-width": 2 });
    K.text(axis, 80, 220, "+1", { "font-size": 18, fill: K.color.muted });
    K.text(axis, 80, 450, "−1", { "font-size": 18, fill: K.color.muted });
    const clip = K.el(g, "g", {});
    wave(clip, K, 110, 330, 420, 100, K.color.cobalt);
    K.text(clip, 110, 490, "your clip: about 5 s, 16,000 numbers a second", { "font-size": 19, fill: K.color.cobalt });
    const pad = K.el(g, "g", {});
    K.el(pad, "rect", { x: 540, y: 300, width: 660, height: 60, rx: 6, fill: K.color.line, opacity: 0.45 });
    K.text(pad, 870, 337, "silence (zeros) to 30 s", { "font-size": 21, "text-anchor": "middle", fill: K.color.muted, "font-weight": 600 });
    const end = K.text(g, 80, 580, "Always 480,000 samples: 30 seconds × 16,000.", { "font-size": 22, "font-weight": 700, "font-family": K.color.mono });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(axis, P(K, t, d, 0.05));
      K.show(clip, P(K, t, d, 0.1), 6);
      K.show(pad, P(K, t, d, 0.6), 6);
      K.show(end, P(K, t, d, 0.78), 8);
    };
  };

  // ---------------------------------------------------------------- s04
  S.spectrogram = (g, K) => {
    const h = heading(g, K, "The spectrogram: loudness of each pitch, over time");
    const frames = K.el(g, "g", {});
    wave(frames, K, 80, 210, 520, 40, K.color.cobalt);
    for (let i = 0; i < 9; i++) K.el(frames, "rect", { x: 100 + i * 52, y: 165, width: 80, height: 90, rx: 4, fill: "none", stroke: K.color.amber, "stroke-width": 1.5, opacity: 0.8 });
    K.text(frames, 640, 200, "frames: 25 ms each, one every 10 ms", { "font-size": 20, fill: K.color.amber });
    const spec = K.el(g, "g", {});
    const cols = 60, rows = 16, cw = 520 / cols, rh = 200 / rows;
    for (let c = 0; c < cols; c++) {
      const l = loud((c + 0.5) / cols);
      for (let r = 0; r < rows; r++) {
        const v = l * (0.35 + 0.65 * Math.abs(Math.sin(c * 0.9 + r * 1.3) * Math.cos(r * 0.7 - c * 0.2))) * (1 - r / (rows * 1.4));
        K.el(spec, "rect", { x: 80 + c * cw, y: 500 - (r + 1) * rh, width: cw + 0.5, height: rh + 0.5, fill: K.color.amber, opacity: Math.max(0.04, v) });
      }
    }
    K.el(spec, "rect", { x: 80, y: 300, width: 520, height: 200, fill: "none", stroke: K.color.line, "stroke-width": 2 });
    K.text(spec, 640, 360, "80 mel bands (pitch, low to high)", { "font-size": 20 });
    K.text(spec, 640, 400, "× 3000 frames (30 s)", { "font-size": 20 });
    const end = K.text(g, 80, 580, "What Whisper reads: 80 × 3000.", { "font-size": 24, "font-weight": 700, "font-family": K.color.mono });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(frames, P(K, t, d, 0.08), 6);
      K.show(spec, P(K, t, d, 0.4), 6);
      K.show(end, P(K, t, d, 0.78), 8);
    };
  };

  // ---------------------------------------------------------------- s05
  S.encoder_decoder = (g, K) => {
    const h = heading(g, K, "Encoder, then decoder");
    const enc = K.el(g, "g", {});
    box(enc, K, 80, 170, 300, 70, "80 × 3000", { mono: true });
    arrow(enc, K, 390, 460, 205, K.color.muted);
    box(enc, K, 470, 160, 220, 90, "encoder", { stroke: K.color.cobalt });
    arrow(enc, K, 700, 770, 205, K.color.cobalt);
    box(enc, K, 780, 170, 420, 70, "1500 vectors × 768", { mono: true, stroke: K.color.cobalt });
    const toks = ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"];
    const special = toks.map((s, i) => K.tile(g, 80 + [0, 290, 400, 590][i], 330, [280, 100, 180, 230][i], 50, s, { size: 17, fill: K.color.cobaltSoft }));
    const words = [" After", " SFT", ",", " Gemma", " writes"].map((s, i) => K.tile(g, 640 + [0, 105, 185, 230, 340][i], 440, [95, 70, 35, 100, 105][i], 50, s, { size: 17 }));
    const look = K.el(g, "g", {});
    K.el(look, "path", { d: "M1100 440 L1100 245", stroke: K.color.moss, "stroke-width": 3, fill: "none", "stroke-dasharray": "6 6" });
    K.text(look, 1112, 350, "cross-attention", { "font-size": 18, fill: K.color.moss, "font-weight": 600 });
    const end = K.text(g, 80, 570, "Special tokens first, then the words, one at a time.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(enc, P(K, t, d, 0.05), 6);
      special.forEach((s, i) => K.show(s, P(K, t, d, 0.35 + i * 0.06), 6));
      words.forEach((s, i) => K.show(s, P(K, t, d, 0.62 + i * 0.04), 6));
      K.show(look, P(K, t, d, 0.82));
      K.show(end, P(K, t, d, 0.86), 8);
    };
  };

  // ---------------------------------------------------------------- s06
  S.misheard = (g, K) => {
    const h = heading(g, K, "Before training: what the words sound like");
    const pairs = [["valid JSON", "valid Jason"], ["the KV cache", "the KV Cush"], ["for SmolVLM", "for small VLM"], ["Serve the GGUF", "Serve the GTF"], ["with llama.cpp", "with Lama.cpp"]];
    const rows = pairs.map(([said, wrote], i) => {
      const r = K.el(g, "g", {});
      mono(r, K, 80, 190 + i * 66, [["said  ", K.color.muted], [said, K.color.ink, true]], 24);
      mono(r, K, 560, 190 + i * 66, [["wrote  ", K.color.muted], [wrote, K.color.rose, true]], 24);
      return r;
    });
    const end = K.text(g, 80, 560, "The sound came through. The decoder picks the spelling it has seen most.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.08 + i * 0.1), 6));
      K.show(end, P(K, t, d, 0.7), 8);
    };
  };

  // ---------------------------------------------------------------- s07
  S.wer = (g, K) => {
    const h = heading(g, K, "Word error rate");
    const ex = K.el(g, "g", {});
    const said = ["valid", "json", "every", "time"];
    const wrote = ["valid", "jason", "every", "time"];
    said.forEach((w, i) => K.tile(ex, 80 + i * 150, 160, 135, 50, w, { size: 20 }));
    wrote.forEach((w, i) => K.tile(ex, 80 + i * 150, 230, 135, 50, w, { size: 20, fill: w === "jason" ? K.color.rose : undefined, ink: w === "jason" ? K.color.paper : undefined }));
    K.text(ex, 700, 200, "1 substitution, 0 deleted, 0 inserted", { "font-size": 20, "font-family": K.color.mono });
    K.text(ex, 700, 250, "1 wrong of 4 words said", { "font-size": 20, "font-family": K.color.mono });
    const norm = K.el(g, "g", {});
    mono(norm, K, 80, 350, [["normalize first:  ", K.color.muted], ["Q4_K_M", K.color.ink, true], [" = ", K.color.muted], ["Q4-KM", K.color.ink, true], [" = ", K.color.muted], ["q4km", K.color.moss, true]], 22);
    const base = K.el(g, "g", {});
    K.text(base, 80, 440, "base model, 100 test clips", { "font-size": 20, fill: K.color.muted });
    bar(base, K, 80, 460, 900, REF.base.wer, K.color.rose, `${pc1(REF.base.wer)} of words wrong`, { h: 36 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(ex, P(K, t, d, 0.06), 6);
      K.show(norm, P(K, t, d, 0.5), 6);
      K.show(base, P(K, t, d, 0.75), 6);
    };
  };

  // ---------------------------------------------------------------- s08
  S.what_to_train = (g, K) => {
    const h = heading(g, K, "What to train");
    const enc = K.el(g, "g", {});
    box(enc, K, 80, 170, 380, 130, "encoder: 88 million", { stroke: K.color.muted, ink: K.color.muted });
    K.text(enc, 270, 340, "frozen: it hears well", { "font-size": 20, "text-anchor": "middle", fill: K.color.muted });
    const dec = K.el(g, "g", {});
    box(dec, K, 520, 170, 680, 130, "decoder: 154 million (64%)", { stroke: K.color.moss, fill: K.color.cobaltSoft });
    K.text(dec, 860, 340, "trained: a full fine-tune of this half", { "font-size": 20, "text-anchor": "middle", fill: K.color.moss, "font-weight": 600 });
    const lab = K.el(g, "g", {});
    mono(lab, K, 80, 440, [["tokens: ", K.color.muted], ["<sot> ", K.color.rose, true], ["<en> <transcribe> <notimestamps> After SFT … <eot>", K.color.ink]], 19);
    mono(lab, K, 80, 490, [["labels: ", K.color.muted], ["      ", K.color.ink], ["<en> <transcribe> <notimestamps> After SFT … <eot> -100 -100", K.color.ink]], 19);
    K.text(lab, 80, 550, "The model puts <sot> back in front when it shifts the labels.", { "font-size": 21, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(enc, P(K, t, d, 0.05), 6);
      K.show(dec, P(K, t, d, 0.2), 6);
      K.show(lab, P(K, t, d, 0.55), 6);
    };
  };

  // ---------------------------------------------------------------- s09
  S.results = (g, K) => {
    const h = heading(g, K, `150 steps of 8 clips, ${REF.tuned.seconds} seconds`);
    const ex = K.el(g, "g", {});
    K.text(ex, 80, 180, "word error rate, 100 test clips (lower is better)", { "font-size": 20, fill: K.color.muted });
    bar(ex, K, 80, 200, 900, REF.base.wer, K.color.rose, `base ${pc1(REF.base.wer)}`, { h: 34 });
    bar(ex, K, 80, 250, 900, REF.tuned.wer, K.color.moss, `tuned ${pc1(REF.tuned.wer)} (${pc1(REF.tuned.low)} to ${pc1(REF.tuned.high)})`, { h: 34 });
    const terms = REF.terms.map(([w, b, r, n], i) => {
      const x = 80 + (i % 3) * 380, y = 360 + Math.floor(i / 3) * 50;
      return mono(g, K, x, y, [[`${w}: `, K.color.ink, true], [`${b}/${n} → ${r}/${n}`, r === n ? K.color.moss : K.color.amber, true]], 21);
    });
    const worse = K.el(g, "g", {});
    mono(worse, K, 80, 500, [["worse: ", K.color.muted], ["MLX was faster than PEFT", K.color.ink], [" → ", K.color.muted], ["MLX was fast as it pepped", K.color.rose, true]], 20);
    K.text(worse, 80, 560, "Look at what got worse, not just the average.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      K.show(ex, P(K, t, d, 0.04), 8);
      terms.forEach((f, i) => K.show(f, P(K, t, d, 0.3 + i * 0.05), 4));
      K.show(worse, P(K, t, d, 0.68), 8);
    };
  };

  // ---------------------------------------------------------------- s10
  S.stretch = (g, K) => {
    const h = heading(g, K, "Two stretch runs, on the same clips");
    const rows = [["default", "decoder, 150 steps", REF.tuned.wer, null, `${REF.tuned.seconds} s, ${REF.tuned.gb} GB`, K.color.cobalt],
      ["300 steps", "twice the training", REF.steps300.wer, REF.steps300.diff, `${REF.steps300.seconds} s, ${REF.steps300.gb} GB`, K.color.muted],
      ["--lora", "2.4 million numbers, not 154", REF.lora.wer, REF.lora.diff, `${REF.lora.seconds} s, ${REF.lora.gb} GB`, K.color.moss]].map(([a, b, v, dd, cost, c], i) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, 200 + i * 110, a, { "font-size": 22, "font-weight": 700, "font-family": K.color.mono, fill: c });
      K.text(r, 300, 200 + i * 110, b, { "font-size": 19, fill: K.color.muted });
      bar(r, K, 80, 214 + i * 110, 440, (v * 2500) / 440, c, pc1(v), { h: 30 });  // 10% = 250 px
      K.text(r, 560, 238 + i * 110, cost, { "font-size": 19, "font-family": K.color.mono, fill: K.color.muted });
      if (dd) K.text(r, 820, 238 + i * 110, `${dd}: noise`, { "font-size": 19, "font-family": K.color.mono, fill: K.color.muted });
      return r;
    });
    const end = K.text(g, 80, 560, "More steps: nothing. LoRA: as good, with less memory.", { "font-size": 22, "font-weight": 700 });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      rows.forEach((r, i) => K.show(r, P(K, t, d, 0.05 + i * 0.15), 6));
      K.show(end, P(K, t, d, 0.7), 8);
    };
  };

  // ---------------------------------------------------------------- s11
  S.your_turn = (g, K) => {
    const h = heading(g, K, "Your turn");
    const steps = ["exercises.py: frames, padding, normalize, word errors, labels, what to train",
      "answers.toml: six questions", "train.py: clips once (about 5 minutes), then about 4 minutes", "make check M=18",
      "transcribe.py my_note.m4a: your own voice"].map((s, i) => {
      const r = K.el(g, "g", {});
      K.text(r, 80, 190 + i * 66, `${i + 1}.  ${s}`, { "font-size": 22, ...(i ? { "font-family": K.color.mono } : {}) });
      return r;
    });
    const end = K.text(g, 80, 560, "The same recipe: medicine names, product names, a team's own words.", { "font-size": 21, fill: K.color.muted });
    return (t, d) => {
      K.show(h, P(K, t, d, 0));
      steps.forEach((r, i) => K.show(r, P(K, t, d, 0.08 + i * 0.1), 6));
      K.show(end, P(K, t, d, 0.72), 8);
    };
  };
})();
