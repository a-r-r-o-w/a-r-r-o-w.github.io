/* 3D scene for the DeepSpeed-Ulysses chapter, shared by the isometric and the Three.js renderers.
 * World: x along tokens, y up along heads (head 0 on top), z toward the viewer through the layers (V back, K, Q, O front).
 * The tensor has 16 token blocks, 4 heads and 3 layers; one cube is one head of one token block of Q, K, V or O.
 * GPU g holds token blocks 4g .. 4g + 3. For Q, then K, then V: the layer rises off its slab, a copy kernel
 * separates it into one bar per head, and an all-to-all sends bar (g, h) to GPU h, row g.
 * FlashAttention-4 then runs on each GPU: all query tiles at once, each over K/V chunks 3, 2, 1, 0.
 * O goes back: an all-to-all sends row g of GPU h to GPU g, and a copy kernel puts it in token order.
 * scene(t) returns { boxes, plates, labels, caption, timeline } in world units. */
(function () {
  'use strict';

  var V = window.FCPV;
  var HEAD = ['#1d5fa8', '#5b50b8', '#a3338f', '#0f766e'];
  var N = 4, KIND = ['Q', 'K', 'V', 'O'];
  var GX = function (g) { return (g - 1.5) * 6.6; };
  var DURATION = 32;

  var STEPS = [
    { rise: [4.0, 5.0], copy: [5.5, 6.8], fly: [7.0, 10.0], stagger: 1.0, flight: 1.6 },
    { rise: [10.4, 10.9], copy: [10.9, 11.4], fly: [11.5, 12.8], stagger: 0.45, flight: 0.8 },
    { rise: [12.6, 13.1], copy: [13.1, 13.6], fly: [13.7, 15.0], stagger: 0.45, flight: 0.8 }
  ];
  var SPLIT = [1.5, 3.8];
  var STAGE_Y = 6.2, SPREAD = 1.55, DZ = 1.6;
  var LZ = function (k) { return (2 - k) * DZ; };

  // Attention: one K/V chunk per step, all query tiles together; O builds up in front of Q.
  var ATT = [17.0, 21.4], FA4_ORDER = [3, 2, 1, 0], ATT_STEP = (ATT[1] - ATT[0]) / N;
  var QKV_OUT = [21.8, 22.6];
  var O_BACK = { move: [22.6, 23.6], fly: [23.8, 26.6], stagger: 0.9, flight: 1.5, copy: [26.9, 28.0], land: [28.2, 29.0] };
  // Animation window of each measured kernel on GPU 0, in order: copy, all-to-all for Q, K, V; FA4; all-to-all, copy for O.
  var KW = [STEPS[0].copy, [STEPS[0].fly[0], STEPS[0].fly[0] + STEPS[0].stagger + STEPS[0].flight],
    STEPS[1].copy, [STEPS[1].fly[0], STEPS[1].fly[0] + STEPS[1].stagger + STEPS[1].flight],
    STEPS[2].copy, [STEPS[2].fly[0], STEPS[2].fly[0] + STEPS[2].stagger + STEPS[2].flight],
    ATT, [O_BACK.fly[0], O_BACK.fly[0] + O_BACK.stagger + O_BACK.flight], O_BACK.copy];
  var DS_SEG = [[0.0000, 0.1087], [0.1110, 0.1644], [0.2783, 0.1086], [0.3895, 0.1539], [0.5466, 0.1084],
    [0.6581, 0.1616], [0.8305, 3.6438], [4.4786, 0.1866], [4.6703, 0.1045]];
  var DS_KIND = ['copy', 'a2a', 'copy', 'a2a', 'copy', 'a2a', 'fa4', 'a2a', 'copy'];
  function dsRow(t) {
    return { label: 'DeepSpeed-Ulysses', segs: DS_SEG.map(function (sg, i) {
      return { start: sg[0], dur: sg[1], kind: DS_KIND[i], fill: t === null ? 1 : V.seg(t, KW[i][0], KW[i][1]), on: t !== null && t >= KW[i][0] && t < KW[i][1] };
    }) };
  }

  // During attention GPU 0 lays K, V and Q side by side to its left; O builds in its place. The other GPUs do the same work in place.
  function fanOut(t) { return V.ease(V.seg(t, ATT[0] - 1.0, ATT[0])); }
  function explode(t) { return fanOut(t) * (1 - V.ease(V.seg(t, QKV_OUT[1], QKV_OUT[1] + 0.8))); }
  var FLAT = [-5.5, -16.5, -11.0];

  function lerp3(a, b, k) { return [V.lerp(a[0], b[0], k), V.lerp(a[1], b[1], k), V.lerp(a[2], b[2], k)]; }
  function attChunk(t) {
    if (t < ATT[0] || t >= ATT[1]) return -1;
    return FA4_ORDER[Math.floor((t - ATT[0]) / ATT_STEP)];
  }
  // Rise to the flight lane, glide across, fall into the slot.
  function flight(a, b, top, k) {
    var x = V.lerp(a[0], b[0], V.ease(V.seg(k, 0.15, 0.85)));
    var y = k < 0.15 ? V.lerp(a[1], top, V.ease(k / 0.15)) : k > 0.85 ? V.lerp(top, b[1], V.ease((k - 0.85) / 0.15)) : top;
    return [x, y, V.lerp(a[2], b[2], V.ease(k))];
  }

  function input(g, h, j, k, t) {
    var T = 4 * g + j;
    var whole = [T - 7.5, 3 - h, LZ(k)];
    var home = [GX(g) + j - 1.5, 3 - h, LZ(k)];
    var split = V.ease(V.seg(t, SPLIT[0] + 0.12 * g, SPLIT[1] - 0.12 * (3 - g)));
    var p = lerp3(whole, home, split), moving = false, alpha = 1, dim = 0;
    var s = STEPS[k];

    var stage = [home[0], STAGE_Y + (3 - h), home[2]];
    var spread = [home[0], STAGE_Y + (3 - h) * SPREAD, home[2]];
    var dest = [GX(h) + j - 1.5, 3 - g, LZ(k)];

    var r = V.ease(V.seg(t, s.rise[0], s.rise[1]));
    if (r > 0) { p = lerp3(home, stage, r); moving = r < 1; }
    var c = V.ease(V.seg(t, s.copy[0], s.copy[1]));
    if (c > 0) { p = lerp3(stage, spread, c); moving = c < 1; }
    var f0 = s.fly[0] + V.hash(g * 4 + h + 17 * k) * s.stagger, fk = V.seg(t, f0, f0 + s.flight);
    if (fk > 0) { p = flight(spread, dest, STAGE_Y + 3 * SPREAD + 0.8 + 0.7 * (3 - h), fk); moving = fk < 1; }

    if (h === 0 && t >= STEPS[2].fly[1] + STEPS[2].flight) {
      var fo = fanOut(t);
      p = [p[0] + FLAT[k] * fo, p[1], V.lerp(p[2], LZ(1), fo)];
    }
    if (k > 0) dim = 0.6 * V.seg(t, ATT[0] - 0.6, ATT[0]) * (1 - V.seg(t, ATT[1], ATT[1] + 0.3));
    if (k > 0 && g === attChunk(t)) { moving = true; dim = 0; }
    alpha = 1 - V.seg(t, QKV_OUT[0], QKV_OUT[1]);
    return { p: p, color: HEAD[h], head: h, kind: k, moving: moving, alpha: alpha, dim: dim, scale: 1 };
  }

  // O cube: head h, token chunk g, block j. It is produced on GPU h, row g, and belongs to GPU g.
  function output(g, h, j, t) {
    var made = [GX(h) + j - 1.5, 3 - g, h === 0 ? LZ(1) : LZ(3)];
    var stage = [made[0], STAGE_Y + (3 - g), LZ(1)];
    var spread = [GX(g) + j - 1.5, STAGE_Y + (3 - h) * SPREAD, LZ(1)];
    var packed = [spread[0], STAGE_Y + (3 - h), LZ(1)];
    var home = [spread[0], 3 - h, LZ(1)];
    var p = made, moving = false;
    var alpha = t < ATT[0] ? 0 : 1, fill = V.seg(t, ATT[0], ATT[1]);

    var m = V.ease(V.seg(t, O_BACK.move[0], O_BACK.move[1]));
    if (m > 0) { p = lerp3(made, stage, m); moving = m < 1; }
    var f0 = O_BACK.fly[0] + V.hash(h * 4 + g + 71) * O_BACK.stagger, fk = V.seg(t, f0, f0 + O_BACK.flight);
    if (fk > 0) { p = flight(stage, spread, STAGE_Y + 3 * SPREAD + 0.8 + 0.7 * (3 - g), fk); moving = fk < 1; }
    var c = V.ease(V.seg(t, O_BACK.copy[0], O_BACK.copy[1]));
    if (c > 0) { p = lerp3(spread, packed, c); moving = c < 1; }
    var l = V.ease(V.seg(t, O_BACK.land[0], O_BACK.land[1]));
    if (l > 0) { p = lerp3(packed, home, l); moving = l < 1; }
    return { p: p, color: HEAD[h], head: h, kind: 3, moving: moving, alpha: alpha, dim: 0, fill: fill };
  }

  function phaseAt(t) {
    var phase = null;
    STEPS.forEach(function (s) {
      if (t >= s.copy[0] && t < s.copy[1]) phase = 'copy';
      if (t >= s.fly[0] && t < s.fly[1] + s.flight) phase = 'all-to-all';
    });
    if (t >= ATT[0] && t < ATT[1]) phase = 'FA4';
    if (t >= O_BACK.fly[0] && t < O_BACK.fly[0] + O_BACK.stagger + O_BACK.flight) phase = 'all-to-all';
    if (t >= O_BACK.copy[0] && t < O_BACK.copy[1]) phase = 'copy';
    return phase;
  }

  function scene(t) {
    var boxes = [], fadeIn = V.ease(V.seg(t, 0, 0.8));
    for (var g = 0; g < N; g++) for (var h = 0; h < N; h++) for (var j = 0; j < N; j++) {
      for (var k = 0; k < 3; k++) { var c = input(g, h, j, k, t); c.alpha *= fadeIn; boxes.push(c); }
      boxes.push(output(g, h, j, t));
    }
    var phase = phaseAt(t);
    var plateA = V.ease(V.seg(t, SPLIT[0] + 0.6, SPLIT[1]));
    var plates = [];
    var ex = explode(t);
    for (var p = 0; p < N; p++) {
      var grow = p === 0 ? 16.5 * ex : 0;
      plates.push({ x: GX(p) - grow / 2, w: 5.2 + grow, z0: -2.6, z1: 4.1, label: 'GPU ' + p, alpha: plateA, chips: phase ? [phase] : [] });
    }
    var frames = [];
    var fa = fanOut(t) * (1 - V.seg(t, QKV_OUT[1], QKV_OUT[1] + 0.5));
    if (fa > 0) frames.push({ c: [GX(0), 1.5, LZ(1)], s: [4.3, 4.3, 1.2], alpha: fa });

    var labels = [];
    var la = V.ease(V.seg(t, 0.4, 1.0)) * (1 - V.seg(t, SPLIT[0], SPLIT[0] + 0.4));
    if (la > 0) {
      labels.push({ p: [0, -1.1, LZ(0) + 0.6], text: 'tokens', alpha: la, align: 'center' });
      labels.push({ p: [-8.6, 1.5, LZ(0)], text: 'heads', alpha: la, align: 'right' });
      labels.push({ p: [-7.5, 4.1, LZ(0)], text: 'one cube: a token block \u00d7 one head \u00d7 D', alpha: la, align: 'left' });
      for (var n = 0; n < 3; n++) labels.push({ p: [8.4, 3.75, LZ(n)], text: KIND[n], alpha: la, align: 'left', mono: true });
    }
    STEPS.forEach(function (s, k) {
      var a = V.seg(t, s.rise[0], s.rise[0] + 0.3) * (1 - V.seg(t, s.fly[0], s.fly[0] + 0.3));
      if (a > 0) labels.push({ p: [GX(0) - 3.1, STAGE_Y + 2.2, LZ(k)], text: KIND[k], alpha: a, align: 'right', mono: true });
    });
    var al = V.seg(t, ATT[0] - 0.4, ATT[0]) * (1 - V.seg(t, QKV_OUT[0], QKV_OUT[1]));
    al *= fanOut(t);
    if (al > 0) for (var q = 0; q < 4; q++) labels.push({ p: [GX(0) + (q < 3 ? FLAT[q] : 0), 4.1, LZ(1)], text: KIND[q], alpha: al, align: 'center', mono: true });

    var timeline = { alpha: V.ease(V.seg(t, 3.6, 4.2)), rows: [dsRow(t)] };
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, timeline: timeline };
  }

  var CAM = [
    [0.0, [-7, 7, 24], [0, 1.6, 1.6]],
    [1.5, [-5, 6, 25], [0, 1.6, 1.6]],
    [4.0, [-4, 12, 52], [0, 6.2, 1.6]],
    [10.0, [5, 15, 52], [0, 7.2, 1.6]],
    [16.0, [0, 10, 44], [0, 3.2, 1.6]],
    [17.0, [-21, 9, 31], [-17.5, 2.4, 1.6]],
    [21.4, [-15, 9, 31], [-17.5, 2.4, 1.6]],
    [23.5, [0, 14, 54], [0, 7.0, 2.0]],
    [28.0, [-4, 14, 54], [0, 7.0, 2.0]],
    [29.6, [0, 10, 44], [0, 3.0, 2.0]],
    [32.0, [0, 10, 44], [0, 3.0, 2.0]]
  ];
  window.FCP3D = { scene: scene, duration: DURATION, HEAD: HEAD, dsRow: dsRow };
  // Scene windows of the narration beats in narration.json, in order.
  var BEATS = [[0.8, 1.5], [1.5, 3.9], [3.9, 10.3], [10.3, 16.0], [16.0, 21.4], [21.4, 29.1], [29.1, 32.0]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'deepspeed-ulysses', label: 'DeepSpeed-Ulysses', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
