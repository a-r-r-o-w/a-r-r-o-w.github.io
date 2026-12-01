/* FCP (fcp/kernel.py) from inside the kernel. Each GPU runs 16 thread blocks here: 2 heads x 4 query chunks x 2
 * tiles. A block is a tower of 4 attention slabs, one per K/V chunk in the order it reads them (its own chunk first,
 * then wrapping), under its spare warp. The spare warps take copy jobs in queue order (head, then step, then Q, K, V;
 * step 0 is local, step s goes to GPU g - s) and store them straight into the peer: Q onto the blocks of that query
 * chunk, K and V into the head's rack. A block starts when its Q and the K/V chunk it needs have landed and pauses
 * while the next chunk is missing. A finished block stores O into the tray of the GPU that owns its tokens.
 * Event order follows the kernel; durations are schematic. The last beat draws the measured timelines as bricks. */
(function () {
  'use strict';
  var V = window.FCPV, P = window.FCPT;
  var N = P.N, HL = P.HL, TQ = P.TQ;

  var SINK = [3.0, 3.8], RISE = [3.4, 4.4], U0 = 5.6, GAP = 0.42, FLIGHT = 0.9, LOCAL = 0.45, CHUNK = 0.9, OUT = 1.0;
  var RACK = [2.35, -1.9], TOW = [1.05, -0.75], TRAY = -2.5, SLAB = 0.22, BASE = 0.05, TW = 3.0, TD = 1.3;
  var TOP = BASE + 4 * SLAB + 0.12;

  function send(g, s, a, k) { return U0 + (a * N * 3 + s * 3 + k) * GAP; }
  function flight(s) { return s === 0 ? LOCAL : FLIGHT; }
  function arrive(p, a, g, k) { var s = (g - p + N) % N; return send(g, s, a, k) + flight(s); }
  var towers = [], U_DONE = 0;
  for (var p = 0; p < N; p++) for (var a = 0; a < HL; a++) for (var i = 0; i < N; i++) {
    var end = arrive(p, a, i, 0), steps = [];
    for (var n = 0; n < N; n++) {
      var c = (i + n) % N, st = Math.max(end, arrive(p, a, c, 2));
      end = st + CHUNK; steps.push({ c: c, start: st, end: end });
    }
    var back = end + (i === p ? LOCAL : OUT);
    towers.push({ p: p, a: a, i: i, h: p * HL + a, steps: steps, done: end, back: back });
    U_DONE = Math.max(U_DONE, back);
  }
  var PULL = [U_DONE + 0.6, U_DONE + 2.0], BRICKS = PULL[1] + 0.4, MERGE = [BRICKS + 2.6, BRICKS + 5.2], END = MERGE[1] + 3.2;

  function tx(i) { return P.QX(i); }
  function tz(p, a) { return P.Z(p) + TOW[a]; }
  // Copy jobs of one GPU go to its 8 spare warps in turn.
  function warpOf(g, item) { var w = item % 8; return { i: w % N, a: Math.floor(w / N) }; }

  var DS_SEG = [[0.0000, 0.1087], [0.1110, 0.1644], [0.2783, 0.1086], [0.3895, 0.1539], [0.5466, 0.1084],
    [0.6581, 0.1616], [0.8305, 3.6438], [4.4786, 0.1866], [4.6703, 0.1045]];
  var DS_KIND = ['copy', 'a2a', 'copy', 'a2a', 'copy', 'a2a', 'fa4', 'a2a', 'copy'];
  var FCP_MS = 4.0003, MS = 4.0, X0 = -9.5;
  var KIND_COLOR = { copy: '#4a566b', a2a: '#b45309', fa4: '#0f1b33' };

  function mix(a, b, k) {
    var x = parseInt(a.slice(1), 16), y = parseInt(b.slice(1), 16), out = 0;
    for (var sh = 16; sh >= 0; sh -= 8) out = out * 256 + Math.round(V.lerp((x >> sh) & 255, (y >> sh) & 255, k));
    return '#' + (out + 0x1000000).toString(16).slice(1);
  }
  function bricks(t, boxes, labels, lines) {
    var ba = V.ease(V.seg(t, BRICKS, BRICKS + 0.8)), m = V.ease(V.seg(t, MERGE[0], MERGE[1]));
    if (ba <= 0) return;
    var ZU = -2.3, ZF = 2.3, HB = 0.9, D = 1.8;
    DS_SEG.forEach(function (sg, k) {
      var x = X0 + (sg[0] + sg[1] / 2) * MS, w = Math.max(sg[1] * MS - 0.06, 0.1);
      boxes.push({ p: [x, HB / 2 - 0.4 * (1 - ba), ZU], s: [w / 0.88, HB / 0.88, D / 0.88], color: KIND_COLOR[DS_KIND[k]], kind: 0, alpha: ba });
    });
    // FCP lane: starts as a copy of the Ulysses lane; the moves settle on top of attention, which stretches.
    var comm = [], comm_ms = 0;
    DS_SEG.forEach(function (sg, k) { if (k !== 6) { comm.push(k); comm_ms += sg[1]; } });
    var att0 = X0 + DS_SEG[6][0] * MS, att1 = X0 + (DS_SEG[6][0] + DS_SEG[6][1]) * MS;
    var f0 = X0, f1 = X0 + FCP_MS * MS, a0 = V.lerp(att0, f0, m), a1 = V.lerp(att1, f1, m);
    boxes.push({ p: [(a0 + a1) / 2, HB / 2 - 0.4 * (1 - ba), ZF], s: [(a1 - a0 - 0.06) / 0.88, HB / 0.88, D / 0.88], color: KIND_COLOR.fa4, kind: 0, alpha: ba });
    var acc = 0;
    comm.forEach(function (k) {
      var sg = DS_SEG[k], w0 = sg[1] * MS - 0.06, x0 = X0 + (sg[0] + sg[1] / 2) * MS;
      var share = sg[1] / comm_ms, w1 = (f1 - f0) * share + 0.01, x1 = f0 + (f1 - f0) * (acc + share / 2);
      acc += share;
      var lift = V.ease(V.seg(m, 0, 0.45)), slide = V.ease(V.seg(m, 0.3, 1));
      var h = V.lerp(HB, 0.14, slide), y = V.lerp(HB / 2, HB + 0.07 + 0.01, slide) + 1.2 * lift * (1 - slide);
      boxes.push({ p: [V.lerp(x0, x1, slide), y - 0.4 * (1 - ba), ZF + (D / 2 - 0.2) * slide], s: [V.lerp(w0, w1, slide) / 0.88, h / 0.88, V.lerp(D, 0.4, slide) / 0.88], color: mix(KIND_COLOR[DS_KIND[k]], '#b45309', slide), kind: 0, alpha: ba });
    });
    labels.push({ p: [X0 - 0.6, 0.2, ZU], text: 'DeepSpeed-Ulysses', alpha: ba, align: 'right', size: 28, color: 'ink' });
    labels.push({ p: [X0 - 0.6, 0.2, ZF], text: 'FCP', alpha: ba, align: 'right', size: 28, color: 'ink' });
    labels.push({ p: [(att0 + att1) / 2, HB + 0.1, ZU - D / 2 - 0.2], text: 'attention', alpha: ba, align: 'center', size: 24 });
    labels.push({ p: [X0 + 0.4 * MS, HB + 0.1, ZU - D / 2 - 0.2], text: 'copies and all-to-alls', alpha: ba * (1 - m), align: 'center', size: 24 });
    labels.push({ p: [(f0 + f1) / 2, -0.3, ZF + D / 2 + 0.9], text: 'attention, with the data movement inside it', alpha: V.ease(V.seg(t, MERGE[1] - 0.6, MERGE[1])), align: 'center', size: 24 });
    var ga = V.ease(V.seg(t, MERGE[1], MERGE[1] + 0.8)), xu = X0 + 4.7749 * MS;
    lines.push({ a: [f1, 0.02, ZF + D / 2 + 0.3], b: [xu, 0.02, ZF + D / 2 + 0.3], alpha: ga, tick: true });
    labels.push({ p: [(f1 + xu) / 2, 0.02, ZF + D / 2 + 1.5], text: "time saved", alpha: ga, align: 'center', size: 24, color: 'ink' });
    labels.push({ p: [0, 0, ZF + D / 2 + 3.0], text: 'time \u2192  (measured on GPU 0)', alpha: ba, align: 'center', size: 22 });
  }

  function scene(t) {
    var boxes = [], labels = [], lines = [], frames = [];
    var sink = V.seg(t, SINK[0], SINK[1]), rise = V.ease(V.seg(t, RISE[0], RISE[1]));
    var pull = V.ease(V.seg(t, PULL[0], PULL[1])), keep = 1 - pull;
    var sending = [0, 0, 0, 0], computing = [0, 0, 0, 0];

    // The token split from the last chapter, sinking into the boards.
    if (sink < 1) for (var j = 0; j < P.T; j++) for (var h = 0; h < P.H; h++) for (var k = 0; k < 3; k++) {
      var g = P.gpuOf(j);
      boxes.push({ p: [P.X(j), P.LY[k], P.RZ(g, h)], s: P.CELL, color: P.color(h), kind: k, alpha: 1, fill: 1 - V.ease(sink) });
    }
    var ta = V.ease(V.seg(t, 0.6, 1.4)) * (1 - V.ease(V.seg(t, 2.6, 3.2)));
    for (var q = 0; q < N; q++) {
      var zc = (P.RZ(q, 2 * q) + P.RZ(q, 2 * q + 1)) / 2;
      frames.push({ c: [0, -0.5, zc], s: [P.W - 0.6, 0.03, 2 * P.RD + 0.16], alpha: ta, fill: 0.5, board: true, color: P.color(2 * q) });
      labels.push({ p: [P.X(15) + 0.8, 0.3, zc], text: 'heads ' + 2 * q + ' and ' + (2 * q + 1), alpha: ta, align: 'left', size: 26 });
    }

    if (rise > 0 && keep > 0) {
      // Racks, trays and thread blocks.
      for (p = 0; p < N; p++) {
        for (a = 0; a < HL; a++) for (c = 0; c < N; c++) {
          boxes.push({ p: [P.QX(c), -0.5, P.Z(p) + RACK[a]], s: [3.7 / 0.88, 0.04 / 0.88, 0.42 / 0.88], color: '#d9e0ea', kind: 0, alpha: rise, fill: keep });
        }
        frames.push({ c: [0, -0.49, P.Z(p) + TRAY], s: [P.W - 1.2, 0.02, 0.44], alpha: rise * keep, board: true, color: '#e2e7ef' });
      }
      towers.forEach(function (w) {
        var x = tx(w.i), z = tz(w.p, w.a), col = P.color(w.h);
        for (var n = 0; n < N; n++) {
          var st = w.steps[n], y = BASE + n * SLAB + SLAB / 2 - 0.5, f = V.seg(t, st.start, st.end);
          if (t >= st.start && t < st.end) computing[w.p] = 1;
          boxes.push({ p: [x, BASE + (n * SLAB + SLAB / 2) * rise - 0.5, z], s: [TW / 0.88, (SLAB - 0.04) * rise / 0.88, TD / 0.88], color: '#e6ebf2', kind: 0, alpha: 1, fill: keep });
          if (f > 0) boxes.push({ p: [x, y, z], s: [(TW + 0.02) / 0.88, (SLAB - 0.03) / 0.88, (TD + 0.02) / 0.88], color: col, kind: 0, fill: f * keep, alpha: Math.min(1, f * 5), moving: Math.sin(Math.PI * f) });
        }
        boxes.push({ p: [x - TW / 2 + 0.45, BASE + (4 * SLAB + 0.05) * rise - 0.5, z], s: [0.7 / 0.88, 0.1 * rise / 0.88, 0.7 / 0.88], color: '#c26a1c', kind: 0, alpha: 1, fill: keep });
      });
    }

    // Copy jobs: Q onto the blocks of that query chunk, K and V into the rack of that head.
    for (g = 0; g < N; g++) for (var s = 0; s < N; s++) for (a = 0; a < HL; a++) for (k = 0; k < 3; k++) {
      p = (g - s + N) % N; h = p * HL + a;
      var t0 = send(g, s, a, k), fk = V.seg(t, t0, t0 + flight(s));
      if (fk <= 0 || keep <= 0) continue;
      if (fk < 1) sending[g] = 1;
      var w = warpOf(g, a * N * 3 + s * 3 + k), from = [tx(w.i) - TW / 2 + 0.45, TOP + 0.2 - 0.5, tz(g, w.a)];
      var to = k === 0 ? [P.QX(g), TOP + 0.2 - 0.5, tz(p, a)] : [P.QX(g) + (k === 1 ? -0.9 : 0.9), -0.3, P.Z(p) + RACK[a]];
      var pos = P.hop(from, to, TOP + 1.2 + 0.45 * Math.abs(p - g), fk);
      var size = k === 0 ? [2.6, 0.24, 0.8] : [1.6, 0.24, 0.42];
      var gone = k === 0 ? V.seg(t, t0 + flight(s), t0 + flight(s) + 0.35) : 0;
      if (gone >= 1) continue;
      boxes.push({ p: pos, s: [size[0] * (1 - gone) / 0.88, size[1] / 0.88, size[2] / 0.88], color: P.color(h), kind: k, alpha: Math.min(1, fk * 6), fill: keep, moving: Math.sin(Math.PI * fk) });
    }

    // Outputs: from the block to the tray of the GPU that owns its tokens.
    towers.forEach(function (w) {
      var ok = V.seg(t, w.done, w.back);
      if (ok <= 0 || keep <= 0) return;
      var from = [tx(w.i), TOP + 0.2 - 0.5, tz(w.p, w.a)], to = [(w.h - 3.5) * 2.2, -0.32, P.Z(w.i) + TRAY];
      var pos = w.i === w.p ? P.lerp3(from, to, V.ease(ok)) : P.hop(from, to, TOP + 1.0 + 0.45 * Math.abs(w.p - w.i), ok);
      boxes.push({ p: pos, s: [1.9 / 0.88, 0.28 / 0.88, 0.36 / 0.88], color: P.color(w.h), kind: 3, alpha: Math.min(1, ok * 6), fill: keep, moving: Math.sin(Math.PI * ok) });
    });

    // Labels on GPU 0.
    var l1 = V.ease(V.seg(t, 4.4, 5.0)) * (1 - V.ease(V.seg(t, 9.6, 10.2)));
    var lx = tx(0) - TW / 2 - 0.4, lz = tz(0, 0);
    labels.push({ p: [tx(0) - TW / 2 + 0.45, TOP + 0.45, lz], text: 'spare warp', alpha: l1, align: 'center', size: 26, color: 'ink' });
    labels.push({ p: [tx(0), -0.5, lz + TD / 2 + 0.45], text: 'attention warps', alpha: l1, align: 'center', size: 24 });
    labels.push({ p: [tx(1), TOP + 0.45, lz], text: 'thread blocks', alpha: l1, align: 'center', size: 26 });
    var l2 = V.ease(V.seg(t, 10.0, 10.6)) * keep;
    for (i = 0; i < N; i++) labels.push({ p: [P.QX(i), TOP + 1.0, (tz(0, 0) + tz(0, 1)) / 2], text: 'Q from GPU ' + i, alpha: l2 * (1 - V.ease(V.seg(t, 15.0, 15.6))), align: 'center', size: 22 });
    var l3 = V.ease(V.seg(t, 5.0, 5.6)) * keep;
    labels.push({ p: [P.X(15) + 0.8, -0.5, P.Z(0) + RACK[0]], text: 'K, V racks', alpha: l3, align: 'left', size: 22 });
    labels.push({ p: [P.X(15) + 0.8, -0.5, P.Z(0) + TRAY], text: 'outputs for GPU 0', alpha: V.ease(V.seg(t, 14.4, 15.0)) * keep, align: 'left', size: 22 });

    bricks(t, boxes, labels, lines);

    var chips = [];
    for (g = 0; g < N; g++) { var c2 = []; if (computing[g]) c2.push('attention'); if (sending[g]) c2.push('send'); chips.push(c2); }
    return { boxes: boxes, frames: frames, plates: P.boards(keep, chips), labels: labels, links: [], lines: lines,
      timeline: { alpha: V.ease(V.seg(t, 4.0, 4.6)) * keep, rows: [{ label: 'FCP', segs: [{ start: 0, dur: FCP_MS, kind: 'fcp', fill: V.seg(t, U0, U_DONE), on: t >= U0 && t < U_DONE }] }] } };
  }

  var CAM = [
    [0.0, [0, 46, 30], [0, -1, 0.8]],
    [3.0, [0, 46, 30], [0, -1, 0.8]],
    [4.6, [-3, 17, 27], [0, -0.6, 6.6]],
    [10.0, [-1, 19, 28], [0, -0.6, 6.0]],
    [14.6, [2, 34, 32], [0, -1, 2.6]],
    [PULL[0], [0, 40, 32], [0, -1, 1.2]],
    [BRICKS, [-2, 20, 30], [0, -0.6, 1.4]],
    [END, [2, 20, 30], [0, -0.6, 1.4]]
  ];
  var BEATS = [[0, 3.0], [3.0, 10.0], [10.0, 14.6], [14.6, PULL[0]], [PULL[0], END]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'fused-ulysses', label: 'Fused Ulysses', group: 'FCP',
    scene: scene, cam: CAM, beats: BEATS });
})();
