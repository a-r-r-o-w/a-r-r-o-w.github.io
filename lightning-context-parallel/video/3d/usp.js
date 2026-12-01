/* USP as Transformer Engine runs it (cp_comm_type "a2a+p2p", NVTE_BATCH_MHA_P2P_COMM=1), in the layout of tensor.js:
 * Ulysses inside the pairs (0, 1) and (2, 3), a two-step ring across the pairs (0, 2) and (1, 3). An all-to-all in each
 * pair gives GPU 2p+i heads 4i..4i+3 of the pair's tokens; the ring then sends each GPU's K/V to the GPU with the same
 * heads in the other pair while attention runs on its own K/V; a second attention on the received K/V and a merge
 * follow; an all-to-all in each pair returns O. Times are one call on GPU 0, the call with the median span
 * (measure/te_usp_4gpu_kernels.json, measure/call.py). */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, C_ACC = '#b45309', W = P.W, X = P.X, Z = P.Z, zloc = P.zloc, gpuOf = P.gpuOf, hop = P.hop;

  // A2A_IN[k] sends tensor k (Q, K, V) inside the pair; COPY are the layout copies around the all-to-alls and the merge.
  var COPY = [[0.0000, 0.1075], [0.1107, 0.2172], [0.2197, 0.3558], [0.3700, 0.4105], [0.5511, 0.5796], [0.7317, 0.7586],
    [0.7614, 0.8143], [4.6331, 4.6497], [4.6512, 4.7274], [4.8572, 4.8636], [4.9699, 4.9983], [5.1492, 5.2525]];
  var A2A_IN = [[0.2159, 0.3660], [0.3700, 0.5496], [0.5785, 0.7293]], A2A_OUT = [5.0030, 5.1459];
  var SEND = [0.8186, 1.4517], ATTN = [[0.8201, 2.8862], [2.6680, 4.8540]], MERGE = [[4.8657, 4.8686], [4.8698, 4.9345], [4.9380, 4.9652]];
  var TOTAL = 5.2525;
  var R0 = 6.0, SC = 2.4;
  function at(ms) { return R0 + ms * SC; }
  var PAIRS = [2.4, at(A2A_IN[2][1]) + 0.4], RING = [at(A2A_IN[2][1]) + 0.6, at(SEND[1]) + 0.8];
  var DIMALL = [at(TOTAL) + 0.8, at(TOTAL) + 1.4], END = at(TOTAL) + 7.0;

  function pair(j) { return Math.floor(j / (T / 2)); }
  function half(h) { return h < H / 2 ? 0 : 1; }
  // The GPU that holds token j, head h after the first all-to-all.
  function uly(j, h) { return 2 * pair(j) + half(h); }

  function seg(g, t) {
    var a = at(g[1]), b = at(g[2]);
    return { start: g[1], dur: g[2] - g[1], kind: g[0], fill: V.seg(t, a, b), on: t >= a && t < b };
  }
  function compRow(t) {
    var segs = COPY.map(function (w) { return ['copy', w[0], w[1]]; }).concat(ATTN.map(function (w) { return ['fa4', w[0], w[1]]; }),
      MERGE.map(function (w) { return ['merge', w[0], w[1]]; }));
    return { label: 'compute', segs: segs.map(function (g) { var r = seg(g, t); r.tick = g[0] === 'fa4'; return r; }) };
  }
  function commRow(t) {
    var segs = A2A_IN.concat([A2A_OUT]).map(function (w) { return ['a2a', w[0], w[1]]; }).concat([['p2p', SEND[0], SEND[1]]]);
    return { label: 'communication', segs: segs.map(function (g) { return seg(g, t); }) };
  }

  function scene(t) {
    var boxes = [], labels = [], links = [], frames = [], lines = [], y0 = B + DH / 2, lay = DH + 0.12;
    var dimAll = 0.6 * V.ease(V.seg(t, DIMALL[0], DIMALL[1]));
    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), grow = V.ease(V.seg(t, 0.2 + 0.05 * j, 0.8 + 0.05 * j));
      for (var h = 0; h < H; h++) {
        var fz = function (g, k) { return Z(g) + zloc(k, h, 0); };
        var u = uly(j, h), mate = (u + 2) % N;
        for (var k = 0; k < 3; k++) {
          var w = A2A_IN[k], d0 = at(w[0]) + V.hash(j * 8 + h + 31 * k) * 0.3 * (at(w[1]) - at(w[0])), fk = o === u ? 0 : V.seg(t, d0, at(w[1]));
          var p = fk <= 0 ? [x, y0, fz(o, k)] : fk < 1 ? hop([x, y0, fz(o, k)], [x, y0, fz(u, k)], B + DH + 1.0 + 0.35 * Math.abs(u - o), fk) : [x, y0, fz(u, k)];
          var own = k > 0 ? 0.6 * V.seg(t, at(ATTN[0][1]) - 0.3, at(ATTN[0][1])) : 0;
          boxes.push({ p: p, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: Math.max(own, dimAll), fill: Math.max(grow, 0.001),
            moving: fk > 0 && fk < 1 ? Math.sin(Math.PI * fk) : 0 });
          // The ring: a copy of this K/V goes to the GPU with the same heads in the other pair, used by attention step 1.
          if (k > 0) {
            var r0 = at(SEND[0]) + V.hash(j * 8 + h + 53 * k) * 0.3 * (at(SEND[1]) - at(SEND[0])), fr = V.seg(t, r0, at(SEND[1]));
            if (fr > 0) {
              var pr = fr < 1 ? hop([x, y0, fz(u, k)], [x, y0, fz(mate, k)], B + DH + 1.2 + 0.35 * 2, fr) : [x, y0, fz(mate, k)];
              var used = 0.6 * V.seg(t, at(ATTN[1][1]) - 0.3, at(ATTN[1][1]));
              boxes.push({ p: pr, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: Math.max(used, dimAll), fill: 1, moving: fr < 1 ? Math.sin(Math.PI * fr) : 0 });
            }
          }
        }
        // O: step 0 on GPU u, step 1 one layer above it until the merge; then the all-to-all brings it back to GPU o.
        var mk = V.ease(V.seg(t, at(MERGE[0][0]), at(MERGE[2][1]) + 0.3));
        var b0 = at(A2A_OUT[0]) + V.hash(j * 8 + h + 77) * 0.3 * (at(A2A_OUT[1]) - at(A2A_OUT[0])), fb = o === u ? 0 : V.seg(t, b0, at(A2A_OUT[1]));
        for (var s = 0; s < 2; s++) {
          var gA = V.seg(t, at(ATTN[s][0]), at(ATTN[s][1]));
          if (gA <= 0 || (s === 1 && mk >= 1)) continue;
          var oy = OB + DH / 2 + (s ? V.lerp(1, 0, mk) * lay : 0), po = [x, oy, fz(u, 0)];
          if (s === 0 && fb > 0) po = fb < 1 ? hop(po, [x, oy, fz(o, 0)], OB + DH + 1.0 + 0.35 * Math.abs(u - o), fb) : [x, oy, fz(o, 0)];
          boxes.push({ p: po, s: CELL, color: TC[3], kind: s, alpha: 1, fill: Math.max(gA * (s ? 1 - mk : 1), 0.002),
            moving: s === 0 && fb > 0 && fb < 1 ? Math.sin(Math.PI * fb) : 0 });
        }
      }
    }

    // Brackets under the pairs, then arrows for the ring across them.
    var xl = X(0) - 4.2;
    var pa = V.ease(V.seg(t, PAIRS[0], PAIRS[0] + 0.5)) * (1 - V.seg(t, PAIRS[1], PAIRS[1] + 0.4));
    for (var q = 0; q < 2; q++) {
      lines.push({ a: [xl - 1.6, B, Z(2 * q) + 1.4], b: [xl - 1.6, B, Z(2 * q + 1) - 1.4], alpha: pa, color: C_ACC, width: 3, tick: true });
      labels.push({ p: [xl - 3.4, B, (Z(2 * q) + Z(2 * q + 1)) / 2], text: 'Ulysses pair', alpha: pa * (1 - V.seg(t, R0 - 1.2, R0 - 0.7)), align: 'center', size: 26, color: C_ACC, bold: true });
    }
    var ra = V.ease(V.seg(t, RING[0], RING[0] + 0.5)) * (1 - V.seg(t, RING[1], RING[1] + 0.4));
    for (var r = 0; r < 2; r++) {
      links.push({ a: [xl - 2.2, B, Z(r) - 0.6], b: [xl - 2.2, B, Z(r + 2) + 0.6], alpha: ra, lift: 16 + 18 * r, solid: true, arrow: true });
      links.push({ a: [xl - 2.2, B, Z(r + 2) + 0.6], b: [xl - 2.2, B, Z(r) - 0.6], alpha: ra, lift: -16 - 18 * r, solid: true, arrow: true });
    }

    var phase = [];
    function on(ws, chip) { if (ws.some(function (w) { return t >= at(w[0]) && t < at(w[1] + 0.03); })) phase.push(chip); }
    on(ATTN, 'attention'); on(A2A_IN.concat([A2A_OUT]), 'all-to-all'); on([SEND], 'send/recv'); on(MERGE, 'merge'); on(COPY, 'copy');
    var plates = [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1,
      lp: [xl, B, Z(c)], chips: phase });
    var key = [['Q', 'queries', TC[0]], ['K', 'keys', TC[1]], ['V', 'values', TC[2]], ['O', 'output', TC[3]], ['O', 'partial output', TC[3], 1]];
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines, key: { alpha: V.ease(V.seg(t, 1.0, 1.6)), items: key },
      timeline: { alpha: V.ease(V.seg(t, R0 - 0.6, R0)), ms: TOTAL, rows: [compRow(t), commRow(t)] } };
  }

  var WIDE = [[30, 44, 0], [-2.0, -1, 0]];
  var PAIR = [[23, 30, (Z(0) + Z(1)) / 2], [-1.4, -0.8, (Z(0) + Z(1)) / 2]];
  var CAM = [
    [0, WIDE[0], WIDE[1]],
    [R0 - 0.5, WIDE[0], WIDE[1]],
    [R0 + 0.6, PAIR[0], PAIR[1]],
    [at(A2A_IN[2][1]) + 0.2, PAIR[0], PAIR[1]],
    [at(A2A_IN[2][1]) + 1.2, WIDE[0], WIDE[1]],
    [END, WIDE[0], WIDE[1]]
  ];
  var BEATS = [[0, R0], [R0, at(A2A_IN[2][1])], [at(A2A_IN[2][1]), at(ATTN[0][1])], [at(ATTN[0][1]), at(MERGE[2][1]) + 0.3],
    [at(MERGE[2][1]) + 0.3, at(TOTAL) + 0.6], [at(TOTAL) + 0.6, END]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'usp', label: 'USP', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
