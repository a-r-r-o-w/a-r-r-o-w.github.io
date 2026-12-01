/* Pass-Q ring attention (no mask), in the layout of tensor.js. Each GPU keeps its K/V. At step s it runs attention for
 * the Q block that started on GPU g-s against its own K/V, while one NCCL kernel sends that Q block on to GPU g+1. The
 * partial output of step s stays on the GPU that computed it, so after the last step an all-to-all sends every partial
 * output (and its log-sum-exp) to the GPU that owns those queries, and one kernel merges them. Times are one call on
 * GPU 0 from the middle of the distribution (measure/passq_ref.py, CUDA_DEVICE_MAX_CONNECTIONS=1,
 * measure/passq_ref_mc1_4gpu_kernels.json). */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, C_ACC = '#b45309', W = P.W, X = P.X, Z = P.Z, zloc = P.zloc, gpuOf = P.gpuOf, hop = P.hop;

  var ATTN = [[0.0006, 1.4007], [1.4056, 2.7802], [2.7844, 4.1697], [4.1719, 5.1159]];
  var SEND = [[0.0000, 0.6198], [1.4054, 1.9956], [2.7840, 3.3890]];
  // A2A[0] carries the partial outputs, A2A[1] their log-sum-exp; STACK packs the log-sum-exp for it.
  var A2A = [[5.1261, 5.6715], [5.6757, 5.7074]], STACK = [5.1184, 5.1221], MERGE = [5.7096, 5.7863];
  var TOTAL = 5.7863;
  var R0 = 6.0, SC = 2.4;
  function at(ms) { return R0 + ms * SC; }
  var GROW = [0.2, 1.6], RINGS = [2.6, 5.0];
  var DIMALL = [at(TOTAL) + 0.8, at(TOTAL) + 1.4], REF = at(TOTAL) + 1.0, END = at(TOTAL) + 7.0;

  function seg(g, t) {
    var a = at(g[1]), b = at(g[2]);
    return { start: g[1], dur: g[2] - g[1], kind: g[0], fill: V.seg(t, a, b), on: t >= a && t < b };
  }
  function compRow(t) {
    var segs = ATTN.map(function (w) { return ['fa4', w[0], w[1]]; }).concat([['copy', STACK[0], STACK[1]], ['merge', MERGE[0], MERGE[1]]]);
    return { label: 'compute', segs: segs.map(function (g) { var r = seg(g, t); r.tick = g[0] === 'fa4'; return r; }) };
  }
  function commRow(t) {
    var segs = SEND.map(function (w) { return ['p2p', w[0], w[1]]; }).concat(A2A.map(function (w) { return ['a2a', w[0], w[1]]; }));
    return { label: 'communication', segs: segs.map(function (g) { return seg(g, t); }) };
  }

  function scene(t) {
    var boxes = [], labels = [], links = [], frames = [], lines = [], y0 = B + DH / 2, lay = DH + 0.12;
    var dimAll = 0.6 * V.ease(V.seg(t, DIMALL[0], DIMALL[1]));
    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), grow = V.ease(V.seg(t, GROW[0] + 0.05 * j, GROW[0] + 0.05 * j + 0.6));
      for (var h = 0; h < H; h++) {
        var fz = function (g, k) { return Z(g) + zloc(k, h, 0); };
        // K/V never move and are used at every step.
        for (var k = 1; k < 3; k++)
          boxes.push({ p: [x, y0, fz(o, k)], s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dimAll, fill: Math.max(grow, 0.001) });
        var own = 0.6 * V.seg(t, at(ATTN[0][1]) - 0.3, at(ATTN[0][1]));
        boxes.push({ p: [x, y0, fz(o, 0)], s: CELL, color: TC[0], kind: 0, alpha: 1, dim: Math.max(own, dimAll), fill: Math.max(grow, 0.001) });
        // Copy s of the Q block lands on GPU o+s during the hop of step s-1, is used in step s and is dropped once passed on.
        for (var s = 1; s < N; s++) {
          var src = (o + s - 1) % N, dst = (o + s) % N, w = SEND[s - 1];
          var d0 = at(w[0]) + V.hash(j * 8 + h + 97 * s) * 0.25, fk = V.seg(t, d0, at(w[1]));
          if (fk <= 0) continue;
          var done = s < N - 1 ? Math.max(at(SEND[s][1]), at(ATTN[s][1])) : at(ATTN[s][1]);
          var gone = V.ease(V.seg(t, done, done + 0.4));
          if (gone >= 1) continue;
          var pos = fk < 1 ? hop([x, y0, fz(src, 0)], [x, y0, fz(dst, 0)], B + DH + 1.2 + 0.35 * Math.abs(dst - src), fk) : [x, y0, fz(dst, 0)];
          var used = 0.6 * V.seg(t, at(ATTN[s][1]) - 0.3, at(ATTN[s][1]));
          boxes.push({ p: pos, s: CELL, color: TC[0], kind: 0, alpha: 1, dim: Math.max(used, dimAll), moving: fk < 1 ? Math.sin(Math.PI * fk) : 0,
            fill: Math.max(1 - gone, 0.001) });
        }
        // The partial output of step s grows on GPU o+s, goes home to GPU o in the all-to-all and sits s layers above
        // the output of step 0 until the merge folds it in.
        for (var s2 = 0; s2 < N; s2++) {
          var gA = V.seg(t, at(ATTN[s2][0]), at(ATTN[s2][1]));
          var mk = s2 ? V.ease(V.seg(t, at(MERGE[0]), at(MERGE[1]) + 0.3)) : 0;
          if (gA <= 0 || mk >= 1) continue;
          var p0 = [x, OB + DH / 2, fz((o + s2) % N, 0)], p1 = [x, OB + DH / 2 + s2 * lay, fz(o, 0)], fh = 0, ph = p0;
          if (s2) {
            var h0 = at(A2A[0][0]) + V.hash(j * 8 + h + 53 * s2) * 0.3 * (at(A2A[0][1]) - at(A2A[0][0]));
            fh = V.seg(t, h0, at(A2A[0][1]));
            ph = fh <= 0 ? p0 : fh < 1 ? hop(p0, p1, p1[1] + 0.5, fh) : [x, V.lerp(p1[1], OB + DH / 2, mk), p1[2]];
          }
          boxes.push({ p: ph, s: CELL, color: TC[3], kind: s2 ? 1 : 0, alpha: 1, moving: fh > 0 && fh < 1 ? Math.sin(Math.PI * fh) : 0,
            fill: Math.max(gA * (1 - mk), 0.002) });
        }
      }
    }

    // The ring: GPU g sends its Q block to GPU g+1, and GPU 3 to GPU 0.
    var ra = V.ease(V.seg(t, RINGS[0], RINGS[0] + 0.5)) * (1 - V.seg(t, RINGS[1], RINGS[1] + 0.4)), xr = X(0) - 4.2;
    for (var r = 0; r < N; r++) {
      var ka = V.ease(V.seg(t, RINGS[0] + 0.5 * r, RINGS[0] + 0.5 * r + 0.5)) * ra, wrap = r === N - 1;
      links.push({ a: [xr, B, Z(r) - (wrap ? -2.2 : 2.4)], b: [xr, B, Z((r + 1) % N) + (wrap ? -2.2 : 2.4)], alpha: ka, lift: wrap ? 70 : 18,
        solid: true, arrow: true });
    }
    labels.push({ p: [xr - 4.6, B, 0], text: 'each GPU sends its queries to the next', alpha: ra, align: 'center', size: 28, color: C_ACC, bold: true });

    var phase = [];
    function on(ws, chip) { if (ws.some(function (w) { return t >= at(w[0]) && t < at(w[1] + 0.03); })) phase.push(chip); }
    on(ATTN, 'attention'); on(SEND, 'send/recv'); on(A2A, 'all-to-all'); on([MERGE], 'merge'); on([STACK], 'copy');
    var plates = [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1,
      lp: [xr, B, Z(c)], chips: phase });
    var ref = V.ease(V.seg(t, REF, REF + 0.6));
    var marks = ref > 0 ? [{ from: ATTN[3][0], to: ATTN[3][1], text: 'nothing sent alongside', alpha: ref }] : [];
    var key = [['Q', 'queries', TC[0]], ['K', 'keys', TC[1]], ['V', 'values', TC[2]], ['O', 'output', TC[3]], ['O', 'partial output', TC[3], 1]];
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines, key: { alpha: V.ease(V.seg(t, 1.0, 1.6)), items: key },
      timeline: { alpha: V.ease(V.seg(t, R0 - 0.6, R0)), ms: TOTAL, rows: [compRow(t), commRow(t)], marks: marks } };
  }

  var WIDE = [[30, 44, 0], [-2.0, -1, 0]];
  var CLOSE = [[23, 29, (Z(0) + Z(1)) / 2], [-1.2, -0.8, (Z(0) + Z(1)) / 2]];
  var CAM = [
    [0, WIDE[0], WIDE[1]],
    [R0 - 0.6, WIDE[0], WIDE[1]],
    [R0 + 0.8, CLOSE[0], CLOSE[1]],
    [at(ATTN[1][1]), CLOSE[0], CLOSE[1]],
    [at(ATTN[2][0]) + 0.6, WIDE[0], WIDE[1]],
    [END, WIDE[0], WIDE[1]]
  ];
  var BEATS = [[0, R0], [R0, at(ATTN[0][1])], [at(ATTN[0][1]), at(ATTN[3][1])], [at(ATTN[3][1]), at(A2A[1][1])],
    [at(A2A[1][1]), at(TOTAL) + 0.6], [at(TOTAL) + 0.6, END]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'passq', label: 'Pass-Q', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
