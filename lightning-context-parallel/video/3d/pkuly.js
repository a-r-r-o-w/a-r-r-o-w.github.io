/* ParallelKittens Ulysses (ThunderKittens kernels/parallel/ulysses_attn, built for 4 GPUs), in the layout of tensor.js.
 * Each all-to-all is a barrier kernel, one kernel whose blocks each TMA-load a 16-head x 128 tile and TMA-store it into
 * the destination GPU's tensor-parallel buffer, and a barrier kernel. Q, K and V go this way, FA4 runs on H/4 heads
 * reading those buffers in place, and O goes back the same way. The kernel needs heads per GPU % 16 == 0, so this is
 * the 64-head case (bidir_h64_d128_480p_f21, 32,760 tokens) rather than the 40 heads of the other chapters. Times are
 * one call on GPU 0, the call with the median span (measure/pkuly_4gpu_kernels.json, measure/call.py); its barrier
 * before the O all-to-all is long because GPU 0 finishes attention before the GPUs it waits for. */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, W = P.W, X = P.X, Z = P.Z, grp = P.grp, zloc = P.zloc, gpuOf = P.gpuOf, hop = P.hop;

  // One all-to-all each for Q, K, V and O: bar = the barriers around it, x = the all-to-all kernel.
  var A = [
    { bar: [[0.0000, 0.0068], [0.1621, 0.1673]], x: [0.0082, 0.1594] },
    { bar: [[0.1697, 0.1740], [0.3277, 0.3337]], x: [0.1758, 0.3260] },
    { bar: [[0.3356, 0.3412], [0.4960, 0.5004]], x: [0.3440, 0.4926] },
    { bar: [[6.3993, 6.5991], [6.7574, 6.8801]], x: [6.6015, 6.7541] }];
  var ATTN = [0.5019, 6.3965], TOTAL = 6.8801;
  var R0 = 6.0, SC = 2.4;
  function at(ms) { return R0 + ms * SC; }
  var DIMALL = [at(TOTAL) + 0.8, at(TOTAL) + 1.4], END = at(TOTAL) + 7.0;

  function seg(g, t) {
    var a = at(g[1]), b = at(g[2]);
    return { start: g[1], dur: g[2] - g[1], kind: g[0], fill: V.seg(t, a, b), on: t >= a && t < b };
  }
  function compRow(t) {
    var segs = [['fa4', ATTN[0], ATTN[1]]];
    A.forEach(function (a) { segs.push(['bar', a.bar[0][0], a.bar[0][1]], ['a2a', a.x[0], a.x[1]], ['bar', a.bar[1][0], a.bar[1][1]]); });
    return { label: 'compute', segs: segs.map(function (g) { var r = seg(g, t); r.tick = g[0] === 'fa4'; return r; }) };
  }
  // A cell in all-to-all a, from GPU `from` to GPU `to`: every tile leaves within the one kernel, to every peer at once.
  function move(a, from, to, base, top, key, t) {
    var src = [base[0], base[1], Z(from) + base[2]], dst = [base[0], base[1], Z(to) + base[2]];
    if (from === to) return { p: src, mv: 0 };
    var d0 = at(a.x[0]) + V.hash(key) * 0.4 * (at(a.x[1]) - at(a.x[0])), f = V.seg(t, d0, at(a.x[1]));
    if (f <= 0) return { p: src, mv: 0 };
    return { p: f < 1 ? hop(src, dst, top + 0.35 * Math.abs(to - from), f) : dst, mv: f < 1 ? Math.sin(Math.PI * f) : 0 };
  }

  function scene(t) {
    var boxes = [], labels = [], links = [], frames = [], lines = [], y0 = B + DH / 2;
    var dimAll = 0.6 * V.ease(V.seg(t, DIMALL[0], DIMALL[1]));
    var used = 0.6 * V.seg(t, at(ATTN[1]) - 0.3, at(ATTN[1])), gA = V.seg(t, at(ATTN[0]), at(ATTN[1]));
    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), grow = V.ease(V.seg(t, 0.2 + 0.05 * j, 0.8 + 0.05 * j));
      for (var h = 0; h < H; h++) {
        var u = grp(h);
        for (var k = 0; k < 3; k++) {
          var m = move(A[k], o, u, [x, y0, zloc(k, h, 0)], B + DH + 1.0, j * 8 + h + 31 * k, t);
          boxes.push({ p: m.p, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: Math.max(used, dimAll), fill: Math.max(grow, 0.001), moving: m.mv });
        }
        if (gA <= 0) continue;
        var mo = move(A[3], u, o, [x, OB + DH / 2, zloc(0, h, 0)], OB + DH + 1.0, j * 8 + h + 77, t);
        boxes.push({ p: mo.p, s: CELL, color: TC[3], kind: 0, alpha: 1, fill: Math.max(gA, 0.002), moving: mo.mv });
      }
    }

    var phase = [];
    function on(ws, chip, tail) { if (ws.some(function (w) { return t >= at(w[0]) && t < at(w[1] + (tail === undefined ? 0.03 : tail)); })) phase.push(chip); }
    on([ATTN], 'attention');
    on(A.map(function (a) { return a.x; }), 'all-to-all');
    on([].concat.apply([], A.map(function (a) { return a.bar; })), 'barrier', 0);
    var plates = [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1,
      lp: [X(0) - 4.2, B, Z(c)], chips: phase });
    var key = [['Q', 'queries', TC[0]], ['K', 'keys', TC[1]], ['V', 'values', TC[2]], ['O', 'output', TC[3]]];
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines, key: { alpha: V.ease(V.seg(t, 1.0, 1.6)), items: key },
      timeline: { alpha: V.ease(V.seg(t, R0 - 0.6, R0)), ms: TOTAL, rows: [compRow(t)] } };
  }

  // Not a chapter of its own: ulysses.js replays this trade in a short beat, with the whole measured timeline.
  (window.FCPU = window.FCPU || {}).pk = { scene: scene, rows: function () { return [compRow(1e9)]; }, ms: TOTAL, start: R0 - 0.05, end: at(ATTN[0]) - 0.01 };
})();
