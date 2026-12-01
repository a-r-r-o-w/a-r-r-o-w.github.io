/* Ulysses with the all-to-alls on the copy engines (fast_ulysses, UlyssesGroup.all_to_all_4d), in the layout of
 * tensor.js. Each all-to-all is a barrier, a local copy of the GPU's own share alongside three cudaMemcpy pushes into the
 * peers' symmetric windows (peer g^1, then g^2, then g^3, on one stream), a barrier, and a copy out of the window. Q, K
 * and V go this way, FA4 runs on H/4 heads, and O goes back the same way. Times are one call on GPU 0, the call with the
 * median span (measure/fastuly_4gpu_kernels.json, measure/call.py). */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, W = P.W, X = P.X, Z = P.Z, grp = P.grp, zloc = P.zloc, gpuOf = P.gpuOf, hop = P.hop;

  // One all-to-all each for Q, K, V and O: bar = the two barriers, own = local copy, push[r-1] = push to GPU g^r, out = copy out.
  var A = [
    { bar: [[0.0000, 0.0069], [0.1187, 0.1253]], own: [0.0083, 0.0337], push: [[0.0088, 0.0413], [0.0445, 0.0778], [0.0808, 0.1146]], out: [0.1267, 0.1543] },
    { bar: [[0.1556, 0.1597], [0.2746, 0.2891]], own: [0.1615, 0.1869], push: [[0.1642, 0.1965], [0.1996, 0.2331], [0.2366, 0.2697]], out: [0.2908, 0.3179] },
    { bar: [[0.3197, 0.3260], [0.4428, 0.4559]], own: [0.3277, 0.3529], push: [[0.3309, 0.3637], [0.3669, 0.4007], [0.4044, 0.4375]], out: [0.4584, 0.4863] },
    { bar: [[4.1155, 4.1290], [4.2447, 4.2491]], own: [4.1318, 4.1571], push: [[4.1364, 4.1686], [4.1717, 4.2044], [4.2075, 4.2407]], out: [4.2506, 4.2779] }];
  var ATTN = [0.4895, 4.1136], TOTAL = 4.2779;
  var R0 = 6.0, SC = 2.4;
  function at(ms) { return R0 + ms * SC; }
  var DIMALL = [at(TOTAL) + 0.8, at(TOTAL) + 1.4], END = at(TOTAL) + 7.0;

  function seg(g, t) {
    var a = at(g[1]), b = at(g[2]);
    return { start: g[1], dur: g[2] - g[1], kind: g[0], fill: V.seg(t, a, b), on: t >= a && t < b };
  }
  function compRow(t) {
    var segs = [['fa4', ATTN[0], ATTN[1]]];
    A.forEach(function (a) { segs.push(['bar', a.bar[0][0], a.bar[0][1]], ['copy', a.own[0], a.own[1]], ['bar', a.bar[1][0], a.bar[1][1]], ['copy', a.out[0], a.out[1]]); });
    return { label: 'compute', segs: segs.map(function (g) { var r = seg(g, t); r.tick = g[0] === 'fa4'; return r; }) };
  }
  function ceRow(t) {
    var segs = [];
    A.forEach(function (a) { a.push.forEach(function (w) { segs.push(['ce', w[0], w[1]]); }); });
    return { label: 'copy engines', segs: segs.map(function (g) { var r = seg(g, t); r.tick = true; return r; }) };
  }
  // Where a cell moves in all-to-all a: from GPU `from` to GPU `to` during push round from^to, or locally if they match.
  function move(a, from, to, base, top, key, t) {
    var w = from === to ? a.own : a.push[(from ^ to) - 1];
    var d0 = at(w[0]) + V.hash(key) * 0.3 * (at(w[1]) - at(w[0])), f = V.seg(t, d0, at(w[1]));
    var oc = V.seg(t, at(a.out[0]), at(a.out[1])), bob = oc > 0 && oc < 1 ? 0.25 * Math.sin(Math.PI * oc) : 0;
    var src = [base[0], base[1], Z(from) + base[2]], dst = [base[0], base[1] + bob, Z(to) + base[2]];
    if (from === to) return { p: f > 0 && f < 1 ? [src[0], src[1] + 0.25 * Math.sin(Math.PI * f), src[2]] : dst, mv: 0 };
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
    on([].concat.apply([], A.map(function (a) { return a.push; })), 'copy engines');
    on([].concat.apply([], A.map(function (a) { return [a.own, a.out]; })), 'copy');
    on([].concat.apply([], A.map(function (a) { return a.bar; })), 'barrier', 0);
    var plates = [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1,
      lp: [X(0) - 4.2, B, Z(c)], chips: phase });
    var key = [['Q', 'queries', TC[0]], ['K', 'keys', TC[1]], ['V', 'values', TC[2]], ['O', 'output', TC[3]]];
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines, key: { alpha: V.ease(V.seg(t, 1.0, 1.6)), items: key },
      timeline: { alpha: V.ease(V.seg(t, R0 - 0.6, R0)), ms: TOTAL, rows: [compRow(t), ceRow(t)] } };
  }

  // Not a chapter of its own: ulysses.js replays this trade in a short beat, with the whole measured timeline.
  (window.FCPU = window.FCPU || {}).ce = { scene: scene, rows: function () { return [compRow(1e9), ceRow(1e9)]; }, ms: TOTAL, start: R0 - 0.05, end: at(ATTN[0]) - 0.01 };
})();
