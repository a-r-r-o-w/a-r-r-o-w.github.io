/* K/V all-gather, as Transformer Engine runs it (AttnFuncWithCPAndKVAllGather, cp_comm_type "all_gather", no mask), in
 * the layout of tensor.js. Each GPU keeps its Q rows. Two NCCL all-gathers bring every GPU the K and then the V of all
 * tokens, two index-select kernels copy them into sequence order, and two cuDNN attention kernels each run half of the
 * local queries against all of K/V. Times are one call on GPU 0 from the middle of the distribution
 * (measure/te_ag_4gpu_kernels.json). */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TQ = P.TQ, TC = P.TC, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, C_ACC = '#b45309', W = P.W, X = P.X, Z = P.Z, zloc = P.zloc, gpuOf = P.gpuOf, hop = P.hop;

  var AG = [[0.0050, 0.4628], [0.4664, 0.9218]];
  var COPY = [[0.9244, 1.5114], [1.5130, 2.1005], [5.7641, 5.8063], [6.1845, 6.2011]];
  // ATTN[i] runs half i of the local queries against all of K/V.
  var ATTN = [[2.1292, 4.3535], [3.9056, 6.1831]];
  var TOTAL = 6.2011;
  var R0 = 6.0, SC = 2.4;
  function at(ms) { return R0 + ms * SC; }
  var GROW = [0.2, 1.6], NOTE = [2.6, 5.4], MEM = [at(TOTAL) + 0.4, at(TOTAL) + 3.0], REF = at(TOTAL) + 3.4, END = at(TOTAL) + 7.0;

  function seg(g, t) {
    var a = at(g[1]), b = at(g[2]);
    return { start: g[1], dur: g[2] - g[1], kind: g[0], fill: V.seg(t, a, b), on: t >= a && t < b };
  }
  function agRow(t) { return { label: 'all-gather', segs: AG.map(function (w) { var r = seg(['ag', w[0], w[1]], t); r.tick = true; return r; }) }; }
  function compRow(t) {
    var segs = COPY.map(function (w) { return ['copy', w[0], w[1]]; }).concat(ATTN.map(function (w) { return ['fa4', w[0], w[1]]; }));
    return { label: 'compute', segs: segs.map(function (g) { var r = seg(g, t); r.tick = g[0] === 'fa4'; return r; }) };
  }

  function scene(t) {
    var boxes = [], labels = [], links = [], frames = [], lines = [], y0 = B + DH / 2;
    var dimAll = 0.6 * V.ease(V.seg(t, REF, REF + 0.6));
    var mem = V.ease(V.seg(t, MEM[0], MEM[0] + 0.5)) * (1 - V.ease(V.seg(t, MEM[1], MEM[1] + 0.5)));
    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), grow = V.ease(V.seg(t, GROW[0] + 0.05 * j, GROW[0] + 0.05 * j + 0.6));
      for (var h = 0; h < H; h++) {
        var fz = function (g, k) { return Z(g) + zloc(k, h, 0); };
        var qdim = Math.max(dimAll, 0.6 * mem);
        boxes.push({ p: [x, y0, fz(o, 0)], s: CELL, color: TC[0], kind: 0, alpha: 1, dim: qdim, fill: Math.max(grow, 0.001) });
        for (var k = 1; k < 3; k++) {
          // The copy kernel for this tensor rewrites every GPU's full K (or V) in place.
          var cw = COPY[k - 1], ck = V.seg(t, at(cw[0]), at(cw[1])), bob = ck > 0 && ck < 1 ? 0.25 * Math.sin(Math.PI * ck) : 0;
          for (var d = 0; d < N; d++) {
            if (d === o) {
              boxes.push({ p: [x, y0 + bob, fz(o, k)], s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dimAll, fill: Math.max(grow, 0.001) });
              continue;
            }
            var w = AG[k - 1], d0 = at(w[0]) + V.hash(j * 8 + h + 31 * k + 97 * d) * 0.3 * (at(w[1]) - at(w[0])), fk = V.seg(t, d0, at(w[1]));
            if (fk <= 0) continue;
            var pos = fk < 1 ? hop([x, y0, fz(o, k)], [x, y0, fz(d, k)], B + DH + 1.2 + 0.35 * Math.abs(d - o), fk) : [x, y0 + bob, fz(d, k)];
            boxes.push({ p: pos, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dimAll, moving: fk < 1 ? Math.sin(Math.PI * fk) : 0, fill: 1 });
          }
        }
        var gA = V.seg(t, at(ATTN[(j % TQ) < TQ / 2 ? 0 : 1][0]), at(ATTN[(j % TQ) < TQ / 2 ? 0 : 1][1]));
        if (gA > 0) boxes.push({ p: [x, OB + DH / 2, fz(o, 0)], s: CELL, color: TC[3], kind: 0, alpha: 1, dim: qdim, fill: Math.max(gA, 0.002) });
      }
    }

    var xl = X(0) - 4.2;
    var na = V.ease(V.seg(t, NOTE[0], NOTE[0] + 0.5)) * (1 - V.seg(t, NOTE[1], NOTE[1] + 0.4));
    labels.push({ p: [xl - 4.6, B, 0], text: 'every GPU gathers all keys and values', alpha: na, align: 'center', size: 28, color: C_ACC, bold: true });

    var phase = [];
    function on(ws, chip) { if (ws.some(function (w) { return t >= at(w[0]) && t < at(w[1] + 0.03); })) phase.push(chip); }
    on(ATTN, 'attention'); on(AG, 'all-gather'); on(COPY, 'copy');
    var plates = [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1,
      lp: [xl, B, Z(c)], chips: phase });
    var ref = V.ease(V.seg(t, REF, REF + 0.6)), rows = [compRow(t), agRow(t)];
    var marks = ref > 0 ? [{ from: 0, to: COPY[1][1], text: 'no attention yet', alpha: ref }] : [];
    var key = [['Q', 'queries', TC[0]], ['K', 'keys', TC[1]], ['V', 'values', TC[2]], ['O', 'output', TC[3]]];
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines, key: { alpha: V.ease(V.seg(t, 1.0, 1.6)), items: key },
      timeline: { alpha: V.ease(V.seg(t, R0 - 0.6, R0)), ms: TOTAL, rows: rows, marks: marks } };
  }

  var WIDE = [[30, 44, 0], [-2.0, -1, 0]];
  var LOW = [[33, 31, -3], [-1.5, -0.6, 0]];
  var CAM = [
    [0, WIDE[0], WIDE[1]],
    [R0 - 0.4, WIDE[0], WIDE[1]],
    [R0 + 1.0, LOW[0], LOW[1]],
    [at(AG[1][1]) + 0.6, LOW[0], LOW[1]],
    [at(COPY[1][1]) + 0.4, WIDE[0], WIDE[1]],
    [END, WIDE[0], WIDE[1]]
  ];
  var BEATS = [[0, R0], [R0, at(AG[1][1])], [at(AG[1][1]), at(COPY[1][1])], [at(COPY[1][1]), at(TOTAL)],
    [at(TOTAL), REF - 0.2], [REF - 0.2, END]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'allgather', label: 'K/V all-gather', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
