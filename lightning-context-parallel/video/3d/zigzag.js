/* Zigzag ring attention with a causal mask, as Transformer Engine runs it (AttnFuncWithCPAndKVP2P, cp_comm_type "p2p",
 * NVTE_BATCH_MHA_P2P_COMM=1). The sequence is cut into 2N chunks and GPU g holds chunks g and 2N-1-g. Step 0 is the
 * GPU's own chunks with the mask. At step s it gets the K/V of GPU src = g-s: if src < g, all its queries attend to the
 * first chunk of that K/V ("lower-triangle"); if src > g, only its second chunk of queries attends to all of it
 * ("upper-triangle"). Both are half a block. Times are one call per GPU, the call with the median span, each from that
 * GPU's first kernel (40 heads, 32,768 tokens, causal, measure/te_zz_4gpu_kernels*.json, measure/call.py). */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, C_ACC = '#b45309', Z = P.Z, zloc = P.zloc, hop = P.hop;

  var D = [
    { attn: [[0.0619, 0.6772], [0.7313, 1.2846], [1.3963, 1.9466], [2.0168, 2.5552]], send: [[0.0584, 0.7245], [0.7275, 1.3591], [1.3612, 1.9778]],
      merge: [[1.2924, 1.2976], [1.2989, 1.3215], [1.3238, 1.3597], [1.365, 1.4008], [1.9529, 1.9554], [1.9573, 1.9784], [1.9831, 2.0184],
        [2.4487, 2.4897], [2.563, 2.5653], [2.5671, 2.5854], [2.5882, 2.6236], [2.6252, 2.6532]], total: 2.6532 },
    { attn: [[0.0592, 0.6763], [0.7385, 1.3007], [1.359, 1.9092], [2.0385, 2.5664]], send: [[0.0569, 0.7292], [0.7333, 1.3416], [1.3562, 2.0334]],
      merge: [[1.3099, 1.314], [1.3157, 1.3575], [1.6862, 1.9033], [1.9181, 1.9207], [1.9219, 1.945], [1.9465, 1.9861], [1.9878, 2.0181],
        [2.5754, 2.5778], [2.5795, 2.5981], [2.6001, 2.6355], [2.6368, 2.6645]], total: 2.6645 },
    { attn: [[0.0616, 0.6706], [0.7269, 1.2854], [1.3733, 1.9247], [2.0122, 2.5359]], send: [[0.0585, 0.7184], [0.7214, 1.3476], [1.3711, 1.9853]],
      merge: [[1.2934, 1.2972], [1.2996, 1.3431], [1.3452, 1.3721], [1.9325, 1.9362], [1.9386, 1.9817], [1.9838, 2.0102], [2.5443, 2.5466],
        [2.5487, 2.5683], [2.5713, 2.6063], [2.6084, 2.6365]], total: 2.6365 },
    { attn: [[0.0616, 0.6775], [0.7374, 1.2987], [1.3556, 1.9134], [2.0078, 2.5085]], send: [[0.0581, 0.7284], [0.7313, 1.3391], [1.3532, 1.9965]],
      merge: [[1.3068, 1.3099], [1.3126, 1.3549], [1.798, 1.9182], [1.9274, 1.9302], [1.9335, 1.977], [1.9789, 2.0056], [2.516, 2.5185],
        [2.5201, 2.56], [2.5634, 2.5896]], total: 2.5896 }];
  var TOTAL = Math.max.apply(null, D.map(function (d) { return d.total; }));
  // FOLD[g][s]: the merge kernels on GPU g after step s's attention, which fold its partial output into the running one.
  var FOLD = D.map(function (d) {
    return [null].concat([1, 2, 3].map(function (s) {
      var end = s < N - 1 ? d.attn[s + 1][1] : d.total;
      var ms = d.merge.filter(function (w) { return w[0] >= d.attn[s][1] - 0.01 && w[1] <= end + 1e-4; });
      return [ms[0][0], ms[ms.length - 1][1]];
    }));
  });

  var R0 = 9.0, SC = 2.4;
  function at(ms) { return R0 + ms * SC; }
  var MAT = [0.6, 1.4], ZZ = [4.6, 7.4], END = at(TOTAL) + 7.0, DIMALL = [at(TOTAL) + 0.8, at(TOTAL) + 1.4];

  function chunk(j) { return j >> 1; }
  function zz(j) { var c = chunk(j); return c < N ? c : 2 * N - 1 - c; }
  function contig(j) { return Math.floor(j / (T / N)); }
  function XZ(j) { return (j - 7.5) * 1.0 + (chunk(j) - 3.5) * 0.25; }
  var W = 2 * (XZ(15) + 0.75);
  // Step s on GPU g: which K/V tokens of the arriving block it uses and which of its query tokens attend.
  function usesKV(g, s, j) { var src = (g - s + N) % N; return s === 0 || src > g || chunk(j) === src; }
  function activeQ(g, s, j) { var src = (g - s + N) % N; return s === 0 || src < g || chunk(j) === 2 * N - 1 - g; }

  function row(g, t) {
    var d = D[g], segs = d.attn.map(function (w) { return ['fa4', w[0], w[1]]; }).concat(d.merge.map(function (w) { return ['merge', w[0], w[1]]; }));
    return { label: 'GPU ' + g, segs: segs.map(function (e) {
      var a = at(e[1]), b = at(e[2]);
      return { start: e[1], dur: e[2] - e[1], kind: e[0], fill: V.seg(t, a, b), on: t >= a && t < b, tick: e[0] === 'fa4' };
    }) };
  }

  function scene(t) {
    var boxes = [], labels = [], links = [], frames = [], lines = [], y0 = B + DH / 2, lay = DH + 0.12;
    var dimAll = 0.6 * V.ease(V.seg(t, DIMALL[0], DIMALL[1]));
    for (var j = 0; j < T; j++) {
      var x = XZ(j), o = zz(j), oc = contig(j), grow = V.ease(V.seg(t, 0.2 + 0.05 * j, 0.8 + 0.05 * j));
      var mv = V.seg(t, ZZ[0] + 0.12 * j, ZZ[0] + 0.12 * j + 1.0);
      for (var h = 0; h < H; h++) {
        var fz = function (g, k) { return Z(g) + zloc(k, h, 0); };
        for (var k = 0; k < 3; k++) {
          // Every token starts on its contiguous GPU and hops to its zigzag GPU.
          var home = oc === o || mv <= 0 ? [x, y0, fz(oc, k)] : mv < 1 ? hop([x, y0, fz(oc, k)], [x, y0, fz(o, k)], B + DH + 1.0 + 0.3 * Math.abs(o - oc), mv) : [x, y0, fz(o, k)];
          var own = k > 0 ? 0.6 * V.seg(t, at(D[o].attn[0][1]) - 0.3, at(D[o].attn[0][1])) : 0;
          boxes.push({ p: home, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: Math.max(own, dimAll), fill: Math.max(grow, 0.001),
            moving: oc !== o && mv > 0 && mv < 1 ? Math.sin(Math.PI * mv) : 0 });
        }
        // Copy s of this token's K/V lands on GPU o+s during the send of step s-1. It stays dim on a step that skips it.
        for (var k2 = 1; k2 < 3; k2++) {
          for (var s = 1; s < N; s++) {
            var src = (o + s - 1) % N, dst = (o + s) % N, w = D[src].send[s - 1];
            var d0 = at(w[0]) + V.hash(j * 8 + h + 31 * k2 + 97 * s) * 0.25, fk = V.seg(t, d0, at(w[1]));
            if (fk <= 0) continue;
            var done = s < N - 1 ? Math.max(at(D[dst].send[s][1]), at(D[dst].attn[s][1])) : at(D[dst].attn[s][1]);
            var gone = s < N - 1 ? V.ease(V.seg(t, done, done + 0.4)) : 0;
            if (gone >= 1) continue;
            var pos = fk < 1 ? hop([x, y0, fz(src, k2)], [x, y0, fz(dst, k2)], B + DH + 1.2 + 0.35 * Math.abs(dst - src), fk) : [x, y0, fz(dst, k2)];
            var used = usesKV(dst, s, j) ? 0.6 * V.seg(t, at(D[dst].attn[s][1]) - 0.3, at(D[dst].attn[s][1])) : 0.6 * V.seg(t, at(w[1]), at(w[1]) + 0.3);
            boxes.push({ p: pos, s: CELL, color: TC[k2], kind: 0, alpha: 1, dim: Math.max(used, dimAll), moving: fk < 1 ? Math.sin(Math.PI * fk) : 0,
              fill: Math.max(1 - gone, 0.001) });
          }
        }
        // Partial output of step s for this query token, on its own GPU, folded into the running output by FOLD.
        for (var s2 = 0; s2 < N; s2++) {
          if (!activeQ(o, s2, j)) continue;
          var gA = V.seg(t, at(D[o].attn[s2][0]), at(D[o].attn[s2][1]));
          var mk = s2 ? V.ease(V.seg(t, at(FOLD[o][s2][0]), at(FOLD[o][s2][1]) + 0.3)) : 0;
          if (gA <= 0 || mk >= 1) continue;
          boxes.push({ p: [x, OB + DH / 2 + V.lerp(s2 ? 1 : 0, 0, mk) * lay, fz(o, 0)], s: CELL, color: TC[3], kind: s2 ? 1 : 0, alpha: 1,
            fill: Math.max(gA * (1 - mk), 0.002) });
        }
      }
    }

    // The attention matrix: cell (q, k) with k <= q is computed by the GPU holding query q, at the step that brings it key k.
    var zk = V.ease(V.seg(t, ZZ[0], ZZ[1])), cells = [];
    for (var q = 0; q < T; q++) for (var kk = 0; kk <= q; kk++) {
      var g = zz(q), st = (g - zz(kk) + N) % N;
      cells.push([q, kk, V.seg(t, at(D[g].attn[st][0]), at(D[g].attn[st][1])), V.lerp(contig(q) % 2, zz(q) % 2, zk)]);
    }
    var bands = [];
    for (var c = 0; c < N; c++) bands.push({ r0: c * 4, r1: c * 4 + 4, text: 'GPU ' + c, alpha: 1 - zk });
    for (var c2 = 0; c2 < 2 * N; c2++) bands.push({ r0: c2 * 2, r1: c2 * 2 + 2, text: 'GPU ' + (c2 < N ? c2 : 2 * N - 1 - c2), alpha: zk });
    var mat = { alpha: V.ease(V.seg(t, MAT[0], MAT[1])), x: 150, y: 330, cell: 30, n: T, cells: cells, bands: bands, top: 'keys \u2192', side: 'queries \u2193' };

    var plates = [];
    for (var p = 0; p < N; p++) plates.push({ x: 0, w: W, z0: Z(p) - BD / 2, z1: Z(p) + BD / 2, label: 'GPU ' + p, alpha: 1,
      lp: [XZ(0) - 4.2, B, Z(p)], chips: [] });
    var key = [['Q', 'queries', TC[0]], ['K', 'keys', TC[1]], ['V', 'values', TC[2]], ['O', 'output', TC[3]], ['O', 'partial output', TC[3], 1]];
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines, matrix: mat,
      key: { alpha: V.ease(V.seg(t, 1.0, 1.6)), items: key },
      timeline: { alpha: V.ease(V.seg(t, R0 - 0.6, R0)), ms: TOTAL, rows: [0, 1, 2, 3].map(function (g) { return row(g, t); }) } };
  }

  var WIDE = [[46, 67, 10], [-2.0, -1, 10]];
  var CAM = [[0, WIDE[0], WIDE[1]], [END, WIDE[0], WIDE[1]]];
  var BEATS = [[0, ZZ[0]], [ZZ[0], R0], [R0, at(D[0].attn[0][1])], [at(D[0].attn[0][1]), at(D[0].attn[3][1])],
    [at(D[0].attn[3][1]), at(TOTAL) + 0.6], [at(TOTAL) + 0.6, END]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'zigzag', label: 'Zigzag ring', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
