/* Attention2D as TensorRT-LLM runs it (Attention2DAttention, mode "attn2d"), in the layout of tensor.js. The GPUs form
 * a 2x2 mesh: rows (0, 1) and (2, 3) all-gather Q, columns (0, 2) and (1, 3) all-gather K and V packed into one buffer.
 * One FA4 call per GPU runs the row's Q against the column's K/V, an all-to-all in the row exchanges partial O and LSE,
 * and a combine kernel merges them. Everything runs in sequence. Times are one call on GPU 0, the call with the median
 * span (measure/trtllm_a2d_4gpu_kernels.json, measure/call.py). */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, C_ACC = '#b45309', W = P.W, X = P.X, Z = P.Z, zloc = P.zloc, gpuOf = P.gpuOf, hop = P.hop;

  // COPY: pack K and V, unpack them after the gather, then the LSE and O layout copies before the combine.
  var QAG = [0.0000, 0.2120], KVAG = [0.2763, 0.6688];
  var COPY = [[0.2151, 0.2435], [0.2452, 0.2734], [0.6714, 0.8575], [0.8596, 1.0448], [5.0007, 5.0051], [5.0232, 5.2472]];
  var ATTN = [1.0460, 4.6909], A2A = [[4.6939, 4.9980], [5.0075, 5.0208]], MERGE = [5.2486, 5.3585];
  var TOTAL = 5.3585;
  var R0 = 6.0, SC = 2.4;
  function at(ms) { return R0 + ms * SC; }
  var ROWS = [1.6, at(KVAG[1]) + 0.6], COLS = [3.4, R0 - 1.2];
  var DIMALL = [at(TOTAL) + 0.8, at(TOTAL) + 1.4], END = at(TOTAL) + 7.0;

  function row(g) { return Math.floor(g / 2); }

  function seg(g, t) {
    var a = at(g[1]), b = at(g[2]);
    return { start: g[1], dur: g[2] - g[1], kind: g[0], fill: V.seg(t, a, b), on: t >= a && t < b };
  }
  function compRow(t) {
    var segs = COPY.map(function (w) { return ['copy', w[0], w[1]]; }).concat([['fa4', ATTN[0], ATTN[1]], ['merge', MERGE[0], MERGE[1]]]);
    return { label: 'compute', segs: segs.map(function (g) { var r = seg(g, t); r.tick = g[0] === 'fa4'; return r; }) };
  }
  function commRow(t) {
    var segs = [['ag', QAG[0], QAG[1]], ['ag', KVAG[0], KVAG[1]]].concat(A2A.map(function (w) { return ['a2a', w[0], w[1]]; }));
    return { label: 'communication', segs: segs.map(function (g) { return seg(g, t); }) };
  }

  function scene(t) {
    var boxes = [], labels = [], links = [], frames = [], lines = [], y0 = B + DH / 2, lay = DH + 0.12;
    var dimAll = 0.6 * V.ease(V.seg(t, DIMALL[0], DIMALL[1]));
    var used = 0.6 * V.seg(t, at(ATTN[1]) - 0.3, at(ATTN[1]));
    var gA = V.seg(t, at(ATTN[0]), at(ATTN[1])), mk = V.ease(V.seg(t, at(MERGE[0]), at(MERGE[1]) + 0.3));
    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), mate = o ^ 1, col = o ^ 2, grow = V.ease(V.seg(t, 0.2 + 0.05 * j, 0.8 + 0.05 * j));
      for (var h = 0; h < H; h++) {
        var fz = function (g, k) { return Z(g) + zloc(k, h, 0); };
        var dim = Math.max(used, dimAll);
        for (var k = 0; k < 3; k++) {
          boxes.push({ p: [x, y0, fz(o, k)], s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dim, fill: Math.max(grow, 0.001) });
          // Q goes to the other GPU in the row, K and V to the other GPU in the column.
          var w = k ? KVAG : QAG, d = k ? col : mate;
          var d0 = at(w[0]) + V.hash(j * 8 + h + 31 * k) * 0.3 * (at(w[1]) - at(w[0])), fk = V.seg(t, d0, at(w[1]));
          if (fk <= 0) continue;
          var pos = fk < 1 ? hop([x, y0, fz(o, k)], [x, y0, fz(d, k)], B + DH + 1.0 + 0.35 * Math.abs(d - o), fk) : [x, y0, fz(d, k)];
          boxes.push({ p: pos, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dim, fill: 1, moving: fk < 1 ? Math.sin(Math.PI * fk) : 0 });
        }
        // Both GPUs of the row compute a partial O for every Q of the row; the one for the other GPU's tokens is sent there
        // and lands one layer up until the combine merges the two.
        if (gA <= 0) continue;
        for (var g = 2 * row(o); g < 2 * row(o) + 2; g++) {
          var oy = OB + DH / 2, po = [x, oy, fz(g, 0)], mv = 0, kind = mk >= 1 ? 0 : 1, fill = Math.max(gA, 0.002);
          if (g !== o) {
            if (mk >= 1) continue;
            var b0 = at(A2A[0][0]) + V.hash(j * 8 + h + 77) * 0.3 * (at(A2A[0][1]) - at(A2A[0][0])), fb = V.seg(t, b0, at(A2A[0][1]));
            var dst = [x, oy + V.lerp(1, 0, mk) * lay, fz(o, 0)];
            if (fb > 0) po = fb < 1 ? hop(po, dst, OB + DH + 1.0 + 0.35 * Math.abs(g - o), fb) : dst;
            mv = fb > 0 && fb < 1 ? Math.sin(Math.PI * fb) : 0;
            fill = Math.max(gA * (1 - mk), 0.002);
          }
          boxes.push({ p: po, s: CELL, color: TC[3], kind: kind, alpha: 1, fill: fill, moving: mv });
        }
      }
    }

    // Brackets join the GPUs of a row; arcs join the GPUs of a column.
    var xl = X(0) - 4.2;
    var ra = V.ease(V.seg(t, ROWS[0], ROWS[0] + 0.5)) * (1 - V.seg(t, ROWS[1], ROWS[1] + 0.4));
    var ca = V.ease(V.seg(t, COLS[0], COLS[0] + 0.5)) * (1 - V.seg(t, COLS[1], COLS[1] + 0.4)), txt = 1 - V.seg(t, R0 - 1.2, R0 - 0.7);
    for (var q = 0; q < 2; q++) {
      lines.push({ a: [xl - 1.6, B, Z(2 * q) + 1.4], b: [xl - 1.6, B, Z(2 * q + 1) - 1.4], alpha: ra, color: C_ACC, width: 3, tick: true });
      labels.push({ p: [xl, B, (Z(2 * q) + Z(2 * q + 1)) / 2], text: 'row', alpha: ra * txt, align: 'center', size: 26, color: C_ACC, bold: true });
      links.push({ a: [xl - 2.2, B, Z(q) - 0.6], b: [xl - 2.2, B, Z(q + 2) + 0.6], alpha: ca, lift: 40 + 32 * q, solid: true, width: 3 });
    }
    labels.push({ p: [xl - 6.6, B, (Z(1) + Z(2)) / 2], text: 'column', alpha: ca * txt, align: 'center', size: 26, color: C_ACC, bold: true });

    var phase = [];
    function on(ws, chip) { if (ws.some(function (w) { return t >= at(w[0]) && t < at(w[1] + 0.03); })) phase.push(chip); }
    on([ATTN], 'attention'); on([QAG, KVAG], 'all-gather'); on(A2A, 'all-to-all'); on([MERGE], 'merge'); on(COPY, 'copy');
    var plates = [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1,
      lp: [xl, B, Z(c)], chips: phase });
    var key = [['Q', 'queries', TC[0]], ['K', 'keys', TC[1]], ['V', 'values', TC[2]], ['O', 'output', TC[3]], ['O', 'partial output', TC[3], 1]];
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines, key: { alpha: V.ease(V.seg(t, 1.0, 1.6)), items: key },
      timeline: { alpha: V.ease(V.seg(t, R0 - 0.6, R0)), ms: TOTAL, rows: [compRow(t), commRow(t)] } };
  }

  var WIDE = [[30, 44, 0], [-2.0, -1, 0]];
  var ROW0 = [[23, 30, (Z(0) + Z(1)) / 2], [-1.4, -0.8, (Z(0) + Z(1)) / 2]];
  var CAM = [
    [0, WIDE[0], WIDE[1]],
    [R0 - 0.5, WIDE[0], WIDE[1]],
    [R0 + 0.5, ROW0[0], ROW0[1]],
    [at(QAG[1]) + 0.3, ROW0[0], ROW0[1]],
    [at(KVAG[0]) + 0.8, WIDE[0], WIDE[1]],
    [END, WIDE[0], WIDE[1]]
  ];
  var BEATS = [[0, R0], [R0, at(QAG[1]) + 0.3], [at(QAG[1]) + 0.3, at(COPY[3][1])], [at(COPY[3][1]), at(ATTN[1])],
    [at(ATTN[1]), at(TOTAL) + 0.6], [at(TOTAL) + 0.6, END]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'attn2d', label: 'Attention2D', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
