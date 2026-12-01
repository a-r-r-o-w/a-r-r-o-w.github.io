/* Ring attention, as Transformer Engine runs it (AttnFuncWithCPAndKVP2P, cp_comm_type "p2p", NVTE_BATCH_MHA_P2P_COMM=1),
 * in the layout of tensor.js. Each GPU keeps its Q rows. At step s it runs attention on the K/V block it holds while one
 * batched NCCL kernel sends that block to GPU g+1 and receives the next one from GPU g-1. The partial outputs are merged
 * near the end of the call by small Triton kernels. Times are one call on GPU 0 from the middle of the distribution
 * (measure/te_p2p_batched_4gpu_kernels.json); ALONE is the same cuDNN attention kernel with no transfer, on one GPU. */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, C_ACC = '#b45309', W = P.W, X = P.X, Z = P.Z, zloc = P.zloc, gpuOf = P.gpuOf, hop = P.hop;

  var ATTN = [[0.0619, 1.1891], [1.0808, 2.2495], [2.2059, 3.3868], [3.4195, 4.5042]];
  var SEND = [[0.0588, 0.6680], [1.0747, 1.7699], [2.2025, 2.8092]];
  var COPY = [[0, 0.0554], [2.1340, 2.1986], [3.2652, 3.2786], [3.4124, 3.4197], [4.5668, 4.5740]];
  // MERGE[i] folds the partial output of step i+1 into the running output.
  var MERGE = [[3.2815, 3.4105], [4.3850, 4.5637], [4.5754, 4.6803]];
  var ALONE = 1.0165, TOTAL = 4.6803;
  var R0 = 6.0, SC = 2.4;
  function at(ms) { return R0 + ms * SC; }
  var GROW = [0.2, 1.6], RINGS = [2.6, 5.0], END = at(TOTAL) + 7.0, DIMALL = [at(TOTAL) + 0.4, at(TOTAL) + 1.0];
  var REF = at(TOTAL) + 3.6;

  function compRow(t) {
    var segs = COPY.map(function (w) { return ['copy', w[0], w[1]]; })
      .concat(ATTN.map(function (w) { return ['fa4', w[0], w[1]]; }), MERGE.map(function (w) { return ['merge', w[0], w[1]]; }));
    return { label: 'compute', segs: segs.map(function (g) { var r = seg(g, t); r.tick = g[0] === 'fa4'; return r; }) };
  }
  function sendRow(t) { return { label: 'send/recv', segs: SEND.map(function (g) { return seg(['p2p', g[0], g[1]], t); }) }; }
  function aloneRow() {
    var segs = [];
    for (var i = 0; i < N; i++) segs.push({ start: ATTN[0][0] + i * ALONE, dur: ALONE, kind: 'fa4', fill: 1, tick: true });
    return { label: 'attention alone', segs: segs };
  }
  function seg(g, t) {
    var a = at(g[1]), b = at(g[2]);
    return { start: g[1], dur: g[2] - g[1], kind: g[0], fill: V.seg(t, a, b), on: t >= a && t < b };
  }

  function scene(t) {
    var boxes = [], labels = [], links = [], frames = [], lines = [], y0 = B + DH / 2;
    var dimAll = 0.6 * V.ease(V.seg(t, DIMALL[0], DIMALL[1]));
    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), grow = V.ease(V.seg(t, GROW[0] + 0.05 * j, GROW[0] + 0.05 * j + 0.6));
      for (var h = 0; h < H; h++) {
        var fz = function (g, k) { return Z(g) + zloc(k, h, 0); };
        boxes.push({ p: [x, y0, fz(o, 0)], s: CELL, color: TC[0], kind: 0, alpha: 1, dim: dimAll, fill: Math.max(grow, 0.001) });
        for (var k = 1; k < 3; k++) {
          // The GPU's own K/V stays put and fades once step 0 has used it.
          var own = 0.6 * V.seg(t, at(ATTN[0][1]) - 0.3, at(ATTN[0][1]));
          boxes.push({ p: [x, y0, fz(o, k)], s: CELL, color: TC[k], kind: 0, alpha: 1, dim: Math.max(own, dimAll), fill: Math.max(grow, 0.001) });
          // Copy s of the block lands on GPU o+s during the hop of step s-1, is used in step s and is dropped once passed on.
          for (var s = 1; s < N; s++) {
            var src = (o + s - 1) % N, dst = (o + s) % N, w = SEND[s - 1];
            var d0 = at(w[0]) + V.hash(j * 8 + h + 31 * k + 97 * s) * 0.25, fk = V.seg(t, d0, at(w[1]));
            if (fk <= 0) continue;
            var gone = s < N - 1 ? V.ease(V.seg(t, Math.max(at(SEND[s][1]), at(ATTN[s][1])), Math.max(at(SEND[s][1]), at(ATTN[s][1])) + 0.4)) : 0;
            if (gone >= 1) continue;
            var pos = fk < 1 ? hop([x, y0, fz(src, k)], [x, y0, fz(dst, k)], B + DH + 1.2 + 0.35 * Math.abs(dst - src), fk) : [x, y0, fz(dst, k)];
            var used = 0.6 * V.seg(t, at(ATTN[s][1]) - 0.3, at(ATTN[s][1]));
            boxes.push({ p: pos, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: Math.max(used, dimAll), moving: fk < 1 ? Math.sin(Math.PI * fk) : 0,
              fill: Math.max(1 - gone, 0.001) });
          }
        }
        // The output of step 0 is the running output. The partial output of step s sits s layers above it until
        // MERGE[s-1] folds it in.
        var oz = fz(o, 0), lay = DH + 0.12;
        for (var s2 = 0; s2 < N; s2++) {
          var gA = V.seg(t, at(ATTN[s2][0]), at(ATTN[s2][1]));
          var mk = s2 ? V.ease(V.seg(t, at(MERGE[s2 - 1][0]), at(MERGE[s2 - 1][1]))) : 0;
          if (gA <= 0 || mk >= 1) continue;
          boxes.push({ p: [x, OB + DH / 2 + V.lerp(s2, 0, mk) * lay, oz], s: CELL, color: TC[3], kind: s2 ? 1 : 0, alpha: 1,
            fill: Math.max(gA * (1 - mk), 0.002) });
        }
      }
    }

    // The ring: GPU g sends to GPU g+1, and GPU 3 to GPU 0.
    var ra = V.ease(V.seg(t, RINGS[0], RINGS[0] + 0.5)) * (1 - V.seg(t, RINGS[1], RINGS[1] + 0.4)), xr = X(0) - 4.2, far = X(0) - 1.6;
    for (var r = 0; r < N; r++) {
      var ka = V.ease(V.seg(t, RINGS[0] + 0.5 * r, RINGS[0] + 0.5 * r + 0.5)) * ra, wrap = r === N - 1;
      links.push({ a: [xr, B, Z(r) - (wrap ? -2.2 : 2.4)], b: [xr, B, Z((r + 1) % N) + (wrap ? -2.2 : 2.4)], alpha: ka, lift: wrap ? 70 : 18,
        solid: true, arrow: true });
    }
    labels.push({ p: [xr - 4.6, B, 0], text: 'each GPU sends to the next', alpha: ra, align: 'center', size: 28, color: C_ACC, bold: true });

    var phase = [];
    function on(ws, chip) { if (ws.some(function (w) { return t >= at(w[0]) && t < at(w[1] + 0.03); })) phase.push(chip); }
    on(ATTN, 'attention'); on(SEND, 'send/recv'); on(MERGE, 'merge'); on(COPY, 'copy');
    var plates = [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1,
      lp: [X(0) - 4.2, B, Z(c)], chips: phase });
    var ref = V.ease(V.seg(t, REF, REF + 0.6)), rows = [compRow(t), sendRow(t)];
    if (ref > 0) rows.push(aloneRow());
    var key = [['Q', 'queries', TC[0]], ['K', 'keys', TC[1]], ['V', 'values', TC[2]], ['O', 'output', TC[3]], ['O', 'partial output', TC[3], 1]];
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines, key: { alpha: V.ease(V.seg(t, 1.0, 1.6)), items: key },
      timeline: { alpha: V.ease(V.seg(t, R0 - 0.6, R0)), ms: TOTAL, rows: rows } };
  }

  var WIDE = [[30, 44, 0], [-2.0, -1, 0]];
  var CLOSE = [[23, 29, (Z(0) + Z(1)) / 2], [-1.2, -0.8, (Z(0) + Z(1)) / 2]];
  var CAM = [
    [0, WIDE[0], WIDE[1]],
    [R0 - 0.6, WIDE[0], WIDE[1]],
    [R0 + 0.8, CLOSE[0], CLOSE[1]],
    [at(ATTN[1][1]) - 0.4, CLOSE[0], CLOSE[1]],
    [at(ATTN[1][1]) + 1.0, WIDE[0], WIDE[1]],
    [END, WIDE[0], WIDE[1]]
  ];
  var BEATS = [[0, R0], [R0, at(ATTN[0][1])], [at(ATTN[0][1]), at(ATTN[3][1])], [at(ATTN[3][1]), at(TOTAL) + 0.6],
    [at(TOTAL) + 0.6, REF - 0.2], [REF - 0.2, END]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'ring', label: 'Ring attention', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
