/* LCP K/V all-gather, in the layout of tensor.js. Queries stay local on each GPU. Inside one FA4 kernel, the spare warp
 * writes each GPU's local K and V straight into peer GPUs' K/V buffers while compute warps start on local K and V right
 * away and consume each peer's K/V as soon as it arrives. Outputs stay local, with no return exchange or merge. */
(function () {
  'use strict';
  var V = window.FCPV, P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, NAME = P.NAME, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, W = P.W, X = P.X, Z = P.Z, zloc = P.zloc, zblock = P.zblock, gpuOf = P.gpuOf, hop = P.hop;

  var ATT0 = 5.0, ATTEND = 19.8, STEP = 2.6, FL = 1.4, SETTLE = 0.45, MARK = 21.0, END = 25.0;
  var AG_TOTAL = 6.2011, LCP_MS = 4.15;

  function kvSend(s, k, jj) {
    // s = 1..N-1 (remote hops); K first, then V.
    return ATT0 + 0.25 + (s - 1) * STEP + (k === 1 ? 0 : 0.45) * STEP + (jj / 4) * 0.35 * STEP;
  }
  function kvReady(s) { return s === 0 ? ATT0 : kvSend(s, 2, 3) + FL; }

  // Each GPU runs local Q against K/V chunks s=0..N-1 in arrival order.
  var WU = (ATTEND - ATT0 - SETTLE) / N;
  function tileProgress(t) {
    var f = 0;
    for (var s = 0; s < N; s++) {
      var st = Math.max(ATT0 + s * WU, kvReady(s));
      f += V.clamp((t - st) / WU, 0, 1);
    }
    return f / N;
  }

  function agBaseRow() {
    return {
      label: 'K/V all-gather',
      segs: [
        { start: 0.0, dur: 0.92, kind: 'ag', fill: 1, on: false },
        { start: 0.92, dur: 1.18, kind: 'copy', fill: 1, on: false },
        { start: 2.13, dur: 4.05, kind: 'fa4', fill: 1, on: false }
      ]
    };
  }
  function lcpRow(t) {
    return { label: 'LCP all-gather', segs: [{ start: 0, dur: LCP_MS, kind: 'fcp', fill: V.seg(t, ATT0, ATTEND), on: t >= ATT0 && t < ATTEND }] };
  }

  function scene(t) {
    var boxes = [], labels = [], lines = [], frames = [], y0 = B + DH / 2;
    var dim = 0.6 * V.ease(V.seg(t, ATTEND + 0.2, ATTEND + 0.8));
    var f = tileProgress(t);
    var qsink = 1 - V.ease(V.seg(t, ATTEND - SETTLE, ATTEND));

    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), grow = V.ease(V.seg(t, 0.2 + 0.05 * j, 0.8 + 0.05 * j));
      for (var h = 0; h < H; h++) {
        // Local Q never moves.
        boxes.push({ p: [x, y0, Z(o) + zloc(0, h, 0)], s: CELL, color: TC[0], kind: 0, alpha: 1, dim: dim, fill: Math.max(grow * qsink, 0.001) });
        // Local K and V stay on owner and are also pushed directly to each peer.
        for (var k = 1; k < 3; k++) {
          boxes.push({ p: [x, y0, Z(o) + zloc(k, h, 0)], s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dim, fill: Math.max(grow, 0.001) });
          for (var s = 1; s < N; s++) {
            var d = (o + s) % N;
            var j0 = kvSend(s, k, j % 4), fk = V.seg(t, j0, j0 + FL);
            if (fk <= 0) continue;
            var src = [x, y0, Z(o) + zloc(k, h, 0)], dst = [x, y0, Z(d) + zloc(k, h, 0)];
            var pos = fk < 1 ? hop(src, dst, B + DH + 1.15 + 0.35 * Math.abs(d - o), fk) : dst;
            var mv = fk < 1 ? Math.sin(Math.PI * fk) : 0;
            boxes.push({ p: pos, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dim, fill: 1, moving: mv });
          }
        }
        // Output grows directly on the owning GPU and settles into place.
        if (f > 0) {
          var se = V.ease(V.seg(t, ATTEND - SETTLE, ATTEND));
          var opos = P.lerp3([x, OB + DH / 2, Z(o) + zloc(0, h, 0)], [x, y0, Z(o) + zloc(0, h, 0)], se);
          boxes.push({ p: opos, s: CELL, color: TC[3], kind: 0, alpha: 1, fill: Math.max(f, 0.002) });
        }
      }
    }

    var far = X(0) - 0.85, ol = V.ease(V.seg(t, ATT0 + 0.6, ATT0 + 1.2));
    for (var bg = 0; bg < N; bg++) {
      for (var k2 = 0; k2 < 3; k2++) {
        var a2 = k2 === 0 ? 1 - V.seg(t, ATTEND - 1.0, ATTEND - 0.4) : 1;
        labels.push({ p: [far, B + DH, Z(bg) + zblock(k2)], text: NAME[k2], alpha: a2, align: 'center', size: 30, bold: true, color: TC[k2] });
      }
      labels.push({ p: [far, V.lerp(B + DH + 1.3, B + DH, V.ease(V.seg(t, ATTEND - 0.8, ATTEND - 0.2))), Z(bg) + zblock(0)], text: 'O', alpha: ol, align: 'center', size: 30, bold: true, color: TC[3] });
    }

    var plates = [], chip = t >= ATT0 && t < ATTEND ? ['LCP kernel'] : [];
    for (var c = 0; c < N; c++) {
      plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1, lp: [X(0) - 4.2, B, Z(c)], chips: chip });
    }

    var marks = [], ma = V.ease(V.seg(t, MARK, MARK + 0.6));
    if (ma > 0) marks.push({ from: LCP_MS, to: AG_TOTAL, text: 'time saved', alpha: ma });
    return {
      boxes: boxes, frames: frames, plates: plates, labels: labels, links: [], lines: lines,
      timeline: { alpha: V.ease(V.seg(t, 0.6, 1.2)), rows: [agBaseRow(), lcpRow(t)], marks: marks }
    };
  }

  var WIDE = [[30, 44, 0], [-1.2, -1, 0]], END_LOOK = [-2.2, -1, 0];
  var PAIR = [[23, 30, (Z(0) + Z(1)) / 2], [-1.4, -0.8, (Z(0) + Z(1)) / 2]];
  var CAM = [
    [0.0, WIDE[0], WIDE[1]],
    [4.4, WIDE[0], WIDE[1]],
    [5.8, PAIR[0], PAIR[1]],
    [10.8, PAIR[0], PAIR[1]],
    [12.4, WIDE[0], WIDE[1]],
    [20.0, WIDE[0], WIDE[1]],
    [21.2, WIDE[0], END_LOOK],
    [END, WIDE[0], END_LOOK]
  ];
  var BEATS = [
    [0, 5.0],
    [5.0, 9.6],
    [9.6, 15.2],
    [15.2, 20.0],
    [20.0, END]
  ];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'lcp-allgather', label: 'LCP K/V all-gather', group: 'LCP', scene: scene, cam: CAM, beats: BEATS });
})();
