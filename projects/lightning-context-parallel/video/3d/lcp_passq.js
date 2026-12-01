/* LCP Pass-Q, in the layout of tensor.js. K and V stay stationary on each GPU. Inside one FA4 kernel, the spare warp
 * writes each GPU's local Q straight into peer GPUs while compute warps start immediately on local Q against local K/V.
 * As remote Q arrives, compute warps run it against local K/V and write partial outputs directly back to the owning GPU,
 * followed by a fast merge. */
(function () {
  'use strict';
  var V = window.FCPV, P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, NAME = P.NAME, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, W = P.W, X = P.X, Z = P.Z, zloc = P.zloc, zblock = P.zblock, gpuOf = P.gpuOf, hop = P.hop;

  var ATT0 = 5.0, ATTEND = 18.6, MERGE0 = 19.0, MERGE1 = 20.0, MARK = 21.0, END = 25.2;
  var STEP = 2.6, FL = 1.25, OFL = 1.1;
  var PQ_TOTAL = 5.7863, LCP_MS = 3.92, MERGE_MS = 0.08;

  function qSend(s, jj) { return ATT0 + 0.25 + (s - 1) * STEP + (jj / 4) * 0.4 * STEP; }
  function qReady(s) { return s === 0 ? ATT0 : qSend(s, 3) + FL; }
  var WU = (ATTEND - ATT0 - OFL) / N;

  function pqBaseRow() {
    return {
      label: 'Pass-Q',
      segs: [
        { start: 0.0, dur: 1.40, kind: 'fa4', fill: 1, on: false },
        { start: 1.41, dur: 1.37, kind: 'fa4', fill: 1, on: false },
        { start: 2.78, dur: 1.39, kind: 'fa4', fill: 1, on: false },
        { start: 4.17, dur: 0.94, kind: 'fa4', fill: 1, on: false },
        { start: 5.13, dur: 0.58, kind: 'a2a', fill: 1, on: false },
        { start: 5.71, dur: 0.08, kind: 'merge', fill: 1, on: false }
      ]
    };
  }
  function lcpRow(t) {
    return {
      label: 'LCP Pass-Q',
      segs: [
        { start: 0, dur: LCP_MS, kind: 'fcp', fill: V.seg(t, ATT0, ATTEND), on: t >= ATT0 && t < ATTEND },
        { start: LCP_MS, dur: MERGE_MS, kind: 'merge', fill: V.seg(t, MERGE0, MERGE1), on: t >= MERGE0 && t < MERGE1 }
      ]
    };
  }

  function scene(t) {
    var boxes = [], labels = [], lines = [], frames = [], y0 = B + DH / 2, lay = DH + 0.10;
    var dim = 0.6 * V.ease(V.seg(t, MERGE1 + 0.2, MERGE1 + 0.8));
    var mk = V.ease(V.seg(t, MERGE0, MERGE1));

    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), grow = V.ease(V.seg(t, 0.2 + 0.05 * j, 0.8 + 0.05 * j));
      for (var h = 0; h < H; h++) {
        // K and V never move.
        for (var k = 1; k < 3; k++) {
          boxes.push({ p: [x, y0, Z(o) + zloc(k, h, 0)], s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dim, fill: Math.max(grow, 0.001) });
        }
        // Local Q sits on owner until merged output replaces it.
        var qdone = 1 - V.ease(V.seg(t, MERGE0, MERGE1));
        boxes.push({ p: [x, y0, Z(o) + zloc(0, h, 0)], s: CELL, color: TC[0], kind: 0, alpha: 1, dim: dim, fill: Math.max(grow * qdone, 0.001) });

        // Copies of Q pushed to each peer GPU s=1..N-1.
        for (var s = 1; s < N; s++) {
          var d = (o + s) % N;
          var j0 = qSend(s, j % 4), fk = V.seg(t, j0, j0 + FL);
          var st = Math.max(ATT0 + s * WU, qReady(s)), en = st + WU;
          var drop = 1 - V.ease(V.seg(t, en, en + 0.35));
          if (fk <= 0 || drop <= 0.001) continue;
          var src = [x, y0, Z(o) + zloc(0, h, 0)], dst = [x, y0, Z(d) + zloc(0, h, 0)];
          var pos = fk < 1 ? hop(src, dst, B + DH + 1.15 + 0.35 * Math.abs(d - o), fk) : dst;
          var mv = fk < 1 ? Math.sin(Math.PI * fk) : 0;
          boxes.push({ p: pos, s: CELL, color: TC[0], kind: 0, alpha: 1, dim: dim, fill: Math.max(drop, 0.001), moving: mv });
        }

        // Partial outputs from each step s=0..N-1, written straight back to owning GPU o and merged.
        for (var s2 = 0; s2 < N; s2++) {
          var comp = (o + s2) % N;
          var st2 = Math.max(ATT0 + s2 * WU, qReady(s2)), en2 = st2 + WU;
          var prog = V.clamp((t - st2) / WU, 0, 1);
          if (prog <= 0) continue;
          var stackY = OB + DH / 2 + s2 * lay * (1 - mk);
          var finalY = V.lerp(stackY, y0, mk);
          var pos2 = [x, OB + DH / 2, Z(comp) + zloc(0, h, 0)], mv2 = 0;
          if (comp === o) {
            pos2 = [x, finalY, Z(o) + zloc(0, h, 0)];
          } else {
            var ok = V.seg(t, en2, en2 + OFL);
            if (ok > 0 && ok < 1) {
              pos2 = hop([x, OB + DH / 2, Z(comp) + zloc(0, h, 0)], [x, stackY, Z(o) + zloc(0, h, 0)], OB + DH + 1.2 + 0.3 * Math.abs(comp - o), ok);
              mv2 = Math.sin(Math.PI * ok);
            } else if (ok >= 1) {
              pos2 = [x, finalY, Z(o) + zloc(0, h, 0)];
            }
          }
          if (s2 > 0 && mk >= 0.99) continue;
          boxes.push({ p: pos2, s: CELL, color: TC[3], kind: 0, alpha: 1, fill: Math.max(prog, 0.002), moving: mv2 });
        }
      }
    }

    var far = X(0) - 0.85, ol = V.ease(V.seg(t, ATT0 + 0.6, ATT0 + 1.2));
    for (var bg = 0; bg < N; bg++) {
      for (var k2 = 0; k2 < 3; k2++) {
        var a2 = k2 === 0 ? 1 - V.seg(t, MERGE0, MERGE1) : 1;
        labels.push({ p: [far, B + DH, Z(bg) + zblock(k2)], text: NAME[k2], alpha: a2, align: 'center', size: 30, bold: true, color: TC[k2] });
      }
      labels.push({ p: [far, V.lerp(B + DH + 1.3, B + DH, mk), Z(bg) + zblock(0)], text: 'O', alpha: ol, align: 'center', size: 30, bold: true, color: TC[3] });
    }

    var chip = t >= ATT0 && t < ATTEND ? ['LCP kernel'] : t >= MERGE0 && t < MERGE1 ? ['merge'] : [];
    var plates = [];
    for (var c = 0; c < N; c++) {
      plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1, lp: [X(0) - 4.2, B, Z(c)], chips: chip });
    }

    var marks = [], ma = V.ease(V.seg(t, MARK, MARK + 0.6));
    if (ma > 0) marks.push({ from: LCP_MS + MERGE_MS, to: PQ_TOTAL, text: 'time saved', alpha: ma });
    return {
      boxes: boxes, frames: frames, plates: plates, labels: labels, links: [], lines: lines,
      timeline: { alpha: V.ease(V.seg(t, 0.6, 1.2)), rows: [pqBaseRow(), lcpRow(t)], marks: marks }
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
    [9.6, 15.0],
    [15.0, 20.2],
    [20.2, END]
  ];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'lcp-passq', label: 'LCP Pass-Q', group: 'LCP', scene: scene, cam: CAM, beats: BEATS });
})();
