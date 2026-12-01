/* LCP Hybrid (Ulysses inside pairs, Pass-Q across pairs), in the layout of tensor.js.
 * Pairs (0,1) and (2,3) split heads like Ulysses while queries cross between pairs via Pass-Q — all inside one fused
 * FA4 kernel. The spare warp handles both intra-pair head exchanges and cross-pair query writes; compute warps start on
 * local data immediately and write partial outputs back to each token's owning GPU, followed by a fast merge. */
(function () {
  'use strict';
  var V = window.FCPV, P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, NAME = P.NAME, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD,
    CELL = P.CELL, W = P.W, X = P.X, Z = P.Z, zloc = P.zloc, zblock = P.zblock, gpuOf = P.gpuOf, hop = P.hop;

  var ATT0 = 5.0, STEP1 = 11.4, ATTEND = 18.2, MERGE0 = 18.6, MERGE1 = 19.6, MARK = 20.6, END = 24.8;
  var FL_PAIR = 1.4, FL_CROSS = 1.6, OFL = 1.2;
  var USP_TOTAL = 5.2525, LCP_MS = 3.68, MERGE_MS = 0.08;

  function pair(j) { return Math.floor(j / (T / 2)); }
  function half(h) { return h < H / 2 ? 0 : 1; }
  function ulyGpu(j, h) { return 2 * pair(j) + half(h); }
  function crossGpu(g) { return (g + 2) % N; }

  function uspBaseRow() {
    return {
      label: 'USP',
      segs: [
        { start: 0.0, dur: 0.81, kind: 'a2a', fill: 1, on: false },
        { start: 0.82, dur: 2.06, kind: 'fa4', fill: 1, on: false },
        { start: 2.67, dur: 2.18, kind: 'fa4', fill: 1, on: false },
        { start: 4.86, dur: 0.14, kind: 'merge', fill: 1, on: false },
        { start: 5.00, dur: 0.25, kind: 'a2a', fill: 1, on: false }
      ]
    };
  }
  function lcpRow(t) {
    return {
      label: 'LCP Hybrid',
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

    // Pair brackets during intro.
    var pa = V.ease(V.seg(t, 1.4, 2.2)) * (1 - V.ease(V.seg(t, ATT0 + 1.0, ATT0 + 1.8)));
    if (pa > 0) {
      var bx = X(T - 1) + 1.4;
      [[0, 1, 'Ulysses pair 0'], [2, 3, 'Ulysses pair 1']].forEach(function (pr) {
        var za = Z(pr[0]) + BD / 2 - 0.2, zb = Z(pr[1]) - BD / 2 + 0.2;
        lines.push({ a: [bx, B, za], b: [bx, B, zb], alpha: pa, tick: true });
        labels.push({ p: [bx + 1.4, B, (za + zb) / 2], text: pr[2], alpha: pa, align: 'center', size: 22 });
      });
    }

    for (var j = 0; j < T; j++) {
      var o = gpuOf(j), x = X(j), grow = V.ease(V.seg(t, 0.2 + 0.05 * j, 0.8 + 0.05 * j));
      for (var h = 0; h < H; h++) {
        var u = ulyGpu(j, h), cr = crossGpu(u);
        var j0 = ATT0 + 0.2 + (h % 4) * 0.25 + (j % 4) * 0.15;
        var fk = V.seg(t, j0, j0 + FL_PAIR);
        var qdone = 1 - mk;

        // K and V move inside the Ulysses pair only, then stay stationary for Pass-Q.
        for (var k = 1; k < 3; k++) {
          var src = [x, y0, Z(o) + zloc(k, h, 0)], dst = [x, y0, Z(u) + zloc(k, h, 0)];
          var pos = o === u || fk <= 0 ? src : fk < 1 ? hop(src, dst, B + DH + 1.0, fk) : dst;
          var mv = o !== u && fk > 0 && fk < 1 ? Math.sin(Math.PI * fk) : 0;
          boxes.push({ p: pos, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dim, fill: Math.max(grow, 0.001), moving: mv });
        }

        // Q moves inside the Ulysses pair first, and a copy also crosses to the other pair (Pass-Q).
        var qsrc = [x, y0, Z(o) + zloc(0, h, 0)], qdst = [x, y0, Z(u) + zloc(0, h, 0)];
        var qpos = o === u || fk <= 0 ? qsrc : fk < 1 ? hop(qsrc, qdst, B + DH + 1.0, fk) : qdst;
        var qmv = o !== u && fk > 0 && fk < 1 ? Math.sin(Math.PI * fk) : 0;
        boxes.push({ p: qpos, s: CELL, color: TC[0], kind: 0, alpha: 1, dim: dim, fill: Math.max(grow * qdone, 0.001), moving: qmv });

        var cj0 = ATT0 + 2.4 + (h % 4) * 0.25 + (j % 4) * 0.15;
        var cfk = V.seg(t, cj0, cj0 + FL_CROSS);
        var cdrop = 1 - V.ease(V.seg(t, ATTEND - 0.6, ATTEND));
        if (cfk > 0 && cdrop > 0.001) {
          var cdst = [x, y0, Z(cr) + zloc(0, h, 0)];
          var cpos = cfk < 1 ? hop(qdst, cdst, B + DH + 1.6, cfk) : cdst;
          boxes.push({ p: cpos, s: CELL, color: TC[0], kind: 0, alpha: 1, dim: dim, fill: Math.max(cdrop, 0.001), moving: cfk < 1 ? Math.sin(Math.PI * cfk) : 0 });
        }

        // Two partial outputs: step 0 on u, step 1 on crossGpu(u), both written directly back to owner o.
        var p0 = V.clamp((t - (ATT0 + 1.2)) / (STEP1 - ATT0 - 1.2), 0, 1);
        var p1 = V.clamp((t - (STEP1 - 0.6)) / (ATTEND - OFL - (STEP1 - 0.6)), 0, 1);
        [[u, p0, STEP1, 0], [cr, p1, ATTEND - OFL, 1]].forEach(function (st) {
          var comp = st[0], prog = st[1], sendAt = st[2], idx = st[3];
          if (prog <= 0) return;
          if (idx > 0 && mk >= 0.99) return;
          var stackY = OB + DH / 2 + idx * lay * (1 - mk), finalY = V.lerp(stackY, y0, mk);
          var opos = [x, OB + DH / 2, Z(comp) + zloc(0, h, 0)], omv = 0;
          if (comp === o) {
            opos = [x, finalY, Z(o) + zloc(0, h, 0)];
          } else {
            var ok = V.seg(t, sendAt, sendAt + OFL);
            if (ok > 0 && ok < 1) {
              opos = hop([x, OB + DH / 2, Z(comp) + zloc(0, h, 0)], [x, stackY, Z(o) + zloc(0, h, 0)], OB + DH + 1.3 + 0.3 * Math.abs(comp - o), ok);
              omv = Math.sin(Math.PI * ok);
            } else if (ok >= 1) {
              opos = [x, finalY, Z(o) + zloc(0, h, 0)];
            }
          }
          boxes.push({ p: opos, s: CELL, color: TC[3], kind: 0, alpha: 1, fill: Math.max(prog, 0.002), moving: omv });
        });
      }
    }

    var far = X(0) - 0.85, ol = V.ease(V.seg(t, ATT0 + 1.4, ATT0 + 2.0));
    for (var bg = 0; bg < N; bg++) {
      for (var k2 = 0; k2 < 3; k2++) {
        var a2 = k2 === 0 ? 1 - mk : 1;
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
    if (ma > 0) marks.push({ from: LCP_MS + MERGE_MS, to: USP_TOTAL, text: 'time saved', alpha: ma });
    return {
      boxes: boxes, frames: frames, plates: plates, labels: labels, links: [], lines: lines,
      timeline: { alpha: V.ease(V.seg(t, 0.6, 1.2)), rows: [uspBaseRow(), lcpRow(t)], marks: marks }
    };
  }

  var WIDE = [[30, 44, 0], [-1.2, -1, 0]], END_LOOK = [-2.2, -1, 0];
  var PAIR = [[23, 30, (Z(0) + Z(1)) / 2], [-1.4, -0.8, (Z(0) + Z(1)) / 2]];
  var CAM = [
    [0.0, WIDE[0], WIDE[1]],
    [4.4, WIDE[0], WIDE[1]],
    [5.8, PAIR[0], PAIR[1]],
    [9.4, PAIR[0], PAIR[1]],
    [11.0, WIDE[0], WIDE[1]],
    [19.6, WIDE[0], WIDE[1]],
    [20.8, WIDE[0], END_LOOK],
    [END, WIDE[0], END_LOOK]
  ];
  var BEATS = [
    [0, 5.0],
    [5.0, 9.8],
    [9.8, 15.0],
    [15.0, 19.8],
    [19.8, END]
  ];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'lcp-hybrid', label: 'LCP Hybrid', group: 'LCP', scene: scene, cam: CAM, beats: BEATS });
})();
