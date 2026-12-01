/* DeepSpeed-Ulysses (deepspeed/sequence/layer.py, DistributedAttention), in the layout of tensor.js.
 * The sequence is split by tokens over the GPUs. For Q, then K, then V: a copy kernel packs each GPU's rows by the
 * GPU that computes their head, and an all-to-all sends them there. FlashAttention-4 then runs on H/4 heads per GPU
 * over all S tokens, and O goes back with one more all-to-all and one more copy. */
(function () {
  'use strict';
  var V = window.FCPV;
  var P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, NAME = P.NAME, RD = P.RD, DH = P.DH, B = P.B, OB = P.OB, BLK = P.BLK, SPAN = P.SPAN,
    BD = P.BD, CELL = P.CELL, W = P.W, X = P.X, Z = P.Z, grp = P.grp, zloc = P.zloc, zblock = P.zblock, gpuOf = P.gpuOf, hop = P.hop;

  var GROW = [0.2, 1.6], LIFT = [3.4, 4.0], WIDE = [4.0, 4.6], NARROW = [5.5, 6.0], DROP = [6.0, 6.5];
  var GAP = [6.6, 7.3], SLIDE = [7.3, 8.9];
  var J0 = 1, LINKS = [9.8, 11.4], LINKS_OUT = [12.0, 12.4];
  var PAIRS = [12.6, 13.4], TARGET = [13.4, 14.2], CLOSE = [23.0, 23.6];
  var L = [{ copy: [16.2, 16.9], fly: [17.0, 19.0] }, { copy: [19.3, 19.7], fly: [19.8, 21.0] }, { copy: [21.2, 21.6], fly: [21.7, 22.9] }];
  var ATT = [23.9, 26.9], OFLY = [27.0, 29.0], OCOPY = [29.1, 29.8], END = 35;
  var DCELL = { j: 13, h: 0 };

  var KW = [L[0].copy, L[0].fly, L[1].copy, L[1].fly, L[2].copy, L[2].fly, ATT, OFLY, OCOPY];
  var DS_SEG = [[0.0000, 0.1087], [0.1110, 0.1644], [0.2783, 0.1086], [0.3895, 0.1539], [0.5466, 0.1084],
    [0.6581, 0.1616], [0.8305, 3.6438], [4.4786, 0.1866], [4.6703, 0.1045]];
  var DS_KIND = ['copy', 'a2a', 'copy', 'a2a', 'copy', 'a2a', 'fa4', 'a2a', 'copy'];
  function dsRow(t) {
    return { label: 'DeepSpeed-Ulysses', segs: DS_SEG.map(function (sg, i) {
      return { start: sg[0], dur: sg[1], kind: DS_KIND[i], fill: t === null ? 1 : V.seg(t, KW[i][0], KW[i][1]),
        on: t !== null && t >= KW[i][0] && t < KW[i][1] };
    }) };
  }

  function scene(t) { return t < END ? dsScene(t) : variant(t); }

  function dsScene(t) {
    var boxes = [], labels = [], links = [], lines = [], frames = [];
    var gap = V.ease(V.seg(t, GAP[0], GAP[1])), slide = V.ease(V.seg(t, SLIDE[0], SLIDE[1]));
    var pr = V.ease(V.seg(t, PAIRS[0], PAIRS[1])) * (1 - V.ease(V.seg(t, CLOSE[0], CLOSE[1])));
    var lift = V.ease(V.seg(t, LIFT[0], LIFT[1])) * (1 - V.ease(V.seg(t, DROP[0], DROP[1])));
    var wide = V.ease(V.seg(t, WIDE[0], WIDE[1])) * (1 - V.ease(V.seg(t, NARROW[0], NARROW[1])));
    var dim = 0.6 * V.seg(t, ATT[1] - 0.6, ATT[1]), sink = 1 - V.ease(V.seg(t, OFLY[0], OFLY[0] + 0.9));
    var y0 = B + DH / 2, att = t >= ATT[0] && t < ATT[1];

    for (var j = 0; j < T; j++) {
      var g = gpuOf(j), grow = V.ease(V.seg(t, GROW[0] + 0.05 * j, GROW[0] + 0.05 * j + 0.6)), x = X(j, gap);
      for (var h = 0; h < H; h++) {
        var p = grp(h);
        for (var k = 0; k < 3; k++) {
          var s = L[k], z = Z(g) * slide + zloc(k, h, pr), pos = [x, y0, z], mv = 0;
          var up = V.ease(V.seg(t, s.copy[0], s.copy[1]));
          if (up > 0) { pos = [x, y0 + 0.5 * up, z]; mv = Math.sin(Math.PI * up); }
          var fk = V.seg(t, s.fly[0] + V.hash(j * 8 + h + 31 * k) * 0.3, s.fly[1]);
          if (fk > 0) {
            var dz = Z(p) + zloc(k, h, pr);
            pos = p === g ? [x, V.lerp(y0 + 0.5, y0, V.ease(fk)), dz] : hop([x, y0 + 0.5, z], [x, y0, dz], B + DH + 1.3 + 0.35 * Math.abs(p - g), fk);
            mv = Math.sin(Math.PI * fk);
          }
          if (k === 0 && j === J0 && h === 0) mv = Math.max(mv, V.seg(t, LINKS[0] - 0.4, LINKS[0]) * (1 - V.seg(t, LINKS_OUT[0], LINKS_OUT[1])));
          if (k === 0 && j === DCELL.j && h === DCELL.h && lift > 0) {
            var cy = y0 + 2.6 * lift, sh = DH / 8, step = V.lerp(sh, sh + 0.09, wide);
            for (var d = 0; d < 8; d++) boxes.push({ p: [x, cy + (d - 3.5) * step, pos[2]], s: [CELL[0], sh / 0.88 * 0.9, CELL[2]], color: TC[0], kind: 0, alpha: 1, moving: lift });
            var da = V.ease(V.seg(t, WIDE[1] - 0.2, WIDE[1] + 0.3)) * (1 - V.seg(t, NARROW[0] - 0.3, NARROW[0])), bz = pos[2] + 0.45;
            lines.push({ a: [x, cy - 4 * step, bz], b: [x, cy + 4 * step, bz], alpha: da, tick: true });
            labels.push({ p: [x, cy + 0.08, bz + 0.35], text: 'D head dim', alpha: da, align: 'right', size: 30, color: 'ink', bold: true });
            continue;
          }
          boxes.push({ p: pos, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dim, fill: Math.max(grow * (t >= OFLY[0] ? sink : 1), 0.001), moving: mv });
        }
        if (t >= ATT[0]) {
          var oz = Z(p) + zloc(0, h, pr), made = [x, OB + DH / 2, oz], opos = made, om = 0;
          var ofk = V.seg(t, OFLY[0] + V.hash(h * 16 + j + 71) * 0.3, OFLY[1]);
          if (ofk > 0) {
            var back = [x, OB + DH / 2, Z(g) + zloc(0, h, pr)];
            opos = p === g ? made : hop(made, back, OB + DH + 1.2 + 0.35 * Math.abs(p - g), ofk);
            om = Math.sin(Math.PI * ofk);
          }
          var oc = V.ease(V.seg(t, OCOPY[0], OCOPY[1]));
          if (oc > 0) { opos = [x, V.lerp(OB + DH / 2, y0, oc), Z(g) + zloc(0, h, pr)]; om = Math.sin(Math.PI * oc); }
          boxes.push({ p: opos, s: CELL, color: TC[3], kind: 0, moving: om, alpha: 1, fill: Math.max(V.seg(t, ATT[0], ATT[1]), 0.002) });
        }
      }
    }

    // Names on every tensor, at the far end of the token axis.
    var na = V.ease(V.seg(t, 1.0, 1.6)), far = X(0, gap) - 0.85;
    for (var bg = 0; bg < N; bg++) {
      for (var k2 = 0; k2 < 3; k2++) {
        var a2 = (bg === 0 ? na : V.ease(V.seg(t, SLIDE[1] - 0.4, SLIDE[1]))) * (t >= OFLY[0] ? sink : 1);
        labels.push({ p: [far, B + DH, Z(bg) * slide + zblock(k2)], text: NAME[k2], alpha: a2, align: 'center', size: 30, bold: true, color: TC[k2] });
      }
      if (t >= ATT[0]) labels.push({ p: [far - 0.5, V.lerp(OB + DH + 0.5, B + DH, V.ease(V.seg(t, OCOPY[0], OCOPY[1]))), Z(bg) + zblock(0)], text: 'O', alpha: V.ease(V.seg(t, ATT[0] + 0.3, ATT[0] + 0.8)), align: 'center', size: 30, bold: true, color: TC[3] });
    }
    var ha = V.ease(V.seg(t, 2.0, 2.6)) * (1 - V.seg(t, GAP[0] - 0.4, GAP[0])), sa = V.ease(V.seg(t, 2.5, 3.1)) * (1 - V.seg(t, GAP[0] - 0.4, GAP[0]));
    var ze = zblock(0) + SPAN / 2 + 0.3, xn = X(15, gap) + 0.8;
    lines.push({ a: [X(0, gap) - 0.46, B, ze], b: [X(15, gap) + 0.46, B, ze], alpha: sa, tick: true });
    labels.push({ p: [X(8, gap), B, ze + 0.5], text: 'S tokens', alpha: sa, align: 'right', size: 30, color: 'ink', bold: true });
    lines.push({ a: [xn, B, zblock(0) + SPAN / 2], b: [xn, B, zblock(0) - SPAN / 2], alpha: ha, tick: true });
    labels.push({ p: [xn + 0.9, B, zblock(0)], text: 'H heads', alpha: ha, align: 'center', size: 30, color: 'ink', bold: true });

    var la = V.ease(V.seg(t, LINKS[0] - 0.3, LINKS[0])) * (1 - V.seg(t, LINKS_OUT[0], LINKS_OUT[1]));
    for (var n = 0; n < T; n++) {
      if (n === J0) continue;
      var lk = (LINKS[1] - LINKS[0]) * n / T, a = V.ease(V.seg(t, LINKS[0] + lk, LINKS[0] + lk + 0.4)) * la;
      links.push({ a: [X(J0), B + DH, Z(0) + zloc(0, 0, 0)], b: [X(n), B + DH, Z(gpuOf(n)) + zloc(1, 0, 0)], alpha: a, color: 'ink', solid: true, lift: 40 });
    }

    var ta = V.ease(V.seg(t, TARGET[0], TARGET[1])) * (1 - V.ease(V.seg(t, CLOSE[0], CLOSE[1])));
    for (var q = 0; q < N; q++) {
      for (var k3 = 0; k3 < 3; k3++) {
        var zc = Z(q) + (zloc(k3, 2 * q, pr) + zloc(k3, 2 * q + 1, pr)) / 2;
        frames.push({ c: [0, B - 0.03, zc], s: [W - 0.4, 0.03, 2 * RD + 0.1], alpha: ta, fill: 0.16, board: true, color: '#0f1b33' });
      }
      labels.push({ p: [X(15) + 1.05, B, Z(q)], text: 'H/4 heads, all S tokens', alpha: ta, align: 'center', size: 24, color: 'ink' });
    }

    var phase = null;
    L.forEach(function (s) {
      if (t >= s.copy[0] && t < s.copy[1]) phase = 'copy';
      if (t >= s.fly[0] && t < s.fly[1]) phase = 'all-to-all';
    });
    if (att) phase = 'FlashAttention';
    if (t >= OFLY[0] && t < OFLY[1]) phase = 'all-to-all';
    if (t >= OCOPY[0] && t < OCOPY[1]) phase = 'copy';

    var pa = V.ease(V.seg(t, GAP[0], GAP[1] + 0.4)), plates = [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: pa,
      lp: [X(0) - 4.2, B, Z(c)], chips: phase ? [phase] : [] });

    var marks = [], ma = V.ease(V.seg(t, 31.2, 31.8));
    if (ma > 0) {
      marks.push({ from: 0, to: 0.8305, text: 'moving data', alpha: ma });
      marks.push({ from: 4.4786, to: 4.7749, text: 'moving data', alpha: ma });
    }
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, lines: lines,
      timeline: { alpha: V.ease(V.seg(t, 15.6, 16.2)), rows: [dsRow(t)], marks: marks } };
  }

  // Two short beats after the chapter: the trade as copy-engine Ulysses and ParallelKittens Ulysses run it, from their
  // own scenes (ceuly.js, pkuly.js). Cells regrow for GROWD, then the Q, K and V trades play over TRADE.
  var GROWD = 1.2, TRADE = 3.0, VD = GROWD + TRADE, VARS = ['ce', 'pk'];
  function variant(t) {
    var i = Math.min(Math.floor((t - END) / VD), VARS.length - 1), u = t - END - i * VD, m = window.FCPU[VARS[i]];
    var tt = u < GROWD ? 0.2 + 1.4 * u / GROWD : m.start + (m.end - m.start) * Math.min((u - GROWD) / TRADE, 1);
    var r = m.scene(tt);
    r.key.alpha = 1;
    r.timeline = { alpha: 1, ms: m.ms, rows: m.rows() };
    return r;
  }

  var WIDE_CAM = [[30, 44, 0], [-0.5, -1, 0]];
  var CAM = [
    [0.0, [24, 15, 19], [0.0, -2.4, 0.5]],
    [3.2, [17, 11.5, 14], [3.5, -1.2, 1.0]],
    [6.2, [24, 15, 19], [0.0, -2.4, 0.5]],
    [9.2, WIDE_CAM[0], WIDE_CAM[1]],
    [16.0, [30, 44, -3], WIDE_CAM[1]],
    [23.5, [30, 44, 3], WIDE_CAM[1]],
    [30.5, WIDE_CAM[0], WIDE_CAM[1]],
    [END, WIDE_CAM[0], WIDE_CAM[1]],
    [END + 0.8, WIDE_CAM[0], [-2.0, -1, 0]],
    [END + 2 * VD, WIDE_CAM[0], [-2.0, -1, 0]]
  ];
  var BEATS = [[0, 9.2], [9.2, 12.4], [12.4, 15.6], [15.6, 23.6], [23.6, 30.6], [30.6, END], [END, END + VD], [END + VD, END + 2 * VD]];
  window.FCP3D = { dsRow: dsRow };
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'deepspeed-ulysses', label: 'Ulysses', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
