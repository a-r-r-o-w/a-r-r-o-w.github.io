/* DeepSpeed-Ulysses (deepspeed/sequence/layer.py, DistributedAttention) in the world of world.js.
 * For Q, then K, then V: a copy kernel groups the plates of each GPU into four pieces of two heads, and an
 * all-to-all sends piece p to GPU p, into the rows of its source's token chunk. FlashAttention-4 then runs on each
 * GPU over K/V chunks 3, 2, 1, 0, filling O. O goes back: an all-to-all into pieces by source, then a copy into the
 * front layout. Plates that are read leave a faint ghost: the source stays in memory. */
(function () {
  'use strict';
  var V = window.FCPV, W = window.FCPW;
  var N = W.N, H = W.H, HL = W.HL, B = W.B;

  var SPLIT = [1.5, 3.5];
  var L = [
    { lift: [4.0, 4.7], copy: [4.8, 6.0], fly: [6.2, 6.2 + 0.8 + 1.6], stagger: 0.8, flight: 1.6 },
    { lift: [9.6, 10.0], copy: [10.0, 10.6], fly: [10.7, 10.7 + 0.4 + 0.9], stagger: 0.4, flight: 0.9 },
    { lift: [12.4, 12.8], copy: [12.8, 13.4], fly: [13.5, 13.5 + 0.4 + 0.9], stagger: 0.4, flight: 0.9 }
  ];
  var ATT = [15.8, 20.2], FA4_ORDER = [3, 2, 1, 0], STEP = (ATT[1] - ATT[0]) / N;
  var BACK_OUT = [20.4, 21.0];
  var O = { fly: [20.8, 20.8 + 0.8 + 1.5], stagger: 0.8, flight: 1.5, copy: [24.0, 25.0], land: [25.2, 26.0] };
  var END = 29;

  var KW = [L[0].copy, L[0].fly, L[1].copy, L[1].fly, L[2].copy, L[2].fly, ATT, O.fly, O.copy];
  var DS_SEG = [[0.0000, 0.1087], [0.1110, 0.1644], [0.2783, 0.1086], [0.3895, 0.1539], [0.5466, 0.1084],
    [0.6581, 0.1616], [0.8305, 3.6438], [4.4786, 0.1866], [4.6703, 0.1045]];
  var DS_KIND = ['copy', 'a2a', 'copy', 'a2a', 'copy', 'a2a', 'fa4', 'a2a', 'copy'];
  function dsRow(t) {
    return { label: 'DeepSpeed-Ulysses', segs: DS_SEG.map(function (sg, i) {
      return { start: sg[0], dur: sg[1], kind: DS_KIND[i], fill: t === null ? 1 : V.seg(t, KW[i][0], KW[i][1]), on: t !== null && t >= KW[i][0] && t < KW[i][1] };
    }) };
  }
  function chunkAt(t) { return t >= ATT[0] && t < ATT[1] ? FA4_ORDER[Math.floor((t - ATT[0]) / STEP)] : -1; }

  function scene(t) {
    var boxes = [], fadeIn = V.ease(V.seg(t, 0, 0.8)), c = chunkAt(t);
    for (var g = 0; g < N; g++) for (var j = 0; j < B; j++) for (var h = 0; h < H; h++) {
      var p = W.owner(h), a = h % HL, col = W.color(h);
      for (var k = 0; k < 3; k++) {
        var s = L[k], y = W.LY[k];
        var sp = V.ease(V.seg(t, SPLIT[0] + 0.1 * g, SPLIT[1] - 0.1 * (3 - g)));
        var home = W.front(g, j, h, y), pos = W.lerp3(W.whole(4 * g + j, h, y), home, sp), moving = false, alpha = fadeIn;
        if (t >= s.lift[0]) boxes.push({ p: home, s: W.PLATE, color: col, kind: k, alpha: 0.13, ghost: true });
        var up = W.front(g, j, h, W.LIFT), grp = W.grouped(g, j, h, W.LIFT), dest = W.back(p, g, a, j, y);
        var r = V.ease(V.seg(t, s.lift[0], s.lift[1]));
        if (r > 0) { pos = W.lerp3(home, up, r); moving = r < 1; }
        var cp = V.ease(V.seg(t, s.copy[0], s.copy[1]));
        if (cp > 0) { pos = W.lerp3(up, grp, cp); moving = cp < 1; }
        var f0 = s.fly[0] + V.hash(g * 8 + h + 31 * k) * s.stagger, fk = V.seg(t, f0, f0 + s.flight);
        if (fk > 0) { pos = W.arc(grp, dest, W.LIFT + 1.3 + 0.45 * p, fk); moving = fk < 1; }
        if (k > 0 && g === c) moving = true;
        if (t >= BACK_OUT[0]) alpha = 1 - V.seg(t, BACK_OUT[0], BACK_OUT[1]);
        boxes.push({ p: pos, s: W.PLATE, color: col, kind: k, moving: moving, alpha: alpha });
      }
      // O for head h of chunk g: made on GPU p, returned to GPU g.
      if (t >= ATT[0]) {
        var made = W.back(p, g, a, j, W.OY), ogrp = W.grouped(g, j, h, W.LIFT), oup = W.front(g, j, h, W.LIFT);
        var ohome = W.front(g, j, h, W.OY), opos = made, om = t < ATT[1];
        var of0 = O.fly[0] + V.hash(h * 4 + g + 71) * O.stagger, ofk = V.seg(t, of0, of0 + O.flight);
        if (ofk > 0) { opos = W.arc(made, ogrp, W.LIFT + 1.3 + 0.45 * g, ofk); om = ofk < 1; }
        var oc = V.ease(V.seg(t, O.copy[0], O.copy[1]));
        if (oc > 0) { opos = W.lerp3(ogrp, oup, oc); om = oc < 1; }
        var ol = V.ease(V.seg(t, O.land[0], O.land[1]));
        if (ol > 0) { opos = W.lerp3(oup, ohome, ol); om = ol < 1; }
        boxes.push({ p: opos, s: W.OPLATE, color: col, kind: 3, moving: om, alpha: 1, fill: V.seg(t, ATT[0], ATT[1]) });
      }
    }

    var phase = null;
    L.forEach(function (s) {
      if (t >= s.copy[0] && t < s.copy[1]) phase = 'copy';
      if (t >= s.fly[0] && t < s.fly[1]) phase = 'all-to-all';
    });
    if (t >= ATT[0] && t < ATT[1]) phase = 'FA4';
    if (t >= O.fly[0] && t < O.fly[1]) phase = 'all-to-all';
    if (t >= O.copy[0] && t < O.copy[1]) phase = 'copy';
    var plateA = V.ease(V.seg(t, SPLIT[0] + 0.5, SPLIT[1]));
    var plates = W.plates(plateA);
    plates.forEach(function (pl) { pl.chips = phase ? [phase] : []; });

    var labels = [], la = V.ease(V.seg(t, 0.3, 0.9)) * (1 - V.seg(t, SPLIT[0], SPLIT[0] + 0.4));
    if (la > 0) {
      labels.push({ p: [0, -0.2, W.ZF + H + 0.8], text: 'tokens \u2192', alpha: la, align: 'center' });
      labels.push({ p: [8.6, 0.2, W.ZF + H / 2], text: 'heads \u2193', alpha: la, align: 'left' });
      labels.push({ p: [-8.4, 0.4, W.ZF + H / 2], text: 'Q, K, V stacked', alpha: la, align: 'right' });
    }
    labels = labels.concat(W.regionLabels(plateA));
    return { boxes: boxes, frames: W.regions(plateA), plates: plates, labels: labels,
      timeline: { alpha: V.ease(V.seg(t, 3.6, 4.2)), rows: [dsRow(t)] } };
  }

  var CAM = [
    [0.0, [-3, 21, 33], [0, 0, 13.6]],
    [1.5, [-2, 21, 33], [0, 0, 13.6]],
    [3.6, [0, 39, 41], [0, 0, 9.8]],
    [9.0, [4, 40, 41], [0, 0.6, 9.8]],
    [15.0, [-3, 39, 41], [0, 0.4, 9.8]],
    [16.5, [-2, 30, 25], [0, 0, 4.4]],
    [20.2, [2, 30, 25], [0, 0, 4.4]],
    [22.0, [3, 40, 41], [0, 0.6, 9.8]],
    [29.0, [0, 39, 41], [0, 0, 9.8]]
  ];
  var BEATS = [[0.8, 1.5], [1.5, 3.5], [3.5, 9.3], [9.3, 15.2], [15.2, 20.3], [20.3, 26.2], [26.2, END]];
  window.FCP3D = { dsRow: dsRow };
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'deepspeed-ulysses', label: 'DeepSpeed-Ulysses', group: 'Prior methods',
    scene: scene, cam: CAM, beats: BEATS });
})();
