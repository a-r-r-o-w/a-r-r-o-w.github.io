/* Shared layout for the Ulysses chapters. Each of Q, K, V is a tensor of S tokens (x) by H heads (z) by D numbers
 * (height), with 4 GPUs side by side in z. Hue means the tensor and nothing else; an orange edge means moving data.
 * A token keeps its x and a head keeps its place inside the tensor, so moving rows between GPUs is a move in z. */
(function () {
  'use strict';
  var V = window.FCPV;
  var N = 4, H = 8, T = 16, TQ = 4;
  var TC = ['#2563c9', '#14936b', '#8b4fc8', '#c0265e'], NAME = ['Q', 'K', 'V', 'O'];
  var CW = 1.0, QG = 0.6, RD = 0.3, GG = 0.15, TG = 0.4, DH = 0.6, B = -0.52, OB = B + DH + 0.12;
  var BLK = H * RD + 3 * GG + TG, SPAN = 7 * RD + 3 * GG + 0.24, BD = 2 * BLK + SPAN + 0.5, PITCH = BD + 0.7;
  var CELL = [0.92 / 0.88, DH / 0.88, 0.24 / 0.88];

  function X(j, gap) { return (j - 7.5) * CW + (Math.floor(j / TQ) - 1.5) * QG * (gap === undefined ? 1 : gap); }
  var W = 2 * (X(15) + 0.75);
  function Z(g) { return (1.5 - g) * PITCH; }
  function grp(h) { return Math.floor(h / (H / N)); }
  function zloc(k, h, pr) { return (1 - Math.min(k, 2)) * BLK + (3.5 - h) * RD + (1.5 - grp(h)) * GG * pr; }
  function zblock(k) { return (1 - k) * BLK; }
  function gpuOf(j) { return Math.floor(j / TQ); }
  function hop(a, b, top, k) {
    var m = V.ease(V.seg(k, 0.2, 0.8)), e = V.ease(k);
    var y = k < 0.2 ? V.lerp(a[1], top, V.ease(k / 0.2)) : k > 0.8 ? V.lerp(top, b[1], V.ease((k - 0.8) / 0.2)) : top;
    return [V.lerp(a[0], b[0], e), y, V.lerp(a[2], b[2], m)];
  }
  function lerp3(a, b, k) { return [V.lerp(a[0], b[0], k), V.lerp(a[1], b[1], k), V.lerp(a[2], b[2], k)]; }


  window.FCPT = { N: N, H: H, T: T, TQ: TQ, TC: TC, NAME: NAME, CW: CW, RD: RD, DH: DH, B: B, OB: OB, BLK: BLK, SPAN: SPAN,
    BD: BD, PITCH: PITCH, CELL: CELL, W: W, X: X, Z: Z, grp: grp, zloc: zloc, zblock: zblock, gpuOf: gpuOf, hop: hop, lerp3: lerp3 };
})();
