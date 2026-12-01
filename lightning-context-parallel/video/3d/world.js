/* Shared world for the Ulysses chapters. The attention input lies flat: x along tokens, z along heads.
 * One tile is one block of tokens of one head: three plates, Q on top, then K, then V; each holds D values per token.
 * 4 GPUs, 8 heads, 4 token blocks per GPU. GPU p computes heads 2p and 2p + 1; their colours share a hue.
 * Each GPU's floor has two regions. Front (z = ZF + h): its own tokens with all heads. Back (z = 2g + a): the two
 * heads it computes for all tokens, rows ordered by token chunk g, then local head a, as in DeepSpeed's layout. */
(function () {
  'use strict';
  var N = 4, H = 8, HL = 2, B = 4;
  var HUE = [['#1d5fa8', '#6e9bd8'], ['#5b50b8', '#9a92e3'], ['#a3338f', '#d679c4'], ['#0f766e', '#4fb0a5']];
  var ZF = 10, LIFT = 2.4;
  var LY = [0.64, 0.38, 0.12], OY = 1.0;
  var GX = function (g) { return (g - 1.5) * 6; };

  window.FCPW = {
    N: N, H: H, HL: HL, B: B, ZF: ZF, LIFT: LIFT, LY: LY, OY: OY, GX: GX,
    color: function (h) { return HUE[Math.floor(h / HL)][h % HL]; },
    owner: function (h) { return Math.floor(h / HL); },
    whole: function (T, h, y) { return [T - 7.5, y, ZF + h]; },
    front: function (g, j, h, y) { return [GX(g) + j - 1.5, y, ZF + h]; },
    back: function (p, g, a, j, y) { return [GX(p) + j - 1.5, y, g * HL + a]; },
    // A piece grouped for (or received from) GPU p sits apart from its neighbours along z.
    grouped: function (g, j, h, y) { return [GX(g) + j - 1.5, y, ZF + h + (Math.floor(h / HL) - 1.5) * 0.9]; },
    PLATE: [1, 0.26, 1], OPLATE: [1, 0.34, 1],
    plates: function (alpha) {
      var out = [];
      for (var p = 0; p < N; p++) out.push({ x: GX(p), w: 5.2, z0: -1.0, z1: ZF + H + 0.4, label: 'GPU ' + p, alpha: alpha, chips: [] });
      return out;
    },
    regions: function (alpha) {
      var out = [];
      for (var p = 0; p < N; p++) {
        out.push({ c: [GX(p), -0.5, ZF + H / 2 - 0.5], s: [4.5, 0.02, H + 0.5], alpha: alpha, board: true });
        out.push({ c: [GX(p), -0.5, H / 2 - 0.5], s: [4.5, 0.02, H + 0.5], alpha: alpha, board: true });
      }
      return out;
    },
    regionLabels: function (alpha) {
      return [
        { p: [GX(3) + 2.9, -0.4, ZF + H / 2], text: 'own tokens, all heads', alpha: alpha, align: 'left' },
        { p: [GX(3) + 2.9, -0.4, H / 2 - 0.5], text: 'all tokens, 2 heads', alpha: alpha, align: 'left' }
      ];
    },
    lerp3: function (a, b, k) { return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k]; },
    // Up to the lane, across, down into the slot.
    arc: function (a, b, top, k) {
      var V = window.FCPV, m = V.ease(V.seg(k, 0.12, 0.88));
      var y = k < 0.12 ? V.lerp(a[1], top, V.ease(k / 0.12)) : k > 0.88 ? V.lerp(top, b[1], V.ease((k - 0.88) / 0.12)) : top;
      return [V.lerp(a[0], b[0], m), y, V.lerp(a[2], b[2], m)];
    }
  };
})();
