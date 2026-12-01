/* 3D scene for fused Ulysses in FCP (fcp/kernel.py), same cube world as scene3d.js.
 * Each GPU has four regions. Below, left: its input, own tokens with all heads (rows are heads), read in place.
 * Above, left: the head it computes over all tokens (rows are token chunks). Above, right: O for that head.
 * Below, right: its output, own tokens with all heads.
 * One kernel. The spare warp of GPU g sends, for step s = 0 .. 3, to peer (g - s) mod 4: Q, then K, then V of that
 * peer's head. Step 0 is the copy into its own buffer. A query tile (one row of Q) starts once its Q lands and reads
 * K/V chunks from its own GPU's chunk upward, waiting for each chunk to land. A finished O row is stored into the
 * owner's output. */
(function () {
  'use strict';

  var V = window.FCPV, HEAD = window.FCP3D.HEAD;
  var N = 4, KIND = ['Q', 'K', 'V'];
  var GX = function (g) { return (g - 1.5) * 10.6; };
  var LX = function (g) { return GX(g) - 2.6; }, RX = function (g) { return GX(g) + 2.6; };
  var UP = 6.0, DZ = 1.6, ZF = 4.9;
  var LZ = function (k) { return (2 - k) * DZ; };

  var SPLIT = [0.9, 2.6], FRAMES = [2.4, 3.2];
  var U0 = 4.0, GAP = 0.5, FLIGHT = 1.0, LOCAL = 0.6, CHUNK = 1.4, OUT_FLIGHT = 1.0;
  var SEND = [], ARRIVE = [], TILE = [], U_DONE = 0;
  (function () {
    for (var g = 0; g < N; g++) {
      ARRIVE[g] = [];
      for (var s = 0; s < N; s++) {
        var peer = (g - s + N) % N;
        ARRIVE[g][peer] = [];
        for (var k = 0; k < 3; k++) {
          var start = U0 + (3 * s + k) * GAP, dur = s === 0 ? LOCAL : FLIGHT;
          SEND.push({ g: g, h: peer, k: k, start: start, dur: dur });
          ARRIVE[g][peer][k] = start + dur;
        }
      }
    }
    // Tile g on GPU h: Q rows from GPU g; K/V chunks h, h + 1, ... each once its K and V from that GPU landed.
    for (var h = 0; h < N; h++) {
      TILE[h] = [];
      for (var g2 = 0; g2 < N; g2++) {
        var steps = [], tt = ARRIVE[g2][h][0];
        for (var i = 0; i < N; i++) {
          var r = (h + i) % N, st = Math.max(tt, ARRIVE[r][h][1], ARRIVE[r][h][2]);
          steps.push({ start: st, end: st + CHUNK });
          tt = st + CHUNK;
        }
        var out = g2 === h ? LOCAL : OUT_FLIGHT;
        TILE[h][g2] = { q: ARRIVE[g2][h][0], steps: steps, end: tt, out: [tt, tt + out] };
        U_DONE = Math.max(U_DONE, tt + out);
      }
    }
  })();
  var END = U_DONE + 3.6;
  var FCP_MS = 4.0003;

  function lerp3(a, b, k) { return [V.lerp(a[0], b[0], k), V.lerp(a[1], b[1], k), V.lerp(a[2], b[2], k)]; }
  // Pull out toward the viewer, travel, push into the slot.
  function travel(a, b, k) {
    var z = k < 0.2 ? V.lerp(a[2], ZF, V.ease(k / 0.2)) : k > 0.8 ? V.lerp(ZF, b[2], V.ease((k - 0.8) / 0.2)) : ZF;
    var m = V.ease(V.seg(k, 0.2, 0.8));
    return [V.lerp(a[0], b[0], m), V.lerp(a[1], b[1], m), z];
  }
  function tileFill(tile, t) {
    var p = 0;
    tile.steps.forEach(function (s) { p += V.seg(t, s.start, s.end); });
    return p / N;
  }
  function tileRunning(tile, t) {
    return tile.steps.some(function (s) { return t >= s.start && t < s.end; });
  }

  function scene(t) {
    var boxes = [], frames = [], fadeIn = V.ease(V.seg(t, 0, 0.6));
    var sending = [0, 0, 0, 0], computing = [0, 0, 0, 0], links = [];

    // Q, K, V: from the whole tensor to the split, then sent from where they are.
    SEND.forEach(function (it) {
      for (var j = 0; j < N; j++) {
        var T = 4 * it.g + j;
        var whole = [T - 7.5, 3 - it.h, LZ(it.k)];
        var home = [LX(it.g) + j - 1.5, 3 - it.h, LZ(it.k)];
        var dest = [LX(it.h) + j - 1.5, UP + 3 - it.g, LZ(it.k)];
        var sp = V.ease(V.seg(t, SPLIT[0] + 0.1 * it.g, SPLIT[1] - 0.1 * (3 - it.g)));
        var p = lerp3(whole, home, sp), moving = false;
        var f = V.seg(t, it.start, it.start + it.dur);
        if (f > 0) { p = travel(home, dest, f); moving = f < 1; }
        if (j === 1 && it.g !== it.h && f > 0 && f < 1) links.push({ a: [home[0] + 0.5, home[1], home[2]], b: [dest[0] + 0.5, dest[1], dest[2]], alpha: Math.sin(Math.PI * f) });
        if (moving && it.g !== it.h) sending[it.g] = 1;
        if (it.k === 0 && f >= 1 && tileRunning(TILE[it.h][it.g], t)) moving = true;
        var done = t > U_DONE ? 0.5 * V.seg(t, U_DONE, U_DONE + 0.6) : 0;
        boxes.push({ p: p, color: HEAD[it.h], kind: it.k, moving: moving, alpha: fadeIn, dim: done, fill: 1 });
      }
    });

    // O: each tile's row fills a quarter per K/V chunk, then goes to the GPU that owns its tokens.
    for (var h = 0; h < N; h++) for (var g = 0; g < N; g++) {
      var tile = TILE[h][g], fill = tileFill(tile, t), run = tileRunning(tile, t);
      if (run) computing[h] = 1;
      for (var j = 0; j < N; j++) {
        if (fill <= 0) continue;
        var made = [RX(h) + j - 1.5, UP + 3 - g, LZ(1)];
        var own = [RX(g) + j - 1.5, 3 - h, LZ(1)];
        var p = made, moving = run;
        var o = V.seg(t, tile.out[0], tile.out[1]);
        if (o > 0) { p = travel(made, own, o); moving = o < 1; if (moving && g !== h) sending[h] = 1; }
        if (j === 1 && g !== h && o > 0 && o < 1) links.push({ a: [made[0] + 0.5, made[1], made[2]], b: [own[0] + 0.5, own[1], own[2]], alpha: Math.sin(Math.PI * o) });
        boxes.push({ p: p, color: HEAD[h], kind: 3, moving: moving, alpha: 1, dim: 0, fill: fill });
      }
    }

    var fa = V.ease(V.seg(t, FRAMES[0], FRAMES[1]));
    if (fa > 0) for (var q = 0; q < N; q++) {
      frames.push({ c: [LX(q), UP + 1.5, LZ(2) - 0.62], s: [4.5, 4.5, 0.04], alpha: fa, board: true });
      frames.push({ c: [RX(q), UP + 1.5, LZ(1) - 0.62], s: [4.5, 4.5, 0.04], alpha: fa, board: true });
      frames.push({ c: [RX(q), 1.5, LZ(1) - 0.62], s: [4.5, 4.5, 0.04], alpha: fa, board: true });
      frames.push({ c: [LX(q), 1.5, LZ(2) - 0.62], s: [4.5, 4.5, 0.04], alpha: fa, board: true });
    }

    var plateA = V.ease(V.seg(t, SPLIT[0] + 0.5, SPLIT[1]));
    var plates = [];
    for (var p2 = 0; p2 < N; p2++) {
      var chips = [];
      if (computing[p2]) chips.push('attention');
      if (sending[p2]) chips.push('send');
      plates.push({ x: GX(p2), w: 10.4, z0: -0.8, z1: 4.1, label: 'GPU ' + p2, alpha: plateA, chips: chips });
    }

    var labels = [];
    var la = V.ease(V.seg(t, FRAMES[0], FRAMES[1])) * (1 - V.seg(t, U0 + 2.5, U0 + 3.0));
    if (la > 0) {
      labels.push({ p: [LX(0), 3.9, LZ(0)], text: 'own tokens', alpha: la, align: 'center' });
      labels.push({ p: [LX(0), UP + 3.9, LZ(0)], text: 'one head', alpha: la, align: 'center' });
      labels.push({ p: [RX(0), UP + 3.9, LZ(1)], text: 'O', alpha: la, align: 'center', mono: true });
      labels.push({ p: [RX(0), 3.9, LZ(1)], text: 'output', alpha: la, align: 'center' });
    }

    var fcpRow = { label: 'FCP', segs: [{ start: 0, dur: FCP_MS, kind: 'fcp', fill: V.seg(t, U0, U_DONE), on: t >= U0 && t < U_DONE }] };
    var timeline = { alpha: V.ease(V.seg(t, U0 - 0.6, U0)), rows: t > U_DONE ? [window.FCP3D.dsRow(null), fcpRow] : [fcpRow] };
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: links, timeline: timeline };
  }

  var CAM = [
    [0.0, [-7, 7, 24], [0, 1.6, 1.6]],
    [2.6, [0, 8, 54], [0, 4.6, 1.6]],
    [U_DONE, [4, 9, 52], [0, 4.6, 1.6]],
    [END, [0, 8, 54], [0, 4.6, 1.6]]
  ];
  // Scene windows of the narration beats in narration.json: split and buffers, step 0, steps 1 to 3, the rest of
  // attention, output stores, the end.
  var S = function (s) { return U0 + 3 * s * GAP; }, SENT = S(3) + 2 * GAP + FLIGHT, FIRST_OUT = TILE[0][0].end;
  var BEATS = [[0.8, U0], [S(0), S(1)], [S(1), SENT], [SENT, FIRST_OUT], [FIRST_OUT, U_DONE], [U_DONE, END]];
  window.FCP3D_CH.push({ id: 'fused-ulysses', label: 'Fused Ulysses', group: 'FCP', scene: scene, cam: CAM, beats: BEATS });
})();
