/* FCP (fcp/kernel.py) in the layout of tensor.js. One kernel per GPU. A spare warp in each thread block sends
 * this GPU's rows straight into the peers' buffers: for head a, then for step s, Q, then K, then V of the whole
 * local token chunk, to peer (g - s) mod 4; step 0 is the local copy. A query tile of chunk i starts at its own K/V
 * chunk i, then i + 1, ..., wrapping, each when that chunk has landed. A finished tile stores O into the GPU that
 * owns its tokens. The grid shows the tiles of head 0 on GPU 0: row = query chunk, column = K/V chunk.
 * Time is schematic: only the order of events comes from the kernel. */
(function () {
  'use strict';
  var V = window.FCPV, P = window.FCPT;
  var N = P.N, H = P.H, HL = P.HL, T = P.T, TQ = P.TQ;

  var U0 = 5.4, GAP = 0.45, FLIGHT = 0.8, LOCAL = 0.4, CHUNK = 1.1, OUT = 0.9;
  var FOCUS = [3.2, 4.0], GRID = [3.6, 4.4], UNFOCUS = [16.8, 17.8];
  var GZ0 = 14.0, GP = 1.75, GRID_OUT = [17.0, 17.8];

  function send(g, s, a, k) { return U0 + (a * N * 3 + s * 3 + k) * GAP; }
  function flight(s) { return s === 0 ? LOCAL : FLIGHT; }
  // Time chunk g of head 2p + a is complete on GPU p.
  function ready(p, a, g) { var s = (g - p + N) % N; return send(g, s, a, 2) + flight(s); }
  var tiles = {}, U_DONE = 0;
  for (var p = 0; p < N; p++) for (var a = 0; a < HL; a++) for (var i = 0; i < N; i++) {
    var end = 0, steps = [];
    for (var n = 0; n < N; n++) {
      var c = (i + n) % N, st = Math.max(end, ready(p, a, c));
      end = st + CHUNK; steps.push({ c: c, start: st, end: end });
    }
    var fly = i === p ? LOCAL : OUT;
    tiles[p + ':' + a + ':' + i] = { steps: steps, done: end, back: end + fly };
    U_DONE = Math.max(U_DONE, end + fly);
  }
  var END = U_DONE + 1.2;

  function fcpRow(t) {
    return { label: 'FCP', segs: [{ start: 0, dur: 4.0003, kind: 'fcp', fill: V.seg(t, U0, U_DONE), on: t >= U0 && t < U_DONE }] };
  }

  function scene(t) {
    var boxes = [], labels = [], links = [], frames = [];
    var fd = V.ease(V.seg(t, FOCUS[0], FOCUS[1])) * (1 - V.ease(V.seg(t, UNFOCUS[0], UNFOCUS[1])));
    var sending = [0, 0, 0, 0], computing = [0, 0, 0, 0];
    function dim(h) { return h === 0 ? 0 : 0.78 * fd; }

    for (var g = 0; g < N; g++) for (var s = 0; s < N; s++) for (var a = 0; a < HL; a++) {
      var p = (g - s + N) % N, h = p * HL + a;
      for (var k = 0; k < 3; k++) {
        var t0 = send(g, s, a, k), fk = V.seg(t, t0, t0 + flight(s));
        if (fk > 0 && fk < 1) sending[g] = 1;
        for (var jj = 0; jj < TQ; jj++) {
          var j = g * TQ + jj, x = P.X(j), from = [x, P.LY[k], P.RZ(g, h)], to = [x, P.LY[k], P.RZ(p, h)];
          var pos = s === 0 ? from : P.hop(from, to, P.LY[k] + 1.3 + 0.3 * Math.abs(p - g), fk);
          boxes.push({ p: pos, s: P.CELL, color: P.color(h), kind: k, moving: Math.sin(Math.PI * fk), alpha: 1, dim: dim(h) });
        }
      }
    }

    for (p = 0; p < N; p++) for (a = 0; a < HL; a++) for (i = 0; i < N; i++) {
      var tl = tiles[p + ':' + a + ':' + i], h2 = p * HL + a, fill = 0;
      tl.steps.forEach(function (st) { fill += V.seg(t, st.start, st.end) / N; if (t >= st.start && t < st.end) computing[p] = 1; });
      if (fill <= 0) continue;
      var ok = V.seg(t, tl.done, tl.back), made = [0, P.OY, P.RZ(p, h2)], home = [0, P.OY, P.RZ(i, h2)];
      for (jj = 0; jj < TQ; jj++) {
        var xx = P.X(i * TQ + jj);
        made[0] = home[0] = xx;
        var op = i === p ? made.slice() : P.hop(made, home, P.OY + 1.2 + 0.3 * Math.abs(p - i), ok);
        boxes.push({ p: op, s: P.OCELL, color: P.color(h2), kind: 3, fill: fill, moving: Math.max(Math.sin(Math.PI * fill), Math.sin(Math.PI * ok)), alpha: 1, dim: dim(h2) });
      }
    }

    // Score grid of head 0 on GPU 0.
    var ga = V.ease(V.seg(t, GRID[0], GRID[1])) * (1 - V.ease(V.seg(t, GRID_OUT[0], GRID_OUT[1])));
    if (ga > 0) {
      frames.push({ c: [0, -0.5, GZ0 + 1.5 * GP], s: [P.W, 0.02, N * GP + 0.3], alpha: ga, board: true });
      for (i = 0; i < N; i++) {
        var steps = tiles['0:0:' + i].steps;
        for (n = 0; n < N; n++) {
          var st = steps[n], f = V.seg(t, st.start, st.end), cx = P.QX(st.c), cz = GZ0 + i * GP;
          boxes.push({ p: [cx, -0.38, cz], s: [3.6 / 0.88, 0.08 / 0.88, 1.5 / 0.88], color: '#c9d3e3', kind: 0, alpha: ga });
          if (f > 0) boxes.push({ p: [cx, -0.2, cz], s: [3.6 / 0.88, 0.4 / 0.88, 1.5 / 0.88], color: P.color(0), kind: 3, fill: f, moving: Math.sin(Math.PI * f), alpha: ga });
        }
        labels.push({ p: [P.X(0) - 0.7, -0.4, GZ0 + i * GP + 0.15], text: 'Q from GPU ' + i, alpha: ga * V.ease(V.seg(t, 4.4, 4.9)), align: 'right', size: 26 });
        labels.push({ p: [P.QX(i), -0.4, GZ0 + N * GP - 0.2], text: 'K, V from GPU ' + i, alpha: ga * V.ease(V.seg(t, 4.9, 5.4)), align: 'center', size: 22 });
      }
      labels.push({ p: [P.X(15) + 0.7, -0.4, GZ0 + 1.5 * GP], text: 'scores: head 0, GPU 0', alpha: ga, align: 'left', size: 26, color: 'ink' });
    }

    var chips = [];
    for (g = 0; g < N; g++) { var c2 = []; if (computing[g]) c2.push('attention'); if (sending[g]) c2.push('send'); chips.push(c2); }
    var rows = [fcpRow(t)];
    var cmp = V.ease(V.seg(t, UNFOCUS[0], UNFOCUS[1]));
    if (cmp > 0) rows = [window.FCP3D.dsRow(null), fcpRow(t)];
    return { boxes: boxes, frames: frames, plates: P.boards(1, chips), labels: labels, links: links, lines: [],
      timeline: { alpha: V.ease(V.seg(t, 0.8, 1.4)), rows: rows } };
  }

  var CAM = [
    [0.0, [0, 46, 30], [0, -1, 0.8]],
    [3.0, [0, 46, 30], [0, -1, 0.8]],
    [4.6, [-1.5, 40, 56], [0, -2, 5.4]],
    [16.4, [1.5, 40, 56], [0, -2, 5.4]],
    [18.4, [0, 46, 30], [0, -1, 0.8]],
    [END, [0, 46, 30], [0, -1, 0.8]]
  ];
  var BEATS = [[0, 3.0], [3.0, 7.4], [7.4, 12.0], [12.0, 16.6], [16.6, END]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'fused-ulysses', label: 'Fused Ulysses', group: 'FCP',
    scene: scene, cam: CAM, beats: BEATS });
})();
