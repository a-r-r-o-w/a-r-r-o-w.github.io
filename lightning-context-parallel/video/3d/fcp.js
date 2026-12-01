/* FCP (fcp/kernel.py), in the layout of tensor.js. Same split as DeepSpeed-Ulysses, done inside one kernel.
 * Every FlashAttention-4 thread block has 16 warps: 8 softmax, 4 correction, MMA, epilogue, load, and warp 15 with no
 * job (empty_warp_ids). That warp takes copy jobs from a shared ticket counter (fcp_push) and stores each row straight
 * into the peer's buffer in the layout attention reads. Job order (fcp_decode_item): local head outer, then step,
 * then Q, K, V; at step s GPU g sends to GPU (g - s) mod N. Attention starts on local rows (RotatedScheduler), reads
 * this GPU's own K, V block first, waits per block for the rest (fcp_wait_q, fcp_wait_kv), and stores each output
 * tile straight into the owner's buffer (fcp_store_o). */
(function () {
  'use strict';
  var V = window.FCPV, P = window.FCPT;
  var N = P.N, H = P.H, T = P.T, TC = P.TC, NAME = P.NAME, DH = P.DH, B = P.B, OB = P.OB, BD = P.BD, CELL = P.CELL, W = P.W;
  var X = P.X, Z = P.Z, grp = P.grp, zloc = P.zloc, zblock = P.zblock, gpuOf = P.gpuOf, hop = P.hop;
  var HL = H / N, ACC = V.C.accent;

  // One thread block, drawn on its own to the left of GPU 0: 16 warps in a row, grouped by role.
  var TBX = X(4), TBZ = Z(0) + BD / 2 + 9.5, WP = 0.86, WSZ = [0.7 / 0.88, 0.5 / 0.88, 0.7 / 0.88];
  var ROLES = [[0, 7, 'softmax'], [8, 11, 'correction'], [12, 12, 'MMA'], [13, 13, 'epilogue'], [14, 14, 'load'], [15, 15, '']];
  function roleOf(w) { for (var r = 0; r < ROLES.length; r++) if (w <= ROLES[r][1]) return r; return 0; }
  function warpZ(w) { return TBZ + (7.5 - w) * WP + (2.5 - roleOf(w)) * 0.32; }

  var BLOCK = [5.0, 6.0], ROLE_LABELS = [6.4, 7.2], IDLE = [8.4, 9.0], WORK = [9.8, 10.4], BACK = [11.4, 12.4];
  var ATT0 = 12.6, ATTEND = 30.4, STEP = 1.0, FL = 0.7, FL0 = 0.45, SETTLE = 0.35, OFL = 1.0, LAST = [30.4, 31.0], MARK = 32.2, END = 36;

  // The first step plays SLOW times slower: kernel time ATT0..ATT0 + SPAN takes SPAN * SLOW scene seconds. Rows, attention
  // and the timeline all run on kernel time, so the slow part is the same schedule, only slower.
  var SLOW = 4, SPAN = 2.6, SH = SPAN * (SLOW - 1);
  function kernelTime(t) { return t <= ATT0 ? t : t < ATT0 + SPAN * SLOW ? ATT0 + (t - ATT0) / SLOW : t - SH; }

  // Copy jobs, in the kernel's ticket order: local head outer, then step 0 (this GPU's own rows, copied into the
  // attention layout) to N-1, then all Q blocks, then K blocks, then V blocks, each in block order. Every block's idle
  // warp takes the next ticket, so about one (head, step) group is in flight at a time. At step s GPU g sends to g - s.
  function job(hl, s, k, jj) {
    var w = ATT0 + 0.1 + (hl * N + s) * STEP, part = k === 0 ? [0, 0.5] : k === 1 ? [0.5, 0.25] : [0.75, 0.25];
    return w + (part[0] + part[1] * jj / 4) * STEP;
  }
  function flight(s) { return s === 0 ? FL0 : FL; }
  function arrive(p, h, c, k) { var s = (c - p + N) % N; return job(h % HL, s, k, 3) + flight(s); }

  // Attention: one tile per (GPU p, head h, query chunk c). Local tiles first; each reads K, V chunks p, p+1, ... and
  // waits for each to arrive. The unit time is picked so the last tile ends at ATTEND.
  function simulate(wu) {
    var tiles = [];
    for (var p = 0; p < N; p++) for (var a = 0; a < HL; a++) for (var c = 0; c < N; c++) {
      var h = p * HL + a, t0 = Math.max(ATT0, arrive(p, h, c, 0)), st = [], end = t0;
      for (var i = 0; i < N; i++) {
        var kc = (p + i) % N, ready = Math.max(arrive(p, h, kc, 1), arrive(p, h, kc, 2));
        var s = Math.max(end, ready); st.push(s); end = s + wu;
      }
      tiles.push({ p: p, h: h, c: c, st: st, end: end });
    }
    return tiles;
  }
  var lo = 0.1, hi = 10;
  for (var it = 0; it < 40; it++) {
    var mid = (lo + hi) / 2, last = Math.max.apply(null, simulate(mid).map(function (x) { return x.end; }));
    if (last > ATTEND - SETTLE - OFL) hi = mid; else lo = mid;
  }
  var WU = lo, TILE = {};
  simulate(WU).forEach(function (x) { TILE[x.h + ':' + x.c] = x; });
  function progress(x, t) { var f = 0; x.st.forEach(function (s) { f += V.clamp((t - s) / WU, 0, 1); }); return f / N; }

  function mix(a, b, k) {
    var ca = parseInt(a.slice(1), 16), cb = parseInt(b.slice(1), 16), out = 0;
    for (var sh = 16; sh >= 0; sh -= 8) out |= Math.round(V.lerp((ca >> sh) & 255, (cb >> sh) & 255, k)) << sh;
    return '#' + ('000000' + out.toString(16)).slice(-6);
  }

  var DS_TOTAL = 4.7749, FCP_MS = 4.0003;
  function fcpRow(t) {
    return { label: 'LCP', segs: [{ start: 0, dur: FCP_MS, kind: 'fcp', fill: V.seg(t, ATT0, ATTEND), on: t >= ATT0 && t < ATTEND }] };
  }

  function scene(ts) {
    var t = kernelTime(ts), boxes = [], labels = [], lines = [], frames = [], y0 = B + DH / 2;
    var dim = 0.6 * V.seg(t, ATTEND - 0.6, ATTEND), gone = 1 - V.ease(V.seg(t, LAST[0], LAST[1]));

    for (var j = 0; j < T; j++) {
      var g = gpuOf(j), x = X(j);
      for (var h = 0; h < H; h++) {
        var p = grp(h), hl = h % HL, s = (g - p + N) % N, tile = TILE[h + ':' + g];
        // A query row sinks once its tile is done; K and V stay until every tile is done.
        var qsink = 1 - V.ease(V.seg(t, tile.end, tile.end + SETTLE));
        for (var k = 0; k < 3; k++) {
          var src = [x, y0, Z(g) + zloc(k, h, 0)], pos = src, mv = 0, j0 = job(hl, s, k, j % 4), fk = V.seg(t, j0, j0 + flight(s));
          if (fk > 0 && fk < 1) {
            pos = p === g ? [x, y0 + 0.35 * Math.sin(Math.PI * fk), src[2]] : hop(src, [x, y0, Z(p) + zloc(k, h, 0)], B + DH + 1.2 + 0.35 * Math.abs(p - g), fk);
            mv = Math.sin(Math.PI * fk);
          } else if (fk >= 1) pos = [x, y0, Z(p) + zloc(k, h, 0)];
          var fill = k === 0 ? qsink : gone;
          boxes.push({ p: pos, s: CELL, color: TC[k], kind: 0, alpha: 1, dim: dim, fill: Math.max(fill, 0.001), moving: mv });
        }
        // The output grows on top of its query while the tile runs, settles onto the board, then goes to its owner.
        var f = progress(tile, t);
        if (f > 0) {
          var top = [x, OB + DH / 2, Z(p) + zloc(0, h, 0)], down = [x, y0, Z(p) + zloc(0, h, 0)], home = [x, y0, Z(g) + zloc(0, h, 0)];
          var se = V.ease(V.seg(t, tile.end, tile.end + SETTLE)), opos = P.lerp3(top, down, se), om = 0;
          if (p !== g) {
            var ok = V.seg(t, tile.end + SETTLE + V.hash(j * 5 + h) * 0.1, tile.end + SETTLE + OFL);
            if (ok > 0) { opos = hop(down, home, B + DH + 1.2 + 0.35 * Math.abs(p - g), ok); om = Math.sin(Math.PI * ok); }
          }
          boxes.push({ p: opos, s: CELL, color: TC[3], kind: 0, alpha: 1, fill: Math.max(f, 0.002), moving: om });
        }
      }
    }

    // The thread block.
    var tb = V.ease(V.seg(t, BLOCK[0], BLOCK[1])) * (1 - V.ease(V.seg(t, BACK[0], BACK[0] + 0.5))), lt = 1 - V.seg(t, BACK[0] - 0.4, BACK[0]);
    var busy = V.ease(V.seg(t, WORK[0], WORK[1])), rl = V.ease(V.seg(t, ROLE_LABELS[0], ROLE_LABELS[1])) * lt;
    if (tb > 0) {
      for (var w = 0; w < 16; w++) {
        var grow = V.ease(V.seg(t, BLOCK[0] + w * 0.04, BLOCK[0] + w * 0.04 + 0.4)) * tb;
        var col = w === 15 ? mix('#e2e8f0', ACC, busy) : roleOf(w) < 2 ? '#94a3b8' : '#64748b';
        boxes.push({ p: [TBX, B + 0.25, warpZ(w)], s: WSZ, color: col, kind: 0, alpha: 1, fill: Math.max(grow, 0.001), moving: w === 15 ? busy : 0 });
      }
      ROLES.forEach(function (r) {
        var za = warpZ(r[0]) + 0.35, zb = warpZ(r[1]) - 0.35, xl = TBX + 0.75;
        if (r[2]) {
          lines.push({ a: [xl, B, za], b: [xl, B, zb], alpha: rl, tick: true });
          labels.push({ p: [xl + 0.75, B, (za + zb) / 2], text: r[2], alpha: rl, align: 'center', size: 24 });
        }
      });
      var ia = V.ease(V.seg(t, IDLE[0], IDLE[1])) * lt;
      labels.push({ p: [TBX + 1.5, B, warpZ(15)], text: 'idle', alpha: ia * (1 - busy), align: 'center', size: 26, color: 'ink', bold: true });
      labels.push({ p: [TBX + 1.5, B, warpZ(15)], text: 'moves data', alpha: busy * lt, align: 'center', size: 26, color: ACC, bold: true });
      labels.push({ p: [TBX - 2.2, B, TBZ], text: 'one thread block on GPU 0: 16 warps', alpha: rl, align: 'center', size: 28, color: 'ink' });
    }

    var far = X(0) - 0.85, ol = V.ease(V.seg(t, ATT0 + 0.6, ATT0 + 1.2));
    for (var bg = 0; bg < N; bg++) {
      for (var k2 = 0; k2 < 3; k2++) {
        var a2 = k2 === 0 ? 1 - V.seg(t, ATTEND - 1.5, ATTEND - 0.9) : gone;
        labels.push({ p: [far, B + DH, Z(bg) + zblock(k2)], text: NAME[k2], alpha: a2, align: 'center', size: 30, bold: true, color: TC[k2] });
      }
      labels.push({ p: [far, V.lerp(B + DH + 1.3, B + DH, V.ease(V.seg(t, ATTEND - 0.9, ATTEND - 0.3))), Z(bg) + zblock(0)], text: 'O', alpha: ol, align: 'center', size: 30, bold: true, color: TC[3] });
    }

    // While slowed down: outlines around the queries each running block works on and the keys and values it reads.
    var sa = V.ease(V.seg(ts, ATT0, ATT0 + 0.6)) * (1 - V.ease(V.seg(ts, ATT0 + SPAN * SLOW - 0.6, ATT0 + SPAN * SLOW)));
    if (sa > 0) {
      Object.keys(TILE).forEach(function (key) {
        var x = TILE[key];
        for (var i = 0; i < N; i++) {
          if (t < x.st[i] || t >= x.st[i] + WU) continue;
          var kc = (x.p + i) % N, a = sa * Math.min(1, (t - x.st[i]) * 6, (x.st[i] + WU - t) * 6);
          [[x.c, 0], [kc, 1], [kc, 2]].forEach(function (r) {
            var x0 = X(r[0] * 4) - 0.5, x1 = X(r[0] * 4 + 3) + 0.5;
            var zc = Z(x.p) + zloc(r[1], x.h, 0), yt = B + DH + 0.03, c4 = [[x0, yt, zc - 0.17], [x1, yt, zc - 0.17], [x1, yt, zc + 0.17], [x0, yt, zc + 0.17]];
            for (var e = 0; e < 4; e++) lines.push({ a: c4[e], b: c4[(e + 1) % 4], alpha: a });
          });
        }
      });
    }

    var plates = [], chip = t >= ATT0 && t < ATTEND ? ['LCP kernel'] : [];
    for (var c = 0; c < N; c++) plates.push({ x: 0, w: W, z0: Z(c) - BD / 2, z1: Z(c) + BD / 2, label: 'GPU ' + c, alpha: 1,
      lp: [X(0) - 4.2, B, Z(c)], chips: chip });

    var marks = [], ma = V.ease(V.seg(t, MARK, MARK + 0.6));
    if (ma > 0) marks.push({ from: FCP_MS, to: DS_TOTAL, text: 'time saved', alpha: ma });
    return { boxes: boxes, frames: frames, plates: plates, labels: labels, links: [], lines: lines,
      timeline: { alpha: V.ease(V.seg(t, 0.4, 1.0)), rows: [window.FCP3D.dsRow(null), fcpRow(t)], marks: marks } };
  }

  var WIDE = [[30, 44, 0], [-1.2, -1, 0]], END_LOOK = [-2.2, -1, 0];
  var PAIR = [[23, 33, (Z(0) + Z(1)) / 2], [-3.2, -1, (Z(0) + Z(1)) / 2]];
  var BLOCK_CAM = [[TBX + 14.5, 15.5, TBZ - 0.4], [TBX, -0.8, TBZ - 0.4]];
  var CAM = [
    [0.0, WIDE[0], WIDE[1]],
    [4.6, WIDE[0], WIDE[1]],
    [6.0, BLOCK_CAM[0], BLOCK_CAM[1]],
    [11.9, BLOCK_CAM[0], BLOCK_CAM[1]],
    [12.6, WIDE[0], WIDE[1]],
    [13.4, PAIR[0], PAIR[1]],
    [ATT0 + SPAN * SLOW - 0.8, PAIR[0], PAIR[1]],
    [ATT0 + SPAN * SLOW + 0.4, WIDE[0], WIDE[1]],
    [31.0 + SH, WIDE[0], WIDE[1]],
    [32.0 + SH, WIDE[0], END_LOOK],
    [END + SH, WIDE[0], END_LOOK]
  ];
  // Kernel time to scene time: the attention, slow first step, rest of the exchange, outputs and timeline beats.
  var S1 = ATT0 + SPAN * SLOW;
  var BEATS = [[0, 4.6], [4.6, 12.4], [12.4, ATT0 + 1.1 * SLOW], [ATT0 + 1.1 * SLOW, ATT0 + 2.1 * SLOW], [ATT0 + 2.1 * SLOW, S1], [S1, 24.0 + SH, { realtime: true }], [24.0 + SH, 31.0 + SH, { realtime: true }], [31.0 + SH, END + SH]];
  (window.FCP3D_CH = window.FCP3D_CH || []).push({ id: 'fused-ulysses', label: 'LCP Ulysses', group: 'LCP', scene: scene, cam: CAM, beats: BEATS });
})();
