/* Draws the chapters in FCP3D_CH with Three.js and registers them with FCPV.chapter.
 * Lit cubes, flat boards, GPU plates and a perspective camera per chapter. WebGL draws into an offscreen
 * 1920x1080 canvas; the chapter's 2D context composites it with the labels, the timeline and the captions.
 * Needs vendor/three.min.js, core.js and the chapter scenes in 3d/. */
(function () {
  'use strict';
  var V = FCPV, C = V.C, F = V.F, SIZE = 0.88;

  var gl = document.createElement('canvas'); gl.width = 1920; gl.height = 1080;
  var renderer = new THREE.WebGLRenderer({ canvas: gl, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(1); renderer.setSize(1920, 1080, false); renderer.setClearColor(C.ground, 1);
  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(28, 1920 / 1080, 0.1, 300);
  scene.add(new THREE.AmbientLight(0xffffff, 0.50));
  var sun = new THREE.DirectionalLight(0xffffff, 0.72); sun.position.set(10, 18, 12); scene.add(sun);
  var rim = new THREE.DirectionalLight(0xdbeafe, 0.26); rim.position.set(-14, 9, -12); scene.add(rim);

  var geo = new THREE.BoxGeometry(SIZE, SIZE, SIZE), edges = new THREE.EdgesGeometry(geo);
  var unit = new THREE.BoxGeometry(1, 1, 1), unitEdges = new THREE.EdgesGeometry(unit);
  var meshes = [], frames = [], plates = [];
  function pool(list, n, make) { while (list.length < n) { var o = make(); scene.add(o); list.push(o); } list.forEach(function (o, i) { o.visible = i < n; }); }
  function makeCube() {
    var m = new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ transparent: true }));
    m.add(new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ transparent: true })));
    return m;
  }
  function makeFrame() {
    var b = new THREE.Mesh(unit, new THREE.MeshBasicMaterial({ color: '#e8edf5', transparent: true }));
    b.add(new THREE.LineSegments(unitEdges, new THREE.LineBasicMaterial({ color: C.line, transparent: true })));
    return b;
  }
  function makePlate() {
    var p = new THREE.Mesh(new THREE.BoxGeometry(1, 0.08, 1), new THREE.MeshLambertMaterial({ color: 0xffffff, transparent: true }));
    p.add(new THREE.LineSegments(new THREE.EdgesGeometry(p.geometry), new THREE.LineBasicMaterial({ color: C.line, transparent: true })));
    return p;
  }

  function cam(keys, t) {
    var pos, look;
    for (var i = 0; i < keys.length - 1; i++) {
      var a = keys[i], b = keys[i + 1];
      if (t <= b[0]) {
        var k = V.ease(V.seg(t, a[0], b[0]));
        pos = a[1].map(function (v, j) { return V.lerp(v, b[1][j], k); });
        look = a[2].map(function (v, j) { return V.lerp(v, b[2][j], k); });
        break;
      }
    }
    if (!pos) { var l = keys[keys.length - 1]; pos = l[1].slice(); look = l[2].slice(); }
    // Subtle 3D orbital camera motion and slightly lower elevation for richer depth.
    var dx = pos[0] - look[0], dy = pos[1] - look[1], dz = pos[2] - look[2];
    var yaw = 0.13 * Math.sin(t * 0.24 + 0.45);
    var cy = Math.cos(yaw), sy = Math.sin(yaw);
    var rx = dx * cy - dz * sy, rz = dx * sy + dz * cy;
    var elev = (0.86 + 0.03 * Math.cos(t * 0.19));
    return [[look[0] + rx * 1.03, look[1] + dy * elev, look[2] + rz * 1.03], look];
  }
  var WHITE = new THREE.Color('#ffffff'), INK = new THREE.Color(C.ink), EDGE = new THREE.Color(C.edge), ACCENT = new THREE.Color(C.accent), DIM = new THREE.Color(C.dim);
  var lastGround = null;
  function syncTheme() {
    if (lastGround === C.ground) return;
    lastGround = C.ground;
    renderer.setClearColor(C.ground, 1);
    INK.set(C.ink); EDGE.set(C.edge); ACCENT.set(C.accent); DIM.set(C.dim);
    SEG_COLOR.copy = C.muted; SEG_COLOR.a2a = C.accent; SEG_COLOR.p2p = C.accent;
    SEG_COLOR.ag = C.accent; SEG_COLOR.ce = C.accent; SEG_COLOR.fa4 = C.ink;
    SEG_COLOR.fcp = C.ink; SEG_COLOR.bar = C.bar;
  }
  function shade(hex, kind) {
    var c = new THREE.Color(hex);
    if (kind === 3) return c.lerp(INK, 0.38);
    return kind === 0 ? c : c.lerp(WHITE, kind * 0.22);
  }

  function draw(ch, ctx, t) {
    syncTheme();
    var s = ch.scene(t), cm = cam(ch.cam, t);
    camera.position.set(cm[0][0], cm[0][1], cm[0][2]); camera.lookAt(cm[1][0], cm[1][1], cm[1][2]); camera.updateMatrixWorld();

    pool(meshes, s.boxes.length, makeCube);
    s.boxes.forEach(function (b, i) {
      var m = meshes[i], fill = b.fill === undefined ? 1 : b.fill, sc = b.s || [1, 1, 1];
      m.visible = b.alpha > 0.01 && fill > 0.001;
      m.scale.set(sc[0], sc[1] * fill, sc[2]);
      m.position.set(b.p[0], b.p[1] - SIZE * sc[1] * (1 - fill) / 2, b.p[2]);
      m.material.color = shade(b.color, b.kind).lerp(DIM, b.dim || 0);
      m.material.opacity = b.alpha;
      var tr = b.alpha < 0.999; if (m.material.transparent !== tr) { m.material.transparent = tr; m.material.needsUpdate = true; }
      var mv = b.moving === true ? 1 : b.moving || 0;
      m.children[0].material.color = EDGE.clone().lerp(ACCENT, mv);
      m.children[0].material.opacity = (b.ghost ? b.alpha * 0.5 : b.alpha * V.lerp(0.25, 0.9, mv)) * Math.min(1, fill * 6);
    });
    var fr = s.frames || [];
    pool(frames, fr.length, makeFrame);
    fr.forEach(function (f, i) {
      frames[i].position.set(f.c[0], f.c[1], f.c[2]); frames[i].scale.set(f.s[0], f.s[1], f.s[2]);
      frames[i].material.opacity = f.alpha * (f.fill || 1); frames[i].children[0].material.opacity = f.alpha;
      frames[i].material.color.set(f.color === '#0f1b33' ? C.ink : f.color || C.frame);
      frames[i].children[0].material.color.set(f.line || C.line);
      frames[i].material.visible = !!f.board;
    });
    pool(plates, s.plates.length, makePlate);
    s.plates.forEach(function (pl, i) {
      plates[i].position.set(pl.x, -0.62, (pl.z0 + pl.z1) / 2); plates[i].scale.set(pl.w, 1, pl.z1 - pl.z0);
      plates[i].material.color.set(C.paper);
      plates[i].children[0].material.color.set(C.line);
      var ptr = pl.alpha < 0.999; if (plates[i].material.transparent !== ptr) { plates[i].material.transparent = ptr; plates[i].material.needsUpdate = true; }
      plates[i].material.opacity = pl.alpha; plates[i].children[0].material.opacity = pl.alpha;
      plates[i].visible = pl.alpha > 0;
    });
    renderer.render(scene, camera);
    ctx.fillStyle = C.ground; ctx.fillRect(0, 0, 1920, 1080); ctx.drawImage(gl, 0, 0);

    function screen(p) { var v = new THREE.Vector3(p[0], p[1], p[2]).project(camera); return [(v.x + 1) * 960, (1 - v.y) * 540]; }
    s.plates.forEach(function (pl) {
      if (pl.alpha <= 0) return;
      function chipCol(chip) {
        return chip === 'copy' ? C.muted : chip === 'send' || chip === 'all-to-all' || chip === 'send/recv' || chip === 'all-gather' ? C.accent : chip === 'merge' ? SEG_COLOR.merge : C.ink;
      }
      if (pl.lp) {
        var q = screen(pl.lp);
        V.text(ctx, pl.label, q[0], q[1], '500 24px ' + F.mono, C.muted, 'center', pl.alpha);
        ctx.font = '500 24px ' + F.mono;
        var cx = q[0] + ctx.measureText(pl.label).width / 2 + 14;
        (pl.chips || []).forEach(function (chip) {
          ctx.font = '500 19px ' + F.mono;
          var w = ctx.measureText(chip).width + 20, col = chipCol(chip);
          V.rrect(ctx, cx, q[1] - 22, w, 30, 15); ctx.fillStyle = V.alpha(col, 0.12); ctx.fill();
          V.text(ctx, chip, cx + 10, q[1], '500 19px ' + F.mono, col);
          cx += w + 8;
        });
        return;
      }
      var p = screen([pl.x - pl.w / 2 - 0.5, -0.62, (pl.z0 + pl.z1) / 2]);
      V.text(ctx, pl.label, p[0], p[1], '500 24px ' + F.mono, C.muted, 'right', pl.alpha);
      var cy = p[1] + 12;
      (pl.chips || []).forEach(function (chip) {
        ctx.font = '500 19px ' + F.mono;
        var w = ctx.measureText(chip).width + 20, col = chipCol(chip);
        V.rrect(ctx, p[0] - w, cy, w, 30, 15); ctx.fillStyle = V.alpha(col, 0.12); ctx.fill();
        V.text(ctx, chip, p[0] - w + 10, cy + 21, '500 19px ' + F.mono, col);
        cy += 36;
      });
    });
    (s.links || []).forEach(function (l) {
      if (l.alpha <= 0) return;
      var a = screen(l.a), b = screen(l.b), mx = (a[0] + b[0]) / 2, my = Math.min(a[1], b[1]) - (l.lift || 60);
      ctx.save(); ctx.globalAlpha = (l.solid ? 0.7 : 0.55) * l.alpha; ctx.strokeStyle = l.color === 'ink' ? C.ink : C.accent;
      ctx.lineWidth = l.width || (l.arrow ? 3 : l.solid ? 1.6 : 2); if (!l.solid) ctx.setLineDash([6, 6]);
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.quadraticCurveTo(mx, my, b[0], b[1]); ctx.stroke();
      if (l.arrow) {
        var an = Math.atan2(b[1] - my, b[0] - mx);
        ctx.setLineDash([]); ctx.fillStyle = ctx.strokeStyle; ctx.beginPath(); ctx.moveTo(b[0], b[1]);
        ctx.lineTo(b[0] - 16 * Math.cos(an - 0.4), b[1] - 16 * Math.sin(an - 0.4));
        ctx.lineTo(b[0] - 16 * Math.cos(an + 0.4), b[1] - 16 * Math.sin(an + 0.4)); ctx.closePath(); ctx.fill();
      }
      ctx.restore();
    });
    (s.lines || []).forEach(function (l) {
      if (l.alpha <= 0) return;
      var a = screen(l.a), b = screen(l.b);
      ctx.save(); ctx.globalAlpha = l.alpha; ctx.strokeStyle = C.ink; ctx.lineWidth = 2; ctx.beginPath();
      ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
      if (l.tick) {
        var dx = b[0] - a[0], dy = b[1] - a[1], dl = Math.hypot(dx, dy) || 1, nx = -dy / dl * 8, ny = dx / dl * 8;
        ctx.moveTo(a[0] - nx, a[1] - ny); ctx.lineTo(a[0] + nx, a[1] + ny); ctx.moveTo(b[0] - nx, b[1] - ny); ctx.lineTo(b[0] + nx, b[1] + ny);
      }
      ctx.stroke(); ctx.restore();
    });
    s.labels.forEach(function (l) {
      if (l.alpha <= 0) return;
      var p = screen(l.p), sz = (l.size || 24) + 'px ';
      var lc = l.color === 'ink' || l.color === '#0f1b33' ? C.ink
        : l.color === 'accent' || l.color === '#b45309' ? C.accent
        : l.color && l.color[0] === '#' ? l.color : C.muted;
      V.text(ctx, l.text, p[0], p[1], (l.mono ? '500 ' + sz + F.mono : (l.bold ? '600 ' : '400 ') + sz + F.sans), lc, l.align, l.alpha);
    });
    timeline(ctx, s.timeline);
    matrix(ctx, s.matrix);
    colorKey(ctx, s.key);
  }
  /* Attention matrix inset: m.cells[i] = [query row, key column, fill 0..1, tint 0..1] for the cells the mask keeps; the
   * rest stay blank. m.bands label runs of query rows with the GPU that holds them. */
  function matrix(ctx, m) {
    if (!m || m.alpha <= 0) return;
    var c = m.cell, n = m.n, x0 = m.x, y0 = m.y;
    ctx.save(); ctx.globalAlpha = m.alpha;
    ctx.strokeStyle = V.alpha(C.ink, 0.25); ctx.lineWidth = 1.5; ctx.strokeRect(x0 - 0.5, y0 - 0.5, n * c + 1, n * c + 1);
    m.cells.forEach(function (e) {
      var x = x0 + e[1] * c, y = y0 + e[0] * c;
      ctx.fillStyle = V.alpha(C.ink, 0.07 + 0.16 * (e[3] || 0)); ctx.fillRect(x + 1, y + 1, c - 2, c - 2);
      if (e[2] > 0) { ctx.fillStyle = '#c0265e'; ctx.fillRect(x + 1, y + 1, (c - 2) * Math.min(e[2], 1), c - 2); }
    });
    (m.bands || []).forEach(function (b) {
      var a = b.alpha === undefined ? 1 : b.alpha;
      if (a <= 0) return;
      if (b.r0 > 0) { ctx.fillStyle = V.alpha(C.ink, 0.35 * a); ctx.fillRect(x0 - 8, y0 + b.r0 * c - 1, n * c + 8, 2); }
      V.text(ctx, b.text, x0 - 14, y0 + (b.r0 + b.r1) / 2 * c + 7, '400 20px ' + F.mono, C.muted, 'right', m.alpha * a);
    });
    V.text(ctx, m.top, x0 + n * c / 2, y0 - 16, '400 20px ' + F.mono, C.muted, 'center', m.alpha);
    V.text(ctx, m.side, x0 - 14, y0 - 16, '400 20px ' + F.mono, C.muted, 'right', m.alpha);
    ctx.restore();
  }
  // Tensor colours, bottom left. An item with a 4th entry is drawn in the lighter partial shade.
  function colorKey(ctx, k) {
    if (!k || k.alpha <= 0) return;
    var x = 40, y = 1050;
    ctx.save(); ctx.globalAlpha = k.alpha;
    k.items.forEach(function (it) {
      ctx.fillStyle = it[3] ? shade(it[2], 1).getStyle() : it[2]; ctx.fillRect(x, y - 15, 16, 16);
      V.text(ctx, it[1], x + 24, y, '400 20px ' + F.mono, C.muted, 'left');
      ctx.font = '400 20px ' + F.mono; x += 24 + ctx.measureText(it[1]).width + 26;
    });
    ctx.restore();
  }

  /* Beats: 0.95s chapter title card first, then narration starts; snappy beat transitions. */
  var INTRO = 0.95, LEAD = 0.25, HOLD = 0.15, VOICE_AT = 0.1, TAIL = 0.15;
  function plan(ch) {
    var items = (window.FCP3D_NARRATION || {})[ch.id] || [], t = INTRO;
    ch.plan = ch.beats.map(function (w, i) {
      var n = items[i] || { say: '', dur: 0 }, span = w[1] - w[0], act = Math.max(n.dur - LEAD, span / 2);
      if (w[2] && w[2].realtime) act = Math.max(act, span);
      if (w[2] && w[2].stretch) act = V.clamp(n.dur - LEAD, span / 2, span * w[2].stretch);
      var len = Math.max(LEAD + act + HOLD, VOICE_AT + n.dur + TAIL);
      var b = { start: t, len: len, w: w, act: act, say: n.say || '', dur: n.dur, file: n.file, voice: t + VOICE_AT };
      t += len;
      return b;
    });
    ch.duration = t;
  }
  function beatAt(ch, t) {
    if (t < INTRO) return null;
    for (var i = ch.plan.length - 1; i >= 0; i--) if (t >= ch.plan[i].start) return ch.plan[i];
    return ch.plan[0];
  }
  function sceneTime(b, t) {
    var k = V.clamp((t - b.start - LEAD) / Math.max(b.act, 1e-6), 0, 1);
    return V.lerp(b.w[0], b.w[1], k);
  }
  function drawTitleCard(ch, ctx, t) {
    syncTheme();
    ctx.fillStyle = C.ground; ctx.fillRect(0, 0, 1920, 1080);
    var fin = V.ease(V.seg(t, 0.0, 0.28)), fout = 1 - V.ease(V.seg(t, INTRO - 0.28, INTRO));
    var a = Math.min(fin, fout);
    if (a <= 0) return;
    var dy = (1 - fin) * 14;
    var isOurs = ch.group === 'LCP';
    var tag = isOurs ? 'LCP (OURS)' : 'PRIOR METHOD';
    ctx.save();
    V.text(ctx, tag, 960, 476 + dy, '500 22px ' + F.mono, isOurs ? C.accent : C.muted, 'center', a * 0.92);
    V.text(ctx, ch.label, 960, 560 + dy, '400 76px ' + F.serif, C.ink, 'center', a);
    ctx.globalAlpha = a * 0.7;
    ctx.fillStyle = isOurs ? C.accent : C.line;
    var barW = 140 * fin;
    ctx.fillRect(960 - barW / 2, 594 + dy, barW, 3);
    ctx.restore();
  }
  function drawBeat(ch, ctx, t) {
    if (t < INTRO) { drawTitleCard(ch, ctx, t); return; }
    draw(ch, ctx, sceneTime(beatAt(ch, t), t));
  }

  // Measured kernels on GPU 0 of 4 B200, 40 heads, 32,760 tokens, d128 (measure/*_4gpu_kernels.json).
  var SEG_COLOR = { copy: C.muted, a2a: C.accent, p2p: C.accent, ag: C.accent, fa4: C.ink, fcp: C.ink, merge: '#c0265e', ce: C.accent, bar: '#a3abba' };
  var TX = 520, TW = 1180, TY = 34, TH = 24, TROW = 36, TMS = 4.7749;
  function hatch(ctx, x, y, w, h) {
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
    ctx.strokeStyle = C.accent; ctx.lineWidth = 3.5; ctx.beginPath();
    for (var u = x - h; u < x + w; u += 10) { ctx.moveTo(u, y + h); ctx.lineTo(u + h, y); }
    ctx.stroke(); ctx.restore();
  }
  function timeline(ctx, tl) {
    if (!tl || tl.alpha <= 0) return;
    var maxMs = tl.ms || TMS;
    tl.rows.forEach(function (row) { row.segs.forEach(function (sg) { if (sg.start + sg.dur > maxMs) maxMs = sg.start + sg.dur; }); });
    (tl.marks || []).forEach(function (m) { if (m.to > maxMs) maxMs = m.to; });
    var PX = TW / maxMs, nh = TY + tl.rows.length * TROW + ((tl.marks || []).length ? 64 : 30);
    ctx.save(); ctx.globalAlpha = tl.alpha * 0.92; ctx.fillStyle = C.ground; ctx.fillRect(0, 0, 1920, nh);
    ctx.globalAlpha = tl.alpha;
    tl.rows.forEach(function (row, r) {
      var y = TY + r * TROW;
      V.text(ctx, row.label, TX - 20, y + 19, '400 20px ' + F.mono, C.muted, 'right');
      row.segs.forEach(function (sg) {
        var x = TX + sg.start * PX, w = Math.max(1, sg.dur * PX - 1);
        ctx.fillStyle = V.alpha(SEG_COLOR[sg.kind], 0.14); ctx.fillRect(x, y, w, TH);
        if (sg.fill > 0) { ctx.fillStyle = SEG_COLOR[sg.kind]; ctx.fillRect(x, y, w * sg.fill, TH); }
        if (sg.kind === 'fcp' && sg.fill > 0) hatch(ctx, x, y, w * sg.fill, TH);
        if (sg.tick && sg.fill > 0) { ctx.fillStyle = C.ground; ctx.fillRect(x - 1, y, 3, TH); }
        if (sg.on) { ctx.fillStyle = C.ink; ctx.fillRect(x, y + TH + 4, w, 3); }
      });
    });
    (tl.marks || []).forEach(function (m) {
      var x0 = TX + m.from * PX, x1 = TX + m.to * PX, y = TY + tl.rows.length * TROW + 2;
      ctx.save(); ctx.globalAlpha = tl.alpha * m.alpha; ctx.strokeStyle = C.accent; ctx.lineWidth = 2; ctx.beginPath();
      ctx.moveTo(x0, y - 6); ctx.lineTo(x0, y); ctx.lineTo(x1, y); ctx.lineTo(x1, y - 6); ctx.stroke(); ctx.restore();
      V.text(ctx, m.text, (x0 + x1) / 2, y + 24, '500 20px ' + F.mono, C.accent, 'center', tl.alpha * m.alpha);
    });
    var ly = TY + tl.rows.length * TROW + ((tl.marks || []).length ? 52 : 18), lx = TX, kinds = {};
    tl.rows.forEach(function (row) { row.segs.forEach(function (sg) { kinds[sg.kind] = 1; }); });
    var items = [['copy', C.muted, 'copy'], ['all-to-all', C.accent, 'a2a'], ['send/recv', C.accent, 'p2p'], ['all-gather', C.accent, 'ag'], ['copy-engine transfer', C.accent, 'ce'], ['barrier', SEG_COLOR.bar, 'bar'],
      ['attention', C.ink, 'fa4'], ['merge', SEG_COLOR.merge, 'merge'],
      ['attention and data movement, one kernel', C.ink, 'fcp']].filter(function (l) { return kinds[l[2]]; });
    items.forEach(function (l) {
      ctx.fillStyle = l[1]; ctx.fillRect(lx, ly - 13, 14, 14);
      if (l[2] === 'fcp') hatch(ctx, lx, ly - 13, 14, 14);
      V.text(ctx, l[0], lx + 22, ly, '400 18px ' + F.mono, C.faint, 'left');
      ctx.font = '400 18px ' + F.mono; lx += 22 + ctx.measureText(l[0]).width + 32;
    });
    V.text(ctx, 'time \u2192', TX + TW, ly, '400 18px ' + F.mono, C.faint, 'right');
    ctx.restore();
  }

  window.FCP3D_CH.forEach(function (ch) {
    plan(ch);
    V.chapter({ id: ch.id, label: ch.label, group: ch.group, duration: ch.duration, plan: ch.plan,
      draw: function (ctx, t) { drawBeat(ch, ctx, t); } });
  });
  // The narration sentence spoken at video time t. Within a clip, each sentence gets time in proportion to its length.
  V.caption = function (t) {
    var c = V.at(t), b = c.plan ? beatAt(c, t - c.start) : null;
    if (!b || !b.say) return '';
    var parts = b.say.match(/[^.!?]+[.!?]+(\s|$)/g) || [b.say], k = V.clamp((t - c.start - b.voice) / Math.max(b.dur, 1e-6), 0, 0.999);
    var n = 0, all = b.say.length;
    for (var i = 0; i < parts.length; i++) { n += parts[i].length; if (k < n / all) return parts[i].trim(); }
    return parts[parts.length - 1].trim();
  };
  // Narration clips with their start in video seconds, after FCPV.layout().
  V.voice = function () {
    var out = [];
    V.chapters.forEach(function (c) {
      (c.plan || []).forEach(function (b) { if (b.file) out.push({ file: b.file, start: c.start + b.voice }); });
    });
    return out;
  };
})();
