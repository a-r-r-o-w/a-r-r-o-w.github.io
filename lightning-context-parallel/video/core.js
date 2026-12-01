/* FCP explainer video: shared drawing helpers and the chapter list.
 * A chapter is a pure function of its local time, so the page can seek anywhere and the MP4 can be
 * rendered frame by frame. Colors are the page's Slate tokens. Drawing space is 1920 x 1080. */
(function () {
  'use strict';

  var PALETTES = {
    light: {
      ground: '#f6f8fb', ink: '#0f1b33', muted: '#4a566b', faint: '#5c687d', line: '#d5dce8', ghost: '#b3bdcd',
      accent: '#b45309', paper: '#ffffff', frame: '#e8edf5', dim: '#ffffff', edge: '#0f1b33', bar: '#a3abba'
    },
    dark: {
      ground: '#0c111b', ink: '#e8edf5', muted: '#9aa7bd', faint: '#7c8aa3', line: '#2a3952', ghost: '#3a4a66',
      accent: '#f59e0b', paper: '#162033', frame: '#182235', dim: '#0c111b', edge: '#cbd5e1', bar: '#475569'
    }
  };
  var C = {};
  function setTheme(dark) {
    var src = dark ? PALETTES.dark : PALETTES.light;
    Object.keys(src).forEach(function (k) { C[k] = src[k]; });
  }
  setTheme(document.documentElement.getAttribute('data-theme') === 'dark');
  var F = {
    serif: 'Newsreader, Georgia, serif',
    sans: '"Instrument Sans", "Helvetica Neue", Arial, sans-serif',
    mono: '"JetBrains Mono", Menlo, monospace'
  };

  function loadFonts(base) {
    var faces = [
      ['Newsreader', 'newsreader-latin-400-normal', '400', 'normal'],
      ['Newsreader', 'newsreader-latin-400-italic', '400', 'italic'],
      ['Instrument Sans', 'instrument-sans-latin-400-normal', '400', 'normal'],
      ['Instrument Sans', 'instrument-sans-latin-500-normal', '500', 'normal'],
      ['JetBrains Mono', 'jetbrains-mono-latin-400-normal', '400', 'normal'],
      ['JetBrains Mono', 'jetbrains-mono-latin-500-normal', '500', 'normal']
    ];
    return Promise.all(faces.map(function (f) {
      var face = new FontFace(f[0], 'url(' + base + f[1] + '.woff2)', { weight: f[2], style: f[3] });
      return face.load().then(function (l) { document.fonts.add(l); });
    }));
  }

  var clamp = function (x, a, b) { return Math.max(a, Math.min(b, x)); };
  var lerp = function (a, b, k) { return a + (b - a) * k; };
  var seg = function (t, a, b) { return clamp((t - a) / (b - a), 0, 1); };
  var ease = function (k) { return k * k * (3 - 2 * k); };
  function hash(i) { var x = Math.sin(i * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
  function alpha(hex, a) {
    var n = parseInt(hex.slice(1), 16);
    return 'rgba(' + (n >> 16) + ',' + ((n >> 8) & 255) + ',' + (n & 255) + ',' + a + ')';
  }
  function rrect(ctx, x, y, w, h, r) {
    r = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  function text(ctx, s, x, y, font, color, align, a) {
    if (a === 0) return;
    ctx.save();
    ctx.globalAlpha = a == null ? 1 : a;
    ctx.font = font; ctx.fillStyle = color; ctx.textAlign = align || 'left'; ctx.textBaseline = 'alphabetic';
    ctx.fillText(s, x, y);
    ctx.restore();
  }
  // Captions: [start, end, text] in local time, one line at a time, fading in and out.
  function captions(ctx, t, list) {
    list.forEach(function (c) {
      var a = Math.min(seg(t, c[0], c[0] + 0.35), 1 - seg(t, c[1] - 0.35, c[1]));
      if (a > 0) text(ctx, c[2], 960, 1012, '400 40px ' + F.serif, C.ink, 'center', ease(a));
    });
  }

  /* ---------- Chapters ---------- */
  var chapters = [];
  function chapter(o) { chapters.push(o); }   // {id, label, group, duration, draw(ctx, localTime)}

  function layout() {
    var t = 0;
    chapters.forEach(function (c) { c.start = t; t += c.duration; });
    return t;
  }
  function at(t) {
    for (var i = chapters.length - 1; i >= 0; i--) if (t >= chapters[i].start) return chapters[i];
    return chapters[0];
  }
  function drawAt(ctx, t) {
    var c = at(t);
    c.draw(ctx, clamp(t - c.start, 0, c.duration));
  }

  window.FCPV = {
    C: C, F: F, setTheme: setTheme, loadFonts: loadFonts, clamp: clamp, lerp: lerp, seg: seg, ease: ease, hash: hash, alpha: alpha,
    rrect: rrect, text: text, captions: captions, chapters: chapters, chapter: chapter, layout: layout, at: at, drawAt: drawAt
  };
})();
