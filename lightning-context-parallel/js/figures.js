/* Results figures, drawn in the page's style from figures/data.js (exported from the paper's figure scripts by
 * tools/figdata.py). Speedup heatmaps and the end-to-end table are HTML; the scaling and efficiency panels are SVG. */
(function () {
  'use strict';
  var D = window.FCP_FIG;
  if (!D) return;

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function mix(a, b, k) {
    var pa = [1, 3, 5].map(function (i) { return parseInt(a.slice(i, i + 2), 16); });
    var pb = [1, 3, 5].map(function (i) { return parseInt(b.slice(i, i + 2), 16); });
    return 'rgb(' + pa.map(function (v, i) { return Math.round(v + (pb[i] - v) * k); }).join(',') + ')';
  }
  // Paper ramp positions, in the page's colours: paper white, pale blue, blue, ink.
  var RAMP = ['#eef2f8', '#c7d5ea', '#5f8bc4', '#1d5fa8', '#0f1b33'];
  function ramp(k) {
    k = Math.max(0, Math.min(1, k)) * (RAMP.length - 1);
    var i = Math.min(Math.floor(k), RAMP.length - 2);
    return mix(RAMP[i], RAMP[i + 1], k - i);
  }

  /* ---------- Speedup over the fastest baseline, 8 GPUs ---------- */
  function heat(s) { return ramp(Math.log(Math.min(Math.max(s, 1), 3)) / Math.log(3)); }
  function variantBucket(v) {
    if (v === 'Uly') return 'Uly';
    if (v === 'AG') return 'AG';
    if (v === 'pass-Q') return 'pass-Q';
    if (v.indexOf('u =') === 0) return 'Uly\u00d7PQ';
    if (v.indexOf('\u00d7AG') !== -1) return 'Uly\u00d7AG';
    return v;
  }
  function modemap(root) {
    var letters = 'abcd';
    var allCells = [];
    var tip = el('div', 'hm-tip');
    tip.setAttribute('aria-hidden', 'true');
    document.body.appendChild(tip);

    var filters = el('div', 'hm-filters');
    var activeFilter = 'All';
    ['All', 'Uly', 'AG', 'pass-Q', 'Uly\u00d7PQ', 'Uly\u00d7AG'].forEach(function (name) {
      var b = el('button', 'hm-filter', name);
      b.type = 'button';
      b.setAttribute('aria-pressed', String(name === 'All'));
      b.addEventListener('click', function () {
        activeFilter = name;
        [].slice.call(filters.children).forEach(function (x) { x.setAttribute('aria-pressed', String(x.textContent === name)); });
        allCells.forEach(function (item) {
          item.el.classList.toggle('is-dim', name !== 'All' && item.bucket !== name);
        });
      });
      filters.appendChild(b);
    });
    root.appendChild(filters);

    function showTip(ev, info) {
      tip.innerHTML = '<b>' + info.s.toFixed(2) + '\u00d7</b> &middot; ' + info.v +
        '<span class="tip-sub">' + info.shape + '</span>';
      var x = Math.min(ev.clientX + 14, window.innerWidth - 270);
      var y = Math.min(ev.clientY + 14, window.innerHeight - 90);
      tip.style.left = Math.max(10, x) + 'px';
      tip.style.top = Math.max(10, y) + 'px';
      tip.classList.add('is-open');
    }
    function hideTip() { tip.classList.remove('is-open'); }

    D.modemap.forEach(function (p, n) {
      var box = el('div', 'hm hm-' + n);
      box.appendChild(el('h3', 'fig-title', '(' + letters[n] + ') ' + p.title));
      var g = el('div', 'hm-grid');
      g.style.gridTemplateColumns = 'max-content repeat(' + p.cols.length + ', minmax(0, 1fr))';
      if (p.groups.length) {
        g.appendChild(el('span'));
        p.groups.forEach(function (gr) {
          var h = el('span', 'hm-group', gr[2]); h.style.gridColumn = (gr[0] + 2) + ' / ' + (gr[1] + 2); g.appendChild(h);
        });
      }
      function formatShape(r, ci) {
        var col = p.cols[ci];
        var gr = null;
        for (var gi = 0; gi < p.groups.length; gi++) {
          if (ci >= p.groups[gi][0] && ci < p.groups[gi][1]) { gr = p.groups[gi][2]; break; }
        }
        if (p.xname === 'keys' && gr) {
          var m = gr.match(/^([^,]+),\s*([^\s]+)\s+new tokens$/);
          return m ? r + ' \u00b7 ' + m[1] + ' \u00b7 Q = ' + m[2] + ', KV = ' + col
                   : r + ' \u00b7 ' + gr + ' \u00b7 KV = ' + col;
        }
        if (p.xname === 'cache') {
          var parts = r.split(',').map(function (s) { return s.trim(); });
          return parts.length === 2
            ? parts[0] + ' heads \u00b7 Q = ' + parts[1] + ', KV = ' + col
            : r + ' \u00b7 KV = ' + col;
        }
        if (p.xname === 'tokens' || p.xname === 'prompt') {
          return r + (gr ? ' \u00b7 ' + gr : '') + ' \u00b7 Q = KV = ' + col;
        }
        return r + (gr ? ' \u00b7 ' + gr : '') + ' \u00b7 ' + col + ' ' + p.xname;
      }
      p.rows.forEach(function (r, i) {
        g.appendChild(el('span', 'hm-row', r));
        p.cells[i].forEach(function (c, ci) {
          var cell = el('span', 'hm-cell' + (c.s >= 1.85 ? ' dark' : ''));
          cell.style.background = heat(c.s);
          cell.appendChild(el('b', null, c.s.toFixed(2) + '\u00d7'));
          cell.appendChild(el('i', null, c.v));
          var info = { s: c.s, v: c.v, shape: formatShape(r, ci) };
          cell.addEventListener('mouseenter', function (ev) { showTip(ev, info); });
          cell.addEventListener('mousemove', function (ev) { showTip(ev, info); });
          cell.addEventListener('mouseleave', hideTip);
          allCells.push({ el: cell, bucket: variantBucket(c.v) });
          g.appendChild(cell);
        });
      });
      g.appendChild(el('span', 'hm-xname', p.xname));
      p.cols.forEach(function (c) { g.appendChild(el('span', 'hm-col', c)); });
      box.appendChild(g);
      root.appendChild(box);
    });
    var key = el('div', 'hm hm-key');
    key.appendChild(el('h3', 'fig-title', 'Speedup over the fastest baseline'));
    var bar = el('div', 'hm-bar');
    var stops = []; for (var i = 0; i <= 10; i++) stops.push(ramp(i / 10) + ' ' + (i * 10) + '%');
    bar.style.background = 'linear-gradient(to right, ' + stops.join(', ') + ')';
    key.appendChild(bar);
    var ticks = el('div', 'hm-ticks');
    [[1, '1\u00d7'], [1.5, '1.5\u00d7'], [2, '2\u00d7'], [3, '\u22653\u00d7']].forEach(function (t) {
      var s = el('span', null, t[1]); s.style.left = (100 * Math.log(t[0]) / Math.log(3)) + '%'; ticks.appendChild(s);
    });
    key.appendChild(ticks);
    key.appendChild(el('h3', 'fig-title', 'Variant in each cell'));
    var dl = el('dl', 'hm-variants');
    [['Uly', 'Ulysses'], ['AG', 'K/V all-gather'], ['pass-Q', 'pass-Q'], ['u = 2, 4', 'Ulysses groups of u GPUs, pass-Q across groups'],
      ['UlyuxAG', 'Ulysses groups of u GPUs, K/V all-gather across groups']].forEach(function (v) {
      dl.appendChild(el('dt', null, v[0].replace('UlyuxAG', 'Ulyu\u00d7AG'))); dl.appendChild(el('dd', null, v[1]));
    });
    key.appendChild(dl);
    root.appendChild(key);
  }

  /* ---------- End-to-end latency reduction (Unlocked / Locked toggle) ---------- */
  function e2e(root) {
    var wrap = el('div', 'e2e-wrap');
    var toggle = el('div', 'e2e-toggle');
    var mode = 'unlocked';
    var holder = el('div');
    holder.style.width = '100%';

    function renderTable(data) {
      holder.innerHTML = '';
      var t = el('table', 'e2e');
      var head = el('tr');
      head.appendChild(el('th', 'e2e-model', 'model'));
      head.appendChild(el('th', 'e2e-fw', 'framework'));
      D.e2e.gpus.forEach(function (n) { head.appendChild(el('th', 'e2e-n', n + ' GPUs')); });
      var thead = el('thead'); thead.appendChild(head); t.appendChild(thead);
      function group(list, label) {
        var body = el('tbody');
        if (label) { var tr = el('tr', 'e2e-sub'); var th = el('th', null, label); th.colSpan = 2 + D.e2e.gpus.length; tr.appendChild(th); body.appendChild(tr); }
        list.forEach(function (m) {
          m.rows.forEach(function (r, i) {
            var tr = el('tr', i === 0 ? 'e2e-first' : null);
            tr.appendChild(el('td', 'e2e-model', i === 0 ? m.model : ''));
            tr.appendChild(el('td', 'e2e-fw', r.fw));
            r.cells.forEach(function (p) {
              var td = el('td', 'e2e-cell');
              if (p == null) { td.textContent = '\u2013'; td.classList.add('none'); }
              else {
                var k = Math.min(Math.max(p / 45, 0), 1);
                td.textContent = String(p).replace('-', '\u2212') + '%';
                td.style.background = ramp(0.75 * k);
                if (0.75 * k > 0.5) td.classList.add('dark');
                else td.style.color = '#0f1b33';
              }
              tr.appendChild(td);
            });
            body.appendChild(tr);
          });
        });
        t.appendChild(body);
      }
      group(data.video, 'video and image models');
      group(data.llm, 'language models, prompt length');
      holder.appendChild(t);
    }

    [['unlocked', 'Unlocked clocks'], ['locked', 'Locked 1350 MHz']].forEach(function (opt) {
      var b = el('button', null, opt[1]);
      b.type = 'button';
      b.setAttribute('aria-pressed', String(opt[0] === mode));
      b.addEventListener('click', function () {
        mode = opt[0];
        [].slice.call(toggle.children).forEach(function (x, idx) {
          x.setAttribute('aria-pressed', String((idx === 0 ? 'unlocked' : 'locked') === mode));
        });
        renderTable(D.e2e[mode]);
      });
      toggle.appendChild(b);
    });

    wrap.appendChild(toggle);
    wrap.appendChild(holder);
    root.appendChild(wrap);
    renderTable(D.e2e[mode] || D.e2e);
  }

  /* ---------- Scaling and parallel efficiency ---------- */
  var OURS = '#b45309';
  var LIB = { 'TRT-LLM': '#1d5fa8', 'DeepSpeed': '#0f766e', 'MagiAttention': '#5b50b8', 'PyTorch CP': '#a3338f',
    'xDiT': '#a16207', 'Head-split cache': '#4a566b', 'Fast-Ulysses': '#8895ab', 'TE': '#3f7d3a' };
  function isOurs(label) { return label === 'FCP' || label === 'LCP'; }
  function colorOf(label) {
    if (isOurs(label)) return OURS;
    var lib = label.replace(/ \(.*\)$/, '');
    return LIB[lib] || '#8895ab';
  }
  var NS = 'http://www.w3.org/2000/svg';
  function s(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function marker(g, m, x, y, c) {
    if (m === 'o') s('circle', { cx: x, cy: y, r: 2.6, fill: c }, g);
    else if (m === 's') s('rect', { x: x - 2.3, y: y - 2.3, width: 4.6, height: 4.6, fill: c }, g);
    else if (m === '^') s('path', { d: 'M' + x + ' ' + (y - 3) + 'l3 5.2h-6z', fill: c }, g);
  }
  function panel(p, first) {
    var W = 260, H = 176, L = first ? 34 : 10, R = 10, T = 8, B = 22;
    var svg = s('svg', { viewBox: '0 0 ' + W + ' ' + H, class: 'eff-svg', role: 'img', 'aria-label': p.title });
    var lx = p.xlog ? Math.log : function (v) { return v; };
    var x0 = lx(p.xlim[0]), x1 = lx(p.xlim[1]);
    function X(v) { return L + (lx(v) - x0) / (x1 - x0) * (W - L - R); }
    function Y(v) { return T + (1 - (v - p.ylim[0]) / (p.ylim[1] - p.ylim[0])) * (H - T - B); }
    p.yticks.forEach(function (v) {
      s('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: 'grid' }, svg);
      if (first) s('text', { x: L - 5, y: Y(v) + 3.5, 'text-anchor': 'end', class: 'tick' }, svg).textContent =
        p.ylim[1] > 50 ? v + '%' : v + '\u00d7';
    });
    p.xticks.forEach(function (v, i) {
      s('text', { x: X(v), y: H - 6, 'text-anchor': 'middle', class: 'tick' }, svg).textContent = p.xticklabels[i];
    });
    function path(xs, ys) {
      var d = '';
      xs.forEach(function (x, i) { if (x == null || ys[i] == null) return; d += (d ? 'L' : 'M') + X(x).toFixed(1) + ' ' + Y(ys[i]).toFixed(1); });
      return d;
    }
    p.bands.forEach(function (b) {
      var top = path(b.x, b.y2), back = b.x.slice().reverse(), bottom = path(back, b.y1.slice().reverse()).replace(/^M/, 'L');
      s('path', { d: top + bottom + 'Z', class: b.color === '#fbe6e8' ? 'lead' : 'bound' }, svg);
    });
    var named = [];
    p.lines.forEach(function (l) {
      if (!l.label) { s('path', { d: path(l.x, l.y), class: 'other' }, svg); return; }
      named.push(l);
    });
    named.sort(function (a, b) { return isOurs(a.label) - isOurs(b.label); });
    named.forEach(function (l) {
      var cls = l.label === 'Linear scaling' ? 'ideal' : l.label === 'FA4 without communication' ? 'local' : 'lib';
      var c = cls === 'lib' ? colorOf(l.label) : null;
      var e = s('path', { d: path(l.x, l.y), class: cls + (isOurs(l.label) ? ' ours' : '') + (l.ls === '--' ? ' dash' : '') }, svg);
      if (c) e.setAttribute('stroke', c);
      if (l.marker && c) { var g = s('g', {}, svg); l.x.forEach(function (x, i) { if (x != null && l.y[i] != null) marker(g, l.marker, X(x), Y(l.y[i]), c); }); }
    });
    p.notes.forEach(function (n) {
      var eff = p.ylim[1] > 50, tx = eff ? X(n.x) : X(n.x) + 6, ty = eff ? Y(n.y) - 6 : Y(n.y) + 4;
      if (eff && tx > W - R - 12) tx = W - R - 12;
      s('text', { x: tx, y: ty, 'text-anchor': eff ? 'middle' : 'start', class: 'note' }, svg).textContent = n.text;
    });
    return svg;
  }
  function efficiency(root) {
    var rows = [['Speedup over one GPU, by number of GPUs', 0, 4], ['Parallel efficiency at 8 GPUs, by sequence length', 4, 8],
      ['Parallel efficiency at 8 GPUs, by keys per call', 8, 12], ['Parallel efficiency at 8 GPUs, by prompt length and tokens in the KV cache', 12, 16]];
    var seen = {}, legend = el('ul', 'eff-legend');
    [['LCP', 'lib ours'], ['FA4 without communication', 'local'], ['Linear scaling', 'ideal']].forEach(function (k) {
      var li = el('li'); var sw = s('svg', { viewBox: '0 0 24 8', class: 'sw' }); s('line', { x1: 1, x2: 23, y1: 4, y2: 4, class: k[1] }, sw);
      if (k[0] === 'LCP') sw.lastChild.setAttribute('stroke', OURS);
      li.appendChild(sw); li.appendChild(el('span', null, k[0])); legend.appendChild(li); seen[k[0]] = 1;
    });
    seen['FCP'] = 1;
    D.efficiency.forEach(function (p) {
      p.lines.forEach(function (l) {
        if (!l.label || seen[l.label]) return;
        seen[l.label] = 1;
        var li = el('li'); var sw = s('svg', { viewBox: '0 0 24 8', class: 'sw' }), c = colorOf(l.label);
        s('line', { x1: 1, x2: 23, y1: 4, y2: 4, class: 'lib' + (l.ls === '--' ? ' dash' : ''), stroke: c }, sw);
        marker(sw, l.marker, 12, 4, c);
        li.appendChild(sw); li.appendChild(el('span', null, l.label)); legend.appendChild(li);
      });
    });
    var li = el('li'); var sw = s('svg', { viewBox: '0 0 24 8', class: 'sw' }); s('line', { x1: 1, x2: 23, y1: 4, y2: 4, class: 'other' }, sw);
    li.appendChild(sw); li.appendChild(el('span', null, 'other libraries')); legend.appendChild(li);
    li = el('li'); sw = s('svg', { viewBox: '0 0 24 8', class: 'sw' }); s('rect', { x: 1, y: 0, width: 22, height: 8, class: 'lead' }, sw);
    li.appendChild(sw); li.appendChild(el('span', null, 'lead of LCP over the fastest baseline')); legend.appendChild(li);
    root.appendChild(legend);
    rows.forEach(function (r) {
      root.appendChild(el('h3', 'fig-title eff-row', r[0]));
      var grid = el('div', 'eff-grid');
      D.efficiency.slice(r[1], r[2]).forEach(function (p, i) {
        var cell = el('div', 'eff-cell');
        cell.appendChild(el('p', 'eff-title', p.title));
        cell.appendChild(panel(p, i === 0));
        grid.appendChild(cell);
      });
      root.appendChild(grid);
    });
  }

  var m = document.getElementById('fig-modemap'), e = document.getElementById('fig-e2e'), f = document.getElementById('fig-eff');
  if (m) modemap(m);
  if (e) e2e(e);
  if (f) efficiency(f);
})();
