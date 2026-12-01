/* Explainer player. Draws the chapters of video/ live on a canvas, so seeking is exact.
 * Chapter links: the row above the stage, ticks on the scrub line and the URL hash (#<chapter id>, for example #fused-ulysses).
 * Plays only while the player is at least 25 % on screen and the tab is visible. With prefers-reduced-motion
 * it starts paused. Narration is on by default and its current sentence shows under the play bar; browsers hold it back until the first click or key press on the page. The animation keeps its own clock and the audio
 * follows it, so a failed audio seek never moves the animation. Needs video/core.js and the chapter files. */
(function () {
  'use strict';

  var V = window.FCPV;
  var root = document.getElementById('player');
  if (!root) return;
  var stage = root.querySelector('.stage'), cv = stage.querySelector('canvas'), ctx = cv.getContext('2d');
  var btn = root.querySelector('.pp'), range = root.querySelector('input[type=range]');
  var ticks = root.querySelector('.ticks'), timeEl = root.querySelector('.time'), rail = root.querySelector('.rail');
  var snd = root.querySelector('.snd'), fsBtn = root.querySelector('.fs'), capEl = root.querySelector('.cap'), sndLbl = snd && snd.querySelector('.lbl'), audio = root.querySelector('audio.narration'), sound = !!audio;
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)');

  var total = V.layout(), t = 0, playing = !reduce.matches, visible = false, last = null, current = null;

  function fmt(s) { s = Math.floor(s); return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0'); }

  /* ---------- Rail (two strips: Prior methods, then LCP ours) and ticks ---------- */
  var links = {};
  var prior = V.chapters.filter(function (c) { return c.group !== 'LCP'; });
  var ours = V.chapters.filter(function (c) { return c.group === 'LCP'; });
  function addStrip(title, list, cls) {
    if (!list.length) return;
    var row = document.createElement('div');
    row.className = 'rail-row' + (cls ? ' ' + cls : '');
    var tag = document.createElement('span');
    tag.className = 'rail-tag';
    tag.textContent = title;
    row.appendChild(tag);
    var track = document.createElement('div');
    track.className = 'rail-track';
    list.forEach(function (c) {
      var a = document.createElement('a');
      a.href = '#' + c.id;
      a.textContent = c.label;
      var d = document.createElement('span');
      d.className = 'dur';
      d.textContent = fmt(c.duration);
      a.appendChild(d);
      a.addEventListener('click', function (e) {
        e.preventDefault();
        history.replaceState(null, '', '#' + c.id);
        seek(c.start);
        setPlaying(true);
      });
      track.appendChild(a);
      links[c.id] = a;
    });
    row.appendChild(track);
    rail.appendChild(row);
  }
  addStrip('Prior methods', prior, 'is-prior');
  addStrip('LCP (ours)', ours, 'is-ours');
  V.chapters.forEach(function (c, i) {
    if (i === 0) return;
    var tick = document.createElement('i'); tick.style.left = (100 * c.start / total) + '%'; ticks.appendChild(tick);
  });

  /* ---------- Drawing ---------- */
  function size() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var cw = stage.clientWidth, ch = stage.clientHeight;
    var fitW = ch > 0 ? Math.min(cw, ch * 16 / 9) : cw;
    var w = Math.max(1, Math.round(fitW * dpr));
    if (cv.width !== w) { cv.width = w; cv.height = Math.round(w * 9 / 16); }
  }
  function paint() {
    size();
    ctx.setTransform(cv.width / 1920, 0, 0, cv.width / 1920, 0, 0);
    V.drawAt(ctx, Math.min(t, total - 1e-3));
    if (!dragging) range.value = String(Math.round(1000 * t / total));
    range.style.setProperty('--p', (100 * t / total) + '%');
    timeEl.textContent = fmt(t) + ' / ' + fmt(total);
    if (capEl && V.caption) { var cap = V.caption(Math.min(t, total - 1e-3)); if (capEl.textContent !== cap) capEl.textContent = cap; }
    var c = V.at(t);
    if (c !== current) {
      if (current) links[current.id].removeAttribute('aria-current');
      links[c.id].setAttribute('aria-current', 'true');
      current = c;
    }
  }
  function running() { return playing && visible && !document.hidden; }
  function syncAudio() {
    if (!audio) return;
    if (sound && running()) {
      if (!audio.seeking && Math.abs(audio.currentTime - t) > 0.3) audio.currentTime = t;
      if (audio.paused) audio.play().catch(function () {});
    } else if (!audio.paused) audio.pause();
  }
  function frame(now) {
    if (running()) {
      if (last != null) t += (now - last) / 1000;
      if (t >= total) { t = total; setPlaying(false); }
      last = now;
      paint();
    } else last = null;
    syncAudio();
    requestAnimationFrame(frame);
  }

  function seek(s) { t = V.clamp(s, 0, total - 1e-3); last = null; if (audio && sound) audio.currentTime = t; paint(); }
  function setPlaying(p) {
    playing = p; last = null;
    btn.setAttribute('aria-pressed', String(p));
    btn.setAttribute('aria-label', p ? 'Pause' : 'Play');
  }
  function showSound() {
    if (!snd) return;
    snd.setAttribute('aria-pressed', String(sound));
    snd.setAttribute('aria-label', sound ? 'Turn sound off' : 'Turn sound on');
    if (sndLbl) sndLbl.textContent = sound ? 'Sound on' : 'Sound off';
  }
  function setSound(on) {
    sound = on;
    showSound();
    if (on) { audio.currentTime = t; setPlaying(true); }
    syncAudio();
  }

  btn.addEventListener('click', function () { if (!playing && t >= total - 0.01) seek(0); setPlaying(!playing); });
  if (snd && audio) snd.addEventListener('click', function () { setSound(!sound); });
  else if (snd) snd.hidden = true;
  if (fsBtn) {
    var syncFs = function () {
      var active = (document.fullscreenElement || document.webkitFullscreenElement) === root;
      fsBtn.setAttribute('aria-pressed', String(active));
      fsBtn.setAttribute('aria-label', active ? 'Exit fullscreen' : 'Enter fullscreen');
      var lbl = fsBtn.querySelector('span');
      if (lbl) lbl.textContent = active ? 'Exit' : 'Fullscreen';
      paint();
    };
    fsBtn.addEventListener('click', function () {
      var fsEl = document.fullscreenElement || document.webkitFullscreenElement;
      if (fsEl === root) {
        (document.exitFullscreen || document.webkitExitFullscreen || function () {}).call(document);
      } else {
        (root.requestFullscreen || root.webkitRequestFullscreen || function () {}).call(root);
      }
    });
    document.addEventListener('fullscreenchange', syncFs);
    document.addEventListener('webkitfullscreenchange', syncFs);
  }
  stage.addEventListener('click', function () { setPlaying(!playing); });
  stage.addEventListener('keydown', function (e) {
    if (e.key === ' ' || e.key === 'k') { e.preventDefault(); setPlaying(!playing); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); seek(t + 5); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); seek(t - 5); }
  });
  var dragging = false;
  range.addEventListener('pointerdown', function () { dragging = true; });
  window.addEventListener('pointerup', function () { dragging = false; });
  range.addEventListener('input', function () { seek(total * range.value / 1000); });
  window.addEventListener('resize', paint);
  new IntersectionObserver(function (es) { visible = es[0].intersectionRatio >= 0.25; }, { threshold: [0, 0.25, 0.5, 1] }).observe(stage);

  function fromHash() {
    var id = location.hash.slice(1), c = V.chapters.filter(function (x) { return x.id === id; })[0];
    if (!c) return;
    seek(c.start);
    root.scrollIntoView({ block: 'center' });
  }
  window.addEventListener('hashchange', fromHash);

  V.loadFonts('fonts/').then(function () {
    showSound();
    window.addEventListener('lcp-theme', paint);
  setPlaying(playing);
    fromHash();
    paint();
    requestAnimationFrame(frame);
  });
})();
