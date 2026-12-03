/* ISL Sign Recognition - browser frontend.
 * Plain JavaScript, no build step, no network access except to the app that served this page.
 * All dynamic text is inserted as text nodes (never innerHTML), so sign names cannot inject markup.
 */
'use strict';

/* =====================================================================
 * Helpers
 * ===================================================================== */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pct = (v) => `${Math.round((Number(v) || 0) * 100)}%`;

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, String(v));
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

/* Replace an element's children. Unlike Element.replaceChildren it skips null/false and flattens
 * arrays, so `cond ? node : null` and `rows.map(...)` can be passed straight in. */
function fill(el, ...kids) {
  const nodes = kids.flat(Infinity)
    .filter((k) => k !== null && k !== undefined && k !== false)
    .map((k) => (k instanceof Node ? k : document.createTextNode(String(k))));
  el.replaceChildren(...nodes);
  return el;
}

const CONTROL_NAMES = { __SPACE__: 'SPACE', __BACKSPACE__: 'BACKSPACE', __CLEAR__: 'CLEAR', __NOTHING__: 'REST POSE' };
const pretty = (name) => (name in CONTROL_NAMES ? CONTROL_NAMES[name] : String(name).replace(/_/g, ' '));
const shortName = (name) => { const t = pretty(name); return t.length > 7 ? `${t.slice(0, 6)}\u2026` : t; };
const SAFE_LABEL = /^[A-Za-z0-9_-]{1,40}$/;
const IMAGE_EXT = ['.jpg', '.jpeg', '.png', '.bmp', '.webp'];
const VIDEO_EXT = ['.mp4', '.mov', '.avi', '.mkv', '.webm'];
const extOf = (name) => {
  const i = String(name).lastIndexOf('.');
  return i < 0 ? '' : String(name).slice(i).toLowerCase();
};

class ApiError extends Error {
  constructor(message, status = 0, fix = '') {
    super(message);
    this.status = status;
    this.fix = fix;
  }
}

async function api(path, { method = 'GET', json, body, headers } = {}) {
  const opts = { method, headers: { ...(headers || {}) } };
  if (json !== undefined) {
    opts.body = JSON.stringify(json);
    opts.headers['Content-Type'] = 'application/json';
  } else if (body !== undefined) {
    opts.body = body;
  }
  let res;
  try {
    res = await fetch(path, opts);
  } catch (_) {
    throw new ApiError('Cannot reach the ISL app. Is it still running in your terminal?', 0);
  }
  let data = null;
  try { data = await res.json(); } catch (_) { /* not JSON */ }
  if (!res.ok) throw new ApiError((data && data.error) || `Request failed (HTTP ${res.status})`, res.status, (data && data.fix) || '');
  return data;
}

async function pollJob(id, onTick, every = 600) {
  for (;;) {
    const job = await api(`/api/jobs/${id}`);
    if (onTick) onTick(job);
    if (job.status !== 'running') return job;
    await sleep(every);
  }
}

function toast(message, kind = 'info', detail = '') {
  const el = h('div', { class: `toast ${kind}`, role: 'status' }, message, detail ? h('small', {}, detail) : null);
  const stack = $('#toasts');
  stack.append(el);
  while (stack.children.length > 3) stack.firstElementChild.remove();
  setTimeout(() => el.remove(), kind === 'bad' ? 8000 : 4000);
}

function errorToast(err) {
  toast(err.message || String(err), 'bad', err.fix || '');
}

function debounce(fn, ms) {
  let t = null;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = h('a', { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

async function downloadFrom(path, filename) {
  let res;
  try { res = await fetch(path); } catch (_) { throw new ApiError('Cannot reach the ISL app.'); }
  if (!res.ok) {
    let msg = `Download failed (HTTP ${res.status})`;
    try { msg = (await res.json()).error || msg; } catch (_) { /* ignore */ }
    throw new ApiError(msg, res.status);
  }
  downloadBlob(await res.blob(), filename);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (_) {
    const ta = h('textarea', { style: { position: 'fixed', opacity: '0' } });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (_) { ok = false; }
    ta.remove();
    return ok;
  }
}

/* =====================================================================
 * App state, status chips, banner, tabs
 * ===================================================================== */

const TABS = ['live', 'enroll', 'upload', 'data', 'train', 'system'];
const App = { tab: null, status: null, labels: null, names: new Set() };

function canonicalName(name) {
  if (App.names.has(name)) return name;
  const up = name.toUpperCase();
  return App.names.has(up) ? up : name;
}

function renderChips(s) {
  const model = (el, kind, m) => {
    if (m.exists) {
      const acc = m.holdout_accuracy !== null && m.holdout_accuracy !== undefined ? ` \u00b7 ${pct(m.holdout_accuracy)}` : '';
      el.textContent = `${kind}: ${m.classes ?? '?'} signs${acc}`;
      el.className = 'chip ok';
    } else {
      el.textContent = `${kind}: not trained`;
      el.className = 'chip warn';
    }
  };
  model($('#chipStatic'), 'static', s.models.static);
  model($('#chipDynamic'), 'dynamic', s.models.dynamic);
  const busy = $('#chipBusy');
  if (s.job) {
    busy.textContent = `${s.job.kind}: ${s.job.progress || 'working'}\u2026`;
    busy.className = 'chip busy';
  } else if (s.enrolling) {
    busy.textContent = 'recording';
    busy.className = 'chip busy';
  } else {
    busy.className = 'chip hidden';
  }
}

async function refreshStatus() {
  try {
    App.status = await api('/api/status');
    renderChips(App.status);
    for (const seg of $$('#headSeg button')) seg.classList.toggle('on', seg.dataset.head === App.status.head);
    return App.status;
  } catch (err) {
    const el = $('#chipStatic');
    el.textContent = 'server offline';
    el.className = 'chip bad';
    $('#chipDynamic').className = 'chip hidden';
    return null;
  }
}

function showBanner({ title, body = '', kind = 'warn', action = null }) {
  const banner = $('#banner');
  banner.className = `banner${kind === 'bad' ? ' bad' : ''}`;
  $('#bannerTitle').textContent = title;
  $('#bannerBody').textContent = body;
  const btn = $('#bannerAction');
  if (action) {
    btn.textContent = action.label;
    btn.onclick = action.run;
    btn.classList.remove('hidden');
  } else {
    btn.classList.add('hidden');
  }
}
const hideBanner = () => $('#banner').classList.add('hidden');

function showHandModelBanner(err) {
  showBanner({
    title: 'The hand-tracking model is not available.',
    body: `${err.message} ${err.fix || ''}`.trim(),
    action: { label: 'Download hand model', run: () => fetchHandModel() },
  });
}

async function fetchHandModel(statusEl = null) {
  const say = (t) => { if (statusEl) statusEl.textContent = t; };
  try {
    say('Starting download\u2026');
    const job = await api('/api/system/fetch-model', { method: 'POST' });
    const done = await pollJob(job.id, (j) => say(j.progress || 'Downloading\u2026'));
    if (done.status === 'error') throw new ApiError(done.error);
    say('Downloaded.');
    toast('Hand model downloaded. You can start the camera now.', 'ok');
    hideBanner();
    await refreshStatus();
    if (App.tab === 'system') System.load();
  } catch (err) {
    say(err.message);
    errorToast(err);
  }
}

function showTab(name) {
  if (!TABS.includes(name)) name = 'live';
  const prev = App.tab;
  if (prev === name) return;
  if (prev === 'live') Live.stop();
  if (prev === 'enroll') Enroll.leave();
  if (name !== 'live' && name !== 'enroll') Cam.stop();

  App.tab = name;
  for (const btn of $$('.tab-btn')) btn.setAttribute('aria-selected', String(btn.dataset.tab === name));
  for (const sec of $$('.tab')) sec.classList.toggle('active', sec.id === `tab-${name}`);

  refreshStatus();
  if (name === 'enroll') Enroll.enter();
  if (name === 'upload') Upload.enter();
  if (name === 'data') Data.load();
  if (name === 'train') Train.enter();
  if (name === 'system') System.load();
}

function goTab(name) {
  if (location.hash === `#${name}`) showTab(name);
  else location.hash = name;
}

async function loadLabels() {
  try {
    App.labels = await api('/api/labels');
    App.names = new Set(App.labels.inventory.map((l) => l.name));
    const list = $('#labelList');
    fill(list, ...App.labels.inventory.map((l) => h('option', { value: l.name })));
  } catch (err) {
    errorToast(err);
  }
  return App.labels;
}

function sampleCount(name) {
  if (!App.labels) return 0;
  const hit = App.labels.inventory.find((l) => l.name === name) || App.labels.custom.find((l) => l.name === name);
  return hit ? hit.samples : 0;
}

/* =====================================================================
 * Camera, frame streaming, landmark overlay
 * ===================================================================== */

const CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

function cameraErrorMessage(err) {
  const name = err && err.name;
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Camera permission was blocked. Click the camera icon in the address bar, allow it, then try again.';
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No camera was found on this computer.';
  if (name === 'NotReadableError' || name === 'AbortError') {
    return 'The camera is busy. Close other apps or tabs that use it (Zoom, Teams, another browser) and try again.';
  }
  return (err && err.message) || 'The camera could not be started.';
}

const Cam = {
  stream: null,
  async start() {
    if (this.stream && this.stream.active) return this.stream;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('This browser cannot use the camera here. Open the app at http://localhost:5000 in Chrome, Edge or Firefox.');
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: 'user' },
      audio: false,
    });
    return this.stream;
  },
  async attach(video, stage) {
    if (video.srcObject !== this.stream) video.srcObject = this.stream;
    try { await video.play(); } catch (_) { /* autoplay policies: muted video is allowed */ }
    const fit = () => {
      if (video.videoWidth && video.videoHeight) stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    };
    fit();
    video.onloadedmetadata = fit;
    stage.classList.toggle('mirrored', !!(App.status && App.status.mirror_preview));
  },
  stop() {
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
    for (const v of [$('#liveVideo'), $('#enrollVideo')]) v.srcObject = null;
  },
};

const grabCanvas = document.createElement('canvas');
const grabCtx = grabCanvas.getContext('2d');

function captureBlob(video, maxWidth = 640, quality = 0.7) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh || video.readyState < 2) return Promise.resolve(null);
  const w = Math.min(maxWidth, vw);
  const hgt = Math.round((w * vh) / vw);
  if (grabCanvas.width !== w || grabCanvas.height !== hgt) {
    grabCanvas.width = w;
    grabCanvas.height = hgt;
  }
  grabCtx.drawImage(video, 0, 0, w, hgt);
  return new Promise((resolve) => grabCanvas.toBlob(resolve, 'image/jpeg', quality));
}

/* Sends one frame at a time and waits for the answer, so a slow computer
 * simply runs at a lower frame rate instead of building a backlog. */
class FrameLoop {
  constructor(video, endpoint, { onResult, onError, minInterval = 30 }) {
    this.video = video;
    this.endpoint = endpoint;
    this.onResult = onResult;
    this.onError = onError;
    this.minInterval = minInterval;
    this.running = false;
  }

  start() {
    if (this.running) return;
    this.running = true;
    this._run();
  }

  stop() { this.running = false; }

  async _run() {
    let previous = performance.now();
    while (this.running) {
      const began = performance.now();
      try {
        const blob = await captureBlob(this.video);
        if (!this.running) return;
        if (!blob) { await sleep(60); continue; }
        const res = await fetch(this.endpoint, { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, body: blob });
        let data = null;
        try { data = await res.json(); } catch (_) { /* ignore */ }
        if (!res.ok) throw new ApiError((data && data.error) || `HTTP ${res.status}`, res.status, (data && data.fix) || '');
        if (!this.running) return;
        const finished = performance.now();
        this.onResult(data, finished - began, finished - previous);
        previous = finished;
      } catch (err) {
        if (this.running) {
          this.running = false;
          this.onError(err instanceof ApiError ? err : new ApiError('Lost the connection to the ISL app.', 0));
        }
        return;
      }
      const spent = performance.now() - began;
      if (spent < this.minInterval) await sleep(this.minInterval - spent);
    }
  }
}

function drawHands(canvas, hands) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const hgt = canvas.clientHeight;
  const pw = Math.round(w * dpr);
  const ph = Math.round(hgt * dpr);
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, hgt);
  const css = getComputedStyle(document.documentElement);
  const colours = { right: css.getPropertyValue('--right').trim() || '#2dd4bf', left: css.getPropertyValue('--left').trim() || '#f5a524' };
  for (const hand of hands || []) {
    const colour = colours[hand.slot] || colours.right;
    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    ctx.lineWidth = 2.5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    for (const [a, b] of CONNECTIONS) {
      ctx.moveTo(hand.points[a][0] * w, hand.points[a][1] * hgt);
      ctx.lineTo(hand.points[b][0] * w, hand.points[b][1] * hgt);
    }
    ctx.stroke();
    for (const [x, y] of hand.points) {
      ctx.beginPath();
      ctx.arc(x * w, y * hgt, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function clearCanvas(canvas) {
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
}

/* =====================================================================
 * Live recognition
 * ===================================================================== */

const TUNE = [
  { key: 'stable_frames', label: 'Frames a sign must be held before it counts', min: 1, max: 30, step: 1, fmt: (v) => String(Math.round(v)) },
  { key: 'static_confidence', label: 'Minimum confidence, held poses', min: 0.3, max: 0.99, step: 0.01, fmt: pct },
  { key: 'dynamic_confidence', label: 'Minimum confidence, movements', min: 0.3, max: 0.99, step: 0.01, fmt: pct },
  { key: 'commit_cooldown_s', label: 'Pause after each sign (seconds)', min: 0, max: 3, step: 0.05, fmt: (v) => `${Number(v).toFixed(2)} s` },
  { key: 'auto_space_after_s', label: 'Word break when hands leave (seconds)', min: 0.3, max: 6, step: 0.1, fmt: (v) => `${Number(v).toFixed(1)} s` },
  { key: 'motion_threshold', label: 'Movement needed to use the dynamic head', min: 0.002, max: 0.2, step: 0.002, fmt: (v) => Number(v).toFixed(3) },
  { key: 'repeat_requires_break', label: 'Release a sign before the same one can repeat', type: 'bool' },
];

const Live = {
  loop: null,
  lastText: '',
  pending: {},
  fps: 0,

  async start() {
    try {
      await Cam.start();
    } catch (err) {
      toast(cameraErrorMessage(err), 'bad');
      return;
    }
    await Cam.attach($('#liveVideo'), $('#liveStage'));
    $('#liveIdle').classList.add('hidden');
    $('#liveStart').classList.add('hidden');
    $('#liveStop').classList.remove('hidden');
    this.fps = 0;
    this.loop = new FrameLoop($('#liveVideo'), '/api/recognize', {
      onResult: (data, latency, interval) => this.onResult(data, latency, interval),
      onError: (err) => this.onError(err),
    });
    this.loop.start();
  },

  stop() {
    if (this.loop) this.loop.stop();
    this.loop = null;
    $('#liveIdle').classList.remove('hidden');
    $('#liveStart').classList.remove('hidden');
    $('#liveStop').classList.add('hidden');
    $('#livePill').classList.add('hidden');
    $('#liveStats').textContent = '';
    clearCanvas($('#liveOverlay'));
  },

  stopAll() {
    this.stop();
    Cam.stop();
  },

  onError(err) {
    this.stop();
    if (err.status === 503) showHandModelBanner(err);
    else errorToast(err);
  },

  onResult(d, latency, interval) {
    drawHands($('#liveOverlay'), d.hands);
    this.fps = this.fps ? this.fps * 0.85 + (1000 / Math.max(interval, 1)) * 0.15 : 1000 / Math.max(interval, 1);
    $('#liveStats').textContent = `${this.fps.toFixed(0)} frames/s \u00b7 ${latency.toFixed(0)} ms round trip`;

    const pill = $('#livePill');
    pill.classList.remove('hidden');
    pill.textContent = d.hands.length ? `${d.hands.length} hand${d.hands.length > 1 ? 's' : ''} detected` : 'No hands in view';

    const hasHands = d.hands.length > 0;
    const label = $('#predLabel');
    if (d.label && hasHands) {
      label.textContent = pretty(d.label);
      label.classList.remove('dim');
    } else {
      label.textContent = hasHands ? 'no match' : '\u2014';
      label.classList.add('dim');
    }
    const conf = hasHands && d.label ? d.confidence : 0;
    $('#predConf').style.width = `${conf * 100}%`;
    $('#predConfText').textContent = pct(conf);
    $('#gateFill').style.width = `${(hasHands ? d.gate : 0) * 100}%`;
    $('#gateText').textContent = pct(hasHands ? d.gate : 0);

    const badge = $('#predSource');
    if (d.source === 'static' || d.source === 'dynamic') {
      badge.textContent = d.source === 'static' ? 'held pose' : 'movement';
      badge.className = `badge ${d.source}`;
    } else {
      badge.textContent = hasHands ? (d.moving ? 'moving' : 'no match') : 'idle';
      badge.className = 'badge';
    }

    fill($('#predHands'), 
      ...(hasHands
        ? d.hands.map((hand) => h('span', { class: `hand-chip ${hand.slot}` }, `${hand.slot} hand`))
        : [h('span', { class: 'muted small' }, 'Show one or both hands to the camera.')]),
    );

    fill($('#topList'), 
      ...(hasHands ? d.top : []).map((t) => h('li', {},
        h('span', {}, pretty(t.label)),
        h('div', { class: 'bar' }, h('div', { class: 'fill', style: { width: `${t.p * 100}%` } })),
        h('span', { class: 'pct' }, pct(t.p)))),
    );

    const hint = $('#liveHint');
    if (!d.ready) {
      hint.classList.remove('hidden');
      fill(hint, 
        h('div', {}, 'No trained model yet, so nothing can be recognised. Teach it some signs first:'),
        h('button', { class: 'btn small primary', onClick: () => goTab('enroll') }, 'Record signs'),
        h('button', { class: 'btn small', onClick: () => goTab('upload') }, 'Upload photos'),
      );
    } else {
      hint.classList.add('hidden');
    }

    this.setText(d.text, !!d.commit);
  },

  setText(text, flash) {
    const box = $('#sentence');
    if (text !== this.lastText) {
      box.textContent = text;
      this.lastText = text;
    }
    if (flash) {
      box.classList.remove('flash');
      void box.offsetWidth; // restart the animation
      box.classList.add('flash');
    }
  },

  async action(name) {
    try {
      const out = await api(`/api/sentence/${name}`, { method: 'POST' });
      this.setText(out.text, false);
    } catch (err) {
      errorToast(err);
    }
  },

  buildTune(settings) {
    const box = $('#tuneBox');
    fill(box, );
    for (const t of TUNE) {
      const value = settings[t.key];
      if (t.type === 'bool') {
        const cb = h('input', { type: 'checkbox', id: `tune-${t.key}` });
        cb.checked = !!value;
        cb.addEventListener('change', () => this.queueTune(t.key, cb.checked));
        box.append(h('label', { class: 'check', for: `tune-${t.key}` }, cb, t.label));
        continue;
      }
      const out = h('output', { for: `tune-${t.key}` }, t.fmt(value));
      const input = h('input', { type: 'range', id: `tune-${t.key}`, min: t.min, max: t.max, step: t.step, value });
      input.addEventListener('input', () => {
        out.textContent = t.fmt(Number(input.value));
        this.queueTune(t.key, Number(input.value));
      });
      box.append(h('div', { class: 'tune' }, h('label', { for: `tune-${t.key}` }, t.label), out, input));
    }
  },

  queueTune(key, value) {
    this.pending[key] = value;
    this.flushTune();
  },

  flushTune: debounce(async () => {
    const values = Live.pending;
    Live.pending = {};
    try {
      await api('/api/settings', { method: 'POST', json: { values } });
    } catch (err) {
      errorToast(err);
      const s = await refreshStatus();
      if (s) Live.buildTune(s.settings);
    }
  }, 300),

  async saveTune() {
    try {
      const s = await refreshStatus();
      const out = await api('/api/settings', { method: 'POST', json: { values: s.settings, save: true } });
      toast('Settings saved as the default.', 'ok', out.saved_to || '');
    } catch (err) {
      errorToast(err);
    }
  },

  async setHead(mode) {
    try {
      await api('/api/head', { method: 'POST', json: { mode } });
      for (const b of $$('#headSeg button')) b.classList.toggle('on', b.dataset.head === mode);
    } catch (err) {
      errorToast(err);
    }
  },

  init() {
    $('#liveStart').onclick = () => this.start();
    $('#liveStop').onclick = () => this.stopAll();
    $('#btnSpace').onclick = () => this.action('space');
    $('#btnBackspace').onclick = () => this.action('backspace');
    $('#btnUndo').onclick = () => this.action('undo');
    $('#btnClear').onclick = () => this.action('clear');
    $('#btnCopy').onclick = async () => {
      const text = $('#sentence').textContent;
      if (!text.trim()) { toast('Nothing to copy yet.', 'info'); return; }
      toast((await copyText(text)) ? 'Copied to the clipboard.' : 'Could not copy automatically.', 'ok');
    };
    $('#btnDownload').onclick = () => {
      const text = $('#sentence').textContent;
      if (!text.trim()) { toast('Nothing to save yet.', 'info'); return; }
      downloadBlob(new Blob([`${text.trim()}\n`], { type: 'text/plain' }), 'isl_transcript.txt');
    };
    $('#tuneSave').onclick = () => this.saveTune();
    for (const b of $$('#headSeg button')) b.onclick = () => this.setHead(b.dataset.head);
  },
};

/* =====================================================================
 * Enroll (record signs from the browser camera)
 * ===================================================================== */

const PRESETS = [
  { label: 'Recommended start', spec: '__NOTHING__,A-Z,digits' },
  { label: 'Rest pose', spec: '__NOTHING__' },
  { label: 'Letters A\u2013Z', spec: 'A-Z' },
  { label: 'Digits 0\u20139', spec: 'digits' },
  { label: 'All words', spec: 'words' },
  { label: 'Movements only', spec: 'dynamic' },
  { label: 'Controls', spec: 'controls' },
];

const Enroll = {
  selected: [],
  info: {},
  active: false,
  loop: null,

  enter() {
    loadLabels().then(() => this.renderSelected());
    this.showSetup();
  },

  addInfos(infos) {
    let added = 0;
    for (const info of infos) {
      if (!this.info[info.name]) this.info[info.name] = info;
      if (!this.selected.includes(info.name)) { this.selected.push(info.name); added += 1; }
    }
    this.renderSelected();
    return added;
  },

  remove(name) {
    this.selected = this.selected.filter((n) => n !== name);
    this.renderSelected();
  },

  renderSelected() {
    const cloud = $('#selectedList');
    $('#selectedCount').textContent = `(${this.selected.length})`;
    $('#selectedEmpty').classList.toggle('hidden', this.selected.length > 0);
    $('#enrollStart').disabled = this.selected.length === 0;
    fill(cloud, ...this.selected.map((name) => {
      const info = this.info[name] || { kind: 'static' };
      const have = sampleCount(name);
      return h('span', { class: `sel-chip ${info.kind}`, title: info.kind === 'dynamic' ? 'movement' : 'held pose' },
        pretty(name), have ? h('small', {}, `${have}`) : null,
        h('button', { type: 'button', 'aria-label': `Remove ${name}`, onClick: () => this.remove(name) }, '\u00d7'));
    }));
  },

  async addSpec(spec) {
    if (!spec.trim()) return;
    try {
      const out = await api(`/api/labels/expand?spec=${encodeURIComponent(spec)}`);
      if (!out.labels.length) { toast(`"${spec}" did not match any signs.`, 'info'); return; }
      const added = this.addInfos(out.labels);
      toast(added ? `Added ${added} sign${added > 1 ? 's' : ''}.` : 'Those signs are already selected.', 'ok');
    } catch (err) {
      errorToast(err);
    }
  },

  addCustom() {
    const input = $('#customName');
    const raw = input.value.trim();
    if (!SAFE_LABEL.test(raw)) {
      toast('Use letters, digits, _ or - (up to 40 characters) for a sign name.', 'bad');
      return;
    }
    const name = canonicalName(raw);
    const known = App.labels && App.labels.inventory.find((l) => l.name === name);
    this.addInfos([known || { name, kind: $('#customKind').value, known: false, hint: '' }]);
    input.value = '';
  },

  showSetup() {
    if (this.active) return;
    $('#enrollSetup').classList.remove('hidden');
    $('#enrollSession').classList.add('hidden');
    $('#enrollSummary').classList.add('hidden');
  },

  async start() {
    const labels = this.selected.slice();
    if (!labels.length) return;
    const kinds = {};
    for (const name of labels) {
      const info = this.info[name];
      if (info && info.known === false) kinds[name] = info.kind;
    }
    try {
      await Cam.start();
    } catch (err) {
      toast(cameraErrorMessage(err), 'bad');
      return;
    }
    let state;
    try {
      state = await api('/api/enroll/start', {
        method: 'POST',
        json: {
          labels,
          kinds,
          samples: Number($('#optSamples').value),
          takes: Number($('#optTakes').value),
          countdown: Number($('#optCountdown').value),
          replace: $('#optReplace').checked,
          mirror: $('#optMirror').checked,
        },
      });
    } catch (err) {
      errorToast(err);
      return;
    }
    this.active = true;
    $('#enrollSetup').classList.add('hidden');
    $('#enrollSummary').classList.add('hidden');
    $('#enrollSession').classList.remove('hidden');
    await Cam.attach($('#enrollVideo'), $('#enrollStage'));
    this.render(state);
    refreshStatus();
    this.loop = new FrameLoop($('#enrollVideo'), '/api/enroll/frame', {
      onResult: (data, latency) => {
        drawHands($('#enrollOverlay'), data.hands);
        $('#enrollStats').textContent = `${latency.toFixed(0)} ms round trip`;
        this.render(data.enroll);
        if (data.enroll.finished) this.finish(data.enroll);
      },
      onError: (err) => {
        this.active = false;
        this.loop = null;
        if (err.status === 503) showHandModelBanner(err);
        else errorToast(err);
        this.showSetup();
        refreshStatus();
      },
    });
    this.loop.start();
  },

  render(s) {
    $('#enrollTitle').textContent = `Sign ${Math.min(s.index + 1, s.total)} of ${s.total}: ${pretty(s.name)}`;
    const kind = $('#enrollKind');
    kind.textContent = s.kind === 'dynamic' ? 'movement' : 'held pose';
    kind.className = `badge ${s.kind}`;
    $('#enrollCount').textContent = `${s.collected} of ${s.target} ${s.kind === 'dynamic' ? 'repetitions' : 'samples'}`;
    $('#enrollBar').style.width = `${Math.min(100, (s.collected / Math.max(1, s.target)) * 100)}%`;
    $('#enrollHint').textContent = s.hint || 'Perform the sign.';

    const countdown = $('#countdown');
    if (s.phase === 'ready' && s.countdown > 0) {
      countdown.textContent = String(s.countdown);
      countdown.classList.remove('hidden');
    } else {
      countdown.classList.add('hidden');
    }
    const toastEl = $('#enrollToast');
    const message = s.phase === 'ready' ? 'Get ready\u2026' : s.toast;
    toastEl.textContent = message;
    toastEl.classList.toggle('hidden', !message);
    toastEl.classList.toggle('good', s.phase === 'record');
    $('#enrollStage').classList.toggle('phase-record', s.phase === 'record');

    const marks = { done: '\u2713', current: '\u25cf', skipped: 'skipped', stopped: 'stopped', pending: '' };
    const queue = $('#enrollQueue');
    fill(queue, ...s.queue.map((q) => h('li', { class: q.status },
      h('span', {}, pretty(q.name), q.kind === 'dynamic' ? h('small', { class: 'muted' }, ' \u00b7 movement') : null),
      h('span', {}, marks[q.status] ?? ''))));
    const current = queue.querySelector('li.current');
    if (current) current.scrollIntoView({ block: 'nearest' });
  },

  async control(action) {
    if (!this.active) return;
    try {
      const state = await api(`/api/enroll/${action}`, { method: 'POST' });
      this.render(state);
      if (state.finished) this.finish(state);
    } catch (err) {
      errorToast(err);
    }
  },

  finish(state) {
    if (this.loop) this.loop.stop();
    this.loop = null;
    this.active = false;
    clearCanvas($('#enrollOverlay'));
    $('#enrollSession').classList.add('hidden');
    const box = $('#enrollSummary');
    box.classList.remove('hidden');
    const rows = Object.entries(state.recorded);
    const total = rows.reduce((n, [, c]) => n + c, 0);
    fill(box, 
      h('div', { class: 'card-head' },
        h('h2', {}, state.aborted ? 'Recording stopped. Progress was saved.' : 'Recording finished.'),
        h('span', { class: 'badge good' }, `${total} samples stored`)),
      rows.length
        ? h('table', { class: 'table' },
          h('thead', {}, h('tr', {}, h('th', {}, 'Sign'), h('th', { class: 'num' }, 'Rows stored'))),
          h('tbody', {}, rows.map(([name, count]) => h('tr', {}, h('td', {}, pretty(name)), h('td', { class: 'num' }, count)))))
        : h('p', { class: 'muted' }, 'Nothing was recorded.'),
      state.skipped.length ? h('p', { class: 'muted' }, `Skipped: ${state.skipped.map(pretty).join(', ')}`) : null,
      h('p', { class: 'muted small' }, 'Mirrored copies count as extra rows, so each held pose stores about twice as many rows as samples.'),
      h('div', { class: 'row gap-s' },
        h('button', { class: 'btn primary', onClick: () => { goTab('train'); Train.start(); } }, 'Train now'),
        h('button', { class: 'btn', onClick: () => { box.classList.add('hidden'); this.showSetup(); loadLabels().then(() => this.renderSelected()); } }, 'Record more')),
    );
    refreshStatus();
    loadLabels();
  },

  /* Leaving the tab ends the session (progress is kept) so it can never block the Data or Train tabs. */
  async leave() {
    if (!this.active) return;
    if (this.loop) this.loop.stop();
    this.loop = null;
    this.active = false;
    try { await api('/api/enroll/stop', { method: 'POST' }); } catch (_) { /* already over */ }
    toast('Recording stopped. Progress was saved.', 'info');
    clearCanvas($('#enrollOverlay'));
    $('#enrollSession').classList.add('hidden');
    refreshStatus();
  },

  init() {
    for (const p of PRESETS) {
      $('#presetChips').append(h('button', { class: 'preset', type: 'button', onClick: () => this.addSpec(p.spec) }, p.label));
    }
    $('#specAdd').onclick = () => { this.addSpec($('#specInput').value); $('#specInput').value = ''; };
    $('#specInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('#specAdd').click(); });
    $('#customAdd').onclick = () => this.addCustom();
    $('#customName').addEventListener('keydown', (e) => { if (e.key === 'Enter') this.addCustom(); });
    $('#selectedClear').onclick = () => { this.selected = []; this.renderSelected(); };
    $('#enrollStart').onclick = () => this.start();
    $('#enrollSkip').onclick = () => this.control('skip');
    $('#enrollRedo').onclick = () => this.control('redo');
    $('#enrollStop').onclick = () => this.control('stop');
    this.renderSelected();
  },
};

/* =====================================================================
 * Upload (photos, videos, zip)
 * ===================================================================== */

const Upload = {
  items: [],
  busy: false,

  enter() {
    loadLabels();
    this.render();
  },

  add(entries) {
    this.items.push(...entries);
    this.render();
  },

  forcedLabel() {
    const raw = $('#uploadLabel').value.trim();
    return raw ? canonicalName(raw) : '';
  },

  plan() {
    const forced = this.forcedLabel();
    const out = { usable: [], perLabel: {}, zips: 0, images: 0, videos: 0, ignored: 0, noLabel: 0, invalid: new Set() };
    for (const item of this.items) {
      const ext = extOf(item.path);
      if (ext === '.zip') { out.zips += 1; out.usable.push(item); continue; }
      const isImage = IMAGE_EXT.includes(ext);
      const isVideo = VIDEO_EXT.includes(ext);
      if (!isImage && !isVideo) { out.ignored += 1; continue; }
      const parts = item.path.split('/').filter(Boolean);
      const label = forced || (parts.length >= 2 ? canonicalName(parts[parts.length - 2]) : '');
      if (!label) { out.noLabel += 1; continue; }
      if (!SAFE_LABEL.test(label)) { out.invalid.add(label); continue; }
      const slot = out.perLabel[label] || (out.perLabel[label] = { images: 0, videos: 0 });
      if (isImage) { slot.images += 1; out.images += 1; } else { slot.videos += 1; out.videos += 1; }
      out.usable.push(item);
    }
    return out;
  },

  render() {
    const plan = this.plan();
    const box = $('#uploadSummary');
    if (!this.items.length) {
      box.className = 'muted';
      box.textContent = 'Nothing chosen yet.';
      $('#upStart').disabled = true;
      return;
    }
    box.className = '';
    const labels = Object.entries(plan.perLabel).sort((a, b) => a[0].localeCompare(b[0]));
    fill(box, 
      h('div', { class: 'row gap-s wrap' },
        plan.images ? h('span', { class: 'badge static' }, `${plan.images} images`) : null,
        plan.videos ? h('span', { class: 'badge dynamic' }, `${plan.videos} videos`) : null,
        plan.zips ? h('span', { class: 'badge good' }, `${plan.zips} zip archive${plan.zips > 1 ? 's' : ''}`) : null),
      labels.length
        ? h('div', { class: 'scroll', style: { marginTop: '10px', maxHeight: '220px' } },
          h('table', { class: 'table' },
            h('thead', {}, h('tr', {}, h('th', {}, 'Sign'), h('th', { class: 'num' }, 'Images'), h('th', { class: 'num' }, 'Videos'))),
            h('tbody', {}, labels.map(([name, c]) => h('tr', {}, h('td', {}, pretty(name)), h('td', { class: 'num' }, c.images || ''), h('td', { class: 'num' }, c.videos || ''))))))
        : null,
      plan.noLabel ? h('div', { class: 'notice warn' }, `${plan.noLabel} file${plan.noLabel > 1 ? 's have' : ' has'} no sign. Put them in folders named after the sign, or type the sign above.`) : null,
      plan.invalid.size ? h('div', { class: 'notice warn' }, `Invalid sign name: ${[...plan.invalid].join(', ')}. Use letters, digits, _ or - only.`) : null,
      plan.ignored ? h('div', { class: 'muted small', style: { marginTop: '8px' } }, `${plan.ignored} other file${plan.ignored > 1 ? 's' : ''} will be ignored.`) : null,
    );
    $('#upStart').disabled = this.busy || plan.usable.length === 0;
  },

  clear() {
    if (this.busy) return;
    this.items = [];
    for (const id of ['#inFolder', '#inFiles', '#inZip']) $(id).value = '';
    $('#upResult').classList.add('hidden');
    $('#upBarWrap').classList.add('hidden');
    $('#upStatus').textContent = '';
    this.render();
  },

  async fromDrop(event) {
    const entries = [];
    const files = [];
    const list = event.dataTransfer.items ? Array.from(event.dataTransfer.items) : [];
    for (const item of list) {
      const entry = item.webkitGetAsEntry ? item.webkitGetAsEntry() : null;
      if (entry) entries.push(entry);
    }
    if (!entries.length) {
      for (const f of Array.from(event.dataTransfer.files || [])) files.push({ file: f, path: f.name });
    } else {
      for (const entry of entries) await this.walk(entry, '', files);
    }
    this.add(files);
  },

  async walk(entry, prefix, out) {
    if (entry.isFile) {
      const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
      out.push({ file, path: `${prefix}${entry.name}` });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
        if (!batch.length) break;
        for (const child of batch) await this.walk(child, `${prefix}${entry.name}/`, out);
      }
    }
  },

  send(formData, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', '/api/ingest');
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
      xhr.onload = () => {
        let data = null;
        try { data = JSON.parse(xhr.responseText); } catch (_) { /* ignore */ }
        if (xhr.status >= 200 && xhr.status < 300) resolve(data);
        else reject(new ApiError((data && data.error) || `Upload failed (HTTP ${xhr.status})`, xhr.status, (data && data.fix) || ''));
      };
      xhr.onerror = () => reject(new ApiError('The upload failed. Is the ISL app still running?', 0));
      xhr.send(formData);
    });
  },

  async start() {
    const plan = this.plan();
    if (!plan.usable.length || this.busy) return;
    this.busy = true;
    $('#upStart').disabled = true;
    $('#upResult').classList.add('hidden');
    const bar = $('#upBar');
    $('#upBarWrap').classList.remove('hidden');
    bar.style.width = '0%';
    const status = $('#upStatus');
    fill(status, h('span', { class: 'spinner' }), 'Uploading\u2026');

    const form = new FormData();
    for (const item of plan.usable) {
      form.append('files', item.file, item.file.name);
      form.append('paths', item.path);
    }
    form.append('label', this.forcedLabel());
    form.append('mirror', $('#upMirror').checked ? '1' : '0');
    form.append('replace', $('#upReplace').checked ? '1' : '0');
    form.append('train', $('#upTrain').checked ? '1' : '0');

    try {
      const job = await this.send(form, (f) => { bar.style.width = `${Math.round(f * 100)}%`; });
      bar.style.width = '100%';
      fill(status, h('span', { class: 'spinner' }), 'Importing\u2026');
      refreshStatus();
      const done = await pollJob(job.id, (j) => {
        fill(status, h('span', { class: 'spinner' }), `${j.progress || 'Importing'}\u2026 ${Math.round(j.elapsed)} s`);
      });
      if (done.status === 'error') throw new ApiError(done.error);
      status.textContent = 'Done.';
      this.showResult(done.result);
      if (done.result.trained) Train.setResults(done.result.trained);
      toast(`Imported ${done.result.total_samples} samples.`, 'ok');
      this.items = [];
      for (const id of ['#inFolder', '#inFiles', '#inZip']) $(id).value = '';
    } catch (err) {
      status.textContent = '';
      errorToast(err);
      if (err.status === 503) showHandModelBanner(err);
    } finally {
      this.busy = false;
      this.render();
      refreshStatus();
      loadLabels();
    }
  },

  showResult(result) {
    const box = $('#upResult');
    box.classList.remove('hidden');
    const blocks = [];
    for (const report of result.reports) {
      blocks.push(
        h('h3', { style: { margin: '12px 0 6px' } }, `${report.source} \u2192 ${report.kind === 'static' ? 'static head (photos)' : 'dynamic head (videos)'}`),
        h('div', { class: 'scroll', style: { maxHeight: '260px' } },
          h('table', { class: 'table' },
            h('thead', {}, h('tr', {},
              h('th', {}, 'Sign'), h('th', { class: 'num' }, 'Files'), h('th', { class: 'num' }, 'Hand found'),
              h('th', { class: 'num' }, 'Samples'), h('th', {}, 'Detection'))),
            h('tbody', {}, report.classes.map((c) => h('tr', { class: c.files >= 5 && c.detection_rate < 0.5 ? 'thin' : '' },
              h('td', {}, pretty(c.label)), h('td', { class: 'num' }, c.files), h('td', { class: 'num' }, c.accepted),
              h('td', { class: 'num' }, c.samples),
              h('td', {}, h('div', { class: 'bar' }, h('div', { class: `fill ${c.detection_rate >= 0.8 ? 'good' : c.detection_rate >= 0.5 ? 'warn' : 'bad'}`, style: { width: `${c.detection_rate * 100}%` } })))))))),
        report.weak.length
          ? h('div', { class: 'notice warn' }, `Low detection for ${report.weak.map(pretty).join(', ')}. Photos may be blurry, cropped, or the hands too small in the frame. Those signs will be weak until you add better ones.`)
          : null,
      );
    }
    fill(box, 
      h('div', { class: 'card-head' }, h('h2', {}, 'Import result'), h('span', { class: 'badge good' }, `${result.total_samples} samples added`)),
      ...blocks,
      result.errors.length ? h('div', { class: 'notice bad' }, result.errors.join(' \u00b7 ')) : null,
      result.ignored.length
        ? h('details', {}, h('summary', {}, `${result.ignored.length} file(s) ignored`),
          h('ul', { class: 'pill-list', style: { marginTop: '8px' } }, result.ignored.slice(0, 50).map((i) => h('li', {}, `${i.name}: ${i.reason}`))))
        : null,
      result.trained
        ? h('div', { class: 'notice' }, 'The models were retrained. ', h('button', { class: 'btn small', onClick: () => goTab('train') }, 'See accuracy'))
        : h('div', { class: 'notice' }, 'Samples are saved. ', h('button', { class: 'btn small primary', onClick: () => { goTab('train'); Train.start(); } }, 'Train now')),
    );
  },

  init() {
    const zone = $('#dropzone');
    $('#pickFolder').onclick = () => $('#inFolder').click();
    $('#pickFiles').onclick = () => $('#inFiles').click();
    $('#pickZip').onclick = () => $('#inZip').click();
    for (const id of ['#inFolder', '#inFiles', '#inZip']) {
      $(id).addEventListener('change', (e) => {
        const files = Array.from(e.target.files || []).map((f) => ({ file: f, path: f.webkitRelativePath || f.name }));
        this.add(files);
        e.target.value = '';
      });
    }
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('over'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('over'));
    zone.addEventListener('drop', (e) => {
      e.preventDefault();
      zone.classList.remove('over');
      this.fromDrop(e).catch(errorToast);
    });
    $('#uploadLabel').addEventListener('input', () => this.render());
    $('#upStart').onclick = () => this.start();
    $('#upClear').onclick = () => this.clear();
  },
};

/* =====================================================================
 * Data manager
 * ===================================================================== */

const Data = {
  async load() {
    try {
      const [data] = await Promise.all([api('/api/data'), loadLabels()]);
      this.renderHeads(data);
      this.renderCoverage();
    } catch (err) {
      errorToast(err);
    }
  },

  async act(path, json, success) {
    try {
      const out = await api(path, { method: 'POST', json });
      if (success) toast(success(out), 'ok');
      await this.load();
      refreshStatus();
    } catch (err) {
      errorToast(err);
    }
  },

  renderHeads(data) {
    const grid = $('#dataHeads');
    fill(grid, ...['static', 'dynamic'].map((kind) => {
      const head = data.heads[kind];
      const model = data.models[kind];
      const max = Math.max(1, ...Object.values(head.per_label));
      const title = kind === 'static' ? 'Static head (held poses)' : 'Dynamic head (movements)';
      const rows = Object.entries(head.per_label);
      return h('div', { class: 'card' },
        h('div', { class: 'card-head' }, h('h2', {}, title),
          h('span', { class: `badge ${model.exists ? 'good' : 'warn'}` }, model.exists ? 'model trained' : 'not trained')),
        head.error ? h('div', { class: 'notice bad' }, head.error) : null,
        h('div', { class: 'stat-grid' },
          h('div', { class: 'stat' }, h('b', {}, head.total), h('span', {}, 'samples')),
          h('div', { class: 'stat' }, h('b', {}, head.classes), h('span', {}, 'signs')),
          h('div', { class: 'stat' }, h('b', {}, head.thin.length), h('span', {}, 'under 8 samples'))),
        Object.keys(head.per_source).length
          ? h('div', { style: { marginBottom: '8px' } }, h('div', { class: 'muted small', style: { marginBottom: '4px' } }, 'Where the samples came from'),
            Object.entries(head.per_source).map(([src, n]) => h('span', { class: 'src-chip' }, `${src} ${n}`,
              h('button', { type: 'button', title: `Delete all ${src} samples`, 'aria-label': `Delete all ${src} samples`,
                onClick: () => { if (confirm(`Delete all ${n} "${src}" samples from the ${kind} head?`)) this.act('/api/data/delete-source', { kind, prefix: src }, (o) => `Removed ${o.removed} samples.`); } }, '\u00d7'))))
          : null,
        rows.length
          ? h('div', { class: 'scroll' }, h('table', { class: 'table' },
            h('thead', {}, h('tr', {}, h('th', {}, 'Sign'), h('th', { class: 'num' }, 'Samples'), h('th', {}, ''), h('th', {}, ''))),
            h('tbody', {}, rows.map(([label, n]) => h('tr', { class: n < 8 ? 'thin' : '' },
              h('td', {}, pretty(label)), h('td', { class: 'num' }, n),
              h('td', {}, h('div', { class: 'bar' }, h('div', { class: `fill ${n < 8 ? 'warn' : ''}`, style: { width: `${(n / max) * 100}%` } }))),
              h('td', { style: { whiteSpace: 'nowrap', textAlign: 'right' } },
                h('button', { class: 'btn small', title: 'Remove the 10 most recent samples of this sign', onClick: () => this.act('/api/data/delete-last', { kind, label, n: 10 }, (o) => `Removed ${o.removed} samples of ${pretty(label)}.`) }, '\u221210'),
                ' ',
                h('button', { class: 'btn small danger', onClick: () => { if (confirm(`Delete all ${n} samples of "${label}"?`)) this.act('/api/data/delete-label', { kind, label }, (o) => `Removed ${o.removed} samples of ${pretty(label)}.`); } }, 'Delete')))))))
          : h('p', { class: 'muted' }, 'No samples yet.'),
        h('div', { class: 'row gap-s', style: { marginTop: '12px' } },
          h('button', { class: 'btn small', disabled: head.total === 0, onClick: () => downloadFrom(`/api/data/export/${kind}`, `isl_${kind}_samples.csv`).catch(errorToast) }, 'Export CSV')),
      );
    }));
  },

  renderCoverage() {
    const box = $('#coverage');
    if (!App.labels) return;
    const groups = [['letter', 'Letters'], ['digit', 'Digits'], ['word', 'Words'], ['control', 'Controls']];
    const nodes = groups.map(([group, title]) => {
      const labels = App.labels.inventory.filter((l) => l.group === group);
      return h('div', { class: 'coverage-group' }, h('h3', {}, title),
        h('div', { class: 'tiles' }, labels.map((l) => h('button', {
          type: 'button',
          class: `tile ${l.samples >= 8 ? 'ok' : l.samples > 0 ? 'thin' : ''} ${l.kind === 'dynamic' ? 'dyn' : ''}`,
          title: `${pretty(l.name)}: ${l.samples} samples${l.kind === 'dynamic' ? ' (movement)' : ''}. Click to add to the Enroll list.`,
          onClick: () => { Enroll.addInfos([l]); toast(`${pretty(l.name)} added to the Enroll list.`, 'ok'); },
        }, shortName(l.name), h('small', {}, l.samples)))));
    });
    if (App.labels.custom.length) {
      nodes.push(h('div', { class: 'coverage-group' }, h('h3', {}, 'Your own signs'),
        h('div', { class: 'tiles' }, App.labels.custom.map((c) => h('button', {
          type: 'button', class: `tile ${c.samples >= 8 ? 'ok' : 'thin'} ${c.kind === 'dynamic' ? 'dyn' : ''}`,
          onClick: () => { Enroll.addInfos([{ name: c.name, kind: c.kind, known: false, hint: '' }]); toast(`${c.name} added to the Enroll list.`, 'ok'); },
        }, c.name, h('small', {}, c.samples))))));
    }
    fill(box, ...nodes);
  },

  reset(stores, models, what) {
    if (!confirm(`Really delete ${what}? This cannot be undone.`)) return;
    this.act('/api/data/reset', { stores, models, confirm: true }, (o) => `Deleted ${o.deleted} file${o.deleted === 1 ? '' : 's'}.`);
  },

  init() {
    $('#dataRefresh').onclick = () => this.load();
    $('#resetStores').onclick = () => this.reset(true, false, 'all recorded samples');
    $('#resetModels').onclick = () => this.reset(false, true, 'the trained models');
    $('#resetAll').onclick = () => this.reset(true, true, 'all samples and models');
  },
};

/* =====================================================================
 * Train & accuracy report
 * ===================================================================== */

const Train = {
  results: null,
  running: false,

  async enter() {
    if (this.results) { this.render(this.results); return; }
    try {
      const data = await api('/api/data');
      this.renderSaved(data);
    } catch (err) {
      errorToast(err);
    }
  },

  setResults(results) { this.results = results; },

  async start() {
    if (this.running) return;
    this.running = true;
    const btn = $('#trainBtn');
    btn.disabled = true;
    const status = $('#trainStatus');
    fill(status, h('span', { class: 'spinner' }), 'Training\u2026');
    try {
      const job = await api('/api/train', { method: 'POST' });
      refreshStatus();
      const done = await pollJob(job.id, (j) => {
        fill(status, h('span', { class: 'spinner' }), `${j.progress || 'Training'}\u2026 ${Math.round(j.elapsed)} s`);
      });
      if (done.status === 'error') throw new ApiError(done.error);
      this.results = done.result.results;
      status.textContent = `Finished in ${Math.round(done.elapsed)} s. The live recogniser is already using the new models.`;
      this.render(this.results);
      toast('Training finished.', 'ok');
    } catch (err) {
      status.textContent = err.message;
      errorToast(err);
    } finally {
      this.running = false;
      btn.disabled = false;
      refreshStatus();
    }
  },

  headCard(r) {
    const title = r.kind === 'static' ? 'Static head (held poses)' : 'Dynamic head (movements)';
    if (!r.trained) {
      return h('div', { class: 'card result-card' },
        h('div', { class: 'card-head' }, h('h2', {}, title), h('span', { class: 'badge warn' }, 'skipped')),
        h('p', { class: 'muted', style: { margin: 0 } }, r.report));
    }
    const acc = r.holdout_accuracy;
    const rows = [...r.per_class].sort((a, b) => a.f1 - b.f1);
    return h('div', { class: 'card result-card' },
      h('div', { class: 'card-head' }, h('h2', {}, title), h('span', { class: 'badge good' }, 'trained')),
      h('div', { class: 'stat-grid' },
        h('div', { class: 'stat' }, h('div', { class: 'acc' }, acc === null || acc === undefined ? 'n/a' : pct(acc)), h('span', {}, 'accuracy on held-out samples')),
        h('div', { class: 'stat' }, h('b', {}, r.samples), h('span', {}, 'samples')),
        h('div', { class: 'stat' }, h('b', {}, r.classes), h('span', {}, 'signs'))),
      acc === null || acc === undefined
        ? h('div', { class: 'notice warn' }, 'Too few samples to hold any back for a fair test, so there is no honest accuracy figure yet. Record more samples.')
        : null,
      ...r.warnings.map((w) => h('div', { class: 'notice warn' }, w)),
      rows.length
        ? h('div', { style: { marginTop: '12px' } },
          h('div', { class: 'muted small', style: { marginBottom: '4px' } }, 'Per sign, weakest first. F1 balances precision and recall.'),
          h('div', { class: 'scroll' }, h('table', { class: 'table' },
            h('thead', {}, h('tr', {}, h('th', {}, 'Sign'), h('th', { class: 'num' }, 'Precision'), h('th', { class: 'num' }, 'Recall'), h('th', {}, 'F1'), h('th', { class: 'num' }, 'Tested'))),
            h('tbody', {}, rows.map((c) => h('tr', { class: c.f1 < 0.8 ? 'thin' : '' },
              h('td', {}, pretty(c.label)), h('td', { class: 'num' }, c.precision.toFixed(2)), h('td', { class: 'num' }, c.recall.toFixed(2)),
              h('td', {}, h('div', { class: 'bar' }, h('div', { class: `fill ${c.f1 >= 0.9 ? 'good' : c.f1 >= 0.7 ? 'warn' : 'bad'}`, style: { width: `${c.f1 * 100}%` } }))),
              h('td', { class: 'num' }, c.support)))))))
        : null,
      r.confusions.length
        ? h('div', { style: { marginTop: '12px' } }, h('div', { class: 'muted small', style: { marginBottom: '4px' } }, 'Most common mix-ups'),
          h('ul', { class: 'pill-list' }, r.confusions.map((c) => h('li', {}, `${pretty(c.actual)} was read as ${pretty(c.predicted)}, ${c.count} time${c.count > 1 ? 's' : ''}`))))
        : null,
      h('details', {}, h('summary', {}, 'Full text report'), h('pre', { class: 'report' }, r.report)),
    );
  },

  render(results) {
    fill($('#trainResults'), ...results.map((r) => this.headCard(r)));
  },

  renderSaved(data) {
    const nodes = ['static', 'dynamic'].map((kind) => {
      const m = data.models[kind];
      const title = kind === 'static' ? 'Static head (held poses)' : 'Dynamic head (movements)';
      if (!m.exists) {
        return h('div', { class: 'card result-card' },
          h('div', { class: 'card-head' }, h('h2', {}, title), h('span', { class: 'badge warn' }, 'not trained')),
          h('p', { class: 'muted', style: { margin: 0 } }, 'Nothing trained yet.'));
      }
      const acc = m.holdout_accuracy;
      return h('div', { class: 'card result-card' },
        h('div', { class: 'card-head' }, h('h2', {}, title), h('span', { class: 'badge good' }, 'trained')),
        h('div', { class: 'stat-grid' },
          h('div', { class: 'stat' }, h('div', { class: 'acc' }, acc === null || acc === undefined ? 'n/a' : pct(acc)), h('span', {}, 'accuracy on held-out samples')),
          h('div', { class: 'stat' }, h('b', {}, m.samples ?? '?'), h('span', {}, 'samples')),
          h('div', { class: 'stat' }, h('b', {}, m.classes ?? '?'), h('span', {}, 'signs'))),
        data.reports[kind] ? h('details', {}, h('summary', {}, 'Saved report from the last training'), h('pre', { class: 'report' }, data.reports[kind])) : null);
    });
    fill($('#trainResults'), 
      data.updated_at ? h('p', { class: 'muted', style: { marginTop: '14px' } }, `Last trained: ${data.updated_at}`) : null,
      ...nodes,
    );
  },

  init() { $('#trainBtn').onclick = () => this.start(); },
};

/* =====================================================================
 * System
 * ===================================================================== */

const System = {
  async load() {
    try {
      const [info, status] = await Promise.all([api('/api/system'), refreshStatus()]);
      this.renderInfo(info);
      fill($('#sysHand'), 
        h('span', { class: `badge ${info.hand_model.exists ? 'good' : 'bad'}` }, info.hand_model.exists ? 'downloaded' : 'missing'),
        h('div', { class: 'small muted', style: { marginTop: '6px', wordBreak: 'break-all' } }, info.hand_model.path),
        status && status.backend ? h('div', { class: 'small', style: { marginTop: '6px' } }, `Active backend: ${status.backend}`) : null);
      $('#sysFetch').textContent = info.hand_model.exists ? 'Download again' : 'Download hand model';
    } catch (err) {
      errorToast(err);
    }
  },

  renderInfo(info) {
    const rows = [
      ['App version', info.version], ['Python', info.python], ['Platform', info.platform],
      ...Object.entries(info.versions).map(([k, v]) => [k, v]),
      ['Static samples', info.paths.static_store], ['Dynamic samples', info.paths.dynamic_store],
      ['Static model', info.paths.static_model], ['Dynamic model', info.paths.dynamic_model],
    ];
    fill($('#sysInfo'), h('dl', { class: 'kv' }, rows.map(([k, v]) => [h('dt', {}, k), h('dd', {}, v)])));
  },

  async runChecks() {
    const box = $('#sysChecks');
    fill(box, h('span', { class: 'spinner' }), 'Checking\u2026');
    try {
      const out = await api('/api/doctor');
      const kinds = { ok: 'good', warn: 'warn', fail: 'bad' };
      fill(box, 
        h('div', { class: 'row gap-s wrap', style: { marginBottom: '8px' } },
          h('span', { class: `badge ${out.failures ? 'bad' : 'good'}` }, out.failures ? `${out.failures} blocking` : 'nothing blocking'),
          out.warnings ? h('span', { class: 'badge warn' }, `${out.warnings} to do`) : null),
        out.checks.map((c) => h('div', { class: 'check-item' },
          h('span', { class: `badge ${kinds[c.status] || ''}` }, c.status),
          h('div', {}, h('strong', {}, c.name), c.detail ? h('span', { class: 'muted' }, ` \u2014 ${c.detail}`) : null),
          c.fix && c.status !== 'ok' ? h('div', { class: 'fix' }, c.fix) : null)),
      );
    } catch (err) {
      box.textContent = err.message;
      errorToast(err);
    }
  },

  async cameraTest() {
    const out = $('#camResult');
    fill(out, h('span', { class: 'spinner' }), 'Asking for the camera\u2026');
    let stream = null;
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error('This browser cannot use the camera on this address. Open http://localhost:5000.');
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      const track = stream.getVideoTracks()[0];
      const s = track.getSettings();
      const times = [];
      for (let i = 0; i < 5; i += 1) {
        const t0 = performance.now();
        await api('/api/status');
        times.push(performance.now() - t0);
      }
      times.sort((a, b) => a - b);
      const rows = [
        ['Camera', track.label || 'unknown'],
        ['Resolution', s.width && s.height ? `${s.width} \u00d7 ${s.height}` : 'unknown'],
        ['Frame rate', s.frameRate ? `${Math.round(s.frameRate)} fps` : 'unknown'],
        ['Round trip to the app', `${times[Math.floor(times.length / 2)].toFixed(0)} ms`],
        ['Secure context', window.isSecureContext ? 'yes' : 'no (camera needs http://localhost)'],
      ];
      fill(out, h('span', { class: 'badge good' }, 'camera works'), h('dl', { class: 'kv', style: { marginTop: '8px' } }, rows.map(([k, v]) => [h('dt', {}, k), h('dd', {}, v)])));
    } catch (err) {
      fill(out, h('span', { class: 'badge bad' }, 'problem'), h('p', { style: { marginTop: '8px' } }, cameraErrorMessage(err)));
    } finally {
      if (stream) stream.getTracks().forEach((t) => t.stop());
    }
  },

  init() {
    $('#sysRun').onclick = () => this.runChecks();
    $('#camTest').onclick = () => this.cameraTest();
    $('#sysFetch').onclick = () => fetchHandModel($('#sysFetchStatus'));
  },
};

/* =====================================================================
 * Boot
 * ===================================================================== */

async function init() {
  Live.init();
  Enroll.init();
  Upload.init();
  Data.init();
  Train.init();
  System.init();

  for (const btn of $$('.tab-btn')) btn.addEventListener('click', () => goTab(btn.dataset.tab));
  $('#bannerClose').onclick = hideBanner;
  window.addEventListener('hashchange', () => showTab(location.hash.replace('#', '')));
  window.addEventListener('pagehide', () => { if (Enroll.active) navigator.sendBeacon('/api/enroll/stop'); });

  const status = await refreshStatus();
  if (status) {
    Live.buildTune(status.settings);
    for (const seg of $$('#headSeg button')) seg.classList.toggle('on', seg.dataset.head === status.head);
    if (status.enrolling && !Enroll.active) {
      // A previous page left a recording session open; close it so Data and Train are not blocked.
      api('/api/enroll/stop', { method: 'POST' }).then(() => { toast('Closed an unfinished recording session.', 'info'); refreshStatus(); }).catch(() => {});
    }
  }
  await loadLabels();
  showTab(location.hash.replace('#', '') || 'live');
  if (!location.hash) history.replaceState(null, '', '#live');
  setInterval(() => { if (!document.hidden) refreshStatus(); }, 10000);
}

init();
