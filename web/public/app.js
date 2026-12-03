import { drawingCanvas } from './canvas.js';
import { manualEraser } from './eraser.js';

const element = (id) => document.getElementById(id);
const render = drawingCanvas(element('art'), element('paint-cursor'));
const readOnly = new URLSearchParams(location.search).has('view');
document.documentElement.classList.toggle('spectator', readOnly);
if (readOnly) document.querySelector('.watch-link').hidden = true;

const ranges = ['strokes', 'motion', 'search', 'opacity'];
const actions = ['play', 'live', 'sequence', 'paint', 'full', 'reuse', 'keep-canvas', 'retouch', 'continuous',
  'eraser', 'eraser-size', 'fast', 'start-over', ...ranges];
const motionPresets = element('motion-presets');
const motionButtons = Array.from(motionPresets.querySelectorAll('button'));
const pending = new Map();
let socket, state;
let connected = false;
let unavailable = false;
let uploads = 0;
let shownBackdrop = 0;
let loadingBackdrop;
const eraser = manualEraser(element('art'), element('erase-preview'), element('eraser-ring'), element('eraser-size'),
  path => send('erase', path));

function send(name, value) {
  if (!connected || readOnly) return false;
  socket.send(JSON.stringify({ name, value }));
  return true;
}

function showFrame(frame) {
  const versioned = state?.canvasFrames === 1;
  if (versioned && (frame.byteLength < 4 || (frame.byteLength - 4) % 32)) return;
  const version = versioned ? new DataView(frame).getUint32(0, true) : (state?.backdrop ?? 0);
  const marks = versioned ? frame.slice(4) : frame;
  if (version === shownBackdrop || version === 0) {
    loadingBackdrop = undefined;
    if (!version && shownBackdrop !== 0) {
      const image = element('paint-base');
      image.hidden = true;
      image.removeAttribute('src');
    }
    shownBackdrop = version;
    render(marks);
    eraser.displayed(version);
    return;
  }
  if (loadingBackdrop?.version === version) {
    loadingBackdrop.marks = marks;
    return;
  }

  const load = loadingBackdrop = { version, marks };
  const image = new Image();
  image.alt = '';
  image.src = `/paint-base?v=${version}`;
  image.decode().then(() => {
    if (load !== loadingBackdrop) return;
    image.id = 'paint-base';
    element('paint-base').replaceWith(image);
    shownBackdrop = version;
    loadingBackdrop = undefined;
    render(load.marks);
    eraser.displayed(version);
  }).catch(() => {
    if (load === loadingBackdrop) loadingBackdrop = undefined;
  });
}

function labelImages(images) {
  const counts = new Map();
  const labels = images.map(({ name }) => name.replace(/\.[^.]+$/, '').replace(/[-_]+/g, ' '));
  for (const label of labels) {
    const key = label.toLowerCase();
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return images.map((image, index) => ({
    ...image,
    label: counts.get(labels[index].toLowerCase()) > 1 ? image.name : labels[index],
  }));
}

function updateGallery() {
  const gallery = element('gallery');
  const images = state?.images ?? [];
  if (gallery.childElementCount !== images.length || images.some(({ id, name }, index) => {
    const card = gallery.children[index];
    return card.dataset.image !== id || card.title !== name;
  })) {
    gallery.replaceChildren(...images.map(({ id, name, label }) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'thumbnail';
      button.title = name;
      button.dataset.image = id;
      const image = new Image();
      image.src = `/preview/${encodeURIComponent(id)}`;
      image.alt = '';
      image.loading = 'lazy';
      const caption = document.createElement('span');
      caption.textContent = label;
      button.append(image, caption);
      button.addEventListener('click', () => send('select', id));
      return button;
    }));
  }
  Array.from(gallery.children).forEach((button, index) => {
    button.disabled = readOnly || !connected || unavailable;
    button.setAttribute('aria-pressed', String(index === state?.active));
  });
}

function standardMotionRate(value) {
  if (value <= 55) return 2 ** ((value - 55) / 20);
  if (value <= 75) return 1 + (value - 55) / 20;
  if (value <= 84) return 2 + (value - 75) / 9;
  return 3 + (value - 84) / 8;
}

function drawRange(name, value) {
  const input = element(name);
  input.value = value;
  const fill = 100 * (input.value - input.min) / (input.max - input.min);
  input.style.setProperty('--fill', `${fill}%`);
  let text = name === 'strokes' ? String(value) :
    name === 'search' && value === 100 ? 'Unlimited' : `${value}%`;
  if (name === 'motion') {
    if (state?.playback === 2) text = `${Number(standardMotionRate(value).toFixed(2))}×`;
    input.setAttribute('aria-valuetext', text);
    for (const button of motionButtons)
      button.setAttribute('aria-pressed', String(!state?.fast && Number(button.dataset.motion) === value));
  }
  element(`${name}-value`).textContent = text;
}

function sliderSetting(name, value) {
  if (name !== 'search') return value;
  return value === 100 ? 0 : Math.round(2 ** (value / 10));
}

function syncRanges() {
  if (!state) return;
  element('strokes').max = state.maxStrokes;
  for (const name of ranges) {
    const draft = pending.get(name);
    if (draft && draft.value === state[name] && !draft.timer) pending.delete(name);
    if (pending.has(name)) {
      if (name === 'motion') drawRange(name, draft.value);
      continue;
    }
    const value = name === 'search' ? (state.search === 0 ? 100 : Math.round(Math.log2(state.search) * 10)) : state[name];
    drawRange(name, value);
  }
}

function sync() {
  updateGallery();
  const active = state?.images[state.active];
  const playback = state?.playback ?? Number(Boolean(state?.sequence));
  const continuous = playback === 2 && Boolean(state?.continuous);
  const finished = playback === 2 && !continuous && state.count >= state.strokes && !state.retouching;
  const canControl = connected && !unavailable && !readOnly;
  element('import').disabled = !canControl;
  for (const name of actions)
    element(name).disabled = !canControl || !active;
  motionPresets.hidden = playback !== 2;
  for (const button of motionButtons)
    button.disabled = !canControl || !active;
  element('title').textContent = active?.label ?? 'Untitled';
  element('empty').hidden = !connected || !!active;
  const connection = element('connection');
  connection.toggleAttribute('data-live', connected && !unavailable && state?.status === 'running' &&
    !state.paused && !state.eraser && !finished);
  connection.textContent = !connected ? 'Connecting' : unavailable || state?.status === 'failed' ? 'Search unavailable' :
    state?.eraser ? 'Erasing' : state?.paused ? 'Paused' : state?.status === 'loading' ? 'Loading' : state?.retouching ? 'Retouching' :
    finished ? 'Finished' : active ? 'Painting' : 'Ready';
  eraser.sync(canControl && playback === 2 && Boolean(state?.eraser), state?.eraseEdits ?? 0, state?.backdrop ?? 0);
  if (!state) return;
  element('layers').textContent = active && !continuous ? `${state.count} / ${state.strokes} strokes` : '';
  if (!uploads) element('notice').textContent = state.notice;
  element('full').checked = Boolean(state.full);
  element('paint').hidden = state.playback === undefined;
  element('paint-controls').hidden = playback !== 2;
  element('keep-canvas').checked = Boolean(state.keepCanvas);
  element('paint-method').hidden = state.retouch === undefined;
  element('strokes-row').hidden = continuous;
  element('retouch').setAttribute('aria-pressed', String(Boolean(state.retouch) && !continuous));
  for (const mode of ['continuous', 'fast', 'eraser']) {
    const button = element(mode);
    button.hidden = state[mode] === undefined || (mode === 'fast' && playback !== 2);
    button.setAttribute('aria-pressed', String(Boolean(state[mode])));
  }
  element('eraser-size-row').hidden = !state.eraser;
  element('reuse-row').hidden = state.reuse === undefined || playback === 2;
  element('reuse').checked = Boolean(state.reuse);
  for (const [mode, name] of ['live', 'sequence', 'paint'].entries())
    element(name).setAttribute('aria-pressed', String(playback === mode));
  element('play').toggleAttribute('data-paused', Boolean(state.paused));
  element('play-text').textContent = state.paused ? 'Resume' : 'Pause';
  syncRanges();
}

function connect() {
  const url = new URL('/studio', location.href);
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  if (readOnly) url.searchParams.set('view', '');
  socket = new WebSocket(url);
  socket.binaryType = 'arraybuffer';
  socket.addEventListener('open', () => {
    connected = true;
    unavailable = false;
    shownBackdrop = -1;
    sync();
  });
  socket.addEventListener('close', () => {
    connected = false;
    loadingBackdrop = undefined;
    eraser.reset();
    sync();
    setTimeout(connect, 800);
  });
  socket.addEventListener('message', ({ data }) => {
    if (typeof data !== 'string') {
      showFrame(data);
      return;
    }
    const message = JSON.parse(data);
    if (message.type === 'state') {
      if (state?.active !== message.active || state?.playback !== message.playback || state?.continuous !== message.continuous)
        eraser.reset();
      state = { ...message, images: labelImages(message.images) };
      sync();
    } else if (message.type === 'brush') {
      render.setBrush(message.width, message.height, message.layers ?? 1, message.channels ?? 1,
        Uint8Array.from(atob(message.pixels ?? message.alpha), byte => byte.charCodeAt(0)));
    } else if (message.type === 'style') {
      document.querySelector('link[rel="stylesheet"]').href = `/style.css?t=${Date.now()}`;
    } else if (message.type === 'reload') {
      location.reload();
    } else if (message.type === 'unavailable') {
      unavailable = true;
      sync();
    }
  });
}

function sendRange(name, draft) {
  clearTimeout(draft.timer);
  draft.timer = null;
  clearTimeout(draft.expire);
  send(name, draft.value);
  draft.expire = setTimeout(() => {
    if (pending.get(name) === draft) pending.delete(name);
    syncRanges();
  }, 800);
}

function editRange(name, value, immediately = false) {
  drawRange(name, value);
  const draft = pending.get(name) ?? {};
  draft.value = sliderSetting(name, value);
  pending.set(name, draft);
  if (immediately) sendRange(name, draft);
  else if (!draft.timer) draft.timer = setTimeout(() => sendRange(name, draft), 80);
}

for (const name of ranges) {
  const input = element(name);
  input.addEventListener('input', () => editRange(name, input.valueAsNumber));
  input.addEventListener('change', () => {
    if (pending.has(name)) sendRange(name, pending.get(name));
  });
}

for (const button of motionButtons) {
  button.addEventListener('click', () => {
    if (state.fast) send('fast', 0);
    editRange('motion', Number(button.dataset.motion), true);
  });
}

element('play').addEventListener('click', () => send('pause', state.paused ? 0 : 1));
for (const [mode, name] of ['live', 'sequence', 'paint'].entries())
  element(name).addEventListener('click', () => send(state?.playback === undefined ? 'sequence' : 'playback', mode));
element('keep-canvas').addEventListener('change', (event) => send('keepCanvas', Number(event.target.checked)));
element('start-over').addEventListener('click', () => send('restart', 1));
element('retouch').addEventListener('click', () => send('retouch', Number(state.continuous || !state.retouch)));
for (const mode of ['continuous', 'fast', 'eraser'])
  element(mode).addEventListener('click', () => send(mode, Number(!state[mode])));
element('full').addEventListener('change', (event) => send('full', Number(event.target.checked)));
element('reuse').addEventListener('change', (event) => send('reuse', Number(event.target.checked)));
document.addEventListener('keydown', (event) => {
  if (event.code === 'Escape' && state?.eraser) send('eraser', 0);
  if (event.code === 'Space' && (event.target === document.body || event.target === element('art')) &&
      !element('play').disabled && !event.repeat) {
    event.preventDefault();
    send('pause', state.paused ? 0 : 1);
  }
});
element('import').addEventListener('click', () => element('files').click());
element('files').addEventListener('change', async (event) => {
  const files = Array.from(event.target.files);
  event.target.value = '';
  if (!files.length) return;
  uploads++;
  element('notice').textContent = 'Uploading images…';
  try {
    for (const file of files) {
      const response = await fetch(`/upload?name=${encodeURIComponent(file.name)}`, { method: 'POST', body: file });
      if (!response.ok) throw new Error(await response.text());
    }
    element('notice').textContent = '';
  } catch (error) {
    element('notice').textContent = error.message;
  } finally {
    uploads--;
  }
});

connect();
