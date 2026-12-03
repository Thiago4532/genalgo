import { drawingCanvas } from './canvas.js';

const element = (id) => document.getElementById(id);
const render = drawingCanvas(element('art'), element('paint-cursor'));
const readOnly = new URLSearchParams(location.search).has('view');
document.documentElement.classList.toggle('spectator', readOnly);
if (readOnly) document.querySelector('.watch-link').hidden = true;

const ranges = ['strokes', 'motion', 'search', 'opacity'];
const actions = ['play', 'live', 'sequence', 'paint', 'full', 'reuse', 'keep-canvas', 'retouch', 'start-over', ...ranges];
const pending = new Map();
let socket, state;
let connected = false;
let unavailable = false;
let uploads = 0;
let shownBackdrop = 0;

function send(name, value) {
  if (connected && !readOnly)
    socket.send(JSON.stringify({ name, value }));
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

function drawRange(name, value) {
  const input = element(name);
  input.value = value;
  const fill = 100 * (input.value - input.min) / (input.max - input.min);
  input.style.setProperty('--fill', `${fill}%`);
  const text = name === 'strokes' ? String(value) :
    name === 'search' && value === 100 ? 'Unlimited' : `${value}%`;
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
    if (pending.has(name)) continue;
    const value = name === 'search' ? (state.search === 0 ? 100 : Math.round(Math.log2(state.search) * 10)) : state[name];
    drawRange(name, value);
  }
}

function sync() {
  updateGallery();
  const active = state?.images[state.active];
  const playback = state?.playback ?? Number(Boolean(state?.sequence));
  const finished = playback === 2 && state.count >= state.strokes && !state.retouching;
  const canControl = connected && !unavailable && !readOnly;
  element('import').disabled = !canControl;
  for (const name of actions)
    element(name).disabled = !canControl || !active;
  element('title').textContent = active?.label ?? 'Untitled';
  element('empty').hidden = !connected || !!active;
  const connection = element('connection');
  connection.toggleAttribute('data-live', connected && !unavailable && state?.status === 'running' && !state.paused && !finished);
  connection.textContent = !connected ? 'Connecting' : unavailable || state?.status === 'failed' ? 'Search unavailable' :
    state?.paused ? 'Paused' : state?.status === 'loading' ? 'Loading' : state?.retouching ? 'Retouching' :
    finished ? 'Finished' : active ? 'Painting' : 'Ready';
  if (!state) return;
  element('layers').textContent = active ? `${state.count} / ${state.strokes} strokes` : '';
  if (!uploads) element('notice').textContent = state.notice;
  element('full').checked = Boolean(state.full);
  element('paint').hidden = state.playback === undefined;
  element('paint-controls').hidden = playback !== 2;
  element('keep-canvas').checked = Boolean(state.keepCanvas);
  element('retouch').hidden = state.retouch === undefined;
  element('retouch').setAttribute('aria-pressed', String(Boolean(state.retouch)));
  element('reuse-row').hidden = state.reuse === undefined || playback === 2;
  element('reuse').checked = Boolean(state.reuse);
  for (const [mode, name] of ['live', 'sequence', 'paint'].entries())
    element(name).setAttribute('aria-pressed', String(playback === mode));
  const backdrop = state.backdrop ?? 0;
  if (backdrop !== shownBackdrop) {
    shownBackdrop = backdrop;
    const image = element('paint-base');
    image.hidden = !backdrop;
    if (backdrop) image.src = `/paint-base?v=${backdrop}`;
    else image.removeAttribute('src');
  }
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
    sync();
  });
  socket.addEventListener('close', () => {
    connected = false;
    sync();
    setTimeout(connect, 800);
  });
  socket.addEventListener('message', ({ data }) => {
    if (typeof data !== 'string') {
      render(data);
      return;
    }
    const message = JSON.parse(data);
    if (message.type === 'state') {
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

for (const name of ranges) {
  const input = element(name);
  input.addEventListener('input', () => {
    const value = input.valueAsNumber;
    drawRange(name, value);
    const draft = pending.get(name) ?? {};
    draft.value = sliderSetting(name, value);
    pending.set(name, draft);
    if (!draft.timer) draft.timer = setTimeout(() => sendRange(name, draft), 80);
  });
  input.addEventListener('change', () => {
    if (pending.has(name)) sendRange(name, pending.get(name));
  });
}

element('play').addEventListener('click', () => send('pause', state.paused ? 0 : 1));
for (const [mode, name] of ['live', 'sequence', 'paint'].entries())
  element(name).addEventListener('click', () => send(state?.playback === undefined ? 'sequence' : 'playback', mode));
element('keep-canvas').addEventListener('change', (event) => send('keepCanvas', Number(event.target.checked)));
element('start-over').addEventListener('click', () => send('restart', 1));
element('retouch').addEventListener('click', () => send('retouch', Number(!state.retouch)));
element('full').addEventListener('change', (event) => send('full', Number(event.target.checked)));
element('reuse').addEventListener('change', (event) => send('reuse', Number(event.target.checked)));
document.addEventListener('keydown', (event) => {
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
