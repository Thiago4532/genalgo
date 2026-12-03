import { spawn } from 'node:child_process';
import { createReadStream, createWriteStream, watch } from 'node:fs';
import { mkdir, mkdtemp, rm, stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { Transform } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { WebSocket, WebSocketServer } from 'ws';

const root = fileURLToPath(new URL('../', import.meta.url));
const publicDirectory = join(root, 'web/public');
const { values: options } = parseArgs({ options: {
  host: { type: 'string', default: '127.0.0.1' },
  port: { type: 'string', default: '8080' },
  engine: { type: 'string', default: 'CUDA' },
  image: { type: 'string' },
  binary: { type: 'string', default: join(root, 'build/genalgo') },
  data: { type: 'string', default: join(root, 'build/web-studio') },
  'max-strokes': { type: 'string' },
  'max-triangles': { type: 'string' },
  dev: { type: 'boolean' },
} });
const port = Number(options.port);
if (!Number.isInteger(port) || port < 1 || port > 65535)
  throw new Error('Port must be between 1 and 65535');

await mkdir(resolve(options.data), { recursive: true });
const staging = await mkdtemp(join(tmpdir(), 'genalgo-studio-'));
const args = ['--studio-worker', '-e', options.engine];
if (options.image) args.push('-i', resolve(options.image));
const strokeLimit = options['max-strokes'] ?? options['max-triangles'];
if (strokeLimit) args.push('--max-strokes', strokeLimit);

const worker = spawn(resolve(options.binary), args, {
  env: { ...process.env, XDG_DATA_HOME: resolve(options.data) },
  stdio: ['pipe', 'pipe', 'inherit'],
});
let state, stateMessage, brushMessage, frame, backdrop;
const canvases = new Map();
let imageIndexes = new Map();
let available = true;

const controls = {
  select: () => [0, (state?.images.length ?? 0) - 1],
  strokes: () => [1, state?.maxStrokes ?? 1000],
  opacity: () => [0, 100],
  motion: () => [0, 100],
  search: () => [0, 1024],
  pause: () => [0, 1],
  sequence: () => [0, 1],
  playback: () => [0, 2],
  keepCanvas: () => [0, 1],
  restart: () => [1, 1],
  retouch: () => [0, 1],
  continuous: () => [0, 1],
  fast: () => [0, 1],
  eraser: () => [0, 1],
  full: () => [0, 1],
  reuse: () => [0, 1],
};

function command(name, value) {
  if (available && !worker.stdin.writableNeedDrain)
    return worker.stdin.write(JSON.stringify({ name, value: String(value) }) + '\n');
  return false;
}

const sockets = new WebSocketServer({ noServer: true, maxPayload: 4096, perMessageDeflate: false });
function sendFrame(socket) {
  if (!frame || socket.readyState !== WebSocket.OPEN || socket.sendingFrame || socket.lastFrame === frame) return;
  socket.sendingFrame = true;
  socket.lastFrame = frame;
  socket.send(frame, { binary: true }, (error) => {
    socket.sendingFrame = false;
    if (!error) sendFrame(socket);
  });
}

function broadcast(data) {
  for (const socket of sockets.clients) {
    if (socket.readyState !== WebSocket.OPEN) continue;
    if (socket.bufferedAmount > 2_000_000) {
      socket.terminate();
      continue;
    }
    socket.send(data);
  }
}

let pending = Buffer.alloc(0);
worker.stdout.on('data', (chunk) => {
  pending = pending.length ? Buffer.concat([pending, chunk]) : chunk;
  while (pending.length >= 5) {
    const length = pending.readUInt32LE();
    if (length > 8_000_000) {
      console.error('Invalid studio worker packet');
      worker.kill();
      return;
    }
    if (pending.length < length + 5) return;
    const payload = pending.subarray(5, length + 5);
    if (pending[4] === 83) {
      state = JSON.parse(payload.toString());
      const images = state.images.map(({ name, path }) => ({ name, id: basename(dirname(path)) }));
      imageIndexes = new Map(images.map(({ id }, index) => [id, index]));
      stateMessage = JSON.stringify({ type: 'state', ...state, images });
      broadcast(stateMessage);
    } else if (pending[4] === 77) {
      const [width, height, layers, channels] = payload;
      brushMessage = JSON.stringify({ type: 'brush', width, height, layers, channels, pixels: payload.subarray(4).toString('base64') });
      broadcast(brushMessage);
    } else if (pending[4] === 66) {
      backdrop = payload.length ? payload : undefined;
    } else if (pending[4] === 67 && payload.length >= 4) {
      const version = payload.readUInt32LE();
      if (version) {
        canvases.set(version, payload.subarray(4));
        if (canvases.size > 4) canvases.delete(canvases.keys().next().value);
      }
    } else if (pending[4] === 70 || pending[4] === 80) {
      frame = payload;
      for (const socket of sockets.clients) sendFrame(socket);
    }
    pending = pending.subarray(length + 5);
  }
});

function sameOrigin(request) {
  const origin = request.headers.origin;
  return origin === undefined || origin === `http://${request.headers.host}`;
}

const assets = new Map([
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/app.js', ['app.js', 'text/javascript; charset=utf-8']],
  ['/canvas.js', ['canvas.js', 'text/javascript; charset=utf-8']],
  ['/eraser.js', ['eraser.js', 'text/javascript; charset=utf-8']],
  ['/style.css', ['style.css', 'text/css; charset=utf-8']],
]);

function reply(response, status, body) {
  response.writeHead(status, { 'Content-Type': 'text/plain; charset=utf-8' });
  response.end(body);
}

async function upload(request, response, url) {
  const maxSize = 32 * 1024 * 1024;
  if (!sameOrigin(request)) return reply(response, 403, 'Invalid origin');
  if (!available) return reply(response, 503, 'Search unavailable');
  const size = Number(request.headers['content-length']);
  if (!Number.isInteger(size) || size < 1 || size > maxSize)
    return reply(response, 413, 'Choose an image under 32 MB');
  const name = basename((url.searchParams.get('name') || '').replaceAll('\\', '/')).replaceAll(/[\u0000-\u001f\u007f]/g, '');
  if (!name || name === '.' || name === '..' || Buffer.byteLength(name) > 200)
    return reply(response, 400, 'Invalid file name');

  const directory = await mkdtemp(join(staging, 'image-'));
  const file = join(directory, name);
  try {
    let received = 0;
    const limit = new Transform({
      transform(chunk, encoding, done) {
        received += chunk.length;
        if (received > maxSize) done(new Error('Image is too large'));
        else done(null, chunk);
      },
    });
    await pipeline(request, limit, createWriteStream(file, { flags: 'wx' }));
    if (!available || worker.stdin.writableNeedDrain)
      throw new Error('Search unavailable');
    command('upload', file);
    reply(response, 202, 'Importing image');
  } catch (error) {
    await rm(directory, { recursive: true, force: true });
    if (!response.destroyed) reply(response, 503, error.message);
  }
}

async function serve(request, response) {
  const url = new URL(request.url, 'http://localhost');
  if (request.method === 'POST' && url.pathname === '/upload')
    return upload(request, response, url);
  if (request.method !== 'GET') return reply(response, 405, 'Method not allowed');
  if (url.pathname === '/paint-base') {
    const version = Number(url.searchParams.get('v'));
    const image = canvases.get(version) ?? (version === state?.backdrop ? backdrop : undefined);
    if (!image) return reply(response, 404, 'Canvas not found');
    response.writeHead(200, { 'Content-Type': 'image/png', 'Content-Length': image.length, 'Cache-Control': 'no-store' });
    response.end(image);
    return;
  }

  let asset = assets.get(url.pathname);
  if (asset) {
    asset = [join(publicDirectory, asset[0]), asset[1]];
  } else {
    const match = /^\/preview\/([^/]+)$/.exec(url.pathname);
    if (match) {
      const index = imageIndexes.get(decodeURIComponent(match[1]));
      const image = state?.images[index];
      if (image) asset = [image.path, 'image/png'];
    }
  }
  if (!asset) return reply(response, 404, 'Not found');

  const [file, type] = asset;
  const { size } = await stat(file);
  response.writeHead(200, {
    'Content-Type': type,
    'Content-Length': size,
    'Cache-Control': type === 'image/png' ? 'private, max-age=3600' : 'no-store',
  });
  await pipeline(createReadStream(file), response);
}

const server = createServer((request, response) => {
  serve(request, response).catch((error) => {
    if (!response.headersSent) reply(response, error.code === 'ENOENT' ? 404 : 500, 'Could not serve request');
    else response.destroy();
  });
});
server.on('upgrade', (request, socket, head) => {
  const url = new URL(request.url, 'http://localhost');
  if (url.pathname !== '/studio' || !sameOrigin(request)) return socket.destroy();
  sockets.handleUpgrade(request, socket, head, (client) => {
    client.on('error', () => client.terminate());
    if (!available) client.send(JSON.stringify({ type: 'unavailable' }));
    if (brushMessage) client.send(brushMessage);
    if (stateMessage) client.send(stateMessage);
    sendFrame(client);
    if (url.searchParams.has('view')) return;
    client.on('message', (raw, binary) => {
      if (binary) return;
      try {
        const { name, value } = JSON.parse(raw.toString());
        if (name === 'erase') {
          if (!state?.eraser || !Array.isArray(value) || value.length < 3 || value.length > 361 || value.length % 2 !== 1) return;
          const [radius, ...points] = value;
          if (!Number.isInteger(radius) || radius < 8 || radius > 120 ||
              points.some(point => !Number.isInteger(point) || point < 0 || point > 1000)) return;
          command(name, value.join(','));
          return;
        }
        if (typeof name !== 'string' || !Object.hasOwn(controls, name)) return;
        const setting = name === 'select' && typeof value === 'string' ? imageIndexes.get(value) : value;
        if (!Number.isInteger(setting)) return;
        const [minimum, maximum] = controls[name]();
        if (setting >= minimum && setting <= maximum) command(name, setting);
      } catch {
        // Ignore malformed controls and keep the session connected.
      }
    });
  });
});

let reloadTimer;
let reloadPage = false;
const watcher = options.dev && watch(publicDirectory, (event, filename) => {
  reloadPage ||= filename !== 'style.css';
  clearTimeout(reloadTimer);
  reloadTimer = setTimeout(() => {
    broadcast(JSON.stringify({ type: reloadPage ? 'reload' : 'style' }));
    reloadPage = false;
  }, 100);
});
let stopping = false;
function unavailable(error) {
  if (!available) return;
  available = false;
  if (stopping) return;
  console.error('Studio worker stopped', error ?? '');
  broadcast(JSON.stringify({ type: 'unavailable' }));
}
worker.on('error', unavailable);
worker.on('exit', unavailable);
worker.stdin.on('error', unavailable);

function stop() {
  if (stopping) return;
  stopping = true;
  if (watcher) watcher.close();
  server.close();
  for (const socket of sockets.clients) socket.terminate();
  worker.stdin.end();
  worker.once('close', () => rm(staging, { recursive: true, force: true }));
  if (!available) void rm(staging, { recursive: true, force: true });
}

server.on('error', (error) => {
  console.error(error.message);
  process.exitCode = 1;
  stop();
});
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
server.listen(port, options.host, () => console.log(`Genalgo Studio · http://${options.host}:${port}`));
