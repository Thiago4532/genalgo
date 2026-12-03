const aspect = 4 / 3;
const stride = 32;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
    throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}

function webglPainter(gl) {
  const vertex = compile(gl, gl.VERTEX_SHADER, `#version 300 es
    layout (location = 0) in vec2 a;
    layout (location = 1) in vec2 b;
    layout (location = 2) in vec2 handle;
    layout (location = 3) in vec4 rgba;
    layout (location = 4) in vec2 corner;
    layout (location = 5) in float brushIndex;
    layout (location = 6) in float paintRemaining;
    layout (location = 7) in float paintBackwards;
    out vec4 color;
    out vec2 uv;
    flat out mediump int tip;
    flat out mediump float remaining;
    flat out mediump float backwards;
    void main() {
      vec2 axis = b - a;
      vec2 normal = vec2(-axis.y, axis.x) / max(length(axis), 0.000001);
      float radius = abs(dot(handle - (a + b) * 0.5, normal));
      vec2 p = mix(a, b, corner.x) + normal * radius * (corner.y * 2.0 - 1.0);
      gl_Position = vec4(p * vec2(1.5, -2.0), 0.0, 1.0);
      color = rgba;
      uv = corner;
      tip = int(brushIndex);
      remaining = paintRemaining;
      backwards = paintBackwards;
    }
  `);
  const fragment = compile(gl, gl.FRAGMENT_SHADER, `#version 300 es
    precision mediump float;
    uniform highp sampler2DArray brush;
    in vec4 color;
    in vec2 uv;
    flat in mediump int tip;
    flat in mediump float remaining;
    flat in mediump float backwards;
    out vec4 outputColor;
    void main() {
      vec2 mark = texture(brush, vec3(uv, float(tip))).rg;
      vec3 tint = mark.g < 0.5 ? vec3(0.055, 0.074, 0.115) : vec3(1.0, 0.88, 0.66);
      vec3 pigment = mix(color.rgb, tint, abs(mark.g - 0.5) * 0.48);
      float along = backwards > 0.5 ? 1.0 - uv.x : uv.x;
      float reveal = remaining > 0.0 ? smoothstep(along - 0.025, along + 0.025, 1.0 - remaining) : 1.0;
      outputColor = vec4(pigment, color.a * mark.r * reveal);
    }
  `);
  const program = gl.createProgram();
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(program));
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  gl.useProgram(program);

  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(4);
  gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 0, 0);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  for (let index = 0; index < 4; index++) {
    const color = index === 3;
    gl.enableVertexAttribArray(index);
    gl.vertexAttribPointer(index, color ? 4 : 2, color ? gl.UNSIGNED_BYTE : gl.FLOAT, color, stride, index * 8);
    gl.vertexAttribDivisor(index, 1);
  }
  gl.enableVertexAttribArray(5);
  gl.vertexAttribPointer(5, 1, gl.UNSIGNED_BYTE, false, stride, 28);
  gl.vertexAttribDivisor(5, 1);
  gl.enableVertexAttribArray(6);
  gl.vertexAttribPointer(6, 1, gl.UNSIGNED_BYTE, true, stride, 29);
  gl.vertexAttribDivisor(6, 1);
  gl.enableVertexAttribArray(7);
  gl.vertexAttribPointer(7, 1, gl.UNSIGNED_BYTE, false, stride, 30);
  gl.vertexAttribDivisor(7, 1);
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.enable(gl.BLEND);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 0);

  let hasBrush = false;
  return {
    setBrush(width, height, layers, pixels) {
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
      gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.RG8, width, height, layers, 0, gl.RG, gl.UNSIGNED_BYTE, pixels);
      hasBrush = true;
    },
    draw(frame, width, height) {
      gl.viewport(0, 0, width, height);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (hasBrush && frame.byteLength) {
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(frame), gl.STREAM_DRAW);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, frame.byteLength / stride);
      }
    },
  };
}

function canvasPainter(context) {
  const cache = new Map();
  let texture, stampWidth, stampHeight;

  function tint(tip, red, green, blue) {
    const key = (tip << 24) | (red << 16) | (green << 8) | blue;
    if (cache.has(key)) return cache.get(key);
    const stamp = document.createElement('canvas');
    stamp.width = stampWidth;
    stamp.height = stampHeight;
    const brush = stamp.getContext('2d');
    const image = brush.createImageData(stampWidth, stampHeight);
    const size = stampWidth * stampHeight;
    const start = tip * size * 2;
    for (let i = 0; i < size; i++) {
      const hue = texture[start + 2 * i + 1] / 255;
      const mix = Math.abs(hue - .5) * .48;
      const shadow = hue < .5;
      image.data[4 * i] = red * (1 - mix) + (shadow ? .055 : 1) * 255 * mix;
      image.data[4 * i + 1] = green * (1 - mix) + (shadow ? .074 : .88) * 255 * mix;
      image.data[4 * i + 2] = blue * (1 - mix) + (shadow ? .115 : .66) * 255 * mix;
      image.data[4 * i + 3] = texture[start + 2 * i];
    }
    brush.putImageData(image, 0, 0);
    if (cache.size >= 384) cache.delete(cache.keys().next().value);
    cache.set(key, stamp);
    return stamp;
  }

  return {
    setBrush(width, height, layers, pixels) {
      stampWidth = width;
      stampHeight = height;
      texture = pixels;
      cache.clear();
    },
    draw(frame, width, height) {
      context.clearRect(0, 0, width, height);
      if (!texture) return;
      const data = new DataView(frame);
      for (let offset = 0; offset < data.byteLength; offset += stride) {
        const get = (i) => data.getFloat32(offset + 4 * i, true);
        const x = get(0), y = get(1), dx = get(2) - x, dy = get(3) - y;
        const length = Math.hypot(dx, dy);
        if (length < 0.000001) continue;
        const nx = -dy / length, ny = dx / length;
        const radius = Math.abs((get(4) - x) * nx + (get(5) - y) * ny);
        if (radius < 0.000001) continue;
        const [red, green, blue, opacity] = new Uint8Array(frame, offset + 24, 4);
        const tip = data.getUint8(offset + 28);
        const stamp = tint(tip, red, green, blue);
        const scaleX = width / aspect;
        context.save();
        context.globalAlpha = opacity / 255;
        context.setTransform(dx * scaleX, dy * height, nx * 2 * radius * scaleX, ny * 2 * radius * height,
          (x - nx * radius) * scaleX + width * .5, (y - ny * radius + .5) * height);
        const reveal = 1 - data.getUint8(offset + 29) / 255;
        const first = data.getUint8(offset + 30) ? 1 - reveal : 0;
        if (reveal > 0)
          context.drawImage(stamp, stamp.width * first, 0, stamp.width * reveal, stamp.height, first, 0, reveal, 1);
        context.restore();
      }
    },
  };
}

export function drawingCanvas(canvas, cursor) {
  const gl = canvas.getContext('webgl2', { alpha: true, antialias: true });
  let painter = gl ? webglPainter(gl) : canvasPainter(canvas.getContext('2d'));
  let latest = new ArrayBuffer(0);
  let brushPosition;
  let mask;
  let scheduled = false;
  let lost = false;

  function redraw() {
    if (scheduled || lost) return;
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      if (lost) return;
      const scale = Math.min(devicePixelRatio || 1, 2);
      const width = Math.max(1, Math.round(canvas.clientWidth * scale));
      const height = Math.max(1, Math.round(canvas.clientHeight * scale));
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      painter.draw(latest, width, height);
      cursor.hidden = !brushPosition;
      if (brushPosition) {
        const { x, y, angle, radius, ink, lifted, eraser } = brushPosition;
        const scale = (lifted ? 1.13 : 1) * Math.max(.7, Math.min(1.45, .66 + radius * canvas.clientHeight / 38));
        cursor.style.left = `${(x / aspect + .5) * 100}%`;
        cursor.style.top = `${(y + .5) * 100}%`;
        cursor.style.transform = `translate(-4px, -50%) rotate(${angle + Math.PI + (lifted ? .16 : 0)}rad) scale(${scale})`;
        cursor.style.opacity = lifted ? '.65' : '1';
        cursor.toggleAttribute('data-eraser', eraser);
        cursor.style.setProperty('--brush-ink', `rgb(${ink[0]}, ${ink[1]}, ${ink[2]})`);
      }
    });
  }

  canvas.addEventListener('webglcontextlost', (event) => {
    event.preventDefault();
    lost = true;
  });
  canvas.addEventListener('webglcontextrestored', () => {
    painter = webglPainter(gl);
    if (mask) painter.setBrush(...mask);
    lost = false;
    redraw();
  });
  new ResizeObserver(redraw).observe(canvas);
  const render = (frame) => {
    if (mask?.[2] === 1) {
      const oldStride = 28;
      if (frame.byteLength % oldStride) return;
      const old = new Uint8Array(frame);
      const expanded = new Uint8Array(old.length / oldStride * stride);
      for (let offset = 0; offset < old.length; offset += oldStride)
        expanded.set(old.subarray(offset, offset + oldStride), offset / oldStride * stride);
      frame = expanded.buffer;
    }
    if (frame.byteLength % stride) return;
    brushPosition = undefined;
    const end = frame.byteLength - stride;
    if (end >= 0) {
      const record = new DataView(frame, end);
      if (record.getUint8(28) === 255) {
        const x = record.getFloat32(0, true), y = record.getFloat32(4, true);
        const angle = Math.atan2(record.getFloat32(12, true) - y, record.getFloat32(8, true) - x);
        brushPosition = { x, y, angle, radius: record.getFloat32(16, true), ink: new Uint8Array(frame, end + 24, 3),
          lifted: record.getUint8(29) !== 0, eraser: record.getUint8(30) !== 0 };
        frame = frame.slice(0, end);
      }
    }
    latest = frame;
    redraw();
  };
  render.setBrush = (width, height, layers, channels, pixels) => {
    if (!width || !height || !layers || ![1, 2].includes(channels) || pixels.length !== width * height * layers * channels) return;
    if (channels === 1) {
      const packed = new Uint8Array(pixels.length * 2);
      for (let i = 0; i < pixels.length; i++) {
        packed[2 * i] = pixels[i];
        packed[2 * i + 1] = 128;
      }
      pixels = packed;
    }
    mask = [width, height, layers, pixels];
    if (!lost) painter.setBrush(...mask);
    redraw();
  };
  return render;
}
