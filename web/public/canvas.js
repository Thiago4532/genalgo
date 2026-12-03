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
    out vec4 color;
    out vec2 uv;
    flat out mediump int tip;
    void main() {
      vec2 axis = b - a;
      vec2 normal = vec2(-axis.y, axis.x) / max(length(axis), 0.000001);
      float radius = abs(dot(handle - (a + b) * 0.5, normal));
      vec2 p = mix(a, b, corner.x) + normal * radius * (corner.y * 2.0 - 1.0);
      gl_Position = vec4(p * vec2(1.5, -2.0), 0.0, 1.0);
      color = rgba;
      uv = corner;
      tip = int(brushIndex);
    }
  `);
  const fragment = compile(gl, gl.FRAGMENT_SHADER, `#version 300 es
    precision mediump float;
    uniform highp sampler2DArray brush;
    in vec4 color;
    in vec2 uv;
    flat in mediump int tip;
    out vec4 outputColor;
    void main() { outputColor = vec4(color.rgb, color.a * texture(brush, vec3(uv, float(tip))).r); }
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
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 1);

  let hasBrush = false;
  return {
    setBrush(width, height, layers, alpha) {
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
      gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R8, width, height, layers, 0, gl.RED, gl.UNSIGNED_BYTE, alpha);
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
  const mask = document.createElement('canvas');
  const stamp = document.createElement('canvas');
  const maskContext = mask.getContext('2d');
  const tint = stamp.getContext('2d');
  let hasBrush = false;
  return {
    setBrush(width, height, layers, alpha) {
      mask.width = stamp.width = width;
      stamp.height = height;
      mask.height = height * layers;
      const image = maskContext.createImageData(width, mask.height);
      for (let i = 0; i < alpha.length; i++)
        image.data[i * 4 + 3] = alpha[i];
      maskContext.putImageData(image, 0, 0);
      hasBrush = true;
    },
    draw(frame, width, height) {
      context.fillStyle = '#000';
      context.fillRect(0, 0, width, height);
      if (!hasBrush) return;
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
        tint.globalCompositeOperation = 'copy';
        const tip = data.getUint8(offset + 28);
        tint.drawImage(mask, 0, tip * stamp.height, stamp.width, stamp.height, 0, 0, stamp.width, stamp.height);
        tint.globalCompositeOperation = 'source-in';
        tint.fillStyle = `rgb(${red}, ${green}, ${blue})`;
        tint.fillRect(0, 0, stamp.width, stamp.height);
        const scaleX = width / aspect;
        context.save();
        context.globalAlpha = opacity / 255;
        context.setTransform(dx * scaleX, dy * height, nx * 2 * radius * scaleX, ny * 2 * radius * height,
          (x - nx * radius) * scaleX + width * .5, (y - ny * radius + .5) * height);
        context.drawImage(stamp, 0, 0, 1, 1);
        context.restore();
      }
    },
  };
}

export function drawingCanvas(canvas) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true });
  let painter = gl ? webglPainter(gl) : canvasPainter(canvas.getContext('2d', { alpha: false }));
  let latest = new ArrayBuffer(0);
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
    latest = frame;
    redraw();
  };
  render.setBrush = (width, height, layers, alpha) => {
    if (!width || !height || !layers || alpha.length !== width * height * layers) return;
    mask = [width, height, layers, alpha];
    if (!lost) painter.setBrush(...mask);
    redraw();
  };
  return render;
}
