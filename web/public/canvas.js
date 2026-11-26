const aspect = 4 / 3;
const stride = 28;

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
    layout (location = 2) in vec2 c;
    layout (location = 3) in vec4 rgba;
    layout (location = 4) in float corner;
    out vec4 color;
    void main() {
      vec2 p = corner < 0.5 ? a : corner < 1.5 ? b : c;
      gl_Position = vec4(p * vec2(1.5, -2.0), 0.0, 1.0);
      color = rgba;
    }
  `);
  const fragment = compile(gl, gl.FRAGMENT_SHADER, `#version 300 es
    precision mediump float;
    in vec4 color;
    out vec4 outputColor;
    void main() { outputColor = color; }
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
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 1, 2]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(4);
  gl.vertexAttribPointer(4, 1, gl.FLOAT, false, 0, 0);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  for (let index = 0; index < 4; index++) {
    const color = index === 3;
    gl.enableVertexAttribArray(index);
    gl.vertexAttribPointer(index, color ? 4 : 2, color ? gl.UNSIGNED_BYTE : gl.FLOAT, color, stride, index * 8);
    gl.vertexAttribDivisor(index, 1);
  }
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 1);

  return (frame, width, height) => {
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (frame.byteLength) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(frame), gl.STREAM_DRAW);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 3, frame.byteLength / stride);
    }
  };
}

function canvasPainter(context) {
  return (frame, width, height) => {
    context.fillStyle = '#000';
    context.fillRect(0, 0, width, height);
    const data = new DataView(frame);
    for (let offset = 0; offset < data.byteLength; offset += stride) {
      const x = (i) => (data.getFloat32(offset + i * 8, true) / aspect + .5) * width;
      const y = (i) => (data.getFloat32(offset + i * 8 + 4, true) + .5) * height;
      const color = new Uint8Array(frame, offset + 24, 4);
      context.fillStyle = `rgba(${color[0]}, ${color[1]}, ${color[2]}, ${color[3] / 255})`;
      context.beginPath();
      context.moveTo(x(0), y(0));
      context.lineTo(x(1), y(1));
      context.lineTo(x(2), y(2));
      context.closePath();
      context.fill();
    }
  };
}

export function drawingCanvas(canvas) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: true });
  let painter = gl ? webglPainter(gl) : canvasPainter(canvas.getContext('2d', { alpha: false }));
  let latest = new ArrayBuffer(0);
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
      painter(latest, width, height);
    });
  }

  canvas.addEventListener('webglcontextlost', (event) => {
    event.preventDefault();
    lost = true;
  });
  canvas.addEventListener('webglcontextrestored', () => {
    painter = webglPainter(gl);
    lost = false;
    redraw();
  });
  new ResizeObserver(redraw).observe(canvas);
  return (frame) => {
    if (frame.byteLength % stride) return;
    latest = frame;
    redraw();
  };
}
