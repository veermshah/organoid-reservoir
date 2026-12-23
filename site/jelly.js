// Draws the network as a translucent sphere in shallow water. The cells sit at the
// model's real positions and light up when the model says they spike.

const QUAD = `#version 300 es
in vec2 p; void main(){ gl_Position = vec4(p, 0., 1.); }`;

const SCENE = `#version 300 es
precision highp float;
uniform vec2 size, center; uniform float radius, time, energy; out vec4 o;
vec2 jitter(vec2 c){
  vec2 h = fract(sin(vec2(dot(c, vec2(127.1, 311.7)), dot(c, vec2(269.5, 183.3)))) * 43758.5453);
  return .5 + .42 * sin(time * .55 + 6.2832 * h);
}
// Light focused by ripples: bright seams between slowly drifting cells.
float caustic(vec2 p){
  p += .22 * vec2(sin(p.y * 1.7 + time * .4), sin(p.x * 1.9 - time * .33));
  vec2 c = floor(p), f = fract(p); float f1 = 9., f2 = 9.;
  for (int y = -1; y < 2; y++) for (int x = -1; x < 2; x++){
    vec2 g = vec2(x, y); float d = length(g + jitter(c + g) - f);
    if (d < f1){ f2 = f1; f1 = d; } else f2 = min(f2, d);
  }
  float e = f2 - f1;
  return .75 * exp(-e * 16.) + .35 * exp(-e * 4.5);
}
void main(){
  vec2 px = vec2(gl_FragCoord.x, size.y - gl_FragCoord.y);
  vec2 q = (px - center) / radius;
  float a = atan(q.y, q.x);
  float edge = 1. + .007 * sin(a * 3. + time * .9) + .004 * sin(a * 5. - time * 1.3) + energy * .006 * sin(a * 9. + time * 6.);
  float r = length(q) / edge;
  // water, with rings pushed out by activity
  float ring = sin(r * 26. - time * 9.) * exp(-max(r - 1., 0.) * 2.2) * energy;
  vec2 w = (px - center) / (radius * .42) + ring * .1;
  vec3 col = mix(vec3(.915, .955, .95), vec3(.83, .915, .915), smoothstep(0., 1., px.y / size.y));
  float calm = mix(.4, 1., smoothstep(-2.4, -.6, q.x)); // quieter behind the text
  col += caustic(w) * calm * vec3(.12, .085, .08) + ring * .03;
  // tinted shadow with a bright spot where the sphere focuses light
  vec2 s = (q - vec2(.3, .42)) / vec2(1.05, .95);
  float sh = 1. - smoothstep(.45, 1.35, length(s));
  col = mix(col, col * vec3(.93, .72, .72), sh * .75);
  col += vec3(.2, .13, .09) * exp(-dot(s - .42, s - .42) * 7.);
  if (r < 1.02){
    float z = sqrt(max(1. - r * r, 0.));
    vec3 n = normalize(vec3(q / edge, z + .001));
    vec3 l = normalize(vec3(-.5, -.75, .65));
    float d = dot(n, l) * .5 + .5;
    vec3 body = mix(vec3(.87, .38, .47), vec3(1., .82, .74), smoothstep(.12, .95, d));
    body = mix(body, vec3(.97, .58, .60), z * .3);
    // the tray shows through where the sphere is thin
    body = mix(col, body, mix(.62, .94, smoothstep(0., .75, z)));
    // light gathered on the far side
    body += vec3(.34, .27, .16) * pow(max(dot(n, normalize(vec3(.55, .8, .1))), 0.), 3.);
    body += caustic(q * 2. - n.xy * .9 + 7.) * vec3(.09, .08, .07) * z;
    body += energy * vec3(.07, .06, .02) * z;
    float rim = pow(1. - z, 3.);
    body = mix(body, vec3(1., .95, .93), rim * .7);
    float hl = smoothstep(.17, .10, length((q - vec2(-.38, -.55)) * mat2(.8, .6, -.6, .8) * vec2(.62, 1.35)));
    body = mix(body, vec3(1.), hl * .85);
    body = mix(body, vec3(1.), .5 * smoothstep(.055, .03, length(q - vec2(-.62, -.24))));
    col = mix(col, body, smoothstep(1.012, .992, r) * .95);
  }
  o = vec4(col, 1.);
}`;

const CELLS = `#version 300 es
in vec3 pos; in float glow; in float kind;
uniform vec2 size, center; uniform float radius, angle, dpr;
out float g; out float k; out float depth;
void main(){
  float c = cos(angle), s = sin(angle);
  vec3 q = vec3(c * pos.x + s * pos.z, pos.y, -s * pos.x + c * pos.z);
  float t = .32; q = vec3(q.x, cos(t) * q.y - sin(t) * q.z, sin(t) * q.y + cos(t) * q.z);
  float scale = kind > .5 ? 1.0 : .9;
  vec2 px = center + q.xy * radius * scale;
  gl_Position = vec4(px / size * 2. - 1., 0., 1.); gl_Position.y *= -1.;
  depth = q.z * .5 + .5; g = glow; k = kind;
  float base = kind > .5 ? radius * .036 : radius * mix(.017, .031, depth);
  gl_PointSize = base * (kind > .5 ? 1. + glow * 2.2 : 1. + glow * 4.5) * 1.6;
}`;

const CELL = `#version 300 es
precision highp float;
in float g; in float k; in float depth; out vec4 o;
void main(){
  float d = length(gl_PointCoord - .5) * 2.;
  if (d > 1.) discard;
  vec3 c; float a;
  if (k > .5){
    float core = smoothstep(.62 / (1. + g * 2.2) + .1, .62 / (1. + g * 2.2), d);
    c = mix(vec3(.11, .50, .53), vec3(.05, .42, .47), g);
    a = max(core, g * .55 * pow(1. - d, 1.5)) * mix(.12, 1., smoothstep(.3, .6, depth));
  } else {
    float w = .6 / (1. + g * 4.5);
    float core = smoothstep(w + .12, w, d);
    vec3 rest = vec3(.80, .33, .43), lit = vec3(1., .985, .86);
    c = mix(rest, lit, smoothstep(.05, .35, g));
    float halo = g * pow(1. - d, 2.) * .9;
    a = max(core * mix(.2, .6, depth), halo);
    a = max(a, core * g);
  }
  o = vec4(c * a, a);
}`;

function program(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  const u = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const { name } = gl.getActiveUniform(p, i);
    u[name] = gl.getUniformLocation(p, name);
  }
  return { p, u };
}

export class Jelly {
  constructor(canvas, place) {
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false });
    if (!gl) throw new Error("WebGL2 is not available");
    this.gl = gl;
    this.canvas = canvas;
    this.place = place; // (width, height) -> { x, y, r } in CSS pixels
    this.scene = program(gl, QUAD, SCENE);
    this.cells = program(gl, CELLS, CELL);
    this.quad = gl.createVertexArray();
    gl.bindVertexArray(this.quad);
    this.attribute(this.scene.p, "p", 2, new Float32Array([-1, -1, 3, -1, -1, 3]));
  }

  attribute(p, name, width, data, usage = this.gl.STATIC_DRAW) {
    const { gl } = this;
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, usage);
    const at = gl.getAttribLocation(p, name);
    gl.enableVertexAttribArray(at);
    gl.vertexAttribPointer(at, width, gl.FLOAT, false, 0, 0);
    return b;
  }

  load(model) {
    const { gl } = this;
    this.count = model.n + model.nElectrodes;
    this.glow = new Float32Array(this.count);
    const pos = new Float32Array(this.count * 3);
    pos.set(model.positions);
    pos.set(model.electrodes, model.n * 3);
    this.points = gl.createVertexArray();
    gl.bindVertexArray(this.points);
    this.attribute(this.cells.p, "pos", 3, pos);
    this.attribute(this.cells.p, "kind", 1, Float32Array.from({ length: this.count }, (_, i) => +(i >= model.n)));
    this.glowBuffer = this.attribute(this.cells.p, "glow", 1, this.glow, gl.DYNAMIC_DRAW);
  }

  draw(time, energy) {
    const { gl, canvas } = this;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.round(canvas.clientWidth * dpr);
    const h = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const { x, y, r } = this.place(canvas.clientWidth, canvas.clientHeight);
    gl.viewport(0, 0, w, h);
    const common = ({ p, u }) => {
      gl.useProgram(p);
      gl.uniform2f(u.size, w, h);
      gl.uniform2f(u.center, x * dpr, y * dpr);
      gl.uniform1f(u.radius, r * dpr);
    };
    common(this.scene);
    gl.disable(gl.BLEND);
    gl.uniform1f(this.scene.u.time, time);
    gl.uniform1f(this.scene.u.energy, energy);
    gl.bindVertexArray(this.quad);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (!this.points) return;
    common(this.cells);
    gl.uniform1f(this.cells.u.angle, time * 0.09);
    gl.bindVertexArray(this.points);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.glowBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.glow);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.POINTS, 0, this.count);
  }
}
