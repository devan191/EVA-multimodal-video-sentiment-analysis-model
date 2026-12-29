import { EMOTIONS } from "./emotions.js";

/* The light in the room: glow spilling from the edges of the screen, coloured
   in patches whose share follows each emotion's score. */

const VERTEX = "attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}";
const FRAGMENT = `
precision highp float;
uniform vec2 size;
uniform vec4 box;
uniform float weight[7];
uniform vec3 hue[7];
uniform float phase, turbulence, level, power;

float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) { return .55 * noise(p) + .3 * noise(p * 2.1 + 7.) + .15 * noise(p * 4.3 + 19.); }

void main() {
  vec2 at = gl_FragCoord.xy;
  vec2 edge = abs(at - box.xy) - box.zw;
  float away = (length(max(edge, 0.)) + min(max(edge.x, edge.y), 0.)) / size.y;
  vec2 u = at / size.y * 1.7;
  vec2 bend = vec2(fbm(u + phase * .13), fbm(u + 5.2 - phase * .11)) - .5;
  u += bend * (.5 + turbulence * 1.5);

  vec3 color = vec3(0.);
  float total = 1e-4;
  for (int i = 0; i < 7; i++) {
    float seed = float(i) * 17.31;
    float n = noise(u * 1.3 + vec2(seed, -seed) + phase * .07);
    float k = weight[i] * exp(4. * (n - .5));
    k *= k;
    color += k * hue[i];
    total += k;
  }
  color /= total;

  float smoke = fbm(u * 1.9 - phase * .09);
  float glow = exp(-max(away, 0.) * (11.5 - 4.5 * level)) * (.12 + 2.1 * smoke * smoke);
  color = 1. - exp(-color * glow * power * 1.35);
  color += (hash(at + phase) - .5) / 160.;
  gl_FragColor = vec4(color, 1.);
}`;

export function createRoom(canvas) {
  const gl = canvas.getContext("webgl", { alpha: false, antialias: false, powerPreference: "low-power" });
  if (!gl) return { draw() {} };

  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    console.warn("The room light could not start:", gl.getProgramInfoLog(program));
    return { draw() {} };
  }
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const corner = gl.getAttribLocation(program, "p");
  gl.enableVertexAttribArray(corner);
  gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
  const at = (name) => gl.getUniformLocation(program, name);
  const u = Object.fromEntries(["size", "box", "weight", "hue", "phase", "turbulence", "level", "power"].map((n) => [n, at(n)]));
  gl.uniform3fv(u.hue, EMOTIONS.flatMap(({ hex }) =>
    [1, 3, 5].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255) ** 1.4)));

  return {
    draw({ screen, weights, phase, turbulence, level, power }) {
      const area = canvas.getBoundingClientRect();
      if (area.bottom < 0) return;
      // Soft light needs few pixels, so render small and let the browser scale.
      const scale = Math.min(0.6, 900 / area.width);
      const w = Math.round(area.width * scale), h = Math.round(area.height * scale);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        gl.viewport(0, 0, w, h);
      }
      const box = screen.getBoundingClientRect();
      gl.uniform2f(u.size, w, h);
      gl.uniform4f(u.box,
        (box.left + box.width / 2 - area.left) * scale,
        h - (box.top + box.height / 2 - area.top) * scale,
        (box.width / 2) * scale, (box.height / 2) * scale);
      gl.uniform1fv(u.weight, weights);
      gl.uniform1f(u.phase, phase);
      gl.uniform1f(u.turbulence, turbulence);
      gl.uniform1f(u.level, level);
      gl.uniform1f(u.power, power);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
  };
}
