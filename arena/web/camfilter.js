// Camera "realism" filters for the robot-camera view: what a real small robot camera adds on top of
// a clean render. One full-screen shader pass (plus a motion-trail pass), all in three.js core:
//   lens distortion (barrel) and chromatic aberration, vignetting, soft focus, sensor noise
//   (shot noise grows with brightness, read noise is flat), glare around bright areas,
//   white balance, exposure / contrast / saturation, ACES filmic tone mapping,
//   JPEG-like compression (chroma averaged over 8x8 blocks, coarse luma steps) and motion trail.
// Used for the live preview in the web UI only; the agent's own photos are not filtered.
import * as THREE from "three";

// the robot-camera preview: a wide-angle lens (barrel distortion, slight colour fringe, vignette, soft focus);
// no sensor noise or compression blocks. shad / high: colour added to the shadows / highlights, fade lifts the blacks
const W = {k: 0.28, chroma: 0.004, vignette: 0.6, blur: 0.3, glare: 0.2};
export const PRESETS = [{name: "Off"}, {...W, name: "Wide-angle lens", sat: 0.95, warm: 0.1},
                        {name: "Clean", blur: 0.3, glare: 0.2, sat: 0.95, warm: 0.1}];   // 3D view: AA, soft focus + grading, no lens

const VERT = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const TRAIL = `
uniform sampler2D tNew, tOld; uniform float uTrail; varying vec2 vUv;
void main() { gl_FragColor = vec4(mix(texture2D(tNew, vUv).rgb, texture2D(tOld, vUv).rgb, uTrail), 1.0); }`;

const FILTER = `
uniform sampler2D tSrc; uniform vec2 uRes; uniform float uTime;
uniform float k, chroma, vignette, blur, noise, readN, sat, contrast, exposure, warm, jpeg, glare, aces, fade;
uniform vec3 shad, high;
varying vec2 vUv;
float hash(vec2 p) {                             // pcg-style integer hash: no visible pattern
  uvec2 v = uvec2(ivec2(p) + 4096);
  uint h = v.x * 1664525u + v.y * 22695477u + 1013904223u;
  h ^= h >> 16; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
  return float(h) / 4294967295.0;
}
vec2 warp(vec2 uv, float kk) {                    // barrel: an output pixel at radius r shows the scene at r(1 + k r^2)
  vec2 d = uv - 0.5; float a = uRes.x / uRes.y;
  vec2 da = vec2(d.x * a, d.y); float r2 = dot(da, da), rmax2 = 0.25 * (a * a + 1.0);
  return 0.5 + d * (1.0 + kk * r2) / (1.0 + kk * rmax2);
}
vec3 tap(vec2 uv) { return texture2D(tSrc, clamp(uv, 0.0, 1.0)).rgb; }
vec3 lens(vec2 uv) {                              // soft focus: a small disc of taps
  if (blur <= 0.0) return tap(uv);
  vec2 px = blur / uRes; vec3 s = tap(uv) * 2.0;
  for (int i = 0; i < 6; i++) { float a = float(i) * 1.0472; s += tap(uv + px * vec2(cos(a), sin(a))); }
  return s / 8.0;
}
vec3 aces_tm(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
vec3 to_srgb(vec3 c) { c = max(c, 0.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
  vec2 uvR = warp(vUv, k + chroma * 8.0), uvG = warp(vUv, k), uvB = warp(vUv, k - chroma * 8.0);
  if (any(lessThan(uvG, vec2(0.0))) || any(greaterThan(uvG, vec2(1.0)))) { gl_FragColor = vec4(0, 0, 0, 1); return; }
  vec3 c = vec3(lens(uvR).r, lens(uvG).g, lens(uvB).b);
  if (glare > 0.0) {                              // light bleeding around bright spots (windows, lamps)
    vec3 g = vec3(0.0);
    for (int i = 0; i < 12; i++) {
      float a = float(i) * 0.5236, rr = (i < 6 ? 6.0 : 14.0);
      g += max(tap(uvG + rr / uRes * vec2(cos(a), sin(a))) - 0.75, 0.0);
    }
    c += g / 12.0 * glare * 2.0;
  }
  c *= exposure;
  c *= vec3(1.0 + 0.08 * warm, 1.0, 1.0 - 0.12 * warm);
  vec2 d = vUv - 0.5; d.x *= uRes.x / uRes.y;
  c *= 1.0 - vignette * smoothstep(0.2, 0.85, length(d));
  if (aces > 0.5) c = aces_tm(c);
  vec3 s = to_srgb(c);
  float l = luma(s);
  s = mix(vec3(l), s, sat);
  s = (s - 0.5) * contrast + 0.5;
  s += shad * (1.0 - l) * (1.0 - l) + high * l * l;  // split toning
  s = fade + s * (1.0 - fade);
  vec2 px = floor(vUv * uRes);                    // sensor noise: shot noise ~ sqrt(signal) + flat read noise
  float t = floor(uTime * 30.0);
  vec2 q = px + vec2(t * 131.0, t * 71.0);
  vec3 n = vec3(hash(q), hash(q + vec2(1009.0, 0.0)), hash(q + vec2(0.0, 2003.0))) - 0.5;
  float nl = hash(q + vec2(3001.0, 4001.0)) - 0.5;
  s += (mix(n, vec3(nl), 0.6)) * (noise * sqrt(max(l, 0.0)) + readN) * 2.0;
  if (jpeg > 0.0) {                               // JPEG-ish: chroma from the 8x8 block, luma in coarse steps
    vec2 bc = (floor(vUv * uRes / 8.0) * 8.0 + 4.0) / uRes;
    vec3 b = to_srgb(lens(warp(bc, k)) * exposure);
    float yb = luma(b), ys = luma(s);
    vec3 chromaB = b - yb, chromaS = s - ys;
    float steps = mix(256.0, 20.0, jpeg);
    ys = floor(ys * steps + 0.5) / steps;
    s = ys + mix(chromaS, chromaB, 0.7 * jpeg);
  }
  gl_FragColor = vec4(clamp(s, 0.0, 1.0), 1.0);
}`;

export class CamFilter {
  constructor(renderer) {
    this.r = renderer;
    this.preset = PRESETS[0];
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
    this.post = new THREE.Scene();
    this.post.add(this.quad);
    this.trail = new THREE.ShaderMaterial({vertexShader: VERT, fragmentShader: TRAIL,
      uniforms: {tNew: {value: null}, tOld: {value: null}, uTrail: {value: 0}}, depthTest: false});
    const u = {tSrc: {value: null}, uRes: {value: new THREE.Vector2(1, 1)}, uTime: {value: 0}};
    for (const n of ["k", "chroma", "vignette", "blur", "noise", "readN", "sat", "contrast", "exposure", "warm",
                     "jpeg", "glare", "aces", "fade"]) u[n] = {value: 0};
    u.shad = {value: new THREE.Vector3()}; u.high = {value: new THREE.Vector3()};
    this.filter = new THREE.ShaderMaterial({vertexShader: VERT, fragmentShader: FILTER, uniforms: u, depthTest: false});
    this.rts = null;
    this.flip = 0;
  }
  set(i) { this.preset = PRESETS[(i + PRESETS.length) % PRESETS.length]; this.fresh = true; }
  _targets(w, h) {
    if (this.rts && this.rts[0].width === 2 * w && this.rts[0].height === 2 * h) return;
    if (this.rts) this.rts.forEach(t => t.dispose());
    // anti-aliasing without changing the resolution: the scene is drawn at 2x size with 4x MSAA, and the
    // filter reads it back with linear sampling at the output size (each output pixel = mean of 2x2)
    const o = {type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter};
    this.rts = [new THREE.WebGLRenderTarget(2 * w, 2 * h, {...o, samples: 4}), new THREE.WebGLRenderTarget(2 * w, 2 * h, o),
                new THREE.WebGLRenderTarget(2 * w, 2 * h, o)];          // scene, trail A, trail B
    this.fresh = true;
  }
  render(scene, camera) {
    const p = this.preset, r = this.r;
    if (p.name === "Off") { r.setRenderTarget(null); r.render(scene, camera); return; }
    const size = r.getDrawingBufferSize(new THREE.Vector2());
    this._targets(size.x, size.y);
    const [rtScene, a, b] = this.rts;
    r.setRenderTarget(rtScene);
    r.render(scene, camera);
    // motion trail: blend this frame with the previous blended frame
    const out = this.flip ? a : b, prev = this.flip ? b : a;
    this.flip ^= 1;
    this.trail.uniforms.tNew.value = rtScene.texture;
    this.trail.uniforms.tOld.value = prev.texture;
    this.trail.uniforms.uTrail.value = this.fresh ? 0 : (p.trail || 0);
    this.fresh = false;
    this.quad.material = this.trail;
    r.setRenderTarget(out);
    r.render(this.post, this.cam);
    const u = this.filter.uniforms;
    u.tSrc.value = out.texture;
    u.uRes.value.set(size.x, size.y);
    u.uTime.value = performance.now() / 1000;
    const val = {k: p.k, chroma: p.chroma, vignette: p.vignette, blur: p.blur, noise: p.noise, readN: p.read,
                 sat: p.sat ?? 1, contrast: p.contrast ?? 1, exposure: p.exposure ?? 1, warm: p.warm, jpeg: p.jpeg,
                 glare: p.glare, aces: p.aces, fade: p.fade};
    for (const [n, v] of Object.entries(val)) u[n].value = v || 0;
    u.shad.value.fromArray(p.shad || [0, 0, 0]); u.high.value.fromArray(p.high || [0, 0, 0]);
    this.quad.material = this.filter;
    r.setRenderTarget(null);
    r.render(this.post, this.cam);
  }
}
