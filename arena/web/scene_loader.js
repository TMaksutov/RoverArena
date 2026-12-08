// Builds a three.js scene from scene3d.json (World.export in arena/world.py).
// Shared by the UI's free 3D view and the robot-camera renderer (arena/web/render.html), so the
// agent's frame and the person's view come from the same code. z is up, metres.
import * as THREE from "three";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { MTLLoader } from "three/addons/loaders/MTLLoader.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const texLoader = new THREE.TextureLoader(), texCache = {};

function texture(url) {
  if (!texCache[url]) {
    texCache[url] = texLoader.loadAsync(url).then(t => { t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; });
  }
  return texCache[url];
}

async function material(s, flat) {
  const o = {color: new THREE.Color().setRGB(s.rgba[0], s.rgba[1], s.rgba[2], THREE.SRGBColorSpace),
             side: THREE.DoubleSide};
  if (s.tex) o.map = await texture(s.tex).catch(() => null);
  if (s.rgba[3] < 1) { o.transparent = true; o.opacity = s.rgba[3]; }
  return flat ? new THREE.MeshBasicMaterial(o) : new THREE.MeshLambertMaterial(o);
}

function geometry(s) {
  if (s.g === "box") return new THREE.BoxGeometry(s.size[0], s.size[1], s.size[2]);
  if (s.g === "sphere") return new THREE.SphereGeometry(s.r, 20, 14);
  if (s.g === "cyl" || s.g === "capsule") {      // three's axis is y, ours is z
    const g = s.g === "cyl" ? new THREE.CylinderGeometry(s.r, s.r, s.l, 24) : new THREE.CapsuleGeometry(s.r, s.l, 6, 16);
    return g.rotateX(Math.PI / 2);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(s.v, 3));
  if (s.uv) g.setAttribute("uv", new THREE.Float32BufferAttribute(s.uv, 2));
  g.setIndex(s.i);
  if (s.n) g.setAttribute("normal", new THREE.Float32BufferAttribute(s.n, 3)); else g.computeVertexNormals();
  return g;
}

export function place(obj, pos, orn) {
  obj.position.set(pos[0], pos[1], pos[2]);
  obj.quaternion.set(orn[0], orn[1], orn[2], orn[3]);
}

// Move a robot to its new pose and roll its wheels by the distance each side travelled
// (skid steer: forward motion plus the turn, wheel y = lateral offset of that side).
export function placeMover(g, v) {
  const p = g.userData.last, yaw = 2 * Math.atan2(v[5], v[6]);
  if (p && g.userData.wheels) {
    const dx = v[0] - p[0], dy = v[1] - p[1];
    if (Math.hypot(dx, dy) < 0.5) {                 // a jump (reset / respawn) does not spin
      const fwd = dx * Math.cos(yaw) + dy * Math.sin(yaw);
      let dyaw = yaw - p[2];
      dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw));
      for (const w of g.userData.wheels) w.rotation.y += (fwd - dyaw * w.userData.y) / w.userData.r;
    }
  }
  g.userData.last = [v[0], v[1], yaw];
  place(g, v, v.slice(3));
}

function finish(root, flat) {                    // scans: front faces only (no ceiling from above)
  root.traverse(m => {
    if (!m.isMesh) return;
    for (const mat of [].concat(m.material)) {
      if (mat.map) { mat.map.colorSpace = THREE.SRGBColorSpace; mat.map.anisotropy = 8; }
      mat.side = THREE.FrontSide;
      // no environment map here: metallic surfaces would only reflect black, so keep them diffuse
      if (mat.isMeshStandardMaterial) { mat.metalness = Math.min(mat.metalness, 0.1); mat.metalnessMap = null;
                                        mat.roughness = Math.max(mat.roughness, 0.6); mat.needsUpdate = true; }
      // glass (transmission) needs an extra scene pass that our post filter breaks: it comes out black. Plain see-through instead
      if (mat.transmission > 0) { mat.transmission = 0; mat.transparent = true; mat.opacity = 0.3; mat.depthWrite = false; }
    }
    if (flat) {
      const mats = [].concat(m.material).map(mt => new THREE.MeshBasicMaterial({map: mt.map || null,
                                  color: mt.map ? 0xffffff : mt.color, side: THREE.FrontSide}));
      m.material = Array.isArray(m.material) ? mats : mats[0];
    }
  });
  return root;
}

async function fileMesh(s, flat) {               // a scanned room: OBJ (+ MTL with its texture) or glTF
  const dir = s.url.slice(0, s.url.lastIndexOf("/") + 1), name = s.url.slice(dir.length);
  let g;
  if (/\.(glb|gltf)$/i.test(name)) {
    g = (await new GLTFLoader().loadAsync(s.url)).scene;
  } else {
    const obj = new OBJLoader();
    try {
      const mtl = await new MTLLoader().setPath(dir).loadAsync(name.replace(/\.obj$/i, ".mtl"));
      mtl.preload();
      obj.setMaterials(mtl);
    } catch (e) { /* no MTL: plain colour */ }
    g = await obj.setPath(dir).loadAsync(name);
  }
  finish(g, flat);
  g.scale.set(s.scale[0], s.scale[1], s.scale[2]);
  return g;
}

// -> {scene, movers: {bodyId: Group}, data}. Waits for every mesh and texture.
// a soft dark ellipse on the floor under a robot (not a computed shadow, just contact darkening)
// drawn by a tiny shader (a soft rounded square in the fragment), no texture to upload or lose
function shadowMat(opacity) {   // opacity is baked into the shader text (a uniform here did not reach the GPU)
  return new THREE.ShaderMaterial({
    transparent: true, depthTest: true, depthWrite: false,
    vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: "varying vec2 vUv; void main(){ vec2 q = abs(vUv - 0.5) * 2.0;" +
      " float d = clamp(length(max(q - 0.55, 0.0)) / 0.45, 0.0, 1.0);" +   // 0 in the square core, 1 at the patch edge
      " gl_FragColor = vec4(0.0, 0.0, 0.0, " + opacity.toFixed(3) + " * (1.0 - d) * (1.0 - d)); }",
  });
}
function blobShadow(wheels) {
  const xs = wheels.map(w => Math.abs(w.position.x)), ys = wheels.map(w => Math.abs(w.userData.y));
  const R = wheels[0].userData.r, lx = 2 * (Math.max(...xs) + R) * 1.9, ly = 2 * Math.max(...ys) * 2.3;
  const patch = (w, h, x, y, opacity) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), shadowMat(opacity));
    m.position.set(x, y, -R + 0.0015);  // just 1.5 mm over the floor: higher, it cut through the tyres
    m.renderOrder = 1;
    return m;
  };
  const grp = new THREE.Group();
  grp.add(patch(lx, ly, 0, 0, 0.85));                          // soft patch under the whole body
  for (const w of wheels)                                      // a darker contact patch under each tyre
    grp.add(patch(3.0 * R, 2.2 * R, w.position.x, w.userData.y, 0.9));
  grp.children[0].renderOrder = 1;
  return grp;
}

export async function loadScene(url) {
  const d = await (await fetch(url)).json();
  const sc = new THREE.Scene();
  sc.background = new THREE.Color(0xb8c4cc);
  if (!d.flat) {
    sc.add(new THREE.AmbientLight(0xffffff, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(0.4, 0.3, 1.0);
    sc.add(sun);
  }
  const movers = {}, jobs = [];
  for (const b of d.bodies) {
    const grp = new THREE.Group();
    place(grp, b.pos, b.orn);
    for (const s of b.shapes) {
      if (s.g === "file") {
        jobs.push(fileMesh(s, d.flat).then(m => { place(m, s.pos, s.orn); grp.add(m); })
                  .catch(e => console.warn("3D: cannot load", s.url, e)));
        continue;
      }
      let parent = grp, pos = s.pos;
      if (s.wheel) {                                  // wheel parts go in a group that spins about the axle (y)
        const key = s.wheel.join(",");
        const wg = grp.userData[key] || (grp.userData[key] = new THREE.Group());
        if (!wg.parent) {
          wg.position.set(s.wheel[0], s.wheel[1], 0);
          wg.userData = {y: s.wheel[1], r: s.wheel[2]};
          grp.add(wg);
          (grp.userData.wheels = grp.userData.wheels || []).push(wg);
        }
        parent = wg; pos = [s.pos[0] - s.wheel[0], s.pos[1] - s.wheel[1], s.pos[2]];
      }
      jobs.push(material(s, d.flat).then(mat => {
        const m = new THREE.Mesh(geometry(s), mat);
        place(m, pos, s.orn);
        parent.add(m);
      }));
    }
    if (grp.userData.wheels) {
      grp.add(blobShadow(grp.userData.wheels));
    }   // a robot: soft dark patch under it
    sc.add(grp);
    if ((d.dynamic || []).includes(b.id)) movers[b.id] = grp;
  }
  await Promise.all(jobs);
  for (const g of sc.children)              // robots draw after their floor shadow (see blobShadow)
    if (g.userData.wheels) g.traverse(o => { if (o.isMesh && o.renderOrder !== 1) o.renderOrder = 2; });
  return {scene: sc, movers, data: d};
}

// soft lighting (chosen look, "light_3"): matte PBR materials, a warm key light that casts soft VSM
// shadows and follows the viewer (aimKey), weaker ambient + sun. The renderer needs
// shadowMap.enabled = true and shadowMap.type = THREE.VSMShadowMap. Returns the key light (null: flat scene).
export function softLight(sc) {
  const amb = sc.children.find(o => o.isAmbientLight), sun = sc.children.find(o => o.isDirectionalLight);
  if (!amb) return null;
  sc.traverse(o => { if (o.isMesh && o.material && o.material.isMeshLambertMaterial) {
    const m = o.material; o.material = new THREE.MeshStandardMaterial({color: m.color, map: m.map, transparent: m.transparent,
      opacity: m.opacity, roughness: 0.85, metalness: 0.0, side: m.side}); } });
  amb.intensity = 1.0; if (sun) sun.intensity = 0.3;
  const key = new THREE.DirectionalLight(0xfff4e6, 1.8);
  key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 6; key.shadow.blurSamples = 16;
  const c = key.shadow.camera; c.left = -8; c.right = 8; c.top = 8; c.bottom = -8; c.near = 0.5; c.far = 15;
  key.shadow.bias = -0.0005;
  sc.add(key, key.target);
  // hanging lamps, fans and wall shelves would drop dark blobs on the floor (the model took one for a sofa): they don't cast
  sc.updateMatrixWorld(true);
  const box = new THREE.Box3();
  sc.traverse(o => { if (o.isMesh && !(o.material && o.material.isShaderMaterial)) {
    o.receiveShadow = true; o.castShadow = box.setFromObject(o).min.z < 0.4; } });   // only things standing on the floor
  return key;
}
export function aimKey(key, x, y) {
  if (key) { key.position.set(x + 1.2, y + 0.8, 5); key.target.position.set(x, y, 0); }
}
