// A living portrait: the companion's own picture (busts/<slug>.webp: head, shoulders and chest, background removed)
// moving like the person, from its face's landmarks (busts/<slug>.json). The head turns and nods in depth on the neck,
// the eyes follow and blink, the mouth opens as they speak and smiles, the brows lift, and the chest breathes.
// Same interface as character.js: { group, update(state), head }, plus top (the top of the hair) and textures.
//
// The meshes are built in a worker (portrait-worker.js, running portrait-build.js); here they become three.js meshes,
// moved by morph targets and by two joints, the torso and the head, that the vertex shader blends per point.
import * as THREE from "three";
import { buildPortrait } from "./portrait-build.js";

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const follow = (cur, tgt, rate, dt) => cur + (tgt - cur) * (1 - Math.exp(-rate * dt));
const smooth = (e0, e1, x) => { const u = clamp((x - e0) / (e1 - e0)); return u * u * (3 - 2 * u); };

/* ------------------------------------------------------------------ loading and building */
// Portraits load and build one at a time, the one being shown first; one no longer wanted (let go of, or pushed out of
// the cache) is skipped. Builds run in a worker; only where there's no worker do they run on the page.
let worker = null, workerBroken = typeof Worker === "undefined" || typeof OffscreenCanvas === "undefined" || typeof createImageBitmap === "undefined";
let nextId = 0;
const waiting = {};
function inWorker(data, bitmap) {
  if (!worker) {
    worker = new Worker(new URL("./portrait-worker.js", import.meta.url), { type: "module" });
    worker.onmessage = (e) => { const w = waiting[e.data.id]; delete waiting[e.data.id]; if (w) (e.data.error ? w.no(Object.assign(new Error(e.data.error), { build: true })) : w.ok(e.data.out)); };
    worker.onerror = () => { workerBroken = true; worker = null; for (const k in waiting) { waiting[k].no(new Error("worker")); delete waiting[k]; } };
  }
  const id = ++nextId;
  return new Promise((ok, no) => { waiting[id] = { ok, no }; worker.postMessage({ id, data, bitmap }, [bitmap]); });
}
function onPage(data, img) {
  const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0);
  return buildPortrait(data, g.getImageData(0, 0, c.width, c.height).data);
}
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
async function fetchTries(url, as) {   // a couple of retries, for a blip in the connection or a server restarting
  for (let i = 0; ; i++) {
    try { const r = await fetch(url); if (r.ok) return as === "json" ? await r.json() : await r.blob(); if (r.status === 404) return null; } catch { /* again */ }
    if (i >= 2) return null;
    await pause(700 * (i + 1));
  }
}
async function fetchAndBuild(base, slug) {
  const [data, blob] = await Promise.all([fetchTries(`${base}/${slug}.json`, "json"), fetchTries(`${base}/${slug}.webp`, "blob")]);
  if (!data || !blob) return null;
  const img = new Image(), url = URL.createObjectURL(blob);
  img.src = url;
  try { await img.decode(); } finally { URL.revokeObjectURL(url); }
  if (!workerBroken) {
    try { return { built: await inWorker(data, await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" })), img }; }
    catch (err) { if (err.build) { console.error(`portrait ${slug}:`, err.message); return null; } }   // its data can't be built: say so, don't retry here
  }
  return { built: onPage(data, img), img };
}

const cache = {}, order = [], queue = [];
let busy = false;
function pump() {
  if (busy || !queue.length) return;
  const job = queue.shift();
  if (cache[job.slug] !== job.entry) { job.done(null); pump(); return; }   // not wanted any more
  busy = true;
  job.entry.started = true;
  fetchAndBuild(job.base, job.slug).catch((err) => { console.error(`portrait ${job.slug}:`, err); return null; })
    .then(job.done).finally(() => { busy = false; pump(); });
}
// A companion's portrait, built; resolves to null if there isn't one (and then tries again the next time it's asked
// for). urgent: it's being shown now, so it goes to the front. Only the last few are kept.
export function loadPortrait(base, slug, urgent = false) {
  const i = order.indexOf(slug); if (i >= 0) order.splice(i, 1); order.push(slug);
  while (order.length > 6) delete cache[order.shift()];
  let entry = cache[slug];
  if (!entry) {
    entry = cache[slug] = {};
    entry.promise = new Promise((done) => { entry.job = { base, slug, entry, done }; (urgent ? queue.unshift : queue.push).call(queue, entry.job); })
      .then((r) => { if (!r && cache[slug] === entry) delete cache[slug]; return r; });
    pump();
  } else if (urgent && !entry.started) {
    const at = queue.indexOf(entry.job); if (at > 0) { queue.splice(at, 1); queue.unshift(entry.job); }
  }
  return entry.promise;
}
// Forgets a portrait, so a visitor flipping through many companions doesn't keep them all.
export function forgetPortrait(slug) { delete cache[slug]; const i = order.indexOf(slug); if (i >= 0) order.splice(i, 1); }

/* ------------------------------------------------------------------ the meshes */
export function makePortrait({ built, img }) {
  const uHead = new THREE.Matrix4(), uTorso = new THREE.Matrix4();
  const joints = (m) => {
    m.onBeforeCompile = (sh) => {
      sh.uniforms.uHead = { value: uHead }; sh.uniforms.uTorso = { value: uTorso };
      // the joints move each point; the light falls on the surface as it now faces, against how it faced in the photo
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nattribute float wHead;\nattribute vec3 nrm;\nuniform mat4 uHead;\nuniform mat4 uTorso;\nvarying float vShade;")
        .replace("#include <morphtarget_vertex>", `#include <morphtarget_vertex>
          { vec3 ph = (uHead * vec4(transformed, 1.0)).xyz; vec3 pt = (uTorso * vec4(transformed, 1.0)).xyz; transformed = mix(pt, ph, wHead);
            vec3 nn = normalize(mat3(modelMatrix) * mix(mat3(uTorso) * nrm, mat3(uHead) * nrm, wHead));
            vec3 L = normalize(vec3(-0.35, 0.45, 1.0));
            vShade = 1.0 + 0.5 * (dot(nn, L) - dot(nrm, L)) + 0.12 * (nn.z - nrm.z); }`);
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying float vShade;")
        .replace("#include <map_fragment>", "#include <map_fragment>\ndiffuseColor.rgb *= clamp(vShade, 0.7, 1.1);");
    };
    m.customProgramCacheKey = () => "portrait-joints";
    return m;
  };
  const sphere = new THREE.Sphere(new THREE.Vector3(0, 1, 0), built.radius * 1.5);
  const meshOf = (p, opts, order) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p.position, 3));
    if (p.uv) g.setAttribute("uv", new THREE.BufferAttribute(p.uv, 2));
    if (p.color) g.setAttribute("color", new THREE.BufferAttribute(p.color, p.colorSize));
    g.setAttribute("wHead", new THREE.BufferAttribute(p.wHead, 1));
    g.setAttribute("nrm", new THREE.BufferAttribute(p.normal, 3));
    g.setIndex(new THREE.BufferAttribute(p.index, 1));
    g.morphAttributes.position = p.morphs.map(([, a]) => new THREE.BufferAttribute(a, 3));
    g.morphTargetsRelative = true;
    g.boundingSphere = sphere;   // known already: saves walking every morph each time it's first drawn
    const mesh = new THREE.Mesh(g, joints(new THREE.MeshBasicMaterial({ transparent: true, toneMapped: false, side: THREE.DoubleSide, forceSinglePass: true, ...opts })));
    mesh.frustumCulled = false; mesh.renderOrder = order; mesh.names = p.morphs.map(([k]) => k);
    return mesh;
  };
  const tex = new THREE.Texture(img); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8; tex.needsUpdate = true;
  const atlas = new THREE.DataTexture(built.atlas.data, built.atlas.width, built.atlas.height);
  atlas.colorSpace = THREE.SRGBColorSpace; atlas.minFilter = atlas.magFilter = THREE.LinearFilter; atlas.needsUpdate = true;

  const body = meshOf(built.body, { map: tex, alphaTest: 0.02 }, 1);
  const mouth = meshOf(built.mouth, { vertexColors: true, transparent: false }, 2);   // behind the face: only the opening shows it
  const front = { polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4 };   // just in front of the face, still hidden behind the nose
  // The eye layers and the stencil: the upper lids go first and mark where they are (2); the whites draw only where no
  // lid is and mark the eye opening (1); the irises only inside the opening and never over a lid. So a lowering lid
  // always covers the eye, whatever the depths.
  const lids = meshOf(built.lids, { map: tex, ...front, stencilWrite: true, stencilRef: 2, stencilWriteMask: 2, stencilFunc: THREE.AlwaysStencilFunc, stencilZPass: THREE.ReplaceStencilOp }, 2.5);
  const whites = meshOf(built.whites, { map: atlas, ...front, stencilWrite: true, stencilRef: 1, stencilWriteMask: 1, stencilFuncMask: 2, stencilFunc: THREE.EqualStencilFunc, stencilZPass: THREE.ReplaceStencilOp }, 3);
  const irises = meshOf(built.irises, { map: tex, vertexColors: true, ...front, stencilWrite: true, stencilRef: 1, stencilWriteMask: 0, stencilFuncMask: 3, stencilFunc: THREE.EqualStencilFunc, stencilZPass: THREE.KeepStencilOp }, 4);
  // the closed lid the picture can't show, painted from the person's own lid skin: it comes in as the lid comes down
  const lidSkin = new THREE.Mesh(lids.geometry, joints(new THREE.MeshBasicMaterial({ transparent: true, toneMapped: false, side: THREE.DoubleSide, forceSinglePass: true, vertexColors: true, ...front })));
  lidSkin.frustumCulled = false; lidSkin.renderOrder = 6; lidSkin.names = lids.names;
  const overlays = [whites, irises, lids, lidSkin];
  const meshes = [body, mouth, ...overlays];

  const group = new THREE.Group(), inner = new THREE.Group();
  inner.add(...meshes); group.add(inner);
  const head = new THREE.Object3D(), top = new THREE.Object3D(); group.add(head, top);   // the face and the top of the hair, now

  /* ------------------------------------------------------------------ moving it */
  const pivotHead = new THREE.Vector3(...built.pivotHead), pivotTorso = new THREE.Vector3(...built.pivotTorso);
  const faceAt = new THREE.Vector3(...built.faceAt), topAt = new THREE.Vector3(...built.topAt);
  const m4 = new THREE.Matrix4(), e = new THREE.Euler(), q = new THREE.Quaternion(), one = new THREE.Vector3(1, 1, 1), v3 = new THREE.Vector3(), sc = new THREE.Vector3();
  const st0 = { jaw: 0, smile: 0, brow: 0, lx: 0, ly: 0, sacX: 0, sacY: 0, sacAt: 0, tilt: 0, nod: 0, bounce: 0, lean: 0, down: 0 };
  const vals = {};
  let last = -1, shownAt = -1;

  function update(st) {
    const t = st.t ?? performance.now() / 1000, dt = last < 0 ? 0.016 : clamp(t - last, 0, 0.1); last = t;
    if (shownAt < 0) shownAt = t;
    // fading in once its picture is ready, and in and out as companions change; the eye layers only show when it's
    // fully there (half see-through, they'd look more solid than the face under them)
    const fade = clamp(st.fade ?? 1) * clamp((t - shownAt) / 0.35);
    body.material.opacity = fade;
    for (const m of overlays) m.visible = fade > 0.995;
    mouth.visible = fade > 0.995 && st0.jaw > 0.02;

    // gestures in a person's terms, eased in and out: a hello is a tilt and a nod, a thumbs up a nod, a cheer a
    // little bounce, pointing at the courses a lean and a look down at them
    let tilt = 0, nod = 0, bounce = 0, lean = 0, down = 0, smileG = 0, browG = 0;
    for (const g of st.gestures || []) {
      if (g.name === "rest") continue;
      const u = t - g.at, env = smooth(0, 0.35, u) * (g.until === Infinity ? 1 : 1 - smooth(g.until - g.at - 0.4, g.until - g.at, u));
      if (g.name === "wave") { tilt += 0.1 * env; nod += 0.05 * Math.sin(u * 5.5) * env * Math.exp(-u * 0.8); smileG += env; browG += 0.6 * env; }
      if (g.name === "thumb") { nod += 0.08 * Math.sin(u * 7.2) * env; smileG += env; }
      if (g.name === "cheer") { bounce += 0.05 * Math.abs(Math.sin(u * 7)) * env; smileG += env; browG += env; tilt += 0.05 * Math.sin(u * 4) * env; }
      if (g.name === "point") { lean += 0.05 * env; down += env; nod += 0.09 * env; }
    }
    for (const [k, v] of [["tilt", tilt], ["nod", nod], ["bounce", bounce], ["lean", lean], ["down", down]]) st0[k] = follow(st0[k], v, 14, dt);
    // the mouth: while they speak it opens and closes in syllables, never quite the same twice
    const talking = (st.talk || 0) > 0;
    const syll = talking ? clamp(0.18 + 0.8 * Math.abs(Math.sin(t * 8.7 + Math.sin(t * 2.9) * 1.6)) * (0.6 + 0.4 * Math.sin(t * 1.9 + 1)), 0, 1) : 0;
    st0.jaw = follow(st0.jaw, syll, talking ? 22 : 12, dt);
    st0.smile = follow(st0.smile, clamp((st.mouth === "grin" ? 0.6 : 0.12) + 0.4 * smileG, 0, 1), 6, dt);
    st0.brow = follow(st0.brow, clamp(0.5 * (st.brow || 0) + 0.6 * browG + (talking ? 0.15 * Math.max(0, Math.sin(t * 2.3)) : 0), 0, 1), 7, dt);
    // the eyes: following, with the small jumps real eyes make
    if (t > st0.sacAt) { st0.sacAt = t + 0.6 + ((Math.sin(t * 91.7) + 1) / 2) * 1.6; st0.sacX = Math.sin(t * 37.1) * 0.1; st0.sacY = Math.sin(t * 53.3) * 0.07; }
    st0.lx = follow(st0.lx, clamp((st.eyeX || 0) + st0.sacX, -1, 1), 30, dt);
    st0.ly = follow(st0.ly, clamp((st.eyeY || 0) + st0.sacY - st0.down * 0.8, -1, 1), 30, dt);
    const blinkV = clamp((st.blink || 0) + Math.max(0, -st0.ly) * 0.25);
    lidSkin.material.opacity = smooth(0.3, 0.65, blinkV); lidSkin.visible = lidSkin.visible && blinkV > 0.3;
    Object.assign(vals, { blinkL: blinkV, blinkR: blinkV, lidFwd: smooth(0, 0.15, blinkV), jaw: st0.jaw, smile: st0.smile, lookX: st0.lx, lookY: st0.ly, brow: st0.brow });
    for (const m of meshes) m.names.forEach((k, i) => { m.morphTargetInfluences[i] = vals[k] || 0; });

    // the torso breathes and sways a little; the head turns on the neck towards what they look at
    const br = Math.sin(st.breathe ?? t * 2.2);
    e.set(0.03 * st0.lean, clamp((st.yaw || 0) * 0.12, -0.08, 0.08), (st.lean || 0) + 0.01 * Math.sin(t * 0.7) - st0.lean * 0.3, "YXZ"); q.setFromEuler(e);
    uTorso.compose(v3.set(0, st0.bounce + 0.006 * br, 0), q, sc.set(1 + 0.003 * br, 1 + 0.008 * br, 1));
    uTorso.multiply(m4.makeTranslation(-pivotTorso.x, -pivotTorso.y, -pivotTorso.z)).premultiply(m4.makeTranslation(pivotTorso.x, pivotTorso.y, pivotTorso.z));
    const yaw = clamp((st.yaw || 0) * 0.4, -0.24, 0.24);   // with the torso's share, about 18 degrees: a single photo stays convincing
    const pitch = clamp((st.pitch || 0) * 0.55 + st0.nod + (talking ? 0.025 * Math.sin(t * 4.1) : 0), -0.24, 0.28);
    e.set(pitch, yaw, (st.roll || 0) * 1.2 + st0.tilt, "YXZ"); q.setFromEuler(e);
    uHead.compose(v3.set(0, 0, 0), q, one);
    uHead.multiply(m4.makeTranslation(-pivotHead.x, -pivotHead.y, -pivotHead.z)).premultiply(m4.makeTranslation(pivotHead.x, pivotHead.y, pivotHead.z));
    uHead.premultiply(uTorso);
    head.position.copy(faceAt).applyMatrix4(uHead); top.position.copy(topAt).applyMatrix4(uHead);
  }
  head.position.copy(faceAt); top.position.copy(topAt);
  return { group, update, head, top, textures: [tex, atlas], kind: "portrait" };
}
