// The companion in the hero: a full-body 3D companion (../body/companion3d.js: a Microsoft Rocketbox body moved by
// motion capture, wearing the companion's exact photo head as a 2.5D face rig that turns, looks and blinks).
//
//   const c = createCompanion({ canvas, root, bubble, bubbleText });
//   c.load("amahle-ndlovu");              // poster first, then the 3D; resolves when the 3D is ready
//   await c.swapTo("amahle-ndlovu");      // first call: rises in; later calls: the swap transition
//   c.lookAt(pageX, pageY);               // follow a point (the pointer); { hold: ms } to insist on it
//   c.lookAtViewer();                     // back to the viewer; { hold: ms } to insist on it
//   await c.say("Hello!");                // types into the speech bubble; resolves when typed
//   await c.play("hello");                // a gesture (hello, thumb, cheer, nod, ...); resolves when over
//
// Everything is placed in the page design's coordinates (1280 x 720, y down). setView() says which rectangle of the
// design the canvas shows and where the canvas sits inside `root`. The camera (FRAMING) is fixed in design space, so
// the companion stands in the same place whatever rectangle the canvas shows (desktop and phone layouts, posters).
// During a big gesture (the cheer: both fists up above the head) the camera eases out a little and back (WIDEN).
//
// Rendering: one WebGLRenderer. Each companion on screen is drawn (photo head, depth-only avatar head, body; see
// companion3d.js) into its own render target, and the targets are composited onto the canvas, so a companion fades
// and moves as one picture during a swap. Until a companion's 3D is ready its poster (a still of the same 3D at the
// same framing, made by tools/make-posters.js) stands in; without WebGL the posters are all there is.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { loadCompanion3D } from "../body/companion3d.js";
import { FBX } from "../body/clips.js";

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const P = (t, a, b) => clamp((t - a) / (b - a));
const io = (x) => (x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const out = (x) => 1 - Math.pow(1 - x, 3);
const back = (x) => { const c1 = 1.6, c3 = c1 + 1; return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); };
const lerp = (a, b, x) => a + (b - a) * x;
const rand = (a, b) => a + Math.random() * (b - a);
const esc = (x) => x.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

const IDLE_AFTER = 4;              // s without input before the companion looks back at the viewer
const PLAY_WAIT = 2.5;             // s a gesture asked for while the poster shows waits for the 3D, then lapses
const PR_MAX = 3, PX_MAX = 2.6e6;  // device pixels per design px, and per canvas, at most (crisp, but bounded)

// The Rocketbox textures referenced inside the FBX files are never used (companion3d gives the body its own); answer
// them with an empty texture instead of letting FBXLoader warn about a missing TGA loader for each one.
FBX.manager.addHandler(/\.tga$/i, { path: "", setPath(p) { this.path = p; return this; }, load() { return new THREE.Texture(); } });

// Where the companion stands in the 1280 x 720 design. Every companion is lifted or lowered so that their eyes are at
// eyeH cm (fitToFrame), so they all stand with their eyes at design (cx, eyeY) whatever their height, at ppc design
// px per cm. The camera looks at the upper chest (aimDrop cm below the eyes) from the front, a little from above (up),
// from dist cm; the field of view follows. Round 2 (PROGRESS.md): a bust like the concept, the face (chin to crown)
// about 120 px with the eyes at y 190, the body fading into the white page from y 372 to 434 (35-45 cm below the
// eyes); the wave beside the head, the thumbs-up beside the shoulder and the cheer's fists just above the head all
// read in that head-and-shoulders view.
export const FRAMING = { cx: 640, eyeY: 190, eyeH: 160, ppc: 5.3, aimDrop: 20, dist: 440, up: 8, exposure: 1 };
// The camera eases out for the gestures that raise the hands above the head (room: cm from the eyes to the top of the
// raised fists, expected until it has been measured on that companion), only as far as the hands need to stay under
// the ceiling the page gives (setView's ceiling), and back when the arms come down. At widen w the companion shows
// (1 - zoom w) times smaller and drop w design px lower. knuckle (fist): cm from the knuckles (the wrist) to the top
// of a raised fist.
export const WIDEN = { zoom: 0.2, drop: 40, room: { cheer: 24 }, fist: 9, knuckle: 2.5, margin: 4, rise: 0.42, fall: 0.8, gestures: {} };
// The companion swap (a realistic version of the concept's spin; the photo head turns only ~0.4 rad): the outgoing
// companion turns away (root yaw up to outYaw) while shrinking and fading over out s; the stage is empty for gap s;
// the newcomer turns in from -inYaw with a back-eased scale from inScale over inDur s (firstDur for the first entrance).
export const SWAP = { out: 0.45, outYaw: 0.35, outScale: 0.8, gap: 0.1, inDur: 0.8, firstDur: 1.0, inYaw: 0.35, inScale: 0.74 };
// tools only (framing comparisons): ?framing={"ppc":3.8,...} and ?widen={"zoom":.1,...} override the above
try {
  const q = new URLSearchParams(location.search);
  if (q.get("framing")) Object.assign(FRAMING, JSON.parse(q.get("framing")));
  if (q.get("widen")) Object.assign(WIDEN, JSON.parse(q.get("widen")));
  if (q.get("swap")) Object.assign(SWAP, JSON.parse(q.get("swap")));
} catch {}

// a perspective camera that shows design rectangle R of the design-space view described by F, widened by w (0..1)
export function setCamera(cam, R, F = FRAMING, w = 0) {
  const ppc = F.ppc * (1 - WIDEN.zoom * w), eyeY = F.eyeY + WIDEN.drop * w;
  const aimY = F.eyeH - F.aimDrop, ay = eyeY + F.aimDrop * ppc;       // the aim point (world y) and where it shows
  const hx = Math.max(F.cx - R.x, R.x + R.w - F.cx, 1), hy = Math.max(ay - R.y, R.y + R.h - ay, 1);
  cam.fov = (2 * Math.atan(hy / (ppc * F.dist)) * 180) / Math.PI;
  cam.near = 10; cam.far = 5000;
  cam.setViewOffset(2 * hx, 2 * hy, R.x - (F.cx - hx), R.y - (ay - hy), R.w, R.h);    // also sets the aspect
  cam.position.set(0, aimY + F.up, F.dist); cam.lookAt(0, aimY, 0);
  cam.updateMatrixWorld();
  return cam;
}
// lift or lower a loaded companion so their eyes (in the pose they load in: the neutral standing pose) are at eyeH
export function fitToFrame(C, F = FRAMING) {
  C.root.position.y = 0; C.root.updateMatrixWorld(true);
  const a = new THREE.Vector3(), b = new THREE.Vector3();
  C.bones.eyeL.getWorldPosition(a); C.bones.eyeR.getWorldPosition(b);
  C.eyeHeight = (a.y + b.y) / 2;
  C.root.position.y = F.eyeH - C.eyeHeight; C.root.updateMatrixWorld(true);
  return C;
}

// A render target that receives exactly what the canvas would: three r170 applies tone mapping and the sRGB output
// transform only when drawing to the canvas or to an XR target, so the target is flagged as one (with a plain RGBA8
// texture, so nothing converts it again). The photo head is drawn untouched (toneMapped: false) and the body tone
// mapped, as on the dev stage, and the result composites premultiplied.
export function makeTarget(samples = 4) {
  const rt = new THREE.WebGLRenderTarget(2, 2, { depthBuffer: true, stencilBuffer: true, samples });
  rt.texture.colorSpace = THREE.SRGBColorSpace;
  rt.texture.internalFormat = "RGBA8";
  rt.isXRRenderTarget = true;
  return rt;
}
export function makeRenderer(canvas, { preserve = false } = {}) {
  // ask for the context ourselves, so a browser without WebGL 2 simply gets the posters (and no console error)
  const attrs = { antialias: false, alpha: true, depth: false, stencil: false, premultipliedAlpha: true, preserveDrawingBuffer: preserve,
    powerPreference: "high-performance" };
  const gl = canvas.getContext("webgl2", attrs);
  if (!gl) throw new Error("no WebGL 2 context");
  const r = new THREE.WebGLRenderer({ canvas, context: gl, ...attrs });
  r.autoClear = false;
  r.outputColorSpace = THREE.SRGBColorSpace;
  r.toneMapping = THREE.ACESFilmicToneMapping;
  r.toneMappingExposure = FRAMING.exposure;
  return r;
}
export function makeEnvironment(renderer) {
  const pm = new THREE.PMREMGenerator(renderer);
  const env = pm.fromScene(new RoomEnvironment(), 0.04).texture;     // the light environment of the dev stage
  pm.dispose();
  return env;
}
const COMP_VS = /* glsl */`varying vec2 vUv;
void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const COMP_FS = /* glsl */`uniform sampler2D map; uniform float opacity; varying vec2 vUv;
void main() { gl_FragColor = texture2D(map, vUv) * opacity; }`;
export function makeQuad() {
  const m = new THREE.ShaderMaterial({ uniforms: { map: { value: null }, opacity: { value: 1 } }, vertexShader: COMP_VS, fragmentShader: COMP_FS,
    transparent: true, premultipliedAlpha: true, depthTest: false, depthWrite: false });
  const q = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), m);
  q.frustumCulled = false;
  return q;
}

// The photo head's own geometry, measured once per companion: where the visible head (hair included) ends, in the
// rig's texture px, from the head-only texture's alpha. Used to keep the speech bubble off the face and the hair.
export function headBox(C) {
  const D = C.rig.data, img = C.rig.group.children[0]?.material?.map?.image;
  const v = D.v, box = { x0: v[234][0], x1: v[454][0], y0: v[10][1], y1: v[152][1] };
  try {
    const k = 4, w = Math.ceil(D.tw / k), h = Math.ceil(D.th / k);
    const cv = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
    const g = cv.getContext("2d", { willReadFrequently: true });
    g.drawImage(img, 0, 0, w, h);
    const a = g.getImageData(0, 0, w, h).data;
    let x0 = 1e9, x1 = -1, y0 = 1e9;
    const yMax = v[152][1] / k;                       // the head down to the chin (the neck below is not "head")
    for (let y = 0; y < Math.min(h, yMax); y++) for (let x = 0; x < w; x++) {
      if (a[(y * w + x) * 4 + 3] < 96) continue;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y;
    }
    if (x1 > x0) Object.assign(box, { x0: x0 * k, x1: (x1 + 1) * k, y0: y0 * k });
  } catch {}
  return box;
}

export function createCompanion({
  canvas, root, bubble, bubbleText, liveRegion = null,
  base = "companions/",            // posters: <base><slug>/poster.webp and poster.json
  base3d = "../body/",             // the 3D companions (companion3d.js's base: looks/, rb/, rig/)
  reducedMotion = false,           // boolean or () => boolean: smaller turns, swaps without movement, no camera moves
  placeBubble = null,              // (head, size, box) => [left, top] in root px (head: see headLocal())
  samples = 4,                     // MSAA samples of the render targets (below 2 device px per design px; 0 above)
  preserveDrawingBuffer = false,   // for screenshots in tests
  onTalk = null,                   // (on) => {}: the companion starts or stops talking (the bubble types)
} = {}) {
  const rm = () => (typeof reducedMotion === "function" ? reducedMotion() : reducedMotion);

  /* ------------------------------------------------------------------ renderer (one for the page) */
  let renderer = null, env = null;
  try {
    renderer = makeRenderer(canvas, { preserve: preserveDrawingBuffer });
    env = makeEnvironment(renderer);
  } catch (e) {
    console.info("WebGL 2 is not available; the companion is shown as a still.", e?.message || e);
    renderer = null;
  }
  let glLost = false;
  canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); glLost = true; if (cur) showPosterNow(cur); });
  const cam = new THREE.PerspectiveCamera(20, 1, 10, 5000);
  const ortho = new THREE.OrthographicCamera(0, 1, 0, -1, -5000, 5000);
  ortho.position.z = 1000;
  const compCam = new THREE.OrthographicCamera(0, 1, 0, -1, -10, 10);
  const compScene = new THREE.Scene();
  const quads = [makeQuad(), makeQuad()];
  const targets = [];               // a pool, one per layer drawn (two during a swap)

  /* ------------------------------------------------------------------ view: design rect -> canvas */
  const view = { rect: { x: 0, y: 0, w: 1280, h: 720 }, css: { left: 0, top: 0, width: 1280, height: 720 }, pr: 1, ceiling: null };
  let camW = -1;                    // the widen the camera was last set for
  function setView({ rect, css, pr = 1, ceiling = null }) {
    Object.assign(view.rect, rect); Object.assign(view.css, css);
    // device px per design px: as many as the screen has, up to PR_MAX and PX_MAX device px for the whole canvas
    pr = Math.min(PR_MAX, pr * (css.width / rect.w));
    const px = rect.w * rect.h * pr * pr;
    if (px > PX_MAX) pr *= Math.sqrt(PX_MAX / px);
    view.pr = pr / (css.width / rect.w);           // the renderer's pixel ratio is per CSS px of the canvas
    view.ceiling = ceiling;
    canvas.style.left = `${css.left}px`; canvas.style.top = `${css.top}px`;
    canvas.style.width = `${css.width}px`; canvas.style.height = `${css.height}px`;
    const R = view.rect;
    setCamera(cam, R, FRAMING, S.widen.x); camW = S.widen.x;
    ortho.left = 0; ortho.right = R.w; ortho.top = 0; ortho.bottom = -R.h; ortho.updateProjectionMatrix();
    compCam.left = R.x; compCam.right = R.x + R.w; compCam.top = -R.y; compCam.bottom = -(R.y + R.h); compCam.updateProjectionMatrix();
    if (renderer) renderer.setPixelRatio(view.pr), renderer.setSize(Math.round(css.width), Math.round(css.height), false);
    rectCache = null;
    layoutPosters();
  }
  let rectCache = null, rectFrame = -1, frameNo = 0;
  function canvasRect() {
    if (!rectCache || rectFrame !== frameNo) { rectCache = canvas.getBoundingClientRect(); rectFrame = frameNo; }
    return rectCache;
  }
  // page (document) coordinates -> design coordinates
  function pageToDesign(px, py) {
    const r = canvasRect(), R = view.rect;
    return [R.x + (px - window.scrollX - r.left) * R.w / (r.width || 1), R.y + (py - window.scrollY - r.top) * R.h / (r.height || 1)];
  }
  // design coordinates -> px inside root (where the bubble and the posters live)
  function designToLocal(x, y) {
    const R = view.rect, C = view.css;
    return [C.left + (x - R.x) * C.width / R.w, C.top + (y - R.y) * C.height / R.h];
  }
  const localScale = () => view.css.width / view.rect.w;

  /* ------------------------------------------------------------------ companions: posters and 3D */
  const comps = new Map();
  let cur = null;                  // the companion on stage (or arriving)
  const loadQ = [];                // 3D loads run one at a time (each parses a body and its takes)
  let loading = null;

  function get(slug) {
    let comp = comps.get(slug);
    if (comp) return comp;
    comp = { slug, C: null, vis: null, live: false, failed: false, img: null, meta: null, posterOn: false };
    comp.liveP = new Promise((r) => { comp.setLive = r; });
    comp.posterReady = loadPoster(comp);
    comp.ready = renderer ? new Promise((resolve, reject) => { comp.res3d = resolve; comp.rej3d = reject; }) : Promise.reject(new Error("no WebGL"));
    comp.ready.catch(() => {});
    comps.set(slug, comp);
    return comp;
  }
  async function loadPoster(comp) {
    const img = posterImg(comp);
    const dir = new URL(`${base}${comp.slug}/`, document.baseURI);
    try {
      const r = await fetch(new URL("poster.json", dir));
      if (r.ok) comp.meta = await r.json();
    } catch {}
    if (!comp.meta) {
      comp.meta = { rect: { x: 500, y: 90, w: 280, h: 380 }, eyes: [FRAMING.cx, FRAMING.eyeY], faceH: 17 * FRAMING.ppc, framing: FRAMING, missing: true };
      img.removeAttribute("src");
      comp.posterFailed = true;
      return comp;
    }
    img.src = new URL(comp.meta.src || "poster.webp", dir).href;
    layoutPosters();
    try { await img.decode(); } catch { comp.posterFailed = true; }
    return comp;
  }
  function load(slug) {
    const comp = get(slug);
    if (renderer && !comp.C && !comp.failed && !loadQ.includes(comp) && loading !== comp) { loadQ.push(comp); pumpLoads(); }
    return comp.ready;
  }
  // The body's textures load on their own (TextureLoader); wait for them, and fetch one again if it failed to load or
  // decode (a half-written or dropped file would otherwise leave the body untextured, black), before going on stage.
  async function settleTextures(C) {
    const texs = new Set();
    C.scene.traverse((o) => { for (const mt of [].concat(o.material || [])) for (const k of ["map", "normalMap"]) if (mt[k]?.image instanceof HTMLImageElement) texs.add(mt[k]); });
    const loaded = (img) => img.complete ? Promise.resolve() : new Promise((res) => {
      const done = () => { clearTimeout(tm); img.removeEventListener("load", done); img.removeEventListener("error", done); res(); };
      const tm = setTimeout(done, 15000);
      img.addEventListener("load", done); img.addEventListener("error", done);
    });
    await Promise.all([...texs].map(async (t) => {
      const img = t.image;
      for (let attempt = 0; attempt < 3; attempt++) {
        await loaded(img);
        let ok = img.naturalWidth > 0;
        if (ok) { try { await img.decode(); } catch { ok = false; } }
        if (ok) { t.needsUpdate = true; return; }
        const u = new URL(img.src, document.baseURI); u.searchParams.set("retry", String(Date.now()));
        img.src = u.href;
      }
      console.warn(`companion ${C.slug || ""}: a body texture did not load (${img.src})`);
    }));
  }
  async function pumpLoads() {
    if (loading) return;
    while (loadQ.length) {
      const comp = (loading = loadQ.shift());
      try {
        const C = fitToFrame(await loadCompanion3D(comp.slug, { base: base3d, environment: env }));
        await settleTextures(C);
        C.headBox = headBox(C);
        C.joints = ["L_Hand", "R_Hand", "L_Forearm", "R_Forearm", "L_Finger2", "R_Finger2"].map((n) => C.obj.getObjectByName(`Bip01_${n}`)).filter(Boolean);
        C.shoulders = ["L_UpperArm", "R_UpperArm"].map((n) => C.obj.getObjectByName(`Bip01_${n}`)).filter(Boolean);
        // compile the shaders and upload the textures now, while the poster stands in, not on the first frame on stage
        const m = cam.layers.mask; cam.layers.enableAll();
        try {
          renderer.compile(C.scene, cam); renderer.compile(C.rscene, ortho);
          C.scene.traverse((o) => { for (const mt of [].concat(o.material || [])) for (const k of ["map", "normalMap"]) if (mt[k]?.isTexture) renderer.initTexture(mt[k]); });
          C.rscene.traverse((o) => { if (o.material?.map?.isTexture) renderer.initTexture(o.material.map); });
        } catch {}
        cam.layers.mask = m;
        comp.C = C;
        comp.res3d(comp);
      } catch (e) {
        comp.failed = true;
        console.warn(`companion ${comp.slug}: the 3D did not load; the poster stays.`, e?.message || e);
        comp.rej3d(e);
      }
    }
    loading = null;
  }

  /* ------------------------------------------------------------------ posters (<img>, over the canvas) */
  function posterImg(comp) {
    const img = document.createElement("img");
    img.alt = ""; img.decoding = "async"; img.draggable = false; img.setAttribute("aria-hidden", "true"); img.className = "poster";
    img.style.cssText = "position:absolute;left:0;top:0;z-index:5;pointer-events:none;visibility:hidden;opacity:0;max-width:none;";
    canvas.after(img);
    comp.img = img;
    return img;
  }
  // a poster made at another framing (its own cx, eyeY, ppc) is moved and scaled onto the current one
  function posterMap(m) {
    const f = m.framing || FRAMING, s = FRAMING.ppc / (f.ppc || FRAMING.ppc);
    return { s, x: (x) => FRAMING.cx + (x - (f.cx ?? FRAMING.cx)) * s, y: (y) => FRAMING.eyeY + (y - (f.eyeY ?? FRAMING.eyeY)) * s };
  }
  function layoutPosters() {
    const k = localScale();
    for (const comp of comps.values()) {
      const m = comp.meta; if (!m || !comp.img) continue;
      const M = posterMap(m), [l, t] = designToLocal(M.x(m.rect.x), M.y(m.rect.y));
      Object.assign(comp.img.style, { left: `${l}px`, top: `${t}px`, width: `${m.rect.w * M.s * k}px`, height: `${m.rect.h * M.s * k}px`,
        transformOrigin: `${((m.eyes[0] - m.rect.x) / m.rect.w) * 100}% ${((m.eyes[1] - m.rect.y) / m.rect.h) * 100}%` });
    }
  }
  function posterAnim(comp, frames, ms, easing = "cubic-bezier(.33,1,.68,1)", delay = 0) {
    comp.anim?.cancel();
    comp.img.style.visibility = "visible";
    comp.anim = comp.img.animate(frames, { duration: ms, easing, delay, fill: "both" });
    return comp.anim.finished.catch(() => {});
  }
  // a poster can't turn: it comes in with the same back-eased scale and goes with the same shrink and fade
  function posterIn(comp, kind, delayMs = 0, ms = 800) {
    if (comp.posterFailed) return Promise.resolve();
    comp.posterOn = true;
    const s = localScale(), soft = rm();
    const frames = soft ? [{ opacity: 0 }, { opacity: 1 }]
      : [{ opacity: 0, transform: `translateY(${26 * s}px) scale(${SWAP.inScale})`, easing: "cubic-bezier(.34,1.45,.64,1)" },
        { opacity: 1, transform: "none" }];
    return posterAnim(comp, frames, ms, "linear", delayMs);
  }
  function posterOut(comp, ms = 450) {
    if (!comp.posterOn) return;
    comp.posterOn = false;
    const s = localScale();
    posterAnim(comp, [{ opacity: 1, transform: "none" }, { opacity: 0, transform: rm() ? "none" : `translateY(${12 * s}px) scale(${SWAP.outScale})` }], ms, "ease-in-out")
      .then(() => { if (!comp.posterOn) comp.img.style.visibility = "hidden"; });
  }
  function posterFade(comp, ms = 250) {          // the live 3D has taken over under the poster
    if (!comp.posterOn) return;
    comp.posterOn = false;
    posterAnim(comp, [{ opacity: 1 }, { opacity: 0 }], ms, "linear").then(() => { if (!comp.posterOn) comp.img.style.visibility = "hidden"; });
  }
  function showPosterNow(comp) {
    if (comp.posterFailed) return;
    comp.posterOn = true; comp.anim?.cancel(); Object.assign(comp.img.style, { visibility: "visible", opacity: "1", transform: "none" });
  }

  /* ------------------------------------------------------------------ live state */
  let clock = performance.now() / 1000, lastT = clock;
  const S = {
    pointer: null, pointerT: -1e9,            // page point being followed, and when it last moved
    hold: null,                               // { x, y } | { viewer } with .until: insisted-on look target
    glance: null, nextGlance: 0, idleSince: null,
    bubble: null, bubblePos: null,
    waiters: [],
    onScreen: true,
    look: null,                               // the last look target (design px) or null (the viewer)
    widen: { x: 0, v: 0, want: 0, hold: 0, gesture: null },   // the camera's ease-out for big gestures (0..1)
    talking: false, talkW: 0,                 // talkW: the fallback talking layer's weight (0..1), eased
  };
  function sleepT(sec) { return new Promise((resolve) => S.waiters.push({ t: clock + sec, resolve })); }
  const gesturing = (comp) => !!(comp && comp.C && comp.C.motion.gestures.length);
  const playingName = () => {
    const m = cur?.C?.motion;
    return m && m.current !== "idle" ? m.current : (S.asked || null);
  };

  /* ------------------------------------------------------------------ the head: where it is on the page */
  // a companion's head as drawn, in design px: eyes, face height (forehead to chin), mouth, the head's box (hair
  // included) and the arm joints (hands, elbows); live, or as its poster shows it
  const _v = new THREE.Vector3();
  function headOf(comp) {
    if (!comp) return null;
    if (comp.live && comp.C && comp.vis) {
      const C = comp.C, p = C.pose, R = view.rect, g = C.rig.group, s = p.S;
      const pos = g.children[0].geometry.attributes.position.array;
      const pt = (i) => [R.x + g.position.x + s * pos[3 * i], R.y - (g.position.y + s * pos[3 * i + 1])];
      const m1 = pt(13), m2 = pt(14), hb = C.headBox;
      const tx = (x) => R.x + g.position.x + s * x, ty = (y) => R.y - g.position.y + s * y;
      const proj = (b) => { b.getWorldPosition(_v); _v.project(cam); return [R.x + (_v.x + 1) / 2 * R.w, R.y + (1 - _v.y) / 2 * R.h]; };
      const arms = C.joints.map(proj), shoulders = (C.shoulders || []).map(proj);
      return { eyes: [p.eyes[0] + R.x, p.eyes[1] + R.y], faceH: s * C.rig.data.F, mouth: [(m1[0] + m2[0]) / 2, (m1[1] + m2[1]) / 2],
        box: [tx(hb.x0), ty(hb.y0), tx(hb.x1), ty(hb.y1)], arms, shoulders };
    }
    const m = comp.meta;
    if (m) {
      const M = posterMap(m), pt = (q) => [M.x(q[0]), M.y(q[1])];
      const eyes = pt(m.eyes), faceH = m.faceH * M.s;
      return { eyes, faceH, mouth: m.mouth ? pt(m.mouth) : [eyes[0], eyes[1] + .42 * faceH],
        box: m.box ? [M.x(m.box[0]), M.y(m.box[1]), M.x(m.box[2]), M.y(m.box[3])] : [eyes[0] - .5 * faceH, eyes[1] - .7 * faceH, eyes[0] + .5 * faceH, eyes[1] + .7 * faceH],
        arms: [], poster: true };
    }
    return null;
  }
  // the same, in px inside root
  function toLocal(h) {
    if (!h) return null;
    const L = (q) => designToLocal(q[0], q[1]), k = localScale(), a = L([h.box[0], h.box[1]]), b = L([h.box[2], h.box[3]]);
    return { eyes: L(h.eyes), faceH: h.faceH * k, mouth: L(h.mouth), box: [a[0], a[1], b[0], b[1]], arms: h.arms.map(L), poster: !!h.poster };
  }

  /* ------------------------------------------------------------------ look targets */
  function lookAt(px, py, { hold } = {}) {
    if (hold) S.hold = { x: px, y: py, until: clock + hold / 1000 };
    else { S.pointer = { x: px, y: py }; S.pointerT = clock; }
  }
  function lookAtViewer({ hold } = {}) {
    if (hold) S.hold = { viewer: true, until: clock + hold / 1000 };
    else { S.hold = null; S.pointerT = -1e9; }
  }
  function release() { S.hold = null; }
  // the look target at time t: a design point, or null for the viewer
  function rawTarget(t, head) {
    if (S.hold) {
      if (t < S.hold.until) { S.idleSince = null; return S.hold.viewer ? null : pageToDesign(S.hold.x, S.hold.y); }
      S.hold = null;                          // then the pointer, if it moved lately, or the viewer
    }
    if (S.pointer && t - S.pointerT < IDLE_AFTER) { S.idleSince = null; return pageToDesign(S.pointer.x, S.pointer.y); }
    // idle: back to the viewer, with an occasional glance away
    if (S.idleSince == null) { S.idleSince = t; S.nextGlance = t + rand(2.5, 4.5); S.glance = null; }
    if (S.glance && t < S.glance.until) return S.glance.p;
    if (head && t > S.nextGlance && !S.bubble && !gesturing(cur)) {
      const side = Math.random() < .5 ? -1 : 1, f = head.faceH;
      S.glance = { p: [head.eyes[0] + side * rand(1.6, 3.6) * f, head.eyes[1] + rand(-.4, 2.2) * f], until: t + rand(.6, 1.2) };
      S.nextGlance = S.glance.until + rand(3, 7);
      return S.glance.p;
    }
    return null;
  }

  /* ------------------------------------------------------------------ gestures */
  function play(name) {
    const comp = cur;
    if (!comp) return Promise.resolve({ name, skipped: true });
    return (async () => {
      if (!comp.live) {
        // the 3D is still loading (the poster shows): wait a little for it, else the moment passes
        S.asked = name;
        const ok = await Promise.race([comp.liveP.then(() => true), sleepT(PLAY_WAIT).then(() => false)]);
        if (S.asked === name) S.asked = null;
        if (!ok || comp !== cur) return { name, skipped: true };
      }
      if (!S.onScreen) return { name, skipped: true };   // nobody would see it
      if (WIDEN.room[name] != null) { S.widen.gesture = name; S.widen.comp = comp; S.widen.t0 = clock; }
      const result = await comp.C.play(name);            // "done", "interrupted" (by a later gesture) or "unknown"
      return { name, result };
    })();
  }
  // The camera's widen this frame. For each raised hand: how high its fist top is above the eyes (cm, the same at any
  // widen), a little ahead of time (its rise speed over 0.12 s), and the widen that keeps it `margin` px under the
  // ceiling. While a room gesture (the cheer) is up the widen never goes down (no camera pumping with the fists), and
  // it starts toward what that companion's cheer needed last time (WIDEN.room until measured); it eases back when the
  // arms come down. The widen follows its target on a critically damped spring (rise quicker than the fall).
  const ppcAt = (w) => FRAMING.ppc * (1 - WIDEN.zoom * w), eyeAt = (w) => FRAMING.eyeY + WIDEN.drop * w;
  function widenFor(hcm, lim) {            // the least widen that keeps a point hcm above the eyes under lim
    const k = hcm * FRAMING.ppc;
    return clamp((lim + WIDEN.margin - FRAMING.eyeY + k) / (WIDEN.drop + k * WIDEN.zoom), 0, 1.5);
  }
  function stepWiden(t, dt) {
    const W = S.widen;
    let target = 0;
    if (view.ceiling && cur?.live && cur.C && !rm()) {
      const C = cur.C, h = headOf(cur);
      const g = W.comp === cur && W.gesture && C.motion.gestures.find((x) => x.name === W.gesture && !x.leaving);
      if (!g && W.gesture && clock - (W.t0 || 0) > .5) W.gesture = null;   // (a short grace: the gesture starts next frame)
      const room = !!(W.gesture && W.comp === cur);
      let need = 0, now = 0;
      if (h && h.arms.length >= 2) {
        const p = ppcAt(camW < 0 ? 0 : camW), ey = h.eyes[1];
        W.hv = W.hv || [0, 0]; W.hp = W.hp || [null, null];
        for (let i = 0; i < 2; i++) {
          // the top of the hand: the wrist or the knuckles (L/R_Finger2), whichever is higher, plus the curled fingers
          const kn = h.arms[4 + i], [x, y] = kn && kn[1] < h.arms[i][1] ? kn : h.arms[i];
          const hcm = (ey - y) / p + (kn ? WIDEN.knuckle : WIDEN.fist);
          const v = W.hp[i] == null || dt <= 0 ? 0 : (hcm - W.hp[i]) / dt;
          W.hp[i] = hcm; W.hv[i] += (v - W.hv[i]) * (1 - Math.exp(-dt / .06));
          const ahead = hcm + Math.min(6, Math.max(0, W.hv[i]) * .08);
          if (room) W.peak = Math.max(W.peak || 0, hcm);
          if (ahead > 8) need = Math.max(need, widenFor(ahead, view.ceiling(x)));
          if (hcm > 8) now = Math.max(now, widenFor(hcm, view.ceiling(x)));
        }
      }
      if (room) {
        const seen = (cur.peak ||= {})[W.gesture];
        const expect = widenFor(seen ?? WIDEN.room[W.gesture] ?? 0, view.ceiling(FRAMING.cx + 140));
        W.hold = Math.max(W.hold || 0, now, clock - W.t0 > .05 ? expect : 0);   // held: what the fists reached
        target = Math.max(W.hold, need);                                           // plus the look-ahead, not held
        if (W.peak) cur.peak[W.gesture] = Math.max(seen ?? 0, W.peak);
      } else {
        W.hold = 0; W.peak = 0;
        target = need;
      }
    } else { W.hold = 0; W.gesture = null; }
    W.want = target;
    const w = 2 * Math.PI / ((W.want > W.x ? WIDEN.rise : WIDEN.fall) * 2.2);
    const x = W.x - W.want, e = Math.exp(-w * dt);
    W.x = clamp((x + (W.v + w * x) * dt) * e + W.want, 0, 1.5); W.v = (W.v - w * (W.v + w * x) * dt) * e;
    if (W.x < 1e-4 && !W.want) { W.x = 0; W.v = 0; }
    if (Math.abs(W.x - camW) > 1e-4) { setCamera(cam, view.rect, FRAMING, W.x); camW = W.x; }
  }

  // resolves when a hand of the companion on stage rises past its shoulder (the wave is up), or after maxS
  const handWaits = [];
  function whenHandUp(maxS = 1.6) {
    return new Promise((resolve) => { handWaits.push({ resolve, until: clock + maxS }); });
  }
  function checkHandUp(t) {
    if (!handWaits.length) return;
    const h = cur?.live ? headOf(cur) : null;
    let up = false;
    if (h && h.arms.length >= 2 && h.shoulders?.length >= 2) up = Math.min(h.arms[0][1], h.arms[1][1]) < Math.min(h.shoulders[0][1], h.shoulders[1][1]);
    for (let i = handWaits.length - 1; i >= 0; i--) if (up || t >= handWaits[i].until) { handWaits[i].resolve(up); handWaits.splice(i, 1); }
  }

  /* ------------------------------------------------------------------ talking */
  // while the bubble types and stays up: the motion's talking layer if it has one, else nothing; onTalk is told too
  function setTalking(on) {
    if (S.talking === on) return;
    S.talking = on;
    const C = cur?.C;
    S.talkNative = false;
    try {
      if (C && (typeof C.talk === "function" || typeof C.motion.talk === "function" || typeof C.motion.setTalking === "function")) S.talkNative = true;
      if (C && typeof C.talk === "function") C.talk(on);
      else if (C && typeof C.motion.talk === "function") C.motion.talk(on);
      else if (C && typeof C.motion.setTalking === "function") C.motion.setTalking(on);
    } catch {}
    onTalk?.(on);
  }

  // Without a talking layer in the motion: small speech-like movements of the photo head while the bubble types and
  // stays up (two slow, incommensurate nods and a slight turn, eased in and out; none with reduced motion)
  function talkLayer(t, dt) {
    const want = S.talking && !S.talkNative && !rm() ? 1 : 0;
    S.talkW += (want - S.talkW) * (1 - Math.exp(-dt / .25));
    if (S.talkW < .002) return null;
    const w = S.talkW;
    return { extraPitch: w * (.018 * Math.sin(t * 2 * Math.PI * 2.3) + .009 * Math.sin(t * 2 * Math.PI * 3.7 + 1.1)),
      extraYaw: w * .012 * Math.sin(t * 2 * Math.PI * 1.1 + .4) };
  }

  /* ------------------------------------------------------------------ speech bubble */
  // The bubble grows with the text, as in the concept: it pops in, the line types in from 0.1 s after the pop (at once
  // when it replaces a bubble that is up, keeping the old line until the first letters of the new one), and the
  // bubble's bottom-left corner (the tail) stays put while it widens and wraps. Its side is chosen for the whole
  // line (placeBubble gets the full size), so it never jumps sideways.
  function measure(html) {
    bubbleText.innerHTML = html;
    return [bubble.offsetWidth, bubble.offsetHeight];
  }
  function say(text, { hold } = {}) {
    const t = clock, prev = S.bubble;
    const rePop = !!prev && t < prev.b - .25 && bubble.style.visibility === "visible";
    const t0 = rePop ? t : t + .1;                         // typing starts
    const typed = t0 + text.length * .028;
    const holdS = hold ?? 1.5 + text.length * .012;
    const keep = rePop ? bubbleText.innerHTML : null;
    const size = measure(esc(text));                       // the whole line, for the bubble's place
    const cur0 = rePop ? measure(keep) : measure("");
    S.bubble = { text, a: t, t0, typed, b: typed + holdS, n: rePop ? -1 : 0, size, cur: cur0, rePop };
    if (liveRegion) liveRegion.textContent = text;
    return new Promise((resolve) => S.waiters.push({ t: typed, resolve }));
  }
  function hush() { if (S.bubble) S.bubble.b = Math.min(S.bubble.b, clock + .22); }
  function updateBubble(t, dt, head) {
    const B = S.bubble;
    if (!B || !head) {
      if (bubble.style.visibility !== "hidden") bubble.style.visibility = "hidden";
      if (!head) S.bubble = null;
      setTalking(false);
      return;
    }
    if (gesturing(cur)) B.b = Math.max(B.b, t + .6);   // stay up while the gesture plays
    if (t >= B.b) { S.bubble = null; bubble.style.visibility = "hidden"; setTalking(false); return; }
    // talking while the line types (and a moment after)
    setTalking(t >= B.t0 - .05 && t < Math.min(B.typed + .3, B.b - .35));
    const k = (B.rePop ? .9 + .1 * back(P(t, B.a, B.a + .25)) : back(P(t, B.a, B.a + .35))) * (1 - io(P(t, B.b - .25, B.b)));
    const n = t < B.t0 ? (B.rePop ? -1 : 0) : Math.max(1, Math.ceil(B.text.length * P(t, B.t0, B.typed)));
    if (n !== B.n) {
      B.n = n;
      if (n >= 0) B.cur = measure(esc(B.text.slice(0, n)));
    }
    // anchored to the head (smoothed a little, so head turns and gestures do not shake it): the place is worked out
    // for the whole line; the bubble's bottom stays there while it grows
    const h = toLocal(head);
    const box = [root.clientWidth, root.clientHeight];
    let [bx, by] = placeBubble ? placeBubble(h, B.size, box) : [h.box[2] + 8, h.mouth[1] - B.size[1]];
    bx = clamp(bx, 6, Math.max(6, box[0] - B.size[0] - 6)); by = clamp(by, 6, Math.max(6, box[1] - B.size[1] - 6));
    const bottom = by + B.size[1];
    if (!S.bubblePos || (!B.rePop && B.n <= 1 && k < .3)) S.bubblePos = [bx, bottom];
    else { const a = 1 - Math.exp(-dt / .12); S.bubblePos[0] += (bx - S.bubblePos[0]) * a; S.bubblePos[1] += (bottom - S.bubblePos[1]) * a; }
    // placed with a transform (left/top stay 0), so its moves and growth are not layout shifts; data-box: its place
    const bx0 = S.bubblePos[0], by0 = S.bubblePos[1] - B.cur[1];
    bubble.dataset.box = `${bx0.toFixed(1)},${by0.toFixed(1)},${B.cur[0]},${B.cur[1]}`;
    bubble.style.opacity = clamp(k * 1.2).toFixed(3);
    bubble.style.transform = `translate(${bx0.toFixed(1)}px, ${by0.toFixed(1)}px) scale(${Math.max(.01, k).toFixed(4)})`;
    bubble.style.visibility = k > .01 ? "visible" : "hidden";
  }

  /* ------------------------------------------------------------------ swaps */
  // vis: how a companion's 3D is shown: { mode: "first" | "in" | "out" | "on", t0, dur }, or null. The swap (SWAP):
  // the outgoing companion turns away (body yaw) while shrinking and fading; a brief empty stage; the newcomer turns in
  // from the other side (continuing the same turn) with a back-eased scale, looking at the viewer as they come round.
  // Resolves a little before the newcomer lands, so the wave can start as they settle.
  async function swapTo(slug) {
    const comp = get(slug);
    load(slug);
    const i = loadQ.indexOf(comp); if (i > 0) { loadQ.splice(i, 1); loadQ.unshift(comp); }   // this one first
    if (comp === cur) return;
    hush();
    const from = cur, first = !from;
    cur = comp;
    S.asked = null; S.widen.gesture = null;
    const t0 = clock;
    if (from) {
      if (from.vis) from.vis = { mode: "out", t0: clock };
      posterOut(from, SWAP.out * 1000);
    }
    await Promise.race([comp.posterReady, sleepT(1.5)]);
    if (cur !== comp) return;
    const delay = first ? 0 : Math.max(0, t0 + SWAP.out + SWAP.gap - clock), dur = first ? SWAP.firstDur : SWAP.inDur;
    if (renderer && !glLost && comp.C) {
      // the 3D is ready: it turns in
      comp.vis = { mode: first ? "first" : "in", t0: clock + delay, dur };
      if (!comp.live) { comp.live = true; comp.setLive(); }
    } else {
      // not yet (or no WebGL): the poster comes in, and the live 3D takes over under it when it is ready
      comp.live = false; comp.vis = null;
      posterIn(comp, first ? "first" : "in", delay * 1000, dur * 1000);
      if (renderer) goLiveWhenReady(comp, clock + delay + dur);
    }
    await sleepT(delay + dur - (first ? 0 : .15));
  }
  async function goLiveWhenReady(comp, notBefore) {
    try { await comp.ready; } catch { return; }
    if (clock < notBefore) await sleepT(notBefore - clock);
    if (cur !== comp || comp.vis || glLost) return;
    comp.vis = { mode: "on", t0: clock };
    // one still frame under the poster, then the poster fades
    await sleepT(.05);
    if (cur !== comp) return;
    posterFade(comp, 250);
    await sleepT(.25);
    if (cur === comp) { comp.live = true; comp.setLive(); }
  }
  // the 3D layers to draw this frame, bottom first: { comp, op, dx, dy, sc, yaw }
  function layers(t) {
    const L = [], soft = rm();
    for (const comp of comps.values()) {
      const v = comp.vis;
      if (!v || !comp.C) continue;
      const e = t - v.t0;
      let op = 1, dx = 0, dy = 0, sc = 1, yaw = 0;
      if (v.mode === "first" || v.mode === "in") {            // turns in, scale eased with a little overshoot
        const x = P(e, 0, v.dur);
        op = out(P(e, 0, .32 * v.dur));
        yaw = -SWAP.inYaw * (1 - io(x));
        sc = lerp(SWAP.inScale, 1, back(x));
        dy = (1 - out(x)) * 26;
        if (e >= v.dur) comp.vis = { mode: "on", t0: v.t0 };
      } else if (v.mode === "out") {                          // turns away, shrinks and fades
        const x = P(e, 0, SWAP.out);
        yaw = SWAP.outYaw * io(clamp(x * 1.1));
        sc = lerp(1, SWAP.outScale, io(x));
        op = 1 - io(P(e, .2 * SWAP.out, SWAP.out));
        dy = io(x) * 12;
        if (e >= SWAP.out) { comp.vis = null; comp.C.root.rotation.y = 0; continue; }
      }
      if (soft) { dx = 0; dy = 0; sc = 1; yaw = 0; }
      L.push({ comp, op, dx, dy, sc, yaw, out: v.mode === "out" });
    }
    L.sort((a, b) => (b.out ? 1 : 0) - (a.out ? 1 : 0));      // the outgoing one below
    return L;
  }

  /* ------------------------------------------------------------------ drawing */
  function target(i, w, h) {
    const want = view.pr * localScale() < 2 ? samples : 0;
    if (targets[i] && targets[i].samples !== want) { targets[i].dispose(); targets[i] = null; }
    if (!targets[i]) targets[i] = makeTarget(want);
    const rt = targets[i];
    if (rt.width !== w || rt.height !== h) rt.setSize(w, h);
    return rt;
  }
  function draw(L) {
    const R = view.rect, w = Math.max(1, Math.round(view.css.width * view.pr)), h = Math.max(1, Math.round(view.css.height * view.pr));
    renderer.setClearColor(0x000000, 0);
    L = L.filter((Ly) => Ly.op > .002);
    L.forEach((Ly, i) => {
      const rt = target(i, w, h);
      renderer.setRenderTarget(rt);
      renderer.clear(true, true, true);
      Ly.comp.C.draw(renderer, cam, ortho);
    });
    renderer.setRenderTarget(null);
    renderer.clear(true, false, false);
    L.forEach((Ly, i) => {
      const q = quads[i], head = headOf(Ly.comp) || { eyes: [R.x + R.w / 2, R.y + R.h / 2] };
      // scale about the eyes, then move: the face stays steady while the body rises
      const [px, py] = head.eyes, cx = R.x + R.w / 2, cy = R.y + R.h / 2;
      q.scale.set(R.w * Ly.sc, R.h * Ly.sc, 1);
      q.position.set(px + (cx - px) * Ly.sc + Ly.dx, -(py + (cy - py) * Ly.sc + Ly.dy), 0);
      q.material.uniforms.map.value = targets[i].texture;
      q.material.uniforms.opacity.value = Ly.op;
      compScene.add(q);
      renderer.render(compScene, compCam);
      compScene.remove(q);
    });
  }

  /* ------------------------------------------------------------------ the frame loop */
  const hooks = [];
  const test = { noRender: false, frameMs: [] };
  let dtLast = 1 / 60, raf = 0;
  function frame(now) {
    raf = requestAnimationFrame(frame);
    if (document.hidden) return;
    frameNo++;
    const t = now / 1000;
    dtLast = clamp(t - lastT, 0, .1); lastT = t; clock = t;
    for (const fn of hooks) { try { fn(t, dtLast); } catch (e) { console.error(e); } }
    if (S.waiters.length) {
      const due = S.waiters.filter((w) => w.t <= t);
      if (due.length) { S.waiters = S.waiters.filter((w) => w.t > t); due.forEach((w) => w.resolve(true)); }
    }
    const head = headOf(cur);
    let look = rawTarget(t, head);
    if (look && head && rm()) look = [lerp(head.eyes[0], look[0], .55), lerp(head.eyes[1] + head.faceH, look[1], .55)];
    S.look = look;
    const L = renderer && !glLost ? layers(t) : [];
    // move every companion on screen, and any still finishing a gesture (so its promise resolves); off screen,
    // only the gestures run on
    const R = view.rect;
    for (const comp of comps.values()) {
      if (!comp.C) continue;
      const shown = L.some((x) => x.comp === comp);
      if (!(shown && S.onScreen) && !gesturing(comp)) continue;
      const Ly = L.find((x) => x.comp === comp);
      comp.C.root.rotation.y = Ly ? Ly.yaw : 0;
      let lk = comp === cur && look ? [look[0] - R.x, look[1] - R.y] : null;
      if (Ly?.out) { const p = comp.C.pose.eyes; lk = [p[0] + 900, p[1] + 60]; }   // the head goes with the turn
      comp.C.update(dtLast, cam, R.w, R.h, { look: lk, ...(comp === cur ? talkLayer(t, dtLast) : null) });
    }
    stepWiden(t, dtLast);
    if (L.length && S.onScreen && !test.noRender) draw(L);
    else if (renderer && !glLost && !L.length && S.drawn) { renderer.setRenderTarget(null); renderer.setClearColor(0, 0); renderer.clear(true, false, false); }
    S.drawn = L.length > 0;
    checkHandUp(t);
    if (test.after) for (const fn of test.after) { try { fn(t, canvas); } catch {} }
    updateBubble(t, dtLast, headOf(cur));
    if (test.frameMs) { test.frameMs.push(performance.now() - now); if (test.frameMs.length > 600) test.frameMs.shift(); }
  }
  raf = requestAnimationFrame(frame);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) lastT = performance.now() / 1000; });
  if ("IntersectionObserver" in window) new IntersectionObserver((es) => { S.onScreen = es[es.length - 1].isIntersecting; }).observe(canvas);

  return {
    load, swapTo, lookAt, lookAtViewer, release, say, hush, play, setView, whenHandUp,
    posterReady(slug) { return get(slug).posterReady; },  // resolves when the poster is shown-ready (or missing)
    onFrame(fn) { hooks.push(fn); },
    pageToDesign, designToLocal,
    get current() { return cur ? cur.slug : null; },
    get webgl() { return !!renderer; },
    get playing() { return playingName(); },          // the gesture under way, if any
    get talking() { return S.talking; },
    gestures() { const sp = cur?.C?.motion?.spec; return sp ? Object.keys(sp).filter((k) => k !== "idle") : []; },
    headLocal() { return toLocal(headOf(cur)); },      // { eyes, faceH, mouth, box, arms } in root px
    head() { return headOf(cur); },                    // the same in design px
    debug() {
      const c = cur?.C;
      return { current: cur?.slug, live: !!cur?.live, vis: cur?.vis?.mode || null, playing: playingName(), look: S.look,
        bubble: S.bubble?.text || null, bubbleUp: bubble.style.visibility === "visible", head: headOf(cur), pose: c ? { ...c.pose } : null,
        frames: frameNo, onScreen: S.onScreen, widen: +S.widen.x.toFixed(3), talking: S.talking,
        hold: !!(S.hold && clock < S.hold.until), following: !!(S.pointer && clock - S.pointerT < IDLE_AFTER), pr: view.pr,
        loaded: Object.fromEntries([...comps].map(([k, x]) => [k, x.C ? "3d" : x.failed ? "failed" : x.meta && !x.meta.missing ? "poster" : "loading"])),
        posters: Object.fromEntries([...comps].map(([k, x]) => [k, x.posterOn])) };
    },
    test,
    // for tools/poster.html: the companion's 3D on its own, for rendering stills
    _internal: { get: (slug) => comps.get(slug), renderer: () => renderer, cam, ortho, view, headOf },
    destroy() {
      cancelAnimationFrame(raf);
      for (const rt of targets) rt?.dispose();
      renderer?.dispose();
    },
  };
}
