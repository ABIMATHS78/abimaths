// A companion as a real 3D person: the GDAI City people (Microsoft Rocketbox, built by person-build.js) moved by
// motion-captured clips (idle, talk, wave, clap, cheer) and, on top of them, what the page asks for each frame:
// the head and eyes turning to what they look at, blinks, a smile, raised brows, the jaw while speaking, and the
// gestures the clips don't have (a thumbs up, pointing at the courses), posed from the skeleton.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/RoundedBoxGeometry.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { loadPerson, loadClips } from "./person-build.js";

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (e0, e1, x) => { const u = clamp((x - e0) / (e1 - e0)); return u * u * (3 - 2 * u); };
const follow = (cur, target, rate, dt) => cur + (target - cur) * (1 - Math.exp(-rate * dt));

/* ------------------------------------------------------------------ loading */

// Models made in Blender for one companion (live/faces3d/<slug>-hightop.glb: scripts/preview_home/blender/), by URL,
// kept for the visit (they're small). A failed download is forgotten, so the next build tries again. Only a look
// tried out with ?mojeed=blender has one (look.blender, applied by app.js).
const models = new Map();
const modelLoader = new GLTFLoader();
function loadModel(url) {
  let p = models.get(url);
  if (!p) {
    p = modelLoader.loadAsync(url);
    p.catch(() => models.delete(url));
    models.set(url, p);
  }
  return p;
}

/** A companion's person and clips, ready for makePerson3D. */
export async function loadCompanion3D(look, { base, renderer } = {}) {
  // a high-top made in Blender (look.hightopModel); if it can't be loaded, the one made here (makeHighTop)
  const hightop = look.hightop && look.hightopModel ? loadModel(look.hightopModel).catch((err) => {
    console.warn("[person] The high-top model could not be loaded; the simple one is used.", err);
    return null;
  }) : null;
  const [person, clips, hightopModel] = await Promise.all([loadPerson(look, { base, renderer }), loadClips(look.frame, { base }), hightop]);
  return { person, clips, look, hightopModel };
}

/* ------------------------------------------------------------------ the skeleton, posed by hand */

const V = () => new THREE.Vector3(), Q = () => new THREE.Quaternion();
const _p = V(), _c = V(), _d = V(), _q = Q(), _qw = Q(), _qp = Q(), _id = Q(), _eu = new THREE.Euler();

/** Turn a bone (in world terms) so the direction to its child becomes `dir`, by `w` of the way. */
function aim(bone, child, dir, w) {
  if (w <= 0) return;
  bone.getWorldPosition(_p); child.getWorldPosition(_c);
  _d.subVectors(_c, _p).normalize();
  _q.setFromUnitVectors(_d, dir); _id.identity(); _id.slerp(_q, w);
  rotateWorld(bone, _id);
}
/** Apply a world-space rotation to a bone, keeping its parent where it is. */
function rotateWorld(bone, qWorld) {
  bone.getWorldQuaternion(_qw); bone.parent.getWorldQuaternion(_qp);
  _qw.premultiply(qWorld);
  bone.quaternion.copy(_qp.invert().multiply(_qw));
  bone.updateMatrixWorld(true);
}
const _ax = V(), _qa = Q();
function rotateAbout(bone, axisWorld, angle) {
  if (!angle) return;
  _qa.setFromAxisAngle(_ax.copy(axisWorld).normalize(), angle);
  rotateWorld(bone, _qa);
}

/** A clip's pose at a time: bone name -> local quaternion. */
function sampleClip(clip, time) {
  const out = {};
  for (const tr of clip.tracks) {
    if (!tr.name.endsWith(".quaternion")) continue;
    const it = tr.createInterpolant();
    const v = it.evaluate(Math.min(time, clip.duration));
    out[tr.name.slice(0, -".quaternion".length)] = new THREE.Quaternion(v[0], v[1], v[2], v[3]);
  }
  return out;
}


/* ------------------------------------------------------------------ a gele (a West African head-tie) */

// GDAI City has no gele, so it's made here to fit the face: a wrap over the head from just above the brows to the
// nape, and pleated folds of the same cloth fanning up and back above it. Built in the person's own frame (metres).
function pleatTexture(hex) {
  const c = document.createElement("canvas"); c.width = 256; c.height = 256;
  const g = c.getContext("2d"), base = new THREE.Color(hex);
  const img = g.createImageData(256, 256);
  for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
    // diagonal swirls of a woven aso-oke, with a light shimmer
    const u = x / 256, v = y / 256;
    const k = 0.86 + 0.1 * Math.sin((u + v) * Math.PI * 2 * 4 + Math.sin(v * Math.PI * 2 * 2) * 1.5) + 0.05 * Math.sin((u - v) * Math.PI * 2 * 14);
    const o = (y * 256 + x) * 4, col = base.clone().multiplyScalar(k);
    img.data[o] = Math.min(255, col.r * 255); img.data[o + 1] = Math.min(255, col.g * 255); img.data[o + 2] = Math.min(255, col.b * 255); img.data[o + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 4;
  return t;
}
function makeGele(hex, L) {
  const grp = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: pleatTexture(hex), roughness: 0.5, metalness: 0.05, side: THREE.DoubleSide });
  const cx = L.center[0], brow = L.browY ?? L.center[1] + 0.012, crown = L.crown, hw = L.halfWidth;
  const fz = L.front ?? L.center[2], cz = fz - 0.094;                  // the skull's middle, front to back
  // the wrap: a cap over the skull, its edge from the hairline at the front down to the nape
  const y0 = brow - 0.002, ry = crown - y0 + 0.036;
  const wrap = new THREE.Mesh(new THREE.SphereGeometry(1, 56, 24, 0, Math.PI * 2, 0, Math.PI * 0.5), mat);
  wrap.scale.set(hw * 1.24, ry, 0.142);
  wrap.position.set(cx, y0, cz);
  wrap.rotation.x = -0.22;   // lower at the back than at the forehead
  mat.map.repeat.set(2, 1);
  grp.add(wrap);
  // the petals: broad pleated folds sweeping up and back from the crown, to either side
  const PETALS = [[-1, 0.6, 0.085], [1, 0.6, 0.085], [0, 0.0, 0.1]];
  for (const [side, turn, rise] of PETALS) {
    const U = 40, Vn = 10, pos = [], uv = [], idx = [];
    for (let j = 0; j <= Vn; j++) for (let i = 0; i <= U; i++) {
      const u = i / U, v = j / Vn;
      const a = (u - 0.5) * 1.5 + side * turn;                                 // where round the head
      const r = hw * (0.55 + 0.65 * v) * (1 + 0.16 * Math.sin(u * Math.PI * 7) * v);   // flaring, a few big pleats
      const h = v * rise * (1 - 0.3 * Math.abs(u - 0.5));
      pos.push(cx + Math.sin(a) * r, crown + 0.005 + h, cz - 0.025 + Math.cos(a) * r * 0.5 - h * 0.85);
      uv.push(u * 2, v);
    }
    for (let j = 0; j < Vn; j++) for (let i = 0; i < U; i++) { const a = j * (U + 1) + i, b = a + U + 1; idx.push(a, b, a + 1, a + 1, b, b + 1); }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx); geo.computeVertexNormals();
    grp.add(new THREE.Mesh(geo, mat));
  }
  return grp;
}


/* ------------------------------------------------------------------ a high-top (Mojeed's flat-top haircut) */

// None of the GDAI City people has a high-top fade, so it's added here to a close-cropped head: a block of short
// tightly curled hair, flat on top, standing on the crown. Built in the person's own frame (metres).
function curlTexture(hex) {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d"), base = new THREE.Color(hex);
  const img = g.createImageData(128, 128);
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 128 * 128; i++) {
    const k = 0.55 + 1.3 * rnd() * rnd();         // tight curls: mostly dark, with small lighter twists
    const col = base.clone().multiplyScalar(k);
    img.data[i * 4] = Math.min(255, col.r * 255); img.data[i * 4 + 1] = Math.min(255, col.g * 255); img.data[i * 4 + 2] = Math.min(255, col.b * 255); img.data[i * 4 + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(3, 3);
  return t;
}
function makeHighTop(hex, L) {
  const cx = L.center[0], crown = L.crown, hw = L.halfWidth, fz = L.front ?? L.center[2];
  const w = hw * 1.9, d = 0.18, h = 0.09;
  const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, map: curlTexture(hex), roughness: 0.95, metalness: 0 });
  const geo = new RoundedBoxGeometry(w, h, d, 3, 0.022);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {   // narrower towards the top, as it's cut
    const k = 1 - 0.1 * Math.max(0, pos.getY(i) / (h / 2));
    pos.setX(i, pos.getX(i) * k); pos.setZ(i, pos.getZ(i) * k);
  }
  geo.computeVertexNormals();
  const box = new THREE.Mesh(geo, mat);
  box.position.set(cx, crown + h / 2 - 0.066, fz - 0.1);
  box.rotation.x = -0.12;   // the front a little higher, as it's cut
  const grp = new THREE.Group(); grp.add(box);
  return grp;
}

// The high-top made in Blender (scripts/preview_home/blender/build_hightop.py): a block of dense coily hair grown out
// of the scalp of this companion's fitted head, already in the person's own frame (metres, rest pose). Its colour
// texture holds the coils' height in alpha: the block ignores it; thin shells grown over the block (where the
// hair stands well off the scalp, its _above attribute) fade in by it, so the outline is soft and fuzzy.
// offset along the normal (m), coil height where the shell is half covered: close together and thinning out, so the
// coils' tips fade into the page with no gap between the block and the fuzz
const HIGHTOP_SHELLS = [[0.0008, 0.38], [0.0016, 0.46], [0.0024, 0.54], [0.0032, 0.62], [0.0042, 0.7], [0.0052, 0.78]];
const HIGHTOP_SOFT = 0.12;   // half the coil-height range over which a shell fades from clear to covered
// The block is opaque: the colour texture's alpha (the coils' height) is only for the shells. Without this it would
// be written into the see-through canvas too, and the page would show through the hair (a pale, felt-like fringe).
function opaqueOut(m) {
  m.onBeforeCompile = (sh) => { sh.fragmentShader = sh.fragmentShader.replace("#include <opaque_fragment>", "#include <opaque_fragment>\n  gl_FragColor.a = 1.0;"); };
  m.customProgramCacheKey = () => "hightop-opaque";
  return m;
}
function makeHighTopModel(gltf) {
  let src = null;
  gltf.scene.traverse((o) => { if (o.isMesh && !src) src = o; });
  if (!src) throw new Error("the high-top model has no mesh");
  const grp = new THREE.Group();
  const mat = src.material.clone();
  Object.assign(mat, { transparent: false, alphaTest: 0, depthWrite: true, side: THREE.FrontSide, envMapIntensity: 0.35 });
  mat.userData.shared = true;   // its textures belong to the downloaded model, kept for the visit
  opaqueOut(mat);
  const geo = src.geometry.clone();
  grp.add(new THREE.Mesh(geo, mat));
  const pos = geo.attributes.position, nrm = geo.attributes.normal, above = geo.attributes._above, idx = geo.index;
  if (!nrm || !idx) return grp;
  for (const [off, cut] of HIGHTOP_SHELLS) {
    const p = new Float32Array(pos.count * 3);
    for (let i = 0; i < pos.count; i++) {
      p[i * 3] = pos.getX(i) + nrm.getX(i) * off; p[i * 3 + 1] = pos.getY(i) + nrm.getY(i) * off; p[i * 3 + 2] = pos.getZ(i) + nrm.getZ(i) * off;
    }
    const keep = [];
    for (let t = 0; t < idx.count; t += 3) {
      const a = idx.getX(t), b = idx.getX(t + 1), c = idx.getX(t + 2);
      if (!above || Math.min(above.getX(a), above.getX(b), above.getX(c)) >= 0.006) keep.push(a, b, c);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setAttribute("normal", nrm);
    if (geo.attributes.uv) g.setAttribute("uv", geo.attributes.uv);
    if (geo.attributes.color) g.setAttribute("color", geo.attributes.color);   // the baked shade
    g.setIndex(keep);
    // faded in by the coils' height, smoothly (blended, drawn after the block and outwards): no hard cut-out edge, so
    // no jaggies at the outline. Over the block the canvas stays opaque; at the outline it is as see-through as the
    // fuzz, the page's own colour showing between the coils' tips.
    const m = mat.clone();
    Object.assign(m, { alphaTest: 0, transparent: true, depthWrite: false });
    m.onBeforeCompile = (sh) => {
      sh.fragmentShader = sh.fragmentShader.replace("#include <alphatest_fragment>",
        `diffuseColor.a = smoothstep(${(cut - HIGHTOP_SOFT).toFixed(3)}, ${(cut + HIGHTOP_SOFT).toFixed(3)}, diffuseColor.a);\n#include <alphatest_fragment>`);
    };
    m.customProgramCacheKey = () => `hightop-shell-${cut}`;
    const sm = new THREE.Mesh(g, m);
    sm.renderOrder = 1 + off * 1000;
    grp.add(sm);
  }
  return grp;
}

/**
 * Where the head's rest frame (the person's own frame at the bind pose: metres, y up, facing +z, as the Blender
 * models are made) is in the world right now, as the head moves it: fitted (least squares, affine) from the face
 * mesh's vertices that only the head bone moves, their bind positions against where skinning puts them.
 */
function headRestToWorld(person, headBone) {
  const face = (person.meshes ?? []).find((m) => m.isSkinnedMesh && m.name === "face");
  if (!face) return null;
  const g = face.geometry, pos = g.attributes.position, si = g.attributes.skinIndex, sw = g.attributes.skinWeight;
  const bones = face.skeleton.bones;
  const AtA = new Array(16).fill(0), AtB = [new Array(4).fill(0), new Array(4).fill(0), new Array(4).fill(0)];
  const v = new THREE.Vector3();
  let n = 0;
  for (let i = 0; i < pos.count; i += 3) {
    if (bones[si.getX(i)] !== headBone || sw.getX(i) < 0.999) continue;
    // the file's bind pose (centimetres, z up, facing -y) in the person's own frame
    const p = [pos.getX(i) / 100, pos.getZ(i) / 100, -pos.getY(i) / 100, 1];
    face.getVertexPosition(i, v); face.localToWorld(v);
    const q = [v.x, v.y, v.z];
    for (let r = 0; r < 4; r++) { for (let c = 0; c < 4; c++) AtA[r * 4 + c] += p[r] * p[c]; for (let k = 0; k < 3; k++) AtB[k][r] += p[r] * q[k]; }
    n++;
  }
  if (n < 12) return null;
  const inv = new THREE.Matrix4().set(...AtA).invert();
  const X = [0, 1, 2].map((k) => new THREE.Vector4(...AtB[k]).applyMatrix4(inv));   // world_k = X_k . (p, 1)
  return new THREE.Matrix4().set(X[0].x, X[0].y, X[0].z, X[0].w, X[1].x, X[1].y, X[1].z, X[1].w, X[2].x, X[2].y, X[2].z, X[2].w, 0, 0, 0, 1);
}

/* ------------------------------------------------------------------ the companion */

// Clip timings: where in each clip a gesture starts (seconds) and how fast it plays.
// The men's wave peaks earlier in its clip than the women's.
const CLIP_GESTURE = {
  wave: { clip: "wave", from: 0.45, speed: 1.15, male: { from: 0.3, speed: 0.8 } },
  cheer: { clip: "cheer", from: 0.6, speed: 1.1 },
  clap: { clip: "clap", from: 0.5, speed: 1.0 },
};
const FADE = 0.32;   // crossfade between clips, seconds

export function makePerson3D({ person, clips, look, hightopModel }, opts = {}) {
  const { root, bones, landmarks } = person;
  const B = (n) => bones["Bip01_" + n] || bones[n];
  const eyesM = landmarks?.eyes ? (landmarks.eyes[0][1] + landmarks.eyes[1][1]) / 2 : 1.6;
  const group = new THREE.Group(), inner = new THREE.Group();
  /** Size and place them: `scale` turns metres into the page's units, `eyeY` is the height of their eyes there. */
  const place = ({ scale = 6.5, eyeY = 2.3 } = {}) => { inner.scale.setScalar(scale); inner.position.y = eyeY - eyesM * scale; };
  place(opts);
  inner.add(root); group.add(inner);

  // anchors the page reads: the middle of the face, and the top of the hair
  const head = new THREE.Object3D(), top = new THREE.Object3D();
  const headBone = B("Head");
  root.updateMatrixWorld(true);
  const centre = landmarks?.center ? new THREE.Vector3(...landmarks.center) : new THREE.Vector3(0, eyesM, 0.04);
  head.position.copy(headBone.worldToLocal(root.localToWorld(centre.clone())));
  top.position.copy(headBone.worldToLocal(root.localToWorld(new THREE.Vector3(centre.x, landmarks?.crown ?? eyesM + 0.12, centre.z - 0.02))));
  headBone.add(head, top);
  // what GDAI City doesn't have, made here and worn on the head: a gele, a high-top
  const extras = [];
  if (look?.gele && landmarks) extras.push(makeGele(look.gele, landmarks));
  if (look?.hightop && !hightopModel && landmarks) extras.push(makeHighTop(look.hightop, landmarks));
  for (const x of extras) { root.add(x); root.updateMatrixWorld(true); headBone.attach(x); }
  // the high-top made in Blender, cut to this face's scalp: placed where the head's rest frame is now, then carried by
  // the head bone
  if (look?.hightop && hightopModel) {
    let x = null;
    try {
      root.updateMatrixWorld(true);
      const M = headRestToWorld(person, headBone);
      if (!M) throw new Error("no head to fit it to");
      x = makeHighTopModel(hightopModel);
      new THREE.Matrix4().copy(headBone.matrixWorld).invert().multiply(M).decompose(x.position, x.quaternion, x.scale);
      headBone.add(x);
      extras.push(x);
    } catch (err) {
      console.warn("[person] The high-top model doesn't fit; the simple one is used.", err);
      if (landmarks) { x = makeHighTop(look.hightop, landmarks); root.add(x); root.updateMatrixWorld(true); headBone.attach(x); extras.push(x); }
    }
  }

  // the Blender high-top stands well above the scalp: the top anchor (the phone's speech bubble sits above it) goes on
  // its top (or on the simple one's, if it fell back to that)
  const ht = look?.hightop && hightopModel ? extras[extras.length - 1] : null;
  if (ht) {
    root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(ht), tw = new THREE.Vector3();
    top.getWorldPosition(tw);
    if (Number.isFinite(box.max.y) && box.max.y > tw.y) { tw.y = box.max.y + 0.004; top.position.copy(headBone.worldToLocal(tw)); }
  }

  // a photo face's eyes can be more open than the stock face's: its lids travel further to close (look.photo.blink)
  const lidK = person.photoFace ? (look?.photo?.blink ?? 1) : 1;
  // the eyelashes' cards: hidden while the eyes are (nearly) shut, where they would streak down over the closed lid
  const lashes = (person.meshes ?? []).filter(m => m.userData?.lashes);
  // the face bones' rest positions (the clips only turn bones; these slide)
  const rest = {};
  for (const n of ["LEyeBlinkTop", "REyeBlinkTop", "LEyeBlinkBottom", "REyeBlinkBottom", "LMouthCorner", "RMouthCorner", "LCheek", "RCheek",
    "LInnerEyebrow", "RInnerEyebrow", "LOuterEyebrow", "ROuterEyebrow", "MMiddleEyebrow"]) if (B(n)) rest[n] = B(n).position.clone();

  // Each frame starts from the pose the clips gave last frame: what's done by hand on top (head, eyes, face, a thumbs
  // up) can't build up, and bones the mixer leaves alone (it skips a value that hasn't changed) keep the clip's pose.
  const joints = Object.values(bones).filter((b) => b.isObject3D);
  const animQ = joints.map((b) => b.quaternion.clone()), animP = joints.map((b) => b.position.clone());

  // The clips, blended by hand: each one's weight eases towards 1 while it's the one playing and towards 0 otherwise,
  // shared out so they always add up to 1, so a change never pops, even in the middle of another. A gesture clip has
  // a twin, so the same gesture starting again blends from one copy into the other instead of jumping back.
  const mixer = new THREE.AnimationMixer(root);
  const byName = Object.fromEntries(clips.map((c) => [c.name, c]));
  const slots = {};
  for (const n of ["idle", "talk", "wave", "cheer", "clap"]) {
    if (!byName[n]) continue;
    const once = n !== "idle" && n !== "talk";
    slots[n] = (once ? [byName[n], byName[n].clone()] : [byName[n]]).map((clip) => {
      const a = mixer.clipAction(clip);
      if (once) { a.setLoop(THREE.LoopOnce, 1); a.clampWhenFinished = true; }
      a.setEffectiveWeight(0); a.play();
      return { a, w: 0 };
    });
  }
  let cur = slots.idle[0], playing = "idle";
  cur.w = 1;
  // turn to a clip; a gesture starts at `from` (a loop carries on where it was)
  const play = (name, from = null, speed = 1) => {
    const list = slots[name];
    if (!list || (name === playing && from == null)) return;
    const next = list.length > 1 ? list.reduce((m, x) => (x !== cur && x.w < m.w ? x : m), list.find((x) => x !== cur)) : list[0];
    if (from != null) { next.a.reset(); next.a.time = from; }
    next.a.enabled = true; next.a.setEffectiveTimeScale(speed);
    cur = next; playing = name;
  };
  const blend = (dt) => {
    let sum = 0;
    for (const list of Object.values(slots)) for (const x of list) { x.w = x === cur ? Math.min(1, x.w + dt / FADE) : Math.max(0, x.w - dt / FADE); sum += x.w; }
    for (const list of Object.values(slots)) for (const x of list) x.a.setEffectiveWeight(sum > 0 ? x.w / sum : 0);
  };

  // hands from the clips: a fist (cheer's raised fists) and a relaxed open hand (idle)
  const fist = byName.cheer ? sampleClip(byName.cheer, 1.6) : {};
  const open = sampleClip(byName.idle, 0.5);
  const fingerSet = (side, fingers) => fingers.flatMap((f) => [`Bip01_${side}_Finger${f}`, `Bip01_${side}_Finger${f}1`, `Bip01_${side}_Finger${f}2`]);
  function handPose(side, curled, straight, w) {
    for (const n of fingerSet(side, curled)) if (bones[n] && fist[n]) bones[n].quaternion.slerp(fist[n], w);
    for (const n of fingerSet(side, straight)) if (bones[n] && open[n]) bones[n].quaternion.slerp(open[n], w);
  }

  // directions in the person's own frame (x: their left, y: up, z: forward), turned into world directions
  const _rq = Q(), _dir = V();
  const worldDir = (x, y, z) => { root.getWorldQuaternion(_rq); return _dir.set(x, y, z).normalize().applyQuaternion(_rq).clone(); };
  const _up = V(), _right = V(), _fwd = V();

  /** A thumbs up with the given arm ("L" their left, "R" their right). */
  function thumbsUp(side, w) {
    const s = side === "L" ? 1 : -1;
    const up = B(`${side}_UpperArm`), fore = B(`${side}_Forearm`), hand = B(`${side}_Hand`);
    aim(up, fore, worldDir(0.34 * s, -0.5, 0.8), w);
    aim(fore, hand, worldDir(-0.05 * s, 0.86, 0.5), w);   // the forearm up, the fist beside the shoulder, where it shows
    handPose(side, [1, 2, 3, 4], [0], w);
    // the thumb to the sky
    const t0 = bones[`Bip01_${side}_Finger0`], t2 = bones[`Bip01_${side}_Finger02`];
    if (t0 && t2) aim(t0, t2, worldDir(0.05 * s, 1, 0.05), w);
  }
  /** Pointing down and ahead, at the courses under the companion. */
  function pointAt(side, w) {
    const s = side === "L" ? 1 : -1;
    const up = B(`${side}_UpperArm`), fore = B(`${side}_Forearm`), hand = B(`${side}_Hand`);
    aim(up, fore, worldDir(0.32 * s, -0.4, 0.86), w);
    aim(fore, hand, worldDir(0.3 * s, 0.3, 0.9), w);   // at chest height, ahead and out to the side, where it shows
    handPose(side, [0, 2, 3, 4], [1], w);
    const i0 = bones[`Bip01_${side}_Finger1`], i2 = bones[`Bip01_${side}_Finger12`];
    if (i0 && i2) aim(i0, i2, worldDir(0.06 * s, -0.25, 0.97), w);
  }

  const st0 = { yaw: 0, pitch: 0, smile: 0.25, brow: 0, jaw: 0, lx: 0, ly: 0, gw: 0, gName: "", gAt: -1 };
  let last = -1;

  function update(st) {
    const t = st.t ?? performance.now() / 1000, dt = last < 0 ? 1 / 60 : clamp(t - last, 0, 0.1); last = t;

    // which gesture is on: the latest one that hasn't ended
    let g = null;
    for (const x of st.gestures || []) if (x.name !== "rest" && t >= x.at && t < x.until) if (!g || x.at > g.at) g = x;
    const talking = (st.talk || 0) > 0;
    const clipG = g && CLIP_GESTURE[g.name];
    const ending = g && t > g.until - FADE - 0.05;
    if (clipG && !ending) {
      const c = (look?.frame === "male" && clipG.male) || clipG;
      if (st0.gAt !== g.at) { st0.gAt = g.at; play(clipG.clip, c.from, c.speed); }   // a new gesture: its clip from the start
    } else play(talking && slots.talk ? "talk" : "idle");
    joints.forEach((b, i) => { b.quaternion.copy(animQ[i]); b.position.copy(animP[i]); });
    blend(dt);
    mixer.update(dt);
    joints.forEach((b, i) => { animQ[i].copy(b.quaternion); animP[i].copy(b.position); });
    root.updateMatrixWorld(true);

    // gestures the clips don't have, posed over whatever is playing
    if (g && (g.name === "thumb" || g.name === "point")) {
      st0.gName = g.name;
      st0.gw = follow(st0.gw, t < g.until - 0.25 ? 1 : 0, 9, dt);
    } else st0.gw = follow(st0.gw, 0, 9, dt);
    if (st0.gw > 0.002) {
      const w = smooth(0, 1, st0.gw);
      if (st0.gName === "thumb") thumbsUp("L", w); else if (st0.gName === "point") pointAt("L", w);
    }

    // the head and neck turn to what they look at; the shoulders follow a little
    st0.yaw = follow(st0.yaw, clamp(st.yaw || 0, -0.65, 0.65), 10, dt);
    st0.pitch = follow(st0.pitch, clamp(st.pitch || 0, -0.4, 0.45), 10, dt);
    root.getWorldQuaternion(_rq);
    _up.set(0, 1, 0).applyQuaternion(_rq); _right.set(1, 0, 0).applyQuaternion(_rq); _fwd.set(0, 0, 1).applyQuaternion(_rq);
    const spine = B("Spine2"), neck = B("Neck");
    if (spine) rotateAbout(spine, _up, st0.yaw * 0.12);
    rotateAbout(neck, _up, st0.yaw * 0.35); rotateAbout(neck, _right, st0.pitch * 0.35);
    rotateAbout(headBone, _up, st0.yaw * 0.5); rotateAbout(headBone, _right, st0.pitch * 0.55);
    rotateAbout(headBone, _fwd, -(st.roll || 0));

    // the eyes (on top of the clip's own small movements)
    st0.lx = follow(st0.lx, clamp(st.eyeX || 0, -1, 1), 30, dt);
    st0.ly = follow(st0.ly, clamp(st.eyeY || 0, -1, 1), 30, dt);
    _eu.set(0, -st0.lx * 0.32, -st0.ly * 0.22);   // the eye joints' own axes: y turns them left, z down
    for (const n of ["LEye", "REye"]) { const e = B(n); if (e) e.quaternion.multiply(_q.setFromEuler(_eu)); }

    // blinks, smile, brows, jaw
    const blink = clamp(st.blink || 0);
    st0.smile = follow(st0.smile, st.mouth === "grin" ? 0.9 : 0.35, 6, dt);
    st0.brow = follow(st0.brow, clamp(st.brow || 0), 7, dt);
    st0.jaw = follow(st0.jaw, clamp(st.talk || 0), 22, dt);
    const slide = (n, dx) => { const b = B(n); if (b && rest[n]) { b.position.copy(rest[n]); b.position.x += dx; } };
    for (const m of lashes) m.visible = blink < 0.6;
    for (const s of ["L", "R"]) {
      slide(`${s}EyeBlinkTop`, -1.25 * blink * lidK);
      slide(`${s}EyeBlinkBottom`, 0.15 * blink + 0.12 * st0.smile);
      slide(`${s}MouthCorner`, 0.62 * st0.smile);
      slide(`${s}Cheek`, 0.25 * st0.smile);
      slide(`${s}InnerEyebrow`, 0.4 * st0.brow);
      slide(`${s}OuterEyebrow`, 0.3 * st0.brow);
    }
    slide("MMiddleEyebrow", 0.3 * st0.brow);
    const jaw = B("MJaw");
    if (jaw) jaw.quaternion.multiply(_q.setFromAxisAngle(_ax.set(0, 0, 1), 0.085 * st0.jaw));
  }

  const textures = person.textures || [];
  function dispose() {
    mixer.stopAllAction(); mixer.uncacheRoot(root);
    for (const x of extras) x.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) { if (!o.material.userData.shared) o.material.map?.dispose(); o.material.dispose(); } });
    person.dispose?.();
  }
  return { group, update, place, head, top, textures, kind: "person3d", dispose, mixer };
}
