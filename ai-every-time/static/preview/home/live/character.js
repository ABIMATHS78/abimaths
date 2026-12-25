// A 3D AI learning companion built from simple shapes, posed frame by frame.
// makeCompanion(spec) -> { group, update(state) }
// With spec.photo, the head is the companion's own: their photo (hair, face and neck, cut out of the picture of them)
// on a gently curved surface, so it turns and nods like a head while the drawn body waves and points.
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/RoundedBoxGeometry.js";

const D2R = Math.PI / 180;
const HEAD = { x: 0.9, y: 1.0, z: 0.92 };
const lerp = (a, b, x) => a + (b - a) * x;

function surf(yaw, pitch, lift = 0) {
  const y = yaw * D2R, p = pitch * D2R;
  const d = new THREE.Vector3(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p));
  const pos = new THREE.Vector3(d.x * HEAD.x, d.y * HEAD.y, d.z * HEAD.z);
  const n = new THREE.Vector3(pos.x / HEAD.x ** 2, pos.y / HEAD.y ** 2, pos.z / HEAD.z ** 2).normalize();
  pos.addScaledVector(n, lift);
  return { pos, n };
}
const Z = new THREE.Vector3(0, 0, 1);
function placeOn(obj, yaw, pitch, lift = 0) {
  const { pos, n } = surf(yaw, pitch, lift);
  obj.position.copy(pos);
  obj.quaternion.setFromUnitVectors(Z, n);
  return obj;
}
const mat = (color, roughness = 0.6, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness, metalness: 0, ...extra });
const shade = (hex, k) => { const c = new THREE.Color(hex); c.multiplyScalar(k); return c; };
function mesh(geo, m, parent, opts = {}) {
  const o = new THREE.Mesh(geo, m);
  o.castShadow = opts.cast !== false; o.receiveShadow = true;
  if (opts.pos) o.position.set(...opts.pos);
  if (opts.rot) o.rotation.set(...opts.rot);
  if (opts.scale) o.scale.set(...opts.scale);
  parent.add(o);
  return o;
}
function roundedRect(w, h, r) {
  const s = new THREE.Shape(), x = -w / 2, y = -h / 2;
  s.moveTo(x + r, y); s.lineTo(x + w - r, y); s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r); s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h); s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r); s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

/* ------------------------------------------------------------- hands */
// Built in the wrist's frame: fingers continue along -Y, palm faces +Z.
function makeHands(skin) {
  const hands = {};
  // open hand
  const open = new THREE.Group();
  mesh(new RoundedBoxGeometry(0.34, 0.34, 0.14, 4, 0.06), skin, open, { pos: [0, -0.2, 0] });
  [-0.115, -0.04, 0.035, 0.11].forEach((x, i) => {
    const len = [0.13, 0.17, 0.16, 0.12][i];
    mesh(new THREE.CapsuleGeometry(0.048, len, 4, 10), skin, open, { pos: [x * 1.05, -0.4 - len / 2 + 0.03, 0], rot: [0, 0, (x) * 0.6] });
  });
  mesh(new THREE.CapsuleGeometry(0.055, 0.12, 4, 10), skin, open, { pos: [0.2, -0.2, 0.02], rot: [0, 0, 0.75] });
  hands.open = open;
  // thumbs up: fist from the side, curled fingers facing the viewer, thumb continuing up the arm
  const thumb = new THREE.Group();
  mesh(new RoundedBoxGeometry(0.3, 0.38, 0.3, 4, 0.1), skin, thumb, { pos: [0, -0.24, -0.02] });
  [-0.1, -0.19, -0.28, -0.36].forEach((y, i) => {
    mesh(new THREE.CapsuleGeometry(0.06, 0.16 - i * 0.015, 4, 10), skin, thumb, { pos: [0.0, y, 0.12], rot: [0, 0, Math.PI / 2] });
  });
  mesh(new THREE.CapsuleGeometry(0.068, 0.2, 4, 10), skin, thumb, { pos: [-0.06, -0.5, 0.04], rot: [0, 0, -0.12] });
  hands.thumb = thumb;
  // pointing
  const point = new THREE.Group();
  mesh(new RoundedBoxGeometry(0.3, 0.32, 0.28, 4, 0.1), skin, point, { pos: [0, -0.22, 0] });
  mesh(new THREE.CapsuleGeometry(0.05, 0.24, 4, 10), skin, point, { pos: [0.09, -0.52, 0.04] });
  [-0.2, -0.29].forEach((y, i) => mesh(new THREE.CapsuleGeometry(0.058, 0.14, 4, 10), skin, point, { pos: [0.03, y, 0.12], rot: [0, 0, Math.PI / 2] }));
  mesh(new THREE.CapsuleGeometry(0.058, 0.12, 4, 10), skin, point, { pos: [0.13, -0.3, 0.1], rot: [0, 0, 0.5] });
  hands.point = point;
  return hands;
}

/* -------------------------------------------------------------- hair */
function hairCap(m, parent, theta, tilt, grow = 1.05) {
  const cap = mesh(new THREE.SphereGeometry(1, 64, 32, 0, Math.PI * 2, 0, theta), m, parent);
  cap.scale.set(HEAD.x * grow, HEAD.y * grow, HEAD.z * grow);
  cap.rotation.x = tilt;
  return cap;
}

function makeHair(spec, head) {
  const m = mat(spec.hair, 0.78);
  if (spec.style === "short") {
    hairCap(m, head, 1.3, -0.45);
    const front = mesh(new THREE.SphereGeometry(1, 48, 24, Math.PI / 2 - 1.0, 2.0, 0, spec.fringe === "quiff" ? 0.98 : 1.02), m, head);
    if (spec.fringe === "quiff") { front.scale.set(HEAD.x * 1.07, HEAD.y * 1.13, HEAD.z * 1.1); front.rotation.set(0.12, 0, 0.1); }
    else { front.scale.set(HEAD.x * 1.06, HEAD.y * 1.06, HEAD.z * 1.07); front.rotation.set(0.05, 0, -0.2); }
  }
  if (spec.style === "afro") {
    const c = hairCap(mat(spec.hair, 0.95), head, 1.75, -0.6, 1.3); c.position.set(0, 0.14, -0.1);
  }
  if (spec.style === "bun") {
    hairCap(m, head, 1.36, -0.42, 1.05);
    mesh(new THREE.SphereGeometry(0.34, 32, 20), m, head, { pos: [0, 0.9, -0.52] });
  }
  if (spec.style === "curly") {
    hairCap(m, head, 1.38, -0.42, 1.05);
    const pts = [];
    for (let pitch = 18; pitch <= 84; pitch += 13) for (let yaw = -170; yaw <= 170; yaw += 20) {
      if (Math.abs(yaw) < 58 && pitch < 46) continue;                   // keep the face and forehead clear
      pts.push(surf(yaw + (pitch % 2) * 10, pitch, 0.06).pos);
    }
    for (let yaw = -150; yaw <= 150; yaw += 22) if (Math.abs(yaw) > 70) pts.push(surf(yaw, 0, 0.05).pos, surf(yaw, -18, 0.04).pos);
    const curls = new THREE.InstancedMesh(new THREE.SphereGeometry(0.17, 12, 10), m, pts.length);
    curls.castShadow = true;
    const M = new THREE.Matrix4(); pts.forEach((p, i) => { M.makeScale(1, 1, 1).setPosition(p); curls.setMatrixAt(i, M); });
    head.add(curls);
  }
  if (spec.style === "long" || spec.style === "waves") {
    const shortFall = spec.style === "waves";
    const hm = mat(spec.hair, 0.72, { side: THREE.DoubleSide });
    hairCap(m, head, 1.42, -0.32, 1.05);
    const front = mesh(new THREE.SphereGeometry(1, 48, 24, Math.PI / 2 - 1.08, 2.16, 0, 1.0), m, head);
    front.scale.set(HEAD.x * 1.07, HEAD.y * 1.07, HEAD.z * 1.08); front.rotation.set(0.04, 0, 0.16);
    // hair falling round the back and sides to the shoulders, open at the face
    const len = shortFall ? 0.95 : 1.55;
    const fall = mesh(new THREE.CylinderGeometry(0.99, 1.16, len, 48, 1, true, 0.82, Math.PI * 2 - 1.64), hm, head);
    fall.position.set(0, 0.16 - len / 2 - 0.0, -0.06); fall.scale.set(HEAD.x * 1.04, 1, HEAD.z * 1.02);
    // soft rounded ends
    const ends = mesh(new THREE.TorusGeometry(1.0, 0.07, 10, 48, Math.PI * 2 - 1.64), hm, head);
    ends.position.set(0, 0.16 - len - 0.0, -0.06); ends.rotation.set(Math.PI / 2, 0, Math.PI / 2 + 0.82); ends.scale.set(HEAD.x * 1.2, HEAD.z * 1.18, 1);
  }
  if (spec.style === "braids") {
    hairCap(m, head, 1.45, -0.3, 1.045);
    const bead = mat(spec.colours[1], 0.35, { metalness: 0.3 });
    // cornrows running back over the scalp into the braids
    const rows = [];
    for (let x0 = -0.72; x0 <= 0.721; x0 += 0.12) {
      const R = Math.sqrt(1 - (x0 / HEAD.x) ** 2);
      for (let q = 26; q <= 196; q += 6) {
        const qr = q * D2R, v = new THREE.Vector3(x0, HEAD.y * R * Math.sin(qr), HEAD.z * R * Math.cos(qr));
        const n = new THREE.Vector3(v.x / HEAD.x ** 2, v.y / HEAD.y ** 2, v.z / HEAD.z ** 2).normalize();
        rows.push(v.multiplyScalar(1.03).addScaledVector(n, 0.035));
      }
    }
    const rowM = new THREE.InstancedMesh(new THREE.SphereGeometry(0.062, 10, 8), m, rows.length);
    rowM.castShadow = true;
    const RM = new THREE.Matrix4();
    rows.forEach((v, i) => { RM.makeScale(1, 1, 1).setPosition(v); rowM.setMatrixAt(i, RM); });
    head.add(rowM);
    const r = 0.068, step = 0.098;
    const pts = [];
    // braids all round the back, and two framing the face on each side
    const braids = [];
    for (let a = 100; a <= 260; a += 12) braids.push({ yaw: a, len: 2.0 });
    [-74, -84, 74, 84].forEach((a) => braids.push({ yaw: a, len: 1.28, front: true }));
    braids.forEach((b) => {
      const s0 = surf(b.yaw, b.front ? 8 : 14, 0.02).pos;
      const out = new THREE.Vector3(s0.x, 0, s0.z).normalize();
      const n = Math.round(b.len / step);
      for (let i = 0; i < n; i++) {
        const k = i / n, drop = i * step;
        const p = s0.clone().addScaledVector(out, 0.05 + 0.22 * Math.sin(Math.min(1, k * 2.2) * Math.PI / 2));
        p.y -= drop;
        if (b.front) p.z += 0.12 * k;
        pts.push({ p, bead: b.front && i === n - 2 });
      }
    });
    const inst = new THREE.InstancedMesh(new THREE.SphereGeometry(r, 12, 10), m, pts.length);
    inst.castShadow = true;
    const M = new THREE.Matrix4();
    pts.forEach(({ p }, i) => { M.makeScale(1, 1.15, 1).setPosition(p); inst.setMatrixAt(i, M); });
    head.add(inst);
    pts.filter((x) => x.bead).forEach(({ p }) => mesh(new THREE.CylinderGeometry(0.085, 0.085, 0.09, 16), bead, head, { pos: [p.x, p.y, p.z] }));
  }
}

/* -------------------------------------------------------------- face */
function makeFace(spec, head, skinM) {
  const face = {};
  const white = mat("#fbfbff", 0.25), pupilM = mat("#2a1b14", 0.18), shine = new THREE.MeshBasicMaterial({ color: "#ffffff" });
  face.eyes = [-1, 1].map((s) => {
    const g = placeOn(new THREE.Group(), s * 21, 3, -0.03);
    head.add(g);
    const lid = new THREE.Group(); g.add(lid);
    mesh(new THREE.SphereGeometry(0.165, 32, 20), white, lid, { scale: [1, 1.12, 0.46], cast: false });
    const pupil = new THREE.Group(); pupil.position.z = 0.062; lid.add(pupil);
    mesh(new THREE.SphereGeometry(0.098, 24, 16), pupilM, pupil, { scale: [1, 1.08, 0.34], cast: false });
    mesh(new THREE.SphereGeometry(0.028, 12, 8), shine, pupil, { pos: [0.032, 0.042, 0.034], cast: false });
    return { g, lid, pupil };
  });
  const browM = mat(spec.hair, 0.6);
  face.brows = [-1, 1].map((s) => {
    const g = placeOn(new THREE.Group(), s * 21, 21, 0.012); head.add(g);
    mesh(new THREE.CapsuleGeometry(0.027, 0.15, 4, 8), browM, g, { rot: [0, 0, Math.PI / 2 + s * 0.08] });
    return g;
  });
  const nose = placeOn(new THREE.Group(), 0, -9, -0.03); head.add(nose);
  mesh(new THREE.SphereGeometry(0.085, 20, 14), mat(shade(spec.skin, 0.93), 0.5), nose, { scale: [1.1, 0.85, 0.95] });
  // mouths
  const mouthM = mat("#3c1a1d", 0.5);
  const smile = placeOn(new THREE.Group(), 0, -27, 0.004); head.add(smile);
  const curve = new THREE.QuadraticBezierCurve3(new THREE.Vector3(-0.16, 0.035, -0.012), new THREE.Vector3(0, -0.07, 0.012), new THREE.Vector3(0.16, 0.035, -0.012));
  mesh(new THREE.TubeGeometry(curve, 24, 0.024, 8), mouthM, smile, { cast: false });
  const grin = placeOn(new THREE.Group(), 0, -27, 0.0); head.add(grin);
  const gs = new THREE.Shape(); gs.moveTo(-0.2, 0.05); gs.quadraticCurveTo(0, 0.0, 0.2, 0.05); gs.quadraticCurveTo(0.16, -0.2, 0, -0.2); gs.quadraticCurveTo(-0.16, -0.2, -0.2, 0.05);
  mesh(new THREE.ExtrudeGeometry(gs, { depth: 0.03, bevelEnabled: false, curveSegments: 16 }), mouthM, grin, { pos: [0, 0, -0.012], cast: false });
  const ts = new THREE.Shape(); ts.moveTo(-0.16, 0.03); ts.quadraticCurveTo(0, -0.01, 0.16, 0.03); ts.lineTo(0.14, -0.035); ts.quadraticCurveTo(0, -0.06, -0.14, -0.035); ts.lineTo(-0.16, 0.03);
  mesh(new THREE.ExtrudeGeometry(ts, { depth: 0.01, bevelEnabled: false }), mat("#ffffff", 0.3), grin, { pos: [0, 0, 0.02], cast: false });
  const tg = new THREE.Shape(); tg.absellipse(0, -0.15, 0.1, 0.045, 0, Math.PI * 2);
  mesh(new THREE.ShapeGeometry(tg), mat("#e06a7a", 0.5), grin, { pos: [0, 0, 0.021], cast: false });
  face.smile = smile; face.grin = grin;
  // cheeks
  const blush = new THREE.MeshBasicMaterial({ color: "#ff7f96", transparent: true, opacity: spec.blush ?? 0.24, depthWrite: false });
  [-1, 1].forEach((s) => { const c = placeOn(new THREE.Group(), s * 37, -13, 0.008); head.add(c); mesh(new THREE.CircleGeometry(0.11, 28), blush, c, { cast: false }); });
  // ears
  [-1, 1].forEach((s) => {
    const e = placeOn(new THREE.Group(), s * 87, -2, -0.06); head.add(e);
    mesh(new THREE.SphereGeometry(0.17, 20, 14), skinM, e, { scale: [0.7, 1, 0.5] });
    if (spec.accessory === "earrings") {
      mesh(new THREE.TorusGeometry(0.075, 0.019, 10, 28), mat(spec.accessoryColour, 0.3, { metalness: 0.5 }), head,
        { pos: [s * 0.86, -0.3, 0.05], rot: [0, s * 0.5, 0] });
    }
  });
  const accM = mat(spec.accessoryColour || "#333333", 0.5);
  if (spec.accessory === "cap") {
    const c = hairCap(accM, head, 1.12, -0.22, 1.09);
    const brim = mesh(new THREE.CylinderGeometry(0.62, 0.62, 0.05, 32, 1, false, -Math.PI / 2, Math.PI), accM, head);
    brim.position.set(0, 0.6, 0.62); brim.rotation.x = 0.18;
  }
  if (spec.accessory === "headwrap") {
    const c = hairCap(accM, head, 1.3, -0.5, 1.14); c.scale.y *= 1.12;
    mesh(new THREE.SphereGeometry(0.2, 20, 14), accM, head, { pos: [0.18, 1.05, 0.42], scale: [1.3, 0.9, 1] });
  }
  if (spec.accessory === "headphones") {
    const band = mesh(new THREE.TorusGeometry(1.0, 0.055, 10, 48, Math.PI), accM, head);
    band.scale.set(HEAD.x * 1.1, HEAD.y * 1.12, 1); band.position.set(0, 0.02, -0.04);
    [-1, 1].forEach((s) => mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.16, 28), accM, head, { pos: [s * 0.93, -0.02, -0.04], rot: [0, 0, Math.PI / 2] }));
  }
  if (spec.accessory === "round_glasses") {
    const fm = mat(spec.accessoryColour || "#222222", 0.35);
    [-1, 1].forEach((s) => {
      const g = placeOn(new THREE.Group(), s * 21, 3, 0.09); head.add(g);
      mesh(new THREE.TorusGeometry(0.16, 0.022, 10, 36), fm, g);
      const arm = mesh(new THREE.BoxGeometry(0.028, 0.028, 0.9), fm, head, {});
      arm.position.set(s * 0.71, 0.07, 0.47); arm.rotation.y = -s * 0.39;
    });
    mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.12, 8), fm, head, { pos: [0, 0.07, 0.99], rot: [0, 0, Math.PI / 2] });
  }
  if (spec.accessory === "glasses") {
    const fm = mat(spec.accessoryColour, 0.35);
    const outer = roundedRect(0.38, 0.28, 0.08); outer.holes.push(roundedRect(0.31, 0.21, 0.055));
    const geo = new THREE.ExtrudeGeometry(outer, { depth: 0.03, bevelEnabled: false, curveSegments: 8 });
    [-1, 1].forEach((s) => {
      const g = placeOn(new THREE.Group(), s * 21, 3, 0.09); head.add(g);
      mesh(geo, fm, g, { pos: [0, 0, 0] });
      // the arm back to the ear
      const arm = mesh(new THREE.BoxGeometry(0.03, 0.03, 0.9), fm, head, {});
      arm.position.set(s * 0.71, 0.07, 0.47); arm.rotation.y = -s * 0.39;
    });
    mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.12, 8), fm, head, { pos: [0, 0.07, 0.99], rot: [0, 0, Math.PI / 2] });
  }
  return face;
}

/* ---------------------------------------------------------- the photo head */
// The picture is square: the head's width is about half of it, the top of the hair near its top, the face's centre
// about 40% of the way down, the neck fading out below the chin.
const PHOTO = { size: 2.45, up: 0.12 };
const textures = {};
function makePhotoHead(url, head) {
  const seg = 28, geo = new THREE.PlaneGeometry(PHOTO.size, PHOTO.size, seg, seg);
  const p = geo.attributes.position, half = PHOTO.size / 2;
  for (let i = 0; i < p.count; i++) {   // bulge the middle forward, like the front of a head
    const x = p.getX(i) / half, y = (p.getY(i) - PHOTO.up * 0.4) / half;
    p.setZ(i, 0.42 * Math.max(0, Math.cos(Math.min(1, Math.abs(x)) * Math.PI / 2)) * Math.max(0, Math.cos(Math.min(1, Math.abs(y)) * Math.PI / 2)));
  }
  geo.computeVertexNormals();
  const m = new THREE.MeshBasicMaterial({ transparent: true, alphaTest: 0.02, depthWrite: true, toneMapped: false });
  const tex = textures[url] || (textures[url] = new THREE.TextureLoader().load(url, (t) => { t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; t.needsUpdate = true; }));
  tex.colorSpace = THREE.SRGBColorSpace; m.map = tex;
  const face = new THREE.Mesh(geo, m);
  face.position.set(0, -PHOTO.up, 0.25);
  face.renderOrder = 2;
  head.add(face);
  return face;
}

/* ---------------------------------------------------------- whole body */
export function makeCompanion(spec) {
  const group = new THREE.Group();
  const body = new THREE.Group(); group.add(body);
  const skinM = mat(spec.skin, 0.55);
  const shirtM = mat(spec.colours[0], 0.75);
  const trimM = mat(spec.colours[1], 0.6);
  const prof = [[0.0, -1.9], [0.96, -1.9], [0.99, -1.0], [1.03, -0.2], [1.05, 0.28], [0.99, 0.56], [0.82, 0.74], [0.52, 0.86], [0.3, 0.9], [0.0, 0.91]].map(([r, y]) => new THREE.Vector2(r, y));
  mesh(new THREE.LatheGeometry(prof, 72), shirtM, body, { scale: [1, 1, 0.64] });
  mesh(new THREE.TorusGeometry(0.33, 0.05, 12, 48), trimM, body, { pos: [0, 0.89, 0.02], rot: [Math.PI / 2, 0, 0], scale: [1, 0.8, 1] });
  mesh(new THREE.CylinderGeometry(0.26, 0.3, 0.6, 24), skinM, body, { pos: [0, 1.12, 0] });

  const neck = new THREE.Group(); neck.position.set(0, 1.3, 0); body.add(neck);
  const head = new THREE.Group(); head.position.set(0, 0.86, 0.04); head.scale.setScalar(1.14); neck.add(head);
  let face, photo = null;
  if (spec.photo) {
    photo = makePhotoHead(spec.photo, head);
    face = { eyes: [], brows: [], smile: new THREE.Group(), grin: new THREE.Group() };
  } else {
    mesh(new THREE.SphereGeometry(1, 64, 48), skinM, head, { scale: [HEAD.x, HEAD.y, HEAD.z] });
    makeHair(spec, head);
    face = makeFace(spec, head, skinM);
  }

  // arms: shoulder -> elbow -> wrist -> hand
  const hands = {};
  const arms = [-1, 1].map((s) => {
    const shoulder = new THREE.Group(); shoulder.position.set(s * 1.02, 0.5, 0); body.add(shoulder);
    shoulder.rotation.order = "ZXY";
    mesh(new THREE.SphereGeometry(0.25, 20, 16), shirtM, shoulder);
    mesh(new THREE.CapsuleGeometry(0.23, 0.52, 6, 16), shirtM, shoulder, { pos: [0, -0.48, 0] });
    const elbow = new THREE.Group(); elbow.position.y = -0.98; shoulder.add(elbow);
    mesh(new THREE.SphereGeometry(0.19, 16, 12), skinM, elbow);
    mesh(new THREE.CapsuleGeometry(0.17, 0.56, 6, 16), skinM, elbow, { pos: [0, -0.45, 0] });
    const wrist = new THREE.Group(); wrist.position.y = -0.9; elbow.add(wrist);
    const hs = makeHands(skinM);
    const holder = new THREE.Group(); holder.scale.set(s * 0.9, 0.9, 0.9); wrist.add(holder);   // mirror for the other side
    Object.values(hs).forEach((h) => holder.add(h));
    return { s, shoulder, elbow, wrist, hands: hs };
  });

  group.traverse((o) => { if (o.isMesh) { o.castShadow = o.castShadow; } });

  // state: { yaw, pitch, roll, eyeX, eyeY, blink, mouth: 'smile'|'grin', brow, arms: [poseL, poseR], lean, breathe }
  function update(st) {
    body.rotation.y = st.yaw * 0.15;
    body.rotation.z = (st.lean || 0);
    body.scale.y = 1 + 0.006 * Math.sin(st.breathe || 0);
    neck.rotation.set(st.pitch * 0.35, st.yaw * 0.3, 0, "YXZ");
    if (photo) {
      // a photo can only turn so far before it looks flat: less turn, and a little nod while they speak
      const talk = st.talk || 0;
      head.rotation.set(st.pitch * 0.4 + talk * 0.05, st.yaw * 0.3, (st.roll || 0) * 0.8, "YXZ");
      photo.scale.set(1, 1 + talk * 0.012, 1);
    } else head.rotation.set(st.pitch * 0.65, st.yaw * 0.55, st.roll || 0, "YXZ");
    face.eyes.forEach((e) => {
      e.pupil.position.x = THREE.MathUtils.clamp(st.eyeX, -1, 1) * 0.058;
      e.pupil.position.y = THREE.MathUtils.clamp(st.eyeY, -1, 1) * 0.05;
      e.lid.scale.y = Math.max(0.06, 1 - st.blink);
    });
    face.brows.forEach((b, i) => { b.position.y = surf(0, 21).pos.y + (st.brow || 0) * 0.06; });
    const talk = st.talk || 0;   // 0..1, how open the mouth is while speaking
    face.smile.visible = st.mouth !== "grin" && talk < 0.08;
    face.grin.visible = st.mouth === "grin" || talk >= 0.08;
    face.grin.scale.set(1, talk >= 0.08 ? 0.3 + 0.7 * talk : 1, 1);
    arms.forEach((a, i) => {
      const p = st.arms[i];   // pose in right-arm terms; mirrored for the left
      a.shoulder.rotation.set(p.sx || 0, a.s * (p.sy || 0), a.s * (p.sz || 0), "ZXY");
      a.elbow.rotation.set(p.ex || 0, 0, a.s * (p.ez || 0));
      a.wrist.rotation.set(p.wx || 0, a.s * (p.wy || 0), a.s * (p.wz || 0));
      for (const k in a.hands) a.hands[k].visible = k === p.hand;
    });
  }
  return { group, update, head };
}
