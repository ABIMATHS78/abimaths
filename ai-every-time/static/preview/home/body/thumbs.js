// The authored thumbs-up (Rocketbox has no such take). Built at load time, for the skeleton it is given, as a
// THREE.AnimationClip baked at 30 fps from timed keys:
//   - the right wrist follows keyed targets (anticipation, rise, overshoot, settle, a small pump, hold, fall with a slight
//     follow-through past the rest, settle), solved with two-bone IK; the targets ride on the chest, so the body's own
//     movement carries the hand;
//   - the hand turns into the thumbs-up as it rises; the fingers close into a fist and the thumb straightens and points up;
//   - additive layers: the right shoulder lifts and comes forward, the chest turns a little toward the left and leans into
//     the pump, the head lifts on the anticipation, nods with the pump and tilts a little toward the hand.
// The left-hand and two-hand versions mirror the right hand's pose through the body's middle plane (sides: "R", "L", "LR").
// apply(time, weight, phase): "body" overrides the raised arm(s) and fingers (slerp by weight) and adds the shoulder and spine
// layers; "head" adds the head layer (after the motion's head stabilisation, so it is not damped).
import * as THREE from "three";
import { makeArm, solveArm, aimBone, limbPole } from "./ik.js";

const FPS = 30;
// Keys (round 2, for the bust framing: every reaction reads in a head-and-shoulders view). Wrist keys are cm from the right
// shoulder for a 49.3 cm arm (x: toward the body's left, y: up, z: forward); "rest+" is an offset from the hanging rest; null
// the rest. With polar, the reach and the direction are splined apart (the elbow bends and straightens smoothly).
// The thumbs-up: one smooth arc up to beside the shoulder (thumb tip at chin height, hand 20-30 cm to the side of the face
// centre and a little forward), a settle under 2 deg, a held pose with life (a slow drift with the breath, a small thumb
// press), one smooth arc back down. The left and two-hand versions mirror it.
export const THUMB = {
  duration: 2.5, holdAt: 1.0, name: "thumb", polar: true,
  wrist: [
    [0.0, null], [0.1, "rest+", 0.4, 0.6, -1.4], [0.62, -2.5, 4.0, 18.0], [1.12, -2.6, 4.7, 18.3], [1.5, -2.4, 4.2, 17.9],
    [1.66, -2.6, 3.4, 18.0], [2.38, null], [2.5, null],
  ],
  arcs: [
    { t: [0.1, 0.62], over: 2.5, pts: [["rest+", 0.4, 0.6, -1.4], [-8.0, -30.0, 19.0], [-5.6, -12.5, 22.2], [-2.5, 4.0, 18.0]] },
    { t: [1.66, 2.38], thLinear: true, pts: [[-2.6, 3.4, 18.0], [-6.5, -18.5, 17.5], [-7.0, -38.0, 10.0], null] },
  ],
  // r4: the hand beside the shoulder (4 cm outward and 3 cm higher than round 3: it read as chest level), and the fist
  // stays closed until the hand is nearly down (the thumb folds first): opening it on the way down showed an index finger
  // pointing
  // the hand's turn into the thumbs-up (0..1), the fist (0..1), the thumb (0..1; the dip at 1.15 s is the press)
  turn: [[0, 0], [0.12, 0], [0.32, 0.5], [0.5, 0.94], [0.6, 1], [1.66, 1], [1.9, 0.55], [2.18, 0.08], [2.4, 0], [2.5, 0]],
  fist: [[0, 0], [0.14, 0.04], [0.32, 0.62], [0.46, 1], [2.05, 1], [2.3, 0.45], [2.45, 0.05], [2.5, 0]],
  thumb: [[0, 0], [0.22, 0.12], [0.42, 0.82], [0.52, 1], [1.02, 1], [1.16, 0.84], [1.3, 1], [1.68, 1], [1.94, 0.3], [2.25, 0], [2.5, 0]],
  // the fist tips toward the viewer (deg): trailing a little on the rise, a soft tip with the press
  tip: [[0, 0], [0.3, 6], [0.52, 1.5], [0.62, -1.2], [0.76, 0], [1.0, 0], [1.16, 3], [1.34, 0], [2.5, 0]],
  // the shoulder: lift and forward (deg)
  lift: [[0, 0], [0.1, -0.8], [0.5, 4.5], [0.62, 5], [0.8, 4.4], [1.2, 4.8], [1.62, 4.3], [2.0, 1.2], [2.3, -0.3], [2.5, 0]],
  fwd: [[0, 0], [0.1, -0.8], [0.5, 4], [0.8, 4.5], [1.62, 4.2], [2.05, 0.8], [2.4, 0], [2.5, 0]],
  // chest: turn toward the body's other side (brings the raised shoulder forward) and lean forward (deg)
  turnChest: [[0, 0], [0.1, -0.6], [0.5, 2.6], [0.8, 3], [1.62, 2.8], [2.05, 0.4], [2.35, -0.2], [2.5, 0]],
  lean: [[0, 0], [0.1, 0.6], [0.36, -0.4], [0.6, 0.8], [1.16, 1.4], [1.4, 0.8], [1.62, 0.7], [2.1, 0], [2.5, 0]],
  // head: nod (deg, + down) and tilt toward the hand (deg)
  nod: [[0, 0], [0.1, -1.6], [0.48, 0.8], [0.66, 0], [1.16, 3.2], [1.4, 0.4], [1.62, 0.6], [2.0, -0.4], [2.3, 0], [2.5, 0]],
  tilt: [[0, 0], [0.5, 2.5], [0.9, 4], [1.62, 3.6], [2.2, 0.5], [2.5, 0]],
  // the elbow's direction from the shoulder when the hand is up (x, y, z), blended in by "turn"
  pole: [-0.5, -1, -0.12],
  // the hand when up, in the body's axes: the knuckles (toward the viewer and the body's middle), blended with the forearm's
  // own direction by handMix (a straighter wrist), and the thumb side (up)
  knuckles: [0.42, 0.08, 0.9], thumbSide: [0.12, 1, -0.12], handMix: 0.6,
  // the thumb's bones when up, in the hand's axes (x: to the fingers, y: palm side, z: thumb side)
  thumbDirs: [[0.62, -0.1, 0.78], [-0.02, -0.14, 0.99], [-0.14, -0.16, 0.98]],
  // the fist: extra bend at the knuckles, then the middle and end joints (deg), index to little finger
  mcp: [64, 70, 74, 78], pip: [96, 102, 102, 98], dip: [56, 62, 62, 58],
};

// The hello: the hand comes straight up to beside the head (palm to the viewer, about eye level, outside the head outline)
// within about 0.5 s, waves from the forearm and the wrist for about 2 s (wave: the forearm swings the wrist dx cm to each
// side about the elbow, centred bias cm toward the body's left, so outward for the right hand; the hand flaps flap deg about
// the palm's normal, lag rad behind, centred flapBias deg outward), and comes straight down along the
// side, the elbow pointing down and back. hand "open": the fingers straighten with a small spread (spread deg, index to
// little finger; pip/dip deg), the thumb along thumbDirs.
export const HELLO = {
  duration: 3.5, holdAt: 1.4, name: "hello", polar: true, hand: "open",
  wrist: [
    [0.0, null], [0.08, null], [0.55, -7.5, 12.4, 6.0], [1.4, -7.5, 12.6, 6.0], [2.52, -7.6, 12.0, 6.1], [3.36, null], [3.5, null],
  ],
  arcs: [
    { t: [0.08, 0.55], over: 2.5, thLinear: true, pts: [null, [-8.0, -38.0, 20.0], [-10.0, -8.0, 29.6], [-7.5, 12.4, 6.0]] },
    { t: [2.52, 3.36], ease: 3, pts: [[-7.6, 12.0, 6.1], [-9.0, -4.0, 14.0], [-9.0, -28.0, 12.0], [-7.0, -44.0, 5.0], null] },
  ],
  wave: { from: 0.42, to: 2.62, f: 2.0, rampIn: 0.3, rampOut: 0.24, dx: 4.5, bias: -2.2, flap: 14, flapBias: 5, lag: 0.9 },
  // turn: the pole (elbow) from rest to up; handTurn: the hand's own turn (gentler at the start, round 2's timing)
  turn: [[0, 0], [0.04, 0.02], [0.16, 0.3], [0.3, 0.68], [0.46, 0.94], [0.6, 1], [2.52, 1], [2.8, 0.9], [3.05, 0.45], [3.3, 0], [3.5, 0]],
  handTurn: [[0, 0], [0.06, 0], [0.24, 0.5], [0.4, 0.92], [0.5, 1], [2.52, 1], [2.72, 0.6], [2.95, 0.18], [3.2, 0], [3.5, 0]],
  fist: [[0, 0], [0.12, 0.05], [0.3, 0.6], [0.44, 1], [2.6, 1], [2.86, 0.45], [3.1, 0.05], [3.3, 0], [3.45, 0]],
  thumb: [[0, 0], [0.12, 0.05], [0.3, 0.6], [0.44, 1], [2.6, 1], [2.86, 0.45], [3.1, 0.05], [3.3, 0], [3.45, 0]],
  tip: [[0, 0], [3.45, 0]],
  lift: [[0, 0], [0.08, -0.6], [0.42, 5.5], [0.56, 6], [2.5, 5.6], [2.8, 3], [3.1, 0.3], [3.3, 0], [3.45, 0]],
  fwd: [[0, 0], [0.42, 2], [2.5, 2], [2.9, 0.5], [3.3, 0], [3.45, 0]],
  turnChest: [[0, 0], [0.42, 1.5], [2.5, 1.5], [3.0, 0.2], [3.3, 0], [3.45, 0]],
  lean: [[0, 0], [0.1, 0.5], [0.42, -1.2], [0.7, -0.6], [2.5, -0.6], [3.0, 0.3], [3.3, 0], [3.45, 0]],
  // head: a small "hi" lift and nod, then tilts a little toward the hand
  nod: [[0, 0], [0.12, -1.4], [0.42, -2.6], [0.66, 1.6], [0.92, -0.4], [2.5, -0.6], [2.9, 0.4], [3.3, 0], [3.45, 0]],
  tilt: [[0, 0], [0.5, 2], [1.0, 3.5], [2.5, 3.2], [3.1, 0.4], [3.45, 0]],
  pole: [-0.25, -0.75, 0.6], poleSlerp: true,
  // the hand when up: the fingers up and a little outward, the thumb side toward the body's middle (palm to the viewer)
  knuckles: [-0.16, 1, 0.04], thumbSide: [1, 0.1, 0.05], handMix: 0.8,
  thumbDirs: [[0.64, 0.24, 0.73], [0.86, 0.1, 0.5], [0.93, 0.04, 0.36]],
  spread: [-6, -1, 3, 8], pip: [10, 14, 18, 24], dip: [6, 9, 12, 16], curl: [4, 7, 10, 14],
};

// The cheer: both fists shoot up beside the head (fist tops a little above the crown), pump about three times at 1.8 Hz
// (the fist travels about 12 cm down and forward and back, the elbow flexes about 18 deg; the shoulders, chest, hips and
// head bob with each pump), then come down in one smooth arc, the elbows straightening as the arms lower (no flex pose).
// The left arm lags the right by lagL (s). palm: the palm's direction when up (body axes, right hand), with the wrist
// straight along the forearm; thumbDirs: the thumb wrapped over the fist.
export const CHEER = {
  duration: 3.65, holdAt: 0.62, lagL: 1 / 30, name: "cheer", polar: true,
  wrist: [
    [0.0, null], [0.1, "rest+", -0.4, 0.6, -2.0], [0.62, -6.5, 30.6, 10.4],
    [0.97, -6.9, 23.6, 14.0], [1.25, -6.5, 31.0, 10.0], [1.52, -6.9, 23.6, 14.0], [1.8, -6.5, 31.2, 10.0],
    [2.07, -6.9, 23.8, 13.8], [2.35, -6.5, 30.6, 10.4], [2.5, -6.6, 30.2, 10.6], [3.5, null], [3.65, null],
  ],
  arcs: [
    { t: [0.1, 0.62], over: 2.5, pts: [["rest+", -0.4, 0.6, -2.0], [-10.0, -38.0, 24.0], [-12.0, -6.0, 36.0], [-8.5, 19.0, 26.0], [-6.5, 30.6, 10.4]] },
    { t: [2.5, 3.5], ease: 3, thLinear: true, pts: [[-6.6, 30.2, 10.6], [-18.0, -8.0, 37.0], [-13.0, -42.0, 18.0], null] },
  ],
  turn: [[0.0, 0], [0.1, 0], [0.2, 0.3], [0.3, 0.7], [0.42, 0.95], [0.54, 1], [2.5, 1], [2.75, 0.55], [3.0, 0.12], [3.3, 0], [3.6, 0]],
  fist: [[0.0, 0], [0.13, 0.05], [0.32, 0.7], [0.44, 1], [2.55, 1], [2.92, 0.4], [3.2, 0.05], [3.4, 0], [3.6, 0]],
  thumb: [[0.0, 0], [0.18, 0.1], [0.36, 0.75], [0.48, 1], [2.55, 1], [2.92, 0.3], [3.2, 0], [3.6, 0]],
  // the fist snaps toward the viewer at the bottom of each pump (deg, about the palm's normal)
  tip: [[0.0, 0], [0.36, 5], [0.54, -3], [0.7, 0], [0.97, 5], [1.25, -2], [1.52, 5], [1.8, -2], [2.07, 5], [2.35, -1.5], [2.5, 0], [3.6, 0]],
  // shoulders lift with the arms and drop a little with each pump (deg), and come a little forward
  lift: [[0.0, 0], [0.1, -1], [0.5, 12], [0.7, 11.2], [0.97, 6], [1.25, 12], [1.52, 6], [1.8, 12], [2.07, 6.2], [2.35, 11.2], [2.5, 10], [2.95, 2.2], [3.3, -0.3], [3.6, 0]],
  fwd: [[0.0, 0], [0.1, -1], [0.5, 3], [2.5, 3], [2.95, 0.4], [3.35, 0], [3.6, 0]],
  turnChest: [[0.0, 0], [3.6, 0]],
  // chest: a dip on the anticipation, opens back with the fists going up, leans into each pump (deg, + forward)
  lean: [[0.0, 0], [0.1, 2], [0.5, -4], [0.7, -3.4], [0.97, 0.4], [1.25, -3.4], [1.52, 0.4], [1.8, -3.4], [2.07, 0.4], [2.35, -3.2], [2.5, -2.8], [2.95, 0.6], [3.3, 0], [3.6, 0]],
  // head: lifts with the joy (deg, + down), a small nod with each pump
  nod: [[0.0, 0], [0.16, 0.8], [0.54, -5], [0.7, -4], [0.97, 0.6], [1.25, -4], [1.52, 0.6], [1.8, -4], [2.07, 0.6], [2.35, -3.6], [2.5, -3], [2.95, 0.6], [3.3, 0], [3.6, 0]],
  tilt: [[0.0, 0], [3.6, 0]],
  pole: [-0.88, -0.42, -0.2],
  palm: [0.55, 0.05, 0.83],
  thumbDirs: [[0.72, 0.32, 0.62], [0.5, 0.72, -0.1], [0.12, 0.62, -0.78]],
  mcp: [78, 82, 86, 90], pip: [100, 104, 104, 100], dip: [60, 64, 64, 60],
};

// Cubic through timed keys with auto-clamped tangents (as in an animation package): Catmull-Rom tangents, flat at the
// ends, at a key where a channel turns or holds, and limited so a segment never overshoots its keys (Fritsch-Carlson).
// C1 in value; an overshoot is always an explicit key.
export function spline(keys, t, flat = null) {
  const n = keys.length;
  if (t <= keys[0][0]) return keys[0].slice(1);
  if (t >= keys[n - 1][0]) return keys[n - 1].slice(1);
  let i = 0;
  while (i < n - 2 && t > keys[i + 1][0]) i++;
  const k0 = keys[i], k1 = keys[i + 1], t0 = k0[0], t1 = k1[0], h = t1 - t0, s = (t - t0) / h;
  const tan = (j) => {
    if (j <= 0 || j >= n - 1 || (flat && flat.includes(keys[j][0]))) return keys[0].slice(1).map(() => 0);
    const a = keys[j - 1], k = keys[j], b = keys[j + 1];
    return a.slice(1).map((v, c) => {
      const dl = (k[c + 1] - v) / (k[0] - a[0]), dr = (b[c + 1] - k[c + 1]) / (b[0] - k[0]);
      if (dl * dr <= 0) return 0;
      const m = (b[c + 1] - v) / (b[0] - a[0]);
      return Math.sign(m) * Math.min(Math.abs(m), 3 * Math.min(Math.abs(dl), Math.abs(dr)));
    });
  };
  const m0 = tan(i), m1 = tan(i + 1);
  const h00 = 2 * s ** 3 - 3 * s * s + 1, h10 = s ** 3 - 2 * s * s + s, h01 = -2 * s ** 3 + 3 * s * s, h11 = s ** 3 - s * s;
  return k0.slice(1).map((v, c) => h00 * v + h10 * h * m0[c] + h01 * k1[c + 1] + h11 * h * m1[c]);
}
export const sp1 = (keys, t) => spline(keys, t)[0];
const D2R = Math.PI / 180;

// sides: "R" (the right hand), "L" (the left hand: the right-hand pose mirrored through the body's middle plane) or "LR"
// (both hands; the chest does not turn and the head does not tilt).
export function buildThumb(obj, neutral, gender, K = THUMB, sides = "R") {
  const bones = {};
  obj.traverse((o) => { if (o.isBone) bones[o.name] = o; });
  const setNeutral = () => {
    for (const [n, b] of Object.entries(bones)) { const s = neutral[n]; if (s) { b.quaternion.copy(s.q); b.position.copy(s.p); } }
    obj.updateMatrixWorld(true);
  };
  setNeutral();
  const arm = makeArm(obj, "R");
  const scale = (arm.a + arm.b) / 49.29;
  const S0 = arm.ua.getWorldPosition(new THREE.Vector3());
  const W0 = arm.hd.getWorldPosition(new THREE.Vector3());
  const rest = W0.clone().sub(S0).divideScalar(scale);
  const sp2 = bones.Bip01_Spine2;
  const sp2W0 = sp2.matrixWorld.clone(), sp2Inv0 = sp2W0.clone().invert();
  // the elbow's direction at rest from the upper arm's own frame (the rest arm is nearly straight, so the elbow's position
  // would make a poor pole), turning toward K.pole as the hand comes up
  const poleRest = limbPole(arm), poleUp = new THREE.Vector3(...K.pole).normalize();
  const _qpFull = new THREE.Quaternion().setFromUnitVectors(poleRest.clone().normalize(), poleUp), _qp = new THREE.Quaternion();
  const chain = (S) => [`Bip01_${S}_UpperArm`, `Bip01_${S}_Forearm`, `Bip01_${S}_Hand`, `Bip01_${S}_Finger0`, `Bip01_${S}_Finger01`, `Bip01_${S}_Finger02`,
    ...[1, 2, 3, 4].flatMap((i) => [`Bip01_${S}_Finger${i}`, `Bip01_${S}_Finger${i}1`, `Bip01_${S}_Finger${i}2`])].filter((n) => bones[n]);
  const fingers = [1, 2, 3, 4].map((i) => [`Bip01_R_Finger${i}`, `Bip01_R_Finger${i}1`, `Bip01_R_Finger${i}2`]);
  const thumbNames = ["Bip01_R_Finger0", "Bip01_R_Finger01", "Bip01_R_Finger02"];
  const chainR = chain("R"), chainL = chain("L");
  const Zq = (deg) => new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), deg * D2R);
  // mirror a world rotation through the body's middle plane (x -> -x)
  const mir = (q) => new THREE.Quaternion(q.x, -q.y, -q.z, q.w);
  const wq = (n) => bones[n].getWorldQuaternion(new THREE.Quaternion());
  // per left bone: the constant local offset between the mirrored right bone and the left bone (neutral pose)
  const C = {};
  chainR.forEach((n, i) => { C[chainL[i]] = mir(wq(n)).invert().multiply(wq(chainL[i])); });

  // wrist target (world, for the neutral chest), as the keys give it
  const conv = (k) => k === null ? [rest.x, rest.y, rest.z] : k[0] === "rest+" ? [rest.x + k[1], rest.y + k[2], rest.z + k[3]] : k;
  // arcs (K.arcs): over [t0, t1] the wrist moves along one smooth path through pts (Catmull-Rom, at a constant speed along
  // it) with an ease-in-out progress (smootherstep: no jolt at either end), so the speed rises and falls once (no slow-down
  // and re-start between keys); over > 0 overshoots the end a little along the path and settles back
  // (e(u) = smootherstep + over u^3 (1-u)^2; over 2.5: about 1 % of the arc, under 2 deg); ease 3: a cubic smoothstep
  // instead (a lower top speed, for the long way down)
  const a0 = arm.a / scale, b0 = arm.b / scale;
  const thOf = (r) => Math.acos(Math.max(-1, Math.min(1, (a0 * a0 + b0 * b0 - Math.min(r, a0 + b0 - 0.4) ** 2) / (2 * a0 * b0))));
  const arcs = (K.arcs || []).map((a) => {
    // the path in polar form: the direction from the shoulder and the elbow's angle, each a Catmull-Rom curve through the
    // points' (a Cartesian curve would cut inside between points around the shoulder and fold the elbow in between); the
    // progress is measured in the direction's turn and the elbow's angle together
    const P = a.pts.map((k) => new THREE.Vector3(...conv(k))), n = P.length, S = [], L = [0];
    const D = P.map((p) => p.clone().normalize()), TH = P.map((p) => thOf(p.length()));
    const cr = (A, i, u, f) => {
      const g = (j) => j < 0 ? f(2, A[0], A[1]) : j > n - 1 ? f(2, A[n - 1], A[n - 2]) : A[j];
      return [[g(i - 1), -u * u * u + 2 * u * u - u], [g(i), 3 * u * u * u - 5 * u * u + 2], [g(i + 1), -3 * u * u * u + 4 * u * u + u], [g(i + 2), u * u * u - u * u]];
    };
    for (let j = 0; j <= 240; j++) {
      const x = j / 240 * (n - 1), i = Math.min(n - 2, Math.floor(x)), u = x - i;
      const dir = new THREE.Vector3();
      for (const [q, c] of cr(D, i, u, (k, p, o) => p.clone().multiplyScalar(k).sub(o).normalize())) dir.addScaledVector(q, c / 2);
      dir.normalize();
      let th = 0; for (const [q, c] of cr(TH, i, u, (k, p, o) => k * p - o)) th += q * c / 2;
      th = Math.max(0.3, Math.min(3.0, th));
      S.push({ dir, th });
    }
    // thLinear: the elbow's angle goes evenly with the direction's turn from the first point's to the last's (for a path
    // where it only bends or only straightens)
    if (a.thLinear) {
      const Ld = [0]; for (let j = 1; j <= 240; j++) Ld.push(Ld[j - 1] + S[j].dir.angleTo(S[j - 1].dir));
      for (let j = 0; j <= 240; j++) S[j].th = TH[0] + (TH[n - 1] - TH[0]) * Ld[j] / Ld[240];
    }
    for (let j = 1; j <= 240; j++) L.push(L[j - 1] + Math.hypot(S[j].dir.angleTo(S[j - 1].dir), 0.6 * (S[j].th - S[j - 1].th)));
    const tot = L[240];
    return { t0: a.t[0], t1: a.t[1], over: a.over || 0, ease: a.ease, S, L, tot, p0: P[0], p1: P[n - 1] };
  });
  const arcAt = (a, t) => {
    const u = (t - a.t0) / (a.t1 - a.t0);
    const e = (a.ease === 3 ? u * u * (3 - 2 * u) : u * u * u * (10 - 15 * u + 6 * u * u)) + a.over * u * u * u * (1 - u) * (1 - u);
    const d = e * a.tot;
    let j = 1; while (j < 240 && a.L[j] < d) j++;
    const f = (d - a.L[j - 1]) / Math.max(1e-9, a.L[j] - a.L[j - 1]);   // > 1 past the end: extrapolated
    const A = a.S[j - 1], B = a.S[j], dir = A.dir.clone().lerp(B.dir, f).normalize(), th = A.th + (B.th - A.th) * f;
    return dir.multiplyScalar(Math.sqrt(a0 * a0 + b0 * b0 - 2 * a0 * b0 * Math.cos(th))).toArray();
  };
  const inArc = (t) => arcs.some((a) => t > a.t0 + 1e-9 && t < a.t1 - 1e-9);
  const wristKeys = K.wrist.filter((k) => !inArc(k[0])).map((k) => [k[0], ...conv(k[1] === null ? null : k.slice(1))]);
  for (const a of arcs) for (const [tt, pp] of [[a.t0, a.p0], [a.t1, a.p1]]) {
    const i = wristKeys.findIndex((k) => Math.abs(k[0] - tt) < 1e-9);
    if (i >= 0) wristKeys[i] = [tt, ...pp.toArray()]; else wristKeys.push([tt, ...pp.toArray()]);
  }
  wristKeys.sort((a, b) => a[0] - b[0]);
  const flat = arcs.flatMap((a) => [a.t0, a.t1]);
  // polar: the reach (shoulder to wrist) and the direction are splined apart, so the elbow bends and straightens smoothly
  // (a per-axis spline can wobble the reach between keys)
  const polarKeys = K.polar ? wristKeys.map(([t, x, y, z]) => { const d = Math.hypot(x, y, z); return [t, x / d, y / d, z / d, d]; }) : null;
  const wristAt = (t) => {
    for (const a of arcs) if (t > a.t0 && t < a.t1) return arcAt(a, t);
    if (!polarKeys) return spline(wristKeys, t, flat);
    const [x, y, z, d] = spline(polarKeys, t, flat), l = Math.hypot(x, y, z) || 1;
    return [x / l * d, y / l * d, z / l * d];
  };

  // ---- the pose with the hand up: hand, thumb and fist rotations (local) ------------------------------------------
  const hold = {};
  {
    const P = new THREE.Vector3(...wristAt(K.holdAt ?? 1.6)).multiplyScalar(scale).add(S0);
    let handW;
    if (K.palm) {
      // a straight wrist: the knuckles continue the forearm, the palm turned toward K.palm
      solveArm(arm, P, poleUp, null);
      const xk = arm.hd.getWorldPosition(new THREE.Vector3()).sub(arm.fa.getWorldPosition(new THREE.Vector3())).normalize();
      const y = new THREE.Vector3(...K.palm).normalize(); y.addScaledVector(xk, -y.dot(xk)).normalize();
      const z = new THREE.Vector3().crossVectors(xk, y).normalize();
      handW = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(xk, y, z));
    } else {
      const xk = new THREE.Vector3(...K.knuckles).normalize(), zt = new THREE.Vector3(...K.thumbSide).normalize();
      if (K.handMix != null) {
        // the knuckles partly along the forearm (a straighter wrist)
        solveArm(arm, P, poleUp, null);
        const fd = arm.hd.getWorldPosition(new THREE.Vector3()).sub(arm.fa.getWorldPosition(new THREE.Vector3())).normalize();
        xk.lerp(fd, 1 - K.handMix).normalize();
      }
      zt.addScaledVector(xk, -zt.dot(xk)).normalize();
      const y = new THREE.Vector3().crossVectors(zt, xk).normalize();     // palm normal (Y = Z x X)
      const z = new THREE.Vector3().crossVectors(xk, y).normalize();
      handW = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(xk, y, z));
    }
    solveArm(arm, P, poleUp, handW);
    hold.hand = arm.hd.quaternion.clone();
    // thumb: aim each bone along its direction in the hand's axes
    const hq = arm.hd.getWorldQuaternion(new THREE.Quaternion());
    thumbNames.forEach((n, i) => aimBone(bones[n], new THREE.Vector3(...K.thumbDirs[i]).normalize().applyQuaternion(hq)));
    thumbNames.forEach((n) => { hold[n] = bones[n].quaternion.clone(); });
    if (K.hand === "open") {
      // open: each finger straight out along the hand with a small spread (about the palm's normal) and a slight bend
      const hx = new THREE.Vector3(1, 0, 0), hy = new THREE.Vector3(0, 1, 0), hz = new THREE.Vector3(0, 0, 1);
      fingers.forEach(([m, p, d], i) => {
        const dir = hx.clone().applyAxisAngle(hy, K.spread[i] * D2R).applyAxisAngle(hz, (K.curl ? K.curl[i] : 4) * D2R).applyQuaternion(hq);
        aimBone(bones[m], dir); hold[m] = bones[m].quaternion.clone();
        hold[p] = Zq(K.pip[i]); hold[d] = Zq(K.dip[i]);
      });
    } else {
      // fist
      fingers.forEach(([m, p, d], i) => {
        hold[m] = neutral[m].q.clone().multiply(Zq(K.mcp[i]));
        hold[p] = Zq(K.pip[i]); hold[d] = Zq(K.dip[i]);
      });
    }
    setNeutral();
  }

  // ---- bake --------------------------------------------------------------------------------------------------------
  const N = Math.round(K.duration * FPS) + 1, times = new Float32Array(N);
  const tracks = {};
  const rec = (name, q, i) => { (tracks[name] = tracks[name] || new Float32Array(N * 4)).set([q.x, q.y, q.z, q.w], i * 4); };
  const UP = new THREE.Vector3(0, 1, 0), RIGHT = new THREE.Vector3(1, 0, 0), FWD = new THREE.Vector3(0, 0, 1);
  const wq0 = {};
  for (const n of ["Bip01_R_Clavicle", "Bip01_L_Clavicle", "Bip01_Spine1", "Bip01_Spine2", "Bip01_Head"]) wq0[n] = wq(n);
  // a world rotation, as a local delta for a bone in the neutral pose
  const delta = (name, qw) => wq0[name].clone().invert().multiply(qw).multiply(wq0[name]);
  const qAx = (ax, deg) => new THREE.Quaternion().setFromAxisAngle(ax, deg * D2R);
  const P = new THREE.Vector3(), pole = new THREE.Vector3(), _qt = new THREE.Quaternion();
  const nHandInv = neutral.Bip01_R_Hand.q.clone().invert(), _qc = new THREE.Quaternion();
  const sp2Q0inv = sp2.getWorldQuaternion(new THREE.Quaternion()).invert();
  // the wave (K.wave): the wrist swings sideways (cm) about the elbow and the hand flaps (deg), under a smooth envelope
  const waveAt = (t) => {
    const W = K.wave; if (!W || t <= W.from || t >= W.to) return null;
    const sm = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
    const env = sm((t - W.from) / W.rampIn) * sm((W.to - t) / W.rampOut), ph = 2 * Math.PI * W.f * (t - W.from);
    return { dx: env * (W.dx * Math.sin(ph) + (W.bias || 0)), flap: env * (W.flap * Math.sin(ph - W.lag) + (W.flapBias || 0)) };
  };
  let maxMiss = 0, maxReach = 0;
  const _s = new THREE.Vector3();
  const hasR = sides.includes("R"), hasL = sides.includes("L");
  // the chest turns toward the raised hand's other side and the head tilts toward the hand (mirrored for the left hand;
  // neither with both hands)
  const turnSign = hasR && hasL ? 0 : hasR ? 1 : -1;
  // the right arm's pose at time t, for a chest turned by sgn (1: as for the right hand alone)
  const poseR = (t, sgn) => {
    setNeutral();
    const dClR = delta("Bip01_R_Clavicle", qAx(FWD, -sp1(K.lift, t)).multiply(qAx(UP, sp1(K.fwd, t))));
    const ch = sp1(K.turnChest, t) * sgn, le = sp1(K.lean, t);
    const dS1 = delta("Bip01_Spine1", qAx(UP, ch * 0.4).multiply(qAx(RIGHT, le * 0.4)));
    const dS2 = delta("Bip01_Spine2", qAx(UP, ch * 0.6).multiply(qAx(RIGHT, le * 0.6)));
    bones.Bip01_Spine1.quaternion.multiply(dS1); bones.Bip01_Spine2.quaternion.multiply(dS2); bones.Bip01_R_Clavicle.quaternion.multiply(dClR);
    obj.updateMatrixWorld(true);
    // the wrist target rides on the chest
    P.set(...wristAt(t));
    const wv = waveAt(t);
    if (wv) { P.x += wv.dx; P.y -= wv.dx * wv.dx / 46; }
    // from the shoulder where it is now (the lift moves it), turned with the chest: the reach (so the elbow's angle) is
    // exactly the keys' and the hand rides on the body
    sp2.getWorldQuaternion(_qc).multiply(sp2Q0inv);
    P.multiplyScalar(scale).applyQuaternion(_qc).add(arm.ua.getWorldPosition(_s));
    const r = Math.min(1, Math.max(0, sp1(K.turn, t)));
    // poleSlerp: turn the pole by angle (a forward pole and the backward rest pole would swing fast through the middle)
    if (K.poleSlerp) pole.copy(poleRest).applyQuaternion(_qp.identity().slerp(_qpFull, r));
    else pole.copy(poleRest).lerp(poleUp, r).normalize();
    maxMiss = Math.max(maxMiss, solveArm(arm, P, pole, null, 0.8));
    maxReach = Math.max(maxReach, P.distanceTo(arm.ua.getWorldPosition(_s)) / (arm.a + arm.b));
    // hand: turn from its rest toward the thumbs-up, plus the tip
    const tip = sp1(K.tip, t) + (wv ? wv.flap : 0);
    const rh = K.handTurn ? Math.min(1, Math.max(0, sp1(K.handTurn, t))) : r;
    arm.hd.quaternion.copy(neutral.Bip01_R_Hand.q).slerp(hold.hand, rh).multiply(qAx(new THREE.Vector3(0, 1, 0), tip));
    // the forearm takes a share (K.twist) of the hand's turn about the forearm (pronation is along the forearm, not all
    // at the wrist): the hand keeps its orientation in the world
    {
      const D = _qt.copy(arm.hd.quaternion).multiply(nHandInv), l = Math.hypot(D.x, D.w) || 1;
      const ang = 2 * Math.atan2(D.x / l, D.w / l) * (K.twist ?? 0.5);
      arm.fa.quaternion.multiply(qAx(RIGHT, ang)); arm.hd.quaternion.premultiply(qAx(RIGHT, -ang));
    }
    const c = Math.min(1, Math.max(0, sp1(K.fist, t))), th = Math.min(1, Math.max(0, sp1(K.thumb, t)));
    for (const f of fingers) for (const n of f) bones[n].quaternion.copy(neutral[n].q).slerp(hold[n], c);
    for (const n of thumbNames) bones[n].quaternion.copy(neutral[n].q).slerp(hold[n], th);
    obj.updateMatrixWorld(true);
    return { dClR, dS1, dS2 };
  };
  for (let i = 0; i < N; i++) {
    const t = Math.min(K.duration, i / FPS); times[i] = t;
    // the right arm, solved for the chest of the pose being baked (both hands: no turn; left hand: the mirrored pose)
    const { dClR, dS1, dS2 } = poseR(t, hasR && hasL ? 0 : 1);
    const localR = chainR.map((n) => bones[n].quaternion.clone()), worldR = chainR.map(wq);
    // the spine of the pose being baked
    const ch = sp1(K.turnChest, t) * turnSign, le = sp1(K.lean, t);
    const qS1 = delta("Bip01_Spine1", qAx(UP, ch * 0.4).multiply(qAx(RIGHT, le * 0.4)));
    const qS2 = delta("Bip01_Spine2", qAx(UP, ch * 0.6).multiply(qAx(RIGHT, le * 0.6)));
    const dClL = delta("Bip01_L_Clavicle", mir(qAx(FWD, -sp1(K.lift, t)).multiply(qAx(UP, sp1(K.fwd, t)))));
    const dH = delta("Bip01_Head", qAx(RIGHT, sp1(K.nod, t)).multiply(qAx(FWD, sp1(K.tilt, t) * turnSign)));
    rec("Bip01_Spine1", qS1, i); rec("Bip01_Spine2", qS2, i); rec("Bip01_Head", dH, i);
    if (hasR) { rec("Bip01_R_Clavicle", dClR, i); chainR.forEach((n, j) => rec(n, localR[j], i)); }
    if (hasL) {
      const lag = hasR ? (K.lagL || 0) : 0;
      if (lag) { poseR(Math.max(0, t - lag), 0); chainR.forEach((n, j) => { worldR[j] = wq(n); }); }
      setNeutral();
      bones.Bip01_Spine1.quaternion.multiply(qS1); bones.Bip01_Spine2.quaternion.multiply(qS2); bones.Bip01_L_Clavicle.quaternion.multiply(dClL);
      obj.updateMatrixWorld(true);
      rec("Bip01_L_Clavicle", dClL, i);
      chainL.forEach((n, j) => {
        const b = bones[n], target = mir(worldR[j]).multiply(C[n]);
        b.quaternion.copy(b.parent.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(target));
        b.updateMatrixWorld(true);
        rec(n, b.quaternion, i);
      });
    }
  }
  setNeutral();
  const mk = (n) => new THREE.QuaternionKeyframeTrack(`${n}.quaternion`, times, tracks[n]);
  const clip = new THREE.AnimationClip((K.name || "thumb") + sides, K.duration, Object.keys(tracks).map(mk));
  const layer = (names) => names.filter((n) => tracks[n]).map((n) => ({ bone: bones[n], finger: /Finger/.test(n), it: clip.tracks.find((tr) => tr.name === `${n}.quaternion`).createInterpolant() }));
  const override = layer([...(hasR ? chainR : []), ...(hasL ? chainL : [])]);
  const additive = layer(["Bip01_R_Clavicle", "Bip01_L_Clavicle", "Bip01_Spine1", "Bip01_Spine2"]), head = layer(["Bip01_Head"]);
  const q = new THREE.Quaternion(), qi = new THREE.Quaternion();
  return {
    clip, duration: K.duration, maxMiss, maxReach, sides, K,
    // wf: the fingers' weight (default w; motion.js blends the fingers in more slowly than the arm)
    apply(time, w, phase, wf = w) {
      const t = Math.min(K.duration, Math.max(0, time));
      if (phase === "body") {
        for (const o of override) o.bone.quaternion.slerp(q.fromArray(o.it.evaluate(t)), o.finger ? wf : w);
        for (const o of additive) o.bone.quaternion.multiply(qi.identity().slerp(q.fromArray(o.it.evaluate(t)), w));
      } else {
        for (const o of head) o.bone.quaternion.multiply(qi.identity().slerp(q.fromArray(o.it.evaluate(t)), w));
      }
    },
  };
}
