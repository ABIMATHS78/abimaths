// Arm IK for the Rocketbox Biped skeleton (used by the authored thumbs-up and by the lowered wave).
// Bip01 conventions: every bone's local X runs along the bone; the elbow is a hinge about the shared local Z of upper arm
// and forearm, and flexion is a negative rotation about it (both sides); the hand's local X runs to the fingers, Y is the
// palm's normal and Z the thumb side (right hand; mirrored on the left).
import * as THREE from "three";

const _S = new THREE.Vector3(), _u = new THREE.Vector3(), _v = new THREE.Vector3(), _E = new THREE.Vector3(), _P = new THREE.Vector3();
const _X = new THREE.Vector3(), _Y = new THREE.Vector3(), _Z = new THREE.Vector3(), _f = new THREE.Vector3();
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _pq = new THREE.Quaternion(), _hq = new THREE.Quaternion();
const ZAX = new THREE.Vector3(0, 0, 1);

export function makeArm(obj, side) {
  const p = `Bip01_${side}_`;
  const ua = obj.getObjectByName(p + "UpperArm"), fa = obj.getObjectByName(p + "Forearm"), hd = obj.getObjectByName(p + "Hand");
  return { side, ua, fa, hd, cl: obj.getObjectByName(p + "Clavicle"), a: fa.position.length(), b: hd.position.length() };
}

// legs: the same solver works (the knee is a hinge about local Z, flexion negative, like the elbow)
export function makeLeg(obj, side) {
  const p = `Bip01_${side}_`;
  const ua = obj.getObjectByName(p + "Thigh"), fa = obj.getObjectByName(p + "Calf"), hd = obj.getObjectByName(p + "Foot");
  return { side, ua, fa, hd, a: fa.position.length(), b: hd.position.length() };
}

// the direction the elbow (knee) points to in the current pose, from the upper bone's own frame: well defined even for
// a straight limb, so an IK that uses it as the pole reproduces the pose it starts from
export function limbPole(limb, out = new THREE.Vector3()) {
  limb.ua.updateMatrixWorld(true);
  limb.ua.getWorldQuaternion(_pq);
  return out.set(0, 1, 0).applyQuaternion(_pq);
}

// world position and the elbow's world position (for poles)
export function armPoints(arm, out = {}) {
  arm.ua.updateMatrixWorld(true);
  out.S = arm.ua.getWorldPosition(out.S || new THREE.Vector3());
  out.E = arm.fa.getWorldPosition(out.E || new THREE.Vector3());
  out.W = arm.hd.getWorldPosition(out.W || new THREE.Vector3());
  return out;
}

// Two-bone IK: the wrist goes to P (world), the elbow toward the pole (a world direction from the shoulder). The hand
// keeps its local rotation unless handQ (a world orientation) is given. Returns the distance left to the target (cm).
// soft (cm): the reach is approached smoothly over this distance (soft IK), so the elbow never snaps straight; 0 keeps
// an exact solve (used where a pose from a take must be reproduced as it is).
export function solveArm(arm, P, pole, handQ = null, soft = 0) {
  const { ua, fa, hd, a, b } = arm;
  ua.updateMatrixWorld(true);
  const S = ua.getWorldPosition(_S);
  _u.subVectors(P, S);
  let d = _u.length();
  _u.divideScalar(d || 1);
  let dc = Math.max(d, Math.abs(a - b) + 0.05);
  const L = a + b;
  if (soft > 0 && dc > L - soft) dc = L - soft + soft * (1 - Math.exp(-(dc - (L - soft)) / soft));
  dc = Math.min(dc, L * (1 - 1e-7));
  const cosA = (a * a + dc * dc - b * b) / (2 * a * dc), sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));
  _v.copy(pole).addScaledVector(_u, -pole.dot(_u));
  if (_v.lengthSq() < 1e-8) _v.set(0, -1, 0).addScaledVector(_u, -_u.y);
  _v.normalize();
  _E.copy(S).addScaledVector(_u, a * cosA).addScaledVector(_v, a * sinA);
  _P.copy(S).addScaledVector(_u, dc);
  // upper arm: X to the elbow, Y against the bend (in the plane of the pole: well defined for a straight limb too),
  // Z the hinge
  _X.subVectors(_E, S).normalize();
  _f.subVectors(_P, _E).normalize();
  _Y.copy(_v).multiplyScalar(cosA).addScaledVector(_u, -sinA).normalize();
  _Z.crossVectors(_X, _Y);
  _m.makeBasis(_X, _Y, _Z);
  _q.setFromRotationMatrix(_m);
  if (handQ) _hq.copy(handQ);
  ua.parent.getWorldQuaternion(_pq);
  ua.quaternion.copy(_pq.invert().multiply(_q));
  const phi = Math.acos(Math.min(1, Math.max(-1, _X.dot(_f))));
  fa.quaternion.setFromAxisAngle(ZAX, -phi);
  ua.updateMatrixWorld(true);
  if (handQ) {
    fa.getWorldQuaternion(_pq);
    hd.quaternion.copy(_pq.invert().multiply(_hq));
    hd.updateMatrixWorld(true);
  }
  return Math.abs(d - dc);
}

// rotate a bone so its X axis points along dir (world), by the shortest arc (keeps its twist as far as possible)
const _bx = new THREE.Vector3(), _bq = new THREE.Quaternion(), _sw = new THREE.Quaternion(), _wq = new THREE.Quaternion();
export function aimBone(bone, dir) {
  bone.updateMatrixWorld(true);
  bone.getWorldQuaternion(_wq);
  _bx.set(1, 0, 0).applyQuaternion(_wq);
  _sw.setFromUnitVectors(_bx, _v.copy(dir).normalize());
  bone.parent.getWorldQuaternion(_bq);
  // new world = sw * world  ->  local = parent^-1 * sw * world
  bone.quaternion.copy(_bq.invert().multiply(_sw).multiply(_wq));
  bone.updateMatrixWorld(true);
}
