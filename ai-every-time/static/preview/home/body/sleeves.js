// Soft sleeve folds (from hands-dev/dqskin.js, r4 integrate). The dual-quaternion skinning half of hands-dev/dqskin.js is
// NOT used: companion3d.js has its own DQS (withDQS, fix step) on every skinned pass; only the fold shading is taken.
import * as THREE from "three";

// ---- soft sleeve folds (hands-dev) ------------------------------------------------------------------------------------
// The photo-projected (or textured) sleeve is one smooth surface: raised, it reads as a stretched flat tube. Real cloth
// gathers in soft folds at the shoulder when the arm goes up and in the crook of the elbow when it bends. Per vertex (bind
// pose) the arm coordinates are stored (u: cm along the upper arm from the shoulder joint, th: angle round the arm, zone
// weights for the shoulder and the inner elbow, side), and the fragment shader shades soft wavy rings there, scaled by how
// far each arm is raised and bent this frame (SLEEVE; uFold set by updateSleeves). Shade only: the silhouette is unchanged.
export const SLEEVE = { k: 0.4, ridge: 0.3, wave: [5.2, 3.3], raise: [45, 115], flex: [35, 115], shoulder: [-3, 4, 15], elbow: 7 };
export function applySleeves(root, mesh) {
  // per companion (the page can update two companions before drawing them during a swap)
  const uFold = { value: new THREE.Vector4() }, uFoldK = { value: new THREE.Vector2(SLEEVE.k, SLEEVE.ridge) };
  const G = mesh.geometry, n = G.attributes.position.count, si = G.attributes.skinIndex, sw = G.attributes.skinWeight;
  const names = mesh.skeleton.bones.map((b) => b.name), bw = new THREE.Matrix4();
  const bindPos = (name) => { const i = names.indexOf(name); return new THREE.Vector3().setFromMatrixPosition(bw.copy(mesh.skeleton.boneInverses[i]).invert()); };
  const fa = new Float32Array(4 * n), fs = new Float32Array(n), P = new THREE.Vector3(), N = new THREE.Vector3();
  const S = SLEEVE, sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  for (const side of ["R", "L"]) {
    const sh = bindPos(`Bip01_${side}_UpperArm`), el = bindPos(`Bip01_${side}_Forearm`), wr = bindPos(`Bip01_${side}_Hand`);
    const ax = el.clone().sub(sh), La = ax.length(); ax.normalize();
    const ref = new THREE.Vector3(0, 1, 0).addScaledVector(ax, -ax.y).normalize(), ref2 = new THREE.Vector3().crossVectors(ax, ref);
    const ax2 = wr.clone().sub(el).normalize();
    const re = new RegExp(`_${side}_(UpperArm|Clavicle|Forearm)$`), reU = new RegExp(`_${side}_UpperArm$`);
    for (let v = 0; v < n; v++) {
      let wArm = 0, wU = 0;
      for (let j = 0; j < 4; j++) { const nm = names[si.getComponent(v, j)] || "", w = sw.getComponent(v, j); if (re.test(nm)) wArm += w; if (reU.test(nm)) wU += w; }
      if (wArm < 0.05) continue;
      P.fromBufferAttribute(G.attributes.position, v).applyMatrix4(mesh.bindMatrix);
      N.fromBufferAttribute(G.attributes.normal, v).transformDirection(mesh.bindMatrix);
      const d = P.clone().sub(sh), u = d.dot(ax), pr = d.addScaledVector(ax, -u);
      const th = Math.atan2(pr.dot(ref2), pr.dot(ref));
      // the shoulder: rings from just inside the joint to S.shoulder[2] cm down the arm, strongest about S.shoulder[1]
      const zs = Math.min(sstep(S.shoulder[0], S.shoulder[1], u), 1 - sstep(S.shoulder[1], S.shoulder[2], u)) * Math.min(1, wArm * 1.5);
      // the crook of the elbow: within S.elbow cm of the joint, on the side the forearm folds toward (the bend's inside)
      const bend = ax2.clone().addScaledVector(ax, -ax2.dot(ax)); const inner = bend.lengthSq() > 1e-6 ? sstep(-0.2, 0.6, N.dot(bend.normalize())) : 0.5;
      const ze = (1 - sstep(S.elbow * 0.4, S.elbow, Math.abs(u - La))) * 0.5 * (1 + inner);
      fa[4 * v] = u; fa[4 * v + 1] = th; fa[4 * v + 2] = zs; fa[4 * v + 3] = ze; fs[v] = side === "R" ? -1 : 1;
    }
  }
  const geos = new Set(); root.traverse((o) => { if (o.isSkinnedMesh) geos.add(o.geometry); });
  for (const g of geos) { g.setAttribute("foldA", new THREE.BufferAttribute(fa, 4)); g.setAttribute("foldS", new THREE.BufferAttribute(fs, 1)); }
  const done = new Set();
  root.traverse((o) => {
    if (!o.isSkinnedMesh) return;
    for (const m of [].concat(o.material)) {
      if (!m || done.has(m)) continue; done.add(m);
      const prev = m.onBeforeCompile, prevKey = m.customProgramCacheKey && m.customProgramCacheKey.bind(m);
      m.onBeforeCompile = (sh, r) => {
        if (prev) prev.call(m, sh, r);
        if (!sh.fragmentShader.includes("#include <map_fragment>")) return;
        sh.uniforms.uFold = uFold; sh.uniforms.uFoldK = uFoldK;
        sh.vertexShader = sh.vertexShader
          .replace("#include <common>", "#include <common>\nattribute vec4 foldA; attribute float foldS; varying vec4 vFoldA; varying float vFoldS;")
          .replace("void main() {", "void main() {\n vFoldA = foldA; vFoldS = foldS;");
        sh.fragmentShader = sh.fragmentShader
          .replace("#include <common>", `#include <common>
uniform vec4 uFold; uniform vec2 uFoldK; varying vec4 vFoldA; varying float vFoldS;`)
          .replace("#include <map_fragment>", `#include <map_fragment>
  if ( abs( vFoldS ) > 0.5 ) {
    float raise = vFoldS < 0.0 ? uFold.x : uFold.z, flex = vFoldS < 0.0 ? uFold.y : uFold.w;
    float u = vFoldA.x, th = vFoldA.y;
    float r1 = sin( 6.2832 * u / ${S.wave[0].toFixed(2)} + 1.2 * sin( 2.0 * th + 0.7 ) + 0.6 * sin( 3.0 * th + 2.1 ) );
    float r2 = sin( 6.2832 * u / ${S.wave[1].toFixed(2)} + 1.7 * sin( th + 1.9 ) );
    float fs = vFoldA.z * raise * ( 0.62 * r1 + 0.38 * r2 );
    float fe = vFoldA.w * flex * sin( 6.2832 * u / 2.8 + 2.2 * sin( th + 0.4 ) );
    float f = fs + fe, a = max( vFoldA.z * raise, vFoldA.w * flex );
    diffuseColor.rgb *= 1.0 - uFoldK.x * smoothstep( 0.05, 0.95, f ) * a + uFoldK.y * smoothstep( 0.1, 0.9, -f ) * a;
  }`);
      };
      m.customProgramCacheKey = () => (prevKey ? prevKey() : "") + "|sleeve";
      m.needsUpdate = true;
    }
  });
  // per frame: how far each arm is raised (upper arm from the chest's down axis) and bent (elbow)
  const B = {}; for (const s of ["R", "L"]) for (const k of ["UpperArm", "Forearm", "Hand"]) B[s + k] = root.getObjectByName(`Bip01_${s}_${k}`);
  const chest = root.getObjectByName("Bip01_Spine2"), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), dn = new THREE.Vector3(), q = new THREE.Quaternion();
  return function updateSleeves() {
    dn.set(0, -1, 0);   // world down (the companions stand upright)
    const out = [];
    for (const s of ["R", "L"]) {
      B[s + "UpperArm"].getWorldPosition(a); B[s + "Forearm"].getWorldPosition(b); B[s + "Hand"].getWorldPosition(c);
      const u1 = b.clone().sub(a).normalize(), u2 = c.clone().sub(b).normalize();
      const abd = Math.acos(Math.max(-1, Math.min(1, u1.dot(dn)))) / (Math.PI / 180), flex = Math.acos(Math.max(-1, Math.min(1, u1.dot(u2)))) / (Math.PI / 180);
      out.push(sstep(S.raise[0], S.raise[1], abd), sstep(S.flex[0], S.flex[1], flex));
    }
    uFold.value.set(out[0], out[1], out[2], out[3]); uFoldK.value.set(S.k, S.ridge);
    return out;
  };
}
