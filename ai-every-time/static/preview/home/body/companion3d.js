// A companion with a real full body: a Rocketbox avatar (Microsoft Rocketbox Avatar Library, MIT licence) moved by
// motion capture, wearing the companion's exact photo head (the 2.5D face rig from ../rig.js).
//
// Drawing is six passes into the current target (renderer.autoClear must be false; see self.draw):
//   1. underlay (body, skin neck backing clipped to the picture's neck column), 2. the picture's neck plane and the
//   photo head (face rig), orthographic, in canvas pixels, 3. the avatar's head and neck, depth only, 4. the body,
//   5. the picture's upper neck and the photo's lower face again (no collar over the neck or chin), 6. hands again.
// Round 3 (photo body + photo head from the owner's full picture): the neck anchor and a posture layer come from the
// picture's fitted pose, so at rest the bust stands as in the picture (look.photo, head.join: README.md).
// The photo head follows the avatar's head bone: position from the eye bones, turn and tilt from the head bone's
// rotation since the rest pose (soft-clamped to what a 2.5D photo can show).
//
// Look file (looks/<slug>.json) — see README.md for every field.
import * as THREE from "three";
import { loadRig, createFaceLife } from "./rig-head.js";
import { Motion, MOTION, WEIGHT, ROOT, BALANCE, GLANCE, KEEP } from "./motion.js";
import { FBX } from "./clips.js";
import { applySleeves } from "./sleeves.js";

const TL = new THREE.TextureLoader();

const DEFAULT_LOOK = {
  material: { roughness: 0.78, metalness: 0, envIntensity: 1, normalScale: 1, color: "#ffffff", sheen: 0, sheenRoughness: 0.6, sheenColor: "#ffffff" },
  head: { scale: 1, dx: 0, dy: 0, yawK: 0.85, pitchK: 0.8, rollK: 1, maxYaw: 0.42, maxPitch: 0.3, maxRoll: 0.35 },
  lights: { key: 2.2, fill: 0.6, rim: 0.8, env: 0.55, keyDir: [-1.2, 2.0, 2.4], fillDir: [1.5, 0.6, 2.0], rimDir: [0.5, 2.5, -2.5] },
};

function merge(a, b) {
  const o = { ...a };
  for (const k of Object.keys(b || {})) o[k] = b[k] && typeof b[k] === "object" && !Array.isArray(b[k]) ? merge(a[k] || {}, b[k]) : b[k];
  return o;
}
const softClamp = (x, m) => m * Math.tanh(x / m);
const _v2 = new THREE.Vector2(), _cc = new THREE.Color(), _qa2 = new THREE.Quaternion();

// Round 2: the photo's skin (lower face inside the jaw mask, and the neck below the chin) extended outward by a
// pull-push fill, at 1/4 scale, as the neck backing's colour (sRGB texture).
function extendSkin(rig, D, HJ) {
  const k = 0.25, w = Math.ceil(D.tw * k), h = Math.ceil(D.th * k);
  const mk = () => typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
  const cv = mk(), g = cv.getContext("2d", { willReadFrequently: true });
  g.drawImage(rig.mesh.material.map.image, 0, 0, w, h);
  const img = g.getImageData(0, 0, w, h), px = img.data;
  const mimg = rig.over.material.alphaMap.image, cm = mk(), gm = cm.getContext("2d", { willReadFrequently: true });
  gm.drawImage(mimg, 0, 0, w, h); const mp = gm.getImageData(0, 0, w, h).data;
  const yChin = (D.chin - (HJ.srcAbove ?? 0.02) * D.F) * k;
  // source: opaque lower-face (mask) and neck texels whose luma is within [0.7, 1.25] of their median (no light patches,
  // no dark cylinder-shaded neck sides); the result is pulled 35% toward the median colour
  const isSrc = new Uint8Array(w * h), lum = (i) => 0.3 * px[4 * i] + 0.59 * px[4 * i + 1] + 0.11 * px[4 * i + 2];
  const L0 = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; if (px[4 * i + 3] > 242 && ((HJ.srcFace !== false && mp[4 * i] > 200) || y > yChin)) { isSrc[i] = 1; L0.push(lum(i)); } }
  L0.sort((a, b) => a - b); const Lm = L0[L0.length >> 1] || 128;
  const med = [0, 0, 0]; let nm = 0;
  { const er = HJ.srcErode ?? 0;                    // erode: no edge texels
    for (let it = 0; it < er; it++) { const c = isSrc.slice(); for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x;
      if (c[i] && !(c[i - 1] && c[i + 1] && c[i - w] && c[i + w])) isSrc[i] = 0; } } }
  for (let i = 0; i < w * h; i++) if (isSrc[i]) { const l = lum(i); if (l < Lm * (HJ.lumLo ?? 0.45) || l > Lm * (HJ.lumHi ?? 1.3)) isSrc[i] = 0; else { for (let c = 0; c < 3; c++) med[c] += px[4 * i + c]; nm++; } }
  for (let c = 0; c < 3; c++) med[c] /= Math.max(1, nm);
  const toMed = HJ.toMedian ?? 0.2;
  // level 0: premultiplied colour and weight of the source texels
  let lw = w, lh = h, col = new Float32Array(w * h * 3), wt = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x;
    if (isSrc[i]) { wt[i] = 1; for (let c = 0; c < 3; c++) col[3 * i + c] = px[4 * i + c]; }
  }
  const levels = [{ w: lw, h: lh, col, wt }];
  while (lw > 1 || lh > 1) {                          // pull
    const nw = Math.max(1, lw >> 1), nh = Math.max(1, lh >> 1), nc = new Float32Array(nw * nh * 3), nwt = new Float32Array(nw * nh);
    const P = levels[levels.length - 1];
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      let s = 0; const o = [0, 0, 0];
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const xx = Math.min(P.w - 1, 2 * x + dx), yy = Math.min(P.h - 1, 2 * y + dy), j = yy * P.w + xx, q = P.wt[j];
        s += q; for (let c = 0; c < 3; c++) o[c] += P.col[3 * j + c] * (q > 0 ? 1 : 0);
      }
      const i = y * nw + x; let cnt = 0;
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) { const xx = Math.min(P.w - 1, 2 * x + dx), yy = Math.min(P.h - 1, 2 * y + dy); if (P.wt[yy * P.w + xx] > 0) cnt++; }
      if (cnt) { for (let c = 0; c < 3; c++) nc[3 * i + c] = o[c] / cnt; nwt[i] = Math.min(1, s / 4 + 0.75 * (cnt > 0)); }
    }
    levels.push({ w: nw, h: nh, col: nc, wt: nwt }); lw = nw; lh = nh;
  }
  for (let l = levels.length - 2; l >= 0; l--) {      // push: fill empty texels from the coarser level (bilinear)
    const P = levels[l], Q = levels[l + 1];
    for (let y = 0; y < P.h; y++) for (let x = 0; x < P.w; x++) {
      const i = y * P.w + x; if (P.wt[i] >= 1) continue;
      const fx = Math.min(Q.w - 1, Math.max(0, (x + 0.5) / 2 - 0.5)), fy = Math.min(Q.h - 1, Math.max(0, (y + 0.5) / 2 - 0.5));
      const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(Q.w - 1, x0 + 1), y1 = Math.min(Q.h - 1, y0 + 1), ax = fx - x0, ay = fy - y0;
      const a = P.wt[i];
      for (let c = 0; c < 3; c++) {
        const q = (Q.col[3 * (y0 * Q.w + x0) + c] * (1 - ax) + Q.col[3 * (y0 * Q.w + x1) + c] * ax) * (1 - ay)
          + (Q.col[3 * (y1 * Q.w + x0) + c] * (1 - ax) + Q.col[3 * (y1 * Q.w + x1) + c] * ax) * ay;
        P.col[3 * i + c] = a > 0 ? P.col[3 * i + c] * a + q * (1 - a) : q;
      }
      P.wt[i] = 1;
    }
  }
  for (let i = 0; i < w * h; i++) { for (let c = 0; c < 3; c++) px[4 * i + c] = levels[0].col[3 * i + c] * (1 - toMed) + med[c] * toMed; px[4 * i + 3] = 255; }
  g.putImageData(img, 0, 0);
  // smooth it (no blocks from the pull-push levels, no blotches): blur into a second canvas
  const cv2 = mk(), g2 = cv2.getContext("2d");
  g2.filter = `blur(${HJ.blur ?? 5}px)`; g2.drawImage(cv, 0, 0); g2.filter = "none";
  g2.globalCompositeOperation = "destination-over"; g2.drawImage(cv, 0, 0);
  const t = new THREE.CanvasTexture(cv2);
  t.colorSpace = THREE.SRGBColorSpace; t.minFilter = THREE.LinearFilter; t.magFilter = THREE.LinearFilter; t.generateMipmaps = false;
  return t;
}

// fix step: dual-quaternion skinning (look.photo.dqs, default on for photo bodies). Linear blend skinning let the
// shoulder, armpit and elbow collapse when an arm rises (a flat, pinched shoulder line, a tube from neck to fist, a
// polygonal elbow); blended dual quaternions keep the volume. Applied to every pass that draws the skinned body (body,
// underlay, avatar head occluder, neck backing, chest patch, hands), so their depths still agree exactly.
const DQS_PARS = `
vec4 dqM2Q(mat3 m) {
  m[0] = normalize(m[0]); m[1] = normalize(m[1]); m[2] = normalize(m[2]);
  float tr = m[0][0] + m[1][1] + m[2][2]; vec4 q;
  if (tr > 0.0) { float s = sqrt(tr + 1.0) * 2.0; q = vec4((m[1][2] - m[2][1]) / s, (m[2][0] - m[0][2]) / s, (m[0][1] - m[1][0]) / s, 0.25 * s); }
  else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) { float s = sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0; q = vec4(0.25 * s, (m[1][0] + m[0][1]) / s, (m[2][0] + m[0][2]) / s, (m[1][2] - m[2][1]) / s); }
  else if (m[1][1] > m[2][2]) { float s = sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0; q = vec4((m[1][0] + m[0][1]) / s, 0.25 * s, (m[2][1] + m[1][2]) / s, (m[2][0] - m[0][2]) / s); }
  else { float s = sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0; q = vec4((m[2][0] + m[0][2]) / s, (m[2][1] + m[1][2]) / s, 0.25 * s, (m[0][1] - m[1][0]) / s); }
  return q;
}
vec4 dqMul(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
vec3 dqRot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }`;
const DQS_BASE = `
  vec4 dqR = vec4(0.0), dqD = vec4(0.0);
  { mat4 Mb[4]; Mb[0] = boneMatX; Mb[1] = boneMatY; Mb[2] = boneMatZ; Mb[3] = boneMatW; vec4 W4 = skinWeight; vec4 q0 = vec4(0.0);
    for (int i = 0; i < 4; i++) { float w = W4[i]; if (w <= 0.0) continue;
      vec4 qr = dqM2Q(mat3(Mb[i])); vec4 qd = 0.5 * dqMul(vec4(Mb[i][3].xyz, 0.0), qr);
      if (dot(q0, q0) == 0.0) q0 = qr; if (dot(qr, q0) < 0.0) { qr = -qr; qd = -qd; }
      dqR += w * qr; dqD += w * qd; }
    float ln = length(dqR); dqR /= ln; dqD /= ln; }`;
function withDQS(m, on) {
  if (!on) return m;
  const ob = m.onBeforeCompile;
  m.onBeforeCompile = (sh, r) => { if (ob) ob(sh, r);
    sh.vertexShader = sh.vertexShader
      .replace("#include <skinning_pars_vertex>", "#include <skinning_pars_vertex>\n#ifdef USE_SKINNING\n" + DQS_PARS + "\n#endif")
      .replace("#include <skinbase_vertex>", "#include <skinbase_vertex>\n#ifdef USE_SKINNING\n" + DQS_BASE + "\n#endif")
      .replace("#include <skinnormal_vertex>", `#ifdef USE_SKINNING
        objectNormal = (bindMatrixInverse * vec4(dqRot(dqR, (bindMatrix * vec4(objectNormal, 0.0)).xyz), 0.0)).xyz;
        #ifdef USE_TANGENT
        objectTangent = (bindMatrixInverse * vec4(dqRot(dqR, (bindMatrix * vec4(objectTangent, 0.0)).xyz), 0.0)).xyz;
        #endif
        #endif`)
      .replace("#include <skinning_vertex>", `#ifdef USE_SKINNING
        { vec3 sv = (bindMatrix * vec4(transformed, 1.0)).xyz;
          vec3 tq = 2.0 * (dqR.w * dqD.xyz - dqD.w * dqR.xyz + cross(dqR.xyz, dqD.xyz));
          transformed = (bindMatrixInverse * vec4(dqRot(dqR, sv) + tq, 1.0)).xyz; }
        #endif`);
  };
  const ok = m.customProgramCacheKey ? m.customProgramCacheKey.bind(m) : () => "";
  m.customProgramCacheKey = () => ok() + "|dqs";
  return m;
}

export async function loadCompanion3D(slug, { base = "./", look = null, environment = null, rigDir = "rig/", sleeves = null } = {}) {
  const L = merge(DEFAULT_LOOK, look || (await (await fetch(`${base}looks/${slug}.json`)).json()));
  const model = L.model, pre = L.prefix;
  const tex = (name, srgb) => {
    const over = L.textures && L.textures[name];
    const t = TL.load(over ? `${base}${over}` : `${base}rb/${model}/Textures/${pre}_${name}.png`);
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.anisotropy = 8;
    return t;
  };
  const [obj, rig] = await Promise.all([FBX.loadAsync(`${base}rb/${model}/${model}.fbx`), loadRig(slug, `${base}${rigDir}`, (L.head.join && L.head.join.rig) || {})]);
  let mesh; obj.traverse((o) => { if (o.isSkinnedMesh) mesh = o; });
  // ---- round 3: the photo body (look.photo). The owner's own full-body picture projected onto the body: per-vertex
  // bind-space offsets (the silhouette fitted to the picture), corrected normals, the fitted-pose normal (nFit) and the
  // baked photo texture. Drawn unlit (the picture carries its own light) times the ratio of the current to the fitted
  // pose's Lambert term against the picture's key light, so at the fitted pose it reproduces the picture.
  let PH = null;
  if (L.photo && L.photo.dir) {
    const dir = `${base}${L.photo.dir}`;
    const [meta, bin] = await Promise.all([fetch(`${dir}photo.json`).then((r) => r.json()), fetch(`${dir}fit.bin`).then((r) => r.arrayBuffer())]);
    const G = mesh.geometry, n = G.attributes.position.count;
    if (meta.nV !== n) throw new Error(`photo body: ${meta.nV} vertices in fit.bin, mesh has ${n}`);
    const o16 = new Int16Array(bin, 0, 3 * n), nb = new Int8Array(bin, 6 * n, 3 * n), nf = new Int8Array(bin, 9 * n, 3 * n);
    const pa = G.attributes.position.array, na = G.attributes.normal.array, nfa = new Float32Array(3 * n);
    // r4: the fitted offsets are faded out on the hands and fingers (look.photo.handFit, default 0 = none, 1 = as fitted):
    // they were fitted to the picture's hanging, half-open hands and crumpled a closed fist (the left cheer fist and the
    // thumbs-up hand seen from the front); at rest the hands look the same either way (checked for all three)
    const hfk = L.photo.handFit ?? 0, fw = new Float32Array(n);
    if (hfk < 1) { const bn0 = mesh.skeleton.bones.map((o) => o.name), si0 = G.attributes.skinIndex, sw0 = G.attributes.skinWeight;
      for (let v = 0; v < n; v++) for (let j = 0; j < 4; j++) if (/_(Hand|Finger\d+)$/.test(bn0[si0.getComponent(v, j)] || "")) fw[v] += sw0.getComponent(v, j); }
    for (let i = 0; i < 3 * n; i++) { pa[i] += o16[i] / 1000 * (1 - (1 - hfk) * Math.min(1, fw[(i / 3) | 0])); na[i] = nb[i] / 127; nfa[i] = nf[i] / 127; }
    G.setAttribute("nFit", new THREE.BufferAttribute(nfa, 3));
    // fix step: per vertex, the weight of the left arm, the right arm (upper arm to fingers) and the hand (hand, fingers):
    // a moved arm cross-fades to the clean sleeve texture (photo.clean, tools/sleeve.py), the hands take photo.handGain
    { const bn = mesh.skeleton.bones.map((o) => o.name), si = G.attributes.skinIndex, sw = G.attributes.skinWeight, ah = new Float32Array(3 * n);
      for (let v = 0; v < n; v++) for (let j = 0; j < 4; j++) { const nm = bn[si.getComponent(v, j)] || "", w = sw.getComponent(v, j);
        if (/_L_(UpperArm|Forearm|Hand|Finger)/.test(nm)) ah[3 * v] += w; else if (/_R_(UpperArm|Forearm|Hand|Finger)/.test(nm)) ah[3 * v + 1] += w;
        if (/_(Hand|Finger\d*)$/.test(nm)) ah[3 * v + 2] += w; }
      G.setAttribute("armH", new THREE.BufferAttribute(ah, 3)); }
    G.computeBoundingSphere();
    const tx = TL.load(`${dir}${L.photo.texture || "body_photo.jpg"}`);
    tx.colorSpace = THREE.SRGBColorSpace; tx.anisotropy = 8;
    let tc = null;
    if (L.photo.clean !== false) { try { tc = await TL.loadAsync(`${dir}${typeof L.photo.clean === "string" ? L.photo.clean : "body_clean.jpg"}`); tc.colorSpace = THREE.SRGBColorSpace; tc.anisotropy = 8; } catch (e) { tc = null; } }
    PH = { meta, tex: tx, clean: tc, u: { arm: { value: new THREE.Vector2() }, handGain: { value: new THREE.Vector3(...(L.photo.handGain || [1, 1, 1])) }, key: { value: new THREE.Vector3(...meta.keyDir).normalize() }, amb: { value: L.photo.ambient ?? meta.ambient },
      clamp: { value: new THREE.Vector2(...(L.photo.clamp || [0.35, 4.0])) }, k: { value: L.photo.shade ?? 1 } } };
    // the chest patch (photo.json "chest", tools/chest.py): the women's decolletage is head-material skin the body
    // texture can't reach; it gets the picture itself (per-corner UVs into a crop of it), fading out up the neck
    if (meta.chest && L.photo.chest !== false) {
      const cb = await fetch(`${dir}${meta.chest.file}`).then((r) => r.arrayBuffer());
      const nc = new Uint32Array(cb, 0, 1)[0], vid = new Uint32Array(cb, 4, nc);
      const cu = new Uint16Array(cb.slice(4 + 4 * nc, 4 + 6 * nc)), cv = new Uint16Array(cb.slice(4 + 6 * nc, 4 + 8 * nc)), ca = new Uint8Array(cb, 4 + 8 * nc, nc);
      const uvC = new Float32Array(2 * n), aC = new Float32Array(n);
      for (let i = 0; i < nc; i++) { const v = vid[i]; uvC[2 * v] = cu[i] / 65535; uvC[2 * v + 1] = cv[i] / 65535; aC[v] = ca[i] / 255; }
      const ct = TL.load(`${dir}${meta.chest.texture}`); ct.colorSpace = THREE.SRGBColorSpace; ct.anisotropy = 8;
      PH.chest = { idx: Array.from(vid), uv: new THREE.BufferAttribute(uvC, 2), a: new THREE.BufferAttribute(aC, 1), tex: ct };
    }
  }
  const photoMat = () => {
    const m = new THREE.MeshBasicMaterial({ map: PH.tex, toneMapped: false });
    m.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, { uKey: PH.u.key, uAmb: PH.u.amb, uClamp: PH.u.clamp, uShK: PH.u.k, uArm: PH.u.arm, uHandG: PH.u.handGain, uClean: { value: PH.clean } });
      sh.vertexShader = sh.vertexShader
        .replace("#include <common>", "#include <common>\nattribute vec3 nFit; attribute float collarB; attribute vec3 armH; varying float vCb; varying float vShade; varying float vArm; varying float vHand; uniform vec2 uArm; uniform vec3 uKey; uniform float uAmb; uniform vec2 uClamp; uniform float uShK;")
        .replace("#include <fog_vertex>", `#include <fog_vertex>
          { vec3 nc = normalize(mat3(modelMatrix) * objectNormal), nf = normalize(mat3(modelMatrix) * nFit);
            float lc = uAmb + (1.0 - uAmb) * max(0.0, dot(nc, uKey)), lf = uAmb + (1.0 - uAmb) * max(0.0, dot(nf, uKey));
            vShade = mix(1.0, clamp(lc / max(lf, 1e-3), uClamp.x, uClamp.y), uShK); vCb = collarB; vArm = clamp(dot(armH.xy, uArm), 0.0, 1.0); vHand = armH.z; }`);
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", "#include <common>\nvarying float vShade; varying float vCb; varying float vArm; varying float vHand; uniform vec3 uHandG;" + (PH.clean ? " uniform sampler2D uClean;" : ""))
        .replace("#include <map_fragment>", "#include <map_fragment>\n" + (PH.clean ? "if (vArm > 0.002) diffuseColor.rgb = mix(diffuseColor.rgb, texture2D(uClean, vMapUv).rgb, vArm);\n" : "") +
          "diffuseColor.rgb *= mix(vec3(1.0), uHandG, clamp(vHand, 0.0, 1.0)) * vShade;" + (L.head.join && L.head.join.cbDebug ? "if (vCb > 0.5) diffuseColor.rgb = vec3(1.0, 0.0, 1.0);" : "if (vCb > 0.5) discard;"));
    };
    m.customProgramCacheKey = () => "photoBody";
    return m;
  };
  const M = L.material;
  const body = PH ? photoMat() : new THREE.MeshPhysicalMaterial({
    map: tex("body_color", true), normalMap: tex("body_normal", false), roughness: M.roughness, metalness: M.metalness,
    envMapIntensity: M.envIntensity, color: new THREE.Color(M.color), sheen: M.sheen, sheenRoughness: M.sheenRoughness,
    sheenColor: new THREE.Color(M.sheenColor), transparent: false,
  });
  if (!PH) body.normalScale.set(M.normalScale, M.normalScale);
  const DQ = !!PH && L.photo.dqs !== false;
  withDQS(body, DQ);
  const none = new THREE.MeshBasicMaterial({ visible: false });
  mesh.material = [body, none, none];
  mesh.frustumCulled = false;
  // round 3: the avatar's head/neck (depth-only occluder and the skin backing) can be pushed back from the camera by
  // head.join.push cm (view-space depth only, so their outline is unchanged): when the head turns, Rocketbox's neck skin
  // pokes forward through the shirt collar by a cm or two and hid the picture's collar, leaving the backing showing as a
  // wedge under the jaw. Pushed back, the collar's front wins there, while the collar's back (behind the neck) stays hidden.
  const pushU = { value: (L.head.join && L.head.join.push) ?? 0 };
  const withPush = (m, key) => { const ob = m.onBeforeCompile;
    m.onBeforeCompile = (sh, r) => { if (ob) ob(sh, r); sh.uniforms.uPush = pushU;
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nuniform float uPush;")
        .replace("#include <project_vertex>", "#include <project_vertex>\nmvPosition.z -= uPush; gl_Position = projectionMatrix * mvPosition;"); };
    const ok = m.customProgramCacheKey ? m.customProgramCacheKey.bind(m) : () => ""; m.customProgramCacheKey = () => ok() + key; return m; };
  const occMat = withDQS(withPush(new THREE.MeshBasicMaterial({ colorWrite: false }), "push"), DQ);
  const occ = new THREE.SkinnedMesh(mesh.geometry, [none, occMat, none]);
  occ.bind(mesh.skeleton, mesh.bindMatrix); occ.frustumCulled = false;
  occ.position.copy(mesh.position); occ.quaternion.copy(mesh.quaternion); occ.scale.copy(mesh.scale);
  mesh.parent.add(occ);
  mesh.layers.set(0); occ.layers.set(2);
  // the chest patch, drawn in the body pass over the photo head's neck (it passes the depth the occ pass wrote: same
  // triangles), blended by its alpha (0 up the neck, so the photo neck stays on top there)
  if (PH && PH.chest) {
    const cg = new THREE.BufferGeometry();
    for (const k of Object.keys(mesh.geometry.attributes)) if (k !== "uv") cg.setAttribute(k, mesh.geometry.attributes[k]);
    cg.setAttribute("uv", PH.chest.uv); cg.setAttribute("chestA", PH.chest.a); cg.setIndex(PH.chest.idx);
    const cm = photoMat(); cm.map = PH.chest.tex; cm.transparent = true; cm.depthWrite = false;
    const ob = cm.onBeforeCompile;
    cm.onBeforeCompile = (sh) => { ob(sh);
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float chestA; varying float vChA;").replace("#include <fog_vertex>", "#include <fog_vertex>\nvChA = chestA;");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying float vChA;").replace("#include <map_fragment>", "#include <map_fragment>\ndiffuseColor.a *= vChA;" + (L.photo.chestDebug === 2 ? "diffuseColor.a = 1.0;" : L.photo.chestDebug ? "diffuseColor = vec4(1.0, 0.0, 0.0, 1.0);" : "")); };
    cm.customProgramCacheKey = () => "photoChest"; withDQS(cm, DQ);
    const chest = new THREE.SkinnedMesh(cg, cm);
    chest.bind(mesh.skeleton, mesh.bindMatrix); chest.frustumCulled = false;
    chest.position.copy(mesh.position); chest.quaternion.copy(mesh.quaternion); chest.scale.copy(mesh.scale);
    mesh.parent.add(chest); chest.layers.set(0); chest.renderOrder = 1; PH.chestMesh = chest;
  }

  // ---- round 2: the head join -----------------------------------------------------------------------------------
  // Per-vertex dominant bone, to pick the hands and the neck out of the one skinned geometry.
  const G = mesh.geometry, boneNames = mesh.skeleton.bones.map((b) => b.name);
  const nV = G.attributes.position.count, si = G.attributes.skinIndex, sw = G.attributes.skinWeight;
  const vMat = new Int8Array(nV).fill(-1);
  for (const gr of G.groups) for (let i = gr.start; i < gr.start + gr.count; i++) vMat[G.index ? G.index.getX(i) : i] = gr.materialIndex;
  const boneW = (v, re) => { let s = 0; for (let j = 0; j < 4; j++) if (re.test(boneNames[si.getComponent(v, j)] || "")) s += sw.getComponent(v, j); return s; };
  const HJ = L.head.join || {};
  // (a) the hands and forearms (sleeves), drawn again after the face overlay with depth LEQUAL: exactly the hand pixels
  //     that won the body pass come back, so a hand in front of the face still covers it, and nothing behind it does.
  const handRe = /_(Hand|Finger\d*|Forearm)$/;
  const hIdx = [];
  for (let t = 0; t < nV; t += 3) {
    const a = G.index ? G.index.getX(t) : t, b = G.index ? G.index.getX(t + 1) : t + 1, c = G.index ? G.index.getX(t + 2) : t + 2;
    if (vMat[a] !== 0) continue;
    if (boneW(a, handRe) + boneW(b, handRe) + boneW(c, handRe) >= 1.5) hIdx.push(a, b, c);
  }
  const hGeo = new THREE.BufferGeometry();
  for (const k of Object.keys(G.attributes)) hGeo.setAttribute(k, G.attributes[k]);
  hGeo.setIndex(hIdx);
  const bodyH = PH ? withDQS(photoMat(), DQ) : body.clone(); bodyH.depthFunc = THREE.LessEqualDepth; bodyH.depthWrite = false;
  const hands = new THREE.SkinnedMesh(hGeo, bodyH);
  hands.bind(mesh.skeleton, mesh.bindMatrix); hands.frustumCulled = false;
  hands.position.copy(mesh.position); hands.quaternion.copy(mesh.quaternion); hands.scale.copy(mesh.scale);
  mesh.parent.add(hands); hands.layers.set(4);
  // (b) the underlay, drawn before the photo: the whole body two-sided (so the inside of the collar shows where the
  //     photo's neck is narrower than the avatar's) and the avatar's own neck in the photo's neck colour, narrowed
  //     toward the neck axis, as a backing that fills any gap between the jaw, the photo neck and the collar.
  const D0 = rig.data;
  const neckF = new Float32Array(nV), collarB = new Float32Array(nV);
  // the backing: the avatar's neck, and its head only below the mouth (backCut cm under the eyes): enough to fill
  // under the jaw at turns, never the temples or ears, which would show past the photo's outline
  {
    obj.updateMatrixWorld(true);
    const e1 = new THREE.Vector3(), e2 = new THREE.Vector3();
    obj.getObjectByName("Bip01_REye").getWorldPosition(e1); obj.getObjectByName("Bip01_LEye").getWorldPosition(e2);
    const inv = mesh.matrixWorld.clone().invert(), eL = e1.add(e2).multiplyScalar(0.5).applyMatrix4(inv);
    const up = new THREE.Vector3(0, 1, 0).transformDirection(inv), cut = HJ.backCut ?? 8, P = G.attributes.position, q = new THREE.Vector3();
    const sc = new THREE.Vector3(); mesh.matrixWorld.decompose(new THREE.Vector3(), new THREE.Quaternion(), sc);
    for (let v = 0; v < nV; v++) if (vMat[v] === 1) {
      q.fromBufferAttribute(P, v).sub(eL);
      const below = -q.dot(up) * sc.y;                       // cm below the eyes
      neckF[v] = boneW(v, /_(Neck|Spine2)$/) > 0.3 || below > cut ? 1 : (HJ.clipCyl === false ? 0 : 1);
    }
    var meshUnit = 1 / sc.y;                                  // cm -> the mesh's own units
    // round 3 (photo body): the collar's back (body less than cbF cm in front of the neck axis, above cbH cm under the
    // neck bone, within cbS cm of the neck axis: the collar hugging the neck, not the shoulders).
    // The picture never shows it; with the head turned, Rocketbox's tall back collar rose beside the neck as a white
    // (shirt) or dark red (jacket) flap up to the jaw. Flagged, it is not drawn (head.join.collarBack: "keep" = drawn).
    if (PH && HJ.collarBack !== "keep") {
      const nW = new THREE.Vector3(); obj.getObjectByName("Bip01_Neck").getWorldPosition(nW); const nL = nW.applyMatrix4(inv);
      const fw = new THREE.Vector3(0, 0, 1).transformDirection(inv), sd = new THREE.Vector3(1, 0, 0).transformDirection(inv);
      const cbH = HJ.cbH ?? -2, cbF = HJ.cbF ?? 3.5, cbS = HJ.cbS ?? 9.5, cbSoft = 1.5;
      for (let v = 0; v < nV; v++) if (vMat[v] === 0) {
        q.fromBufferAttribute(P, v).sub(nL);
        const h = q.dot(up) * sc.y, f = q.dot(fw) * sc.y, sx = Math.abs(q.dot(sd)) * sc.y;
        const rr = Math.hypot(sx, f), k = Math.min(1, Math.max(0, (h - cbH) / cbSoft)) * Math.min(1, Math.max(0, (cbF - f) / cbSoft)) * Math.min(1, Math.max(0, (cbS - rr) / cbSoft));
        collarB[v] = k;
      }
    }
  }
  G.setAttribute("neckF", new THREE.BufferAttribute(neckF, 1));
  if (PH) G.setAttribute("collarB", new THREE.BufferAttribute(collarB, 1));
  const bodyU = PH ? withDQS(photoMat(), DQ) : body.clone(); bodyU.side = HJ.underSide === "double" ? THREE.DoubleSide : THREE.FrontSide; if (HJ.underSide === "none") bodyU.visible = false; if (HJ.underDebug) bodyU.color.set(0x5555ff);
  const neckU = { axisA: { value: new THREE.Vector3() }, axisB: { value: new THREE.Vector3() }, narrow: { value: HJ.narrow ?? 1 },
    edge: { value: HJ.edge ?? 0.8 }, ext: { value: null }, k: { value: new THREE.Vector3(1, 1, 1) }, g: { value: new THREE.Vector3(0, 0, 1) },
    sh: { value: new THREE.Vector2() }, tex: { value: new THREE.Vector2(D0.tw, D0.th) }, tone: { value: HJ.tone ?? 0.97 },
    cyl: { value: new THREE.Vector3(...(HJ.cyl || [7.0, 1.0, 0.25])) }, jaw: { value: null }, jawSh: { value: new THREE.Vector2() }, jawK: { value: HJ.jawShadow ?? 0.5 },
    shade: { value: new THREE.Vector2(...(HJ.shade || [0.72, 0.36])) }, light: { value: new THREE.Vector3(...(HJ.light || [-0.5, 0.35, 1])) },
    colC: { value: new THREE.Vector4(0, 1e5, -1e5, 1) }, colF: { value: new THREE.Vector2(0, 1) }, colW: { value: new THREE.Vector3(0, 0, 1) }, colS: { value: new THREE.Vector2(HJ.colSwing ?? 0.5, HJ.colShade ?? 0.85) } };
  neckU.cyl.value.multiplyScalar(meshUnit);
  const neckMat = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false, transparent: true, depthWrite: true });
  neckMat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, { uCyl: neckU.cyl, uA: neckU.axisA, uB: neckU.axisB, uNarrow: neckU.narrow, uEdge: neckU.edge, uExt: neckU.ext, uK: neckU.k,
      uG: neckU.g, uSh: neckU.sh, uTex: neckU.tex, uTone: neckU.tone, uShade: neckU.shade, uLight: neckU.light, uJaw: neckU.jaw, uJawSh: neckU.jawSh, uJawK: neckU.jawK, uColC: neckU.colC, uColF: neckU.colF, uColW: neckU.colW, uColS: neckU.colS });
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nattribute float neckF; varying float vNeck; varying vec3 vNv; varying vec3 vMp; uniform vec3 uA; uniform vec3 uB; uniform float uNarrow;")
      .replace("#include <skinning_vertex>", `#include <skinning_vertex>
        vMp = transformed;
        { vec3 d = normalize(uB - uA); vec3 c = uA + d * dot(transformed - uA, d); transformed = c + (transformed - c) * uNarrow; }
        vNeck = neckF;`)
      .replace("#include <fog_vertex>", "#include <fog_vertex>\nvNv = normalize(normalMatrix * objectNormal);");
    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", `#include <common>
        varying float vNeck; varying vec3 vNv; varying vec3 vMp; uniform float uEdge; uniform vec3 uA; uniform vec3 uB; uniform vec3 uCyl; uniform sampler2D uExt; uniform vec3 uK; uniform vec3 uG; uniform vec2 uSh;
        uniform vec2 uTex; uniform float uTone; uniform vec2 uShade; uniform vec3 uLight; uniform sampler2D uJaw; uniform vec2 uJawSh; uniform float uJawK; uniform vec4 uColC; uniform vec2 uColF; uniform vec3 uColW; uniform vec2 uColS;`)
      .replace("#include <color_fragment>", `#include <color_fragment>
        if (vNeck < 0.5) discard;
        { vec3 ax = uB - uA; float L = length(ax); vec3 d = ax / L; float t = dot(vMp - uA, d); float r = length(vMp - uA - d * t);
          // a cylinder round the neck axis, up to just above the head joint, with antialiased (0.25 cm) edges
          float aa = uCyl.z;
          diffuseColor.a *= (1.0 - smoothstep(uCyl.x - aa, uCyl.x + aa, r)) * (1.0 - smoothstep(L + uCyl.y - aa, L + uCyl.y + aa, t));
          if (diffuseColor.a < 0.004) discard; }
        { vec2 c = vec2(gl_FragCoord.x * uK.x, uK.z - gl_FragCoord.y * uK.y);       // canvas px, y down
          vec2 r = vec2((c.x - uG.x) / uG.z, (c.y + uG.y) / uG.z) - uSh;            // rig image px (photo neck)
          // round 3: only inside the photo's neck column (the picture's neck width, from the mouth down), centred on the rig's
          // turn axis (a turning head's neck outline stays put while the chin swings), its foot moved with the neck shift
          float colSh = 1.0;
          { vec2 r0 = r + uSh; float tt = clamp((r0.y - uColF.x) / uColF.y, 0.0, 1.0), kk = r0.y > uColF.x ? tt * tt * (3.0 - 2.0 * tt) : 0.0;
            float cx = uColC.x + kk * uSh.x + (1.0 - kk) * uColS.x * uJawSh.x;
            float hw = uColC.y + uColW.x * smoothstep(uColF.x + uColW.y, uColF.x + uColW.z, r0.y);
            colSh = mix(1.0, uColS.y, pow(clamp(abs(r0.x - cx) / hw, 0.0, 1.0), 2.0));
            diffuseColor.a *= (1.0 - smoothstep(hw - uColC.w, hw + uColC.w, abs(r0.x - cx))) * smoothstep(uColC.z - uColC.w, uColC.z + uColC.w, r0.y - uJawSh.y);
            if (diffuseColor.a < 0.004) discard; }
          vec3 col = texture2D(uExt, vec2(r.x / uTex.x, 1.0 - r.y / uTex.y)).rgb;
          vec2 rj = r + uSh - uJawSh;
          col *= 1.0 - uJawK * texture2D(uJaw, vec2(rj.x / uTex.x, 1.0 - rj.y / uTex.y)).g;
          diffuseColor.rgb = col * colSh * uTone * mix(uEdge, 1.0, smoothstep(0.1, 0.85, abs(vNv.z))) * (uShade.x + uShade.y * max(0.0, dot(normalize(vNv), normalize(uLight))));
          ${HJ.debugBacking ? 'diffuseColor.rgb = vec3(0.0, 1.0, 0.0);' : ''} }`);
  };
  neckMat.customProgramCacheKey = () => "neckBacking";
  withPush(neckMat, "push"); withDQS(neckMat, DQ);
  const under = new THREE.SkinnedMesh(G, [bodyU, neckMat, none]);
  under.bind(mesh.skeleton, mesh.bindMatrix); under.frustumCulled = false;
  under.position.copy(mesh.position); under.quaternion.copy(mesh.quaternion); under.scale.copy(mesh.scale);
  mesh.parent.add(under); under.layers.set(3);

  const scene = new THREE.Scene();
  const lights = {
    key: new THREE.DirectionalLight(0xffffff, L.lights.key), fill: new THREE.DirectionalLight(0xffffff, L.lights.fill),
    rim: new THREE.DirectionalLight(0xffffff, L.lights.rim),
  };
  lights.key.position.fromArray(L.lights.keyDir); lights.fill.position.fromArray(L.lights.fillDir); lights.rim.position.fromArray(L.lights.rimDir);
  for (const l of Object.values(lights)) { scene.add(l); l.layers.enable(3); l.layers.enable(4); }
  if (environment) { scene.environment = environment; scene.environmentIntensity = L.lights.env; }
  const root = new THREE.Group(); scene.add(root);
  // fix step: the page's camera is at eye height, the picture's at chest height (photo.json camera): from the page the
  // shoulder tops, the collar's top and the collar back show more than in the picture (the shoulder line squarer and
  // higher, collar edges rising beside the neck). The body leans toward the camera by look.photo.lean deg (default the
  // difference of the two cameras' view elevations at the bust, about 2 deg), pivoting at the chest, so the page sees it
  // as the picture's camera did. The head rig is 2D and follows the eyes, unaffected.
  if (PH && L.photo.lean !== 0) {
    const pc = PH.meta.camera, yb = 140, lean = L.photo.lean ?? (Math.atan2(148 - yb, 440) + Math.atan2(yb - pc.C[1], pc.C[2])) * 180 / Math.PI;
    const piv = new THREE.Group(), off = new THREE.Group(); piv.position.set(0, yb, 0); off.position.set(0, -yb, 0);
    piv.rotation.x = lean * Math.PI / 180; root.add(piv); piv.add(off); off.add(obj); PH.lean = lean;
  } else root.add(obj);
  const rscene = new THREE.Scene(); rscene.add(rig.group);

  const bone = (n) => obj.getObjectByName(n);
  const B = { head: bone("Bip01_Head"), neck: bone("Bip01_Neck"), spine2: bone("Bip01_Spine2"), spine1: bone("Bip01_Spine1"),
    eyeR: bone("Bip01_REye"), eyeL: bone("Bip01_LEye") };
  obj.updateMatrixWorld(true);
  const restQ = new THREE.Quaternion(); B.head.getWorldQuaternion(restQ);      // bind pose: the face looks at the camera
  const restInv = restQ.clone().invert();
  const D = rig.data, ipdRig = Math.hypot(D.irises[1].c[0] - D.irises[0].c[0], D.irises[1].c[1] - D.irises[0].c[1]);
  // (c) the neck pivot: a point of the photo's lower neck (weight 0: the head turn does not move it), fixed to the chest
  //     (the neck bone's parent) where it sits in the bind pose. Each frame the photo's neck is moved onto it
  //     (rig.shiftNeck), while the head follows the avatar's eyes, so the head pivots on the neck.
  const eyeCentroid = () => { let lx = 0, ly = 0, c = 0;
    for (const E of rig.eyes) { const arr = E.apAttr.array; for (let i = 0; i < arr.length; i += 3) { lx += arr[i]; ly += arr[i + 1]; c++; } }
    return [lx / c, ly / c]; };
  var self_col = null;
  const anchorRig = [D.pivot[0], D.chin + (HJ.anchorY ?? 0.3) * D.F];      // rig px, y down
  const anchorLocal = new THREE.Vector3();
  const collarRef = [[D.pivot[0], D.chin + 0.75 * D.F], [D.pivot[0] - 0.55 * D.F, D.chin + 0.2 * D.F], [D.pivot[0] + 0.55 * D.F, D.chin + 0.2 * D.F]], collarRefLocal = [];
  // round 3 (photo body): the anchor is taken in the picture's fitted pose, so at that pose the photo neck sits exactly
  // where the picture has it on the picture-projected chest (no shift); in the bind pose the chest's yaw differs by up
  // to 20 deg and the neck came out shifted by up to 2 cm. head.join.anchorAt: "bind" = the round-2 way.
  const vMat0 = new Int8Array(mesh.geometry.attributes.position.count).fill(-1);
  for (const gr of mesh.geometry.groups) for (let i = gr.start; i < gr.start + gr.count; i++) vMat0[mesh.geometry.index ? mesh.geometry.index.getX(i) : i] = gr.materialIndex;
  const fitSave = [];
  if (PH && (HJ.anchorAt ?? "fit") === "fit") {
    for (const [n, fv] of Object.entries(PH.meta.fitPose)) { const o = obj.getObjectByName(n); if (!o) continue;
      fitSave.push([o, o.quaternion.clone(), o.position.clone()]); o.quaternion.fromArray(fv.q); o.position.fromArray(fv.p); }
    obj.updateMatrixWorld(true);
  }
  // fix step: the arms' orientation in the chest's frame at the fitted pose (a moved arm takes the clean sleeve)
  const armBones = PH ? ["L", "R"].map((sd) => ["UpperArm", "Forearm"].map((nm) => obj.getObjectByName(`Bip01_${sd}_${nm}`))) : [];
  const relQ = (o, out) => { const qc = new THREE.Quaternion(); B.spine2.getWorldQuaternion(qc); o.getWorldQuaternion(out); return out.premultiply(qc.invert()); };
  const armFit = armBones.map((side) => side.map((o) => (o ? relQ(o, new THREE.Quaternion()) : null)));
  {
    rig.update({});
    const [lx0, ly0] = eyeCentroid();
    const e1 = new THREE.Vector3(), e2 = new THREE.Vector3();
    B.eyeR.getWorldPosition(e1); B.eyeL.getWorldPosition(e2);
    const f = L.head.scale * e1.distanceTo(e2) / ipdRig, E = e1.clone().add(e2).multiplyScalar(0.5);
    const ox = f * (L.head.dx * 100 + anchorRig[0] - lx0), oy = -f * (L.head.dy * 100 - (-anchorRig[1] - ly0));
    const P = E.clone().add(new THREE.Vector3(ox, oy, 0));
    const toChest = B.neck.parent.matrixWorld.clone().invert();
    anchorLocal.copy(P).applyMatrix4(toChest);
    // fix step: three chest points of the collar patch (rig px at the fitted pose -> the chest's local space, as the
    // anchor), whose screen positions give the patch its 2D affine each frame (it follows the chest's turn, lean and roll)
    // at the depth of the body's front surface there (not the eyes' plane, 10-15 cm in front of the collar: a chest
    // turn swung such points, and the patch, further than the collar itself)
    const surf = [];
    if (PH) { const vp = new THREE.Vector3(), Pa = mesh.geometry.attributes.position;
      for (let i = 0; i < Pa.count; i += 2) { if (vMat0[i] !== 0) continue; mesh.getVertexPosition(i, vp); vp.applyMatrix4(mesh.matrixWorld); surf.push(vp.x, vp.y, vp.z); } }
    for (const [rx, ry] of collarRef) {
      const Q = E.clone().add(new THREE.Vector3(f * (L.head.dx * 100 + rx - lx0), -f * (L.head.dy * 100 - (-ry - ly0)), 0));
      if (HJ.collarDepth !== "eyes") { let zb = -1e9; for (let i = 0; i < surf.length; i += 3) if (Math.abs(surf[i] - Q.x) < 1.5 && Math.abs(surf[i + 1] - Q.y) < 1.5 && surf[i + 2] > zb) zb = surf[i + 2]; if (zb > -1e9) Q.z = zb; }
      collarRefLocal.push(Q.applyMatrix4(toChest));
    }
  }
  if (fitSave.length) { for (const [o, q0, p0] of fitSave) { o.quaternion.copy(q0); o.position.copy(p0); } obj.updateMatrixWorld(true); }

  // the backing's colour: the photo's own lower-face and neck skin, extended outward (pull-push fill) into a small
  // texture the backing samples at the rig position under each pixel, so the backing continues the photo's neck.
  try { neckU.ext.value = extendSkin(rig, D, HJ); } catch (e) { console.warn("neck backing texture", e); }
  // the neck column (round 3, photo heads): the picture's neck edges just under the chin (rig base alpha > 0.5, from the
  // pivot outward, rows chin+0.04F..0.14F, median), plus head.join.colMargin F each side; top at chin - colTop F
  // round 3 (photo heads): the picture's own head-and-neck crop in rig coordinates (rig/<slug>-neck.png, photo/tools/
  // neckpic.py). The rig's neck is only the lit centre of the picture's neck (the shadowed sides were never in it);
  // drawn as a plane under the photo head it gives back the whole neck, as in the picture, at rest; while the head turns
  // the face swings over it and it stays on the chest (moved with the neck shift).
  let neckPic = null;
  if (PH && HJ.neckPic !== false) {
    try { neckPic = await TL.loadAsync(`${base}${typeof HJ.neckPic === "string" ? HJ.neckPic : `${rigDir}${slug}-neck.png`}`); neckPic.colorSpace = THREE.SRGBColorSpace; }
    catch (e) { console.warn("neck picture", e); neckPic = null; }
  }
  if (HJ.column !== false && PH) try {
    const img = neckPic ? neckPic.image : rig.mesh.material.map.image, w = D.tw, h = D.th;
    const cv = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
    const g = cv.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0, w, h);
    const L0 = [], R0 = [];
    for (let f = 0.04; f <= 0.141; f += 0.02) {
      const y = Math.round(D.chin + f * D.F), row = g.getImageData(0, y, w, 1).data, x0 = Math.round(D.pivot[0]);
      if (row[4 * x0 + 3] < 128) continue;
      let l = x0, r = x0; while (l > 0 && row[4 * (l - 1) + 3] >= 128) l--; while (r < w - 1 && row[4 * (r + 1) + 3] >= 128) r++;
      L0.push(l); R0.push(r);
    }
    if (L0.length) {
      const med = (a) => a.sort((p, q) => p - q)[a.length >> 1], l = med(L0), r = med(R0), m = (HJ.colMargin ?? 0.03) * D.F;
      neckU.colC.value.set((l + r) / 2, (r - l) / 2 + m, D.chin - (HJ.colTop ?? 0.3) * D.F, (HJ.colSoft ?? 0.025) * D.F);
      neckU.colF.value.set(D.chin, ((HJ.rig && HJ.rig.neckFall) || 0.25) * D.F);
      { const fl = HJ.colFlare || [0, 0.2, 0.7]; neckU.colW.value.set(fl[0] * D.F, fl[1] * D.F, fl[2] * D.F); }  // the neck's base flares to the shoulders
      self_col = { l, r, w: (r - l) / D.F };
    }
  } catch (e) { console.warn("neck column", e); }
  let neckPlane = null;
  let neckPlane2 = null;
  const planeMat = (win, noFace = false) => {
    const pm = new THREE.MeshBasicMaterial({ map: neckPic, transparent: true, depthTest: false, depthWrite: false, toneMapped: false, side: THREE.DoubleSide });
    pm.onBeforeCompile = (sh) => {
      sh.uniforms.uWin = { value: new THREE.Vector2(...win) }; sh.uniforms.uPF = { value: (HJ.planeFall ?? 0.2) * D.F }; sh.uniforms.uNoFace = { value: noFace ? 1 : 0 };
      Object.assign(sh.uniforms, { uExt: neckU.ext, uMask: { value: rig.over.material.alphaMap }, uTex: neckU.tex, uSh: neckU.sh, uJaw: neckU.jaw, uJawSh: neckU.jawSh,
        uJawK: neckU.jawK, uColC: neckU.colC, uColF: neckU.colF, uColW: neckU.colW, uColS: neckU.colS, uTone: neckU.tone, uDbg: { value: HJ.debugPlane ? 1 : 0 } });
      sh.fragmentShader = sh.fragmentShader
        .replace("#include <common>", `#include <common>
          uniform sampler2D uExt; uniform sampler2D uMask; uniform vec2 uTex; uniform vec2 uSh; uniform sampler2D uJaw; uniform vec2 uJawSh; uniform float uJawK;
          uniform vec4 uColC; uniform vec2 uColF; uniform vec3 uColW; uniform vec2 uColS; uniform float uTone; uniform float uDbg; uniform vec2 uWin; uniform float uNoFace; uniform float uPF;
          vec2 rigUv(vec2 r) { return vec2(r.x / uTex.x, 1.0 - r.y / uTex.y); }`)
        .replace("#include <map_fragment>", `
          vec2 r0 = vec2(vMapUv.x * uTex.x, (1.0 - vMapUv.y) * uTex.y);              // rig px (unturned head)
          // the plane is the chest's: fully moved with the neck shift from planeFall F below the chin (the rig's own
          // neck turns with the jaw over a longer fall; the collar and the picture's neck must not slide apart)
          float tt = clamp((r0.y - uColF.x) / uPF, 0.0, 1.0), kk = r0.y > uColF.x ? tt * tt * (3.0 - 2.0 * tt) : 0.0;
          vec2 rs = r0 - kk * uSh;                                                    // the picture's neck, moved as the rig's neck
          float cx = uColC.x + kk * uSh.x + (1.0 - kk) * uColS.x * uJawSh.x;
          float hw = uColC.y + uColW.x * smoothstep(uColF.x + uColW.y, uColF.x + uColW.z, r0.y);
          float col = (1.0 - smoothstep(hw - uColC.w, hw + uColC.w, abs(r0.x - cx))) * smoothstep(uColC.z - uColC.w, uColC.z + uColC.w, r0.y - uJawSh.y);
          vec4 pic = texture2D(map, rigUv(rs));
          float fm = texture2D(uMask, rigUv(rs)).g;                                   // the picture's face there: never shown
          vec3 ext = texture2D(uExt, rigUv(r0 - uSh)).rgb * uTone * (1.0 - uJawK * texture2D(uJaw, rigUv(r0 - uJawSh)).g);
          col *= 1.0 - smoothstep(uWin.x, uWin.y, rs.y);
          col *= 1.0 - uNoFace * fm;
          diffuseColor = vec4(mix(pic.rgb, ext, fm), col * mix(pic.a, 1.0, fm) * opacity);
          if (uDbg > 0.5) diffuseColor.rgb = mix(vec3(0.0, 0.6, 1.0), vec3(1.0, 0.5, 0.0), fm);
          if (diffuseColor.a < 0.004) discard;`);
    };
    pm.customProgramCacheKey = () => "neckPlane";
    return pm;
  };
  if (neckPic) {
    const pg = new THREE.PlaneGeometry(D.tw, D.th);
    neckPlane = new THREE.Mesh(pg, planeMat([1e6, 1e6 + 1]));
    neckPlane.position.set(D.tw / 2, -D.th / 2, -2000); neckPlane.renderOrder = -1; neckPlane.frustumCulled = false;
    rig.group.add(neckPlane); neckPlane.layers.set(0);
    // and the picture's neck skin again in the overlay pass (under the lower face, never the face itself): nothing of
    // the body (a collar's or lapel's edge rising beside the neck from the page's higher camera, the collar's back at a
    // turn) covers the picture's neck below the jaw; the skin mask keeps the picture's collar, blouse and lapels out of
    // it; it fades out from chin + upperNeck[0] F to [1] F (default 0.06-0.16: above a shirt collar; an open neckline
    // can take it all the way down)
    // with the collar patch (photo bodies) it only shows while the patch is faded out (head or chest turned)
    if (HJ.upperNeck !== false) {
      const un = HJ.upperNeck || [0.06, 0.16];
      neckPlane2 = new THREE.Mesh(pg, planeMat([D.chin + un[0] * D.F, D.chin + un[1] * D.F], true));
      neckPlane2.position.copy(neckPlane.position); neckPlane2.renderOrder = 2; neckPlane2.frustumCulled = false;
      rig.group.add(neckPlane2); neckPlane2.layers.set(1);
    }
  }
  // ---- fix step: the collar patch. Round 3 left the body's own collar geometry beside the neck: from the page's higher
  // camera and at turns its tops, the collar back's cut and seams rose as white or dark ticks and shards, and Amahle's
  // skin-only neck overlay left a dark line on her blouse. In a zone round the neck (head.join.collar: x half-widths at
  // the top and the bottom, bottom and feather in F below the chin) the body is now replaced by the picture itself
  // (rig/<slug>-collar.png: the picture's matte crop, photo/tools/neckpic.py --collar): (1) an eraser takes away every
  // body pixel there that the picture does not cover (the shards beside the neck, outside the picture's silhouette),
  // (2) the patch draws the picture over the body there (collar, lapels, blouse V, neck). Both only where the body won
  // its pass (stencil 1), never over the photo head; both follow the chest by a 2D affine from three chest points (the
  // chest's turn, lean and roll); hands come back over them in pass 6. At rest the zone is the picture, pixel for pixel.
  let collarTex = null; const CZ = PH && HJ.collar !== false ? { x: [0.72, 0.42], bottom: 0.62, top: 0.03, fe: 0.1, ex: 0.6, erase: 0.32, hx: [0.62, 0.4], hb: 0.4, ...(HJ.collar || {}) } : null;
  const collarU = { aff: { value: new THREE.Matrix3() }, clear: { value: new THREE.Vector3(1, 1, 1) }, k: { value: 1 }, ek: { value: 1 }, kb: { value: 1 } };
  if (CZ) {
    try { collarTex = await TL.loadAsync(`${base}${typeof CZ.file === "string" ? CZ.file : `${rigDir}${slug}-collar.png`}`); collarTex.colorSpace = THREE.SRGBColorSpace; }
    catch (e) { console.warn("collar picture", e); collarTex = null; }
  }
  const collarMeshes = [];
  if (collarTex && collarRefLocal.length === 3) {
    const pg = new THREE.PlaneGeometry(D.tw, D.th);
    // stencil bits (the rig's own eye apertures use 1): 2 = the body won this pixel (pass 4), 4 = the photo head (pass 2)
    const mk = (erase, onBody = true) => {
      const m = new THREE.MeshBasicMaterial({ map: collarTex, transparent: true, depthTest: false, depthWrite: false, toneMapped: false, side: THREE.DoubleSide,
        stencilWrite: true, stencilRef: onBody ? 2 : 0, stencilFuncMask: 6, stencilFunc: THREE.EqualStencilFunc, stencilWriteMask: 0, stencilZPass: THREE.KeepStencilOp });
      if (erase) Object.assign(m, { blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
        blendSrcAlpha: THREE.ConstantAlphaFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor, blendAlpha: 1 });
      m.onBeforeCompile = (sh) => {
        Object.assign(sh.uniforms, { uAff: collarU.aff, uClear: collarU.clear, uK: erase ? collarU.ek : onBody ? collarU.k : collarU.kb, uMask: { value: rig.over.material.alphaMap }, uTex: neckU.tex,
          uZ: { value: erase ? new THREE.Vector4(CZ.ex * D.F, CZ.ex * D.F, CZ.erase * D.F, 0.8 * CZ.fe * D.F) : onBody ? new THREE.Vector4(CZ.x[0] * D.F, CZ.x[1] * D.F, CZ.bottom * D.F, CZ.fe * D.F)
            : new THREE.Vector4(CZ.hx[0] * D.F, CZ.hx[1] * D.F, CZ.hb * D.F, CZ.fe * D.F) }, uTop: { value: CZ.top * D.F }, uC: { value: new THREE.Vector2(0, D.chin) },
          uCx: neckU.colC, uDbgC: { value: HJ.collarDebug ? 1 : 0 } });
        sh.fragmentShader = sh.fragmentShader
          .replace("#include <common>", `#include <common>
            uniform mat3 uAff; uniform vec3 uClear; uniform float uK; uniform sampler2D uMask; uniform vec2 uTex; uniform vec4 uZ; uniform float uTop; uniform vec2 uC; uniform vec4 uCx; uniform float uDbgC;
            vec2 rigUv(vec2 r) { return vec2(r.x / uTex.x, 1.0 - r.y / uTex.y); }`)
          .replace("#include <map_fragment>", `
            vec2 r0 = vec2(vMapUv.x * uTex.x, (1.0 - vMapUv.y) * uTex.y);              // rig px where this fragment is now
            vec2 rs = (uAff * vec3(r0, 1.0)).xy;                                        // the picture's rig px (the chest moved)
            float dy = rs.y - uC.y, ax = abs(rs.x - uCx.x);
            float hw = mix(uZ.x, uZ.y, smoothstep(0.25 * uZ.z, uZ.z, dy));
            float zone = smoothstep(uTop, uTop + 0.5 * uZ.w, dy) * (1.0 - smoothstep(uZ.z - uZ.w, uZ.z, dy)) * (1.0 - smoothstep(hw - uZ.w, hw, ax));
            vec4 pic = texture2D(map, rigUv(rs));
            float fm = texture2D(uMask, rigUv(rs)).g;
            ${erase ? `diffuseColor = vec4(uClear, zone * (1.0 - smoothstep(0.25, 0.6, pic.a)) * uK);` : `diffuseColor = vec4(pic.rgb, zone * pic.a * (1.0 - fm) * uK);`}
            if (uDbgC > 0.5) diffuseColor = vec4(${erase ? "1.0, 0.0, 1.0" : "0.0, 1.0, 0.3"}, diffuseColor.a * 0.6);
            if (diffuseColor.a < 0.004) discard;`);
      };
      m.customProgramCacheKey = () => (erase ? "collarErase" : "collarPatch");
      const me = new THREE.Mesh(pg, m);
      me.position.set(D.tw / 2, -D.th / 2, -1000); me.renderOrder = erase ? 0 : onBody ? 1 : 0.5; me.frustumCulled = false; me.layers.set(1);
      rig.group.add(me); collarMeshes.push(me); return me;
    };
    mk(true); mk(false);
    // (3) at rest, the picture also where nothing was drawn (or only the underlay): the holes the collar back's cut left
    // beside the neck, a picture's collar standing higher than the body's; inner zone only, faded out under gestures
    if (CZ.holes !== false) mk(false, false);
    // the body pass marks its pixels (2, clearing the head's 4); the photo head marks 4 (opaque texels only: alphaTest)
    for (const m of [body, PH && PH.chestMesh && PH.chestMesh.material].filter(Boolean)) Object.assign(m, { stencilWrite: true, stencilRef: 2, stencilWriteMask: 6, stencilFunc: THREE.AlwaysStencilFunc, stencilZPass: THREE.ReplaceStencilOp });
    for (const m of [rig.mesh.material, neckPlane && neckPlane.material].filter(Boolean)) Object.assign(m, { stencilWrite: true, stencilRef: 4, stencilWriteMask: 4, stencilFunc: THREE.AlwaysStencilFunc, stencilZPass: THREE.ReplaceStencilOp });
  }
  // the jaw's shadow on the neck: the face mask blurred, sampled where the jaw is now (moved with the chin landmark)
  try {
    const mi = rig.over.material.alphaMap.image, k = 0.25, w = Math.ceil(D.tw * k), h = Math.ceil(D.th * k);
    const cv = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
    const g = cv.getContext("2d"); g.filter = `blur(${((HJ.jawBlur ?? 0.045) * D.F * k).toFixed(2)}px)`; g.drawImage(mi, 0, 0, w, h);
    const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.NoColorSpace; t.generateMipmaps = false; t.minFilter = THREE.LinearFilter;
    neckU.jaw.value = t;
  } catch (e) { console.warn("jaw shadow", e); }

  const mixer = new THREE.AnimationMixer(obj);
  const motion = new Motion(mixer, L.gender, base, obj, B);
  motion.headCfg = L.head; // motion: the eyes compensate what the photo head shows (same yawK, soft clamps)
  await motion.ready;
  // r4 (hands-dev): soft sleeve folds when an arm is raised or bent (shade only; look.sleeves === false or opts.sleeves
  // false switches them off). The skinning itself is the DQS above (withDQS), applied once.
  const updateSleeves = (sleeves ?? L.sleeves) === false ? null : applySleeves(obj, mesh);

  const self = {
    slug, look: L, scene, rscene, root, obj, mesh, occ, rig, join: { hands, under, neckMat, neckU, pushU, neckPlane, neckPlane2 }, mixer, motion, bones: B, lights, material: body,
    // look target in canvas pixels ([x, y]) or null to look at the viewer; gaze/blink/brow drive the face rig
    face: { gaze: { x: 0, y: 0 }, blink: 0, brow: 0 },
    pose: { yaw: 0, pitch: 0, roll: 0, S: 1, eyes: [0, 0] },
    opacity: 1,
    // photo body: the picture's fitted pose (for proof renders: freezeFit = true holds the skeleton in it and the photo
    // head unturned, eyes ahead), its camera and light
    photo: PH ? PH.meta : null, freezeFit: false, neckColumn: self_col,
  };
  const fitBones = PH ? Object.entries(PH.meta.fitPose).map(([n, v]) => [obj.getObjectByName(n), v]).filter(([o]) => o) : [];
  const qa = new THREE.Quaternion(), qrel = new THREE.Quaternion(), eul = new THREE.Euler(), a = new THREE.Vector3(), b = new THREE.Vector3(), v = new THREE.Vector3();
  // round 3 (photo body): the picture's posture as a layer on the motion. The photo fit found the picture's pose as small
  // local rotations from the motion's neutral pose (spine, neck: up to 9 deg; clavicles, arms: up to 39 deg, the
  // picture's lower shoulders and hanging arms). Each frame those offsets are applied on top of the motion (local,
  // right-multiplied: q * neutral^-1 * fit), the torso always, the shoulders and arms faded out under any gesture
  // (motion's gesture weights) so the authored hello/thumb/cheer are untouched. The head keeps the world orientation
  // the motion gave it (look-at, photo-head caps). So at rest the bust stands as in the picture, and the photo neck
  // meets the chest where the picture has it. look.photo.fitLayer: { torso, arms, pelvis } weights, false = off.
  const FL = PH && L.photo.fitLayer !== false ? { torso: 1, arms: 1, pelvis: 1, ...(L.photo.fitLayer || {}) } : null;
  const fitLayer = [];
  if (FL) {
    const grp = (n) => /_(Spine\d?|Neck)$/.test(n) ? "torso" : /_(Clavicle|UpperArm|Forearm)$/.test(n) ? "arms" : /_Pelvis$/.test(n) ? "pelvis" : null;
    for (const [n, fv] of Object.entries(PH.meta.fitPose)) {
      const g = grp(n), o = obj.getObjectByName(n), nq = motion.neutral && motion.neutral[n];
      if (!g || !o || !nq || !FL[g]) continue;
      const d = nq.q.clone().invert().multiply(new THREE.Quaternion().fromArray(fv.q)).normalize();
      if (d.w < 0) { d.x = -d.x; d.y = -d.y; d.z = -d.z; d.w = -d.w; }
      fitLayer.push({ o, d, g, w: FL[g], q: new THREE.Quaternion().fromArray(fv.q) });
    }
  }
  const _qI = new THREE.Quaternion(), _qd = new THREE.Quaternion(), _qh = new THREE.Quaternion(), _qp = new THREE.Quaternion(), _vF = new THREE.Vector3(), _qw = new THREE.Quaternion();
  // a world-space rotation q applied to a bone (its world matrices updated)
  const rotW = (o, q) => { o.parent.getWorldQuaternion(_qp); o.getWorldQuaternion(_qw); _qw.premultiply(q); o.quaternion.copy(_qp.invert().multiply(_qw)); o.updateMatrixWorld(true); };
  const BC = { clavR: obj.getObjectByName("Bip01_R_Clavicle"), clavL: obj.getObjectByName("Bip01_L_Clavicle"), armR: obj.getObjectByName("Bip01_R_UpperArm"), armL: obj.getObjectByName("Bip01_L_UpperArm") };
  const frontArms = ["R", "L"].flatMap((s) => ["UpperArm", "Forearm", "Hand"].map((n) => obj.getObjectByName(`Bip01_${s}_${n}`))).filter(Boolean).map((o) => ({ o, q: new THREE.Quaternion() }));
  let lastGw = 0;
  const applyFitLayer = () => {
    if (!fitLayer.length) return;
    let gw = 0; for (const g of motion.gestures || []) gw = Math.max(gw, g.fade ? g.fade.w : 0);
    obj.updateMatrixWorld(true); B.head.getWorldQuaternion(_qh);
    // r4: gestures with frontArms (cheer, thumbs-up: motion.js MOTION) keep the arms' world orientation the motion gave
    // them (designed for a body square to the viewer): the posture layer turns the chest up to 20-30 deg (the men's
    // pictures stand turned), which carried the left arm forward and turned its fist side-on (a claw) while the right one
    // faced the viewer. Only the shoulders move with the posture; the fists face the viewer as authored, both alike.
    let fa = 0; for (const g of motion.gestures || []) if (g.s && g.s.frontArms) fa = Math.max(fa, g.fade ? g.fade.w * g.s.frontArms : 0);
    if (fa > 1e-3) for (const a of frontArms) a.o.getWorldQuaternion(a.q);
    // fix step: at rest (no gesture, no talking hand, no chest turn of the look-at) the shoulders and arms are moreover
    // pulled toward the fitted pose itself (absArms) and the spine part way (absTorso): the idle takes' own clavicle and
    // spine poses differ from the motion's neutral, so the offset alone left a shoulder up to 5 cm off the picture
    const tk = 1 - Math.min(1, (motion.talkW || 0) / 0.4), lk = motion.lk || {}, chestT = Math.abs((lk.spY && lk.spY.x) || 0) + Math.abs((lk.spP && lk.spP.x) || 0);
    const absA = (FL.absArms ?? 0.8) * (1 - gw) * tk, absT = (FL.absTorso ?? 0.4) * (1 - gw) * (1 - Math.min(1, Math.max(0, (chestT - 0.02) / 0.08)));
    for (const f of fitLayer) {
      const w = f.w * (f.g === "arms" ? 1 - gw : 1); if (w <= 1e-3) continue;
      _qd.copy(_qI).slerp(f.d, w); f.o.quaternion.multiply(_qd);
      const ab = f.g === "arms" ? absA : f.g === "torso" ? absT : 0;
      if (ab > 1e-3) f.o.quaternion.slerp(f.q, ab * f.w);
    }
    if (fa > 1e-3) { obj.updateMatrixWorld(true);
      for (const a of frontArms) { a.o.parent.getWorldQuaternion(_qp); a.o.getWorldQuaternion(_qw); _qw.slerp(a.q, fa); a.o.quaternion.copy(_qp.invert().multiply(_qw)); a.o.updateMatrixWorld(true); } }
    // fix step: look.photo.restClav [right, left] deg: at rest the clavicle lowered (+) about the body's forward axis,
    // the upper arm turned back so the arm hangs as before: the shoulder line measured against the picture at the page's
    // camera (tools/fix_rest.py) after the posture layer
    const RC = L.photo.restClav;
    if (RC && (1 - gw) * tk > 1e-3) {
      obj.updateMatrixWorld(true);
      for (let sd = 0; sd < 2; sd++) { const deg = RC[sd] || 0; if (!deg) continue;
        const cl = sd ? BC.clavL : BC.clavR, ua = sd ? BC.armL : BC.armR; if (!cl || !ua) continue;
        obj.getWorldQuaternion(_qa2); const fwd = _vF.set(0, 0, 1).applyQuaternion(_qa2);
        _qd.setFromAxisAngle(fwd, (sd ? -1 : 1) * deg * Math.PI / 180 * (1 - gw) * tk);
        rotW(cl, _qd); _qd.invert(); rotW(ua, _qd); }
    }
    obj.updateMatrixWorld(true);
    B.head.parent.getWorldQuaternion(_qp); B.head.quaternion.copy(_qp.invert().multiply(_qh));
    lastGw = gw;
  };

  // fix step (photo companions): a calmer idle. At rest the picture faces the camera squarely with the body under the
  // face; the motion's idle life (weight shifts, the takes' own hip sway, head balance drifts, the takes' head motion,
  // the head's share of the idle glances) turned the head up to 8 deg and moved the body up to 23 css px against it.
  // Scaled per companion while its motion updates (the motion module's constants are put back right after, so other
  // users of motion.js are unchanged). look.photo.rest: { weight, root, balance, keep, glanceHead } (false = off).
  const RS = PH && L.photo.rest !== false ? { weight: 0.2, root: 0.2, balance: 0.25, keep: 0.15, glanceHead: 0.04, ...(L.photo.rest || {}) } : null;
  const withRest = (fn) => {
    if (!RS) return fn();
    const sv = { ws: { ...WEIGHT.sway }, wh: WEIGHT.hips, wsp: WEIGHT.spine, ri: ROOT.idle, b: [BALANCE.yaw, BALANCE.pitch, BALANCE.roll], k: [...KEEP], gh: GLANCE.head };
    for (const g of Object.keys(WEIGHT.sway)) WEIGHT.sway[g] *= RS.weight;
    WEIGHT.hips *= RS.weight; WEIGHT.spine *= RS.weight; ROOT.idle *= RS.root;
    BALANCE.yaw *= RS.balance; BALANCE.pitch *= RS.balance; BALANCE.roll *= RS.balance;
    for (let i = 0; i < 3; i++) KEEP[i] *= RS.keep;
    GLANCE.head = RS.glanceHead;
    try { return fn(); } finally {
      Object.assign(WEIGHT.sway, sv.ws); WEIGHT.hips = sv.wh; WEIGHT.spine = sv.wsp; ROOT.idle = sv.ri;
      [BALANCE.yaw, BALANCE.pitch, BALANCE.roll] = sv.b; for (let i = 0; i < 3; i++) KEEP[i] = sv.k[i]; GLANCE.head = sv.gh;
    }
  };

  // advance motion (mixer, look-at layer, idle life); dt in seconds
  self.update = (dt, cam, W, H, opts = {}) => {
    withRest(() => motion.update(dt, { cam, W, H, look: opts.look, face: self.face }));
    // r4 (face-dev): the face's own life (speech envelope, expressions from the live gestures, micro-motion)
    const FLs = self.faceLife.update(dt, { blink: self.face.blink, gestures: motion.gestures });
    self.faceState = FLs;
    if (!self.freezeFit) applyFitLayer();
    if (PH && armBones.length && !self.freezeFit) {
      obj.updateMatrixWorld(true);
      const am = PH.u.arm.value, A = L.photo.armMove || [0.18, 0.45];
      for (let s = 0; s < 2; s++) { let ang = 0;
        for (let j = 0; j < 2; j++) { const o = armBones[s][j], f = armFit[s][j]; if (!o || !f) continue; relQ(o, _qa2); ang = Math.max(ang, 2 * Math.acos(Math.min(1, Math.abs(_qa2.dot(f))))); }
        const k = Math.min(1, Math.max(0, (ang - A[0]) / (A[1] - A[0]))); am.setComponent(s, k * k * (3 - 2 * k)); }
    }
    if (self.freezeFit && PH) {
      if (PH.u) PH.u.arm.value.set(0, 0);
      for (const [o, v] of fitBones) { o.quaternion.fromArray(v.q); o.position.fromArray(v.p); }
      Object.assign(self.face, { gaze: { x: 0, y: 0 }, blink: 0, brow: 0 });
    }
    obj.updateMatrixWorld(true);
    if (updateSleeves) self.sleeves = updateSleeves();
    { const inv = new THREE.Matrix4().copy(under.matrixWorld).invert();
      B.neck.getWorldPosition(neckU.axisA.value).applyMatrix4(inv); B.head.getWorldPosition(neckU.axisB.value).applyMatrix4(inv); }
    // head pose relative to the rest pose
    B.head.getWorldQuaternion(qa); qrel.multiplyQuaternions(qa, restInv);
    eul.setFromQuaternion(qrel, "YXZ");
    const Hd = L.head;
    let yaw = softClamp(eul.y * Hd.yawK + (opts.extraYaw || 0), Hd.maxYaw);
    let pitch = softClamp(eul.x * Hd.pitchK + (opts.extraPitch || 0), Hd.maxPitch);
    let roll = softClamp(-eul.z * Hd.rollK, Hd.maxRoll);
    if (self.freezeFit && PH) { yaw = 0; pitch = 0; roll = 0; }
    // eye positions on screen
    B.eyeR.getWorldPosition(a); B.eyeL.getWorldPosition(b);
    const sx = (p) => { v.copy(p).project(cam); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H]; };
    const [ax, ay] = sx(a), [bx, by] = sx(b);
    const mx = (ax + bx) / 2, my = (ay + by) / 2;
    // size from the eye distance at the head's depth (undo the foreshortening of a turned head)
    const ipd3 = a.distanceTo(b), mid = a.clone().add(b).multiplyScalar(0.5);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(cam.quaternion);
    const p2 = mid.clone().addScaledVector(up, ipd3); const [, y2] = sx(p2);
    const ipdPx = Math.abs(my - y2);
    const S = Hd.scale * ipdPx / ipdRig;
    const fz = self.freezeFit && PH, FS = fz ? null : self.faceState;
    rig.update({ yaw, pitch, roll, gaze: FS ? { x: self.face.gaze.x + FS.gazeAdd.x, y: self.face.gaze.y + FS.gazeAdd.y } : self.face.gaze,
      blink: self.face.blink, brow: self.face.brow + (FS ? FS.brow : 0), bodyFrac: 0,
      jaw: FS ? FS.jaw : 0, vis: FS ? FS.vis : {}, smile: FS ? FS.smile : 0, smileAsym: FS ? FS.smileAsym : 0, squint: FS ? FS.squint : 0,
      blinkEye: FS ? FS.blinkEye : [0, 0], browEye: FS ? FS.browEye : [0, 0], dPitch: FS ? FS.dPitch : 0, dRoll: FS ? FS.dRoll : 0, dYaw: FS ? FS.dYaw : 0 });
    let lx = 0, ly = 0, c = 0;
    for (const E of rig.eyes) { const arr = E.apAttr.array; for (let i = 0; i < arr.length; i += 3) { lx += arr[i]; ly += arr[i + 1]; c++; } }
    lx /= c; ly /= c;
    rig.group.scale.set(S, S, S);
    rig.group.position.set(mx + Hd.dx * S * 100 - S * lx, -(my + Hd.dy * S * 100) - S * ly, 0);
    // the neck onto its anchor on the chest
    const P = v.copy(anchorLocal).applyMatrix4(B.neck.parent.matrixWorld); const [tx, ty] = sx(P);
    const cx = mx + S * (Hd.dx * 100 + anchorRig[0] - lx), cy = my + S * (Hd.dy * 100 - (-anchorRig[1] - ly));
    const pk = HJ.pivot ?? 1, lim = 0.5 * D.F;
    const shx = Math.max(-lim, Math.min(lim, pk * (tx - cx) / S)), shy = Math.max(-lim, Math.min(lim, pk * (ty - cy) / S));
    rig.shiftNeck(shx, shy); neckU.sh.value.set(shx, shy);
    if (neckPlane) neckPlane.material.opacity = rig.mesh.material.opacity ?? 1;
    // the collar patch is the picture at rest: it fades out as the head or the chest turns away from the picture's pose
    // (head.join.collar.turn [yaw from, to] rad, chestTurn [from, to]); the skin-only upper-neck overlay takes over
    const ssf = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
    const cwT = (CZ && CZ.turn) || [0.05, 0.12], cwC = (CZ && CZ.chestTurn) || [0.04, 0.1], lkc = motion.lk || {};
    const wc = !collarMeshes.length ? 0 : (1 - ssf(cwT[0], cwT[1], Math.abs(yaw) + 0.6 * Math.abs(pitch))) *
      (1 - ssf(cwC[0], cwC[1], Math.abs((lkc.spY && lkc.spY.x) || 0) + Math.abs((lkc.spP && lkc.spP.x) || 0)));
    if (neckPlane2) neckPlane2.material.opacity = (rig.mesh.material.opacity ?? 1) * (1 - wc);
    // the collar patch's affine: the three chest points where they are now (rig px of the current head frame) against
    // where they were at the fitted pose; the patch samples the picture at Minv (r - t)
    if (collarMeshes.length) {
      const gp = rig.group.position, R0 = collarRef, R = collarRefLocal.map((pl) => { const [qx, qy] = sx(v.copy(pl).applyMatrix4(B.neck.parent.matrixWorld)); return [(qx - gp.x) / S, (qy + gp.y) / S]; });
      const a00 = R0[1][0] - R0[0][0], a10 = R0[1][1] - R0[0][1], a01 = R0[2][0] - R0[0][0], a11 = R0[2][1] - R0[0][1];
      const b00 = R[1][0] - R[0][0], b10 = R[1][1] - R[0][1], b01 = R[2][0] - R[0][0], b11 = R[2][1] - R[0][1];
      const bd = b00 * b11 - b01 * b10;
      if (Math.abs(bd) > 1e-6) {
        const i00 = b11 / bd, i01 = -b01 / bd, i10 = -b10 / bd, i11 = b00 / bd;            // Bm^-1
        const m00 = a00 * i00 + a01 * i10, m01 = a00 * i01 + a01 * i11, m10 = a10 * i00 + a11 * i10, m11 = a10 * i01 + a11 * i11;
        collarU.aff.value.set(m00, m01, R0[0][0] - (m00 * R[0][0] + m01 * R[0][1]), m10, m11, R0[0][1] - (m10 * R[0][0] + m11 * R[0][1]), 0, 0, 1);
      }
      const op = rig.mesh.material.opacity ?? 1; collarU.k.value = op * wc; collarU.ek.value = op * wc; collarU.kb.value = op * wc * (1 - lastGw);
      self.dbg_collar = R.map((p) => p.map((x) => +x.toFixed(1)));
    }
    { const pa = rig.mesh.geometry.attributes.position.array, j = 152; neckU.jawSh.value.set(pa[3 * j] - D.v[j][0], -pa[3 * j + 1] - D.v[j][1]); }
    self.dbg = { shift: [+shx.toFixed(1), +shy.toFixed(1)], gw: +lastGw.toFixed(2), collar: self.dbg_collar };
    Object.assign(self.pose, { yaw, pitch, roll, S, eyes: [mx, my] });
  };
  // draw into the current target: photo head, avatar head into depth, body
  // round 2: 1. underlay (two-sided body and the skin neck backing), 2. photo head, 3. avatar head and neck into depth,
  // 4. body, 5. the photo's lower face again over the body (no collar over the chin), 6. hands and forearms again
  // (depth LEQUAL: only where they won pass 4, so a hand in front of the face covers it).
  self.draw = (renderer, cam, ortho) => {
    const m = cam.layers.mask, mo = ortho.layers.mask;
    { const rt = renderer.getRenderTarget(); let w, h;
      if (rt) { w = rt.width; h = rt.height; } else { renderer.getDrawingBufferSize(_v2); w = _v2.x; h = _v2.y; }
      const cw = ortho.right - ortho.left, chh = ortho.top - ortho.bottom;
      neckU.k.value.set(cw / w, chh / h, chh);
      neckU.g.value.set(rig.group.position.x, rig.group.position.y, rig.group.scale.x); }
    if (collarMeshes.length) { const cc = renderer.getClearColor(_cc), ca = renderer.getClearAlpha(); collarU.clear.value.set(cc.r * ca, cc.g * ca, cc.b * ca); collarMeshes[0].material.blendAlpha = ca; }
    if (HJ.underlay !== false) { cam.layers.set(3); renderer.render(scene, cam); renderer.clearDepth(); }
    if (!HJ.debugNoPhoto) { ortho.layers.set(0); renderer.render(rscene, ortho); }
    renderer.clearDepth();
    cam.layers.set(2); renderer.render(scene, cam);
    cam.layers.set(0); renderer.render(scene, cam);
    if (HJ.overlay !== false) {
      ortho.layers.set(1); renderer.render(rscene, ortho);
      cam.layers.set(4); renderer.render(scene, cam);
    }
    cam.layers.mask = m; ortho.layers.mask = mo;
  };
  self.headPoint = () => rig.headPoint();
  // r4 (face-dev): the face life follows the motion's talking layer (motion.talk / setTalking / play("talk"))
  self.faceLife = createFaceLife({ seed: slug });
  { const mt = motion.talk.bind(motion);
    motion.talk = (on, duration) => { self.faceLife.talk(on, duration); return mt(on, duration); }; }
  self.talk = (on, duration) => motion.talk(on, duration);
  self.speak = (text, cps) => { self.faceLife.speak(text, cps); motion.talk(true); };
  self.play = (name, o) => motion.play(name, o);
  return self;
}

export { MOTION };
