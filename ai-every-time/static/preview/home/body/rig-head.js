// 2.5D rig for a companion's real photo (data from prep.py).
// face-dev: drop-in superset of rig-head.js. Adds a talking mouth (the photo mesh is cut along the inner lip line, the
// jaw drops on a harmonic weight field, a procedural mouth interior fills the opening), visemes (open, wide, round,
// closed), a closed-mouth smile with cheek raise, squint, per-eye blink, per-side brows and small head offsets, all 0 at
// rest (then the face is pixel-identical to rig-head.js). createFaceLife() drives them (speech envelope, expressions per
// gesture, idle micro-motion). See face-dev/PATCH.md.
// The photo is a textured mesh; head turns rotate vertices about a neck pivot, weighted so the
// body stays put. Irises are separate discs clipped by the eyelid opening (stencil), so the eyes
// can look around and blink without smearing the photo.
import * as THREE from "three";

const TL = new THREE.TextureLoader();

export async function loadRig(slug, base = "rig/", opts = {}) {
  const data = await (await fetch(`${base}${slug}.json`)).json();
  const [baseTex, irisTex] = await Promise.all([
    TL.loadAsync(`${base}${slug}-base.png`), TL.loadAsync(`${base}${slug}-iris.png`)]);
  for (const t of [baseTex, irisTex]) {
    t.colorSpace = THREE.SRGBColorSpace;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.magFilter = THREE.LinearFilter;
    t.anisotropy = 4;
    t.premultiplyAlpha = false;
  }
  return makeRig(data, baseTex, irisTex, opts);
}

// Lower-face mask in texture space (round 2): white inside the face oval from the jaw line up to just below the eyes,
// pushed `grow` texels past the jaw outline and antialiased over `soft` texels; the top edge fades over 0.08 F (it
// lies on the photo itself, so it never shows).
const OVAL_LOW = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234];
export function faceMask(data, { grow = 2.5, soft = 2.2, scale = 0.5 } = {}) {
  const k = scale, w = Math.ceil(data.tw * k), h = Math.ceil(data.th * k), F = data.F, v = data.v;
  const cv = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
  const g = cv.getContext("2d");
  g.fillStyle = "#000"; g.fillRect(0, 0, w, h);
  // top: below the lowest lower-lid point by 0.06 F
  let yTop = 0; for (const e of data.eyes) for (const i of e.lo) yTop = Math.max(yTop, v[i][1]);
  yTop += 0.06 * F;
  const P = OVAL_LOW.map((i) => [v[i][0] * k, v[i][1] * k]);
  // smooth closed path through the jaw points (quadratic through midpoints), closed high above the top line
  const path = () => {
    g.beginPath();
    g.moveTo(P[0][0], 0);
    g.lineTo(P[0][0], P[0][1]);
    for (let i = 1; i < P.length - 1; i++) { const mx = (P[i][0] + P[i + 1][0]) / 2, my = (P[i][1] + P[i + 1][1]) / 2; g.quadraticCurveTo(P[i][0], P[i][1], mx, my); }
    g.lineTo(P[P.length - 1][0], P[P.length - 1][1]);
    g.lineTo(P[P.length - 1][0], 0);
    g.closePath();
  };
  g.filter = `blur(${(soft * k).toFixed(2)}px)`;
  g.fillStyle = "#fff"; g.strokeStyle = "#fff"; g.lineWidth = 2 * grow * k; g.lineJoin = "round";
  path(); g.fill(); g.stroke();
  g.filter = "none";
  // fade out above the top line (multiply by a vertical gradient)
  g.globalCompositeOperation = "multiply";
  const gr = g.createLinearGradient(0, (yTop - 0.08 * F) * k, 0, yTop * k);
  gr.addColorStop(0, "#000"); gr.addColorStop(1, "#fff");
  g.fillStyle = gr; g.fillRect(0, 0, w, h);
  g.globalCompositeOperation = "source-over";
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.NoColorSpace; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter;
  return t;
}

function lowerLidYAt(x, pts) {
  // pts: [[x,y],...] sorted by x
  if (x <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) {
    if (x <= pts[i][0]) {
      const t = (x - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0] || 1);
      return pts[i - 1][1] + t * (pts[i][1] - pts[i - 1][1]);
    }
  }
  return pts[pts.length - 1][1];
}

// ---- face-dev: mouth cut and deformation fields ------------------------------------------------------------------
// Inner lip landmarks (MediaPipe face mesh, image left to right): upper and lower lines, the two inner corners.
const LIP_UP = [191, 80, 81, 82, 13, 312, 311, 310, 415], LIP_LO = [95, 88, 178, 87, 14, 317, 402, 318, 324], LIP_CORN = [78, 308];
const sstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
// FACE tuning, in F (face heights) unless noted. Exported so a page or tool can tune it.
export const FACE = {
  jawDrop: 0.052,        // chin/lower-lip drop at jaw 1
  neckFall: 0.24,        // below the chin the jaw weight falls to 0 over this (the throat stretches, never tears)
  lipLift: 0.007,        // upper lip raised by "open"
  wideX: 0.018, wideY: 0.004,
  roundK: 0.2, roundY: 0.005,
  closedK: 0.3,          // "closed": lips pressed (each lip compressed toward the lip line by this share; r4 0.22 -> 0.3)
  smileX: 0.02, smileY: 0.025, cheekY: 0.01, smileSigma: 0.05,
  squint: 0.3,           // share of the eye opening the lower lid rises at squint 1
  crease: 0.12,          // nasolabial shading at smile 1 (multiplier dip; r4 0.09 -> 0.12)
  lipLine: 0.32,         // r4: the line between the lips darkened (multiplier dip) when they are pressed ("closed") or smiling
  lipLineW: 0.0045,      // r4: its half width (F)
  lipLineSmile: 0.6,     // r4: share of the smile that counts as pressed lips for the line (closed-mouth smile)
  teethH: 0.03, lowTeethH: 0.014,
};
function buildFace(data, N0, X0, Y0, Z0, opts) {
  const F = data.F, v = data.v;
  // the lip line: the mean of the upper and lower inner points, sorted by x, extended flat past the corners
  const line = [[v[78][0], v[78][1]], ...LIP_UP.map((u, k) => [(v[u][0] + v[LIP_LO[k]][0]) / 2, (v[u][1] + v[LIP_LO[k]][1]) / 2]), [v[308][0], v[308][1]]]
    .sort((a, b) => a[0] - b[0]);
  const lineY = (x) => lowerLidYAt(x, line);
  const xa = line[0][0], xb = line[line.length - 1][0], xm = (xa + xb) / 2;
  // vertices on the cut: the inner lip points and any extra mesh point lying on the line between the corners
  const onCut = new Set([...LIP_UP, ...LIP_LO]);
  for (let i = 468; i < N0; i++) if (X0[i] > xa + 0.5 && X0[i] < xb - 0.5 && Math.abs(Y0[i] - lineY(X0[i])) < 1.6) onCut.add(i);
  const cut = [...onCut].sort((a, b) => X0[a] - X0[b]);
  const dup = new Map(); cut.forEach((i, k) => dup.set(i, N0 + k));
  // triangles touching the cut: below the line (by their centroid) they take the lower copies
  let crossing = 0;
  const tris = data.tris.map((t) => {
    if (!t.some((i) => onCut.has(i))) return t;
    const cx = (X0[t[0]] + X0[t[1]] + X0[t[2]]) / 3, cy = (Y0[t[0]] + Y0[t[1]] + Y0[t[2]]) / 3;
    if (cy - lineY(cx) <= 0.3) return t;
    const r = t.map((i) => (dup.has(i) ? dup.get(i) : i));
    if (r.some((i) => !onCut.has(i) && i < N0 && Y0[i] < lineY(X0[i]) - 0.3)) crossing++;
    return r;
  });
  if (crossing) console.warn(`rig-head-face ${data.slug}: ${crossing} triangles cross the lip line`);
  const N = N0 + cut.length, src = new Int32Array(N);
  for (let i = 0; i < N; i++) src[i] = i < N0 ? i : cut[i - N0];
  const lower = new Uint8Array(N); for (let k = 0; k < cut.length; k++) lower[N0 + k] = 1;
  return { line, lineY, xa, xb, xm, cut, dup, tris, N, src, lower };
}
// harmonic weights on the mesh (Gauss-Seidel): fixed[i] >= 0 pins vertex i to that value
function harmonic(N, tris, fixed, init, iters = 500) {
  const nb = Array.from({ length: N }, () => new Set());
  for (const [a, b, c] of tris) { nb[a].add(b); nb[a].add(c); nb[b].add(a); nb[b].add(c); nb[c].add(a); nb[c].add(b); }
  const off = new Int32Array(N + 1); for (let i = 0; i < N; i++) off[i + 1] = off[i] + nb[i].size;
  const adj = new Int32Array(off[N]); for (let i = 0; i < N; i++) { let k = off[i]; for (const j of nb[i]) adj[k++] = j; }
  const x = Float32Array.from(init);
  for (let i = 0; i < N; i++) if (fixed[i] >= 0) x[i] = fixed[i];
  for (let it = 0; it < iters; it++) for (let i = 0; i < N; i++) {
    if (fixed[i] >= 0 || off[i + 1] === off[i]) continue;
    let s = 0; for (let k = off[i]; k < off[i + 1]; k++) s += x[adj[k]];
    x[i] = s / (off[i + 1] - off[i]);
  }
  return x;
}
function faceFields(data, M, X0, Y0, Z0) {
  const F = data.F, v = data.v, N = M.N, { lineY, xa, xb, xm } = M;
  // jaw: lower lip 1, upper lip / everything above the nose base 0, the jaw outline by depth (0 at the ear, 1 at the
  // chin: the mandible turns about a hinge near the ears), the neck 0 from chin + neckFall down; harmonic in between
  const fixed = new Float32Array(N).fill(-1), init = new Float32Array(N);
  const yNose = v[2][1], chin = data.chin;
  const Dh = (Z0[234] + Z0[454]) / 2, Dc = Z0[152];
  // the jaw outline's half width at height y (for "outside the face" tests)
  const ov = OVAL_LOW.map((i) => v[i]);
  const halfW = (y) => { let w = 0; for (let k = 0; k < ov.length - 1; k++) { const a = ov[k], b = ov[k + 1];
    if ((a[1] - y) * (b[1] - y) <= 0) { const t = (y - a[1]) / (b[1] - a[1] || 1); w = Math.max(w, Math.abs(a[0] + t * (b[0] - a[0]) - xm)); } } return w; };
  for (let i = 0; i < N; i++) {
    const x = X0[i], y = Y0[i], s = M.src[i];
    if (M.lower[i]) { const d = Math.min(1, Math.abs(x - xm) / ((xb - xa) / 2)); fixed[i] = 1 - 0.6 * d * d; continue; }
    if (M.dup.has(i)) { fixed[i] = 0; continue; }
    if (y < yNose + 0.01 * F) { fixed[i] = 0; continue; }
    if (x > xa - 1 && x < xb + 1 && y < lineY(x)) { fixed[i] = 0; continue; }
    if (y > chin + FACE.neckFall * F) { fixed[i] = 0; continue; }
    if (y <= chin) { const hw = halfW(y); if (hw > 0 && Math.abs(x - xm) > hw + 0.03 * F) { fixed[i] = 0; continue; } }
    else if (Math.abs(x - xm) > 0.34 * F) { fixed[i] = 0; continue; }
    init[i] = y > lineY(x) ? 0.5 : 0;
  }
  for (const i of OVAL_LOW) if (v[i][1] > yNose) fixed[i] = Math.min(1, Math.max(0, (Z0[i] - Dh) / (Dc - Dh))) ** 1.2;
  for (const i of [152, 148, 377, 175, 199, 200, 18]) fixed[i] = 1;
  const J = harmonic(N, M.tris, fixed, init);
  // local masks
  const lidLow = Math.max(...data.eyes.flatMap((e) => e.lo.map((i) => v[i][1])));
  const guard = new Float32Array(N), gM = new Float32Array(N), gM2 = new Float32Array(N), gL = new Float32Array(N), gR = new Float32Array(N),
    sL = new Float32Array(N), sR = new Float32Array(N), chL = new Float32Array(N), chR = new Float32Array(N), lipC = new Float32Array(N);
  const mw = v[291][0] - v[61][0], mc = [(v[61][0] + v[291][0]) / 2, (v[0][1] + v[17][1]) / 2];
  const ga = (dx, dy, sx, sy) => Math.exp(-0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2));
  const cornerG = (x, y, c, sig) => { const dy = y - c[1]; return ga(x - c[0], dy, sig, dy < 0 ? sig * 0.6 : sig); };
  const cL = v[61], cR = v[291], kL = v[50], kR = v[280];
  const lipTop = Math.min(...[0, 37, 267, 39, 269].map((i) => v[i][1])), lipBot = v[17][1];
  for (let i = 0; i < N; i++) {
    const x = X0[i], y = Y0[i];
    guard[i] = sstep(lidLow + 0.02 * F, lidLow + 0.1 * F, y);
    gM[i] = ga(x - mc[0], y - mc[1], 0.42 * mw, 0.2 * mw) * guard[i];
    gM2[i] = ga(x - mc[0], y - mc[1], 0.55 * mw, 0.3 * mw) * guard[i];
    gL[i] = cornerG(x, y, cL, 0.045 * F) * guard[i]; gR[i] = cornerG(x, y, cR, 0.045 * F) * guard[i];
    sL[i] = cornerG(x, y, cL, FACE.smileSigma * F) * guard[i]; sR[i] = cornerG(x, y, cR, FACE.smileSigma * F) * guard[i];
    const cg = sstep(lidLow + 0.015 * F, lidLow + 0.07 * F, y);
    chL[i] = ga(x - kL[0], y - kL[1], 0.07 * F, 0.06 * F) * cg; chR[i] = ga(x - kR[0], y - kR[1], 0.07 * F, 0.06 * F) * cg;
    // lip compression ("closed"): a smooth mask over the lips, 0 past the outer lip lines
    const ly = lineY(Math.min(xb, Math.max(xa, x))), d = y - ly, lim = d < 0 ? ly - lipTop : lipBot - ly;
    lipC[i] = (1 - sstep(0.8, 1.6, Math.abs(d) / Math.max(1, lim))) * (1 - sstep(0.5 * mw, 0.62 * mw, Math.abs(x - xm)));
  }
  // nasolabial folds (rest rig px): from beside the nose wing to below-outside the mouth corner, a gentle curve
  const fold = (wing, corner, s) => {
    const A = [v[wing][0] + s * 0.012 * F, v[wing][1] + 0.01 * F], B = [v[corner][0] + s * 0.03 * F, v[corner][1] + 0.045 * F];
    const C = [(A[0] + B[0]) / 2 + s * 0.022 * F, (A[1] + B[1]) / 2];
    return [A, C, B];
  };
  return { J, guard, gM, gM2, gL, gR, sL, sR, chL, chR, lipC, mc, mw, folds: [fold(129, 61, -1), fold(358, 291, 1)] };
}

// colours for the mouth interior, from the picture itself (sRGB samples -> linear): the lips' mean colour (dark cavity,
// tongue) and the inpainted eye whites (teeth, a little warmer and darker: teeth are never as white as sclera in a photo)
function sampleColours(img, data, FM) {
  const v = data.v, w = data.tw, h = data.th;
  const cv = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(w, h) : Object.assign(document.createElement("canvas"), { width: w, height: h });
  const g = cv.getContext("2d", { willReadFrequently: true }); g.drawImage(img, 0, 0, w, h);
  const px = (x, y) => g.getImageData(Math.round(x), Math.round(y), 1, 1).data;
  const avg = (pts) => { const s = [0, 0, 0]; let n = 0; for (const [x, y] of pts) { const d = px(x, y); if (d[3] < 200) continue; s[0] += d[0]; s[1] += d[1]; s[2] += d[2]; n++; } return n ? s.map((c) => c / n / 255) : [0.5, 0.3, 0.3]; };
  // lips: between the outer and inner lip points
  const pairs = [[0, 13], [37, 82], [267, 312], [17, 14], [84, 87], [314, 317], [39, 81], [269, 311], [181, 178], [405, 402]];
  const lip = avg(pairs.map(([a, b]) => [(v[a][0] + v[b][0]) / 2, (v[a][1] + v[b][1]) / 2]));
  // eye whites: points between each iris edge and the eye corners (inpainted sclera in the base)
  const sc = [];
  data.eyes.forEach((e, k) => { const ir = data.irises[k]; for (const ci of e.corners) { const c = v[ci];
    for (const t of [0.45, 0.6]) sc.push([ir.c[0] + (c[0] - ir.c[0]) * t, ir.c[1] + (c[1] - ir.c[1]) * t]); } });
  const scl = avg(sc);
  const lin = (c) => new THREE.Color().setRGB(c[0], c[1], c[2], THREE.SRGBColorSpace);
  const L = lin(lip), Sc = lin(scl);
  const teeth = Sc.clone().lerp(new THREE.Color().setRGB(0.93, 0.86, 0.72, THREE.SRGBColorSpace), 0.25).lerp(L, 0.08).multiplyScalar(0.82);
  const dark = L.clone().multiplyScalar(0.16).lerp(new THREE.Color(0.02, 0.004, 0.004), 0.35);
  const tongue = L.clone().multiplyScalar(0.4).lerp(new THREE.Color(0.2, 0.025, 0.025), 0.35);
  return { lip: L, teeth, dark, tongue };
}

export function makeRig(data, baseTex, irisTex, opts = {}) {
  const N0 = data.v.length;
  // face-dev: the mesh cut along the inner lip line (the lower lip's points get copies at the end: N0..N-1)
  const FM = opts.face === false ? null : (() => {
    const xr = new Float32Array(N0), yr = new Float32Array(N0), zr = new Float32Array(N0);
    for (let i = 0; i < N0; i++) { xr[i] = data.v[i][0]; yr[i] = data.v[i][1]; zr[i] = data.D[i]; }
    return buildFace(data, N0, xr, yr, zr, opts);
  })();
  const N = FM ? FM.N : N0, SRC = FM ? FM.src : null;
  const X0 = new Float32Array(N), Y0 = new Float32Array(N), Z0 = new Float32Array(N), W = new Float32Array(N);
  for (let i = 0; i < N; i++) { const s = SRC ? SRC[i] : i; X0[i] = data.v[s][0]; Y0[i] = data.v[s][1]; Z0[i] = data.D[s]; W[i] = data.w[s]; }
  const FF = FM ? faceFields(data, FM, X0, Y0, Z0) : null;
  const TRIS = FM ? FM.tris : data.tris;
  // round 2: the neck below the chin follows the head turn over a longer fall (opts.neckFall F, rig default ~0.25 F),
  // so the upper neck turns with the jaw (no gap under the far jaw) and the neck bends smoothly onto the collar
  if (opts.neckFall) for (let i = 0; i < N; i++) {
    const t = Math.min(1, Math.max(0, (Y0[i] - data.chin) / (opts.neckFall * data.F)));
    if (Y0[i] > data.chin) W[i] = Math.max(W[i], 1 - t * t * (3 - 2 * t));
  }
  const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N);
  const F = data.F;
  // r4: per-face smile amplitude (look head.join.rig.smileK; Hiroshi's smile barely showed at page size)
  const smileK = opts.smileK ?? 1;
  const px = data.pivot[0], py = data.pivot[1], pz = data.pivot[2] - (opts.pivotBack ?? 0.25) * F;

  // ---- base mesh -------------------------------------------------------------------------
  const pos = new Float32Array(N * 3), uv = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) { uv[2 * i] = X0[i] / data.tw; uv[2 * i + 1] = 1 - Y0[i] / data.th; }
  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(pos, 3); posAttr.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute("position", posAttr);
  geo.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  geo.setIndex(TRIS.flat());
  const baseMat = new THREE.MeshBasicMaterial({ map: baseTex, transparent: true, alphaTest: 0.02, toneMapped: false,
    side: opts.side === "front" ? THREE.FrontSide : opts.side === "back" ? THREE.BackSide : THREE.DoubleSide, depthTest: true, depthWrite: true });
  // round 2: per-vertex fade of the parts a head turn folds away (the far cheek and its edge "wall"): the photo turns
  // transparent where its surface turns from the viewer, over a smooth ramp, instead of showing stretched or folded
  // triangles (the 3D neck backing behind it shows the side of the face and neck there)
  const fade = new Float32Array(N).fill(1), fadeAttr = new THREE.BufferAttribute(fade, 1); fadeAttr.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute("fade", fadeAttr);
  // face-dev: the smile's nasolabial folds and corner shading, painted in rest (texture) coordinates so they move with
  // the skin; uSmile 0 multiplies by exactly 1
  const FU = { uSmile: { value: new THREE.Vector2() }, uFold: { value: (FF ? FF.folds.flat() : Array(6).fill([0, 0])).map((p) => new THREE.Vector2(p[0], p[1])) },
    uTS: { value: new THREE.Vector2(data.tw, data.th) }, uFS: { value: 0.011 * data.F }, uCrease: { value: FACE.crease },
    uCorner: { value: [new THREE.Vector2(...data.v[61]), new THREE.Vector2(...data.v[291])] },
    // r4: the lip line (11 points, rest px) and its darkening (x: amount, y: half width px)
    uLine: { value: (FM ? FM.line : Array(11).fill([0, 0])).slice(0, 11).map((p) => new THREE.Vector2(p[0], p[1])) }, uLip: { value: new THREE.Vector2(0, FACE.lipLineW * data.F) } };
  const fadePatch = (m) => { m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, FU);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float fade; varying float vFade;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvFade = fade;");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", `#include <common>
      varying float vFade; uniform vec2 uSmile; uniform vec2 uLip; uniform vec2 uLine[11]; uniform vec2 uFold[6]; uniform vec2 uTS; uniform float uFS; uniform float uCrease; uniform vec2 uCorner[2];
      float segD(vec2 p, vec2 a, vec2 b) { vec2 ab = b - a; float t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0); return length(p - a - ab * t); }`)
      .replace("#include <map_fragment>", `#include <map_fragment>
      if (uSmile.x + uSmile.y > 0.0) { vec2 rp = vec2(vMapUv.x * uTS.x, (1.0 - vMapUv.y) * uTS.y); float sh = 0.0;
        for (int s = 0; s < 2; s++) {
          float d = min(segD(rp, uFold[3 * s], uFold[3 * s + 1]), segD(rp, uFold[3 * s + 1], uFold[3 * s + 2]));
          float c = length((rp - uCorner[s]) / vec2(1.6, 1.0) - vec2(s == 0 ? 0.9 : -0.9, -0.3) * uFS);
          sh += (s == 0 ? uSmile.x : uSmile.y) * (exp(-d * d / (2.0 * uFS * uFS)) + 0.6 * exp(-c * c / (0.9 * uFS * uFS))); }
        diffuseColor.rgb *= 1.0 - uCrease * min(sh, 1.2); }
      if (uLip.x > 0.0) { vec2 rp = vec2(vMapUv.x * uTS.x, (1.0 - vMapUv.y) * uTS.y); float d = 1e6;
        for (int k = 0; k < 10; k++) d = min(d, segD(rp, uLine[k], uLine[k + 1]));
        diffuseColor.rgb *= 1.0 - uLip.x * exp(-d * d / (2.0 * uLip.y * uLip.y)); }`)
      .replace("#include <alphatest_fragment>", "diffuseColor.a *= vFade;\n#include <alphatest_fragment>");
  }; m.customProgramCacheKey = () => "rigFadeFace"; };
  if (opts.fade !== false) fadePatch(baseMat);
  const mesh = new THREE.Mesh(geo, baseMat);
  mesh.frustumCulled = false;
  mesh.renderOrder = 0;

  const group = new THREE.Group();
  group.add(mesh);

  // ---- lower-face overlay (round 2) ---------------------------------------------------------
  // The same photo mesh, cut to the lower face (jaw line up to below the eyes) by a soft mask, on layer 1. The 3D body
  // draws it again after the body pass, so a collar or lapel can never cover the chin or jaw (hands are drawn again
  // after it). Below the eyes only: the irises live in their own stencilled discs and the base has them inpainted.
  const over = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: baseTex, alphaMap: faceMask(data, opts.mask || {}), transparent: true,
    alphaTest: 0.01, toneMapped: false, side: THREE.DoubleSide, depthTest: false, depthWrite: false }));
  over.frustumCulled = false; over.layers.set(1); over.renderOrder = 3;
  if (opts.fade !== false) fadePatch(over.material);
  group.add(over);

  // ---- eyes ------------------------------------------------------------------------------
  const eyes = data.eyes.map((e, k) => {
    const ir = data.irises[k];
    const lo = [e.corners[0], ...e.lo, e.corners[1]].map((i) => [X0[i], Y0[i]]).sort((a, b) => a[0] - b[0]);
    const up = [e.corners[0], ...e.up.slice().reverse(), e.corners[1]].map((i) => [X0[i], Y0[i]]).sort((a, b) => a[0] - b[0]);
    // per upper-lid point: closed position (20% of the gap above the lower lid)
    const upT = e.up.map((i) => { const yl = lowerLidYAt(X0[i], lo); return yl - 0.2 * (yl - Y0[i]); });
    const loT = e.lo.map((i) => { const yu = lowerLidYAt(X0[i], up); return Y0[i] - 0.2 * (Y0[i] - yu); });
    // aperture (stencil) mesh from the eye ring
    const ring = e.ring;
    const contour = ring.map((i) => new THREE.Vector2(X0[i], Y0[i]));
    const tri = THREE.ShapeUtils.triangulateShape(contour, []);
    const apPos = new Float32Array(ring.length * 3);
    const apGeo = new THREE.BufferGeometry();
    const apAttr = new THREE.BufferAttribute(apPos, 3); apAttr.setUsage(THREE.DynamicDrawUsage);
    apGeo.setAttribute("position", apAttr);
    apGeo.setIndex(tri.flat());
    const apMat = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false, depthTest: false, side: THREE.DoubleSide,
      stencilWrite: true, stencilRef: 1, stencilFunc: THREE.AlwaysStencilFunc,
      stencilZPass: THREE.ReplaceStencilOp, stencilFail: THREE.ReplaceStencilOp, stencilZFail: THREE.ReplaceStencilOp });
    apMat.transparent = true;
    const ap = new THREE.Mesh(apGeo, apMat); ap.renderOrder = 1; ap.frustumCulled = false;
    group.add(ap);
    // iris disc
    const SEG = 40, r = ir.r * 1.03;
    const dPos = new Float32Array((SEG + 1) * 3), dUv = new Float32Array((SEG + 1) * 2);
    const dIdx = [];
    const PS = data.patch, aw = PS * 2, ah = PS;
    const offs = [[0, 0]];
    for (let s = 0; s < SEG; s++) { const a = (s / SEG) * Math.PI * 2; offs.push([Math.cos(a) * r, Math.sin(a) * r]); }
    offs.forEach(([ox, oy], j) => { dUv[2 * j] = (ir.patch[0] + PS / 2 + ox) / aw; dUv[2 * j + 1] = 1 - (PS / 2 + oy) / ah; });
    for (let s = 1; s <= SEG; s++) dIdx.push(0, s, (s % SEG) + 1);
    const dGeo = new THREE.BufferGeometry();
    const dAttr = new THREE.BufferAttribute(dPos, 3); dAttr.setUsage(THREE.DynamicDrawUsage);
    dGeo.setAttribute("position", dAttr);
    dGeo.setAttribute("uv", new THREE.BufferAttribute(dUv, 2));
    dGeo.setIndex(dIdx);
    const dMat = new THREE.MeshBasicMaterial({ map: irisTex, transparent: true, toneMapped: false, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
      stencilWrite: true, stencilRef: 1, stencilFunc: THREE.EqualStencilFunc,
      stencilZPass: THREE.KeepStencilOp, stencilFail: THREE.KeepStencilOp, stencilZFail: THREE.KeepStencilOp });
    const disc = new THREE.Mesh(dGeo, dMat); disc.renderOrder = 2; disc.frustumCulled = false;
    group.add(disc);
    return { e, ir, upT, loT, ap, apAttr, disc, dAttr, offs };
  });

  const browIds = data.brows.flat();
  let neckShift = [0, 0];
  const TR = TRIS, facing = new Float32Array(N), facing0 = new Float32Array(N), cnt = new Float32Array(N);
  let facingSign = 0;
  const FD = opts.fadeRamp || [-0.02, 0.12];
  function faceNormals(out) {
    out.fill(0); cnt.fill(0);
    for (const [i, j, k] of TR) {
      const ax = pos[3 * j] - pos[3 * i], ay = pos[3 * j + 1] - pos[3 * i + 1], az = pos[3 * j + 2] - pos[3 * i + 2];
      const bx = pos[3 * k] - pos[3 * i], by = pos[3 * k + 1] - pos[3 * i + 1], bz = pos[3 * k + 2] - pos[3 * i + 2];
      const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx, l = Math.hypot(nx, ny, nz) || 1;
      const f = nz / l;
      out[i] += f; out[j] += f; out[k] += f; cnt[i]++; cnt[j]++; cnt[k]++;
    }
    for (let i = 0; i < N; i++) out[i] = cnt[i] ? out[i] / cnt[i] : 1;
  }
  function computeFade() {
    if (!facingSign) {      // first call (rest pose): the sign that makes the photo face the viewer, and the rest facing
      faceNormals(facing0); let s = 0; for (let i = 0; i < N; i++) s += facing0[i]; facingSign = s >= 0 ? 1 : -1;
      for (let i = 0; i < N; i++) facing0[i] *= facingSign;
    }
    faceNormals(facing);
    for (let i = 0; i < N; i++) {
      const f = facing[i] * facingSign, f0 = facing0[i];
      const t = Math.min(1, Math.max(0, (f - FD[0]) / (FD[1] - FD[0]))), sm = t * t * (3 - 2 * t);
      const w = Math.min(1, Math.max(0, (f0 - f) * 8));
      fade[i] = 1 - w * (1 - sm);
    }
    fadeAttr.needsUpdate = true;
  }
  // round 2: move the neck (the vertices the head turn does not reach, weight w < 1) by (sx, sy) rig px (y down) times
  // (1 - w), after update(). The head follows the avatar's eyes and the neck base stays on the collar, so the head
  // pivots on the neck instead of sliding over the collar. Call after every update(); it replaces the previous shift.
  function shiftNeck(sx, sy) {
    const dx = sx - neckShift[0], dy = sy - neckShift[1];
    if (!dx && !dy) return;
    for (let i = 0; i < N; i++) { const k = 1 - W[i]; if (k > 0) { pos[3 * i] += k * dx; pos[3 * i + 1] -= k * dy; } }
    neckShift = [sx, sy];
    posAttr.needsUpdate = true;
  }


  // ---- face-dev: deformation and mouth interior ------------------------------------------------------------------
  function deformFace() {
    const jaw = Math.max(0, ST.jaw || 0), V = ST.vis, o = V.open || 0, w = V.wide || 0, r = V.round || 0, cl = V.closed || 0;
    const sm = Math.max(0, ST.smile || 0), as = Math.max(-1, Math.min(1, ST.smileAsym || 0));
    const smK = sm * smileK, smL = smK * (1 + as), smR = smK * (1 - as);     // L: image left (corner 61); r4: per-face smileK
    FU.uSmile.value.set(smL, smR);
    // r4: the lip line reads when the lips are pressed or in a closed-mouth smile, fading as the jaw opens
    FU.uLip.value.x = FACE.lipLine * Math.min(1, cl + FACE.lipLineSmile * Math.min(1, smK)) * Math.max(0, 1 - 4 * jaw - 2 * o);
    if (!(jaw || o || w || r || cl || sm)) return;
    const { J, gM, gM2, gL, gR, sL, sR, chL, chR, lipC } = FF, xm = FM.xm, lineY = FM.lineY;
    const jd = jaw * FACE.jawDrop * F;
    for (let i = 0; i < N; i++) {
      const j = J[i];
      let dx = 0, dy = j * jd;
      if (o) dy -= o * FACE.lipLift * F * gM[i] * (1 - j);
      if (w) { dx += w * FACE.wideX * F * (gR[i] - gL[i]); dy -= w * FACE.wideY * F * (gL[i] + gR[i]); }
      if (r) { dx -= r * FACE.roundK * (X0[i] - xm) * gM2[i]; dy += r * FACE.roundY * F * gM[i] * (2 * j - 1); }
      if (cl && lipC[i]) dy += cl * FACE.closedK * (lineY(Math.min(FM.xb, Math.max(FM.xa, X0[i]))) - Y0[i]) * lipC[i];
      if (sm) { dx += FACE.smileX * F * (smR * sR[i] - smL * sL[i]); dy -= FACE.smileY * F * (smL * sL[i] + smR * sR[i]) + FACE.cheekY * F * (smL * chL[i] + smR * chR[i]); }
      X[i] += dx; Y[i] += dy;
    }
  }
  // the mouth interior: a grid between the upper and lower lip edges (the cut's upper and lower copies, at their current
  // positions), shaded procedurally from the picture's own lip and eye-white colours: a dark cavity, a hint of the
  // upper teeth under the upper lip (fainter lower teeth), the tongue low at the back
  let mouth = null, mouthOver = null, mouthGeo = null, updateMouth = () => {};
  if (FF) {
    const cut = FM.cut, R = 6;
    const upIdx = [78, ...cut, 308], loIdx = [78, ...cut.map((i) => FM.dup.get(i)), 308];
    // one column per chain point (so the interior's outline is exactly the lips' edge, no slivers between)
    const K = upIdx.length - 1, xs = upIdx.map((i) => X0[i]);
    const cols = upIdx.map((_, c) => [c, c, 0]);
    const nv = (K + 1) * (R + 1), mp = new Float32Array(nv * 3), mt = new Float32Array(nv), mtop = new Float32Array(nv), mbot = new Float32Array(nv);
    const idx = [];
    for (let c = 0; c < K; c++) for (let rr = 0; rr < R; rr++) { const a = c * (R + 1) + rr, b = a + R + 1; idx.push(a, b, a + 1, b, b + 1, a + 1); }
    for (let c = 0; c <= K; c++) for (let rr = 0; rr <= R; rr++) mt[c * (R + 1) + rr] = (xs[c] - xs[0]) / (xs[K] - xs[0]);
    mouthGeo = new THREE.BufferGeometry();
    const mpA = new THREE.BufferAttribute(mp, 3).setUsage(THREE.DynamicDrawUsage), mtopA = new THREE.BufferAttribute(mtop, 1).setUsage(THREE.DynamicDrawUsage),
      mbotA = new THREE.BufferAttribute(mbot, 1).setUsage(THREE.DynamicDrawUsage);
    mouthGeo.setAttribute("position", mpA); mouthGeo.setAttribute("aT", new THREE.BufferAttribute(mt, 1));
    mouthGeo.setAttribute("aTop", mtopA); mouthGeo.setAttribute("aBot", mbotA); mouthGeo.setIndex(idx);
    // colours from the picture: lips (around the lip landmarks) and the eye whites (inpainted sclera beside the irises)
    const col = sampleColours(baseTex.image, data, FM);
    const MU = { cDark: { value: col.dark }, cTeeth: { value: col.teeth }, cTongue: { value: col.tongue }, cLip: { value: col.lip },
      uTeethH: { value: FACE.teethH * F }, uLowH: { value: FACE.lowTeethH * F }, uOpacity: { value: 1 }, uPx: { value: 1 } };
    const mmat = new THREE.ShaderMaterial({ uniforms: MU, transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
      vertexShader: `attribute float aT; attribute float aTop; attribute float aBot; varying float vT; varying float vTop; varying float vBot;
        void main() { vT = aT; vTop = aTop; vBot = aBot; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `uniform vec3 cDark; uniform vec3 cTeeth; uniform vec3 cTongue; uniform vec3 cLip; uniform float uTeethH; uniform float uLowH; uniform float uOpacity;
        varying float vT; varying float vTop; varying float vBot;
        void main() {
          float gap = vTop + vBot, across = abs(vT * 2.0 - 1.0), mid = vTop / max(gap, 1e-3);
          // the cavity: darkest in the middle depth and toward the corners (cheeks), a little lighter under the lips
          vec3 col = cDark * mix(1.0, 0.45, smoothstep(0.35, 1.0, across)) * mix(1.15, 0.75, smoothstep(0.1, 0.6, mid));
          // the tongue: low, centred, only when the mouth is open enough to see it
          float tg = smoothstep(0.55, 0.95, mid) * (1.0 - smoothstep(0.35, 0.8, across)) * smoothstep(5.0, 14.0, gap);
          col = mix(col, cTongue, 0.4 * tg);
          // upper teeth: a band under the upper lip, never more than 55% of the gap; incisors centred, the side teeth
          // narrower and in shadow; soft separations; the top edge in the lip's shadow
          float th = min(uTeethH, 0.55 * gap);
          // tooth index and position inside it (centrals 0-0.2, laterals 0.2-0.36, canines 0.36-0.5 of the half width)
          float b0 = across < 0.2 ? 0.0 : across < 0.36 ? 0.2 : 0.36, b1 = across < 0.2 ? 0.2 : across < 0.36 ? 0.36 : 0.5;
          float tu = clamp((across - b0) / (b1 - b0), 0.0, 1.0), len = across < 0.2 ? 1.0 : across < 0.36 ? 0.86 : 0.93;
          float edge = th * len * (0.86 + 0.14 * sin(3.14159 * tu));          // rounded incisal edges
          float tb = (1.0 - smoothstep(edge - max(0.6, 0.18 * th), edge, vTop)) * (1.0 - smoothstep(0.4, 0.62, across));
          float sep = 1.0 - 0.22 * (1.0 - smoothstep(0.0, 0.12, min(tu, 1.0 - tu)));   // soft gaps between teeth
          float vshade = mix(0.42, 0.95, smoothstep(0.0, 0.55 * th + 0.6, vTop)) * mix(1.0, 0.82, smoothstep(0.6 * edge, edge, vTop));
          vec3 tc = cTeeth * sep * vshade * mix(1.0, 0.5, smoothstep(0.12, 0.55, across));
          col = mix(col, tc, 0.9 * tb * smoothstep(2.5, 8.0, gap));
          // lower teeth: fainter, a sliver above the lower lip
          float lh = min(uLowH, 0.3 * gap);
          float lb = (1.0 - smoothstep(lh * 0.6, lh, vBot)) * (1.0 - smoothstep(0.3, 0.7, across)) * smoothstep(6.0, 14.0, gap);
          col = mix(col, cTeeth * 0.4, 0.22 * lb);
          // the lips' inner edges: a soft dark rim (the lips curl in)
          col *= mix(0.7, 1.0, smoothstep(0.0, 1.4, vBot));
          float a = uOpacity;
          gl_FragColor = vec4(col, a);
          #include <colorspace_fragment>
        }`,
    });
    mouth = new THREE.Mesh(mouthGeo, mmat); mouth.frustumCulled = false; mouth.renderOrder = 0.5; mouth.visible = false;
    mouthOver = new THREE.Mesh(mouthGeo, mmat); mouthOver.frustumCulled = false; mouthOver.layers.set(1); mouthOver.renderOrder = 3.5; mouthOver.visible = false;
    group.add(mouth); group.add(mouthOver);
    const S = 1;
    updateMouth = () => {
      // gap at the mid column (rest coordinates: pos y is -y)
      let gmax = 0;
      for (let c = 0; c <= K; c++) {
        const [a, b, f] = cols[c];
        const ua = 3 * upIdx[a], ub = 3 * upIdx[b], la = 3 * loIdx[a], lb = 3 * loIdx[b];
        const ux = pos[ua] + (pos[ub] - pos[ua]) * f, uy = pos[ua + 1] + (pos[ub + 1] - pos[ua + 1]) * f, uz = pos[ua + 2] + (pos[ub + 2] - pos[ua + 2]) * f;
        const lx = pos[la] + (pos[lb] - pos[la]) * f, ly = pos[la + 1] + (pos[lb + 1] - pos[la + 1]) * f, lz = pos[la + 2] + (pos[lb + 2] - pos[la + 2]) * f;
        const g = Math.max(0, Math.hypot(lx - ux, ly - uy));
        gmax = Math.max(gmax, g);
        for (let rr = 0; rr <= R; rr++) {
          const t = rr / R, q = c * (R + 1) + rr, e = g > 0.25 ? (rr === 0 ? -0.35 : rr === R ? 0.35 : 0) / g : 0;   // edges 0.35 px under the lips
          mp[3 * q] = ux + (lx - ux) * (t + e); mp[3 * q + 1] = uy + (ly - uy) * (t + e); mp[3 * q + 2] = Math.max(uz, lz) + 0.3;
          mtop[q] = g * t; mbot[q] = g * (1 - t);
        }
      }
      const vis = gmax > 0.25 && group.visible;
      mouth.visible = mouthOver.visible = vis;
      if (vis) { mpA.needsUpdate = true; mtopA.needsUpdate = true; mbotA.needsUpdate = true; }
    };
    mouth.userData.uniforms = MU;
  }

  // ---- update ------------------------------------------------------------------------------
  // st: {yaw, pitch, roll} radians (yaw>0: face turns to screen right; pitch>0: looks down)
  //     gaze: {x, y} iris offset in iris radii (x>0 screen right, y>0 down); blink 0..1; brow 0..1
  //     bodyFrac: share of the turn the shoulders follow
  // face-dev additions (all 0 at rest): jaw 0..1; vis {open, wide, round, closed} 0..1 (lip shapes; the jaw is separate);
  //     smile 0..1 (closed-mouth; smileAsym -1..1 shifts it to one side), squint 0..1, blinkEye [eye0, eye1] (max'd with
  //     blink), browEye [brow0, brow1] (added to brow), dYaw/dPitch/dRoll radians added to the head turn.
  //     Index 0 is the image-left eye/brow (the person's right).
  const ST = { yaw: 0, pitch: 0, roll: 0, gaze: { x: 0, y: 0 }, blink: 0, brow: 0, bodyFrac: 0.1, breathe: 0,
    jaw: 0, vis: { open: 0, wide: 0, round: 0, closed: 0 }, smile: 0, smileAsym: 0, squint: 0, blinkEye: [0, 0], browEye: [0, 0], dYaw: 0, dPitch: 0, dRoll: 0 };
  let aP = 0, aY = 0, aR = 0;
  const tmp = { x: 0, y: 0, z: 0 };
  function rotate(x, y, z, k, cyw, syw, cp, sp, cr, sr, out) {
    // weighted rotation: angles scaled by k (cos/sin given for full angles; recompute when k<1)
    let dx = x - px, dy = y - py, dz = z - pz;
    let c1 = cp, s1 = sp, c2 = cyw, s2 = syw, c3 = cr, s3 = sr;
    if (k !== 1) {
      const a = aP * k, b = aY * k, c = aR * k;
      c1 = Math.cos(a); s1 = Math.sin(a); c2 = Math.cos(b); s2 = Math.sin(b); c3 = Math.cos(c); s3 = Math.sin(c);
    }
    // pitch (about x): front moves down
    let y1 = dy * c1 + dz * s1, z1 = -dy * s1 + dz * c1;
    // yaw (about vertical): front moves right
    let x2 = dx * c2 + z1 * s2, z2 = -dx * s2 + z1 * c2;
    // roll (in the image plane)
    let x3 = x2 * c3 - y1 * s3, y3 = x2 * s3 + y1 * c3;
    out.x = x3 + px; out.y = y3 + py; out.z = z2 + pz;
    return out;
  }

  function update(st = {}) {
    Object.assign(ST, st);
    if (st.gaze) ST.gaze = { x: st.gaze.x || 0, y: st.gaze.y || 0 };
    if (st.vis) ST.vis = { open: st.vis.open || 0, wide: st.vis.wide || 0, round: st.vis.round || 0, closed: st.vis.closed || 0 };
    X.set(X0); Y.set(Y0); Z.set(Z0);
    // eyelids: blink plus a little lid follow when looking down/up
    const gy = ST.gaze.y;
    const sq = Math.max(0, ST.squint || 0);
    eyes.forEach((E, k) => {
      const { e, upT, loT } = E;
      const bk = Math.max(ST.blink, (ST.blinkEye && ST.blinkEye[k]) || 0);
      const follow = gy > 0 ? Math.min(0.42, gy * 0.75) : 0;
      const c = 1 - (1 - bk) * (1 - follow) * (1 - 0.1 * sq);
      const raise = gy < 0 ? Math.min(0.12, -gy * 0.35) : 0;
      e.up.forEach((i, j) => {
        const dyc = (upT[j] - Y0[i]) * c - raise * (upT[j] - Y0[i]);
        Y[i] = Y0[i] + dyc;
        const r1 = e.ring1[j], r2 = e.ring2[j];
        Y[r1] = Y0[r1] + dyc * 0.55;
        Y[r2] = Y0[r2] + dyc * 0.2;
      });
      const cb = bk ? Math.max(bk, sq * FACE.squint) : sq * FACE.squint;
      if (cb) e.lo.forEach((i, j) => { Y[i] = Y0[i] + (loT[j] - Y0[i]) * cb; });
    });
    if (ST.brow) {
      const dy = -ST.brow * 0.035 * F;
      for (const i of browIds) Y[i] += dy;
      for (const E of eyes) E.e.ring2.forEach((i) => { Y[i] += dy * 0.35; });
    }
    if (ST.browEye && (ST.browEye[0] || ST.browEye[1])) data.brows.forEach((b, k) => {
      const dy = -(ST.browEye[k] || 0) * 0.035 * F; if (!dy) return;
      for (const i of b) Y[i] += dy;
      eyes[k].e.ring2.forEach((i) => { Y[i] += dy * 0.35; });
    });
    if (FF) deformFace();
    // rotation
    aP = ST.pitch + (ST.dPitch || 0); aY = ST.yaw + (ST.dYaw || 0); aR = ST.roll + (ST.dRoll || 0);
    const cp = Math.cos(aP), sp = Math.sin(aP), cyw = Math.cos(aY), syw = Math.sin(aY);
    const cr = Math.cos(aR), sr = Math.sin(aR);
    const bf = ST.bodyFrac;
    for (let i = 0; i < N; i++) {
      const k = bf + (1 - bf) * W[i];
      rotate(X[i], Y[i], Z[i], k, cyw, syw, cp, sp, cr, sr, tmp);
      pos[3 * i] = tmp.x; pos[3 * i + 1] = -tmp.y; pos[3 * i + 2] = tmp.z;
    }
    neckShift = [0, 0];
    if (opts.fade !== false) computeFade();
    posAttr.needsUpdate = true;
    // apertures follow the deformed ring vertices
    for (const E of eyes) {
      const { e, ir, ap, apAttr, dAttr, offs } = E;
      const a = apAttr.array;
      e.ring.forEach((i, j) => { a[3 * j] = pos[3 * i]; a[3 * j + 1] = pos[3 * i + 1]; a[3 * j + 2] = pos[3 * i + 2] + 0.5; });
      apAttr.needsUpdate = true;
      // iris: offset by gaze in head space, foreshortened, then rotated with the head
      const gx = ST.gaze.x, g2 = ST.gaze.y;
      const cx = ir.c[0] + gx * ir.r, cy = ir.c[1] + g2 * ir.r;
      const fx = Math.cos(Math.asin(Math.max(-0.9, Math.min(0.9, gx * 0.5))));
      const fy = Math.cos(Math.asin(Math.max(-0.9, Math.min(0.9, g2 * 0.5))));
      const d = dAttr.array;
      offs.forEach(([ox, oy], j) => {
        rotate(cx + ox * fx, cy + oy * fy, ir.D, 1, cyw, syw, cp, sp, cr, sr, tmp);
        d[3 * j] = tmp.x; d[3 * j + 1] = -tmp.y; d[3 * j + 2] = tmp.z + 1;
      });
      dAttr.needsUpdate = true;
    }
    if (FF) updateMouth();
  }

  // place: face centre at stage (hx, hy), face height Fs stage px (ortho camera with y up = -stage y)
  function place(hx, hy, Fs) {
    const S = Fs / F;
    group.scale.set(S, S, S);
    group.position.set(hx - data.centre[0] * S, -hy + data.centre[1] * S, 0);
  }
  function setOpacity(o) {
    baseMat.opacity = o; over.material.opacity = o;
    // the iris is blended over the already faded base (light inpainted sclera), which alone would leave it darker than
    // the face; this opacity makes the eye fade like the rest of the photo (iris ~0.24, sclera ~0.67 of white)
    const oi = o >= 1 ? 1 : (o * 0.43) / (0.76 - 0.33 * o);
    for (const E of eyes) E.disc.material.opacity = oi;
    if (mouth) mouth.userData.uniforms.uOpacity.value = o;
    group.visible = o > 0.002;
  }
  // the face centre on the page (after the current pose), for anchoring bubbles and gestures
  function headPoint() {
    const S = group.scale.x, ox = group.position.x, oy = group.position.y;
    const x = (pos[3 * 234] + pos[3 * 454]) / 2, y = (pos[3 * 10 + 1] + pos[3 * 152 + 1]) / 2;
    return [ox + S * x, -(oy + S * y)];
  }
  update({});
  return { data, group, update, place, setOpacity, headPoint, state: ST, eyes, over, shiftNeck, weights: W, mesh, mouth, mouthOver, face: FF ? { fields: FF, cut: FM } : null };
}

// ==== face-dev: FaceLife, the face's own motion ======================================================================
// const life = createFaceLife({ seed: slug });
// life.talk(on[, seconds]) / life.setTalking(on): the speech envelope (syllables ~4.5/s, words, phrase pauses) drives
//   the jaw and the visemes; life.speak(text[, charsPerSecond]) drives them from the text instead (vowels open/wide/
//   round, m/b/p close the lips), e.g. in step with a typing bubble.
// life.expression(name[, weight]) or life.gesture(name): a timed expression (hello, thumb, thumbs, thumbR, cheer, yes,
//   nod, clap); or pass the motion's live gestures to update() and the expressions follow their fade weights.
// const st = life.update(dt, { blink, gestures, gaze }) -> fields for rig.update(): jaw, vis, smile, smileAsym, squint,
//   blinkEye, browEye, brow (added), dPitch, dRoll, dYaw, gazeAdd {x, y}; st.env is the speech envelope (0..1).
export const EXPRESSIONS = {
  // smile, squint, brow (raise), jaw (a little open: the cheer's smile parts the lips), wide (lips spread), attack/
  // release s, hold s (timed use only)
  hello: { smile: 0.82, squint: 0.3, brow: 0.55, attack: 0.3, release: 0.7, hold: 1.6 },
  thumb: { smile: 0.7, squint: 0.3, brow: 0.2, attack: 0.35, release: 0.7, hold: 1.4 },
  thumbR: { smile: 0.7, squint: 0.3, brow: 0.2, attack: 0.35, release: 0.7, hold: 1.4 },
  thumbs: { smile: 0.8, squint: 0.35, brow: 0.25, attack: 0.35, release: 0.7, hold: 1.5 },
  cheer: { smile: 1.0, squint: 0.5, brow: 0.6, jaw: 0.16, wide: 0.35, attack: 0.25, release: 0.8, hold: 1.8 },
  yes: { smile: 0.85, squint: 0.4, brow: 0.45, jaw: 0.08, wide: 0.2, attack: 0.3, release: 0.8, hold: 1.8 },
  clap: { smile: 0.8, squint: 0.35, brow: 0.35, attack: 0.3, release: 0.8, hold: 2.5 },
  nod: { smile: 0.35, squint: 0.12, brow: 0.12, nod: 1, attack: 0.4, release: 0.8, hold: 1.6 },
  listen: { smile: 0.3, squint: 0.1, brow: 0.1, nod: 1, attack: 0.5, release: 0.8, hold: 1.6 },
};
export const SPEECH = {
  syl: [0.13, 0.27],          // syllable length s
  word: [1, 3],               // syllables per word
  wordGap: [0.0, 0.09],       // s between words
  phrase: [6, 13],            // syllables per phrase
  pause: [0.22, 0.5],         // s between phrases (lips together)
  vis: { open: 0.38, wide: 0.27, round: 0.15, closed: 0.2 },   // viseme odds per syllable
  jawK: { open: 1.0, wide: 0.55, round: 0.62, closed: 0 },     // jaw per viseme at full stress
  rest: 0.08,                 // jaw between syllables while talking (lips just apart)
  nod: 0.016, tilt: 0.012, turn: 0.008,   // head (rad): nod on stressed syllables, slow tilt and turn while talking
};
const VIS_OF = (ch) => (/[aá]/.test(ch) ? "open" : /[eiyé]/.test(ch) ? "wide" : /[ouwó]/.test(ch) ? "round" : /[mbp]/.test(ch) ? "closed" : null);
function rng(seed) {
  let h = 2166136261 >>> 0; for (const c of String(seed ?? "face")) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return () => { h += 0x6d2b79f5; let t = h; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
// critically damped spring toward x (w: rad/s)
const spr = (s, x, w, dt) => {
  // exact step of a critically damped spring (stable at any dt)
  const h = Math.min(dt, 0.1), e = Math.exp(-w * h), d = s.x - x, c = s.v + w * d;
  s.x = x + (d + c * h) * e; s.v = (c - w * (d + c * h)) * e; return s.x; };
export function createFaceLife({ seed = "face", speech = SPEECH } = {}) {
  const R = rng(seed), U = (a, b) => a + (b - a) * R();
  const S = () => ({ x: 0, v: 0 });
  const st = { t: 0, talkOn: false, talkUntil: Infinity, talkW: S(), syl: null, sylLeft: 0, wordLeft: 0, gapLeft: 0, text: null, cps: 14, ti: 0,
    jaw: S(), vis: { open: S(), wide: S(), round: S(), closed: S() }, nod: S(), env: 0, accent: 0,
    smile: S(), squint: S(), brow: S(), ejaw: S(), ewide: S(), enod: 0, timed: [],
    micro: { ph: [U(0, 6.28), U(0, 6.28), U(0, 6.28), U(0, 6.28), U(0, 6.28)], sacc: { x: 0, y: 0, tx: 0, ty: 0, next: U(0.4, 1.5) } },
    blink: { prev: 0, lead: 0 } };
  function nextSyl() {
    if (st.text != null) return textSyl();
    if (st.phraseLeft == null || st.phraseLeft <= 0) { st.phraseLeft = Math.round(U(...speech.phrase)); if (st.syl) return { pause: true, dur: U(...speech.pause) }; }
    if (st.wordLeft <= 0) { st.wordLeft = Math.round(U(...speech.word)); st.stressAt = Math.floor(R() * st.wordLeft); st.wordGap = true; }
    let r = R(), vis = "open"; for (const [k, p] of Object.entries(speech.vis)) { if ((r -= p) < 0) { vis = k; break; } }
    const stress = st.stressAt === 0;
    st.stressAt--; st.wordLeft--; st.phraseLeft--;
    const gap = st.wordGap ? U(...speech.wordGap) : 0; st.wordGap = false;
    return { vis, amp: stress ? U(0.85, 1.0) : U(0.55, 0.85), dur: U(...speech.syl), stress, gap };
  }
  function textSyl() {
    // one syllable per vowel group of the text, at the typing speed
    const T = st.text;
    while (st.ti < T.length && !/[a-zà-ÿ]/i.test(T[st.ti])) {
      const c = T[st.ti++]; if (/[.,!?;:]/.test(c)) return { pause: true, dur: /[.!?]/.test(c) ? 0.35 : 0.18 };
    }
    if (st.ti >= T.length) { st.text = null; talk(false); return { pause: true, dur: 0.3 }; }
    let j = st.ti, vis = null, closed = false, n = 0;
    while (j < T.length && /[a-zà-ÿ']/i.test(T[j])) { const v = VIS_OF(T[j].toLowerCase()); if (v === "closed" && !vis) closed = true; if (v && v !== "closed") { if (vis) break; vis = v; } j++; n++; }
    st.ti = j;
    return { vis: closed && R() < 0.5 ? "closed" : vis || "wide", amp: U(0.55, 1.0), dur: Math.max(0.11, n / st.cps), stress: R() < 0.3, gap: 0 };
  }
  function talk(on, duration) {
    if (on) { st.talkUntil = duration ? st.t + duration : Infinity; if (!st.talkOn) { st.talkOn = true; st.syl = null; st.sylLeft = 0; st.phraseLeft = null; } }
    else { st.talkOn = false; st.talkUntil = Infinity; }
  }
  function speak(text, cps = 14) { st.text = String(text || ""); st.ti = 0; st.cps = cps; talk(true); }
  function expression(name, weight = 1) { const e = EXPRESSIONS[name]; if (e) st.timed.push({ e, w: weight, t0: st.t }); }
  function update(dt, ctx = {}) {
    st.t += dt;
    if (st.talkOn && st.t >= st.talkUntil) talk(false);
    // speech envelope
    const tw = spr(st.talkW, st.talkOn ? 1 : 0, 9, dt);
    let jt = 0, vt = { open: 0, wide: 0, round: 0, closed: 0 }, acc = 0;
    if (st.talkOn || tw > 0.01) {
      st.sylLeft -= dt;
      if (st.sylLeft <= 0) { st.syl = st.talkOn ? nextSyl() : { pause: true, dur: 0.3 }; st.sylT = 0; st.sylLeft = st.syl.dur + (st.syl.gap || 0); if (st.syl.stress) st.accent = 1; }
      st.sylT += dt;
      const s = st.syl;
      if (s && !s.pause) {
        const u = Math.min(1, st.sylT / s.dur), e = Math.sin(Math.PI * Math.min(1, u * 1.15)) ** 0.8;   // open fast, close a bit slower
        jt = speech.rest + s.amp * e * speech.jawK[s.vis];
        vt[s.vis] = s.amp * (s.vis === "closed" ? Math.sin(Math.PI * u) : e);
        acc = e * s.amp;
      } else vt.closed = 0.25;
    }
    st.env = acc * tw;
    st.accent = Math.max(0, st.accent - dt * 2.2);
    const jaw = spr(st.jaw, jt * tw, 26, dt);
    for (const k of Object.keys(st.vis)) spr(st.vis[k], vt[k] * tw, 20, dt);
    // expressions: from the motion's live gestures (fade weights) and timed ones
    let ex = { smile: 0, squint: 0, brow: 0, jaw: 0, wide: 0, nod: 0 };
    const add = (e, w) => { for (const k of Object.keys(ex)) ex[k] = Math.max(ex[k], (e[k] || 0) * w); };
    for (const g of ctx.gestures || []) { const e = EXPRESSIONS[g.name]; if (e) add(e, g.fade ? g.fade.w : g.w ?? 1); }
    st.timed = st.timed.filter((x) => {
      const u = st.t - x.t0, e = x.e, w = u < e.attack ? u / e.attack : u < e.attack + e.hold ? 1 : 1 - (u - e.attack - e.hold) / e.release;
      if (w <= 0 && u > e.attack) return false; add(e, x.w * Math.max(0, Math.min(1, w)) ** 0.8); return true;
    });
    // idle micro-motion: slow noise (incommensurate sines) on the mouth corners and brows, a resting hint of a smile
    const m = st.micro, t = st.t, n = (k, f) => Math.sin(t * f + m.ph[k]) * 0.6 + Math.sin(t * f * 2.13 + m.ph[(k + 2) % 5]) * 0.4;
    const smile = spr(st.smile, ex.smile, 7, dt), squint = spr(st.squint, ex.squint, 7, dt), brow = spr(st.brow, ex.brow, 6, dt);
    const ej = spr(st.ejaw, ex.jaw, 10, dt), ew = spr(st.ewide, ex.wide, 10, dt);
    const idleSm = 0.06 + 0.04 * n(0, 0.31);
    // micro-saccades: small jumps of the gaze every 0.6-2.2 s, settling in ~50 ms
    const sc = m.sacc; sc.next -= dt;
    if (sc.next <= 0) { sc.next = U(0.6, 2.2); sc.tx = U(-0.09, 0.09); sc.ty = U(-0.05, 0.05); }
    const ka = 1 - Math.exp(-dt / 0.03); sc.x += (sc.tx - sc.x) * ka; sc.y += (sc.ty - sc.y) * ka;
    // per-eye blink: the given blink on one eye, ~1 frame later and a touch less on the other (which leads: per blink)
    const b = st.blink, bl = ctx.blink ?? 0;
    if (bl > 0 && b.prev === 0) b.lead = R() < 0.5 ? 0 : 1;
    // the other eye trails by ~12 ms (a third of a 30 fps frame) and closes a touch less
    const lag = Math.max(0, bl - 0.35 * (bl - b.prev)) * (bl > 0.98 ? 1 : 0.96);
    b.prev = bl;
    const blinkEye = b.lead === 0 ? [bl, lag] : [lag, bl];
    // head while talking: a nod on stressed syllables, slow tilt and turn; fades under a gesture
    const gw = Math.max(0, 1 - 1.5 * Math.max(ex.smile, ex.nod));
    const nodT = (st.accent > 0 ? speech.nod * Math.sin(Math.PI * Math.min(1, (1 - st.accent) * 1.3)) : 0) * tw;
    const nod = spr(st.nod, nodT, 14, dt);
    const dPitch = (nod + 0.004 * st.env * tw) * gw, dRoll = speech.tilt * n(1, 0.37) * tw * gw, dYaw = speech.turn * n(3, 0.23) * tw * gw;
    const smileTot = Math.min(1, smile + idleSm * (1 - tw * 0.6));
    return {
      jaw: Math.max(0, jaw + ej), vis: { open: Math.max(0, st.vis.open.x), wide: Math.max(0, st.vis.wide.x + ew), round: Math.max(0, st.vis.round.x), closed: Math.max(0, st.vis.closed.x) },
      smile: Math.max(0, smileTot * (1 - 0.6 * tw * (st.vis.round.x > 0 ? Math.min(1, st.vis.round.x * 2) : 0))), smileAsym: 0.12 * n(2, 0.19),
      squint: Math.max(0, squint), blinkEye, brow, browEye: [0.05 * n(4, 0.27) + 0.08 * st.env, 0.05 * n(1, 0.29) + 0.06 * st.env],
      dPitch, dRoll, dYaw, gazeAdd: { x: sc.x, y: sc.y }, env: st.env, talkW: tw,
    };
  }
  return { talk, setTalking: (on) => talk(!!on), speak, expression, gesture: expression, update, get talking() { return st.talkOn; }, state: st };
}
