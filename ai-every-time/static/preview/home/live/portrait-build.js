// Builds a living portrait's meshes from the companion's picture and its face's landmarks: plain arrays, no three.js,
// so it can run in a worker (portrait-worker.js) and never hold up the page. portrait.js turns the result into meshes.
//
// Everything is worked out in the picture's pixels (y down) and turned into world units at the end. The parts:
//   body    the picture on a mesh: fine on the face, coarse elsewhere, its rows bent so one runs exactly along the
//           inside of the lower lip, where the mesh is split so the jaw can drop and the mouth open
//   mouth   the inside of the mouth, behind the body, seen only through that opening
//   whites  each eye's opening, showing the picture with the iris painted out (an atlas of the two eyes)
//   irises  each iris, cut from the picture, moving where they look (clipped to the opening by the stencil)
//   lids    each upper lid, from the crease to the lashes, sliding down over the eye to blink: drawn twice, from the
//           picture (for a lid that lowers a little) and painted (the closed lid the picture can't show: the person's
//           own lid skin, the lashes along its edge)
// Morph targets (relative, world units) per part, and per vertex how much of the head's movement it takes (wHead).

export const FACE_H = 1.62;   // forehead to chin, in world units
export const FACE_Y = 2.12;   // where the middle of the face sits

const OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const EYES = [
  { up: [33, 246, 161, 160, 159, 158, 157, 173, 133], lo: [33, 7, 163, 144, 145, 153, 154, 155, 133], iris: 468, brow: [46, 53, 52, 65, 55] },
  { up: [263, 466, 388, 387, 386, 385, 384, 398, 362], lo: [263, 249, 390, 373, 374, 380, 381, 382, 362], iris: 473, brow: [276, 283, 282, 295, 285] },
];
const LIP_IN_LO = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308];

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (e0, e1, x) => { const u = clamp((x - e0) / (e1 - e0)); return u * u * (3 - 2 * u); };
const lin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);   // sRGB to the linear colours WebGL blends in
const hex = (h) => [1, 3, 5].map((i) => lin(parseInt(h.slice(i, i + 2), 16) / 255));

// y along a contour at x (its points sorted by x), and its x range
function curve(pts) {
  const p = [...pts].sort((a, b) => a[0] - b[0]);
  const at = (x) => {
    if (x <= p[0][0]) return p[0][1];
    for (let i = 1; i < p.length; i++) if (x <= p[i][0]) { const u = (x - p[i - 1][0]) / (p[i][0] - p[i - 1][0] || 1); return p[i - 1][1] + (p[i][1] - p[i - 1][1]) * u; }
    return p[p.length - 1][1];
  };
  return { at, x0: p[0][0], x1: p[p.length - 1][0] };
}
function inPoly(poly, x, y) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi || 1e-9) + xi) inside = !inside;
  }
  return inside;
}
function distPoly(poly, x, y) {
  let d = Infinity;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [ax, ay] = poly[j], [bx, by] = poly[i], dx = bx - ax, dy = by - ay;
    const u = clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1));
    d = Math.min(d, Math.hypot(x - ax - u * dx, y - ay - u * dy));
  }
  return d;
}

// A growing set of vertices with their attributes and morphs, for one part.
function part(morphNames, extra = {}) {
  const p = { pos: [], uv: [], col: [], nrm: [], w: [], idx: [], m: Object.fromEntries(morphNames.map((k) => [k, []])), names: morphNames, ...extra };
  p.add = (pos, uv, col, w, morph, nrm = [0, 0, 1]) => {
    p.pos.push(...pos); if (uv) p.uv.push(...uv); if (col) p.col.push(...col); p.w.push(w); p.nrm.push(...nrm);
    for (const k of morphNames) p.m[k].push(...(morph[k] || [0, 0, 0]));
    return p.w.length - 1;
  };
  return p;
}
const pack = (p) => ({
  position: new Float32Array(p.pos), uv: p.uv.length ? new Float32Array(p.uv) : null, color: p.col.length ? new Float32Array(p.col) : null,
  colorSize: p.colorSize || 3, wHead: new Float32Array(p.w), normal: new Float32Array(p.nrm), index: new Uint32Array(p.idx),
  morphs: p.names.map((k) => [k, new Float32Array(p.m[k])]),
});

export function buildPortrait(data, px) {
  const { w: W, h: H, lm } = data;
  const P = (i) => lm[i];
  const faceW = Math.abs(P(454)[0] - P(234)[0]), faceH = P(152)[1] - P(10)[1];
  const fcx = (P(234)[0] + P(454)[0]) / 2, fcy = (P(10)[1] + P(152)[1]) / 2;
  const chinY = P(152)[1], shoulderY = Math.max(data.shoulder, chinY + 0.25 * faceW);
  const s = FACE_H / faceH;
  const toW = (x, y, z) => [(x - fcx) * s, FACE_Y - (y - fcy) * s, -z * s];
  const alphaAt = (x, y) => px[(Math.min(H - 1, Math.max(0, Math.round(y))) * W + Math.min(W - 1, Math.max(0, Math.round(x)))) * 4 + 3];
  const rgbAt = (x, y) => { const o = (Math.min(H - 1, Math.max(0, Math.round(y))) * W + Math.min(W - 1, Math.max(0, Math.round(x)))) * 4; return [px[o], px[o + 1], px[o + 2]]; };

  /* ------------------------------------------------------------------ depth: a solid head, neck and chest */
  // The head is a rounded skull as wide as the picture's head (hair included) and about as deep, with the face's own
  // relief (its landmarks' depths, at full depth) set into its front. Below it, a neck and a curved chest. So it turns
  // as a solid: the near side comes forward, the far side goes away and is hidden behind the nose and cheek.
  const solidRow = (y) => { let l = fcx, r = fcx; while (l > 0 && alphaAt(l - 1, y) > 128) l--; while (r < W - 1 && alphaAt(r + 1, y) > 128) r++; return [l, r]; };
  let hairY = P(10)[1]; for (let y = 0; y < P(10)[1]; y += 2) if (alphaAt(fcx, y) > 128) { hairY = y; break; }
  const eyeY = (P(33)[1] + P(263)[1]) / 2;
  const [hl, hr] = solidRow(eyeY);
  const hrx = clamp((hr - hl) / 2, 0.55 * faceW, 0.95 * faceW), hcy = (hairY + chinY) / 2, hry = (chinY - hairY) / 2;
  const hrz = 0.85 * Math.min(hrx, 0.72 * faceW);
  // (rounded, but easing off at the outline, so the side coming into view doesn't stretch into a streak)
  const skull = (x, y) => { const r2 = ((x - fcx) / hrx) ** 2 + ((y - hcy) / hry) ** 2; return r2 < 1 ? -hrz * (1 - r2) ** 0.72 : 0; };
  // the face sits on the skull where its outline meets it
  const off = OVAL.reduce((a, i) => a + skull(P(i)[0], P(i)[1]) - P(i)[2], 0) / OVAL.length;
  const oval = OVAL.map(P);
  const GX = 48, GY = 56, gx0 = fcx - 0.62 * faceW, gx1 = fcx + 0.62 * faceW, gy0 = P(10)[1] - 0.1 * faceH, gy1 = chinY + 0.1 * faceH;
  let zg = new Float32Array(GX * GY);
  const sig2 = 2 * (0.04 * faceW) ** 2;
  for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
    const x = gx0 + (gx1 - gx0) * i / (GX - 1), y = gy0 + (gy1 - gy0) * j / (GY - 1);
    let sw = 0, sz = 0;
    for (let k = 0; k < 468; k++) { const p = lm[k], d2 = (p[0] - x) ** 2 + (p[1] - y) ** 2; if (d2 > sig2 * 6) continue; const wv = Math.exp(-d2 / sig2); sw += wv; sz += wv * (p[2] + off); }
    zg[j * GX + i] = sw > 1e-6 ? sz / sw : skull(x, y);
  }
  {   // soften once
    const o = new Float32Array(zg.length);
    for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
      let a = 0, n = 0;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) { const jj = j + dj, ii = i + di; if (jj < 0 || ii < 0 || jj >= GY || ii >= GX) continue; a += zg[jj * GX + ii]; n++; }
      o[j * GX + i] = a / n;
    }
    zg = o;
  }
  const sampleZ = (x, y) => {
    const u = clamp((x - gx0) / (gx1 - gx0)) * (GX - 1), v = clamp((y - gy0) / (gy1 - gy0)) * (GY - 1);
    const i = Math.min(GX - 2, Math.floor(u)), j = Math.min(GY - 2, Math.floor(v)), a = u - i, b = v - j;
    return (zg[j * GX + i] * (1 - a) + zg[j * GX + i + 1] * a) * (1 - b) + (zg[(j + 1) * GX + i] * (1 - a) + zg[(j + 1) * GX + i + 1] * a) * b;
  };
  const rn = clamp((data.neck[1] - data.neck[0]) / 2, 0.25 * faceW, 0.5 * faceW), zn0 = 0.15 * hrz;
  const [tl, tr] = solidRow(Math.min(H - 1, shoulderY + 0.6 * faceH)), rt = Math.max((tr - tl) / 2, 1.1 * faceW), zt0 = 0.3 * hrz;
  const neck = (x) => zn0 - rn * Math.sqrt(Math.max(0, 1 - ((x - fcx) / rn) ** 2));
  const chest = (x) => zt0 - 0.42 * rt * Math.sqrt(Math.max(0, 1 - ((x - fcx) / (rt * 1.05)) ** 2));
  const depth = (x, y) => {
    const inside = inPoly(oval, x, y), d = inside ? 0 : distPoly(oval, x, y);
    const k = inside ? 1 : 1 - smooth(0, 0.2 * faceW, d);   // the face eases into the skull, no crease
    const headZ = k > 0 ? skull(x, y) + (sampleZ(x, y) - skull(x, y)) * k : skull(x, y);
    const lower = neck(x) + (chest(x) - neck(x)) * smooth(shoulderY - 0.1 * faceH, shoulderY + 0.45 * faceH, y);
    return headZ + (lower - headZ) * smooth(chinY - 0.08 * faceH, chinY + 0.18 * faceH, y);
  };
  // which way the surface faces at a point (world axes), for the light to fall on it as it turns
  const normalAt = (x, y) => {
    const e = 0.03 * faceW, dx = (depth(x + e, y) - depth(x - e, y)) / (2 * e), dy = (depth(x, y + e) - depth(x, y - e)) / (2 * e);   // over a few pixels: smooth shading
    const n = [dx, -dy, 1], l = Math.hypot(...n); return n.map((v) => v / l);
  };

  /* ------------------------------------------------------------------ the eyes, the lips */
  const eyes = EYES.map((e) => {
    const up = curve(e.up.map(P)), lo = curve(e.lo.map(P)), brow = curve(e.brow.map(P));
    const ew = up.x1 - up.x0;
    let eh = 0; for (let x = up.x0; x <= up.x1; x += ew / 16) eh = Math.max(eh, lo.at(x) - up.at(x));
    const bc = e.brow.map(P).reduce((a, p) => [a[0] + p[0] / 5, a[1] + p[1] / 5], [0, 0]);
    const bw = Math.abs(P(e.brow[0])[0] - P(e.brow[4])[0]);
    const poly = [...e.up.map(P), ...e.lo.slice(1, -1).map(P).reverse()];
    const R = [1, 2, 3, 4].reduce((a, k) => a + Math.hypot(lm[e.iris + k][0] - P(e.iris)[0], lm[e.iris + k][1] - P(e.iris)[1]), 0) / 4;
    const open = (x, y) => x > up.x0 && x < up.x1 && y > up.at(x) && y < lo.at(x);
    // the iris's centre, nudged to where the picture's iris really is (the dark disc near the landmark)
    let cx = 0, cy = 0, sw = 0, lum = 0, n = 0;
    const ic0 = P(e.iris);
    for (let y = Math.floor(ic0[1] - 1.3 * R); y <= ic0[1] + 1.3 * R; y++) for (let x = Math.floor(ic0[0] - 1.3 * R); x <= ic0[0] + 1.3 * R; x++) if (open(x, y)) { const c = rgbAt(x, y); lum += c[0] + c[1] + c[2]; n++; }
    lum = n ? lum / n : 0;
    for (let y = Math.floor(ic0[1] - 1.3 * R); y <= ic0[1] + 1.3 * R; y++) for (let x = Math.floor(ic0[0] - 1.3 * R); x <= ic0[0] + 1.3 * R; x++) {
      if (!open(x, y)) continue; const c = rgbAt(x, y), d = Math.max(0, lum - (c[0] + c[1] + c[2])); const wv = d * d; cx += wv * x; cy += wv * y; sw += wv;
    }
    let ic = ic0;
    if (sw > 0) { const rx = cx / sw, ry = cy / sw; if (Math.hypot(rx - ic0[0], ry - ic0[1]) < 0.8 * R) ic = [ic0[0] * 0.3 + rx * 0.7, ic0[1] * 0.3 + ry * 0.7]; }
    return { up, lo, brow, ew, eh, bc, bw, poly, R, ic, open };
  });
  const hFall = (x, x0, x1, m) => (x < x0 ? smooth(x0 - m, x0, x) : x > x1 ? 1 - smooth(x1, x1 + m, x) : 1);
  // the lower lid lifts a little in a blink (the upper lid's layer does the closing)
  function blink(e, x, y) {
    const xc = clamp(x, e.up.x0, e.up.x1), hx = hFall(x, e.up.x0, e.up.x1, 0.12 * e.ew);
    if (!hx) return 0;
    const u = e.up.at(xc), l = e.lo.at(xc), bot = l + 0.7 * e.eh;
    if (y <= u + 0.4 * (l - u) || y >= bot) return 0;
    return -0.16 * e.eh * (y <= l ? smooth(u + 0.4 * (l - u), l, y) : (bot - y) / (bot - l)) * hx;
  }
  const seam = curve(LIP_IN_LO.map(P));
  const mx0 = P(78)[0], mx1 = P(308)[0], mcx = (mx0 + mx1) / 2, mw = mx1 - mx0;
  const J = 0.3 * mw;                                          // the jaw's drop, fully open
  const lens = (x) => (x <= mx0 || x >= mx1 ? 0 : Math.sqrt(1 - ((x - mcx) / (mw / 2)) ** 2) ** 0.75);
  function jaw(x, y, below) {                                  // below: a point on the split, on its lower side
    const sy = seam.at(clamp(x, mx0, mx1));
    if (Math.abs(y - sy) < 0.01 ? !below : y < sy) return 0;     // on the split itself, the side decides
    const g = clamp(1 - (Math.abs(x - mcx) / (0.5 * faceW)) ** 2);
    return J * Math.max(lens(x), g * smooth(sy, sy + 0.16 * faceH, y)) * (1 - smooth(chinY, chinY + 0.4 * faceH, y));
  }
  const corners = [P(61), P(291)], smSig2 = 2 * (0.3 * mw) ** 2, chSig2 = 2 * (0.22 * faceW) ** 2;
  function smile(x, y) {
    let dx = 0, dy = 0;
    corners.forEach((c, i) => { const wv = Math.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / smSig2); dx += (i ? 1 : -1) * 0.07 * mw * wv; dy -= 0.06 * mw * wv; });
    [P(205), P(425)].forEach((c) => { const wv = Math.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / chSig2); dy -= 0.02 * faceW * wv; });
    return [dx, dy];
  }
  function brow(x, y) {
    let dy = 0;
    eyes.forEach((e) => {
      const lidTop = e.up.at(clamp(x, e.up.x0, e.up.x1)) - 0.15 * e.eh, by = e.bc[1];
      const v = y >= lidTop ? 0 : y >= by ? smooth(lidTop, by, y) : 1 - smooth(by, by - 0.45 * faceH, y);
      dy = Math.min(dy, -0.07 * faceH * v * Math.exp(-(((x - e.bc[0]) / (0.85 * e.bw)) ** 2)));
    });
    return dy;
  }
  const morphAt = (x, y, below) => {
    const [sx, sy] = smile(x, y);
    return {
      blinkL: [0, -blink(eyes[0], x, y) * s, 0], blinkR: [0, -blink(eyes[1], x, y) * s, 0],
      jaw: [0, -jaw(x, y, below) * s, 0], smile: [sx * s, -sy * s, 0], brow: [0, -brow(x, y) * s, 0],
    };
  };
  const headW = (y) => 1 - smooth(chinY - 0.05 * faceH, shoulderY + 0.12 * faceH, y);

  /* ------------------------------------------------------------------ the body */
  // fine over the whole head and neck (a bare forehead or temple must not meet the coarse mesh), coarse elsewhere
  const fx0 = Math.max(0, fcx - Math.max(0.85 * faceW, 1.08 * hrx)), fx1 = Math.min(W, fcx + Math.max(0.85 * faceW, 1.08 * hrx));
  const fy0 = Math.max(0, Math.min(P(10)[1] - 0.3 * faceH, hairY - 0.04 * faceH)), fy1 = Math.min(H, chinY + 0.5 * faceH);
  const axis = (n, a, b, fine, coarse) => {
    const v = []; let x = 0;
    while (x < a) { v.push(x); x += coarse; }
    x = a; while (x < b) { v.push(x); x += fine; }
    x = b; while (x < n) { v.push(x); x += coarse; }
    v.push(n); return v;
  };
  const fine = Math.max(2, faceW / 64);
  const XS = axis(W, fx0, fx1, fine, 10), YS = axis(H, fy0, fy1, fine, 10);
  const NX = XS.length, NY = YS.length;
  // bend the rows near the mouth so that row j0 runs exactly along the inside of the lower lip
  let j0 = 0; for (let j = 0; j < NY; j++) if (Math.abs(YS[j] - seam.at(mcx)) < Math.abs(YS[j0] - seam.at(mcx))) j0 = j;
  const BAND = 9;
  const bend = (x, j) => {
    const wj = Math.max(0, 1 - Math.abs(j - j0) / BAND), wx = hFall(x, mx0, mx1, 0.4 * mw);
    return (seam.at(clamp(x, mx0, mx1)) - YS[j0]) * wj * wx;
  };
  const tear = (x) => x > mx0 + 0.5 && x < mx1 - 0.5;           // where the mesh is split
  const body = part(["blinkL", "blinkR", "jaw", "smile", "brow"]);
  const vid = new Int32Array(NX * NY).fill(-1), vidLow = new Int32Array(NX * NY).fill(-1);
  const used = (i, j) => {                                       // a square that isn't see-through
    const x0 = XS[i], x1 = XS[i + 1], y0 = YS[j], y1 = YS[j + 1];
    return alphaAt(x0, y0) || alphaAt(x1, y0) || alphaAt(x0, y1) || alphaAt(x1, y1) || alphaAt((x0 + x1) / 2, (y0 + y1) / 2);
  };
  const vert = (i, j, low) => {
    const n = j * NX + i, ids = low ? vidLow : vid;
    if (ids[n] >= 0) return ids[n];
    const x = XS[i], y = YS[j] + bend(XS[i], j);
    ids[n] = body.add(toW(x, y, depth(x, y)), [x / W, 1 - y / H], null, headW(y), morphAt(x, y, low), normalAt(x, y));
    return ids[n];
  };
  for (let j = 0; j < NY - 1; j++) for (let i = 0; i < NX - 1; i++) {
    if (!used(i, j)) continue;
    // the square just below the split row takes the lower copies of its points on that row
    const lowTop = j === j0;
    const a = vert(i, j, lowTop && tear(XS[i])), b = vert(i + 1, j, lowTop && tear(XS[i + 1]));
    const c = vert(i, j + 1, false), d = vert(i + 1, j + 1, false);
    body.idx.push(a, c, b, b, c, d);
  }

  /* ------------------------------------------------------------------ the inside of the mouth */
  // Behind the face, seen only through the opening: shadow, upper teeth where the picture's lips are closed (if the
  // teeth show in the picture they're already there, above the split), lower teeth and tongue dropping with the jaw.
  const gap = P(14)[1] - P(13)[1], ownTeeth = gap > 0.05 * mw;
  const mouth = part(["jaw", "smile"]);
  const quad = (x0, x1, y0, y1, c0, c1, zOff, drop, cols = 1, shade = () => 1) => {   // a strip from x0 to x1, following the split's curve
    const start = mouth.w.length;
    for (const [row, yo, c] of [[0, y0, c0], [1, y1, c1]]) for (let k = 0; k <= cols; k++) {
      const x = x0 + (x1 - x0) * k / cols, sy = seam.at(clamp(x, mx0, mx1));
      const side = smooth(0, 0.3, Math.min(x - mx0, mx1 - x) / mw);                 // darker towards the corners
      const col = hex(c).map((v) => v * (0.3 + 0.7 * side) * shade(k / cols));
      const [smx, smy] = smile(x, sy);
      // behind every part of the face it could show through: the lips, and the chin and cheeks, which sit further back
      let zb = -Infinity; for (let k2 = -0.2; k2 <= 0.5; k2 += 0.1) zb = Math.max(zb, depth(x, sy + k2 * mw));
      mouth.add(toW(x, sy + yo * mw, zb + zOff * faceW), null, col, 1, { jaw: [0, drop ? -J * lens(x) * s : 0, 0], smile: [smx * s, -smy * s, 0] }, normalAt(x, sy));
    }
    for (let k = 0; k < cols; k++) { const a = start + k, b = start + cols + 1 + k; mouth.idx.push(a, b, a + 1, a + 1, b, b + 1); }
  };
  const mxa = mx0 - 0.04 * mw, mxb = mx1 + 0.04 * mw;
  // the dark of the mouth: a deep warm dark, a little lighter low down
  quad(mxa, mxb, -0.16, 0.08, "#160a0a", "#221010", 0.034, false, 20);
  quad(mxa, mxb, 0.08, 0.42, "#221010", "#2c1515", 0.034, false, 20);
  // the tongue, on the floor of the mouth behind the lower teeth: it shows, dimly, only when the mouth opens wide
  quad(mx0 + 0.16 * mw, mx1 - 0.16 * mw, -0.12, 0.12, "#221010", "#4a2224", 0.03, true, 12, (u) => 0.35 + 0.65 * Math.sin(Math.PI * u));
  // teeth: shaded under the lip, the front ones a little longer; they reach behind the lips, so only their edges show.
  // Upper ones stay (only where the picture's lips are closed: otherwise the picture's own teeth are above the split
  // already); the lower front ones drop with the jaw.
  const teeth = (n, a, b, top, len, c0, c1, drop) => {
    for (let k = 0; k < n; k++) {
      const xa = mx0 + mw * (a + (b - a) * k / n), xb = mx0 + mw * (a + (b - a) * (k + 1) / n);
      const mid = 1 - Math.abs((k + 0.5) / n - 0.5) * 1.1, tone = 0.9 + 0.1 * Math.sin(k * 2.7 + n);   // no two quite alike
      quad(xa, xb, top, top + len * (0.7 + 0.3 * mid), c0, c1, 0.026, drop, 4, (u) => tone * (0.8 + 0.2 * Math.sin(Math.PI * u) ** 0.6));
    }
  };
  if (!ownTeeth) teeth(8, 0.14, 0.86, -0.12, 0.19, "#3a302a", "#b8ac9b", false);
  teeth(6, 0.24, 0.76, -0.06, 0.16, "#a39787", "#4a4038", true);
  /* ------------------------------------------------------------------ the eyes: an atlas of the two eyes with the iris painted out */
  const boxes = eyes.map((e) => {
    const xs = e.poly.map((p) => p[0]), ys = e.poly.map((p) => p[1]);
    return [Math.floor(Math.min(...xs)) - 3, Math.floor(Math.min(...ys)) - 3, Math.ceil(Math.max(...xs)) + 3, Math.ceil(Math.max(...ys)) + 3];
  });
  const AW = boxes.reduce((a, b) => a + (b[2] - b[0]) + 2, 0), AH = Math.max(...boxes.map((b) => b[3] - b[1]));
  const atlas = new Uint8ClampedArray(AW * AH * 4);
  let ax = 0;
  const atlasAt = boxes.map((b) => { const o = ax; ax += b[2] - b[0] + 2; return o; });
  eyes.forEach((e, ei) => {
    const [bx0, by0, bx1, by1] = boxes[ei], ox = atlasAt[ei], rr = e.R * 1.12;
    for (let y = by0; y < by1; y++) {
      const row = [];
      for (let x = bx0; x < bx1; x++) row.push(rgbAt(x, y).concat(alphaAt(x, y)));
      // the iris's span on this row, inside the opening, filled from the white on either side of it
      const dy = y - e.ic[1];
      if (Math.abs(dy) < rr) {
        const half = Math.sqrt(rr * rr - dy * dy), xa = Math.floor(e.ic[0] - half), xb = Math.ceil(e.ic[0] + half);
        const L = e.open(xa - 2, y) ? rgbAt(xa - 2, y) : null, Rr = e.open(xb + 2, y) ? rgbAt(xb + 2, y) : null;
        for (let x = xa; x <= xb; x++) {
          if (x < bx0 || x >= bx1 || !e.open(x, y)) continue;
          const u = (x - xa) / Math.max(1, xb - xa);
          const c = L && Rr ? L.map((v, k) => v * (1 - u) + Rr[k] * u) : L || Rr || row[x - bx0];
          row[x - bx0] = [c[0], c[1], c[2], 255];
        }
      }
      row.forEach((c, i) => { const o = ((y - by0) * AW + ox + i) * 4; atlas[o] = c[0]; atlas[o + 1] = c[1]; atlas[o + 2] = c[2]; atlas[o + 3] = c[3]; });
    }
  });
  const atlasUV = (ei, x, y) => [(atlasAt[ei] + x - boxes[ei][0]) / AW, (y - boxes[ei][1]) / AH];

  const whites = part(["blinkL", "blinkR", "smile"]);
  const irises = part(["lookX", "lookY", "blinkL", "blinkR", "smile"], { colorSize: 4 });
  const lids = part(["blinkL", "blinkR", "lidFwd", "brow", "smile"], { colorSize: 4 });
  const eyeMorph = (x, y) => { const m = morphAt(x, y); return { blinkL: m.blinkL, blinkR: m.blinkR, smile: m.smile, brow: m.brow }; };
  eyes.forEach((e, ei) => {
    // the eye's nearest point (the eyeball bulges): every eye layer sits just in front of it
    let zNear = Infinity;
    for (let y = e.up.at(e.ic[0]) - 0.6 * e.eh; y <= e.lo.at(e.ic[0]) + 0.3 * e.eh; y += 1) for (let x = e.up.x0; x <= e.up.x1; x += 1) zNear = Math.min(zNear, depth(x, y));
    const zEye = (x, y) => Math.min(depth(x, y), zNear + 0.01 * faceW) - 0.008 * faceW;
    // the white: a fan over the opening, with an inner ring so it follows the face's depth
    const cxp = e.poly.reduce((a, p) => a + p[0], 0) / e.poly.length, cyp = e.poly.reduce((a, p) => a + p[1], 0) / e.poly.length;
    const st = whites.w.length;
    const addW = (x, y) => whites.add(toW(x, y, zEye(x, y)), atlasUV(ei, x, y), null, 1, eyeMorph(x, y), normalAt(x, y));
    addW(cxp, cyp);
    e.poly.forEach(([x, y]) => addW(cxp + (x - cxp) * 0.5, cyp + (y - cyp) * 0.5));
    e.poly.forEach(([x, y]) => addW(x, y));
    const n = e.poly.length;
    for (let i = 0; i < n; i++) {
      const a = st + 1 + i, b = st + 1 + ((i + 1) % n), c = a + n, d = b + n;
      whites.idx.push(st, a, b, a, c, b, b, c, d);
    }
    // the iris: rings out to a little past its edge, see-through where the picture shows lid rather than eye
    const SEG = 40, RINGS = [0, 0.55, 0.92, 1.14], ist = irises.w.length, zI = zNear - 0.012 * faceW;
    const midY = (x) => (e.up.at(x) + e.lo.at(x)) / 2, tilt = (midY(e.up.x1 - 0.2 * e.ew) - midY(e.up.x0 + 0.2 * e.ew)) / (0.6 * e.ew);   // sliding along the eye, not level
    const inOpen = (x, y) => (x <= e.up.x0 || x >= e.up.x1 ? 0 : smooth(e.up.at(x) - 0.3, e.up.at(x) + 1.2, y) * (1 - smooth(e.lo.at(x) - 1.2, e.lo.at(x) + 0.3, y)));
    RINGS.forEach((rr, ri) => {
      for (let k = 0; k < (ri ? SEG : 1); k++) {
        const ang = (k / SEG) * Math.PI * 2, x = e.ic[0] + Math.cos(ang) * e.R * rr, y = e.ic[1] + Math.sin(ang) * e.R * rr;
        const m = eyeMorph(x, y);
        irises.add(toW(x, y, zI), [x / W, 1 - y / H], [1, 1, 1, (ri === 3 ? 0 : 1) * inOpen(x, y)], 1,
          { ...m, lookX: [0.2 * e.ew * s, -0.2 * e.ew * tilt * s, 0], lookY: [0, 0.09 * e.ew * s, 0] }, normalAt(e.ic[0], e.ic[1]));
      }
    });
    for (let k = 0; k < SEG; k++) irises.idx.push(ist, ist + 1 + k, ist + 1 + ((k + 1) % SEG));
    for (let ri = 1; ri < RINGS.length - 1; ri++) for (let k = 0; k < SEG; k++) {
      const a = ist + 1 + (ri - 1) * SEG + k, b = ist + 1 + (ri - 1) * SEG + ((k + 1) % SEG);
      irises.idx.push(a, a + SEG, b, b, a + SEG, b + SEG);
    }
    // the upper lid: from the crease to just under the lashes. In a blink the skin stretches down and the band of
    // lashes moves down whole. At rest it lies on the face (so it matches the picture as the head turns); closing, it
    // comes forward over the eye. Its colours paint the closed lid: the person's lid skin, shading a little towards
    // the edge, with the lashes' own colour along it, fading out at the top and the corners.
    // the closed lid's colours: the skin just above it (where its top meets the picture) shading into the skin just
    // under the eye (where its edge meets the lower lid), each the brighter part of the skin there (so lashes, brow
    // hairs and creases don't darken it) and smoothed along the eye (no stripes); the lashes the darkest part of the
    // lid's edge
    const lumOf = (c) => c[0] + c[1] + c[2], mean = (cs) => [0, 1, 2].map((i) => lin(cs.reduce((a, c) => a + c[i], 0) / cs.length / 255));
    const toneIn = (xa, xb, ya, yb) => {
      const cs = []; for (let y = ya; y <= yb; y += 1) for (let x = xa; x <= xb; x += 1) cs.push(rgbAt(x, y));
      cs.sort((p, q) => lumOf(p) - lumOf(q));
      return cs.length ? mean(cs.slice(Math.floor(cs.length * 0.75), Math.ceil(cs.length * 0.95))) : null;
    };
    const edge = [];
    for (let x = e.up.x0 + 0.1 * e.ew; x <= e.up.x1 - 0.1 * e.ew; x += 1) for (let y = e.up.at(x) - 0.1 * e.eh; y <= e.up.at(x) + 0.05 * e.eh; y += 1) edge.push(rgbAt(x, y));
    edge.sort((p, q) => lumOf(p) - lumOf(q));
    const lash = edge.length ? mean(edge.slice(0, Math.max(1, Math.ceil(edge.length * 0.1)))) : [0.03, 0.02, 0.02];
    const ROW_A = [0, 0.4, 0.8, 1, 1, 1, 1, 0.5];
    const cols = 28, SKIN = 5, rowsN = 7, lst = lids.w.length, x0 = e.up.x0 - 0.06 * e.ew, x1 = e.up.x1 + 0.06 * e.ew;
    const colX = (c) => x0 + (x1 - x0) * c / cols, xa = e.up.x0 + 0.1 * e.ew, xb = e.up.x1 - 0.1 * e.ew, xm = (e.up.x0 + e.up.x1) / 2;
    const um = e.up.at(xm), lm2 = e.lo.at(xm), bm = e.brow.at(xm);
    const fall = [0.5, 0.4, 0.35];
    const skinHi = toneIn(xa, xb, bm + 0.3 * (um - bm), um - 0.35 * e.eh) || toneIn(xa, xb, um - 0.6 * e.eh, um - 0.3 * e.eh) || fall;
    const skinLo = toneIn(xa, xb, lm2 + 0.1 * e.eh, lm2 + 0.4 * e.eh) || skinHi;
    const mix = (p, q, k) => p.map((v, i) => v + (q[i] - v) * k);
    const ROW_C = [skinHi, skinHi, skinHi, skinHi, mix(skinHi, skinLo, 0.3), mix(skinHi, skinLo, 0.5).map((v) => v * 0.92), mix(mix(skinHi, skinLo, 0.6), lash, 0.45), mix(lash, skinLo, 0.25)];
    for (let c = 0; c <= cols; c++) {
      const x = colX(c), xc = clamp(x, e.up.x0, e.up.x1), u = e.up.at(xc), l = e.lo.at(xc);
      const top = Math.max(e.brow.at(xc) + 0.45 * (u - e.brow.at(xc)), u - 1.25 * e.eh), bottom = u;
      const lt = u - Math.min(0.16 * e.eh, 0.4 * (u - top)), shut = l + 0.03 * e.eh;
      const colA = hFall(x, e.up.x0, e.up.x1, 0.06 * e.ew), soft = smooth(x0, e.up.x0 + 0.2 * e.ew, x) * (1 - smooth(e.up.x1 - 0.2 * e.ew, x1, x));
      for (let r = 0; r <= rowsN; r++) {
        const y = r <= SKIN ? top + (lt - top) * r / SKIN : lt + (bottom - lt) * (r - SKIN) / (rowsN - SKIN);
        const g = r <= SKIN ? r / SKIN : 1;
        const dy = (shut - bottom) * g * colA;
        // at rest on the face; as soon as a blink starts (lidFwd) in front of everything it will slide over
        const m = eyeMorph(x, y), z0 = depth(x, y) - 0.006 * faceW;
        let zPath = zNear; for (let k = 0; k <= 1; k += 0.1) zPath = Math.min(zPath, depth(x, y + dy * k));
        const shutM = [0, -dy * s, 0], fwd = [0, 0, Math.max(0, z0 - (zPath - 0.016 * faceW)) * s];
        const col = ROW_C[r];
        lids.add(toW(x, y, z0), [x / W, 1 - y / H], [...col, ROW_A[r] * soft], 1, { brow: m.brow, smile: m.smile, lidFwd: fwd, blinkL: ei ? [0, 0, 0] : shutM, blinkR: ei ? shutM : [0, 0, 0] }, normalAt(x, y));
      }
    }
    for (let c = 0; c < cols; c++) for (let r = 0; r < rowsN; r++) { const a = lst + c * (rowsN + 1) + r, b = a + rowsN + 1; lids.idx.push(a, b, a + 1, a + 1, b, b + 1); }
  });

  /* ------------------------------------------------------------------ where things are */
  return {
    body: pack(body), mouth: pack(mouth), whites: pack(whites), irises: pack(irises), lids: pack(lids),
    atlas: { width: AW, height: AH, data: atlas },
    pivotHead: toW(fcx, chinY - 0.15 * faceH, 0.2 * hrz), pivotTorso: toW(fcx, H, zt0),
    faceAt: toW(fcx, fcy, -0.1 * faceW), topAt: toW(fcx, hairY, 0),
    radius: Math.hypot(W, H) * s,
  };
}
