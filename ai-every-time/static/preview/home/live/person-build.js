/**
 * Realistic people for the home page, built the way GDAI City builds them
 * (client/src/metaverse/engine/humans.ts there): a face with eyelashes, hair, garments and head
 * coverings taken from Microsoft Rocketbox people (MIT licence, see people/LICENSE-Rocketbox.md),
 * all bound to one skeleton per body frame, then recoloured (skin, hair, garments, makeup,
 * facial hair, eyes) with the masks that come with each part. Glasses are made to fit the face.
 *
 *   const person = await loadPerson(look, { base: "people", renderer });
 *   scene.add(person.root);
 *   const mixer = new THREE.AnimationMixer(person.root);
 *   mixer.clipAction(clips.find(c => c.name === "wave")).play();   // clips: loadClips(frame)
 *
 * `look` is shaped like GDAI's Look (shared/metaverse/look.ts). The person stands at the origin
 * with feet at y = 0, faces +z and is in metres. Nothing here poses the bones: animate them with
 * an AnimationMixer and turn face joints (Bip01_MJaw, Bip01_LEye, ...) as you like.
 */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

/* ------------------------------------------------------------ downloads */

const loader = new GLTFLoader();

// Parsed files and mask textures by URL, shared by every person. A failed download is
// forgotten, so the next person who needs it tries again.
const files = new Map();
const masks = new Map();
const shapes = new Map();   // photo faces' vertex offsets (ArrayBuffers) by URL

function loadFile(url) {
  let p = files.get(url);
  if (!p) {
    p = fetch(url)
      .catch(err => {
        throw new Error(`${url}: ${err.message}`);
      })
      .then(r => {
        if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
        return r.arrayBuffer();
      })
      .then(buf => loader.parseAsync(buf, ""));
    p.catch(() => files.delete(url));
    files.set(url, p);
  }
  return p;
}

// Masks are in the same UV space as the glTF textures (not flipped), and are data, not colour.
function loadMask(url) {
  let p = masks.get(url);
  if (!p) {
    p = new THREE.TextureLoader().loadAsync(url).then(
      t => {
        t.flipY = false;
        t.colorSpace = THREE.NoColorSpace;
        t.needsUpdate = true;
        return t;
      },
      () => {
        throw new Error(`${url}: could not load`);
      },
    );
    p.catch(() => masks.delete(url));
    masks.set(url, p);
  }
  return p;
}

/** A companion's photo face texture (live/faces3d/<slug>.webp): colour, in the same UV space as the head's own. */
function loadPhotoTexture(url) {
  let p = masks.get(url);
  if (!p) {
    p = new THREE.TextureLoader().loadAsync(url).then(
      t => {
        t.flipY = false;
        t.colorSpace = THREE.SRGBColorSpace;
        t.anisotropy = 4;
        t.needsUpdate = true;
        return t;
      },
      () => {
        throw new Error(`${url}: could not load`);
      },
    );
    p.catch(() => masks.delete(url));
    masks.set(url, p);
  }
  return p;
}

/** A companion's photo face shape (live/faces3d/<slug>.bin): how far each vertex of the head's meshes moves. */
function loadShape(url) {
  let p = shapes.get(url);
  if (!p) {
    p = fetch(url).then(r => {
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
      return r.arrayBuffer();
    });
    p.catch(() => shapes.delete(url));
    shapes.set(url, p);
  }
  return p;
}

/*
 * Letting go of downloads. Each person holds the files and masks it was built from; one that no one holds waits in a
 * short list (so going back to a recent companion is instant) and, pushed off its end, is freed: its copies on the
 * graphics card, its decoded pictures, and the cache entry. The rigs and clips stay for the whole visit.
 */
const holds = new Map();
const unheld = [];
const UNHELD_KEEP = 24;
function hold(url) {
  holds.set(url, (holds.get(url) || 0) + 1);
  const i = unheld.indexOf(url);
  if (i >= 0) unheld.splice(i, 1);
}
function letGo(url) {
  const n = (holds.get(url) || 0) - 1;
  if (n > 0) { holds.set(url, n); return; }
  holds.delete(url);
  if (/\/(rig|clips)-[fm]\.glb$/.test(url)) return;
  unheld.push(url);
  while (unheld.length > UNHELD_KEEP) free(unheld.shift());
}
const dropTexture = (t) => { if (!t) return; t.dispose(); t.source?.data?.close?.(); };
function free(url) {
  const f = files.get(url), m = masks.get(url);
  files.delete(url);
  masks.delete(url);
  shapes.delete(url);
  f?.then(g => g.scene.traverse(o => {
    if (o.geometry) {
      for (const r of o.geometry.userData.ranged?.values() ?? []) r.dispose();
      o.geometry.dispose();
    }
    for (const mat of [].concat(o.material || [])) {
      for (const k of ["map", "normalMap", "alphaMap", "roughnessMap", "metalnessMap", "emissiveMap"]) dropTexture(mat[k]);
      mat.dispose();
    }
  }), () => {});
  m?.then(dropTexture, () => {});
}

/**
 * A head with its own scarf (female_adult_06, female_adult_10): its m0 green channel is the
 * scarf, but it also marks the eyeliner and lip lines, small islands inside the skin, which would
 * take the scarf's colour. A copy of the mask without those islands (a fix GDAI doesn't have).
 */
function loadScarfMask(url) {
  const key = `${url}#scarf`;
  let p = masks.get(key);
  if (!p) {
    p = loadMask(url).then(t => {
      const img = t.image;
      const w = img.width, h = img.height;
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0);
      const data = ctx.getImageData(0, 0, w, h);
      const px = data.data;
      const scarf = i => px[i * 4 + 1] > 64;
      const label = new Int32Array(w * h).fill(-1);
      const drop = new Uint8Array(w * h);
      const stack = [];
      for (let start = 0; start < w * h; start++) {
        if (!scarf(start) || label[start] >= 0) continue;
        // One island of scarf texels, and what borders it.
        const island = [];
        let skin = 0, other = 0;
        label[start] = start;
        stack.push(start);
        while (stack.length) {
          const i = stack.pop();
          island.push(i);
          const x = i % w, y = (i / w) | 0;
          for (const [nx, ny] of [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]]) {
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
              other++;
              continue;
            }
            const n = ny * w + nx;
            if (scarf(n)) {
              if (label[n] < 0) {
                label[n] = start;
                stack.push(n);
              }
            } else if (px[n * 4] > 128) skin++;
            else other++;
          }
        }
        // Small and enclosed by skin: a facial feature, not scarf.
        if (island.length < 0.02 * w * h && skin > 0.6 * (skin + other)) for (const i of island) drop[i] = 1;
      }
      // Clear those islands and their soft edges (two texels out).
      for (let pass = 0; pass < 2; pass++) {
        const grow = drop.slice();
        for (let i = 0; i < w * h; i++) {
          if (drop[i] || scarf(i)) continue;
          const x = i % w, y = (i / w) | 0;
          if ((x > 0 && drop[i - 1]) || (x < w - 1 && drop[i + 1]) || (y > 0 && drop[i - w]) || (y < h - 1 && drop[i + w])) grow[i] = 1;
        }
        drop.set(grow);
      }
      for (let i = 0; i < w * h; i++) if (drop[i]) px[i * 4 + 1] = 0;
      ctx.putImageData(data, 0, 0);
      const out = new THREE.CanvasTexture(canvas);
      out.flipY = false;
      out.colorSpace = THREE.NoColorSpace;
      out.minFilter = THREE.LinearMipmapLinearFilter;
      return out;
    });
    p.catch(() => masks.delete(key));
    masks.set(key, p);
  }
  return p;
}

/** The motion-captured clips of a frame ('female' or 'male'): idle, walk, run, sit, wave, dance, clap, cheer, talk. */
export async function loadClips(frame, { base = "people" } = {}) {
  const g = await loadFile(`${base}/clips-${frame[0]}.glb`);
  return g.animations;
}

/**
 * How far (m) to lift the body per clip so the soles rest on the floor (GDAI's SOLE_LIFT):
 * the captured clips dip the planted shoe a little below the rig's origin.
 */
export const SOLE_LIFT = {
  female: { idle: 0.005, talk: 0.005, walk: 0.007, run: 0.007, dance: 0.009, wave: 0.009, clap: 0.004, cheer: 0.005 },
  male: { talk: 0.002, walk: 0.009, run: 0.009, dance: 0.002, clap: 0.002 },
};

/* ------------------------------------------------------------ catalog */

const byId = new Map();
const sourceById = id => {
  if (!byId.size) for (const s of SOURCES) byId.set(s.id, s);
  return id ? byId.get(id) : undefined;
};

/** Where a worn accessory comes from, per frame: [person id, part name]. */
const ACCESSORY_SOURCES = {
  hardhat: { female: ["construction_female_01", "helmet"], male: ["construction_male_03", "helmet"] },
  ghutra: { male: ["male_adult_21", "ghutra"] },
  shemagh: { male: ["male_adult_19", "ghutra"] },
  stethoscope: { female: ["medical_female_02", "stethoscope"], male: ["medical_male_03", "stethoscope"] },
  toolbelt: { male: ["construction_male_03", "tools"] },
};
/** Head coverings cut from a person's body: [person id, mesh name]. */
const COVER_SOURCES = { hijab: ["female_adult_10", "cover_hijab"], khimar: ["female_adult_10", "cover_khimar"] };
/** Bare lower legs to fill an open ankle with, per frame: [person, slot]. A man's is a dark sock. */
const ANKLE_DONOR = { female: ["female_adult_02", "bottom"], male: ["business_male_01", "bottom"] };
/** Fill when the bottom ends this close (cm) to the shoe's top or above it. */
const ANKLE_TOLERANCE = 1;

const LIP_DEFAULT = "#C2566E";
const EYESHADOW_DEFAULT = "#7A5638";
const BLUSH_COLOR = "#E0707A";

const coversHead = l => l.cover !== "none" || l.hat === "ghutra" || l.hat === "shemagh";

/** Hats and extras made from people's parts, per frame (others are ignored). */
const HATS_FOR = { female: ["hardhat"], male: ["hardhat", "ghutra", "shemagh"] };
const EXTRAS_FOR = { female: ["stethoscope"], male: ["stethoscope", "toolbelt"] };

/** The look with every field present (GDAI's defaults), and what its frame can't wear taken off. */
function fullLook(look) {
  const l = { hair: "", outfit: "", top: "", bottom: "", shoes: "", cover: "none", hat: "none", glasses: "none", extras: [], beard: "none", ...look };
  l.frame = l.frame === "male" ? "male" : "female";
  l.colors = { ...(look.colors || {}) };
  l.makeup = { lips: 0, eyeshadow: 0, blush: 0, ...(look.makeup || {}) };
  l.extras = (Array.isArray(l.extras) ? l.extras : []).filter(e => EXTRAS_FOR[l.frame].includes(e));
  if (!HATS_FOR[l.frame].includes(l.hat)) l.hat = "none";
  if (l.frame === "male" || !COVER_SOURCES[l.cover]) l.cover = "none";
  if (l.frame === "female") l.beard = "none";
  return l;
}

/* ------------------------------------------------------------ recolour */

// The recolour shader of GDAI (engine/recolor.ts), on three.js materials. A part has up to three
// RGB masks (m0..m2), so nine channels, one per colour slot:
//   body:      m0 skin, top 1, top 2   m1 top 3, bottom 1, bottom 2   m2 shoes, -, -
//   head:      m0 skin, scalp hair, eyebrows   m1 lips, eyelids, cheeks   m2 moustache, beard, iris
//   accessory: m0 -, colour 1, colour 2
// Outfits and head coverings use the top channels. Hair cards have no mask: channel 0 is all of it.
const FABRIC = 0; // the target colour with the texture's light and dark
const SKIN = 1; // a per-channel gain from the texture's skin colour, so pores and freckles stay
const PAINT = 2; // makeup and facial hair, painted over with a little shading kept
const N = 9;

/** sRGB hex to linear RGB. */
function linear(hex) {
  const n = parseInt(hex.slice(1), 16);
  const f = c => {
    const v = c / 255;
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  };
  return [f((n >> 16) & 255), f((n >> 8) & 255), f(n & 255)];
}

const RECOLOR_DECL = `
uniform vec4 rcTarget[${N}];
uniform vec4 rcSource[${N}];
uniform vec4 rcParams[${N}];
#ifndef RECOLOR_WHOLE
uniform sampler2D rcMask0;
#endif
#ifdef RECOLOR_M1
uniform sampler2D rcMask1;
#endif
#ifdef RECOLOR_M2
uniform sampler2D rcMask2;
#endif
`;

// Right after the texture's colour is known (linear), before alpha testing and lighting.
const RECOLOR_CODE = `
{
  const vec3 rcLum = vec3(0.2126, 0.7152, 0.0722);
  vec3 rcBase = diffuseColor.rgb;
  float rcL = dot(rcBase, rcLum);
  float rcW[${N}];
#ifdef RECOLOR_WHOLE
  rcW[0] = 1.0; rcW[1] = 0.0; rcW[2] = 0.0; rcW[3] = 0.0; rcW[4] = 0.0; rcW[5] = 0.0; rcW[6] = 0.0; rcW[7] = 0.0; rcW[8] = 0.0;
#else
  vec3 rcM0 = texture2D(rcMask0, vMapUv).rgb;
#ifdef RECOLOR_M1
  vec3 rcM1 = texture2D(rcMask1, vMapUv).rgb;
#else
  vec3 rcM1 = vec3(0.0);
#endif
#ifdef RECOLOR_M2
  vec3 rcM2 = texture2D(rcMask2, vMapUv).rgb;
#else
  vec3 rcM2 = vec3(0.0);
#endif
  rcW[0] = rcM0.r; rcW[1] = rcM0.g; rcW[2] = rcM0.b;
  rcW[3] = rcM1.r; rcW[4] = rcM1.g; rcW[5] = rcM1.b;
  rcW[6] = rcM2.r; rcW[7] = rcM2.g; rcW[8] = rcM2.b;
#endif
#ifdef RECOLOR_PHOTO
  // A photo face: its texture's alpha is how much of a texel is the photo. There it's all skin (in the stock face's
  // colours, so the skin gain gives the photo's), and the stock scalp hair, eyebrows, lips, eyelids, cheeks and beard
  // aren't painted: the photo has its own.
  float rcPh = clamp(diffuseColor.a, 0.0, 1.0);
  diffuseColor.a = 1.0;
  rcW[0] = mix(rcW[0], 1.0, rcPh);
  rcW[1] *= 1.0 - rcPh; rcW[2] *= 1.0 - rcPh; rcW[3] *= 1.0 - rcPh; rcW[4] *= 1.0 - rcPh; rcW[5] *= 1.0 - rcPh;
  rcW[6] *= 1.0 - rcPh; rcW[7] *= 1.0 - rcPh;
  // its irises are baked in the photo's eye colour
  rcW[8] = 0.0;
#endif
  // Fabric and skin channels: their weighted average, fully where their weights add up to one.
  vec3 rcAcc = vec3(0.0);
  float rcSum = 0.0;
  for (int i = 0; i < ${N}; i++) {
    vec4 t = rcTarget[i];
    vec4 s = rcSource[i];
    if (t.a <= 0.0 || s.a > 1.5) continue;
    vec4 p = rcParams[i];
    float a = smoothstep(p.x, p.y, rcW[i]) * t.a;
    if (a <= 0.002) continue;
    vec3 c;
    if (s.a < 0.5) {
      float sl = max(dot(s.rgb, rcLum), 0.002);
      float rcK = clamp(pow(rcL / sl, 0.85), 0.12, 2.8);
#ifdef RECOLOR_PHOTO
      // a photo face's scalp paint (the band of short hair between the forehead and the hair, painted on skin-light
      // texels): the hair's own colour, nearly flat, so it reads as hair, not as a grey band
      if (i == 1) rcK = clamp(rcK, 0.7, 1.1);
#endif
      c = t.rgb * rcK;
    } else {
      c = rcBase * (t.rgb / max(s.rgb, vec3(0.002)));
    }
    rcAcc += c * a;
    rcSum += a;
  }
  // Masks are filtered, so a fully covered area can read a little under one: treat 0.8 as full.
  vec3 rcOut = rcSum > 0.0 ? mix(rcBase, rcAcc / rcSum, smoothstep(0.0, 0.8, rcSum)) : rcBase;
  // Makeup and facial hair are painted over that.
  for (int i = 0; i < ${N}; i++) {
    vec4 t = rcTarget[i];
    vec4 s = rcSource[i];
    if (t.a <= 0.0 || s.a < 1.5) continue;
    vec4 p = rcParams[i];
    float a = smoothstep(p.x, p.y, rcW[i]) * t.a;
    if (a <= 0.002) continue;
    float sl = max(dot(s.rgb, rcLum), 0.002);
    vec3 c = t.rgb * clamp(mix(1.0, rcL / sl, 0.45), 0.45, 1.5);
    rcOut = mix(rcOut, c, clamp(a, 0.0, 1.0));
  }
  diffuseColor.rgb = rcOut;
}
`;

/**
 * Recolour a material: `maskTex` are the masks m0..m2 (or none with `whole`, which applies
 * channel 0 everywhere, for hair cards); `channels` are up to nine
 * { target (linear RGB), amount, source (linear mean under the mask), mode, lo?, hi? } or null.
 */
function recolor(mat, maskTex, whole, channels, photo = false) {
  const target = new Float32Array(N * 4), source = new Float32Array(N * 4), params = new Float32Array(N * 4);
  let any = false;
  for (let i = 0; i < N; i++) {
    params[i * 4 + 1] = 1;
    const c = channels[i];
    if (!c || c.amount <= 0 || (c.mode !== PAINT && !c.source)) continue;
    target.set([c.target[0], c.target[1], c.target[2], Math.min(1, c.amount)], i * 4);
    const src = c.source || c.target;
    source.set([src[0], src[1], src[2], c.mode], i * 4);
    params.set([c.lo ?? 0, c.hi ?? 1, 0, 0], i * 4);
    any = true;
  }
  if (!any || !mat.map || (!whole && !maskTex[0])) return;
  const m1 = !whole && !!maskTex[1], m2 = !whole && !!maskTex[2];
  const key = `recolor:${whole ? 1 : 0}${m1 ? 1 : 0}${m2 ? 1 : 0}${photo ? 1 : 0}`;
  const uniforms = {
    rcTarget: { value: target },
    rcSource: { value: source },
    rcParams: { value: params },
    rcMask0: { value: whole ? null : maskTex[0] },
    rcMask1: { value: m1 ? maskTex[1] : null },
    rcMask2: { value: m2 ? maskTex[2] : null },
  };
  mat.userData.recolor = uniforms;
  mat.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms);
    const defines = (whole ? "#define RECOLOR_WHOLE\n" : "") + (m1 ? "#define RECOLOR_M1\n" : "") + (m2 ? "#define RECOLOR_M2\n" : "") + (photo ? "#define RECOLOR_PHOTO\n" : "");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${defines}${RECOLOR_DECL}`)
      .replace("#include <color_fragment>", `#include <color_fragment>\n${RECOLOR_CODE}`);
  };
  mat.customProgramCacheKey = () => key;
  mat.needsUpdate = true;
}

/* ------------------------------------------------------------ geometry helpers */

/** Join touching index ranges, so neighbouring slots draw in one call. */
function mergeRanges(ranges) {
  const sorted = ranges.map(r => [r[0], r[1]]).sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const r of sorted) {
    const last = out[out.length - 1];
    if (last && last[0] + last[1] === r[0]) last[1] += r[1];
    else out.push(r);
  }
  return out;
}

/**
 * A view of a part's geometry that draws only some triangle ranges ([start, count]), as groups.
 * It shares the vertex data with the downloaded file and is kept with it, so no person ever
 * disposes it.
 */
function rangedGeometry(geometry, ranges) {
  if (!ranges) return geometry;
  const merged = mergeRanges(ranges);
  const key = JSON.stringify(merged);
  const cache = (geometry.userData.ranged ??= new Map());
  let g = cache.get(key);
  if (!g) {
    g = new THREE.BufferGeometry();
    g.setIndex(geometry.index);
    for (const name in geometry.attributes) g.setAttribute(name, geometry.attributes[name]);
    for (const [start, count] of merged) g.addGroup(start, count, 0);
    g.boundingBox = geometry.boundingBox;
    g.boundingSphere = geometry.boundingSphere;
    cache.set(key, g);
  }
  return g;
}

/** A part file's mesh by node name, or its first real mesh. */
function findMesh(file, name) {
  let found = null;
  file.scene.traverse(o => {
    if (found || !o.isMesh) return;
    if (name ? o.name === name || o.name.endsWith(`_${name}`) || o.name.startsWith(name) : o.name !== "rig" && o.geometry.attributes.position.count > 0) found = o;
  });
  return found;
}

/**
 * The lowest point (cm, bind pose; the files are z-up) of each person's bottom or outfit and the
 * highest point of their shoes: a bottom from one person ending above another person's low
 * shoes leaves the ankle open.
 */
const LEGS = new Map();
function measureLegs(src, body) {
  let legs = LEGS.get(src.id);
  if (legs) return legs;
  const pos = body.geometry.attributes.position;
  const idx = body.geometry.index.array;
  const span = r => {
    let lo = Infinity, hi = -Infinity;
    if (r) for (let k = r[0]; k < r[0] + r[1]; k++) {
      const z = pos.getZ(idx[k]);
      if (z < lo) lo = z;
      if (z > hi) hi = z;
    }
    return [lo, hi];
  };
  legs = { low: span(src.body.ranges.outfit ?? src.body.ranges.bottom)[0], shoeTop: span(src.body.ranges.shoes)[1] };
  LEGS.set(src.id, legs);
  return legs;
}

/** Per downloaded skeleton: whether it matches its rig's joints and inverse bind matrices. */
const sameAsRig = new WeakMap();

/** The donor's leg triangles from `lo` to `hi` cm, as a small geometry of their own. */
function ankleGeometry(body, range, lo, hi) {
  const g = body.geometry;
  const pos = g.attributes.position;
  const idx = g.index.array;
  const remap = new Map();
  const tris = [];
  for (let k = range[0]; k + 2 < range[0] + range[1]; k += 3) {
    const z0 = pos.getZ(idx[k]), z1 = pos.getZ(idx[k + 1]), z2 = pos.getZ(idx[k + 2]);
    if (Math.min(z0, z1, z2) >= hi || Math.max(z0, z1, z2) <= lo) continue;
    for (let j = 0; j < 3; j++) {
      const v = idx[k + j];
      let n = remap.get(v);
      if (n === undefined) remap.set(v, (n = remap.size));
      tris.push(n);
    }
  }
  if (!tris.length) return null;
  const verts = Array.from(remap.keys());
  const out = new THREE.BufferGeometry();
  for (const name in g.attributes) {
    const a = g.attributes[name];
    // quantised normals come interleaved (a stride wider than the item), so read with the real stride and offset
    const stride = a.isInterleavedBufferAttribute ? a.data.stride : a.itemSize, off = a.isInterleavedBufferAttribute ? a.offset : 0;
    const arr = new a.array.constructor(verts.length * a.itemSize);
    verts.forEach((v, n) => {
      for (let i = 0; i < a.itemSize; i++) arr[n * a.itemSize + i] = a.array[v * stride + off + i];
    });
    out.setAttribute(name, new THREE.BufferAttribute(arr, a.itemSize, a.normalized));
  }
  out.setIndex(tris);
  return out;
}

/* ------------------------------------------------------------ glasses */

/** Axes of a head frame: right (toward the person's left eye), up, forward (+z). */
function axes(F) {
  const right = F.eyes[0].clone().sub(F.eyes[1]).normalize();
  const up = new THREE.Vector3(0, 1, 0);
  const fwd = new THREE.Vector3().crossVectors(right, up).normalize();
  if (fwd.z < 0) fwd.multiplyScalar(-1);
  return { right, up, fwd };
}

/** A tube through `points` (a smooth curve; closed for rims). */
function tube(points, radius, radial, closed = false) {
  const curve = new THREE.CatmullRomCurve3(points, closed, "centripetal");
  return new THREE.TubeGeometry(curve, closed ? 96 : Math.max(8, points.length * 6), radius, radial, closed);
}

/** Glasses made to fit a face (GDAI's buildGlasses), in the head joint's space. */
function buildGlasses(style, F, colorHex) {
  const { right, up, fwd } = axes(F);
  const V = (...terms) => terms.reduce((acc, [v, s]) => acc.addScaledVector(v, s), new THREE.Vector3());
  const sun = style === "sun";
  const w = style === "round" ? 0.0205 : sun ? 0.0285 : 0.026;
  const h = style === "round" ? 0.0205 : sun ? 0.022 : 0.0188;
  const n = style === "round" ? 2 : style === "browline" ? 6 : 4;
  const lensCenter = e => V([e, 1], [fwd, 0.0225], [up, 0.0015]);
  const outline = c => {
    const pts = [];
    for (let i = 0; i <= 40; i++) {
      const a = (i / 40) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      // Superellipse: round to rectangular.
      const x = w * Math.sign(ca) * Math.pow(Math.abs(ca), 2 / n);
      const y = h * Math.sign(sa) * Math.pow(Math.abs(sa), 2 / n);
      pts.push(V([c, 1], [right, x], [up, y], [fwd, -0.004 * (x / w) ** 2]));
    }
    return pts;
  };
  const centers = [lensCenter(F.eyes[0]), lensCenter(F.eyes[1])];
  const thick = style === "browline" ? 0.0019 : 0.0015;
  const parts = [];
  for (const c of centers) parts.push(tube(outline(c).slice(0, 40), thick, 8, true));
  if (style === "browline") for (const c of centers) parts.push(tube(outline(c).filter((_, i) => i >= 4 && i <= 16), 0.003, 8));
  // Bridge over the nose.
  const a = V([centers[0], 1], [right, -w]), b = V([centers[1], 1], [right, w]);
  const mid = V([a, 0.5], [b, 0.5], [up, 0.006], [fwd, 0.002]);
  parts.push(tube([a, V([a, 0.5], [mid, 0.5], [up, 0.002]), mid, V([b, 0.5], [mid, 0.5], [up, 0.002]), b], thick, 6));
  // Temples back to the ears.
  const halfW = Math.min(0.08, Math.max(0.066, F.halfWidth - 0.012));
  for (const [i, side] of [[0, 1], [1, -1]]) {
    const start = V([centers[i], 1], [right, side * w], [up, h * 0.35]);
    const ear = V([F.center, 1], [right, side * (halfW + 0.003)], [up, 0.004], [fwd, -0.085]);
    const hook = V([ear, 1], [fwd, -0.012], [up, -0.018]);
    parts.push(tube([start, V([start, 0.5], [ear, 0.5], [right, side * 0.004]), ear, hook], thick * 0.85, 6));
  }
  const frameGeo = mergeGeometries(parts);
  parts.forEach(p => p.dispose());
  const frameMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(colorHex || "#1C1C1E"), roughness: 0.35, metalness: 0.25 });
  const frame = new THREE.Mesh(frameGeo, frameMat);
  frame.name = "glasses-frame";
  // Lenses: a fan of triangles inside each rim.
  const positions = [];
  const indices = [];
  for (const c of centers) {
    const base = positions.length / 3;
    positions.push(c.x, c.y, c.z);
    for (const p of outline(c).slice(0, 40)) positions.push(p.x, p.y, p.z);
    for (let i = 0; i < 40; i++) indices.push(base, base + 1 + i, base + 1 + ((i + 1) % 40));
  }
  const lensGeo = new THREE.BufferGeometry();
  lensGeo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  lensGeo.setIndex(indices);
  lensGeo.computeVertexNormals();
  const lensMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(sun ? "#151515" : "#dfe8ee"),
    transparent: true,
    opacity: sun ? 0.82 : 0.14,
    roughness: 0.08,
    metalness: 0,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const lenses = new THREE.Mesh(lensGeo, lensMat);
  lenses.name = "glasses-lenses";
  lenses.renderOrder = 1;
  for (const m of [frame, lenses]) m.geometry.applyMatrix4(F.toHead);
  return [frame, lenses];
}

/* ------------------------------------------------------------ person */

/** Photo faces are on unless the page's address says ?photoface=0 (to compare with the stock faces). */
const PHOTO_FACES = typeof location === "undefined" ? true : (new URLSearchParams(location.search).get("photoface") ?? "1");

/**
 * Build a person from a look. Resolves once every file it needs is downloaded; rejects if one
 * can't be (try again later: failed downloads are not kept). Returns
 *   root       a Group: the rig and every part (metres, feet at y = 0, facing +z)
 *   bones      the rig's joints by name (Bip01_Head, Bip01_MJaw, Bip01_LEyeBlinkTop, ...; also
 *              the Bip01 and Bip01_Footsteps nodes the clips move)
 *   meshes     the parts drawn (skinned) and the glasses (children of Bip01_Head)
 *   landmarks  the face's catalog landmarks (eyes, nose, mouth, chin, ...: metres, rest pose)
 *   textures   the textures it draws with, shared with other people: don't dispose them
 *   dispose()  frees what is this person's own (materials, glasses, skeleton)
 */
export async function loadPerson(input, { base = "people", renderer = null, photoFaces = PHOTO_FACES } = {}) {
  const look = fullLook(input);
  const frame = look.frame;
  const face = sourceById(look.face);
  if (!face) throw new Error(`Unknown face: ${look.face}`);
  const glb = (id, part) => `${base}/${id}-${part}.glb`;
  const maskUrl = (id, part, n) => `${base}/${id}-${part}-m${n}.png`;
  const headMasks = id => [0, 1, 2].map(n => maskUrl(id, "head", n));
  const bodyMasks = id => [0, 1, 2].map(n => maskUrl(id, "body", n));
  const loadAny = url => (url.endsWith("#scarf") ? loadScarfMask(url.slice(0, -6)) : loadMask(url));

  /* The parts this look needs: a file, its masks, and how to build the part from them. */
  const plan = [];
  const coveredByWear = coversHead(look);
  // Under a hijab or ghutra only the face shows, so hair and ears can't poke through.
  const faceOnly = coveredByWear && !face.head.covered;
  const faceMasks = headMasks(face.id);
  if (face.head.covered && look.colors.cover) faceMasks[0] += "#scarf";
  plan.push({ url: glb(face.id, "head"), masks: faceMasks, build: (file, mk) => buildFace(file, mk, face, faceOnly) });
  if (!coveredByWear && !face.head.covered && look.hair !== "none" && look.hair !== "bald") {
    const hairSrc = sourceById(look.hair || face.id);
    if (hairSrc?.head.hasHair) plan.push({ url: glb(hairSrc.id, "head"), masks: [], build: file => buildWhole(file, "hair", "hair", hairSrc) });
  }
  // Garments, grouped by the person they come from (one draw call per person).
  const slots = new Map();
  const add = (id, slot) => {
    if (!id || !sourceById(id)) return;
    const list = slots.get(id) ?? [];
    list.push(slot);
    slots.set(id, list);
  };
  if (look.outfit) add(look.outfit, "outfit");
  else {
    add(look.top, "top");
    add(look.bottom, "bottom");
  }
  add(look.shoes, "shoes");
  slots.forEach((list, id) => {
    const src = sourceById(id);
    plan.push({ url: glb(id, "body"), masks: bodyMasks(id), build: (file, mk) => buildBody(file, mk, src, list) });
  });
  if (look.cover !== "none") {
    const [id, mesh] = COVER_SOURCES[look.cover];
    const src = sourceById(id);
    plan.push({ url: glb(id, "body"), masks: [maskUrl(id, "body", 0)], build: (file, mk) => buildMasked(file, mk, mesh, "cover", src) });
  }
  // Accessories taken from people (hard hat, ghutra, shemagh, stethoscope, tool belt).
  for (const a of [look.hat, ...look.extras]) {
    const from = ACCESSORY_SOURCES[a]?.[frame];
    if (!from) continue;
    const src = sourceById(from[0]);
    plan.push({ url: glb(from[0], from[1]), masks: [maskUrl(from[0], from[1], 0)], build: (file, mk) => buildMasked(file, mk, null, "acc", src, a) });
  }

  const used = [`${base}/rig-${frame[0]}.glb`, ...plan.flatMap(p => [p.url, ...p.masks.flatMap(m => (m.endsWith("#scarf") ? [m, m.slice(0, -6)] : [m]))])];
  // Their own face from their photo (live/faces3d/, scripts/preview_home/photo_faces/), where they have one: a texture
  // and the face's shape. Without it, or if it can't be loaded, the stock face as before.
  const pf = photoFaces && photoFaces !== "0" && look.photo && look.photo.face === face.id ? look.photo : null;
  if (pf) used.push(pf.tex, pf.shape);
  used.forEach(hold);
  let rigFile, loaded, photo = null;
  try {
    [rigFile, photo, ...loaded] = await Promise.all([
      loadFile(`${base}/rig-${frame[0]}.glb`),
      pf ? Promise.all([loadPhotoTexture(pf.tex), loadShape(pf.shape)]).then(([tex, buf]) => ({ tex, buf, spec: pf }), err => {
        console.warn("[person] The photo face could not be loaded; the stock face is used.", err);
        return null;
      }) : null,
      ...plan.map(p => Promise.all([loadFile(p.url), Promise.all(p.masks.map(loadAny))])),
    ]);
  } catch (err) {
    used.forEach(letGo);   // nothing was built: let go of what was asked for
    throw err;
  }
  // The photo face's offsets, per mesh of the head file (centimetres, bind pose), checked against the meshes.
  const offsets = {};
  if (photo) {
    let at = 0;
    for (const [name, n] of Object.entries(photo.spec.meshes ?? {})) {
      offsets[name] = { from: at, n };
      at += n * 3;
    }
    if (photo.buf.byteLength !== at * 2 || !(photo.spec.step > 0)) {
      console.warn("[person] The photo face's shape doesn't fit its file; the stock face is used.");
      photo = null;
    } else photo.q = new Int16Array(photo.buf);
  }
  /** A per-person copy of a part's geometry with the photo face's offsets added (or the downloaded one). */
  function shaped(geometry, name) {
    const o = photo && photoFaces !== "tex" && offsets[name];
    const pos = geometry.attributes.position;
    if (!o || o.n !== pos.count || pos.isInterleavedBufferAttribute) return geometry;
    const g = new THREE.BufferGeometry();
    g.setIndex(geometry.index);
    for (const k in geometry.attributes) if (k !== "position") g.setAttribute(k, geometry.attributes[k]);
    const arr = new Float32Array(pos.count * 3), step = photo.spec.step;
    for (let i = 0; i < pos.count; i++) {
      arr[i * 3] = pos.getX(i) + photo.q[o.from + i * 3] * step;
      arr[i * 3 + 1] = pos.getY(i) + photo.q[o.from + i * 3 + 1] * step;
      arr[i * 3 + 2] = pos.getZ(i) + photo.q[o.from + i * 3 + 2] * step;
    }
    g.setAttribute("position", new THREE.BufferAttribute(arr, 3));
    g.computeBoundingBox();
    g.computeBoundingSphere();
    geometries.push(g);
    return g;
  }

  /* The rig: this person's own copy of the skeleton (the downloaded one stays untouched). */
  const root = new THREE.Group();
  root.name = `person:${face.id}`;
  const rig = rigFile.scene.clone(true);
  root.add(rig);
  const bones = {};
  let placeholder = null;
  rig.traverse(o => {
    if (o.isSkinnedMesh) placeholder = o;
    else if (o.name && /^Bip01/.test(o.name)) bones[o.name] = o;
  });
  const rigSkeleton = placeholder.skeleton;
  const jointNames = rigSkeleton.bones.map(b => b.name);
  const skeleton = new THREE.Skeleton(jointNames.map(n => bones[n]), rigSkeleton.boneInverses.map(m => m.clone()));
  placeholder.bind(skeleton, new THREE.Matrix4());
  placeholder.visible = false;
  const meshParent = placeholder.parent;
  root.updateMatrixWorld(true);

  const meshes = [];
  const materials = [];
  const geometries = []; // made for this person (disposed with it)
  const skeletons = [skeleton];
  const textures = new Set();

  /** A skinned copy of a downloaded mesh on this person's skeleton, with its own material. */
  function skinned(src, geometry = src.geometry, ranges) {
    const mat = src.material.clone();
    // Hair cards and lashes are cut out by their alpha: with multisampling their edges soften instead of looking like wire.
    if (mat.alphaTest > 0) mat.alphaToCoverage = true;
    // Drawn in ranges, the mesh takes its material as a list (one group per range).
    const m = new THREE.SkinnedMesh(rangedGeometry(geometry, ranges), ranges ? [mat] : mat);
    m.name = src.name;
    m.bind(skeletonFor(src), new THREE.Matrix4());
    // The bones move the parts far from their rest boxes; the person is small, so always draw.
    m.frustumCulled = false;
    meshParent.add(m);
    meshes.push(m);
    materials.push(mat);
    for (const t of [mat.map, mat.normalMap, mat.alphaMap, mat.roughnessMap]) if (t) textures.add(t);
    return m;
  }

  /**
   * The skeleton a part binds to: the person's own when the part's joints and inverse bind
   * matrices match the rig's (all Rocketbox parts of a frame do, to a fraction of a mm), else
   * one with the part's own inverse bind matrices on the same bones.
   */
  function skeletonFor(src) {
    const sk = src.skeleton;
    let same = sameAsRig.get(sk);
    if (same === undefined) {
      same =
        sk.bones.length === jointNames.length &&
        sk.bones.every((b, i) => b.name === jointNames[i]) &&
        sk.boneInverses.every((m, i) => m.elements.every((e, k) => Math.abs(e - rigSkeleton.boneInverses[i].elements[k]) < 0.05));
      sameAsRig.set(sk, same);
    }
    if (same) return skeleton;
    const own = new THREE.Skeleton(
      sk.bones.map(b => bones[b.name]),
      sk.boneInverses.map(m => m.clone()),
    );
    if (own.bones.some(b => !b)) throw new Error(`${src.name}: joints missing from the rig`);
    skeletons.push(own);
    return own;
  }

  /* -------- parts: each skinned copy is queued with its masks and role for the colours below */

  const recolorJobs = [];
  const job = (mesh, mk, whole, role, src, extra) => {
    recolorJobs.push({ mesh, masks: mk, whole, role, src, extra });
    for (const t of mk) if (t) textures.add(t);
  };

  function buildFace(file, mk, src, only) {
    const faceMesh = findMesh(file, "face");
    if (faceMesh) {
      const r = src.head.ranges;
      const m = skinned(faceMesh, shaped(faceMesh.geometry, "face"), only ? [r.face, r.inner] : undefined);
      if (photo && photoFaces !== "shape") {
        // the photo face's texture instead of the stock one (same UVs, same sampling)
        for (const mat of [].concat(m.material)) {
          const old = mat.map;
          photo.tex.wrapS = old?.wrapS ?? photo.tex.wrapS;
          photo.tex.wrapT = old?.wrapT ?? photo.tex.wrapT;
          mat.map = photo.tex;
          textures.delete(old);
          textures.add(photo.tex);
        }
      }
      recolorJobs.push({ mesh: m, masks: mk, whole: false, role: "face", src, photo: !!photo && photoFaces !== "shape" });
      for (const t of mk) if (t) textures.add(t);
    }
    const lashes = findMesh(file, "lashes");
    // (marked: person3d.js hides them while the eyes are shut, when their cards would streak down over the closed lid)
    if (lashes) skinned(lashes, shaped(lashes.geometry, "lashes")).userData.lashes = true;
    // A covered head's cards are its scarf's fringe: they belong to the face, in the scarf's colour.
    if (src.head.covered) {
      const fringe = findMesh(file, "hair");
      if (fringe) job(skinned(fringe, shaped(fringe.geometry, "hair")), [], true, "fringe", src);
    }
  }

  function buildWhole(file, meshName, role, src) {
    const mesh = findMesh(file, meshName);
    // the face's own hair takes the photo face's shape with it
    if (mesh) job(skinned(mesh, src.id === face.id ? shaped(mesh.geometry, meshName) : mesh.geometry), [], true, role, src);
  }

  function buildMasked(file, mk, meshName, role, src, extra) {
    const mesh = findMesh(file, meshName);
    if (mesh) job(skinned(mesh), mk, false, role, src, extra);
  }

  function buildBody(file, mk, src, list) {
    const body = findMesh(file, "body");
    if (!body) return;
    measureLegs(src, body);
    const ranges = list.map(s => src.body.ranges[s]).filter(Boolean);
    const m = skinned(body, body.geometry, ranges);
    recolorJobs.push({ mesh: m, masks: mk, whole: false, role: "body", src, slots: list });
    for (const t of mk) if (t) textures.add(t);
  }

  plan.forEach((spec, i) => {
    // One part failing to build must not stop the rest.
    try {
      spec.build(loaded[i][0], loaded[i][1]);
    } catch (err) {
      console.warn(`[person] ${spec.url} could not be built.`, err);
    }
  });

  // Bare ankles where the bottom ends above shoes from someone else (both measured now).
  const legsId = look.outfit || look.bottom;
  const legs = legsId && legsId !== look.shoes ? LEGS.get(legsId) : undefined;
  const feet = legs ? LEGS.get(look.shoes) : undefined;
  const [donorId, donorSlot] = ANKLE_DONOR[frame];
  const donor = sourceById(donorId);
  if (legs && feet && donor && legs.low > feet.shoeTop - ANKLE_TOLERANCE) {
    const lo = Math.round((feet.shoeTop - 1.5) * 10) / 10, hi = Math.round((legs.low + 1.5) * 10) / 10;
    try {
      const donorUrl = glb(donorId, "body");
      hold(donorUrl);
      used.push(donorUrl);
      const file = await loadFile(donorUrl);
      const body = findMesh(file, "body");
      const geo = body && donor.body.ranges[donorSlot] ? ankleGeometry(body, donor.body.ranges[donorSlot], lo, hi) : null;
      if (geo) {
        geometries.push(geo);
        // All of it is skin (the donor's feet are masked as shoes, so masks would leave them pale).
        recolorJobs.push({ mesh: skinned(body, geo), masks: [], whole: true, role: "ankle", src: donor, slots: [donorSlot] });
      }
    } catch (err) {
      console.warn("[person] The ankles could not be filled in.", err);
    }
  }

  /* -------- colours (GDAI's restyle) */

  const faceSkin = face.head.skin ?? [0.3, 0.17, 0.1];
  const skinTarget = look.colors.skin ? linear(look.colors.skin) : faceSkin;
  const hairSrc = look.hair && look.hair !== "none" && look.hair !== "bald" ? sourceById(look.hair) : null;
  const otherHairColour = hairSrc && hairSrc.id !== face.id ? (hairSrc.head.cards ?? hairSrc.head.hair) : null;
  const hairTarget = look.colors.hair ? linear(look.colors.hair) : otherHairColour;
  const beardTarget = look.colors.beard ? linear(look.colors.beard) : (hairTarget ?? face.head.hair ?? face.head.cards ?? [0.02, 0.012, 0.008]);
  const col = k => (look.colors[k] ? linear(look.colors[k]) : null);
  const fab = (target, source) => (target && source ? { target, amount: 1, source, mode: FABRIC } : null);

  for (const j of recolorJobs) {
    const ch = new Array(N).fill(null);
    const src = j.src;
    const mats = [].concat(j.mesh.material);
    if (j.role === "fringe") {
      ch[0] = fab(col("cover"), src.head.cards ?? src.head.hair);
    } else if (j.role === "face") {
      const h = src.head;
      if (look.colors.skin || src.id !== face.id) ch[0] = { target: skinTarget, amount: 1, source: h.skin, mode: SKIN };
      if (h.covered) ch[1] = fab(col("cover"), h.hair);
      // Shaved: the scalp painted as skin, with only a trace of the hair's texture.
      else if (look.hair === "bald") ch[1] = { target: skinTarget, amount: 0.95, source: h.hair, mode: PAINT };
      else if (hairTarget) ch[1] = fab(hairTarget, h.hair);
      if (hairTarget) ch[2] = { target: hairTarget, amount: 0.85, source: h.brow, mode: FABRIC };
      const mk = look.makeup;
      if (mk.lips > 0) ch[3] = { target: linear(look.colors.lips ?? LIP_DEFAULT), amount: mk.lips, source: h.lips, mode: PAINT };
      if (mk.eyeshadow > 0) ch[4] = { target: linear(look.colors.eyeshadow ?? EYESHADOW_DEFAULT), amount: 0.85 * mk.eyeshadow, source: h.skin, mode: PAINT };
      if (mk.blush > 0) ch[5] = { target: linear(BLUSH_COLOR), amount: 0.45 * mk.blush, source: h.skin, mode: PAINT };
      const beard = look.beard;
      if (beard && beard !== "none") {
        const stubble = beard === "stubble";
        // a full beard a little softer than GDAI's, so its edge doesn't look cut out; with a photo face the photo's own
        // beard is on the front, and the painted one, fuller, carries it on under the jaw where the photo can't see
        const amt = stubble ? 0.4 : j.photo ? 0.88 : 0.72;
        ch[6] = { target: beardTarget, amount: amt, source: h.skin, mode: PAINT };
        if (beard !== "moustache") ch[7] = { target: beardTarget, amount: amt, source: h.skin, mode: PAINT, lo: beard === "goatee" ? 0.68 : 0.1, hi: beard === "goatee" ? 0.8 : 0.35 };
      }
      if (look.colors.eyes) ch[8] = fab(col("eyes"), h.iris);
    } else if (j.role === "hair") {
      if (look.colors.hair) ch[0] = fab(col("hair"), src.head.cards ?? src.head.hair);
    } else if (j.role === "body") {
      const means = src.body.means;
      const skinMean = j.slots.map(s => means[s]?.skin).find(Boolean) ?? null;
      if (skinMean && (look.colors.skin || src.id !== face.id)) ch[0] = { target: skinTarget, amount: 1, source: skinMean, mode: SKIN };
      for (const slot of j.slots) {
        const m = means[slot]?.colors ?? [];
        if (slot === "top" || slot === "outfit") {
          ch[1] = fab(col("top1"), m[0]);
          ch[2] = fab(col("top2"), m[1]);
          ch[3] = fab(col("top3"), m[2]);
        } else if (slot === "bottom") {
          ch[4] = fab(col("bottom1"), m[0]);
          ch[5] = fab(col("bottom2"), m[1]);
        } else if (slot === "shoes") ch[6] = fab(col("shoes"), m[0]);
      }
    } else if (j.role === "ankle") {
      // Filled-in ankles: always this person's skin.
      const skinMean = src.body.means[j.slots[0]]?.skin;
      if (skinMean) ch[0] = { target: skinTarget, amount: 1, source: skinMean, mode: SKIN };
    } else if (j.role === "cover") {
      const m = src.body.means.cover?.colors ?? [];
      ch[1] = fab(col("cover"), m[0]);
      ch[2] = fab(col("cover"), m[1]);
    } else if (j.role === "acc") {
      const name = { toolbelt: "tools", stethoscope: "stethoscope", hardhat: "helmet" }[j.extra] ?? "ghutra";
      const acc = src.accessories.find(a => a.name === name);
      if (acc && (j.extra === "ghutra" || j.extra === "shemagh" || j.extra === "hardhat")) {
        ch[1] = fab(col("hat"), acc.c1);
        ch[2] = fab(col("hat2"), acc.c2);
      }
    }
    for (const mat of mats) recolor(mat, j.masks, j.whole, ch, !!j.photo);
  }

  /* -------- glasses, made to fit this face and carried by the head joint */

  // where the eyes are: the catalog's, moved as the photo face moved them (eyeShift, per side of the face)
  const eyesNow = face.head.landmarks.eyes.map(e => {
    const d = photo?.spec.eyeShift?.[e[0] > 0 ? 0 : 1];
    return d ? [e[0] + d[0], e[1] + d[1], e[2] + d[2]] : e.slice();
  });
  const head = bones.Bip01_Head;
  const headRest = new THREE.Matrix4();
  if (head) {
    // Rest pose (nothing has animated yet), relative to the person's root.
    headRest.copy(head.matrixWorld);
    // Catalog coordinates to the rig's: x and z signs, from the left eye.
    const eyeBone = bones.Bip01_LEye;
    const eye = eyeBone ? eyeBone.getWorldPosition(new THREE.Vector3()) : new THREE.Vector3(1, 0, 1);
    const ref = SOURCES.find(s => s.gender === frame).head.landmarks.eyes[0];
    const sx = Math.sign(eye.x) === Math.sign(ref[0]) ? 1 : -1;
    const sz = Math.sign(eye.z) === Math.sign(ref[2]) ? 1 : -1;
    if (look.glasses && look.glasses !== "none") {
      const L = face.head.landmarks;
      const toRig = p => new THREE.Vector3(p[0] * sx, p[1], p[2] * sz);
      const F = { eyes: [toRig(eyesNow[0]), toRig(eyesNow[1])], center: toRig(L.center), halfWidth: L.halfWidth, toHead: headRest.clone().invert() };
      for (const m of buildGlasses(look.glasses, F, look.colors.glasses)) {
        head.add(m);
        meshes.push(m);
        materials.push(m.material);
        geometries.push(m.geometry);
      }
    }
  }

  if (renderer) for (const t of textures) renderer.initTexture(t);

  let disposed = false;
  return {
    root,
    bones,
    meshes,
    landmarks: { ...structuredClone(face.head.landmarks), eyes: eyesNow },
    photoFace: !!photo,
    textures: Array.from(textures),
    look,
    /** Free what belongs to this person (shared downloads stay for the next one). */
    dispose() {
      if (disposed) return;
      disposed = true;
      root.removeFromParent();
      for (const m of materials) m.dispose();
      for (const g of geometries) {
        for (const r of g.userData.ranged?.values() ?? []) r.dispose();   // a photo face's copy drawn in ranges (under a hijab)
        g.dispose();
      }
      for (const s of skeletons) s.dispose();
      used.forEach(letGo);
    },
  };
}

// The wardrobe catalog (shared/metaverse/wardrobe.catalog.json in GDAI City), trimmed to what
// this module uses: ranges, mean colours under the masks, head landmarks (metres, facing +z).
// One change for the home page: business_male_01's tie is top colour 3 (its mask in people/ was patched so a
// companion's own tie colour can be painted), with the tie's mean colour as the third top colour.
const SOURCES = [
  {"id":"business_female_01","gender":"female","head":{"skin":[0.3564,0.14413,0.05613],"hair":[0.022126,0.011866,0.0060474],"brow":[0.24642,0.10997,0.040705],"lips":[0.43388,0.10996,0.065963],"iris":[0.15567,0.065422,0.043704],"cards":[0.011193,0.0076796,0.0048255],"hasHair":true,"landmarks":{"eyes":[[0.0303,1.6127,0.0386],[-0.0303,1.6127,0.0386]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7328,"back":-0.2061,"front":0.0402,"halfWidth":0.1046,"center":[0,1.6127,0.0386]},"ranges":{"face":[0,3741],"inner":[3741,1326],"rest":[5067,4551]}},"body":{"kind":"split","ranges":{"top":[0,10959],"bottom":[10959,1983],"shoes":[12942,2496]},"means":{"top":{"skin":[0.36131,0.15593,0.05781],"colors":[[0.011,0.01036,0.01109],[0.47343,0.48755,0.67266]]},"bottom":{"skin":null,"colors":[[0.00753,0.00804,0.00895]]},"shoes":{"skin":null,"colors":[[0.02622,0.01223,0.00619]]}},"covers":[]},"accessories":[]},
  {"id":"business_female_02","gender":"female","head":{"skin":[0.53948,0.2462,0.14413],"hair":[0.15663,0.087494,0.046427],"brow":[0.20455,0.098579,0.055396],"lips":[0.38779,0.056953,0.048376],"iris":[0.16688,0.069485,0.045909],"cards":[0.20438,0.11923,0.061536],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0386],[-0.031,1.6126,0.0386]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.727,"back":-0.2014,"front":0.0432,"halfWidth":0.093,"center":[0,1.6126,0.0386]},"ranges":{"face":[0,3981],"inner":[3981,1326],"rest":[5307,4251]}},"body":{"kind":"split","ranges":{"top":[0,9597],"bottom":[9597,2274],"shoes":[11871,1449]},"means":{"top":{"skin":[0.57758,0.25415,0.15593],"colors":[[0.07178,0.01775,0.01413],[0.05231,0.04426,0.0327]]},"bottom":{"skin":null,"colors":[[0.01107,0.00787,0.00517],[0.05864,0.01464,0.01126]]},"shoes":{"skin":null,"colors":[[0.01004,0.00807,0.00515]]}},"covers":[]},"accessories":[]},
  {"id":"business_female_03","gender":"female","head":{"skin":[0.49102,0.21586,0.12477],"hair":[0.010618,0.007025,0.0054736],"brow":[0.24456,0.10487,0.06854],"lips":[0.37265,0.076199,0.059987],"iris":[0.15438,0.065846,0.043516],"cards":[0.0072583,0.0047724,0.0036853],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7384,"back":-0.1806,"front":0.0414,"halfWidth":0.1023,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3762],"inner":[3762,1326],"rest":[5088,3048]}},"body":{"kind":"split","ranges":{"top":[0,9978],"bottom":[9978,2814],"shoes":[12792,2754]},"means":{"top":{"skin":[0.64448,0.3467,0.24228],"colors":[[0.13642,0.08867,0.0665]]},"bottom":{"skin":[0.64448,0.3467,0.24228],"colors":[[0.07418,0.04611,0.03378],[0.3333,0.13914,0.08488]]},"shoes":{"skin":null,"colors":[[0.17807,0.10038,0.07256]]}},"covers":[]},"accessories":[]},
  {"id":"business_female_04","gender":"female","head":{"skin":[0.59062,0.28744,0.16827],"hair":[0.044469,0.021303,0.013332],"brow":[0.39108,0.16377,0.097089],"lips":[0.67561,0.23006,0.18104],"iris":[0.16486,0.070579,0.046522],"cards":[0.024726,0.015942,0.011523],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0386],[-0.031,1.6126,0.0386]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7298,"back":-0.2429,"front":0.0352,"halfWidth":0.0818,"center":[0,1.6126,0.0386]},"ranges":{"face":[0,3738],"inner":[3738,1326],"rest":[5064,5154]}},"body":{"kind":"split","ranges":{"top":[0,9372],"bottom":[9372,2292],"shoes":[11664,1272]},"means":{"top":{"skin":[0.64448,0.3467,0.2384],"colors":[[0.02021,0.02028,0.01694]]},"bottom":{"skin":null,"colors":[[0.01031,0.01033,0.00812],[0.17585,0.17403,0.17839]]},"shoes":{"skin":null,"colors":[[0.00999,0.00883,0.00689]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_01","gender":"female","head":{"skin":[0.56471,0.27889,0.16203],"hair":[0.31795,0.17466,0.078887],"brow":[0.3052,0.1329,0.076868],"lips":[0.49689,0.12779,0.11008],"iris":[0.16529,0.068945,0.045477],"cards":[0.33045,0.18202,0.083049],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7388,"back":-0.2742,"front":0.0374,"halfWidth":0.0896,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3720],"inner":[3720,1326],"rest":[5046,5256]}},"body":{"kind":"split","ranges":{"top":[0,10926],"bottom":[10926,1920],"shoes":[12846,1044]},"means":{"top":{"skin":[0.65837,0.36131,0.25016],"colors":[[0.5471,0.15312,0.19317],[0.14586,0.02679,0.03656],[0.28777,0.14457,0.08919]]},"bottom":{"skin":null,"colors":[[0.0506,0.08831,0.11451]]},"shoes":{"skin":null,"colors":[[0.02393,0.0209,0.01676]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_02","gender":"female","head":{"skin":[0.57758,0.26636,0.15896],"hair":[0.040288,0.01827,0.011449],"brow":[0.44438,0.18651,0.10108],"lips":[0.45359,0.12833,0.090294],"iris":[0.16568,0.068812,0.045565],"cards":[0.026483,0.012712,0.0069018],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7305,"back":-0.2413,"front":0.0381,"halfWidth":0.0839,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3678],"inner":[3678,1326],"rest":[5004,6396]}},"body":{"kind":"split","ranges":{"top":[0,9996],"bottom":[9996,2664],"shoes":[12660,1884]},"means":{"top":{"skin":[0.68669,0.3564,0.22323],"colors":[[0.46497,0.47349,0.41968]]},"bottom":{"skin":[0.68669,0.3564,0.22323],"colors":[[0.01959,0.03271,0.04139],[0.3034,0.11705,0.07098]]},"shoes":{"skin":null,"colors":[[0.00856,0.00793,0.00565]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_05","gender":"female","head":{"skin":[0.53328,0.23455,0.13014],"hair":[0.018955,0.010291,0.0073911],"brow":[0.37993,0.16738,0.093184],"lips":[0.52255,0.1673,0.12826],"iris":[0.16403,0.071338,0.047933],"cards":[0.012246,0.0072267,0.0052833],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,-0.0005],"forward":[0.0005,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7343,"back":-0.1931,"front":0.0379,"halfWidth":0.1002,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3876],"inner":[3876,1326],"rest":[5202,3000]}},"body":{"kind":"split","ranges":{"top":[0,9966],"bottom":[9966,1890],"shoes":[11856,2046]},"means":{"top":{"skin":[0.61721,0.28744,0.18447],"colors":[[0.73065,0.43026,0.38106],[0.23017,0.27638,0.32309],[0.21498,0.11073,0.09758]]},"bottom":{"skin":null,"colors":[[0.04478,0.08822,0.11611],[0.10156,0.06445,0.05532]]},"shoes":{"skin":null,"colors":[[0.00721,0.00677,0.00473]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_06","gender":"female","head":{"skin":[0.53948,0.2705,0.14126],"hair":[0.52498,0.49411,0.4733],"brow":null,"lips":[0.40489,0.11987,0.086995],"iris":[0.14776,0.062738,0.042109],"cards":[0.66297,0.65245,0.64236],"covered":true,"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0386],[-0.031,1.6126,0.0386]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7346,"back":-0.2222,"front":0.0864,"halfWidth":0.1028,"center":[0,1.6126,0.0386]},"ranges":{"face":[0,4053],"inner":[4053,1350],"rest":[5403,3645]}},"body":{"kind":"outfit","ranges":{"outfit":[0,9744],"shoes":[9744,1158]},"means":{"outfit":{"skin":[0.55834,0.28744,0.16513],"colors":[[0.14011,0.09939,0.0338]]},"shoes":{"skin":null,"colors":[[0.02001,0.0154,0.01195]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_07","gender":"female","head":{"skin":[0.58408,0.29177,0.17144],"hair":[0.047958,0.02047,0.010688],"brow":[0.28336,0.1214,0.062794],"lips":[0.48403,0.12673,0.10697],"iris":[0.16497,0.072056,0.048453],"cards":[0.039743,0.017791,0.0096499],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7221,"back":-0.257,"front":0.0374,"halfWidth":0.0836,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3726],"inner":[3726,1326],"rest":[5052,4758]}},"body":{"kind":"split","ranges":{"top":[0,9387],"bottom":[9387,2775],"shoes":[12162,1224]},"means":{"top":{"skin":[0.64448,0.34191,0.24228],"colors":[[0.02976,0.0143,0.00982]]},"bottom":{"skin":null,"colors":[[0.08182,0.09358,0.09954],[0.01956,0.01147,0.0092]]},"shoes":{"skin":null,"colors":[[0.01272,0.00768,0.00612]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_09","gender":"female","head":{"skin":[0.49102,0.21223,0.11444],"hair":[0.065649,0.033019,0.018498],"brow":null,"lips":[0.33243,0.057294,0.038326],"iris":[0.16481,0.071946,0.048374],"cards":[0.068251,0.034986,0.018399],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7325,"back":-0.2291,"front":0.0394,"halfWidth":0.0848,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3714],"inner":[3714,1326],"rest":[5040,4692]}},"body":{"kind":"split","ranges":{"top":[0,11019],"bottom":[11019,2673],"shoes":[13692,2088]},"means":{"top":{"skin":[0.62396,0.31855,0.19462],"colors":[[0.09543,0.07072,0.04881],[0.40864,0.37809,0.36254]]},"bottom":{"skin":null,"colors":[[0.00805,0.00799,0.00599],[0.24487,0.22632,0.21656]]},"shoes":{"skin":null,"colors":[[0.10319,0.05356,0.04006]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_10","gender":"female","head":{"skin":[0.7011,0.35153,0.16513],"hair":[0.2448,0.096726,0.038055],"brow":[0.30421,0.13528,0.077069],"lips":[0.54626,0.18409,0.12696],"iris":[0.15732,0.066305,0.044338],"covered":true,"hasHair":false,"landmarks":{"eyes":[[0.031,1.6126,0.0386],[-0.031,1.6126,0.0386]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.6753,"back":-0.0889,"front":0.0371,"halfWidth":0.0669,"center":[0,1.6126,0.0386]},"ranges":{"face":[0,3720],"inner":[3720,1326],"rest":[5046,714]}},"body":{"kind":"outfit","ranges":{"outfit":[0,7194],"shoes":[7194,2346]},"means":{"outfit":{"skin":[0.54572,0.26636,0.14126],"colors":[[0.00522,0.00522,0.00522]]},"shoes":{"skin":null,"colors":[[0.08172,0.04036,0.0207]]},"cover":{"skin":null,"colors":[[0.00948,0.00948,0.00948]]}},"covers":["khimar","hijab"]},"accessories":[]},
  {"id":"female_adult_11","gender":"female","head":{"skin":[0.55201,0.25016,0.11954],"hair":[0.043788,0.022764,0.0081661],"brow":[0.33296,0.14196,0.063644],"lips":[0.45922,0.16275,0.1062],"iris":[0.1659,0.069074,0.045783],"cards":[0.012903,0.0071451,0.0051612],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.736,"back":-0.2692,"front":0.0295,"halfWidth":0.0876,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3717],"inner":[3717,1326],"rest":[5043,5217]}},"body":{"kind":"outfit","ranges":{"outfit":[0,13380],"shoes":[13380,1380]},"means":{"outfit":{"skin":[0.57758,0.28744,0.16203],"colors":[[0.03144,0.0145,0.00894],[0.29701,0.11622,0.05439]]},"shoes":{"skin":null,"colors":[[0.02862,0.01473,0.01045]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_14","gender":"female","head":{"skin":[0.53948,0.2462,0.13014],"hair":[0.068548,0.035646,0.019732],"brow":[0.26683,0.10468,0.047869],"lips":[0.40455,0.10898,0.076236],"iris":[0.16496,0.072054,0.048455],"cards":[0.084258,0.043683,0.021259],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,-0.0003],"forward":[0.0003,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7392,"back":-0.2,"front":0.0409,"halfWidth":0.1004,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3843],"inner":[3843,1326],"rest":[5169,4191]}},"body":{"kind":"split","ranges":{"top":[0,10254],"bottom":[10254,2832],"shoes":[13086,1320]},"means":{"top":{"skin":[0.6105,0.30499,0.18447],"colors":[[0.23022,0.19316,0.14541]]},"bottom":{"skin":null,"colors":[[0.01332,0.01785,0.0192],[0.21718,0.18246,0.1369]]},"shoes":{"skin":null,"colors":[[0.01567,0.01367,0.01179]]}},"covers":[]},"accessories":[]},
  {"id":"female_adult_15","gender":"female","head":{"skin":[0.521,0.22697,0.12744],"hair":[0.12358,0.053345,0.026205],"brow":[0.27576,0.10151,0.053957],"lips":[0.4429,0.11533,0.093214],"iris":[0.16498,0.072082,0.048468],"cards":[0.10714,0.044218,0.017402],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0386],[-0.031,1.6126,0.0386]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7321,"back":-0.2597,"front":0.039,"halfWidth":0.1118,"center":[0,1.6126,0.0386]},"ranges":{"face":[0,3720],"inner":[3720,1362],"rest":[5082,7806]}},"body":{"kind":"split","ranges":{"top":[0,10212],"bottom":[10212,2370],"shoes":[12582,1380]},"means":{"top":{"skin":[0.62396,0.32314,0.21953],"colors":[[0.0599,0.06774,0.12878]]},"bottom":{"skin":[0.62396,0.32314,0.21953],"colors":[[0.00687,0.00595,0.00549],[0.21067,0.08277,0.05018]]},"shoes":{"skin":null,"colors":[[0.01559,0.01346,0.01253]]}},"covers":[]},"accessories":[]},
  {"id":"female_party_02","gender":"female","head":{"skin":[0.54572,0.2384,0.09306],"hair":[0.032929,0.014585,0.0062598],"brow":[0.25173,0.11101,0.056763],"lips":[0.51359,0.13504,0.075126],"iris":[0.14825,0.063363,0.042834],"cards":[0.020276,0.010034,0.0047818],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0385],[-0.031,1.6126,0.0385]],"right":[1,0,-0.0003],"forward":[0.0003,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7566,"back":-0.234,"front":0.0379,"halfWidth":0.1431,"center":[0,1.6126,0.0385]},"ranges":{"face":[0,3669],"inner":[3669,1362],"rest":[5031,4419]}},"body":{"kind":"split","ranges":{"top":[0,8976],"bottom":[8976,3270],"shoes":[12246,3006]},"means":{"top":{"skin":[0.61721,0.27468,0.13563],"colors":[[0.03292,0.01931,0.01948],[0.15386,0.12941,0.10869],[0.44795,0.16791,0.05789]]},"bottom":{"skin":[0.61721,0.27468,0.13563],"colors":[[0.02461,0.01889,0.01714],[0.34999,0.12394,0.04472]]},"shoes":{"skin":null,"colors":[[0.29481,0.11616,0.05553]]}},"covers":[]},"accessories":[]},
  {"id":"medical_female_02","gender":"female","head":{"skin":[0.59062,0.28744,0.16827],"hair":[0.045998,0.021958,0.013677],"brow":[0.39361,0.16635,0.098491],"lips":[0.63407,0.21131,0.16752],"iris":[0.16625,0.071157,0.046927],"cards":[0.024726,0.015942,0.011523],"hasHair":true,"landmarks":{"eyes":[[0.031,1.6126,0.0386],[-0.031,1.6126,0.0386]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7298,"back":-0.2429,"front":0.0352,"halfWidth":0.0813,"center":[0,1.6126,0.0386]},"ranges":{"face":[0,3738],"inner":[3738,1326],"rest":[5064,5061]}},"body":{"kind":"split","ranges":{"top":[0,10611],"bottom":[10611,1908],"shoes":[12519,1272]},"means":{"top":{"skin":[0.62396,0.31399,0.20864],"colors":[[0.57662,0.57756,0.58431],[0.27942,0.36237,0.54188]]},"bottom":{"skin":null,"colors":[[0.00738,0.00752,0.00817],[0.24177,0.2431,0.24914]]},"shoes":{"skin":null,"colors":[[0.01089,0.00963,0.00752]]}},"covers":[]},"accessories":[{"name":"stethoscope","c1":[0.020845,0.022674,0.024407],"c2":[0.343,0.34169,0.33378]}]},
  {"id":"construction_female_01","gender":"female","head":{"skin":[0.53948,0.25016,0.13287],"hair":[0.44618,0.26769,0.13112],"brow":[0.25294,0.10166,0.050317],"lips":[0.52423,0.11312,0.092918],"iris":[0.16574,0.072608,0.04886],"hasHair":false,"landmarks":{"eyes":[[0.031,1.6126,0.0383],[-0.031,1.6126,0.0384]],"right":[1,0,-0.001],"forward":[0.001,0,1],"nose":[0,1.5843,0.0684],"mouth":[0,1.5453,0.0636],"chin":[0,1.5033,0.0596],"browY":1.626,"crown":1.7418,"back":-0.1882,"front":0.0351,"halfWidth":0.0941,"center":[0,1.6126,0.0384]},"ranges":{"face":[0,3744],"inner":[3744,1326],"rest":[5070,4569]}},"body":{"kind":"split","ranges":{"top":[0,11076],"bottom":[11076,1485],"shoes":[12561,1266]},"means":{"top":{"skin":null,"colors":[[0.00455,0.04367,0.16263],[0.92318,0.67682,0.05609],[0.08407,0.07688,0.06855]]},"bottom":{"skin":null,"colors":[[0.00407,0.0411,0.15101]]},"shoes":{"skin":null,"colors":[[0.29291,0.17056,0.07288]]}},"covers":[]},"accessories":[{"name":"helmet","c1":[0.5901,0.61471,0.65091],"c2":[0.036828,0.038096,0.040022]}]},
  {"id":"business_male_01","gender":"male","head":{"skin":[0.53328,0.25818,0.16203],"hair":[0.026732,0.013451,0.0086143],"brow":[0.37013,0.17831,0.11727],"lips":[0.44608,0.1446,0.12404],"iris":[0.16566,0.068862,0.045626],"cards":[0.017769,0.0096021,0.0059031],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6861,0.1048],[-0.0332,1.6861,0.1048]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8055,"back":-0.2194,"front":0.0478,"halfWidth":0.103,"center":[0,1.6861,0.1048]},"ranges":{"face":[0,3792],"inner":[3792,1326],"rest":[5118,3666]}},"body":{"kind":"split","ranges":{"top":[0,9546],"bottom":[9546,1644],"shoes":[11190,1176]},"means":{"top":{"skin":[0.50888,0.25016,0.15896],"colors":[[0.00588,0.00614,0.0043],[0.46151,0.4428,0.40511],[0.16283,0.01641,0.01644]]},"bottom":{"skin":null,"colors":[[0.00229,0.00237,0.00149]]},"shoes":{"skin":null,"colors":[[0.01177,0.01147,0.00979]]}},"covers":[]},"accessories":[]},
  {"id":"business_male_02","gender":"male","head":{"skin":[0.61721,0.31399,0.18116],"hair":[0.026722,0.01482,0.0096754],"brow":[0.46248,0.25989,0.15298],"lips":[0.37655,0.12795,0.090876],"iris":[0.16598,0.069073,0.045777],"cards":[0.007417,0.0058786,0.0045364],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8119,"back":-0.1873,"front":0.0388,"halfWidth":0.0895,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3732],"inner":[3732,1326],"rest":[5058,3924]}},"body":{"kind":"split","ranges":{"top":[0,9768],"bottom":[9768,1764],"shoes":[11532,1176]},"means":{"top":{"skin":[0.521,0.25415,0.15293],"colors":[[0.02397,0.02504,0.03561],[0.37906,0.35771,0.32514]]},"bottom":{"skin":null,"colors":[[0.01654,0.01705,0.02295]]},"shoes":{"skin":null,"colors":[[0.01285,0.01283,0.01087]]}},"covers":[]},"accessories":[]},
  {"id":"business_male_03","gender":"male","head":{"skin":[0.60383,0.28744,0.17465],"hair":[0.038594,0.019489,0.013332],"brow":null,"lips":[0.35553,0.086366,0.073996],"iris":[0.16927,0.073312,0.048325],"cards":[0.017015,0.012139,0.0091157],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8107,"back":-0.19,"front":0.0421,"halfWidth":0.088,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3759],"inner":[3759,1326],"rest":[5085,3975]}},"body":{"kind":"split","ranges":{"top":[0,10005],"bottom":[10005,1857],"shoes":[11862,1380]},"means":{"top":{"skin":[0.56471,0.29614,0.21586],"colors":[[0.01677,0.0177,0.01496],[0.31176,0.33445,0.32669]]},"bottom":{"skin":null,"colors":[[0.01168,0.01212,0.00972]]},"shoes":{"skin":null,"colors":[[0.00691,0.0064,0.00488]]}},"covers":[]},"accessories":[]},
  {"id":"business_male_04","gender":"male","head":{"skin":[0.42327,0.18116,0.10946],"hair":[0.53745,0.27645,0.17675],"brow":null,"lips":[0.35626,0.085999,0.068014],"iris":[0.165,0.068453,0.045327],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8,"back":-0.1877,"front":0.0424,"halfWidth":0.0991,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3762],"inner":[3762,1326],"rest":[5088,4140]}},"body":{"kind":"split","ranges":{"top":[0,8793],"bottom":[8793,2769],"shoes":[11562,1188]},"means":{"top":{"skin":[0.50289,0.2384,0.16203],"colors":[[0.05841,0.05769,0.04624]]},"bottom":{"skin":null,"colors":[[0.01337,0.01191,0.00944]]},"shoes":{"skin":null,"colors":[[0.00675,0.00584,0.0054]]}},"covers":[]},"accessories":[]},
  {"id":"business_male_05","gender":"male","head":{"skin":[0.30499,0.12477,0.06125],"hair":[0.051649,0.024462,0.013223],"brow":[0.26698,0.11984,0.059432],"lips":[0.24817,0.072673,0.057286],"iris":[0.16631,0.069225,0.045869],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8009,"back":-0.1841,"front":0.0432,"halfWidth":0.0895,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3795],"inner":[3795,1326],"rest":[5121,3825]}},"body":{"kind":"split","ranges":{"top":[0,9336],"bottom":[9336,2010],"shoes":[11346,1200]},"means":{"top":{"skin":[0.40198,0.17144,0.0865],"colors":[[0.01628,0.0151,0.01287],[0.16861,0.07089,0.19952]]},"bottom":{"skin":null,"colors":[[0.00982,0.00923,0.00796]]},"shoes":{"skin":null,"colors":[[0.01242,0.01116,0.01102]]}},"covers":[]},"accessories":[]},
  {"id":"business_male_06","gender":"male","head":{"skin":[0.49693,0.20156,0.11193],"hair":[0.029572,0.015392,0.0093553],"brow":[0.18447,0.08022,0.048172],"lips":[0.42247,0.1017,0.078971],"iris":[0.16183,0.065568,0.044913],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8093,"back":-0.2073,"front":0.0467,"halfWidth":0.0959,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3690],"inner":[3690,1362],"rest":[5052,4038]}},"body":{"kind":"split","ranges":{"top":[0,8700],"bottom":[8700,1788],"shoes":[10488,1272]},"means":{"top":{"skin":[0.51492,0.22323,0.14413],"colors":[[0.70256,0.70256,0.70256],[0.21745,0.21745,0.21745]]},"bottom":{"skin":null,"colors":[[0.00688,0.00688,0.00688]]},"shoes":{"skin":null,"colors":[[0.00693,0.0064,0.00487]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_02","gender":"male","head":{"skin":[0.55834,0.29614,0.18116],"hair":[0.02653,0.014118,0.0087693],"brow":[0.30808,0.16089,0.10259],"lips":[0.48996,0.16104,0.10981],"iris":[0.16519,0.068648,0.045467],"cards":[0.017335,0.010213,0.0066374],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8104,"back":-0.2066,"front":0.0465,"halfWidth":0.0987,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3807],"inner":[3807,1326],"rest":[5133,4113]}},"body":{"kind":"split","ranges":{"top":[0,7656],"bottom":[7656,1722],"shoes":[9378,1200]},"means":{"top":{"skin":[0.63076,0.33245,0.2384],"colors":[[0.38666,0.29311,0.20973]]},"bottom":{"skin":null,"colors":[[0.01797,0.01467,0.0108]]},"shoes":{"skin":null,"colors":[[0.09454,0.0527,0.03193]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_03","gender":"male","head":{"skin":[0.45641,0.19462,0.11954],"hair":[0.24772,0.13972,0.099034],"brow":null,"lips":[0.35687,0.10576,0.09326],"iris":[0.16728,0.07185,0.047341],"cards":[0.24318,0.15106,0.10709],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8063,"back":-0.1943,"front":0.0436,"halfWidth":0.0938,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3762],"inner":[3762,1326],"rest":[5088,4272]}},"body":{"kind":"split","ranges":{"top":[0,9024],"bottom":[9024,1362],"shoes":[10386,1236]},"means":{"top":{"skin":[0.53948,0.2462,0.16513],"colors":[[0.07956,0.06738,0.05318],[0.07669,0.01463,0.01764],[0.01571,0.00853,0.00749]]},"bottom":{"skin":null,"colors":[[0.00872,0.00871,0.00839]]},"shoes":{"skin":null,"colors":[[0.04854,0.04705,0.04144]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_04","gender":"male","head":{"skin":[0.16513,0.06848,0.03689],"hair":[0.022857,0.012236,0.0079385],"brow":[0.08022,0.039546,0.024158],"lips":[0.22252,0.056537,0.047219],"iris":[0.13482,0.061211,0.042613],"cards":[0.016343,0.010074,0.0070129],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6863,0.1049],[-0.0332,1.6863,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8466,"back":-0.2121,"front":0.0471,"halfWidth":0.1203,"center":[0,1.6863,0.1049]},"ranges":{"face":[0,3807],"inner":[3807,1326],"rest":[5133,4575]}},"body":{"kind":"split","ranges":{"top":[0,10110],"bottom":[10110,2148],"shoes":[12258,2022]},"means":{"top":{"skin":[0.31855,0.13563,0.06848],"colors":[[0.01641,0.0177,0.01489],[0.19079,0.19676,0.16311]]},"bottom":{"skin":null,"colors":[[0.04336,0.03221,0.01909],[0.00145,0.0823,0.14126]]},"shoes":{"skin":null,"colors":[[0.2854,0.27685,0.26949]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_05","gender":"male","head":{"skin":[0.49102,0.23074,0.14996],"hair":[0.053935,0.030979,0.021033],"brow":null,"lips":null,"iris":[0.16508,0.072162,0.048535],"cards":[0.025364,0.015768,0.010767],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0.0001],"forward":[-0.0001,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.7953,"back":-0.1947,"front":0.042,"halfWidth":0.0957,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3750],"inner":[3750,1326],"rest":[5076,4170]}},"body":{"kind":"split","ranges":{"top":[0,9522],"bottom":[9522,1920],"shoes":[11442,1680]},"means":{"top":{"skin":[0.6376,0.29614,0.16827],"colors":[[0.02975,0.0334,0.01507],[0.54146,0.3562,0.18564],[0.18204,0.11438,0.05871]]},"bottom":{"skin":null,"colors":[[0.05304,0.03128,0.01948]]},"shoes":{"skin":null,"colors":[[0.1317,0.0783,0.03418]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_07","gender":"male","head":{"skin":[0.4452,0.19462,0.09759],"hair":[0.055425,0.022373,0.011598],"brow":[0.37312,0.16129,0.080382],"lips":null,"iris":[0.16664,0.069496,0.046085],"cards":[0.0098618,0.0045045,0.0023613],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8096,"back":-0.1884,"front":0.0438,"halfWidth":0.0928,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3786],"inner":[3786,1326],"rest":[5112,4128]}},"body":{"kind":"split","ranges":{"top":[0,9690],"bottom":[9690,1812],"shoes":[11502,1314]},"means":{"top":{"skin":[0.53948,0.21586,0.10702],"colors":[[0.04302,0.04288,0.03678],[0.12316,0.04688,0.02977]]},"bottom":{"skin":null,"colors":[[0.02206,0.04078,0.05161],[0.05363,0.0251,0.01716]]},"shoes":{"skin":null,"colors":[[0.0766,0.02722,0.01807]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_08","gender":"male","head":{"skin":[0.51492,0.2384,0.13287],"hair":[0.097839,0.045342,0.024963],"brow":[0.33461,0.15337,0.089087],"lips":[0.59674,0.18811,0.1525],"iris":[0.16576,0.072608,0.048861],"cards":[0.030554,0.015283,0.008809],"hasHair":true,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8097,"back":-0.1882,"front":0.0484,"halfWidth":0.0906,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3804],"inner":[3804,1326],"rest":[5130,3990]}},"body":{"kind":"split","ranges":{"top":[0,9006],"bottom":[9006,1680],"shoes":[10686,1380]},"means":{"top":{"skin":[0.51492,0.2462,0.15593],"colors":[[0.25379,0.35483,0.46849]]},"bottom":{"skin":null,"colors":[[0.01827,0.021,0.02707],[0.12864,0.19771,0.28343]]},"shoes":{"skin":null,"colors":[[0.0121,0.0121,0.00975]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_12","gender":"male","head":{"skin":[0.11193,0.04817,0.02519],"hair":[0.013496,0.007859,0.0050826],"brow":[0.060954,0.028133,0.015004],"lips":[0.1145,0.01986,0.021219],"iris":[0.1358,0.061554,0.042833],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6859,0.1048],[-0.0332,1.6859,0.1048]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8059,"back":-0.2035,"front":0.0386,"halfWidth":0.0869,"center":[0,1.6859,0.1048]},"ranges":{"face":[0,3792],"inner":[3792,1326],"rest":[5118,3966]}},"body":{"kind":"split","ranges":{"top":[0,8193],"bottom":[8193,1689],"shoes":[9882,1200]},"means":{"top":{"skin":[0.14996,0.05781,0.0356],"colors":[[0.04043,0.05144,0.06532],[0.45182,0.46629,0.46927]]},"bottom":{"skin":null,"colors":[[0.14362,0.17854,0.20224],[0.02127,0.02858,0.03542]]},"shoes":{"skin":null,"colors":[[0.4273,0.42759,0.4304]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_13","gender":"male","head":{"skin":[0.52712,0.23455,0.14126],"hair":[0.09358,0.033703,0.017845],"brow":null,"lips":null,"iris":[0.16465,0.071652,0.048065],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.805,"back":-0.1852,"front":0.0462,"halfWidth":0.0918,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3768],"inner":[3768,1326],"rest":[5094,3888]}},"body":{"kind":"split","ranges":{"top":[0,8010],"bottom":[8010,1758],"shoes":[9768,1380]},"means":{"top":{"skin":[0.49102,0.21586,0.14703],"colors":[[0.10441,0.10431,0.10419],[0.00698,0.00715,0.00887],[0.5494,0.54726,0.54339]]},"bottom":{"skin":null,"colors":[[0.03514,0.05149,0.05804]]},"shoes":{"skin":null,"colors":[[0.08381,0.03912,0.02034]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_14","gender":"male","head":{"skin":[0.55201,0.23455,0.13287],"hair":[0.1191,0.048342,0.026031],"brow":null,"lips":[0.38158,0.082817,0.062659],"iris":[0.16524,0.072363,0.048819],"hasHair":false,"landmarks":{"eyes":[[0.033,1.6856,0.1051],[-0.033,1.6856,0.1051]],"right":[1,0,-0.0001],"forward":[0.0001,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.7952,"back":-0.1857,"front":0.0456,"halfWidth":0.087,"center":[0,1.6856,0.1051]},"ranges":{"face":[0,3777],"inner":[3777,1398],"rest":[5175,3993]}},"body":{"kind":"split","ranges":{"top":[0,8034],"bottom":[8034,1842],"shoes":[9876,1482]},"means":{"top":{"skin":[0.55201,0.26636,0.18447],"colors":[[0.1504,0.15164,0.12859]]},"bottom":{"skin":null,"colors":[[0.29516,0.21782,0.12468],[0.07092,0.03855,0.019]]},"shoes":{"skin":null,"colors":[[0.04264,0.02171,0.01199]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_15","gender":"male","head":{"skin":[0.2462,0.11697,0.04374],"hair":[0.12216,0.088811,0.045619],"brow":[0.21762,0.10513,0.038943],"lips":[0.30825,0.080624,0.044472],"iris":[0.16233,0.06787,0.045614],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6862,0.1048],[-0.0332,1.6862,0.1048]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8177,"back":-0.1968,"front":0.0494,"halfWidth":0.0915,"center":[0,1.6862,0.1048]},"ranges":{"face":[0,3762],"inner":[3762,1326],"rest":[5088,4338]}},"body":{"kind":"outfit","ranges":{"outfit":[0,10440],"shoes":[10440,2010]},"means":{"outfit":{"skin":[0.35153,0.15293,0.07619],"colors":[[0.58087,0.53523,0.45476]]},"shoes":{"skin":null,"colors":[[0.07503,0.04235,0.0275]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_18","gender":"male","head":{"skin":[0.07036,0.02416,0.01298],"hair":[0.040131,0.014955,0.0089468],"brow":[0.050047,0.016909,0.00728],"lips":[0.13843,0.026241,0.027321],"iris":[0.1125,0.054628,0.039257],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.7696,"back":-0.1182,"front":0.0474,"halfWidth":0.0732,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3810],"inner":[3810,1344],"rest":[5154,1098]}},"body":{"kind":"split","ranges":{"top":[0,9288],"bottom":[9288,1614],"shoes":[10902,2148]},"means":{"top":{"skin":[0.13843,0.04817,0.03071],"colors":[[0.18002,0.15939,0.13206]]},"bottom":{"skin":null,"colors":[[0.0118,0.01159,0.01139],[0.09243,0.08159,0.0655]]},"shoes":{"skin":null,"colors":[[0.03363,0.03437,0.02472]]}},"covers":[]},"accessories":[]},
  {"id":"male_adult_19","gender":"male","head":{"skin":[0.11444,0.04667,0.02519],"hair":[0.24377,0.092638,0.042944],"brow":[0.17577,0.085907,0.043222],"lips":null,"iris":[0.15961,0.06623,0.044221],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.7532,"back":-0.0989,"front":0.046,"halfWidth":0.0742,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3843],"inner":[3843,1326],"rest":[5169,723]}},"body":{"kind":"outfit","ranges":{"outfit":[0,8313],"shoes":[8313,2142]},"means":{"outfit":{"skin":[0.3467,0.14413,0.07227],"colors":[[0.55364,0.54367,0.52586]]},"shoes":{"skin":null,"colors":[[0.05833,0.03544,0.02441]]}},"covers":[]},"accessories":[{"name":"ghutra","c1":[0.50957,0.18108,0.15359],"c2":[0.69603,0.50459,0.47676]}]},
  {"id":"male_adult_21","gender":"male","head":{"skin":[0.28744,0.13014,0.05448],"hair":[0.283,0.11946,0.046033],"brow":null,"lips":[0.30803,0.092302,0.062353],"iris":[0.165,0.068398,0.045266],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6861,0.1049],[-0.0332,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.7539,"back":-0.1317,"front":0.0438,"halfWidth":0.0734,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3690],"inner":[3690,1326],"rest":[5016,936]}},"body":{"kind":"outfit","ranges":{"outfit":[0,8601],"shoes":[8601,1674]},"means":{"outfit":{"skin":[0.39157,0.16827,0.08228],"colors":[[0.57836,0.56706,0.5469]]},"shoes":{"skin":null,"colors":[[0.02143,0.02044,0.01982]]}},"covers":[]},"accessories":[{"name":"ghutra","c1":[0.54027,0.18431,0.15299],"c2":[0.72799,0.54786,0.51256]}]},
  {"id":"medical_male_03","gender":"male","head":{"skin":[0.53328,0.22697,0.12744],"hair":[0.13404,0.055451,0.029799],"brow":[0.37253,0.17306,0.10462],"lips":null,"iris":[0.16468,0.071953,0.048433],"hasHair":false,"landmarks":{"eyes":[[0.0331,1.6861,0.1049],[-0.0331,1.6861,0.1049]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.7954,"back":-0.1854,"front":0.0446,"halfWidth":0.0902,"center":[0,1.6861,0.1049]},"ranges":{"face":[0,3762],"inner":[3762,1398],"rest":[5160,3774]}},"body":{"kind":"split","ranges":{"top":[0,10464],"bottom":[10464,1584],"shoes":[12048,1176]},"means":{"top":{"skin":[0.48515,0.25415,0.16513],"colors":[[0.55684,0.55458,0.52186],[0.26642,0.37561,0.48044],[0.15147,0.16105,0.17427]]},"bottom":{"skin":null,"colors":[[0.01669,0.01699,0.01429],[0.27914,0.28682,0.28076]]},"shoes":{"skin":null,"colors":[[0.012,0.01171,0.01001]]}},"covers":[]},"accessories":[{"name":"stethoscope","c1":[0.020845,0.022674,0.024407],"c2":[0.343,0.34169,0.33378]}]},
  {"id":"construction_male_03","gender":"male","head":{"skin":[0.10224,0.04374,0.02315],"hair":[0.013804,0.0065488,0.003753],"brow":[0.053702,0.024257,0.012483],"lips":[0.10946,0.0185,0.021219],"iris":[0.13579,0.061554,0.042834],"hasHair":false,"landmarks":{"eyes":[[0.0332,1.6859,0.1048],[-0.0332,1.6859,0.1048]],"right":[1,0,0],"forward":[0,0,1],"nose":[0,1.6547,0.1418],"mouth":[0,1.613,0.1328],"chin":[0,1.571,0.1288],"browY":1.6994,"crown":1.8059,"back":-0.2035,"front":0.0386,"halfWidth":0.0869,"center":[0,1.6859,0.1048]},"ranges":{"face":[0,3756],"inner":[3756,1362],"rest":[5118,4020]}},"body":{"kind":"outfit","ranges":{"outfit":[0,10392],"shoes":[10392,1266]},"means":{"outfit":{"skin":[0.20156,0.07619,0.04374],"colors":[[0.00557,0.05088,0.18493],[0.00299,0.01861,0.06012],[0.16474,0.1644,0.16454]]},"shoes":{"skin":null,"colors":[[0.28597,0.16964,0.07382]]}},"covers":[]},"accessories":[{"name":"helmet","c1":[0.58827,0.61279,0.64888],"c2":[0.03611,0.037348,0.039231]},{"name":"tools","c1":[0.065315,0.063491,0.064816],"c2":[0.34312,0.17385,0.066195]}]},
];
