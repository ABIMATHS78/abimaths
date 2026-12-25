// Builds living portraits off the page's main thread (portrait-build.js), so choosing a companion never stutters.
import { buildPortrait } from "./portrait-build.js";

const buffers = (out) => {
  const list = [out.atlas.data.buffer];
  for (const k of ["body", "mouth", "whites", "irises", "lids"]) {
    const p = out[k];
    for (const a of [p.position, p.uv, p.color, p.wHead, p.normal, p.index]) if (a) list.push(a.buffer);
    for (const [, m] of p.morphs) list.push(m.buffer);
  }
  return list;
};

onmessage = (e) => {
  const { id, data, bitmap } = e.data;
  try {
    const c = new OffscreenCanvas(bitmap.width, bitmap.height), g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(bitmap, 0, 0); bitmap.close();
    const out = buildPortrait(data, g.getImageData(0, 0, c.width, c.height).data);
    postMessage({ id, out }, buffers(out));
  } catch (err) {
    postMessage({ id, error: String(err && err.stack || err) });
  }
};
