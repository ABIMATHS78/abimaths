{
const $ = (s) => document.querySelector(s);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const eo = (x) => 1 - Math.pow(1 - clamp(x), 3);
const back = (x) => { x = clamp(x); const c = 1.7; return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2); };
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const T = 48, WH = 13 * T, GY = 11 * T;   // a tile, the world's height, and the ground's top
const QS = new URLSearchParams(location.search), IN_APP = QS.get("app") === "1";

// ---------- the learner, their companion and their courses, from the site (app/game.py)
const API = "/api/game";
let STATE = null, WI = 0, WORLD = null, LVM = 1, EARNED = {};
let FLASH = [], QUIZ = [], BOSSQ = [], MYTHS = [], MODS = [], NODES = [], ISLES = [];
const FACE = new Image(), LOGO = new Image(); LOGO.src = "/static/icons/logo-256.webp";
const first = (c) => c.first || c.name.split(" ")[0];
const SAVED = (() => { try { return JSON.parse(localStorage.getItem("aiet-game") || "{}"); } catch { return {}; } })();
const remember = () => { try { localStorage.setItem("aiet-game", JSON.stringify({ look: G.look, world: WORLD && WORLD.slug })); } catch { /* private window */ } };
async function api(path, body) {
  const r = await fetch(API + path, body === undefined ? { credentials: "same-origin" }
    : { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  let data = null; try { data = await r.json(); } catch { /* not JSON */ }
  if (!r.ok) { const e = new Error((data && typeof data.detail === "string" && data.detail) || "Something went wrong. Try again in a minute."); e.status = r.status; throw e; }
  return data;
}
const link = (path) => `href="${path}" target="_top"`;   // a page of the site, opened in place of Game Mode
const modulePath = (j) => `/courses/${WORLD.slug}/module-${j + 1}/lesson-1`;

function setWorld(i) {
  WI = clamp(i, 0, STATE.worlds.length - 1); WORLD = STATE.worlds[WI];
  MODS = WORLD.modules.map((m) => ({ t: m.title, l: m.lessons, lab: m.lab, open: m.open, perk: m.perk, free: m.free, cleared: m.cleared, stars: m.stars }));
  const list = [{ k: "start", name: "START" }];
  MODS.forEach((_, j) => { list.push({ k: "mod", m: j, name: `MODULE ${j + 1}` }); if (j === 0) list.push({ k: "daily", name: "DAILY QUIZ" }); if (j === Math.min(1, MODS.length - 1)) list.push({ k: "shop", name: "PERK SHOP" }); });
  if (WORLD.project) list.push({ k: "project", name: "FINAL PROJECT" });
  list.push({ k: "cert", name: "CERTIFICATE" });
  NODES = list.map((x, j) => ({ ...x, u: .06 + .87 * j / (list.length - 1), v: j % 2 ? .46 : .72 }));
  G.mapAt = Math.min(G.mapAt, NODES.length - 1); remember();
}
async function load(keep) {
  STATE = await api("/state"); G.pts = STATE.points; G.days = STATE.streak; G.comp = STATE.companion;
  if (FACE.getAttribute("src") !== G.comp.avatar) FACE.src = G.comp.avatar;
  const want = keep && WORLD ? WORLD.slug : SAVED.world, i = STATE.worlds.findIndex((w) => w.slug === want);
  setWorld(i < 0 ? 0 : i);
}

// ---------- points: shown as you earn them, kept by the server (each thing in a level earns its points once)
let chain = Promise.resolve(), warned = false;
function post(body) {
  const slug = WORLD.slug, m = LVM, lv = LV;
  chain = chain.then(() => api(`/levels/${slug}/${m}/score`, body)).then((r) => {
    G.pts = r.points; lv.pts += r.awarded; lv.by[body.kind] = (lv.by[body.kind] || 0) + r.awarded; return r;
  }, (e) => { if (!warned) { warned = true; toast(e.status === 401 ? "Sign in again to keep your points" : "Your points couldn't be saved just now"); } return null; });
  return chain;
}
const fresh = (key, pts) => { const had = EARNED[key] || 0; if (pts <= had) return 0; EARNED[key] = pts; return pts - had; };
function sparkGot(i, s) { LV.sparks++; const f = fresh(`spark:${i}`, 10); if (f) { LV.sparkQ.push(i); pop(s.x, s.y - 10, "+10", "#ff7a45"); } if (LV.sparkQ.length >= 10) flushSparks(); }
function flushSparks() { if (LV.sparkQ && LV.sparkQ.length) post({ kind: "spark", many: LV.sparkQ.splice(0) }); }

