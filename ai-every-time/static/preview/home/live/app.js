// The interactive home page: the concept's companions and layout, driven by the visitor instead of a timeline.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/RoomEnvironment.js";
import { makeCompanion } from "./character.js";
import { loadCompanion3D, makePerson3D } from "./person3d.js";

/* ------------------------------------------------------------ helpers */
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const P = (t, a, b) => clamp((t - a) / (b - a));
const io = (x) => (x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const out = (x) => 1 - Math.pow(1 - x, 3);
const back = (x) => { const c1 = 1.6, c3 = c1 + 1; return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); };
const lerp = (a, b, x) => a + (b - a) * x;
const css = (el, o) => { for (const k in o) el.style[k] = o[k]; };
const follow = (cur, target, rate, dt) => cur + (target - cur) * (1 - Math.exp(-rate * dt));
const SITE = "https://www.aieverytime.org";
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ------------------------------------------------------------ the people and their courses */
// Every starter companion (companions.json, built from the site's companion and course files): name, role, city,
// country, time zone, expertise, signature phrase, drawn look, and five courses (the ones they teach first).
const DATA = await fetch("companions.json").then((r) => r.json());
const PEOPLE = DATA.people;
// A look being tried out (look.blender: Mojeed's face and high-top made in Blender, scripts/preview_home/blender/) is
// worn only when the address asks for it by the companion's first name, ?mojeed=blender; without that, the look as
// it is. Whoever is trying one out is brought up second in the strip of faces, so they're easy to find.
const TRYING = [];
{
  const q = new URLSearchParams(location.search);
  for (const [k, p] of Object.entries(PEOPLE)) {
    const b = p.look?.blender;
    if (!b) continue;
    delete p.look.blender;
    if (q.get(k.split("-")[0]) !== "blender") continue;
    p.look = { ...p.look, ...b, colors: { ...p.look.colors, ...b.colors }, photo: { ...p.look.photo, ...b.photo } };
    TRYING.push(k);
  }
}
// The first eight shown in the first version lead; the rest follow in the site's order.
const LEAD = ["amahle-ndlovu", "kwame-asante", "annika-lindqvist", "arjun-sharma", "hiroshi-yamada", "valentina-lopez", "chloe-tremblay", "aroha-ngata"];
const PICK = [...LEAD.filter((k) => PEOPLE[k]), ...Object.keys(PEOPLE).filter((k) => !LEAD.includes(k))];
for (const k of TRYING) { PICK.splice(PICK.indexOf(k), 1); PICK.splice(1, 0, k); }
const first = (k) => PEOPLE[k].name.split(" ")[0];
// What the companion says when a course is chosen: a line for some, else one for its track.
const LINES = { "ai-for-everyone": "AI for Everyone: the perfect place to start.", "ai-ethics-governance": "AI ethics? My favourite subject.", "explainable-ai-interpretation": "Explainable AI: let's open the black box.", "data-analysis-python-pandas": "pandas first, and data stops being scary.", "statistics-for-data-science": "Statistics: the quiet engine of AI.", "rag-and-agentic-systems": "Agents that look things up. Let's build one.", "ai-at-work-productivity": "Hours back every week? Yes please.", "ai-strategy-for-leaders": "Strategy first, then the tools.", "prompt-engineering": "Better prompts, better answers.", "ai-for-small-business": "Big ideas for small businesses.", "mlops-mlflow": "Track every experiment. Future you says thanks.", "model-serving-deployment": "Deployment, step by step. Good choice.", "ml-monitoring-drift": "Models drift. We'll catch it early.", "computer-vision-cnns": "Teaching machines to see. I love this one.", "deep-learning-pytorch": "PyTorch: build it, then understand it.", "time-series-forecasting": "Forecasting: like reading the seasons.", "securing-llm-applications": "Safe AI is good AI. Great pick.", "transformers-and-llms": "How language models really learn. My field!", "prompting-llm-application-design": "From prompt to real app. Let's go.", "fine-tuning-open-llms": "Make a model your own, with LoRA." };
const TRACK_LINE = { "Machine Learning": "Machine learning, one clear step at a time.", "Data Science": "Data first, then the insight. Good pick.", "Generative AI": "Generative AI: let's build something.", "AI Engineering": "From notebook to production. Great choice.", "Responsible AI": "AI that's fair and clear. I love this one.", "AI for Business": "Real business value. Let's go.", "Cybersecurity": "Safe AI is good AI. Great pick.", "Cloud & DevOps": "Ship it, then keep it running.", "Data Engineering": "Pipelines that don't break. Nice.", "Computer Science": "Strong foundations make everything easier.", "Software Development": "Let's write some great code.", "Networking": "How the internet really works. Fun!", "AI in Industry": "AI in the classroom. Close to my heart." };
// title, track, level, modules, lessons, and the line
const COURSES = Object.fromEntries(Object.entries(DATA.courses).map(([k, c]) => [k, [...c, LINES[k] || TRACK_LINE[c[1]] || "Good choice. Let's start."]]));
const TRACK_COLOUR = { "Machine Learning": "#5b4cdb", "Responsible AI": "#0f8a6a", "Data Science": "#1f5fd1", "Generative AI": "#a14db3", "AI for Business": "#c2620a", "AI Engineering": "#c0263f", "Cybersecurity": "#3a4a5c", "Cloud & DevOps": "#0b7285", "Data Engineering": "#2b6cb0", "Computer Science": "#6b46c1", "Software Development": "#2f855a", "Networking": "#1c7ed6", "AI in Industry": "#b7791f" };
const place = (p) => (p.city ? `${p.city}, ${p.country}` : p.country);
const town = (p) => p.city || p.country;

/* ------------------------------------------------------------ layout */
const L = {
  d: { W: 1280, H: 720, canvas: [0, 0, 1280, 720], cam: { fov: 24, pos: [0, 0.8, 19], at: [0, 0.75, 0] }, center: 640, you: [640, 290], focal: 620, SP: 262, cardY: 18, cardsTop: 488, face: 46, gap: 12, pickTop: 418, bigTop: 92, bubbleDX: 96, bubbleDY: -128, bubbleMaxRight: 936 },
  m: { W: 390, H: 1120, canvas: [0, 350, 390, 360], cam: { fov: 19.5, pos: [0, 1.97, 19], at: [0, 1.92, 0] }, center: 195, you: [195, 480], focal: 300, SP: 252, cardY: 4, cardsTop: 832, face: 38, gap: 6, pickTop: 778, bigTop: 390, bubbleDX: 40, bubbleDY: -118, bubbleMaxRight: 382 },
};
let mode = "d", LY = L.d, scale = 1;
const stage = $("#stage"), wrap = $("#wrap"), canvas = $("#gl");

/* ------------------------------------------------------------ three.js */
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
{ const pmrem = new THREE.PMREMGenerator(renderer), room = new RoomEnvironment(); scene.environment = pmrem.fromScene(room, 0.04).texture; pmrem.dispose(); room.dispose(); }
scene.environmentIntensity = 0.55;
scene.add(new THREE.HemisphereLight(0xffffff, 0xe4e2ee, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 2.0); key.position.set(-4, 6, 8); key.castShadow = true;
key.shadow.mapSize.set(1024, 1024); Object.assign(key.shadow.camera, { left: -4, right: 4, top: 5, bottom: -3 }); key.shadow.bias = -0.0005; key.shadow.normalBias = 0.02;
scene.add(key);
const rim = new THREE.DirectionalLight(0xdcd6ff, 1.3); rim.position.set(5, 3, -6); scene.add(rim);
const camera = new THREE.PerspectiveCamera(24, 16 / 9, 0.1, 100);
const chars = {};
// "Data scientist" becomes "data scientist" mid-sentence, but "NLP engineer" keeps its capitals.
const lowerRole = (r) => (/^[A-Z]{2,}/.test(r) ? r : r.charAt(0).toLowerCase() + r.slice(1));
// Each companion is a real 3D person (person3d.js: the GDAI City people, with the face, hair, colours and clothes
// matched to their picture) where they have a look, and the drawn companion where they don't. A person loads when
// first wanted (about 1 MB, shared files load once); until then their place is empty.
const BASE = "people";
// where the person stands in the scene, by layout: their size, and the height of their eyes
const FRAME = { d: { scale: 6.5, eyeY: 2.88 }, m: { scale: 6.8, eyeY: 3.45 } };
// Getting ready ahead (hovering a face, the neighbours of the one chosen): the files are fetched and parsed, two
// companions at a time, so a flurry of hovers can't crowd out the one that's chosen.
const warm = new Set(), warmQueue = [];
let warming = 0;
function pumpWarm() {
  while (warming < 2 && warmQueue.length) {
    const k = warmQueue.shift();
    if (chars[k]) continue;
    warming++;
    loadCompanion3D(PEOPLE[k].look, { base: BASE }).then((d) => d.person.dispose(), () => warm.delete(k)).finally(() => { warming--; pumpWarm(); });
  }
}
const preload = (k) => {
  if (!PEOPLE[k]?.look || chars[k] || warm.has(k)) return;
  warm.add(k); warmQueue.push(k);
  while (warmQueue.length > 3) warm.delete(warmQueue.shift());   // only the last few asked for wait their turn
  pumpWarm();
};
const drawn = (k) => { const c = makeCompanion(PEOPLE[k].spec); c.kind = "drawn"; c.readyAt = -9; return c; };
const getChar = (k) => {
  if (chars[k]) return chars[k];
  if (!PEOPLE[k].look) { chars[k] = drawn(k); chars[k].group.visible = false; scene.add(chars[k].group); return chars[k]; }
  const holder = { group: new THREE.Group(), head: new THREE.Object3D(), update() {}, kind: "person3d" };
  holder.head.position.set(0, FRAME[mode].eyeY, 0); holder.group.add(holder.head); holder.group.visible = false; scene.add(holder.group);
  const fallback = (err) => {
    if (err) console.error(err);
    if (holder.gone) return;
    const real = drawn(k); holder.kind = "drawn"; holder.failed = true; holder.readyAt = t;   // for now; tried again when chosen again
    holder.group.add(real.group); holder.head = real.head; holder.top = null; holder.update = real.update;
  };
  loadCompanion3D(PEOPLE[k].look, { base: BASE, renderer }).then((d) => {
    if (holder.gone) { d.person.dispose(); return; }   // let go of while it loaded
    let real = null;
    try { real = makePerson3D(d, FRAME[mode]); } catch (err) { d.person.dispose(); return fallback(err); }
    holder.group.add(real.group);
    holder.head = real.head; holder.top = real.top; holder.update = real.update; holder.place = real.place; holder.dispose = real.dispose;
    for (const tx of real.textures || []) renderer.initTexture(tx);   // sent to the graphics card now, not mid-turn
    holder.readyAt = t;
  }, fallback);
  return (chars[k] = holder);
};
// Only the companions seen most recently stay in memory; the rest are let go of, and load again if chosen again.
const KEEP = 4, seen = [];
function release(c) {
  c.gone = true; scene.remove(c.group);
  if (c.dispose) { c.dispose(); return; }   // a 3D person frees only what's theirs (the files are shared)
  c.group.traverse((o) => {
    if (o.isInstancedMesh) o.dispose();
    if (o.geometry) o.geometry.dispose();
    for (const m of [].concat(o.material || [])) { if (m.map) m.map.dispose(); m.dispose(); }
  });
}
function keepRecent(k) {
  const i = seen.indexOf(k); if (i >= 0) seen.splice(i, 1); seen.push(k);
  while (seen.length > KEEP) {
    const old = seen.shift();
    if (old === S.cur || (S.swap && S.swap.from === old)) { seen.push(old); if (seen.length <= KEEP + 1) break; continue; }
    if (chars[old]) { release(chars[old]); delete chars[old]; }
    warm.delete(old);
  }
}
preload(PICK[0]); seen.push(PICK[0]);

function layout() {
  const vw = document.documentElement.clientWidth, vh = innerHeight;
  mode = vw < 760 || (vw < 1000 && vh > vw * 1.15) ? "m" : "d";
  LY = L[mode];
  scale = mode === "m" ? vw / LY.W : clamp(Math.min(vw / LY.W, Math.max(vh, 600) / LY.H), 0.55, 1.4);
  stage.className = mode;
  css(stage, { transform: `scale(${scale})`, left: `${Math.max(0, (vw - LY.W * scale) / 2)}px` });
  wrap.style.height = `${LY.H * scale}px`;
  const [, , cw, ch] = LY.canvas, dpr = Math.min(2, devicePixelRatio || 1);
  renderer.setPixelRatio(dpr * scale);
  renderer.setSize(cw, ch, false);
  camera.fov = LY.cam.fov; camera.aspect = cw / ch; camera.position.set(...LY.cam.pos); camera.lookAt(...LY.cam.at); camera.updateProjectionMatrix();
  for (const k in chars) chars[k].place?.(FRAME[mode]);
}

/* ------------------------------------------------------------ page pieces */
const faces = PICK.map((k, i) => {
  const b = document.createElement("button"); b.className = "face"; b.type = "button"; b.dataset.k = k; b.title = PEOPLE[k].name; b.setAttribute("aria-label", `${PEOPLE[k].name}, ${PEOPLE[k].role}`);
  b.innerHTML = `<img src="faces/${k}.webp" alt="" width="46" height="46" decoding="async" ${i > 14 ? 'loading="lazy"' : ""}>`; b.addEventListener("click", () => swapTo(k));
  // their 3D person starts loading before the tap: at once on a touch or focus, after a moment's hover with a mouse
  let dwell = 0;
  b.addEventListener("pointerenter", () => { clearTimeout(dwell); dwell = setTimeout(() => preload(k), 160); });
  b.addEventListener("pointerleave", () => clearTimeout(dwell));
  for (const ev of ["focus", "touchstart"]) b.addEventListener(ev, () => preload(k), { passive: true });
  $("#strip").appendChild(b); return b;
});
// the strip of faces scrolls; the chosen one is ringed and brought to the middle
function showChosen(smooth = true) {
  faces.forEach((f) => f.classList.toggle("on", f.dataset.k === S.cur));
  const f = faces[PICK.indexOf(S.cur)], strip = $("#strip");
  strip.scrollTo({ left: f.offsetLeft + f.offsetWidth / 2 - strip.clientWidth / 2, behavior: smooth && !REDUCED ? "smooth" : "auto" });
}
$("#pPrev").addEventListener("click", () => $("#strip").scrollBy({ left: -$("#strip").clientWidth * .8, behavior: "smooth" }));
$("#pNext").addEventListener("click", () => $("#strip").scrollBy({ left: $("#strip").clientWidth * .8, behavior: "smooth" }));
const slots = [];
for (let k = -3; k <= 3; k++) {
  const c = document.createElement("div"); c.className = "card";
  c.innerHTML = `<div class="top"><span class="trk"></span><span class="lvl"></span></div><div class="t"></div><div class="m"><span class="mm"></span><a class="go" href="#">Start →</a></div>`;
  $("#cards").appendChild(c); slots.push({ k, el: c, key: "", idx: 0 });
}
const conf = [];
for (let i = 0; i < 30; i++) { const d = document.createElement("i"); d.style.background = ["#5b4cdb", "#00a87e", "#f5b301", "#c46bd6", "#ff7f96"][i % 5]; $("#confetti").appendChild(d); conf.push({ el: d, a: -Math.PI / 2 + Math.sin(i * 12.9898) * 1.15, v: 240 + (i * 37 % 140), r: i * 47 % 360 }); }

/* ------------------------------------------------------------ state */
let t = 0, last = performance.now();
const S = {
  cur: "amahle-ndlovu", swap: null,                     // swap: { from, to, at }
  bigAt: 0.5, bigName: "Amahle", bigOutAt: -9,
  infoAt: 2.0, infoOutAt: -9, shown: "amahle-ndlovu",
  pointer: null, pointerAt: -99, everPointer: false,
  eye: [640, 290], head: [640, 290],
  lookYouUntil: 4.2, focusUntil: -9, focusX: 640,
  bubble: null,                                  // { text, at, until }
  grinUntil: 4.2, nextBlink: 2.6, blinkAt: -9,
  pos: 0, vel: 0, tgt: 0, reacted: 0, drag: null,
  flip: null,                                    // { at, from, fromPos }
  confettiAt: -9, leaving: null, spin: 0, spinV: 0, spinDrag: null, noClickUntil: -9, idleNudged: false, lastAct: 0, hintStep: 0,
};
// arms: 0 = screen left, 1 = screen right; pose names as in the concept
const POSES = {
  rest: { sx: 0, sz: 0.2, ez: 0.12, wz: 0, hand: "open" },
  wave: { sx: -0.15, sz: 1.25, ez: 1.6, wz: 0.29, hand: "open" },
  thumb: { sx: -0.25, sz: 1.15, ez: 1.99, wz: 0, hand: "thumb" },
  point: { sx: -0.35, sz: 1.55, ez: 0.12, wz: 0.05, hand: "point" },
  cheer: { sx: -0.15, sz: 2.55, ez: 0.35, wz: 0, hand: "open" },
};
const arms = [0, 1].map(() => ({ name: "rest", at: -9, until: Infinity, from: { ...POSES.rest }, now: { ...POSES.rest } }));
function setArm(i, name, hold) {
  const a = arms[i];
  a.from = { ...a.now }; a.name = name; a.at = t; a.until = name === "rest" ? Infinity : t + hold;
}
function armPose(i) {
  const a = arms[i];
  if (t >= a.until) setArm(i, "rest");
  const cur = POSES[a.name], prev = a.from;
  const k = io(P(t, a.at, a.at + .4)), kb = back(P(t, a.at, a.at + .5));
  const mix = (n) => lerp(prev[n] || 0, cur[n] || 0, n === "sz" || n === "ez" ? kb : k);
  const p = { sx: mix("sx"), sy: 0, sz: mix("sz"), ex: 0, ez: mix("ez"), wz: mix("wz"), hand: k > .5 ? cur.hand : prev.hand };
  const fadeOut = a.until === Infinity ? 1 : 1 - P(t, a.until - .2, a.until);
  if (a.name === "wave") { const w = Math.sin((t - a.at) * 2 * Math.PI * 2.1) * P(t, a.at + .3, a.at + .5) * fadeOut; p.ez += .3 * w; p.wz += .15 * w; }
  if (a.name === "thumb") p.sz += .05 * Math.sin((t - a.at) * 8) * P(t, a.at + .5, a.at + .7);
  if (a.name === "cheer") p.sz += .08 * Math.sin((t - a.at) * 10);
  a.now = { ...p };
  return p;
}
function say(text, hold = 2.6) { S.bubble = { text, at: t, until: t + .1 + text.length * .028 + hold }; S.grinUntil = Math.max(S.grinUntil, t + Math.min(2.4, text.length * .028 + 1)); voice.say(text); }

/* ------------------------------------------------------------------- the voice
   What the companion says is read aloud too, in the browser's own speech, with a woman's or a man's voice to match
   the companion (companions.json: voice.gender) and their accent, rate and pitch where the device has a voice for it.
   Browsers only allow sound after the visitor has touched the page, so it starts at their first tap, click or key;
   the speaker button in the top bar turns it off and on, and the choice is remembered. */
const voice = (() => {
  const ok = "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;
  const KEY = "aiet-home-sound";
  let on = (() => { try { return localStorage.getItem(KEY) !== "off"; } catch { return true; } })();
  let unlocked = false, pending = "";
  const FEMALE = /female|woman|samantha|karen|moira|tessa|victoria|fiona|serena|allison|\bava\b|susan|zira|aria|jenny|hazel|libby|sonia|natasha|clara|emma|joanna|kimberly|salli|\bivy\b|kendra|nicole|veena|isha|heera|catherine|\bsara\b|martha|\bkate\b|amy|olivia|ellie|\bmia\b|leah|abeo|ezinne|imani|asilia|yaa|rosa|google us english$/i;
  const MALE = /\bmale\b|\bman\b|daniel|\balex\b|\bfred\b|oliver|rishi|aaron|arthur|gordon|\blee\b|\btom\b|thomas|david|\bmark\b|\bguy\b|ryan|george|james|william|brian|matthew|ravi|prabhat|eric|roger|steffan|christopher|andrew|brandon|liam|connor|luke|chilemba|elimu|kofi|google uk english male/i;
  const genderOf = (v) => (/female/i.test(v.name) ? "f" : /\bmale\b/i.test(v.name) ? "m" : FEMALE.test(v.name) ? "f" : MALE.test(v.name) ? "m" : "");
  const pick = (want) => {
    const all = speechSynthesis.getVoices().filter((v) => /^en/i.test(v.lang));
    let best = null, score = -1;
    for (const v of all) {
      const g = genderOf(v);
      const sc = (g === want.gender ? 10 : g ? -10 : 0) + (v.lang.replace("_", "-") === want.lang ? 3 : 0) + (/natural|neural|online|google|premium|enhanced/i.test(v.name) ? 1 : 0);
      if (sc > score) { score = sc; best = v; }
    }
    return { v: best, matched: best && genderOf(best) === want.gender };
  };
  const speak = (text) => {
    if (!ok || !on || !unlocked || !text) return;
    const want = PEOPLE[S.cur]?.voice || { lang: "en-GB", rate: 1, pitch: 1, gender: "f" };
    const { v, matched } = pick(want);
    const u = new SpeechSynthesisUtterance(text.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, ""));
    if (v) { u.voice = v; u.lang = v.lang; } else u.lang = want.lang;
    u.rate = clamp(want.rate || 1, .8, 1.2);
    // their own pitch; and where the device has no voice of the right kind, the pitch carries it
    u.pitch = clamp((want.pitch || 1) * (matched ? 1 : want.gender === "f" ? 1.3 : .72), 0, 2);
    u.onstart = () => { S.speaking = true; };
    u.onend = u.onerror = () => { S.speaking = false; };
    speechSynthesis.cancel();
    speechSynthesis.speak(u);
  };
  const button = $("#sound");
  const show = () => { button.setAttribute("aria-pressed", String(on)); button.title = on ? "Sound on: tap to mute" : "Sound off: tap to hear your companion"; button.classList.toggle("off", !on); };
  if (!ok) button.hidden = true; else show();
  button.addEventListener("click", (e) => {
    e.stopPropagation(); on = !on; unlocked = true; show();
    try { localStorage.setItem(KEY, on ? "on" : "off"); } catch {}
    if (!on) { speechSynthesis.cancel(); S.speaking = false; } else speak(S.bubble && t < S.bubble.until ? S.bubble.text : `Hi, I'm ${first(S.cur)}!`);
  });
  // the first touch of the page lets the voice start: say what's in the bubble now, if anything
  const unlock = (e) => {
    if (unlocked || e.target?.closest?.("#sound")) return;
    unlocked = true;
    if (S.bubble && t < S.bubble.until) speak(S.bubble.text);
  };
  for (const ev of ["pointerdown", "keydown"]) addEventListener(ev, unlock, { capture: true, passive: true });
  if (ok) speechSynthesis.getVoices(); // starts the list loading in browsers that fill it later
  return { say: speak, stop() { if (ok) speechSynthesis.cancel(); S.speaking = false; } };
})();
function act() { S.lastAct = t; }
function hint(step, text) { if (S.hintStep < step) { S.hintStep = step; $("#hintText").textContent = text; } }

/* ------------------------------------------------------------ what the visitor does */
function swapTo(k) {
  act();
  if (k === S.cur || (S.swap && t < S.swap.at + 1.4)) return;
  S.swap = { from: S.cur, to: k, at: t };
  S.flip = { at: t, from: S.cur, fromPos: Math.round(S.pos) };
  S.spinV = 0; S.spinDrag = null; S.swapSpin = S.spin;   // the one leaving turns away from where it was; the new one comes in facing you
  voice.stop();
  if (chars[k]?.failed && k !== S.cur) { release(chars[k]); delete chars[k]; }   // they didn't load before: try again
  S.cur = k; S.pos = S.tgt = 0; S.vel = 0; S.reacted = 0;
  showChosen(); keepRecent(k);
  { const i = PICK.indexOf(k); [PICK[i - 1], PICK[i + 1]].forEach((n) => n && preload(n)); }
  S.bigOutAt = t; S.bigAt = t + .45; S.bigName = first(k);
  S.infoOutAt = t; S.infoAt = t + .5;
  S.bubble = null;
  getChar(k);
  arms.forEach((_, i) => setArm(i, "rest"));
  S.after = [[t + 1.05, () => { setArm(0, "wave", 1.9); say(`Hi, I'm ${first(k)}! ${PEOPLE[k].hello}`, 2.4); S.lookYouUntil = t + 2.8; }]];
  hint(3, "Press Start on a course: your companion cheers you on");
}
function moveBy(n) { act(); S.tgt = Math.round(S.tgt) + n; }
function startCourse(slug) {
  act();
  if (S.leaving) return;
  S.leaving = { at: t, slug };
  setArm(0, "cheer", 2.0); setArm(1, "cheer", 2.0);
  say("Let's begin!", 1.4); S.lookYouUntil = t + 2; S.grinUntil = t + 2.2;
  if (!REDUCED) S.confettiAt = t;
  setTimeout(() => { location.href = `${SITE}/courses/${slug}`; }, 1700);
}
function poke() {
  act();
  if (S.leaving) return;
  const k = S.cur, lines = [`I'm ${first(k)}, ${lowerRole(PEOPLE[k].role)} in ${town(PEOPLE[k])}. Ask me anything!`, PEOPLE[k].hello, "Swipe the courses and I'll tell you what I think."];
  const n = (S.pokes = (S.pokes || 0) + 1);
  if (n % 2) setArm(0, "wave", 1.6); else setArm(1, "thumb", 1.5);
  say(lines[n % lines.length], 2.2); S.lookYouUntil = t + 2.4;
}

// pointer anywhere on the stage: the companion looks at it
const toStage = (e) => { const r = stage.getBoundingClientRect(); return [(e.clientX - r.left) / scale, (e.clientY - r.top) / scale]; };
addEventListener("pointermove", (e) => {
  if (e.pointerType === "touch" && !S.drag) return;
  const p = toStage(e); if (p[1] < 0 || p[1] > LY.H + 40) return;
  S.pointer = p; S.pointerAt = t;
  if (!S.everPointer && t > 3) { S.everPointer = true; setTimeout(() => hint(1, "Swipe the courses, or use the arrows"), 2500); }
});
canvas.addEventListener("click", (e) => {
  if (t < S.noClickUntil) return;   // the end of a drag, not a tap
  const [x, y] = toStage(e), h = headScreen();
  if (Math.abs(x - h[0]) < 170 && y > h[1] - 150 && y < h[1] + 260) poke();
});
// Drag the companion round, like a 3D model: they turn with your mouse or finger and come back to face you.
const onCompanion = (e) => { const [x, y] = toStage(e), h = headScreen(); return Math.abs(x - h[0]) < 170 && y > h[1] - 150 && y < h[1] + 260; };
canvas.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || !onCompanion(e)) return;
  const x = toStage(e)[0];
  S.spinDrag = { x0: x, spin0: S.spin, lastX: x, lastTs: e.timeStamp, v: 0, moved: 0, id: e.pointerId };
  canvas.setPointerCapture(e.pointerId); act();
});
canvas.addEventListener("pointermove", (e) => {
  const d = S.spinDrag; if (!d || e.pointerId !== d.id) return;
  const x = toStage(e)[0], dt = Math.max(4, e.timeStamp - d.lastTs) / 1000;
  d.v = d.v * .5 + .5 * ((x - d.lastX) * .009 / dt); d.lastX = x; d.lastTs = e.timeStamp; d.moved = Math.max(d.moved, Math.abs(x - d.x0));
  S.spin = d.spin0 + (x - d.x0) * .009;
});
const endSpin = (e) => {
  const d = S.spinDrag; if (!d || e.pointerId !== d.id) return;
  S.spinDrag = null;
  // a fling only from a release while still moving; a cancelled pointer (the page scrolled instead) just lets go
  S.spinV = e.type === "pointerup" && e.timeStamp - d.lastTs < 80 ? clamp(d.v, -9, 9) : 0;
  if (d.moved > 6) S.noClickUntil = t + .3;
};
canvas.addEventListener("pointerup", endSpin); canvas.addEventListener("pointercancel", endSpin);

// the course carousel: drag, swipe, wheel, arrows, keys, or click a side card
const cardsEl = $("#cards");
cardsEl.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  S.drag = { x0: toStage(e)[0], pos0: S.pos, lastX: toStage(e)[0], lastT: t, v: 0, moved: 0, target: e.target, id: e.pointerId };
  cardsEl.setPointerCapture(e.pointerId); cardsEl.classList.add("drag"); act();
});
cardsEl.addEventListener("pointermove", (e) => {
  const d = S.drag; if (!d || e.pointerId !== d.id) return;
  const x = toStage(e)[0], dt = Math.max(1e-3, t - d.lastT);
  d.v = lerp(d.v, -(x - d.lastX) / LY.SP / dt, .5); d.lastX = x; d.lastT = t;
  d.moved = Math.max(d.moved, Math.abs(x - d.x0));
  if (d.moved > 6) { S.pos = d.pos0 - (x - d.x0) / LY.SP; S.tgt = S.pos; }
});
const endDrag = (e) => {
  const d = S.drag; if (!d || e.pointerId !== d.id) return;
  S.drag = null; cardsEl.classList.remove("drag");
  if (d.moved > 6) { S.vel = clamp(d.v, -6, 6); S.tgt = Math.round(S.pos + clamp(S.vel * .16, -1.4, 1.4)); hint(2, "Pick another companion below"); return; }
  // a tap: Start on the middle card starts it; a side card comes to the middle
  const card = d.target.closest(".card"); if (!card) return;
  const s = slots.find((x) => x.el === card), x = LY.center + (s.k - (S.pos - Math.floor(S.pos))) * LY.SP;
  if (Math.abs(x - LY.center) < LY.SP / 2 && d.target.closest(".go")) startCourse(s.key);
  else S.tgt = s.idx;
};
cardsEl.addEventListener("pointerup", endDrag);
// a cancelled pointer (the browser took it over to scroll the page) is neither a tap nor a fling
cardsEl.addEventListener("pointercancel", (e) => { if (S.drag?.id === e.pointerId) { S.drag = null; cardsEl.classList.remove("drag"); } });
cardsEl.addEventListener("click", (e) => {
  const go = e.target.closest(".go"); if (!go) return;
  e.preventDefault();
  if (e.detail === 0) {   // from the keyboard or a screen reader, not a pointer
    const s = slots.find((x) => x.el.contains(go));
    if (s && s.k === 0) startCourse(s.key); else if (s) S.tgt = s.idx;
  }
});
cardsEl.addEventListener("wheel", (e) => {
  if (Math.abs(e.deltaX) < Math.abs(e.deltaY) || Math.abs(e.deltaX) < 4) return;
  e.preventDefault(); if (t - (S.wheelAt || 0) > .35) { S.wheelAt = t; moveBy(Math.sign(e.deltaX)); }
}, { passive: false });
$("#prev").addEventListener("click", () => moveBy(-1)); $("#next").addEventListener("click", () => moveBy(1));
addEventListener("keydown", (e) => {
  if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.target.closest?.("input, textarea, select, [contenteditable]")) return;
  if (e.key === "ArrowRight") moveBy(1); if (e.key === "ArrowLeft") moveBy(-1);
});

/* ------------------------------------------------------------ each frame */
let headPx = [640, 290];
function headScreen() { return headPx; }
function setBig() {
  const el = $("#bigname");
  if (el.dataset.n !== S.bigName && t >= S.bigAt) {
    el.dataset.n = S.bigName; el.innerHTML = [...S.bigName].map((c) => `<span>${c}</span>`).join("");
    el.style.fontSize = `${Math.min(mode === "m" ? 118 : 230, (LY.W * .96) / (S.bigName.length * .6))}px`;
  }
  [...el.children].forEach((s, i) => {
    if (t < S.bigAt) { const x = io(P(t, S.bigOutAt + i * .03, S.bigOutAt + .35 + i * .03)); css(s, { transform: `translateY(${-x * 50}px)`, opacity: 1 - x }); }
    else { const x = out(P(t, S.bigAt + i * .05, S.bigAt + .55 + i * .05)); css(s, { transform: `translateY(${(1 - x) * 60}px)`, opacity: x }); }
  });
}
function setInfo() {
  const showKey = t < S.infoAt ? S.shown : S.cur;
  if (showKey !== S.shown || !$("#iName").textContent) {
    const p = PEOPLE[showKey]; S.shown = showKey;
    $("#iName").textContent = p.name; $("#iRole").textContent = `${p.role} · ${place(p)}`; $("#iRoleM").textContent = `${p.role}, ${town(p)}`;
    $("#iTags").innerHTML = p.tags.map((x) => `<span class="chip">${x}</span>`).join("");
    $("#iChat").textContent = `Chat with ${first(showKey)} →`; $("#iChat").href = `${SITE}/companions/${showKey}`;
  }
  if (Math.floor(t * 2) !== S.clockTick || !$("#iTime").textContent) {
    S.clockTick = Math.floor(t * 2);
    const p = PEOPLE[S.shown], time = new Intl.DateTimeFormat("en-GB", { hour: "numeric", minute: "2-digit", hour12: true, timeZone: p.tz }).format(new Date()).toUpperCase();
    $("#iTime").innerHTML = `Online now · <b>${time}</b> in ${town(p)}`;
  }
  const k = t < S.infoAt ? 1 - io(P(t, S.infoOutAt, S.infoOutAt + .35)) : out(P(t, S.infoAt, S.infoAt + .5));
  css($("#info"), { opacity: k, transform: `translateX(${(1 - k) * 16}px)` });
}

function lookTarget() {
  const card = (i) => [LY.center + (i - S.pos) * LY.SP, LY.cardsTop + 75];
  if (S.leaving || t < S.lookYouUntil) return LY.you;
  const moving = S.drag || Math.abs(S.tgt - S.pos) > .04;
  if (moving) { const ahead = S.vel >= 0 ? Math.ceil(S.pos - 1e-3) : Math.floor(S.pos + 1e-3); return card(ahead); }
  if (t < S.focusUntil) return card(S.tgt);
  if (S.pointer && t - S.pointerAt < 4.5) return S.pointer;
  // idle: mostly at you, now and then a glance at the courses
  const g = (t * 0.23) % 1;
  return g > .82 && g < .9 ? card(S.tgt) : LY.you;
}

function frame(now) {
  const dt = Math.min(.05, (now - last) / 1000); last = now; t += dt;
  if (S.after) S.after = S.after.filter(([at, fn]) => (t >= at ? (fn(), false) : true));

  /* intro: words rise, the companion pops in and says hello */
  const enter = (sel, a) => { const x = out(P(t, a, a + .6)); css($(sel), { opacity: x, transform: `translateY(${(1 - x) * 14}px)` }); };
  if (t < 3.5 || !S.introDone) {
    css($("#nav"), { opacity: out(P(t, .1, .8)), transform: `translateY(${(1 - out(P(t, .1, .8))) * -14}px)` });
    css($(".eyebrow"), { opacity: out(P(t, .6, 1.1)) });
    $$("#left .w").forEach((w, i) => { const x = out(P(t, .7 + i * .07, 1.4 + i * .07)); css(w, { transform: `translateY(${(1 - x) * 105}%)`, opacity: x }); });
    enter(".lede", 1.5); enter("#btns", 1.8); enter("#pickLabel", 2.2);
    faces.slice(0, 14).forEach((f, i) => { const k = back(P(t, 2.0 + i * .05, 2.45 + i * .05)); css(f, { opacity: clamp(k), scale: `${Math.max(.001, k)}` }); });
    if (t > 3.5) { S.introDone = true; faces.slice(0, 14).forEach((f) => css(f, { scale: "", opacity: "" })); }
  }
  if (!S.helloed && t > 1.7) { S.helloed = true; setArm(0, "wave", 2.2); say(`Hi, I'm ${first(S.cur)}! What would you like to learn?`, 1.6); }

  /* the carousel spring */
  if (!S.drag) {
    const k = 120, c = 2 * Math.sqrt(k);
    S.vel += (k * (S.tgt - S.pos) - c * S.vel) * dt; S.pos += S.vel * dt;
    if (Math.abs(S.tgt - S.pos) < 1e-3 && Math.abs(S.vel) < 1e-2) { S.pos = S.tgt; S.vel = 0; }
  }
  // settled on a new course: look at it, thumbs up, say something about it
  if (!S.drag && S.pos === S.tgt && S.tgt !== S.reacted && !S.leaving && t > 3) {
    S.reacted = S.tgt; const slug = listOf(S.cur)[mod(S.tgt, 5)];
    S.focusUntil = t + 2.2; setArm(1, "thumb", 1.6); say(COURSES[slug][5], 2.0);
  }

  /* the companion: swap spin, look, blink, arms, mouth */
  for (const k in chars) chars[k].group.visible = false;
  let ch, fade = 1;
  const sw = S.swap;
  if (sw && t < sw.at + .5) {
    ch = getChar(sw.from); ch.group.visible = true;
    const x = REDUCED ? 1 : io(P(t, sw.at, sw.at + .5));
    if (ch.kind === "person3d") { ch.group.rotation.y = x * 1.5; ch.group.scale.setScalar(Math.max(.001, 1 - .08 * x)); ch.group.position.y = -x * .2; fade = 1 - x; }
    else { ch.group.rotation.y = x * Math.PI; ch.group.scale.setScalar(Math.max(.001, 1 - .9 * x)); ch.group.position.y = -x * 1.2; }
  } else {
    ch = getChar(S.cur); ch.group.visible = true;
    // a person comes in once they're there: if they're still loading, the turn and fade wait for them
    const startAt = Math.max(sw ? sw.at + .5 : .35, ch.readyAt ?? t), x = REDUCED ? 1 : P(t, startAt, startAt + .9);
    if (ch.kind === "person3d") {   // a person turns round to face you as they come in
      ch.group.rotation.y = (1 - io(x)) * -1.5; ch.group.scale.setScalar(lerp(.94, 1, out(x))); ch.group.position.y = (1 - out(x)) * -.3; fade = io(clamp(x * 1.6));
    } else {
      ch.group.rotation.y = (1 - io(x)) * (sw ? -Math.PI : .9);
      ch.group.scale.setScalar(Math.max(.001, sw ? back(x) : lerp(.75, 1, back(x))));
      ch.group.position.y = sw ? (1 - out(x)) * -.8 : (1 - back(x)) * -4;
    }
  }
  // turned by a drag: carrying on a little when let go, then turning back to face you (the shortest way round)
  if (!S.spinDrag) {
    S.spin += S.spinV * dt; S.spinV *= Math.exp(-4 * dt);
    if (Math.abs(S.spinV) < .6) { S.spin = Math.atan2(Math.sin(S.spin), Math.cos(S.spin)); S.spin = follow(S.spin, 0, 1.6, dt); }
  }
  if (sw && t < sw.at + .5) { if (ch.kind === "person3d") ch.group.rotation.y += S.swapSpin || 0; S.spin = 0; }
  else if (ch.kind === "person3d") ch.group.rotation.y += S.spin;
  if (fade !== S.canvasFade) { S.canvasFade = fade; canvas.style.opacity = fade; }   // the canvas holds only the companion
  const hv = new THREE.Vector3(); ch.head.getWorldPosition(hv); hv.project(camera);
  const [cx, cy, cw, chh] = LY.canvas;
  headPx = [cx + (hv.x + 1) / 2 * cw, cy + (1 - hv.y) / 2 * chh];
  const tg = lookTarget();
  S.eye = [follow(S.eye[0], tg[0], 14, dt), follow(S.eye[1], tg[1], 14, dt)];
  S.head = [follow(S.head[0], tg[0], 4.2, dt), follow(S.head[1], tg[1], 4.2, dt)];
  const F = LY.focal;
  const yawE = Math.atan((S.eye[0] - headPx[0]) / F), pitE = Math.atan((S.eye[1] - headPx[1]) / F);
  const yawH = clamp(Math.atan((S.head[0] - headPx[0]) / F), -.7, .7), pitH = clamp(Math.atan((S.head[1] - headPx[1]) / F), -.45, .5);
  if (t > S.nextBlink) { S.blinkAt = t; S.nextBlink = t + 2.2 + Math.random() * 3.2; }
  const blink = clamp(1 - Math.abs(t - S.blinkAt - .08) / .08);
  const b = S.bubble, typing = b && t < b.at + .1 + b.text.length * .028;
  if (S.speaking && b) b.until = Math.max(b.until, t + .5);
  const talk = typing || S.speaking ? .45 + .55 * Math.abs(Math.sin(t * 15)) : 0;
  const grin = t < S.grinUntil;
  ch.update({
    yaw: yawH, pitch: pitH, roll: Math.sin(t * 1.3) * .03 + (grin ? .04 * Math.sin(t * 5) : 0),
    eyeX: clamp(yawE / .5 * .55 + (yawE - yawH) * 2.2, -1, 1), eyeY: clamp(-pitE / .5 * .5 - (pitE - pitH) * 2, -1, 1),
    blink, mouth: grin ? "grin" : "smile", talk, brow: grin ? 1 : 0,
    arms: [armPose(0), armPose(1)], gestures: arms.map((a) => ({ name: a.name, at: a.at, until: a.until })), t, fade, breathe: t * 2.2,
    lean: S.leaving ? -.05 * Math.sin(Math.PI * P(t, S.leaving.at, S.leaving.at + 1)) : 0,
    ...S.pose,   // S.pose: a fixed pose, for checking how the companion looks
  });
  renderer.render(scene, camera);

  /* speech bubble beside the head */
  if (b && t < b.until) {
    const k = back(P(t, b.at, b.at + .35)) * (1 - io(P(t, b.until - .25, b.until)));
    $("#bText").textContent = b.text.slice(0, Math.ceil(b.text.length * P(t, b.at + .1, b.at + .1 + b.text.length * .028)));
    const bw = $("#bubble").offsetWidth;
    let top = Math.max(mode === "m" ? 352 : 70, headPx[1] + LY.bubbleDY);
    if (mode === "m" && ch.top) {   // on a phone, the bubble sits just above the hair, not over it
      const tv = new THREE.Vector3(); ch.top.getWorldPosition(tv); tv.project(camera);
      top = Math.max(352, LY.canvas[1] + (1 - tv.y) / 2 * LY.canvas[3] - $("#bubble").offsetHeight - 4);
    }
    const left = clamp(headPx[0] + LY.bubbleDX, 8, LY.bubbleMaxRight - bw);
    css($("#bubble"), { left: `${left}px`, top: `${top}px`, opacity: clamp(k * 1.2), transform: `scale(${Math.max(.01, k)})`, visibility: k > .01 ? "visible" : "hidden" });
  } else css($("#bubble"), { visibility: "hidden" });

  setBig(); setInfo();

  /* picker ring */
  css($("#pickerWrap"), { opacity: out(P(t, 1.9, 2.4)) });

  /* course cards */
  const base = Math.floor(S.pos), f = S.pos - base, fl = S.flip;
  slots.forEach((s) => {
    const x = LY.center + (s.k - f) * LY.SP, d = Math.abs(x - LY.center), w = clamp(1 - d / LY.SP);
    const delay = (s.k + 3) * .05, flip = fl ? P(t, fl.at + delay, fl.at + .55 + delay) : 1;
    const owner = fl && flip < .5 ? fl.from : S.cur;
    const idx = (owner === S.cur ? base : fl.fromPos) + s.k;
    const slug = listOf(owner)[mod(idx, 5)];
    s.idx = owner === S.cur ? idx : s.idx;
    if (s.key !== slug) {
      s.key = slug; const [title, track, level, m, l] = COURSES[slug];
      s.el.querySelector(".trk").textContent = track; s.el.querySelector(".trk").style.color = TRACK_COLOUR[track];
      s.el.querySelector(".lvl").textContent = level; s.el.querySelector(".t").textContent = title;
      s.el.querySelector(".mm").textContent = `${m} modules · ${l} lessons`;
      s.el.querySelector(".go").href = `${SITE}/courses/${slug}`; s.el.setAttribute("aria-label", title);
    }
    const inK = out(P(t, 2.3 + (s.k + 3) * .07, 2.9 + (s.k + 3) * .07));
    css(s.el, {
      transform: `translate(${x}px, ${(1 - inK) * 60 + (1 - w) * 8 + LY.cardY}px) scale(${.9 + .1 * w}) rotateY(${Math.sin(flip * Math.PI) * 90 * (flip < .5 ? 1 : -1)}deg)`,
      opacity: inK * (d > 600 ? 0 : 1 - clamp((d - LY.SP) / 400) * .6),
      borderColor: w > .5 ? `rgba(28,26,41,${(w - .5) * 1.4})` : "#e8e5f2",
      boxShadow: `0 ${10 + 14 * w}px ${30 + 20 * w}px rgba(28,26,41,${.06 + .06 * w})`,
      zIndex: Math.round(10 + w * 10),
    });
    s.el.querySelector(".go").style.opacity = w;
    s.el.querySelector(".go").tabIndex = w > .9 ? 0 : -1;
  });
  if (fl && t > fl.at + 1.2) S.flip = null;
  css($("#prev"), { opacity: out(P(t, 2.8, 3.3)) }); css($("#next"), { opacity: out(P(t, 2.8, 3.3)) });

  /* confetti */
  const ct = t - S.confettiAt;
  conf.forEach((c) => {
    if (ct < 0 || ct > 1.6) { c.el.style.opacity = 0; return; }
    const x = LY.center + Math.cos(c.a) * c.v * ct, y = LY.cardsTop + 60 + Math.sin(c.a) * c.v * ct + 260 * ct * ct;
    css(c.el, { opacity: 1 - P(ct, 1.1, 1.6), transform: `translate(${x}px,${y}px) rotate(${c.r + ct * 400}deg)` });
  });

  /* a nudge if nothing happens for a while */
  if (!S.idleNudged && t > 12 && t - S.lastAct > 9 && !(S.bubble && S.bubble.until > t)) {
    S.idleNudged = true; S.focusUntil = t + 2; setArm(1, "point", 1.6); say("Swipe the courses: I'll tell you what I think.", 2.2);
  }
  css($("#hint"), { opacity: t > 3 ? 1 : 0 });
}
const mod = (a, n) => ((a % n) + n) % n;
const listOf = (k) => PEOPLE[k].courses;

/* ------------------------------------------------------------ run, but only while it can be seen */
let visible = true;
new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(wrap);
function loop(now) { if (visible && !document.hidden) frame(now); else last = now; requestAnimationFrame(loop); }
addEventListener("resize", layout);
layout(); getChar(S.cur); showChosen(false);
Promise.all([document.fonts.ready]).then(() => { last = performance.now(); requestAnimationFrame(loop); });
/* ------------------------------------------------------------ create an account or sign in, as on the home page */
{
  let tab = "signup";
  const form = $("#authForm"), btn = $("#authBtn"), err = $("#authErr");
  const sameSite = /(^|\.)aieverytime\.org$|^(localhost|127\.0\.0\.1)$/.test(location.hostname);   // on the website the form works; in a copy elsewhere it can't
  const setTab = (t) => {
    tab = t;
    $$("[data-tab]").forEach((b) => b.classList.toggle("on", b.dataset.tab === t));
    $$("[data-only]").forEach((el) => {
      el.hidden = el.dataset.only !== t;
      // A hidden field is also switched off, so the browser doesn't hold the form back for it (the name is required
      // to create an account, and can't be filled in while signing in) and it isn't sent.
      el.querySelectorAll("input, select, textarea").forEach((c) => (c.disabled = el.hidden));
    });
    btn.textContent = t === "signup" ? "Create account" : "Sign in";
    const pw = $("#f_password");
    pw.autocomplete = t === "signup" ? "new-password" : "current-password";
    // At least 8 characters only for a new password: members from the old site can have shorter ones.
    if (t === "signup") pw.minLength = 8; else pw.removeAttribute("minlength");
    err.textContent = "";
  };
  setTab(tab);
  $$("[data-tab]").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  // The bar at the foot of a phone's screen: shown once the hero's own buttons are scrolled past, hidden at the form.
  { const bar = $("#mbar"); let pastHero = false, atForm = false;
    const show = () => bar.classList.toggle("show", pastHero && !atForm);
    new IntersectionObserver(([e]) => { pastHero = !e.isIntersecting && e.boundingClientRect.top < 0; show(); }).observe($("#btns"));
    new IntersectionObserver(([e]) => { atForm = e.isIntersecting; show(); }, { threshold: 0.15 }).observe($(".formcard")); }
  $$('a[href="#join"]').forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); setTab("signup"); $("#join").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth" }); setTimeout(() => $("#f_name").focus({ preventScroll: true }), REDUCED ? 0 : 600); }));
  // An invite code and where the visitor came from, kept the same way as the site's own sign-up page (static/app.js):
  // a friend's ?ref= code for 30 days, and the utm_source of the link that brought them.
  const REF_KEY = "aiet-ref", SOURCE_KEY = "aiet-source", q = new URLSearchParams(location.search);
  const inviteCode = () => {
    try {
      const fromLink = q.get("ref");
      if (/^[A-Za-z0-9]{6,12}$/.test(fromLink || "")) localStorage.setItem(REF_KEY, JSON.stringify({ code: fromLink, until: Date.now() + 30 * 86400000 }));
      const kept = JSON.parse(localStorage.getItem(REF_KEY) || "null");
      return kept && kept.until > Date.now() ? kept.code : null;
    } catch { return null; }
  };
  const cameFrom = () => { try { return sessionStorage.getItem(SOURCE_KEY) || ""; } catch { return ""; } };
  try { if (q.get("utm_source")) sessionStorage.setItem(SOURCE_KEY, q.get("utm_source")); } catch {}
  inviteCode();
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    err.textContent = "";
    if (!form.reportValidity()) return;
    if (!sameSite) { err.innerHTML = `This is a test copy, so it can't create accounts. <a href="${SITE}/${tab === "signup" ? "signup" : "signin"}" target="_blank" rel="noopener">Open the real page</a>.`; return; }
    const f = Object.fromEntries(new FormData(form));
    let zone = ""; try { zone = Intl.DateTimeFormat().resolvedOptions().timeZone || ""; } catch {}
    const body = tab === "signup"
      ? { ...f, marketing_emails: !!f.marketing_emails, ai_consent: !!f.ai_consent, timezone: zone, referral_code: inviteCode(), source: cameFrom() }
      : { email: f.email, password: f.password };
    btn.disabled = true;
    try {
      const res = await fetch(`/api/auth/${tab}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), credentials: "same-origin" });
      if (!res.ok) {
        let msg = `Something went wrong (${res.status}). Please try again.`;
        try { const d = await res.json(); if (typeof d.detail === "string") msg = d.detail; else if (Array.isArray(d.detail)) msg = d.detail.map((x) => x.msg).join("; "); } catch {}
        throw new Error(msg);
      }
      const me = await res.json();
      if (tab === "signup") try { localStorage.removeItem(REF_KEY); sessionStorage.removeItem(SOURCE_KEY); } catch {}
      if (tab === "signup") { say(`Welcome, ${(f.display_name || "").split(" ")[0] || "friend"}! Let's begin.`, 1.2); setArm(0, "cheer", 1.6); setArm(1, "cheer", 1.6); if (!REDUCED) S.confettiAt = t; }
      setTimeout(() => { location.href = me.onboarded ? "/feed" : "/get-started"; }, tab === "signup" ? 900 : 0);
    } catch (x) { err.textContent = x.message; btn.disabled = false; }
  });
}

// For checks: drive the page at a given time without the clock.
window.__preview = { S, setTime: (x) => { t = x; }, now: () => t, headPx: () => headPx, frame: (dt = 1 / 60) => { last = performance.now() - dt * 1000; frame(performance.now()); }, swapTo, moveBy, startCourse: (s) => startCourse(s), poke };
