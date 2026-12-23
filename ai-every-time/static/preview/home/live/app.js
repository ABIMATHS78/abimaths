// The interactive home page: the concept's companions and layout, driven by the visitor instead of a timeline.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/RoomEnvironment.js";
import { makeCompanion } from "./character.js";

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
const PEOPLE = {
  amahle: { slug: "amahle-ndlovu", name: "Amahle Ndlovu", role: "Data scientist", city: "Johannesburg, South Africa", tz: "Africa/Johannesburg", tags: ["AI Ethics & Safety", "Data Science"],
    spec: { skin: "#5C3A21", style: "braids", hair: "#0D0D0D", accessory: "earrings", accessoryColour: "#FFB612", colours: ["#007A4D", "#FFB612"], blush: 0.14 },
    hello: "Sawubona! We grow through each other.", courses: ["ai-for-everyone", "ai-ethics-governance", "explainable-ai-interpretation", "data-analysis-python-pandas", "statistics-for-data-science"] },
  kwame: { slug: "kwame-asante", name: "Kwame Asante", role: "Software engineer", city: "Kumasi, Ghana", tz: "Africa/Accra", tags: ["Machine Learning", "AI for Business"],
    spec: { skin: "#7A4B2A", style: "short", hair: "#111111", accessory: "glasses", accessoryColour: "#222222", colours: ["#006B3F", "#FCD116"], blush: 0.14 },
    hello: "Sankofa: learn from the past, then build forward.", courses: ["ai-for-everyone", "deep-learning-pytorch", "computer-vision-cnns", "time-series-forecasting", "ai-for-small-business"] },
  annika: { slug: "annika-lindqvist", name: "Annika Lindqvist", role: "AI ethics researcher", city: "Stockholm, Sweden", tz: "Europe/Stockholm", tags: ["AI Ethics & Safety", "AI Policy"],
    spec: { skin: "#FFDBAC", style: "long", hair: "#E6C27A", accessory: "none", colours: ["#006AA7", "#FECC00"] },
    hello: "Lagom: just the right amount. Shall we?", courses: ["ai-ethics-governance", "explainable-ai-interpretation", "ai-strategy-for-leaders", "ai-for-everyone", "securing-llm-applications"] },
  arjun: { slug: "arjun-sharma", name: "Arjun Sharma", role: "Product manager", city: "Gurugram, India", tz: "Asia/Kolkata", tags: ["AI Agents", "AI for Business"],
    spec: { skin: "#A0522D", style: "short", fringe: "quiff", hair: "#1B1B1B", accessory: "none", colours: ["#FF9933", "#000080"], blush: 0.16 },
    hello: "Chak de! Let's ship it.", courses: ["rag-and-agentic-systems", "ai-at-work-productivity", "ai-strategy-for-leaders", "prompt-engineering", "ai-for-small-business"] },
  hiroshi: { slug: "hiroshi-yamada", name: "Hiroshi Yamada", role: "Robotics engineer", city: "Nagoya, Japan", tz: "Asia/Tokyo", tags: ["Robotics", "MLOps & Deployment"],
    spec: { skin: "#F1C27D", style: "short", hair: "#111111", accessory: "glasses", accessoryColour: "#333333", colours: ["#BC002D", "#2D3436"] },
    hello: "Hello! When in a hurry, take the careful road.", courses: ["mlops-mlflow", "model-serving-deployment", "ml-monitoring-drift", "computer-vision-cnns", "ai-for-everyone"] },
  valentina: { slug: "valentina-lopez", name: "Valentina Lopez", role: "Data scientist", city: "Medellín, Colombia", tz: "America/Bogota", tags: ["AI for Business", "Data Science"],
    spec: { skin: "#D19A6A", style: "long", hair: "#1C0F0A", accessory: "earrings", accessoryColour: "#FCD116", colours: ["#FCD116", "#003893"] },
    hello: "¡Con toda! Let's go for it.", courses: ["ai-for-small-business", "data-analysis-python-pandas", "time-series-forecasting", "ai-strategy-for-leaders", "ai-at-work-productivity"] },
  chloe: { slug: "chloe-tremblay", name: "Chloe Tremblay", role: "Language model researcher", city: "Montréal, Canada", tz: "America/Toronto", tags: ["Large Language Models", "Machine Learning"],
    spec: { skin: "#FFDBAC", style: "long", hair: "#8B5A2B", accessory: "none", colours: ["#D52B1E", "#F2F2F2"] },
    hello: "On lâche pas! We don't give up.", courses: ["transformers-and-llms", "prompting-llm-application-design", "fine-tuning-open-llms", "deep-learning-pytorch", "prompt-engineering"] },
  aroha: { slug: "aroha-ngata", name: "Aroha Ngata", role: "Data scientist", city: "Rotorua, New Zealand", tz: "Pacific/Auckland", tags: ["AI Ethics & Safety", "Language Technology"],
    spec: { skin: "#A0522D", style: "long", hair: "#0D0D0D", accessory: "earrings", accessoryColour: "#CC142B", colours: ["#00247D", "#CC142B"] },
    hello: "Kia ora! Kia kaha: be strong, keep going.", courses: ["ai-ethics-governance", "securing-llm-applications", "explainable-ai-interpretation", "ai-for-everyone", "data-analysis-python-pandas"] },
};
const PICK = ["amahle", "kwame", "annika", "arjun", "hiroshi", "valentina", "chloe", "aroha"];
const first = (k) => PEOPLE[k].name.split(" ")[0];
// title, track, level, modules, lessons, and what the companion says when it's chosen
const COURSES = {
  "ai-for-everyone": ["AI for Everyone: Understanding AI Without Code", "Machine Learning", "Beginner", 4, 12, "AI for Everyone: the perfect place to start."],
  "ai-ethics-governance": ["AI Ethics in Practice: Fairness, Transparency and Accountability", "Responsible AI", "Intermediate", 4, 12, "AI ethics? My favourite subject."],
  "explainable-ai-interpretation": ["Explainable AI: Interpreting Models with SHAP and Beyond", "Responsible AI", "Intermediate", 5, 11, "Explainable AI: let's open the black box."],
  "data-analysis-python-pandas": ["Data Analysis with Python and pandas", "Data Science", "Beginner", 4, 12, "pandas first, and data stops being scary."],
  "statistics-for-data-science": ["Statistics for Data Science and AI", "Data Science", "Beginner", 4, 13, "Statistics: the quiet engine of AI."],
  "rag-and-agentic-systems": ["Building RAG and Agentic Systems", "Generative AI", "Advanced", 5, 20, "Agents that look things up. Let's build one."],
  "ai-at-work-productivity": ["Generative AI at Work: Save Hours Every Week", "AI for Business", "Beginner", 4, 12, "Hours back every week? Yes please."],
  "ai-strategy-for-leaders": ["AI Strategy for Business Leaders", "AI for Business", "Beginner", 4, 12, "Strategy first, then the tools."],
  "prompt-engineering": ["Prompt Engineering: From Basics to Advanced Techniques", "Generative AI", "Beginner", 4, 12, "Better prompts, better answers."],
  "ai-for-small-business": ["AI for Small Business and Entrepreneurs", "AI for Business", "Beginner", 4, 12, "Big ideas for small businesses."],
  "mlops-mlflow": ["MLOps Foundations: Experiments, Models and Reproducibility with MLflow", "AI Engineering", "Intermediate", 5, 17, "Track every experiment. Future you says thanks."],
  "model-serving-deployment": ["Deploying and Serving Machine Learning Models", "AI Engineering", "Advanced", 5, 15, "Deployment, step by step. Good choice."],
  "ml-monitoring-drift": ["Monitoring Models in Production: Drift, Data Quality and Alerts", "AI Engineering", "Advanced", 5, 15, "Models drift. We'll catch it early."],
  "computer-vision-cnns": ["Computer Vision with Convolutional Neural Networks", "Machine Learning", "Intermediate", 5, 17, "Teaching machines to see. I love this one."],
  "deep-learning-pytorch": ["Deep Learning with PyTorch", "Machine Learning", "Intermediate", 5, 15, "PyTorch: build it, then understand it."],
  "time-series-forecasting": ["Time Series Analysis and Forecasting", "Data Science", "Intermediate", 5, 14, "Forecasting: like reading the seasons."],
  "securing-llm-applications": ["Securing LLM Applications", "Cybersecurity", "Intermediate", 5, 18, "Safe AI is good AI. Great pick."],
  "transformers-and-llms": ["Transformers and Large Language Models", "Generative AI", "Advanced", 5, 20, "How language models really learn. My field!"],
  "prompting-llm-application-design": ["Prompting and LLM Application Design", "Generative AI", "Intermediate", 5, 20, "From prompt to real app. Let's go."],
  "fine-tuning-open-llms": ["Fine-Tuning Open Language Models with LoRA", "Generative AI", "Advanced", 5, 16, "Make a model your own, with LoRA."],
};
const TRACK_COLOUR = { "Machine Learning": "#5b4cdb", "Responsible AI": "#0f8a6a", "Data Science": "#1f5fd1", "Generative AI": "#a14db3", "AI for Business": "#c2620a", "AI Engineering": "#c0263f", "Cybersecurity": "#3a4a5c" };

/* ------------------------------------------------------------ layout */
const L = {
  d: { W: 1280, H: 720, canvas: [0, 0, 1280, 720], cam: { fov: 24, pos: [0, 0.57, 19], at: [0, 0.52, 0] }, center: 640, you: [640, 290], focal: 620, SP: 262, cardY: 18, cardsTop: 488, face: 46, gap: 12, pickTop: 418, bigTop: 92, bubbleDX: 96, bubbleDY: -128, bubbleMaxRight: 936 },
  m: { W: 390, H: 1000, canvas: [0, 350, 390, 360], cam: { fov: 19.5, pos: [0, 1.35, 19], at: [0, 1.3, 0] }, center: 195, you: [195, 480], focal: 300, SP: 252, cardY: 4, cardsTop: 832, face: 38, gap: 6, pickTop: 778, bigTop: 390, bubbleDX: 40, bubbleDY: -118, bubbleMaxRight: 382 },
};
let mode = "d", LY = L.d, scale = 1;
const stage = $("#stage"), wrap = $("#wrap"), canvas = $("#gl");

/* ------------------------------------------------------------ three.js */
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.55;
scene.add(new THREE.HemisphereLight(0xffffff, 0xe4e2ee, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 2.0); key.position.set(-4, 6, 8); key.castShadow = true;
key.shadow.mapSize.set(1024, 1024); Object.assign(key.shadow.camera, { left: -4, right: 4, top: 5, bottom: -3 }); key.shadow.bias = -0.0005; key.shadow.normalBias = 0.02;
scene.add(key);
const rim = new THREE.DirectionalLight(0xdcd6ff, 1.3); rim.position.set(5, 3, -6); scene.add(rim);
const camera = new THREE.PerspectiveCamera(24, 16 / 9, 0.1, 100);
const chars = {};
const getChar = (k) => { if (!chars[k]) { chars[k] = makeCompanion(PEOPLE[k].spec); chars[k].group.visible = false; scene.add(chars[k].group); } return chars[k]; };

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
  placeFaces();
}

/* ------------------------------------------------------------ page pieces */
const faces = PICK.map((k) => {
  const b = document.createElement("button"); b.className = "face"; b.type = "button"; b.setAttribute("aria-label", `${PEOPLE[k].name}, ${PEOPLE[k].role}`);
  b.innerHTML = `<img src="faces/${PEOPLE[k].slug}.webp" alt="" width="46" height="46" decoding="async">`; b.addEventListener("click", () => swapTo(k)); $("#picker").appendChild(b); return b;
});
const faceX = (k) => LY.center - (PICK.length * LY.face + (PICK.length - 1) * LY.gap) / 2 + PICK.indexOf(k) * (LY.face + LY.gap) + LY.face / 2;
function placeFaces() { faces.forEach((f, i) => { f.style.left = `${faceX(PICK[i]) - LY.face / 2}px`; }); }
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
  cur: "amahle", swap: null,                     // swap: { from, to, at }
  bigAt: 0.5, bigName: "Amahle", bigOutAt: -9,
  infoAt: 2.0, infoOutAt: -9, shown: "amahle",
  pointer: null, pointerAt: -99, everPointer: false,
  eye: [640, 290], head: [640, 290],
  lookYouUntil: 4.2, focusUntil: -9, focusX: 640,
  bubble: null,                                  // { text, at, until }
  grinUntil: 4.2, nextBlink: 2.6, blinkAt: -9,
  pos: 0, vel: 0, tgt: 0, reacted: 0, drag: null,
  flip: null,                                    // { at, from, fromPos }
  confettiAt: -9, leaving: null, idleNudged: false, lastAct: 0, hintStep: 0,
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
function say(text, hold = 2.6) { S.bubble = { text, at: t, until: t + .1 + text.length * .028 + hold }; S.grinUntil = Math.max(S.grinUntil, t + Math.min(2.4, text.length * .028 + 1)); }
function act() { S.lastAct = t; }
function hint(step, text) { if (S.hintStep < step) { S.hintStep = step; $("#hintText").textContent = text; } }

/* ------------------------------------------------------------ what the visitor does */
function swapTo(k) {
  act();
  if (k === S.cur || (S.swap && t < S.swap.at + 1.4)) return;
  S.swap = { from: S.cur, to: k, at: t };
  S.flip = { at: t, from: S.cur, fromPos: Math.round(S.pos) };
  S.cur = k; S.pos = S.tgt = 0; S.vel = 0; S.reacted = 0;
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
  const k = S.cur, lines = [`I'm ${first(k)}, ${PEOPLE[k].role.toLowerCase()} in ${PEOPLE[k].city.split(",")[0]}. Ask me anything!`, PEOPLE[k].hello, "Swipe the courses and I'll tell you what I think."];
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
  const [x, y] = toStage(e), h = headScreen();
  if (Math.abs(x - h[0]) < 170 && y > h[1] - 150 && y < h[1] + 260) poke();
});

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
cardsEl.addEventListener("pointerup", endDrag); cardsEl.addEventListener("pointercancel", endDrag);
cardsEl.addEventListener("click", (e) => { if (e.target.closest(".go")) e.preventDefault(); });
cardsEl.addEventListener("wheel", (e) => {
  if (Math.abs(e.deltaX) < Math.abs(e.deltaY) || Math.abs(e.deltaX) < 4) return;
  e.preventDefault(); if (t - (S.wheelAt || 0) > .35) { S.wheelAt = t; moveBy(Math.sign(e.deltaX)); }
}, { passive: false });
$("#prev").addEventListener("click", () => moveBy(-1)); $("#next").addEventListener("click", () => moveBy(1));
addEventListener("keydown", (e) => { if (e.key === "ArrowRight") moveBy(1); if (e.key === "ArrowLeft") moveBy(-1); });

/* ------------------------------------------------------------ each frame */
let headPx = [640, 290];
function headScreen() { return headPx; }
function setBig() {
  const el = $("#bigname");
  if (el.dataset.n !== S.bigName && t >= S.bigAt) { el.dataset.n = S.bigName; el.innerHTML = [...S.bigName].map((c) => `<span>${c}</span>`).join(""); }
  [...el.children].forEach((s, i) => {
    if (t < S.bigAt) { const x = io(P(t, S.bigOutAt + i * .03, S.bigOutAt + .35 + i * .03)); css(s, { transform: `translateY(${-x * 50}px)`, opacity: 1 - x }); }
    else { const x = out(P(t, S.bigAt + i * .05, S.bigAt + .55 + i * .05)); css(s, { transform: `translateY(${(1 - x) * 60}px)`, opacity: x }); }
  });
}
function setInfo() {
  const showKey = t < S.infoAt ? S.shown : S.cur;
  if (showKey !== S.shown || !$("#iName").textContent) {
    const p = PEOPLE[showKey]; S.shown = showKey;
    $("#iName").textContent = p.name; $("#iRole").textContent = `${p.role} · ${p.city}`; $("#iRoleM").textContent = `${p.role}, ${p.city.split(",")[0]}`;
    $("#iTags").innerHTML = p.tags.map((x) => `<span class="chip">${x}</span>`).join("");
    $("#iChat").textContent = `Chat with ${first(showKey)} →`; $("#iChat").href = `${SITE}/companions/${p.slug}`;
  }
  if (Math.floor(t * 2) !== S.clockTick || !$("#iTime").textContent) {
    S.clockTick = Math.floor(t * 2);
    const p = PEOPLE[S.shown], time = new Intl.DateTimeFormat("en-GB", { hour: "numeric", minute: "2-digit", hour12: true, timeZone: p.tz }).format(new Date()).toUpperCase();
    $("#iTime").innerHTML = `Online now · <b>${time}</b> in ${p.city.split(",")[0]}`;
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
    faces.forEach((f, i) => { const k = back(P(t, 2.0 + i * .06, 2.45 + i * .06)); css(f, { opacity: clamp(k), scale: `${Math.max(.001, k)}` }); });
    if (t > 3.5) { S.introDone = true; faces.forEach((f) => css(f, { scale: "", opacity: "" })); }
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
  let ch;
  const sw = S.swap;
  if (sw && t < sw.at + .5) {
    ch = getChar(sw.from); ch.group.visible = true;
    const x = io(P(t, sw.at, sw.at + .5));
    ch.group.rotation.y = x * Math.PI; ch.group.scale.setScalar(Math.max(.001, 1 - .9 * x)); ch.group.position.y = -x * 1.2;
  } else {
    ch = getChar(S.cur); ch.group.visible = true;
    const startAt = sw ? sw.at + .5 : .35, x = REDUCED ? 1 : P(t, startAt, startAt + .9);
    ch.group.rotation.y = (1 - io(x)) * (sw ? -Math.PI : .9);
    ch.group.scale.setScalar(Math.max(.001, sw ? back(x) : lerp(.75, 1, back(x))));
    ch.group.position.y = sw ? (1 - out(x)) * -.8 : (1 - back(x)) * -4;
  }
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
  const talk = typing ? .45 + .55 * Math.abs(Math.sin(t * 15)) : 0;
  const grin = t < S.grinUntil;
  ch.update({
    yaw: yawH, pitch: pitH, roll: Math.sin(t * 1.3) * .03 + (grin ? .04 * Math.sin(t * 5) : 0),
    eyeX: clamp(yawE / .5 * .55 + (yawE - yawH) * 2.2, -1, 1), eyeY: clamp(-pitE / .5 * .5 - (pitE - pitH) * 2, -1, 1),
    blink, mouth: grin ? "grin" : "smile", talk, brow: grin ? 1 : 0,
    arms: [armPose(0), armPose(1)], breathe: t * 2.2, lean: S.leaving ? -.05 * Math.sin(Math.PI * P(t, S.leaving.at, S.leaving.at + 1)) : 0,
  });
  renderer.render(scene, camera);

  /* speech bubble beside the head */
  if (b && t < b.until) {
    const k = back(P(t, b.at, b.at + .35)) * (1 - io(P(t, b.until - .25, b.until)));
    $("#bText").textContent = b.text.slice(0, Math.ceil(b.text.length * P(t, b.at + .1, b.at + .1 + b.text.length * .028)));
    const bw = $("#bubble").offsetWidth;
    const left = clamp(headPx[0] + LY.bubbleDX, 8, LY.bubbleMaxRight - bw), top = Math.max(mode === "m" ? 352 : 70, headPx[1] + LY.bubbleDY);
    css($("#bubble"), { left: `${left}px`, top: `${top}px`, opacity: clamp(k * 1.2), transform: `scale(${Math.max(.01, k)})`, visibility: k > .01 ? "visible" : "hidden" });
  } else css($("#bubble"), { visibility: "hidden" });

  setBig(); setInfo();

  /* picker ring */
  S.ringX = S.ringX == null ? faceX(S.cur) : follow(S.ringX, faceX(S.cur), 10, dt);
  const ringIn = back(P(t, 2.6, 3.0));
  css($("#selRing"), { left: `${S.ringX - LY.face / 2 - 4}px`, opacity: clamp(ringIn), transform: `scale(${Math.max(.001, ringIn)})` });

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
layout(); getChar("amahle");
Promise.all([document.fonts.ready]).then(() => { last = performance.now(); requestAnimationFrame(loop); });
/* ------------------------------------------------------------ create an account or sign in, as on the home page */
{
  let tab = "signup";
  const form = $("#authForm"), btn = $("#authBtn"), err = $("#authErr");
  const sameSite = /(^|\.)aieverytime\.org$|^(localhost|127\.0\.0\.1)$/.test(location.hostname);   // on the website the form works; in a copy elsewhere it can't
  const setTab = (t) => {
    tab = t;
    $$("[data-tab]").forEach((b) => b.classList.toggle("on", b.dataset.tab === t));
    $$("[data-only]").forEach((el) => (el.hidden = el.dataset.only !== t));
    btn.textContent = t === "signup" ? "Create account" : "Sign in";
    $("#f_password").autocomplete = t === "signup" ? "new-password" : "current-password";
    err.textContent = "";
  };
  $$("[data-tab]").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  $$('a[href="#join"]').forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); setTab("signup"); $("#join").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth" }); setTimeout(() => $("#f_name").focus({ preventScroll: true }), REDUCED ? 0 : 600); }));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    err.textContent = "";
    if (!form.reportValidity()) return;
    if (!sameSite) { err.innerHTML = `This is a test copy, so it can't create accounts. <a href="${SITE}/${tab === "signup" ? "signup" : "signin"}" target="_blank" rel="noopener">Open the real page</a>.`; return; }
    const f = Object.fromEntries(new FormData(form));
    let zone = ""; try { zone = Intl.DateTimeFormat().resolvedOptions().timeZone || ""; } catch {}
    const ref = new URLSearchParams(location.search).get("ref");
    const body = tab === "signup"
      ? { ...f, marketing_emails: !!f.marketing_emails, ai_consent: !!f.ai_consent, timezone: zone, referral_code: /^[A-Za-z0-9]{6,12}$/.test(ref || "") ? ref : null, source: "" }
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
      if (tab === "signup") { say(`Welcome, ${(f.display_name || "").split(" ")[0] || "friend"}! Let's begin.`, 1.2); setArm(0, "cheer", 1.6); setArm(1, "cheer", 1.6); if (!REDUCED) S.confettiAt = t; }
      setTimeout(() => { location.href = me.onboarded ? "/feed" : "/get-started"; }, tab === "signup" ? 900 : 0);
    } catch (x) { err.textContent = x.message; btn.disabled = false; }
  });
}

// For checks: drive the page at a given time without the clock.
window.__preview = { S, setTime: (x) => { t = x; }, frame: (dt = 1 / 60) => { last = performance.now() - dt * 1000; frame(performance.now()); }, swapTo, moveBy, startCourse: (s) => startCourse(s), poke };
