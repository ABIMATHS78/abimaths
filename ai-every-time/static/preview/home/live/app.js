// The home page test: layout, intro, carousel, picker and the moments the companion reacts to.
// The companion itself (3D body, photo head, gaze, gestures, bubble) lives in companion.js.
import { createCompanion } from "./companion.js";
import { PEOPLE, COURSES, LINES, START_LINE, TRACK_COLOUR, PICK, SITE, courseURL } from "./data.js";

/* ------------------------------------------------------------ helpers (as in the concept) */
const $ = (s) => document.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const P = (t, a, b) => clamp((t - a) / (b - a));
const io = (x) => (x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const out = (x) => 1 - Math.pow(1 - x, 3);
const back = (x) => { const c1 = 1.6, c3 = c1 + 1; return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2); };
const lerp = (a, b, x) => a + (b - a) * x;
const mod = (a, n) => ((a % n) + n) % n;
const css = (el, o) => { for (const k in o) el.style[k] = o[k]; };
const show = (el, op, tx = 0, ty = 0, s = 1) => css(el, { opacity: op, transform: `translate(${tx}px,${ty}px) scale(${s})`, visibility: op <= 0.001 ? "hidden" : "visible" });
const unshow = (el) => css(el, { opacity: "", transform: "", visibility: "" });
const now = () => performance.now() / 1000;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const params = new URLSearchParams(location.search);
const mqMobile = matchMedia("(max-width: 759.98px)");
const mqReduce = matchMedia("(prefers-reduced-motion: reduce)");
const isMobile = () => mqMobile.matches;
const soft = () => mqReduce.matches || params.get("motion") === "reduce";
const stage = $("#stage"), cardsEl = $("#cards"), figure = $("#figure");
const stageScale = () => (isMobile() ? 1 : parseFloat(stage.dataset.s || "1"));

/* ------------------------------------------------------------ the companion */
const companion = createCompanion({
  canvas: $("#gl"), root: figure, bubble: $("#bubble"), bubbleText: $("#bText"), liveRegion: $("#said"),
  reducedMotion: soft,
  placeBubble,
});

/* ------------------------------------------------------------ state */
let curKey = "amahle";
let gen = 0;                       // bumps when a newer moment (swap, course, start) supersedes the last
let introT0 = Infinity, introDone = false, swapping = false, starting = false;
let queuedStart = false;           // Start asked for during a swap or a snap: runs on the centred card when it settles
const big = { phase: "none", name: "", t0: 0, next: null };
let info = null, ring = null;

/* ------------------------------------------------------------ the speech bubble's place */
// Beside the head, up and to the right (its small bottom-left corner is the tail, toward the mouth), clear of the
// face and hair, of a raised hand, and of the page's text: under the nav, above the "Your companion" card, and on
// phones inside the figure. h: the head in root px (eyes, faceH, mouth, box = the head with its hair, arms = hands).
function placeBubble(h, [bw, bh], [W, H]) {
  const f = h.faceH, gap = Math.max(6, .16 * f);
  let x = h.box[2] + gap;                                   // right of the hair
  // the tail's corner a little above the mouth, so it points down at it
  let bottom = h.mouth[1] - .18 * f;
  // a hand raised beside or above the head on that side (wave, cheer): go right of it, or above it
  for (const [ax, ay] of (h.arms || []).slice(0, 2)) {
    if (ay < h.mouth[1] + .4 * f && ax > h.eyes[0] && ax < x + bw && ay + .7 * f > bottom - bh) x = Math.max(x, ax + .75 * f);
  }
  if (isMobile()) return [Math.min(x, W - bw - 6), clamp(bottom - bh, 6, H - bh - 30)];
  // desktop (root = the 1280 x 720 design): under the nav (y 100), above the info card (y 205) when over it
  const top = clamp(bottom - bh, 104, (x + bw > 922 ? 200 : 380) - bh);
  return [Math.min(x, 1272 - bw), top];
}

/* ------------------------------------------------------------ layout */
// The part of the design the canvas covers on desktop: wide enough for the wave, the thumbs-up and the cheer, down to
// where the white fade has hidden the body. ceiling(x): the highest a raised hand may reach (under the nav's links,
// higher in the gap between the logo and the links).
const DESK_VIEW = { x: 280, y: 0, w: 720, h: 456 };
// phones: the figure (W x 340 CSS px) shows span design px across with the eyes at eyeAt of its height, the face at fx
const PHONE = { span: 560, eyeAt: .4, fx: .4, eyeY: 190 };
try { if (params.get("phone")) Object.assign(PHONE, JSON.parse(params.get("phone"))); } catch {}
const deskCeiling = (x) => (x > 636 ? 90 : x > 300 ? 30 : 104);
function layout() {
  window.__fit?.();
  const dpr = window.devicePixelRatio || 1;
  if (isMobile()) {
    const W = figure.clientWidth, H = figure.clientHeight;
    const m = clamp(W / PHONE.span, .6, .9);          // design px -> CSS px
    const fx = PHONE.fx;                              // the face a little left of centre (room for the wave), the bubble beside it
    const rect = { x: 640 - (W * fx) / m, y: PHONE.eyeY - (H * PHONE.eyeAt) / m, w: W / m, h: H / m };
    companion.setView({ rect, css: { left: 0, top: 0, width: W, height: H }, pr: dpr, ceiling: () => rect.y + 6 });
    car.cw = Math.round(clamp(W - 110, 220, 300)); car.sp = car.cw + 16; car.cx = cardsEl.clientWidth / 2; car.top = 14;
    cardsEl.style.setProperty("--cw", `${car.cw}px`);
    $("#bigname").style.fontSize = "";
  } else {
    const s = stageScale();
    companion.setView({ rect: DESK_VIEW, css: { left: DESK_VIEW.x, top: DESK_VIEW.y, width: DESK_VIEW.w, height: DESK_VIEW.h }, pr: s * dpr, ceiling: deskCeiling });
    car.cw = 240; car.sp = 262; car.cx = 640; car.top = 0;
  }
  car.dirty = true;
}

/* ------------------------------------------------------------ picker */
const faceLeft = (i) => 640 - (PICK.length * 46 + (PICK.length - 1) * 12) / 2 + i * 58;
const faceX = (key) => faceLeft(PICK.findIndex((p) => p.key === key)) + 23;
const faces = PICK.map((p, i) => {
  const b = document.createElement("button");
  b.type = "button"; b.className = "face"; b.dataset.key = p.key;
  b.setAttribute("aria-label", `${p.label}, AI learning companion`); b.setAttribute("aria-pressed", String(p.key === curKey));
  b.innerHTML = `<img src="img/faces/${p.key}.png" alt="" width="46" height="46" draggable="false">`;
  b.style.left = `${faceLeft(i)}px`;
  $("#picker").appendChild(b);
  return b;
});
const faceBtn = (key) => faces.find((f) => f.dataset.key === key);
$("#picker").addEventListener("click", (e) => {
  const b = e.target.closest(".face");
  if (b && PEOPLE[b.dataset.key]) pick(b.dataset.key);
});
function markSelected() {
  for (const f of faces) {
    const on = f.dataset.key === curKey;
    f.classList.toggle("sel", on);
    f.setAttribute("aria-pressed", String(on));
  }
}

/* ------------------------------------------------------------ info column, big name */
const timeIn = (tz) => { try { return new Intl.DateTimeFormat("en-US", { hour: "numeric", minute: "2-digit", timeZone: tz }).format(new Date()); } catch { return ""; } };
function fillInfo(p) {
  $("#iName").textContent = p.name; $("#iRole").textContent = p.role;
  $("#iTags").innerHTML = p.tags.map((x) => `<span class="chip">${x.replace(/&/g, "&amp;")}</span>`).join("");
  $("#iTime").innerHTML = `Online now · <b>${timeIn(p.tz)}</b> in ${p.city}`;
  $("#iChat").textContent = `Chat with ${p.first} →`;
  $("#iChat").href = `${SITE}/companions/${p.slug}`;
  $("#info").dataset.key = Object.keys(PEOPLE).find((k) => PEOPLE[k] === p);
  figure.setAttribute("aria-label", `${p.name}, your AI learning companion`);
}
setInterval(() => { const p = PEOPLE[$("#info").dataset.key || curKey]; $("#iTime b") && ($("#iTime b").textContent = timeIn(p.tz)); }, 15000);
function setBigName(name) { const el = $("#bigname"); el.innerHTML = [...name].map((c) => `<span>${c}</span>`).join(""); el.dataset.n = name; }
function renderBig(t) {
  if (big.phase === "none") return;
  const spans = [...$("#bigname").children];
  const k = isMobile() ? parseFloat(getComputedStyle($("#bigname")).fontSize) / 230 : 1;
  if (big.phase === "out") {
    spans.forEach((s, i) => { const x = io(P(t, big.t0 + i * .03, big.t0 + .35 + i * .03)); css(s, { transform: `translateY(${-x * 50 * k}px)`, opacity: 1 - x }); });
    if (t >= big.t0 + .45) { setBigName(big.next); big.phase = "in"; big.t0 += .45; renderBig(t); }
  } else if (big.phase === "in") {
    spans.forEach((s, i) => { const x = out(P(t, big.t0 + i * .05, big.t0 + .55 + i * .05)); css(s, { transform: `translateY(${(1 - x) * 60 * k}px)`, opacity: x }); });
    if (t > big.t0 + .6 + spans.length * .05) { spans.forEach((s) => css(s, { transform: "", opacity: "" })); big.phase = "none"; }
  }
}
function renderInfo(t) {
  if (!info) return;
  const s0 = info.t0;
  const ik = t < s0 + .35 ? 1 - io(P(t, s0, s0 + .35)) : out(P(t, s0 + .5, s0 + .9));
  if (t >= s0 + .4 && $("#info").dataset.key !== info.to) fillInfo(PEOPLE[info.to]);
  show($("#info"), ik, (1 - ik) * 16, 0);
  if (t > s0 + .9) { unshow($("#info")); info = null; }
}
function renderRing(t) {
  if (!ring) return;
  const x = lerp(ring.from, ring.to, io(P(t, ring.t0, ring.t0 + .45)));
  $("#selRing").style.left = `${x - 27}px`;
  if (t > ring.t0 + .45) ring = null;
}

/* ------------------------------------------------------------ the course carousel */
const car = { pos: 0, vel: 0, target: 0, mode: "idle", owner: curKey, cx: 640, sp: 262, cw: 240, top: 0,
  flip: null, press: null, drag: null, wheel: null, lastCourse: null, dirty: true, sig: "" };
const slots = [];
for (let k = -3; k <= 3; k++) {
  const c = document.createElement("div");
  c.className = "card"; c.dataset.k = k;
  c.innerHTML = `<div class="top"><span class="trk"></span><span class="lvl"></span></div><div class="t"></div><div class="m"><span class="mm"></span><a class="go" tabindex="-1" draggable="false">Start →</a></div>`;
  cardsEl.appendChild(c);
  slots.push({ k, el: c, key: "", go: c.querySelector(".go") });
}
const courseAt = (owner, i) => PEOPLE[owner].courses[mod(i, PEOPLE[owner].courses.length)];
const currentCourse = () => courseAt(car.owner, Math.round(car.pos));
function fillCard(s, ck) {
  s.key = ck;
  const [title, track, level, m, l] = COURSES[ck];
  const trk = s.el.querySelector(".trk");
  trk.textContent = track; trk.style.color = TRACK_COLOUR[track];
  s.el.querySelector(".lvl").textContent = level; s.el.querySelector(".t").textContent = title;
  s.el.querySelector(".mm").textContent = `${m} modules · ${l} lessons`;
  s.go.setAttribute("aria-label", `Start ${title}`);
  s.go.href = courseURL(ck);
}
function renderCards(t) {
  const it = t - introT0;
  const animating = !introDone || car.mode !== "idle" || car.flip || car.press || car.dirty;
  if (!animating) return;
  car.dirty = false;
  const base = Math.floor(car.pos + 1e-6), f = car.pos - base;
  const settled = car.mode === "idle" && !car.flip;
  const far = isMobile() ? car.cx + car.cw : 600;
  for (const s of slots) {
    const x = car.cx + (s.k - f) * car.sp, d = Math.abs(x - car.cx);
    const w = clamp(1 - d / car.sp);
    let flip = 0, owner = car.owner, ownerBase = base;
    if (car.flip) {
      const delay = (s.k + 3) * .05;
      flip = P(t, car.flip.t0 + delay, car.flip.t0 + .55 + delay);
      if (flip < .5) { owner = car.flip.from; ownerBase = car.flip.fromBase; }
    }
    const ck = courseAt(owner, ownerBase + s.k);
    if (s.key !== ck) fillCard(s, ck);
    const inK = introDone ? 1 : out(P(it, 2.3 + (s.k + 3) * .07, 2.9 + (s.k + 3) * .07));
    const press = car.press && w > .9 ? 1 - .03 * Math.sin(Math.PI * clamp((t - car.press.t0) / .3)) : 1;
    // reduced motion: the cards change with a quick fade instead of a turn
    const rot = soft() ? 0 : Math.sin(flip * Math.PI) * 90 * (flip < .5 ? 1 : -1);
    const flipFade = soft() ? 1 - .9 * Math.sin(flip * Math.PI) : 1;
    const op = inK * flipFade * (d > far ? 0 : 1 - clamp((d - car.sp) / 400) * .6);
    css(s.el, {
      transform: `translate(${x.toFixed(2)}px, ${((1 - inK) * 60 + (1 - w) * 8).toFixed(2)}px) scale(${((.9 + .1 * w) * press).toFixed(4)}) rotateY(${rot.toFixed(2)}deg)`,
      opacity: op.toFixed(3), visibility: op <= .001 ? "hidden" : "visible",
      borderColor: w > .5 ? `rgba(28,26,41,${((w - .5) * 1.4).toFixed(3)})` : "#e8e5f2",
      boxShadow: `0 ${(10 + 14 * w).toFixed(1)}px ${(30 + 20 * w).toFixed(1)}px rgba(28,26,41,${(.06 + .06 * w).toFixed(3)})`,
      zIndex: Math.round(10 + w * 10),
    });
    s.go.style.opacity = w.toFixed(3);
    const centre = s.k === (f < .5 ? 0 : 1);
    s.el.classList.toggle("centre", centre);
    s.go.tabIndex = centre && car.mode === "idle" ? 0 : -1;
    s.el.setAttribute("aria-hidden", centre ? "false" : "true");
  }
  // keyboard focus on a Start that has left the centre (arrow keys) follows to the centred card's Start
  const fo = document.activeElement;
  if (settled && fo?.classList?.contains("go") && !fo.closest(".card").classList.contains("centre")) slots.find((x) => x.el.classList.contains("centre"))?.go.focus({ preventScroll: true });
  if (car.flip && t > car.flip.t0 + .55 + 6 * .05) { car.flip = null; car.dirty = true; }
  if (car.press && t > car.press.t0 + .3) { car.press = null; car.dirty = true; }
}
function springTo(target, vel = car.vel) {
  const r = Math.round(car.pos);
  car.target = clamp(target, r - 3, r + 3); car.vel = vel; car.mode = "spring"; car.dirty = true;
}
function stepCarousel(t, dt) {
  if (car.mode === "spring") {
    const w = 12.5, n = Math.max(1, Math.ceil(dt * 240)), h = dt / n;    // critically damped: eases in, keeps a fling's speed
    for (let i = 0; i < n; i++) { const a = -w * w * (car.pos - car.target) - 2 * w * car.vel; car.vel += a * h; car.pos += car.vel * h; }
    if (Math.abs(car.pos - car.target) < .0015 && Math.abs(car.vel) < .02) { car.pos = car.target; car.vel = 0; car.mode = "idle"; car.dirty = true; settled(); }
  }
  if (car.mode === "wheel" && performance.now() - car.wheel.last > 140) releaseWheel();
  if (car.mode !== "idle") lookAtArriving();
}
// the companion watches the card that is arriving in the centre
function lookAtArriving() {
  let idx;
  if (car.mode === "spring") idx = car.target;
  else if (car.mode === "wheel") idx = wheelTarget();
  else idx = (car.dragDir ?? 1) >= 0 ? Math.floor(car.pos) + 1 : Math.ceil(car.pos) - 1;
  const [px, py] = cardsToPage(car.cx + (idx - car.pos) * car.sp, car.top + 75);
  companion.lookAt(px, py, { hold: 450 });
}
function cardsToPage(x, y) {
  const r = cardsEl.getBoundingClientRect(), s = stageScale();
  return [r.left + window.scrollX + x * s, r.top + window.scrollY + y * s];
}
function settled() {
  if (runQueuedStart()) return;
  const ck = currentCourse();
  if (ck === car.lastCourse) return;
  car.lastCourse = ck;
  const list = PEOPLE[car.owner].courses;
  cardsEl.setAttribute("aria-label", `Courses with ${PEOPLE[car.owner].first}: ${list.indexOf(ck) + 1} of ${list.length}, ${COURSES[ck][0]}. Use the arrow keys to browse.`);
  reactToCourse(ck);
}
// look at the course that has just come to the centre, then react: its line in the bubble (talking while it is up) and
// a thumbs-up, the second of a run with both hands when the motion has them (as the concept alternates); a nod when a
// thumbs-up is still under way (browsing fast), then back to following the pointer when the look's hold runs out
let reactions = 0;
async function reactToCourse(ck) {
  const my = ++gen;
  const [px, py] = cardsToPage(car.cx, car.top + 78);
  companion.lookAt(px, py, { hold: 3000 });
  await wait(soft() ? 120 : 260);
  if (my !== gen || swapping || starting) return;
  companion.say(LINES[ck]);
  const has = (n) => companion.gestures().includes(n);
  const busy = companion.playing;
  if (busy === "thumb" || busy === "thumbs") { if (has("nod")) companion.play("nod"); return; }
  if (busy) return;                                 // a wave or a cheer is still on
  companion.play(reactions++ % 2 === 1 && has("thumbs") ? "thumbs" : "thumb");
}

// drag (mouse and touch): the card stays under the pointer, then snaps with the release speed
let suppressClick = false;
cardsEl.addEventListener("pointerdown", (e) => {
  if (e.pointerType === "mouse" && e.button !== 0) return;
  if (swapping || starting) return;
  car.drag = { id: e.pointerId, x0: e.clientX, y0: e.clientY, p0: car.pos, moved: false, samples: [[e.timeStamp, car.pos]], type: e.pointerType };
});
window.addEventListener("pointermove", (e) => {
  const D = car.drag;
  if (!D || e.pointerId !== D.id) return;
  const dx = e.clientX - D.x0, dy = e.clientY - D.y0;
  if (!D.moved) {
    if (Math.abs(dx) > 6 && Math.abs(dx) > Math.abs(dy)) {
      D.moved = true; D.p0 = car.pos; car.mode = "drag"; car.vel = 0; car.wheel = null;
      try { cardsEl.setPointerCapture(e.pointerId); } catch {}
      cardsEl.classList.add("grab");
    } else { if (Math.abs(dy) > 10) car.drag = null; return; }
  }
  const p = D.p0 - dx / (car.sp * stageScale());
  const last = D.samples[D.samples.length - 1];
  if (p !== last[1]) car.dragDir = Math.sign(p - last[1]);
  car.pos = p; car.dirty = true;
  D.samples.push([e.timeStamp, p]);
  if (D.samples.length > 10) D.samples.shift();
});
function endDrag(e, cancelled) {
  const D = car.drag;
  if (!D || e.pointerId !== D.id) return;
  car.drag = null; cardsEl.classList.remove("grab");
  if (!D.moved) return;
  suppressClick = true; setTimeout(() => { suppressClick = false; }, 0);
  // release speed over the last ~100 ms, in cards per second
  const tEnd = e.timeStamp, recent = D.samples.filter(([ts]) => tEnd - ts < 100);
  const [t0, p0] = recent[0] || D.samples[0], [t1, p1] = D.samples[D.samples.length - 1];
  const v = cancelled || t1 - t0 < 8 ? 0 : clamp(((p1 - p0) / (t1 - t0)) * 1000, -10, 10);
  // a little inertia: a flick carries on to at most one more card, and the spring keeps the release speed
  const start = Math.round(D.p0);
  springTo(clamp(Math.round(car.pos + v * .1), start - 2, start + 2), v);
}
window.addEventListener("pointerup", (e) => endDrag(e, false));
window.addEventListener("pointercancel", (e) => endDrag(e, true));
cardsEl.addEventListener("dragstart", (e) => e.preventDefault());

// wheel and trackpad: the row follows the scroll, then snaps toward where it was going
function wheelTarget() {
  const W = car.wheel, d = car.pos - W.p0;
  return Math.abs(d) < .12 ? W.p0 : W.p0 + Math.sign(d) * Math.max(1, Math.round(Math.abs(d)));
}
function releaseWheel() { const tgt = wheelTarget(); car.wheel = null; springTo(tgt, 0); }
cardsEl.addEventListener("wheel", (e) => {
  const horiz = Math.abs(e.deltaX) > Math.abs(e.deltaY);
  let d = horiz ? e.deltaX : (e.shiftKey || !isMobile() ? e.deltaY : 0);   // phones: a vertical wheel scrolls the page
  if (!d) return;
  if (swapping || starting) { if (!isMobile() || horiz) e.preventDefault(); return; }
  e.preventDefault();
  if (e.deltaMode === 1) d *= 40; else if (e.deltaMode === 2) d *= 800;
  if (!car.wheel) car.wheel = { p0: car.mode === "spring" ? car.target : Math.round(car.pos), acc: 0, last: 0 };
  car.wheel.acc += d; car.wheel.last = performance.now();
  car.mode = "wheel"; car.vel = 0; car.dirty = true;
  car.pos = car.wheel.p0 + clamp(car.wheel.acc / (car.sp * stageScale()), -2.4, 2.4);
}, { passive: false });

// keys: the arrows move the carousel (anywhere on the page); Enter on the carousel starts the centred course
document.addEventListener("keydown", (e) => {
  if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
  if (starting) { if (e.key === "ArrowLeft" || e.key === "ArrowRight") e.preventDefault(); return; }
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || e.target.isContentEditable) return;
    e.preventDefault();
    if (swapping) return;
    const from = car.mode === "spring" ? car.target : Math.round(car.pos);
    springTo(from + (e.key === "ArrowRight" ? 1 : -1));
  } else if ((e.key === "Enter" || e.key === " ") && (e.target === cardsEl || (e.key === " " && e.target.closest?.("a.go")))) {
    e.preventDefault();
    requestStart(null);
  }
});
// click: a side card comes to the centre; the centred card (or its Start) starts the course
cardsEl.addEventListener("click", (e) => {
  const link = e.target.closest("a.go");
  if (link && (e.ctrlKey || e.metaKey || e.shiftKey || e.button === 1) && !suppressClick) return;   // new tab or window
  e.preventDefault();
  if (suppressClick || starting) return;
  const el = e.target.closest(".card");
  if (!el) return;
  const s = slots.find((x) => x.el === el);
  const base = Math.floor(car.pos + 1e-6), f = car.pos - base;
  const x = car.cx + (s.k - f) * car.sp;
  const centred = Math.abs(x - car.cx) < car.sp * .3;
  if (swapping) { if (centred) requestStart(null); return; }  // the centred card's Start, once the new companion is in
  if (centred) {
    // the card under the click: started at once, while the row finishes its snap onto it
    if (car.mode !== "idle") { springTo(base + s.k); car.lastCourse = courseAt(car.owner, base + s.k); }
    startCourse(s);
  } else springTo(base + s.k);
});

/* ------------------------------------------------------------ Start: press, confetti, cheer, toast */
const COLOURS = ["#5b4cdb", "#00a87e", "#f5b301", "#c46bd6", "#ff7f96"];
const conf = [];
for (let i = 0; i < 26; i++) {
  const d = document.createElement("i"); d.style.background = COLOURS[i % 5]; $("#confetti").appendChild(d);
  conf.push({ el: d, a: -Math.PI / 2 + (Math.sin(i * 12.9898) * 0.5) * 2.2, v: 220 + (i * 37 % 120), r: i * 47 % 360 });
}
let burst = null;
function burstFrom(cardEl) {
  const r = cardEl.getBoundingClientRect();
  if (isMobile()) burst = { t0: now(), ox: r.left + r.width / 2, oy: r.top + 48, soft: soft() };
  else { const s = stageScale(), sr = stage.getBoundingClientRect(); burst = { t0: now(), ox: (r.left + r.width / 2 - sr.left) / s, oy: (r.top - sr.top) / s + 48, soft: soft() }; }
}
function renderConfetti(t) {
  if (!burst) return;
  const ct = t - burst.t0, sf = burst.soft, n = sf ? 10 : conf.length;
  const end = sf ? 1.0 : 1.6;
  conf.forEach((c, i) => {
    if (i >= n || ct > end) { c.el.style.opacity = 0; return; }
    const v = c.v * (sf ? .45 : 1), g = sf ? 110 : 260;
    const x = burst.ox + Math.cos(c.a) * v * ct, y = burst.oy + Math.sin(c.a) * v * ct + g * ct * ct;
    css(c.el, { opacity: 1 - P(ct, sf ? .55 : 1.1, end), transform: `translate(${x}px,${y}px) rotate(${sf ? c.r : c.r + ct * 400}deg)` });
  });
  if (ct > end) burst = null;
}
let toastAnim = null;
function toast(text) {
  const el = $("#toast");
  el.textContent = text;
  toastAnim?.cancel();
  const b = "translateX(-50%)";
  toastAnim = el.animate([{ opacity: 0, transform: `${b} translateY(8px)` }, { opacity: 1, transform: b, offset: .1 }, { opacity: 1, transform: b, offset: .88 }, { opacity: 0, transform: b }],
    { duration: 2800, easing: "ease-out", fill: "forwards" });
}
// Start: the card is pressed, confetti, the companion cheers with "Let's begin!", then the course opens on the live site
// (?nav=0 stays on the page, for tests and demos)
// Start asked for while a swap or a snap is under way: queued, it runs on the centred card when that is over
function requestStart(s) {
  if (starting) return;
  if (swapping || car.mode !== "idle" || car.flip) { queuedStart = true; return; }
  startCourse(s || slots.find((x) => x.k === 0));
}
function runQueuedStart() {
  if (!queuedStart || starting || swapping || car.mode !== "idle") return false;
  queuedStart = false;
  car.lastCourse = currentCourse();
  startCourse(slots.find((x) => x.k === 0));
  return true;
}
async function startCourse(s) {
  if (starting || swapping || !s) return;
  starting = true; gen++; queuedStart = false;
  const ck = s.key;
  car.press = { t0: now() }; car.dirty = true;
  burstFrom(s.el);
  companion.lookAtViewer({ hold: 3200 });
  companion.say(START_LINE);
  const cheer = companion.play("cheer");
  // long enough to see the cheer peak and the confetti; not the whole gesture (it settles while the page changes)
  await Promise.race([cheer, wait(soft() ? 1100 : 2300)]);
  if (params.get("nav") === "0") { toast(`Opening "${COURSES[ck][0]}"`); await cheer; starting = false; return; }
  location.assign(courseURL(ck));
}
// back from the course page (bfcache): ready again
addEventListener("pageshow", (e) => { if (e.persisted) { starting = false; car.dirty = true; } });

/* ------------------------------------------------------------ changing companion */
async function pick(key) {
  if (key === curKey || swapping || starting || !PEOPLE[key]) return;
  swapping = true;
  const person = PEOPLE[key];
  companion.load(person.slug);            // the poster stands in at once; the 3D takes over when it is ready
  const t = now(), fromKey = curKey;
  curKey = key; gen++;
  markSelected();
  ring = { from: faceX(fromKey), to: faceX(key), t0: t };
  big.phase = "out"; big.t0 = t; big.next = person.first;
  info = { t0: t, to: key };
  car.flip = { t0: t, from: fromKey, fromBase: Math.floor(car.pos + 1e-6) };
  Object.assign(car, { owner: key, pos: 0, target: 0, vel: 0, mode: "idle", drag: null, wheel: null, lastCourse: person.courses[0], dirty: true });
  cardsEl.setAttribute("aria-label", `Courses with ${person.first}. Use the arrow keys to browse.`);
  // the outgoing companion turns away, a brief empty stage, the newcomer turns in after the cards' flip, then waves
  try { await companion.swapTo(person.slug); }
  finally { swapping = false; }
  if (curKey !== key) return;
  if (car.flip) await new Promise((res) => { const iv = setInterval(() => { if (!car.flip) { clearInterval(iv); res(); } }, 30); });
  if (runQueuedStart()) return;
  hello(key);
}
// the wave and the greeting; the first time, waits (a while) for the 3D so the wave is seen, not just the poster
let firstReady = null;
async function hello(key) {
  const my = ++gen;
  if (firstReady) await Promise.race([firstReady, wait(6000)]);
  if (my !== gen || curKey !== key) return;
  companion.lookAtViewer({ hold: 3000 });
  const waved = companion.play("hello");
  // the greeting starts as the hand comes up past the shoulder (at once if there is no wave: the poster, reduced motion)
  const skipped = waved.then((r) => r?.skipped || r?.result === "unknown");
  await Promise.race([companion.whenHandUp(1.6), skipped.then((x) => x ? true : new Promise(() => {}))]);
  if (my === gen && curKey === key) companion.say(PEOPLE[key].hello);
  await Promise.race([waved, wait(5000)]);
  helloDone();
}
let helloDone = () => {};
const helloSeen = new Promise((r) => { helloDone = r; });

/* ------------------------------------------------------------ pointer: the companion follows it */
window.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse" || e.pointerType === "pen") companion.lookAt(e.pageX, e.pageY); }, { passive: true });
window.addEventListener("pointerdown", (e) => companion.lookAt(e.pageX, e.pageY), { passive: true });
// the pointer leaves the window: back to the viewer (and the idle glances)
document.documentElement.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse" && !companion.debug().hold) companion.lookAtViewer(); });
// touch: follow the last touch, also while the page scrolls under it
const lastTouch = (e) => { const tc = e.touches[e.touches.length - 1]; if (tc) companion.lookAt(tc.pageX, tc.pageY); };
window.addEventListener("touchstart", lastTouch, { passive: true });
window.addEventListener("touchmove", lastTouch, { passive: true });

/* ------------------------------------------------------------ the intro (the concept's first three seconds) */
const introEls = { nav: $("#nav"), eye: $("#eye"), lede: $("#lede"), btns: $("#btns"), info: $("#info"), pickLabel: $("#pickLabel"), ring: $("#selRing") };
const words = $$("#left h1 .w");
const flags = {};
function renderIntro(t) {
  if (introDone) return;
  const it = t - introT0;
  const navIn = out(P(it, .1, .8));
  show(introEls.nav, navIn, 0, (1 - navIn) * -14);
  show(introEls.eye, out(P(it, .6, 1.1)));
  words.forEach((w, i) => { const x = out(P(it, .7 + i * .07, 1.4 + i * .07)); css(w, { transform: `translateY(${(1 - x) * 105}%)`, opacity: x }); });
  show(introEls.lede, out(P(it, 1.5, 2.1)), 0, (1 - out(P(it, 1.5, 2.1))) * 14);
  show(introEls.btns, out(P(it, 1.8, 2.4)), 0, (1 - out(P(it, 1.8, 2.4))) * 14);
  if (!info) { const ik = out(P(it, 2.0, 2.6)); show(introEls.info, ik, (1 - ik) * 16, 0); }
  show(introEls.pickLabel, out(P(it, 2.2, 2.7)));
  faces.forEach((f, i) => { const k = back(P(it, 2.0 + i * .06, 2.45 + i * .06)); css(f, { transform: `scale(${Math.max(.001, k)})`, opacity: clamp(k) }); });
  const ringIn = back(P(it, 2.6, 3.0));
  css(introEls.ring, { left: `${faceX(curKey) - 27}px`, opacity: clamp(ringIn), transform: `scale(${Math.max(.001, ringIn)})` });
  if (!flags.big && it >= .5) { flags.big = true; setBigName(PEOPLE[curKey].first); big.phase = "in"; big.t0 = introT0 + .5; }
  if (!flags.rise && it >= .35) { flags.rise = true; companion.swapTo(PEOPLE[curKey].slug).catch((e) => console.error(e)); }
  if (!flags.hello && it >= 1.7) { flags.hello = true; if (!swapping) hello(curKey); }
  if (it >= 3.3) {
    introDone = true; car.dirty = true;
    for (const el of [introEls.nav, introEls.eye, introEls.lede, introEls.btns, introEls.pickLabel, ...words, ...faces]) unshow(el);
    if (!info) unshow(introEls.info);
    css(introEls.ring, { opacity: "", transform: "" });
    document.documentElement.classList.remove("intro");
  }
}

/* ------------------------------------------------------------ start */
companion.onFrame((t, dt) => {
  stepCarousel(t, dt);
  renderIntro(t);
  renderBig(t); renderInfo(t); renderRing(t);
  renderCards(t);
  renderConfetti(t);
});
let layoutQueued = false;
addEventListener("resize", () => { if (!layoutQueued) { layoutQueued = true; requestAnimationFrame(() => { layoutQueued = false; layout(); }); } });
mqMobile.addEventListener("change", layout);

async function init() {
  fillInfo(PEOPLE[curKey]); markSelected();
  car.lastCourse = currentCourse();
  layout();
  const first = companion.load(PEOPLE[curKey].slug);
  first.catch(() => {});                  // without WebGL (or if the 3D fails) the poster stays; companion.js says so
  firstReady = first.then(() => true, () => false);
  const fonts = document.fonts ? Promise.all(["800 46px Inter", "900 100px Inter", "italic 600 50px Cormorant"].map((f) => document.fonts.load(f))).catch(() => {}) : null;
  await Promise.race([fonts, wait(2500)]);
  await Promise.race([companion.posterReady(PEOPLE[curKey].slug), wait(1200)]);   // the poster, so the companion rises in at once
  // a tab opened in the background: the intro waits until it is seen
  if (document.hidden) await new Promise((r) => document.addEventListener("visibilitychange", function v() { if (!document.hidden) { document.removeEventListener("visibilitychange", v); r(); } }));
  // first frame of the intro, then reveal: no flash of unstyled or unplaced content
  introT0 = now();
  document.documentElement.classList.add("intro");
  renderIntro(introT0); renderCards(introT0);
  document.documentElement.classList.remove("loading");
  // the other companions only once the first is up and has said hello: their posters, then their 3D, one at a time
  // (each 3D load briefly busies the main thread, so each waits for a quiet moment: no gesture, drag or swap under way)
  await Promise.race([Promise.all([firstReady, helloSeen]), wait(12000)]);
  for (const k of Object.keys(PEOPLE)) if (k !== curKey) companion.posterReady(PEOPLE[k].slug);
  for (const k of Object.keys(PEOPLE)) {
    if (companion.debug().loaded[PEOPLE[k].slug] === "3d") continue;
    await quietMoment();
    await companion.load(PEOPLE[k].slug).catch(() => {});
  }
}
async function quietMoment(maxMs = 8000) {
  const t0 = performance.now();
  while (performance.now() - t0 < maxMs) {
    if (!companion.playing && !companion.talking && car.mode === "idle" && !swapping && !starting && !car.drag && !document.hidden) return;
    await wait(250);
  }
}
init();

// for the tests (and the curious): window.__aiet
window.__aiet = { companion, car, pick, startCourse: () => startCourse(slots.find((s) => s.k === 0)), get key() { return curKey; },
  get introDone() { return introDone; }, get starting() { return starting; }, get swapping() { return swapping; }, get queuedStart() { return queuedStart; }, slots };
