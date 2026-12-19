// ---------- state
const P = { x: 2 * T, y: GY - 58, w: 30, h: 58, vx: 0, vy: 0, on: false, face: 1, run: 0, squash: 0, hurt: -9 };
const G = { t: 0, mode: "title", auto: QS.has("auto"), comp: null, look: SAVED.look ?? 1, keys: {}, pts: 0, days: 0, streak: 0, best: 0, ov: null, ovAt: -9, pend: null, say: null, said: {}, pops: [], dust: [], fact: null,
  mapAt: 0, mw: null, wipe: null, noCtl: 0, starLeft: 0, sayQ: [] };
const F = { x: 0, y: 0 }, FM = { x: 0, y: 0 };   // your companion, following you in the level and on the map
let MY = [], B = {}, LV = { by: {}, sparkQ: [] };
const pop = (x, y, text, color = "#5b4cdb") => G.pops.push({ x, y, text, color, at: G.t });
const say = (text, dur = 3.6) => { G.sayQ.push({ text, dur }); };   // lines queue up, each shown at least 2.2 s
const sayOnce = (k, text, dur) => { if (G.said[k]) return; G.said[k] = true; say(text, dur); };

function resetLevel() {
  Object.assign(P, { x: 2 * T, y: GY - 58, vx: 0, vy: 0, on: false, face: 1, run: 0, hurt: -9 });
  BLOCKS.forEach((b) => { b.used = false; b.hitAt = -9; });
  MY = MYTHS_AT.map(([x, a, b], i) => ({ x: x * T, a: a * T, b: b * T, dir: i % 2 ? 1 : -1, dead: -1, i }));
  B = { x: 143 * T, a: 136 * T, b: 150 * T, dir: -1, w: 130, h: 104, hp: 3, inv: -9, gone: -1, hitAt: -9, pool: [0, 1, 2, 3] };
  LV = { pts: 0, by: {}, sparkQ: [], cards: 0, right: 0, wrong: 0, myths: 0, sparks: 0, stars: 0, hearts: 3, check: null, safe: 2 * T, got: SPARKS.map(() => 0), done: false, doneAt: -9, quizN: 0 };
  G.said = {}; G.sayQ = []; G.say = null; G.starLeft = 0; G.streak = 0; G.fact = null; G.pops = []; CAM = 0; F.x = P.x - 40; F.y = P.y - 30;
}

// ---------- overlays: flashcards, quizzes, the map's stops, results and the perk shop
const ov = $("#ov");
function openOv(kind, data = {}) { G.ov = { kind, ...data }; G.ovAt = G.t; renderOv(); ov.classList.add("on"); ov.scrollTop = 0; if (G.auto) autoFor(G.ov); }
function closeOv() { if (!G.ov) return; const o = G.ov; G.ov = null; G.ovAt = G.t; ov.classList.remove("on"); afterOv(o); }
const compSay = (text) => `<div class="say"><img src="${esc(G.comp.avatar)}" alt=""><div><b>${esc(first(G.comp))}:</b> ${text}</div></div>`;
const earnedNote = (f) => (f ? ` <b>+${f}</b>` : ` <small class="had">(points already earned)</small>`);
function renderOv() {
  const o = G.ov; if (!o) return; ov.classList.toggle("wide", o.kind === "shop" || o.kind === "results");
  if (o.kind === "flash") { const [term, def] = FLASH[o.i];
    ov.innerHTML = `<div class="k">FLASHCARD ${o.i + 1} OF 5 · ${esc(WORLD.title.toUpperCase())}, MODULE ${LVM}</div>
      <div class="fc" data-flip><div class="fc-in" id="fcin"><div class="fc-f"><small>WHAT IS IT?</small><b>${esc(term)}</b><em>Tap the card to flip it</em></div><div class="fc-b"><small>${esc(term.toUpperCase())}</small><p>${esc(def)}</p></div></div></div>
      <div class="row"><button data-flip>${o.side ? "Flip back" : "Flip"}</button><button class="go" data-got ${o.seen ? "" : "disabled"}>Got it ✓${EARNED[`flash:${o.i}`] ? "" : " +20"}</button></div>`; }
  else if (o.kind === "quiz") { const q = o.q, done = o.chosen >= 0 && q.ok !== undefined, right = done && o.chosen === q.ok;
    const head = o.src === "boss" ? `MODULE QUIZ · ${B.hp} TO CLEAR THE FOG` : o.src === "daily" ? `DAILY QUIZ · ${G.days}-DAY STREAK` : `QUIZ BLOCK ${o.n} OF 4`;
    const pts = o.src === "boss" && !right ? "" : earnedNote(o.f);
    ov.innerHTML = `<div class="who"><img src="${esc(G.comp.avatar)}" alt=""><div><div class="k">${head}</div><b>${esc(first(G.comp))} asks</b></div></div>
      <h3 class="q">${esc(q.q)}</h3><div class="ans">${q.a.map((a, i) => `<button data-a="${i}" class="${done ? (i === q.ok ? "ok" : i === o.chosen ? "no" : "") : o.chosen === i ? "wait" : ""}" ${o.chosen >= 0 ? "disabled" : ""}><kbd>${i + 1}</kbd>${esc(a)}</button>`).join("")}</div>
      ${done ? `<div class="fb ${right ? "good" : "bad"}">${right ? `<b>${["Yes, exactly!", "Spot on.", "That's it!", "Right!"][o.n % 4]}</b> ${esc(q.why)}${pts}${o.src === "block" ? ` · streak ${G.streak}` : ""}${o.star ? " · <b>Streak star!</b>" : ""}`
        : `<b>Not quite.</b> ${esc(q.why)}${o.src === "boss" ? " Try the next question." : pts.replace("+", "+") + (o.f ? " for trying." : "")}`}</div><div class="row"><button class="go" data-cont>Continue</button></div>` : ""}`; }
  else if (o.kind === "node") ov.innerHTML = nodeHtml(o.i);
  else if (o.kind === "wait") ov.innerHTML = `${compSay(`I'm building your level for Module ${LVM}, ${esc(MODS[LVM - 1].t)}, from its lessons. The first time takes a minute; after that it's ready for everyone.`)}<div class="spin"></div><div class="row"><button data-close>Cancel</button></div>`;
  else if (o.kind === "note") ov.innerHTML = `<div class="k">${esc(o.k || "GAME MODE")}</div><h2>${esc(o.title)}</h2><p>${esc(o.text)}</p><div class="row">${o.extra || ""}<button class="${o.extra ? "" : "go"}" data-close>Close</button></div>`;
  else if (o.kind === "results") { const st = o.stars, by = LV.by, nx = MODS[LVM];
    const rows = [["Flashcards learned", `${LV.cards} of 5`, by.flash], ["Quiz blocks", `${LV.right} right · ${LV.wrong} tries`, by.quiz], ["Myths busted", `${LV.myths} of 4`, by.myth],
      ["Sparks collected", `${LV.sparks}`, by.spark], ["Module quiz", "passed", by.boss], ["Level cleared", `${"★".repeat(st)}`, by.clear]];
    ov.innerHTML = `<div class="k">MODULE ${LVM} COMPLETE · WORLD ${WI + 1}-${LVM}</div><h2>${esc(MODS[LVM - 1].t)}</h2><div class="stars">${"<b>★</b>".repeat(st)}${"★".repeat(3 - st)}</div>
      <div class="tally">${rows.map(([k, n, p]) => `<div><span>${k} <small style="color:var(--muted)">${n}</small></span><span data-v="${p || 0}">0</span></div>`).join("")}<div class="tot"><span>Points earned</span><span data-v="${LV.pts}">0</span></div></div>
      ${compSay(LV.pts ? `You learned 5 ideas and passed the module quiz.${nx ? ` Next up: Module ${LVM + 1}, ${esc(nx.t)}.` : ` That's the last module of ${esc(WORLD.title)}!`}` : "You'd already earned everything in this level, so this run was practice. Practice is how it sticks!")}
      <div class="row">${nx && nx.open ? `<button class="go" data-play="${LVM}">Play Module ${LVM + 1} ▶</button>` : ""}<button class="${nx && nx.open ? "" : "go"}" data-shop>Perk shop</button><button data-map>Back to the map</button></div>`; }
  else if (o.kind === "shop") { const locked = MODS.map((m, j) => [m, j]).filter(([m]) => !m.open);
    ov.innerHTML = `<div class="k">PERK SHOP · PERKS FOR YOUR POINTS</div><h2>You have ${G.pts} points</h2><p>Points come from learning: flashcards, right answers, busted myths, cleared levels and your daily question. Each perk works straight away.</p>
      <div class="perks">${STATE.perks.map((p) => { const can = !p.why && G.pts >= p.cost, mod = p.id === "module";
        const pick = mod && !p.why ? (locked.length ? `<select data-pm aria-label="Module to open">${locked.map(([m, j]) => `<option value="${j + 1}">Module ${j + 1}: ${esc(m.t)}</option>`).join("")}</select>` : `<em>Every module of ${esc(WORLD.title)} is open for you.</em>`) : "";
        return `<div class="perk ${p.why ? "got" : ""}"><div class="pi"><svg viewBox="0 0 24 24">${ICONS[p.icon] || ""}</svg></div><div class="pt"><b>${esc(p.name)}</b><span>${esc(p.why || p.text)}</span>${pick}</div>
          <button data-claim="${p.id}" class="${can && !(mod && !locked.length) ? "can" : ""}" ${!can || (mod && !locked.length) ? "disabled" : ""}>${p.cost} pts</button></div>`; }).join("")}</div>
      <div class="row"><button class="go" data-map>Back to the map</button></div>`; }
}
function nodeHtml(i) {
  const n = NODES[i];
  if (n.k === "mod") { const m = MODS[n.m], tag = m.free ? "FREE" : m.perk ? "OPEN FOR 7 DAYS" : m.open ? "OPEN" : "LOCKED";
    const ls = `<ol class="ls">${m.l.map((x) => `<li>${esc(x)}</li>`).join("")}${m.lab ? `<li class="lab">Lab: ${esc(m.lab)}</li>` : ""}</ol>`;
    const head = `<div class="k">WORLD ${WI + 1}-${n.m + 1} · MODULE ${n.m + 1} OF ${MODS.length} · ${tag}</div><h2>${esc(m.t)}</h2>${ls}`;
    if (m.open) return `${head}<p>In this level: 5 flashcards, 4 quiz blocks, 4 myths to bust, and the module quiz at the end.${m.cleared ? ` Cleared with ${"★".repeat(m.stars || 1)}.` : ""}</p>
      <div class="row"><button class="go" data-play="${n.m}">${m.cleared ? "Play again" : `Play ${WI + 1}-${n.m + 1}`} ▶</button><a ${link(modulePath(n.m))}>Study the module</a></div>`;
    return `${head}<p>Everyone gets the first module of every course. Open this one for 7 days with 600 points in the perk shop${IN_APP ? "" : ", or get every module with a plan"}.</p>
      <div class="row"><button class="go" data-shop>Perk shop</button>${IN_APP ? "" : `<a ${link("/pricing")}>See plans</a>`}<button data-close>Close</button></div>`; }
  if (n.k === "daily") return `<div class="k">DAILY QUIZ · ONE QUESTION A DAY</div><h2>Keep your streak going</h2><p>One question a day from the levels you've played. Answering it counts as a study day for your streak, and earns points.</p>
    <div class="row">${STATE.daily.done ? `<button disabled>Done today: come back tomorrow</button>` : `<button class="go" data-daily>Answer today's question</button>`}<button data-close>Close</button></div>`;
  if (n.k === "project") return `<div class="k">WORLD ${WI + 1} · FINAL PROJECT</div><h2>The capstone project</h2><p>Put the whole of ${esc(WORLD.title)} to work. Your instructor reviews your project against its rubric.</p>
    <div class="row"><a class="go" ${link(`/courses/${WORLD.slug}/project`)}>See the project</a><button data-close>Close</button></div>`;
  if (n.k === "cert") return `<div class="k">THE GOAL OF WORLD ${WI + 1}</div><h2>Your certificate</h2><p>Finish ${esc(WORLD.title)}, its module quizzes, labs${WORLD.project ? " and project" : ""}, and earn its certificate.</p><img class="wide" src="/static/icons/certificate-card.png" alt="">
    <div class="row"><a class="go" ${link(WORLD.url)}>Go to the course</a><button data-close>Close</button></div>`;
  return "";
}
function afterOv(o) {
  if (o.kind === "flash" && o.got) { LV.cards++; const f = fresh(`flash:${o.i}`, 20); if (f) post({ kind: "flash", i: o.i });
    pop(BLOCKS[o.bi].x + T / 2, BLOCKS[o.bi].y - 14, f ? "+20" : "✓", "#5b4cdb");
    if (LV.cards === 1) say("Read it, keep it. The quiz blocks ahead will ask about it."); if (LV.cards === 5) say("That's the whole deck! Now let's practise."); }
  if (o.kind === "quiz") {
    if (o.star) { G.starLeft = 7; LV.stars++; say("Three right in a row: streak star! Myths can't touch you for a few seconds."); }
    if (o.src === "boss") { const right = o.chosen === o.q.ok;
      if (right) { B.pool.shift(); B.hp--; B.hitAt = G.t; pop(B.x + B.w / 2, GY - 160, B.hp ? `Fog clearing! ${B.hp} to go` : "Fog cleared!", "#00a87e");
        if (!B.hp) { B.gone = G.t; say(`You passed the module quiz! ${G.comp.sig || ""}`.trim(), 4.5); } }
      else { B.pool.push(B.pool.shift()); pop(B.x + B.w / 2, GY - 160, "Try another question", "#ff7a45"); }
      P.vx = -320; P.vy = -480; P.on = false; G.noCtl = G.t + .5; B.inv = G.t; B.dir = 1; }
  }
}
async function choose(i) {
  const o = G.ov; if (!o || o.kind !== "quiz" || o.chosen >= 0) return; o.chosen = i;
  if (o.src === "daily") { renderOv();
    try { const r = await api("/daily", { choice: i }); Object.assign(o.q, { ok: r.ok, why: r.why }); o.f = r.awarded; G.pts = r.points; STATE.daily = { done: true, right: r.right }; if (r.awarded) G.days = Math.max(G.days, 1); }
    catch (e) { Object.assign(o.q, { ok: i, why: e.message }); }
    if (G.ov === o) renderOv(); return; }
  const right = i === o.q.ok;
  if (o.src === "boss") { if (right) { o.f = fresh(`boss:${o.bi}`, 50); if (o.f) post({ kind: "boss", i: o.bi, choice: i }); } }
  else { if (right) { LV.right++; G.streak++; G.best = Math.max(G.best, G.streak); if (G.streak % 3 === 0) o.star = true; } else { LV.wrong++; G.streak = 0; }
    o.f = fresh(`quiz:${o.n - 1}`, right ? 50 : 10); if (o.f) post({ kind: "quiz", i: o.n - 1, choice: i }); }
  renderOv();
}
function flip() { const o = G.ov; if (!o || o.kind !== "flash") return; o.side = o.side ? 0 : 1; o.flipAt = G.t; o.seen = true; renderOv(); }
async function claim(id) {
  const p = STATE.perks.find((x) => x.id === id); if (!p || p.why || G.pts < p.cost) return;
  const sel = ov.querySelector("[data-pm]"), body = id === "module" ? { course: WORLD.slug, module: +(sel && sel.value) } : {};
  try { const r = await api(`/perks/${id}`, body); G.pts = r.points; STATE.perks = r.perks;
    if (id === "module" || id === "plus") await load(true);
    toast(`Perk claimed: ${p.name}`); if (G.ov && G.ov.kind === "shop") renderOv(); }
  catch (e) { toast(e.message); }
}
async function playModule(j) {
  LVM = j + 1; openOv("wait");
  for (let k = 0; k < 30; k++) {
    let r;
    try { r = await api(`/levels/${WORLD.slug}/${LVM}`, {}); }
    catch (e) { if (G.ov && G.ov.kind === "wait") { G.ov = null; openOv("note", { title: "This level isn't ready", text: e.message }); } return; }
    if (!G.ov || G.ov.kind !== "wait") return;   // cancelled
    if (r.pending) { await sleep(6000); if (!G.ov || G.ov.kind !== "wait") return; continue; }
    FLASH = r.pack.flash; QUIZ = r.pack.quiz; MYTHS = r.pack.myths; BOSSQ = r.pack.boss; EARNED = r.earned || {};
    G.ov = null; ov.classList.remove("on"); G.ovAt = G.t; wipeTo(() => startLevel()); return;
  }
  if (G.ov && G.ov.kind === "wait") { G.ov = null; openOv("note", { title: "Still building", text: "Your level is taking longer than usual. Try again in a few minutes." }); }
}
async function openDaily() {
  try { const r = await api("/daily");
    if (!r.question) { openOv("note", { k: "DAILY QUIZ", title: "Play a level first", text: "Today's question comes from the levels you've played. Play Module 1 and come back." }); return; }
    openOv("quiz", { src: "daily", q: { q: r.question.q, a: r.question.a }, chosen: -1, n: 0 }); }
  catch (e) { openOv("note", { title: "No question just now", text: e.message }); }
}
ov.addEventListener("click", (e) => {
  const b = e.target.closest("[data-a],[data-cont],[data-flip],[data-got],[data-play],[data-shop],[data-map],[data-claim],[data-close],[data-daily]"); if (!b || b.disabled) return;
  const d = b.dataset;
  if (d.a != null) choose(+d.a);
  else if (d.cont != null) closeOv();
  else if (d.flip != null) flip();
  else if (d.got != null) { G.ov.got = true; closeOv(); }
  else if (d.play != null) { closeOv(); if (G.mode === "level") { G.mode = "map"; } playModule(+d.play); }
  else if (d.shop != null) { closeOv(); openOv("shop"); }
  else if (d.map != null) { closeOv(); if (G.mode === "level") leaveLevel(); }
  else if (d.claim != null) claim(d.claim);
  else if (d.daily != null) { closeOv(); openDaily(); }
  else if (d.close != null) closeOv();
});
let toastAt = -9; const toast = (t) => { $("#toast").textContent = t; toastAt = G.t; };

// ---------- screens: the title, the world map and the level
$("#looks").innerHTML = LOOKS.map(([s], i) => `<button class="lk ${i === G.look ? "on" : ""}" data-look="${i}" style="background:${s}" aria-label="Look ${i + 1}"></button>`).join("");
$("#looks").addEventListener("click", (e) => { const b = e.target.closest("[data-look]"); if (!b) return; G.look = +b.dataset.look; remember(); document.querySelectorAll(".lk").forEach((c) => c.classList.toggle("on", c === b)); });
$("#start").addEventListener("click", () => { if (!STATE) return; $("#title").hidden = true; toMap(); });
function toMap(back) {
  G.mode = "map"; document.body.classList.remove("lv");
  if (back) { const at = NODES.findIndex((n) => n.k === "mod" && n.m === LVM - 1); if (at >= 0) G.mapAt = at; }
  const p = nodeXY(G.mapAt); FM.x = p.x - 50; FM.y = p.y - 80; MAPSNAP = true; MAPFREE = false;
  if (back === "cleared") { const nx = MODS[LVM]; say(nx ? `Module ${LVM}, done! Next up: Module ${LVM + 1}, ${nx.t}.` : `Module ${LVM}, done! That's every module of ${WORLD.title}.`, 4.2); }
  else if (!back) say(`Hi, I'm ${first(G.comp)}! Let's learn ${WORLD.title} together. Every module is a level: walk to Module 1 to start.`, 4.6);
}
function leaveLevel() { flushSparks(); const cleared = LV.done; wipeTo(async () => { toMap(cleared ? "cleared" : true); try { await load(true); } catch { /* the map still works */ } }); }
function startLevel() { resetLevel(); G.mode = "level"; document.body.classList.add("lv"); say(`Each card block holds a flashcard from Module ${LVM}. Jump up and hit it!`, 4.2); }
function wipeTo(fn) { G.wipe = { at: G.t, fn, done: false }; }
function switchWorld(i) { if (i === WI || !STATE.worlds[i]) return; G.mapAt = 0; G.mw = null; setWorld(i); const p = nodeXY(0); FM.x = p.x - 50; FM.y = p.y - 80; MAPSNAP = true; MAPFREE = false; G.sayQ = []; G.say = null; say(`World ${WI + 1}: ${WORLD.title}. Walk to Module 1 to start.`, 3.6); }

// map: walk along the path from stop to stop. On a tall, narrow screen (a phone) the stops climb the screen in two
// columns, at least STEP apart however many there are, and the map scrolls: it follows you, and a finger drags it.
const STEP = 100;
let MAPY = 0, MAPFREE = false, MAPSNAP = true;   // how far up the map is scrolled (0 = its foot; below 0 = further up), whether the learner moved it, and whether it jumps to you
function mapBox() { const portrait = VH > VW * 1.05, top = portrait ? (VH < 560 ? 124 : 140) : 80, bot = portrait ? VH - 126 : VH - 30; return { portrait, L: 24, W: VW - 48, Tp: top, H: bot - top }; }
function nodeXY(i) { const n = NODES[i], b = mapBox(); if (!n) return { x: 0, y: 0 };
  if (!b.portrait) return { x: b.L + n.u * b.W, y: b.Tp + n.v * b.H };
  const step = Math.max(STEP, (b.H - 40) / Math.max(1, NODES.length - 1));
  return { x: b.L + b.W * (i % 2 ? .24 : .76), y: b.Tp + b.H - 20 - i * step }; }
function mapTop() { const b = mapBox(); return b.portrait && NODES.length ? Math.min(0, nodeXY(NODES.length - 1).y - 90 - b.Tp) : 0; }
function mapScroll(y) { MAPY = clamp(y, mapTop(), 0); }
function mapGo(i, open = true) { MAPFREE = false; if (G.mw || i === G.mapAt) { if (open && !G.mw) openNode(i); return; } const path = []; for (let k = G.mapAt; k !== i; k += Math.sign(i - G.mapAt)) path.push(k); path.push(i); G.mw = { path, k: 0, t0: G.t, open }; }
function openNode(i) { const n = NODES[i]; if (n.k === "start") return; if (n.k === "shop") openOv("shop"); else openOv("node", { i }); }
function mapPos() { if (!G.mw) return { ...nodeXY(G.mapAt), dx: 0 }; const a = nodeXY(G.mw.path[G.mw.k]), b = nodeXY(G.mw.path[G.mw.k + 1]), u = clamp((G.t - G.mw.t0) / .42); return { x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u, dx: b.x - a.x }; }
function stepMap() {
  if (!G.mw) return; if (G.t - G.mw.t0 >= .42) { G.mw.k++; G.mw.t0 = G.t; G.mapAt = G.mw.path[G.mw.k]; if (G.mw.k >= G.mw.path.length - 1) { const o = G.mw.open; G.mw = null; if (o) openNode(G.mapAt); } }
}

// ---------- autoplay (?auto, for checking the game): the autopilot plays the level and answers every overlay
const AQ = []; const queue = (wait, fn) => AQ.push({ wait, fn });
function autoFor(o) {
  if (o.kind === "flash") { queue(.6, flip); queue(.9, () => { if (G.ov === o) { o.got = true; closeOv(); } }); }
  else if (o.kind === "quiz") { queue(1, () => choose(o.src === "daily" ? 0 : o.q.ok)); queue(1.4, () => { if (G.ov === o && o.q.ok !== undefined) closeOv(); }); }
  else if (o.kind === "results") queue(2.4, () => { closeOv(); leaveLevel(); });
  else if (o.kind === "node" && NODES[o.i].k === "mod" && MODS[NODES[o.i].m].open) queue(1, () => { closeOv(); playModule(NODES[o.i].m); });
}
function runAuto() { const a = AQ[0]; if (!a) return; if (a.t0 == null) a.t0 = G.t; if (G.t - a.t0 >= a.wait) { AQ.shift(); a.fn(); } }

