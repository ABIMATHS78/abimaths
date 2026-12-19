function mapNode(n, i, p) {
  const m = n.k === "mod" ? MODS[n.m] : null, cleared = m && m.cleared, locked = m && !m.open, open = m && m.open && !cleared, r = n.k === "cert" ? 32 : 26;
  const col = n.k === "start" ? "#ffffff" : n.k === "daily" ? "#ffc23d" : n.k === "shop" ? "#ff7a45" : n.k === "cert" ? "#9e0c0c" : n.k === "project" ? "#b3abe6" : cleared ? "#00a87e" : locked ? "#b3abe6" : "#5b4cdb";
  if (open) { const u = (G.t * .9) % 1; g.strokeStyle = `rgba(91,76,219,${1 - u})`; g.lineWidth = 4; g.beginPath(); g.arc(p.x, p.y, r + 6 + u * 18, 0, 7); g.stroke(); }
  g.fillStyle = "rgba(40,30,110,.18)"; g.beginPath(); g.ellipse(p.x, p.y + r * .8, r, r * .35, 0, 0, 7); g.fill();
  g.fillStyle = col; g.beginPath(); g.arc(p.x, p.y, r, 0, 7); g.fill(); g.strokeStyle = "#fff"; g.lineWidth = 4; g.stroke();
  g.fillStyle = n.k === "start" ? "#5b4cdb" : "#fff"; g.strokeStyle = g.fillStyle; g.textAlign = "center"; g.lineWidth = 2.5;
  if (m) { g.font = "900 15px Inter, sans-serif"; g.fillText(`${WI + 1}-${n.m + 1}`, p.x, p.y + 5); }
  else if (n.k === "start") { g.beginPath(); g.moveTo(p.x - 12, p.y - 1); g.lineTo(p.x, p.y - 12); g.lineTo(p.x + 12, p.y - 1); g.fill(); g.fillRect(p.x - 8, p.y - 2, 16, 12); }
  else if (n.k === "daily") { g.beginPath(); g.moveTo(p.x, p.y - 14); g.quadraticCurveTo(p.x + 13, p.y - 2, p.x + 8, p.y + 9); g.quadraticCurveTo(p.x, p.y + 15, p.x - 8, p.y + 9); g.quadraticCurveTo(p.x - 12, p.y, p.x - 3, p.y - 6); g.quadraticCurveTo(p.x - 1, p.y - 1, p.x + 2, p.y); g.quadraticCurveTo(p.x + 3, p.y - 7, p.x, p.y - 14); g.fill(); }
  else if (n.k === "shop") { g.fillRect(p.x - 11, p.y - 5, 22, 16); g.beginPath(); g.arc(p.x, p.y - 5, 6, Math.PI, 0); g.stroke(); }
  else if (n.k === "project") { g.fillRect(p.x - 9, p.y - 12, 18, 24); g.fillStyle = "#b3abe6"; for (let k = 0; k < 3; k++) g.fillRect(p.x - 5, p.y - 6 + k * 6, 10, 2.5); }
  else if (n.k === "cert") { g.beginPath(); g.arc(p.x, p.y - 4, 11, 0, 7); g.fill(); g.beginPath(); g.moveTo(p.x - 8, p.y + 4); g.lineTo(p.x - 11, p.y + 18); g.lineTo(p.x - 4, p.y + 13); g.lineTo(p.x, p.y + 6); g.moveTo(p.x + 8, p.y + 4); g.lineTo(p.x + 11, p.y + 18); g.lineTo(p.x + 4, p.y + 13); g.lineTo(p.x, p.y + 6); g.fill(); g.fillStyle = "#9e0c0c"; g.beginPath(); g.arc(p.x, p.y - 4, 6, 0, 7); g.fill(); }
  if (locked) { const lx = p.x + r * .72, ly = p.y - r * .72; g.fillStyle = "#1c1a29"; g.beginPath(); g.arc(lx, ly, 11, 0, 7); g.fill(); g.fillStyle = "#fff"; g.fillRect(lx - 5, ly - 2, 10, 7); g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.arc(lx, ly - 2, 3.5, Math.PI, 0); g.stroke(); }
  if (m && m.perk) { g.fillStyle = "#2f8fdd"; g.beginPath(); g.roundRect(p.x - 26, p.y - r - 26, 52, 18, 9); g.fill(); g.fillStyle = "#fff"; g.font = "900 10px Inter, sans-serif"; g.fillText("7 DAYS", p.x, p.y - r - 13); }
  g.fillStyle = "#1c1a29"; g.font = "900 11px Inter, sans-serif"; g.fillText(n.name, p.x, p.y + r + 20);
  const sub = m && !cleared ? (locked ? "LOCKED" : m.free ? "FREE · PLAY" : "PLAY") : "";
  if (sub) { g.fillStyle = locked ? "#6a6780" : "#00a87e"; g.font = "800 10px Inter, sans-serif"; g.fillText(sub, p.x, p.y + r + 34); }
  if (cleared) { g.font = "16px Inter, sans-serif"; for (let s = 0; s < 3; s++) { g.fillStyle = s < (m.stars || 1) ? "#ffc23d" : "#e3e0ef"; g.fillText("★", p.x - 18 + s * 18, p.y + r + 36); } }
}

// ---------- HUD and overlays, every frame
const HEART = '<svg viewBox="0 0 24 24"><path d="M12 21s-7.5-4.6-9.6-9.3C.9 8.3 3 4.5 6.7 4.5c2.1 0 3.6 1.1 4.3 2.4.7-1.3 2.2-2.4 4.3-2.4 3.7 0 5.8 3.8 4.3 7.2C19.5 16.4 12 21 12 21z"/></svg>';
$("#hearts").innerHTML = HEART.repeat(3);
function hud() {
  const lv = G.mode === "level", mp = G.mode === "map";
  $("#hudL").hidden = !lv; $("#hudM").hidden = !mp; $("#hint").hidden = !(lv || mp) || G.auto;
  if (lv) { if (G.comp && $("#hcImg").dataset.s !== G.comp.avatar) { $("#hcImg").src = G.comp.avatar; $("#hcImg").dataset.s = G.comp.avatar; $("#hcName").textContent = `with ${first(G.comp)}`; }
    $("#hcWhere").textContent = `${WORLD.title.toUpperCase()} · ${WI + 1}-${LVM}`;
    const x = P.x + P.w / 2; document.querySelectorAll(".seg").forEach((s, i) => { const [a, b] = SEGS[i]; s.querySelector("i").style.width = `${clamp((x - a) / (b - a)) * 100}%`; s.classList.toggle("now", x >= a && x < b); });
    document.querySelectorAll("#hearts svg").forEach((h, i) => h.classList.toggle("off", i >= LV.hearts));
    $("#pts").textContent = G.pts; $("#deck").textContent = LV.cards; $("#streak").textContent = G.streak;
    $("#hint").innerHTML = "<kbd>←</kbd><kbd>→</kbd> run · <kbd>Space</kbd> jump · hit blocks from below · land on myths"; }
  if (mp) { $("#ptsM").textContent = G.pts; $("#daysM").textContent = G.days; $("#worldM").textContent = `WORLD ${WI + 1} OF ${STATE.worlds.length} · ${WORLD.title.toUpperCase()}`;
    $("#wPrev").hidden = $("#wNext").hidden = STATE.worlds.length < 2; $("#wPrev").disabled = WI === 0; $("#wNext").disabled = WI === STATE.worlds.length - 1;
    $("#hint").innerHTML = "<kbd>←</kbd><kbd>→</kbd> walk · <kbd>Enter</kbd> open a stop · or click a stop"; }
  const o = G.ov ? eo((G.t - G.ovAt) / .3) : 1 - eo((G.t - G.ovAt) / .2); ov.style.opacity = o.toFixed(3); ov.style.transform = `translate(-50%, -50%) scale(${(.92 + .08 * (G.ov ? back((G.t - G.ovAt) / .35) : o)).toFixed(3)})`;
  if (G.ov && G.ov.kind === "flash") { const f = $("#fcin"); if (f) { const u = eo((G.t - G.ov.flipAt) / .5), a = G.ov.side ? 180 * u : 180 * (1 - u); f.style.transform = `rotateY(${G.ov.flipAt < 0 ? 0 : a}deg)`; } }
  if (G.ov && G.ov.kind === "results") ov.querySelectorAll(".tally > div").forEach((d, i) => { const u = (G.t - G.ovAt - .4 - i * .3) / .35; d.style.opacity = clamp(u).toFixed(2); const v = d.querySelector("[data-v]"); v.textContent = Math.round(+v.dataset.v * eo(u * .6)); });
  const tu = G.t - toastAt; $("#toast").style.opacity = (clamp(tu / .2) * clamp((2.4 - tu) / .3)).toFixed(2);
}

// ---------- input
const KEYS = { ArrowLeft: "l", KeyA: "l", ArrowRight: "r", KeyD: "r", Space: "j", KeyW: "j", KeyZ: "j", ArrowUp: "j" };
const stopAuto = () => { G.auto = false; AQ.length = 0; };
addEventListener("keydown", (e) => {
  if (e.target.closest && e.target.closest("select")) return;
  stopAuto();
  if (G.ov) { const o = G.ov;
    if (o.kind === "quiz" && /^(Digit|Numpad)[123]$/.test(e.code)) choose(+e.code.slice(-1) - 1);
    else if (e.code === "Enter" || e.code === "Space") { e.preventDefault(); if (o.kind === "quiz") { if (o.chosen >= 0 && o.q.ok !== undefined) closeOv(); } else if (o.kind === "flash") { if (o.seen && e.code === "Enter") { o.got = true; closeOv(); } else flip(); } else { const p = ov.querySelector(".go"); if (p) p.click(); } }
    else if (e.code === "Escape" && /^(node|shop|note|wait)$/.test(o.kind)) closeOv();
    return; }
  if (G.mode === "title" && e.code === "Enter") { $("#start").click(); return; }
  if (G.mode === "map") { if (/Arrow(Right|Down)/.test(e.code)) mapGo(Math.min(NODES.length - 1, G.mapAt + 1), false); else if (/Arrow(Left|Up)/.test(e.code)) mapGo(Math.max(0, G.mapAt - 1), false); else if (e.code === "Enter" || e.code === "Space") { e.preventDefault(); openNode(G.mapAt); } return; }
  if (G.mode === "level") { if (e.code === "Escape") { leaveLevel(); return; } const k = KEYS[e.code]; if (!k) return; e.preventDefault(); G.keys[k] = true; }
});
addEventListener("keyup", (e) => { const k = KEYS[e.code]; if (k) G.keys[k] = false; });
addEventListener("blur", () => { G.keys = {}; });
const hold = (id, k) => { const b = $(id); b.addEventListener("pointerdown", (e) => { e.preventDefault(); stopAuto(); G.keys[k] = true; }); for (const ev of ["pointerup", "pointerleave", "pointercancel"]) b.addEventListener(ev, () => { G.keys[k] = false; }); };
hold("#bl", "l"); hold("#br", "r"); hold("#bj", "j");
// the map: a tap walks to the stop (or the island) under it; on a phone a drag scrolls the map, as does a wheel
let touch = null;
cv.addEventListener("pointerdown", (e) => { if (G.mode !== "map" || G.ov) return; stopAuto(); touch = { y: e.clientY, at: MAPY, moved: false, id: e.pointerId }; });
cv.addEventListener("pointermove", (e) => { if (!touch || touch.id !== e.pointerId || G.mode !== "map" || !mapBox().portrait) return;
  if (!touch.moved && Math.abs(e.clientY - touch.y) < 8) return;
  if (!touch.moved) { touch.moved = true; try { cv.setPointerCapture(e.pointerId); } catch { /* only for dragging off the canvas */ } }
  MAPFREE = true; mapScroll(touch.at - (e.clientY - touch.y)); });
cv.addEventListener("pointerup", (e) => { const t = touch; touch = null; if (!t || t.moved || G.mode !== "map" || G.ov) return;
  const x = e.clientX, y = e.clientY + MAPY;   // where on the map, scrolled or not
  const isle = ISLES.find((s) => Math.hypot(s.x - x, s.y - y) < 80); if (isle) { switchWorld(isle.i); return; }
  let best = -1, bd = 60; NODES.forEach((_, i) => { const p = nodeXY(i), d = Math.hypot(p.x - x, p.y - y); if (d < bd) { bd = d; best = i; } }); if (best >= 0) mapGo(best, true); });
cv.addEventListener("pointercancel", () => { touch = null; });
cv.addEventListener("wheel", (e) => { if (G.mode !== "map" || G.ov || !mapBox().portrait) return; e.preventDefault(); MAPFREE = true; mapScroll(MAPY + e.deltaY); }, { passive: false });
$("#quit").addEventListener("click", () => { if (G.mode === "level" && !G.wipe) leaveLevel(); });
$("#wPrev").addEventListener("click", () => switchWorld(WI - 1)); $("#wNext").addEventListener("click", () => switchWorld(WI + 1));
// full screen is the site's page's (static/app.js, viewGame): it says when it's on, and this asks it to stop
addEventListener("message", (e) => { if (e.origin !== location.origin || !e.data || e.data.aietGame !== "full") return; document.querySelectorAll(".xfull").forEach((x) => { x.hidden = !e.data.on; }); });
document.querySelectorAll(".xfull").forEach((x) => x.addEventListener("click", () => { if (parent !== window) parent.postMessage({ aietGame: "exit" }, location.origin); }));

// ---------- run
function update(dt) {
  G.t += dt; if (G.auto) runAuto();
  if (G.sayQ.length && (!G.say || G.t - G.say.at > Math.min(G.say.dur, 2.2))) G.say = { ...G.sayQ.shift(), at: G.t };
  if (G.wipe && !G.wipe.done && G.t - G.wipe.at >= .45) { G.wipe.done = true; G.wipe.fn(); }
  if (G.wipe && G.t - G.wipe.at > .95) G.wipe = null;
  if (G.pend && G.t >= G.pend.at) { const p = G.pend; G.pend = null; openOv(p.kind, p.data); }
  if (G.mode === "level" && !G.ov && !G.pend && !(G.wipe && !G.wipe.done)) { stepLevel(dt); }
  if (G.mode === "level") { const tx = P.x + P.w / 2 - P.face * 46, ty = P.y - 34; F.x += (tx - F.x) * Math.min(1, dt * 5); F.y += (ty - F.y) * Math.min(1, dt * 5); }
  if (G.mode === "map") stepMap();
}
let acc = 0;
function advance(dt) { acc += Math.min(.1, dt); while (acc >= 1 / 120) { update(1 / 120); acc -= 1 / 120; } }
function frame() {
  g.setTransform(DPR, 0, 0, DPR, 0, 0);
  if (G.mode === "map") drawMap(); else drawLevel();
  if (G.wipe) { const u = (G.t - G.wipe.at) / .9, R0 = Math.hypot(VW, VH), r = u < .5 ? (1 - eo(u * 2)) * R0 : eo((u - .5) * 2) * R0;
    g.setTransform(DPR, 0, 0, DPR, 0, 0); g.fillStyle = "#5b4cdb"; g.beginPath(); g.rect(0, 0, VW, VH); g.moveTo(VW / 2 + Math.max(0, r), VH / 2); g.arc(VW / 2, VH / 2, Math.max(0, r), 0, Math.PI * 2, true); g.fill("evenodd"); }
  hud();
}
resetLevel(); CAM = 0;
// the title shows over the first level's background while the learner's courses load
FLASH = Array(5).fill(["", ""]); MYTHS = Array(4).fill(["", ""]);
(async () => {
  try { await load(false);
    $("#story").textContent = `Learn with ${G.comp.name}: collect flashcards, answer quiz blocks, bust myths and clear each module's quiz. Every module of your courses is a level, and the points you earn buy perks.`;
    $("#start").disabled = false; $("#start").textContent = `Play with ${first(G.comp)}`;
    if (G.auto) setTimeout(() => $("#start").click(), 300); }
  catch (e) { $("#story").textContent = e.status === 401 ? "Sign in to play Game Mode." : e.message; $("#start").hidden = true;
    if (e.status === 401) { $("#signin").hidden = false; } }
})();
window.__state = () => ({ mode: G.mode, ov: G.ov && G.ov.kind, x: Math.round(P.x / T * 10) / 10, pts: G.pts, lvpts: LV.pts, cards: LV.cards, right: LV.right, wrong: LV.wrong, myths: LV.myths, sparks: LV.sparks, hp: B.hp, hearts: LV.hearts, world: WORLD && WORLD.slug, m: LVM, mapAt: G.mapAt, mapY: Math.round(MAPY), auto: G.auto });
window.__go = { mapGo, playModule, openNode, switchWorld, leaveLevel, nodeXY, closeOv };
let prev = performance.now();
const loop = (now) => { const dt = (now - prev) / 1000; prev = now; advance(dt); frame(); requestAnimationFrame(loop); };
requestAnimationFrame(loop);
}
