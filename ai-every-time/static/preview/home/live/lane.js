// Game Mode, running along the foot of the hero: the learner from Learning City (static/game/play.html) runs across
// the page, jumping book stacks and catching sparks, with their companion (the one chosen above) flying after them,
// and a bubbling balloon that takes the visitor into Game Mode. The figures are drawn the way the game draws them.
const stage = document.getElementById("stage");
const cv = document.getElementById("lane"), g = cv.getContext("2d");
const balloon = document.getElementById("gameBalloon");
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));

// The lane's size in stage pixels, for each layout (index.html places it): its width, height and where the ground is.
const LANES = { d: { w: 1280, h: 150, ground: 142, k: 0.92, speed: 150, books: [300, 700, 1090], above: false },
                m: { w: 390, h: 150, ground: 140, k: 0.86, speed: 82, books: [120, 290], above: true } };
const LOOK = ["#a9714b", "#1c1a29"];   // skin and hair: one of the game's looks
const BOOKC = ["#ff7a45", "#5b4cdb", "#00a87e", "#2f8fdd", "#ff5fa2", "#ffc23d"];
let sd = 9; const R = () => ((sd = (sd * 16807) % 2147483647) / 2147483647);
const CITY = [0, 1].map((l) => { const o = []; let x = 0; while (x < 3000) { const w = 40 + R() * 70, h = (l ? 46 : 70) + R() * 50; o.push([x, w, h, R() < .3]); x += w + 8 + R() * 30; } return o; });

let mode = "d", L = LANES.d, px = 1;
const P = { x: -60, y: 0, vy: 0, on: true, run: 0, squash: 0 };   // the runner: x along the lane, y above the ground
const F = { x: -120, y: -40 };                                       // the companion, following
let t = 0, pause = 0, sparks = [], pops = [];
const faces = {};
const faceOf = () => {
  const k = document.querySelector("#strip .face.on")?.dataset.k || "amahle-ndlovu";
  if (!faces[k]) { faces[k] = new Image(); faces[k].src = `faces/${k}.webp`; }
  return faces[k];
};
const newSparks = () => { sparks = L.books.map((b) => ({ x: b + 60, y: -86, got: 0 })).concat([{ x: L.w * 0.5, y: -60, got: 0 }]); };

let sizedFor = "";
function size() {
  mode = stage.classList.contains("m") ? "m" : "d"; L = LANES[mode];
  const width = stage.getBoundingClientRect().width;
  sizedFor = mode + width;
  const scale = width / L.w || 1;
  px = Math.min(2, devicePixelRatio || 1) * scale;
  cv.width = Math.round(L.w * px); cv.height = Math.round(L.h * px);
}

function star(x, y, r) { g.beginPath(); for (let i = 0; i < 8; i++) { const a = i * Math.PI / 4, rr = i % 2 ? r * .38 : r; g.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr); } g.closePath(); g.fill(); }

// The learner, as the game draws them (play.html's you()).
function you(x, y, k, run, on, squash) {
  const [skin, hair] = LOOK; g.save(); g.translate(x, y); g.scale(k, k);
  if (on) { g.fillStyle = "rgba(60,40,160,.2)"; g.beginPath(); g.ellipse(0, 0, 17, 5, 0, 0, 7); g.fill(); }
  const l = on ? run : .7; g.strokeStyle = "#2a2550"; g.lineWidth = 6.5; g.lineCap = "round"; g.beginPath(); g.moveTo(-5, -17); g.lineTo(-5 + l * 7, -5); g.moveTo(5, -17); g.lineTo(5 - l * 7, -5); g.stroke();
  for (const fx of [-5 + l * 7, 5 - l * 7]) { g.fillStyle = "#fff"; g.beginPath(); g.roundRect(fx - 4, -6, 12, 6, 3); g.fill(); g.fillStyle = "#ff7a45"; g.fillRect(fx - 1, -4, 6, 2); }
  const sq = on ? clamp(squash, -1, 1) * .14 : -.08; g.scale(1 + sq, 1 - sq);
  g.fillStyle = "#ff7a45"; g.beginPath(); g.roundRect(-20, -39, 11, 21, 5); g.fill(); g.fillStyle = "#e8622d"; g.fillRect(-19, -30, 9, 3);
  g.fillStyle = "#5b4cdb"; g.beginPath(); g.roundRect(-12, -38, 25, 23, [10, 10, 6, 6]); g.fill();
  g.strokeStyle = "#e8622d"; g.lineWidth = 3; g.beginPath(); g.moveTo(-9, -37); g.lineTo(-5, -18); g.stroke();
  g.fillStyle = "#fff"; g.beginPath(); g.arc(5, -27, 4.6, 0, 7); g.fill(); g.strokeStyle = "#9e0c0c"; g.lineWidth = 1.4; g.beginPath(); g.moveTo(5, -27); g.lineTo(5, -30.5); g.moveTo(5, -27); g.lineTo(7.5, -26); g.stroke();
  g.fillStyle = "#7d6dff"; g.save(); g.translate(0, -33); g.rotate(on ? -run * .7 : -1.1); g.beginPath(); g.roundRect(-3.5, 0, 7, 15, 3.5); g.fill(); g.fillStyle = skin; g.beginPath(); g.arc(0, 15, 3.4, 0, 7); g.fill(); g.restore();
  g.fillStyle = skin; g.beginPath(); g.arc(1, -47, 12, 0, 7); g.fill();
  g.fillStyle = hair; g.beginPath(); g.arc(0, -49, 12.6, Math.PI * .92, Math.PI * 2.06); g.fill(); g.beginPath(); g.ellipse(-8, -46, 5.5, 9, .25, 0, 7); g.fill(); g.beginPath(); g.ellipse(7, -57, 7, 3.5, .35, 0, 7); g.fill();
  const blink = (t % 3.4) < .12; g.fillStyle = "#1c1a29"; g.beginPath(); g.ellipse(6.5, -47, 1.9, blink ? .4 : 2.7, 0, 0, 7); g.fill();
  g.fillStyle = "rgba(255,122,69,.45)"; g.beginPath(); g.ellipse(4, -42, 3, 1.8, 0, 0, 7); g.fill();
  g.strokeStyle = "#1c1a29"; g.lineWidth = 1.6; g.beginPath(); g.arc(8.5, -43.5, 2.6, .3, 1.7); g.stroke();
  g.restore();
}
// Their companion, as the game draws it (play.html's companion()): the chosen companion's face, glowing, stars around it.
function companion(x, y, k) {
  const im = faceOf(); y += Math.sin(t * 3) * 4 * k;
  for (let i = 0; i < 4; i++) { const a = t * 2 + i * 1.57; g.fillStyle = "rgba(255,194,61,.7)"; star(x + Math.cos(a) * 30 * k, y + Math.sin(a) * 30 * k, 3.5 * k); }
  g.fillStyle = "rgba(255,194,61,.3)"; g.beginPath(); g.arc(x, y, 30 * k, 0, 7); g.fill();
  g.save(); g.beginPath(); g.arc(x, y, 21 * k, 0, 7); g.fillStyle = "#fff"; g.fill(); g.clip(); if (im.complete && im.naturalWidth) g.drawImage(im, x - 21 * k, y - 21 * k, 42 * k, 42 * k); g.restore();
  g.strokeStyle = "#fff"; g.lineWidth = 3.5 * k; g.beginPath(); g.arc(x, y, 22 * k, 0, 7); g.stroke(); g.strokeStyle = "#ffc23d"; g.lineWidth = 2 * k; g.beginPath(); g.arc(x, y, 25 * k, 0, 7); g.stroke();
}

function step(dt) {
  t += dt;
  if (pause > 0) { pause -= dt; return; }
  const k = L.k;
  P.x += L.speed * dt; P.run += L.speed * dt;
  // jump the book stacks just ahead
  if (P.on && L.books.some((b) => b - P.x > 18 && b - P.x < 34)) { P.vy = -330; P.on = false; P.squash = -1; }
  if (!P.on) { P.vy += 900 * dt; P.y += P.vy * dt; if (P.y >= 0) { P.y = 0; P.vy = 0; P.on = true; P.squash = 1; } }
  P.squash *= Math.pow(0.002, dt);
  for (const s of sparks) if (!s.got && Math.abs(s.x - P.x) < 18 * k && Math.abs(s.y - (P.y - 30 * k)) < 46 * k) { s.got = t; pops.push({ x: s.x, y: s.y, at: t }); }
  // the companion trails behind and a little above, easing after them like in the game
  const tx = P.x - 52 * k, ty = P.y - 40 * k;
  F.x += (tx - F.x) * Math.min(1, dt * 5); F.y += (ty - F.y) * Math.min(1, dt * 5);
  if (P.x > L.w + 140) { P.x = -60; F.x = -130; P.y = 0; pause = 1.2; newSparks(); }
}

function draw() {
  g.setTransform(px, 0, 0, px, 0, 0); g.clearRect(0, 0, L.w, L.h);
  const G = L.ground, k = L.k;
  // the city behind, drifting slowly, fading up into the page
  CITY.forEach((row, li) => {
    const f = li ? 14 : 7, col = li ? "rgba(184,174,242,.55)" : "rgba(220,214,251,.6)";
    row.forEach(([x, w, h, roof]) => {
      const bx = ((x - t * f) % 3000 + 3000) % 3000 - 120; if (bx > L.w + 20) return;
      const hh = h * (mode === "m" ? .8 : 1);
      g.fillStyle = col; g.beginPath(); g.roundRect(bx, G - hh, w, hh, [roof ? 14 : 4, roof ? 14 : 4, 0, 0]); g.fill();
      if (li) for (let wy = G - hh + 12; wy < G - 12; wy += 18) for (let wx = bx + 8; wx < bx + w - 10; wx += 15) { g.fillStyle = "rgba(255,255,255,.4)"; g.fillRect(wx, wy, 5, 7); }
    });
  });
  const fade = g.createLinearGradient(0, 0, 0, G - 40); fade.addColorStop(0, "rgba(255,255,255,1)"); fade.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = fade; g.fillRect(0, 0, L.w, G - 40);
  // the ground, as in the game
  g.fillStyle = "#cfc7f7"; g.fillRect(0, G, L.w, L.h - G);
  g.fillStyle = "#34c99a"; g.beginPath(); g.roundRect(0, G - 4, L.w, 12, 6); g.fill(); g.fillStyle = "#7fe3c2"; g.fillRect(6, G - 1, L.w - 12, 3);
  // book stacks
  L.books.forEach((bx, j) => { for (let s = 0; s < 2; s++) { const c = BOOKC[(j * 3 + s) % 6], by = G - 4 - (s + 1) * 15 * k;
    g.fillStyle = c; g.beginPath(); g.roundRect(bx - 18 * k + s * 3, by, 36 * k, 14 * k, 4); g.fill(); g.fillStyle = "#fff"; g.fillRect(bx + 10 * k + s * 3, by + 3 * k, 4 * k, 8 * k); } });
  // sparks to catch
  sparks.forEach((s, i) => { if (s.got && t - s.got > .4) return; const u = s.got ? (t - s.got) / .4 : 0, y = G + s.y * k + Math.sin(t * 3 + i) * 3 - u * 24;
    g.save(); g.translate(s.x, y); g.rotate(t * 1.5 + i); g.globalAlpha = 1 - u; g.fillStyle = "rgba(255,122,69,.25)"; g.beginPath(); g.arc(0, 0, 13 * k, 0, 7); g.fill(); g.fillStyle = "#ff7a45"; star(0, 0, 9 * k); g.fillStyle = "#ffd0b8"; star(0, 0, 3.4 * k); g.restore(); });
  companion(F.x, G + F.y - 22 * k, k * .82);
  you(P.x, G - 2 + P.y, k, Math.sin(P.run / 9), P.on, P.squash);
  pops = pops.filter((p) => t - p.at < 1.1); pops.forEach((p) => { const u = (t - p.at) / 1.1; g.globalAlpha = clamp((1 - u) * 2); g.font = "800 15px Inter, sans-serif"; g.textAlign = "center";
    g.lineWidth = 5; g.strokeStyle = "#fff"; g.strokeText("+10", p.x, G + p.y * k - 10 - u * 34); g.fillStyle = "#ff7a45"; g.fillText("+10", p.x, G + p.y * k - 10 - u * 34); g.globalAlpha = 1; });
  // the balloon goes with them: just in front on a wide screen, just above on a phone, always on the screen
  const bw = balloon.offsetWidth, bh = balloon.offsetHeight, top = parseFloat(getComputedStyle(cv).top) || 0;
  let bx, by;
  if (L.above) { bx = clamp(P.x - bw / 2 + 10, 8, L.w - bw - 8); by = top + G - 78 * k - bh + Math.min(0, P.y); }
  else { bx = clamp(P.x + 26 * k, 8, L.w - bw - 8); by = top + G - 30 * k - bh / 2 + P.y * .25; }
  balloon.style.transform = `translate(${bx.toFixed(1)}px, ${by.toFixed(1)}px)`;
  balloon.classList.toggle("away", P.x < -20 || P.x > L.w + 40);
}

let last = 0, raf = 0, onScreen = true;
const frame = (ms) => {
  raf = 0;
  // the page picks its layout (wide or phone) after this starts, and again when the window changes
  if (sizedFor !== mode + stage.getBoundingClientRect().width || !stage.classList.contains(mode)) { size(); P.x = Math.min(P.x, L.w + 100); }
  const dt = Math.min(0.05, (ms - (last || ms)) / 1000); last = ms;
  if (!REDUCED) step(dt);
  draw();
  if (!REDUCED && onScreen && !document.hidden) raf = requestAnimationFrame(frame);
};
const go = () => { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } };
new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; if (onScreen) go(); }).observe(cv);
document.addEventListener("visibilitychange", () => { if (!document.hidden) go(); });
// The stage changes layout (wide or phone) and scale with the window.
addEventListener("resize", () => requestAnimationFrame(() => { size(); go(); }));
size(); newSparks();
if (REDUCED) { P.x = L.w * 0.3; F.x = P.x - 60; requestAnimationFrame(frame); } else go();
