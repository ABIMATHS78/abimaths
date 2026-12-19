"""Builds static/game/play.html, the page of Game Mode: run python3 scripts/game/build.py after changing anything here.

It takes the Learning City concept's CSS, level geometry, physics and drawing (concepts/learning-city-game/index.html),
with a few changes made below, and adds the parts in this folder: data.js (the learner's courses and points, from
app/game.py), screens.js (overlays, the map's stops, the perk shop) and run.js (map nodes, the HUD, input, the loop)."""
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
src = (root / "concepts/learning-city-game/index.html").read_text().split("\n")
L = lambda a, b: "\n".join(src[a - 1:b])  # lines a..b, 1-based inclusive
here = Path(__file__).parent

def sub(text, pairs):
    for a, b in pairs:
        assert text.count(a) == 1, a[:70]
        text = text.replace(a, b)
    return text

css = L(5, 115).replace("src: url(inter.woff2)", "src: url(/static/fonts/inter-latin-wght-normal.woff2)")
css += """
.ov small.had { color: var(--muted); font-weight: 600; }
.ov .ans .wait { border-color: var(--brand); }
.spin { width: 34px; height: 34px; margin: 18px auto 0; border-radius: 50%; border: 4px solid #e3e0ef; border-top-color: var(--brand); animation: spin 1s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.perk select { display: block; width: 100%; margin-top: 6px; min-height: 34px; border: 1px solid var(--line); border-radius: 10px; font: 600 13px Inter, sans-serif; background: #fff; color: var(--ink); }
.perk em { display: block; margin-top: 4px; font-size: 12.5px; color: var(--muted); font-style: normal; }
.hud button { pointer-events: auto; cursor: pointer; border: 0; font: 800 13px Inter, sans-serif; color: var(--brand); }
.hud .quit { padding: 9px 14px; }
.wsw { display: flex; gap: 4px; margin-left: 4px; } .wsw button { width: 28px; height: 28px; border-radius: 50%; background: #f0eefb; padding: 0; } .wsw button:disabled { opacity: .35; cursor: default; }
.title .alt { display: inline-flex; align-items: center; text-decoration: none; }
/* a phone's frame, short: the title screen tightens so the button stays on screen */
@media (max-height: 440px) { .title > div { padding: 10px 0; } .title h1 { font-size: 38px; } .title .tag { margin-top: 8px; font-size: 11px; }
  .title .story { margin-top: 6px; font-size: 13px; line-height: 1.45; } .looks { margin-top: 8px; } .lk { width: 30px; height: 30px; } .big { margin-top: 10px; min-height: 44px; font-size: 16px; } }
"""

html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Game Mode · AI Every Time</title>
<style>
""" + css + """
</style>
</head>
<body>
<canvas id="cv"></canvas>
<div class="hud" id="hudL" hidden>
  <button class="pill quit" id="quit" aria-label="Back to the map">✕ Map</button>
  <button class="pill quit xfull" hidden aria-label="Leave full screen">⤡</button>
  <div class="pill"><img id="hcImg" alt=""><div><b id="hcName">with your companion</b><small id="hcWhere"></small></div></div>
  <div class="track"><div class="seg"><div class="bar"><i></i></div><span>LEARN</span></div><div class="seg"><div class="bar"><i></i></div><span>PRACTICE</span></div><div class="seg"><div class="bar"><i></i></div><span>MODULE QUIZ</span></div></div>
  <div class="pill stats"><span class="hearts" id="hearts"></span><span><i class="ic-star"></i><b id="pts">0</b></span><span><i class="ic-card"></i><b id="deck">0</b>/5</span><span class="opt"><svg class="flame" viewBox="0 0 24 24"><path d="M12 2c1 3.6 5.2 5.6 5.2 11.2a5.2 5.2 0 0 1-10.4 0c0-2.7 1.4-4.4 2.7-5.8.2 1.9 1 3.1 2.5 3.7-.6-3.3.1-6.2 0-9.1z"/></svg><b id="streak">0</b></span></div>
</div>
<div class="hud" id="hudM" hidden>
  <div class="pill logo"><img src="/static/icons/logo-256.webp" alt=""><div><b>Learning City</b><small id="worldM"></small></div><span class="wsw"><button id="wPrev" aria-label="Previous world">◀</button><button id="wNext" aria-label="Next world">▶</button></span></div>
  <div class="sp"></div>
  <div class="pill stats"><span><i class="ic-star"></i><b id="ptsM">0</b>&nbsp;points</span><span><svg class="flame" viewBox="0 0 24 24"><path d="M12 2c1 3.6 5.2 5.6 5.2 11.2a5.2 5.2 0 0 1-10.4 0c0-2.7 1.4-4.4 2.7-5.8.2 1.9 1 3.1 2.5 3.7-.6-3.3.1-6.2 0-9.1z"/></svg><b id="daysM">0</b>day streak</span></div>
  <button class="pill quit xfull" hidden aria-label="Leave full screen">⤡ Exit</button>
</div>
<div class="hint" id="hint" hidden></div>
<div class="pad l"><button id="bl" aria-label="Left">◀</button><button id="br" aria-label="Right">▶</button></div>
<div class="pad r"><button id="bj" aria-label="Jump">⤒</button></div>
<div class="ov" id="ov" role="dialog" aria-modal="true"></div>
<div class="toast" id="toast"></div>
<div class="screen title" id="title"><div>
  <h1>Learning<br>City</h1>
  <p class="tag">YOUR COURSES, AS A GAME</p>
  <p class="story" id="story">Getting your courses ready…</p>
  <div class="looks">You:<span id="looks"></span></div>
  <button class="big" id="start" disabled>Loading…</button>
  <a class="alt" id="signin" href="/signin?next=/game" target="_top" hidden>Sign in</a>
</div></div>

<script>
"""

top = (here / "data.js").read_text()
mid = (here / "screens.js").read_text()
mid = sub(mid, [
    ('else if (d.play != null) { closeOv(); if (G.mode === "level") { G.mode = "map"; } playModule(+d.play); }',
     'else if (d.play != null) { closeOv(); if (G.mode === "level") flushSparks(); playModule(+d.play); }'),
    ('pts.replace("+", "+") + (o.f ? " for trying." : "")', 'pts + (o.f ? " for trying." : "")'),
])
consts = "\n".join([src[188], src[228]])  # ICONS, LOOKS
geometry = L(209, 224)
physics = sub(L(393, 484), [
    ('LV.got[i] = G.t; LV.sparks++; addPts(10); pop(s.x, s.y - 10, "+10", "#ff7a45"); }', 'LV.got[i] = G.t; sparkGot(i, s); }'),
    ('q: BOSSQ[B.pool[0]], chosen', 'q: BOSSQ[B.pool[0]], bi: B.pool[0], chosen'),
    ('if (!LV.check && cx > CHECK) { LV.check = CHECK;', 'if (!LV.check && cx > CHECK) { LV.check = CHECK; flushSparks();'),
    ('{ LV.shown = true; LV.stars3 = 0; openOv("results"); LV.stars3 = G.ov.stars; }', '{ LV.shown = true; finish(); }'),
    ('LV.myths++; addPts(30); pop(m.x + 22, GY - 70, "Myth busted! +30", "#00a87e");',
     'LV.myths++; const f = fresh(`myth:${m.i}`, 30); if (f) post({ kind: "myth", i: m.i }); pop(m.x + 22, GY - 70, f ? "Myth busted! +30" : "Myth busted!", "#00a87e");'),
]) + """
// the end of the level: the clear (and its stars) is saved, then the results show what the run earned
function finish() { const acc = LV.right / Math.max(1, LV.right + LV.wrong), st = acc >= .85 ? 3 : acc >= .6 ? 2 : 1; flushSparks(); fresh("clear:0", 100);
  post({ kind: "clear", stars: st }).then(() => { if (G.mode === "level" && !G.ov) openOv("results", { stars: st }); }); }
"""
drawing = sub(L(486, 687), [
    # on a phone the map scrolls (screens.js, MAPY): it follows you unless a finger has moved it
    ('const pts = NODES.map((_, i) => nodeXY(i)), isl',
     '{ const b = mapBox(); if (b.portrait) { const want = clamp(mapPos().y - (b.Tp + b.H * .58), mapTop(), 0); mapScroll(MAPSNAP ? want : MAPFREE ? MAPY : MAPY + (want - MAPY) * .12); } else MAPY = 0; MAPSNAP = false; }\n'
     '  g.save(); g.translate(0, -MAPY);\n  const pts = NODES.map((_, i) => nodeXY(i)), isl'),
    ('g.fillText("MODULE 1 COMPLETE", x, GY - 232);', 'g.fillText(`MODULE ${LVM} COMPLETE`, x, GY - 232);'),
    ('const im = G.comp && IMG[G.comp.slug], bob', 'const im = FACE, bob'),
    ('const b = mapBox(), isles = b.portrait ? [[VW * .82, VH * .2, "WORLD 2", "Generative AI Fundamentals"], [VW * .18, VH * .12, "WORLD 3", "Generative AI at Work"]] : [[VW * .62, 150, "WORLD 2", "Generative AI Fundamentals"], [VW * .86, 205, "WORLD 3", "Generative AI at Work"]];',
     'const b = mapBox(), spots = b.portrait ? [[VW * .82, VH * .2], [VW * .18, VH * .12]] : [[VW * .62, 150], [VW * .86, 205]];\n'
     '  const isles = STATE.worlds.map((w, i) => [i, w]).filter(([i]) => i !== WI).slice(0, 2).map(([i, w], k) => [...spots[k], `WORLD ${i + 1}`, w.title.length > 30 ? w.title.slice(0, 29) + "…" : w.title, i]);\n'
     '  ISLES = [];   // your other courses, out at sea: click one to go there'),
    ('if (VW >= 640) for (const [x, y, w1, w2] of isles) {', 'const drawIsles = () => { if (VW >= 640) for (const [x, y, w1, w2, wi] of isles) { ISLES.push({ x, y, i: wi });'),
    ('g.fillStyle = "#6a6780"; g.fillText(w2, x, y + 60); }', 'g.fillStyle = "#6a6780"; g.fillText(w2, x, y + 60); } };'),
    ('g.strokeStyle = "#c9f3df"; g.lineWidth = isl - 10; path(); g.stroke();', 'g.strokeStyle = "#c9f3df"; g.lineWidth = isl - 10; path(); g.stroke(); drawIsles();'),
    ('for (const [u, s] of [[.3, 1], [.7, -1]])', 'for (const [u, s] of b.portrait ? [[.5, 1], [.5, -1]] : [[.3, 1], [.7, -1]])'),   # on a phone, clear of the stops' names
    ('g.fillStyle = "rgba(28,26,41,.75)"; g.beginPath(); g.roundRect(x - 13, y - 34, 26, 22, 6); g.fill(); g.strokeStyle = "rgba(28,26,41,.75)"; g.lineWidth = 3; g.beginPath(); g.arc(x, y - 34, 7, Math.PI, 0); g.stroke();',
     'g.fillStyle = BOOKC[wi % 6]; g.beginPath(); g.roundRect(x - 15, y - 34, 30, 22, 5); g.fill(); g.fillStyle = "#fff"; g.fillRect(x - 1, y - 32, 2, 18);'),
    ('if (G.cleared[0]) { g.setLineDash([2, 15]); g.strokeStyle = "#ffc23d"; g.beginPath(); g.moveTo(pts[0].x, pts[0].y); g.lineTo(pts[1].x, pts[1].y); g.lineTo(pts[2].x, pts[2].y); g.stroke(); g.setLineDash([]); }',
     '{ let last = -1; NODES.forEach((n, i) => { if (n.k === "mod" && MODS[n.m].cleared) last = i; });   // the way you have come, in gold\n'
     '    if (last > 0) { g.setLineDash([2, 15]); g.strokeStyle = "#ffc23d"; g.beginPath(); for (let i = 0; i <= Math.min(last + 1, pts.length - 1); i++) (i ? g.lineTo(pts[i].x, pts[i].y) : g.moveTo(pts[i].x, pts[i].y)); g.stroke(); g.setLineDash([]); } }'),
    ('{ const x = b.portrait ? VW / 2 : VW * .22, y = b.portrait ? VH - 40 : 128; g.fillStyle = "#fff"; g.shadowColor = "rgba(40,30,110,.16)"; g.shadowBlur = 18; g.beginPath(); g.roundRect(x - 150, y - 30, 300, 58, 18); g.fill(); g.shadowBlur = 0;',
     '{ let fs = 19; g.font = `900 ${fs}px Inter, sans-serif`; while (fs > 12 && g.measureText(WORLD.title).width > Math.min(420, VW - 72)) g.font = `900 ${--fs}px Inter, sans-serif`;\n'
     '    const bw = Math.min(VW - 32, Math.max(300, g.measureText(WORLD.title).width + 40)), x = b.portrait ? VW / 2 : Math.max(VW * .22, bw / 2 + 16), y = b.portrait ? VH - 40 : 128;\n'
     '    g.fillStyle = "#fff"; g.shadowColor = "rgba(40,30,110,.16)"; g.shadowBlur = 18; g.beginPath(); g.roundRect(x - bw / 2, y - 30, bw, 58, 18); g.fill(); g.shadowBlur = 0;'),
    ('g.fillText("WORLD 1 · BEGINNER", x, y - 10); g.fillStyle = "#1c1a29"; g.font = "900 19px Inter, sans-serif"; g.fillText("AI for Everyone", x, y + 13); }',
     'g.fillText(`WORLD ${WI + 1} · ${WORLD.level.toUpperCase()}`, x, y - 10); g.fillStyle = "#1c1a29"; g.font = `900 ${fs}px Inter, sans-serif`; g.fillText(WORLD.title, x, y + 13); }'),
])
# you and your companion go on the map (which scrolls), then the world's banner over it all, where it stays
i, j = drawing.index("  // banner\n"), drawing.index("  // you and your companion\n"); k = drawing.index("\n}", j)
drawing = drawing[:i] + drawing[j:k] + "\n  g.restore();\n" + drawing[i:j].rstrip("\n") + drawing[k:]
# the banner: the world and its course, whose title goes onto two lines when one would be too small to read
i = drawing.index("  // banner\n"); k = drawing.index("\n}", i)
drawing = drawing[:i] + """  // banner: the world and its course, whose title goes onto two lines when one would be too small to read
  { const max = Math.min(420, VW - 72), tw = (t) => g.measureText(t).width; let fs = 19, lines = [WORLD.title];
    const set = () => { g.font = `900 ${fs}px Inter, sans-serif`; }; set();
    while (fs > 15 && tw(WORLD.title) > max) { fs--; set(); }
    if (tw(WORLD.title) > max) { const w = WORLD.title.split(" "); let n = w.length - 1; while (n > 1 && tw(w.slice(0, n).join(" ")) > max) n--;
      lines = [w.slice(0, n).join(" "), w.slice(n).join(" ")]; while (fs > 13 && lines.some((l) => tw(l) > max)) { fs--; set(); }
      let t = lines[1]; if (tw(t) > max) { while (t.length > 1 && tw(t + "…") > max) t = t.slice(0, -1); lines[1] = t.trimEnd() + "…"; } }
    const lh = fs + 5, up = (lines.length - 1) * lh, bw = Math.min(VW - 32, Math.max(300, Math.max(...lines.map(tw)) + 40)), x = b.portrait ? VW / 2 : Math.max(VW * .22, bw / 2 + 16), y = b.portrait ? VH - 40 : 128 + up;
    g.fillStyle = "#fff"; g.shadowColor = "rgba(40,30,110,.16)"; g.shadowBlur = 18; g.beginPath(); g.roundRect(x - bw / 2, y - 30 - up, bw, 58 + up, 18); g.fill(); g.shadowBlur = 0;
    g.textAlign = "center"; g.fillStyle = "#5b4cdb"; g.font = "900 11px Inter, sans-serif"; g.fillText(`WORLD ${WI + 1} · ${WORLD.level.toUpperCase()}`, x, y - 10 - up);
    g.fillStyle = "#1c1a29"; set(); lines.forEach((l, n) => g.fillText(l, x, y + 13 - up + n * lh)); }""" + drawing[k:]
end = (here / "run.js").read_text()
header = ("// Learning City, Game Mode (app/game.py serves its data). Built from the concept in concepts/learning-city-game/\n"
          "// by scripts/game/build.py: edit the parts there, not this file.\n")
out = html + header + top + "\n" + consts + "\n\n// ---------- the level, left to right: LEARN, then PRACTICE, then the MODULE QUIZ\n" + geometry.split("\n", 1)[1] + "\n\n" + mid + physics + "\n" + drawing + "\n\n" + end + "</script>\n</body>\n</html>\n"
(root / "static/game/play.html").write_text(out)
print(len(out))
