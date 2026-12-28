// Renders every companion of the home page (or the ones named) as a 3D person in six poses, with the page's clock
// stepped by hand so each pose is caught at the same moment on any machine, however slow.
//
//   node scripts/preview_home/check_companions.js [page url] [output folder] [slug,slug,...]
//   e.g. node scripts/preview_home/check_companions.js http://127.0.0.1:8000/ /tmp/poses amahle-ndlovu,kwame-asante
//
// Needs Node and Playwright (npm i playwright, then npx playwright install chromium, unless a Chromium is already
// installed). It writes <slug>-<pose>.png (700 x 470, the companion with its gestures and the hero around it) for each companion.
// On a machine without a graphics card it uses Chromium's software renderer (SwiftShader): slow but faithful.
const { chromium } = require("playwright");
const fs = require("fs");

const URL = process.argv[2] || "http://127.0.0.1:8000/";
const OUT = process.argv[3] || "companion-poses";
const ONLY = (process.argv[4] || "").split(",").filter(Boolean);
const POSES = [            // name, what the page asks for, how long it's held (seconds of the page's clock)
  ["neutral", {}, 0.6],
  ["wave", { g: "wave" }, 1.3],
  ["thumb", { g: "thumb" }, 0.9],
  ["talk", { talk: 0.8 }, 0.8],
  ["blink", { blink: 1, mouth: "grin", brow: 1 }, 0.5],
  ["turn", { yaw: 0.55, pitch: 0.12, eyeX: 0.7 }, 0.9],
];

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const b = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
  const p = await b.newPage({ viewport: { width: 1280, height: 720 } });
  const errs = [];
  p.on("pageerror", (e) => errs.push(e.message));
  p.on("console", (m) => { if (m.type() === "error") errs.push(m.text().slice(0, 200)); });
  // the page's clock, stepped by hand: 20 steps of 50 ms per second (the page takes at most 50 ms a frame)
  await p.addInitScript(() => {
    let now = 0, base = null; const q = [];
    window.requestAnimationFrame = (cb) => { q.push(cb); return q.length; };
    const real = performance.now.bind(performance);
    performance.now = () => (base === null ? real() : base + now);
    window.__run = (sec) => { if (base === null) base = real(); for (let i = 0; i < Math.round(sec * 20); i++) { now += 50; for (const cb of q.splice(0)) cb(base + now); } };
  });
  await p.goto(URL); await p.waitForTimeout(3000);
  await p.evaluate(() => window.__run(4));
  const all = Object.keys((await p.evaluate(() => fetch("companions.json").then((r) => r.json()))).people);
  const who = ONLY.length ? ONLY : all;
  for (const k of who) {
    await p.evaluate((k) => { const S = window.__preview.S; S.pose = null; S.swap = null; window.__preview.swapTo(k); }, k);
    await p.waitForTimeout(2500);                     // their files load in real time
    await p.evaluate(() => window.__run(1.6));        // they turn round to face you
    for (const [name, pz, sec] of POSES) {
      await p.evaluate(([pz, sec]) => {
        const S = window.__preview.S, t0 = window.__preview.now();
        const { g, ...rest } = pz;
        S.pose = { yaw: 0, pitch: 0, roll: 0, eyeX: 0, eyeY: 0, blink: 0, talk: 0, mouth: "smile", brow: 0, gestures: g ? [{ name: g, at: t0, until: t0 + 2.4 }] : [], ...rest };
        S.bubble = null;
        window.__run(sec);
      }, [pz, sec]);
      await p.screenshot({ path: `${OUT}/${k}-${name}.png`, clip: { x: 290, y: 0, width: 700, height: 470 } });
    }
    console.log("done", k);
  }
  console.log(errs.join("\n") || "no errors");
  await b.close();
})();
