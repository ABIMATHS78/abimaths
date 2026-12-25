// Records a short demo of the home page's 3D companions, frame by frame (the page's clock stepped by hand, 30 frames
// a second), so the video is smooth however slow the machine is.
//
//   node scripts/preview_home/record_demo.js [page url] [frames folder]
//   ffmpeg -framerate 30 -i <frames folder>/f%05d.png -vf format=yuv420p -c:v libx264 -crf 22 demo.mp4
//
// Needs Node and Playwright, as check_companions.js. Amahle says hello and follows the cursor, then Kwame and Amiraa.
const { chromium } = require("playwright");
const fs = require("fs");

const URL = process.argv[2] || "http://127.0.0.1:8000/";
const OUT = process.argv[3] || "demo-frames";
const FPS = 30;

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const b = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
  const p = await b.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  await p.addInitScript(() => {
    let now = 0, base = null; const q = [];
    window.requestAnimationFrame = (cb) => { q.push(cb); return q.length; };
    window.cancelAnimationFrame = () => {};
    const real = performance.now.bind(performance);
    performance.now = () => (base === null ? real() : base + now);
    window.__step = (ms) => { if (base === null) base = real(); now += ms; for (const cb of q.splice(0)) cb(base + now); };
  });
  await p.goto(URL, { waitUntil: "load" });
  await p.waitForTimeout(6000);   // the 3D people load in real time
  let n = 0;
  const shot = () => p.screenshot({ path: `${OUT}/f${String(n++).padStart(5, "0")}.png` });
  const run = async (seconds, each) => {
    for (let i = 0; i < Math.round(seconds * FPS); i++) { if (each) await each(i / FPS); await p.evaluate((ms) => window.__step(ms), 1000 / FPS); await shot(); }
  };
  await p.mouse.move(640, 300);
  await run(4.5);                                                                                                 // hello
  await run(3, (s) => p.mouse.move(640 - 520 * Math.sin(Math.min(1, s / 1.5) * Math.PI / 2), 280 + 40 * s));     // a look to the left
  await run(3, (s) => p.mouse.move(120 + 1060 * Math.min(1, s / 2.2), 340 - 60 * Math.sin(s * 2)));              // and across to the right
  await run(1.2, (s) => p.mouse.move(1180 - 540 * Math.min(1, s / 1.2), 600));                                    // down at the courses
  await p.evaluate(() => window.__preview.swapTo("kwame-asante")); await p.waitForTimeout(5000);
  await run(4.5, (s) => p.mouse.move(640 + 200 * Math.sin(s), 260));
  await p.evaluate(() => window.__preview.swapTo("amiraa-hassan")); await p.waitForTimeout(5000);
  await run(4.5, (s) => p.mouse.move(640 - 300 * Math.sin(s * 0.8), 240 + 80 * Math.sin(s * 1.3)));
  console.log("frames", n);
  await b.close();
})();
