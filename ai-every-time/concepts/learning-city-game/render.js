const { chromium } = require('playwright'); const { execFileSync } = require('child_process'); const fs = require('fs');
(async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 810 }, deviceScaleFactor: 4 / 3 });
  await p.goto(`http://127.0.0.1:${process.env.PORT || 8790}/local.html?render`); await p.evaluate(() => document.fonts.ready); await p.evaluate(() => window.ready ? window.ready() : 0); await p.waitForTimeout(500);
  fs.rmSync('frames', { recursive: true, force: true }); fs.mkdirSync('frames');
  const fps = 30, total = 104;
  for (let i = 0; i < total * fps; i++) { await p.evaluate((t) => window.at(t), i / fps);
    await p.screenshot({ path: `frames/f${String(i).padStart(5, '0')}.jpg`, type: 'jpeg', quality: 92 }); if (i % 150 === 0) console.log('frame', i); }
  await b.close();
  execFileSync('ffmpeg', ['-loglevel', 'error', '-y', '-framerate', String(fps), '-i', 'frames/f%05d.jpg', '-c:v', 'libx264', '-preset', 'slow', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', 'learning-city-game-v2.mp4']);
  fs.rmSync('frames', { recursive: true, force: true }); console.log('done'); })();
