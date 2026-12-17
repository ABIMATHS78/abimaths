const { chromium } = require('playwright');
(async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 810 }, deviceScaleFactor: 4 / 3 });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => m.type() === 'error' && errs.push(m.text()));
  await p.goto(`http://127.0.0.1:${process.env.PORT || 8790}/local.html?render`); await p.evaluate(() => document.fonts.ready); await p.evaluate(() => window.ready ? window.ready() : 0); await p.waitForTimeout(400);
  const ts = (process.argv[2] || '1,3.8,6.2,11,16.5,21,26.5,30').split(',').map(Number);
  for (let t = 0; t <= ts[ts.length - 1] + 1e-6; t += 1 / 30) { await p.evaluate((t) => window.at(t), t);
    const hit = ts.find((x) => Math.abs(x - t) < 1 / 60); if (hit != null) await p.screenshot({ path: `s-${hit}.png` }); }
  console.log(errs.join('\n') || 'no errors'); await b.close(); })();
