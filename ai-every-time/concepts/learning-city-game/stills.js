const { chromium } = require('playwright');
const ts = process.argv.slice(2).map(Number);
(async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 810 } });
  await p.goto(`http://127.0.0.1:${process.env.PORT || 8790}/local.html?render`); await p.evaluate(() => document.fonts.ready); await p.waitForTimeout(400);
  let k = 0; const end = Math.max(...ts);
  for (let i = 0; i <= end * 30; i++) { const t = i / 30; await p.evaluate((t) => window.at(t), t);
    if (ts.some((x) => Math.abs(x * 30 - i) < .5)) await p.screenshot({ path: `st/s-${t.toFixed(1)}.jpg`, type: 'jpeg', quality: 80 }); }
  await b.close(); })();
