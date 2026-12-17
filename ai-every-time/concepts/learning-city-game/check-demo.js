const { chromium } = require('playwright');
const total = +(process.argv[2] || 120);
(async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 810 } });
  const errs = []; p.on('pageerror', (e) => errs.push(e.message)); p.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });
  await p.goto(`http://127.0.0.1:${process.env.PORT || 8790}/local.html?render`); await p.evaluate(() => document.fonts.ready);
  let lastKey = '';
  for (let i = 0; i <= total * 30; i++) { const t = i / 30; await p.evaluate((t) => window.at(t), t);
    if (i % 15 === 0) { const s = await p.evaluate(() => window.__state()); const key = JSON.stringify(s); if (i % 60 === 0 || s.ov !== JSON.parse(lastKey || '{}').ov) console.log(t.toFixed(1), key); lastKey = key; }
    if (errs.length) { console.log('ERR', t.toFixed(2), errs.join(' | ')); break; } }
  await b.close(); })();
