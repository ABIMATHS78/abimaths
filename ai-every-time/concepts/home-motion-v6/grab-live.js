const { chromium } = require('playwright'); const fs = require('fs');
(async () => { const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 900 } });
  await p.goto('https://www.aieverytime.org/', { waitUntil: 'networkidle' }); await p.waitForTimeout(1500);
  const r = await p.evaluate(() => ({ html: document.documentElement.className, body: document.body.className, app: document.querySelector('#app').className, appHTML: document.querySelector('#app').innerHTML,
    faces: [...document.querySelectorAll('#faces img')].map((i) => ({ src: i.src, title: i.title })) }));
  fs.writeFileSync('live.json', JSON.stringify(r, null, 1)); console.log(r.html, '|', r.body, '|', r.app, '|', r.appHTML.length, r.faces.length);
  await p.screenshot({ path: 'live.png' }); await b.close(); })();
