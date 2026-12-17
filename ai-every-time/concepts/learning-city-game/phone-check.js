const { chromium, devices } = require('playwright');
(async () => { const b = await chromium.launch(); const errs = [];
  for (const [name, dev] of [['portrait', devices['iPhone 13']], ['landscape', devices['iPhone 13 landscape']]]) {
    const m = await b.newPage({ ...dev }); m.on('pageerror', (e) => errs.push(name + ': ' + e.message));
    await m.goto(`http://127.0.0.1:${process.env.PORT || 8790}/local.html`); await m.waitForTimeout(900);
    await m.screenshot({ path: `st/q-${name}-1title.jpg`, type: 'jpeg', quality: 70 });
    await m.tap('#start'); await m.waitForTimeout(400); await m.tap('[data-c="camila-torrese"]'); await m.waitForTimeout(200);
    await m.screenshot({ path: `st/q-${name}-2pick.jpg`, type: 'jpeg', quality: 70 });
    await m.tap('#go'); await m.waitForTimeout(1200);
    await m.screenshot({ path: `st/q-${name}-3map.jpg`, type: 'jpeg', quality: 70 });
    // jump straight into a quiz overlay to check its fit
    await m.evaluate(() => 0);
    const xy = await m.evaluate(() => { const VW = innerWidth, VH = innerHeight, portrait = VH > VW * 1.05, top = portrait ? 140 : 80, bot = portrait ? VH - 100 : VH - 30, L = 24, W = VW - 48, H = bot - top, u = .28, v = .73;
      return portrait ? { x: L + W * (.2 + .6 * Math.min(1, Math.max(0, (v - .45) / .29))), y: top + H * (.97 - u * .94) } : { x: L + u * W, y: top + v * H }; });
    await m.mouse.click(xy.x, xy.y); await m.waitForTimeout(1800);
    await m.tap('#ov [data-daily]'); await m.waitForTimeout(700); await m.tap('#ov [data-a="0"]'); await m.waitForTimeout(500);
    await m.screenshot({ path: `st/q-${name}-4quiz.jpg`, type: 'jpeg', quality: 70 });
  }
  console.log(errs.join('\n') || 'no errors'); await b.close(); })();
