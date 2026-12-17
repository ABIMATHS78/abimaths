// node preview.js <slug> <outdir>  — renders a course's visuals from a static server on :8790 serving ai-every-time/,
// flags overflow, and writes contact sheets (one per explainer, infographics one by one).
const { chromium } = require('playwright');
const fs = require('fs');
const [arg, out] = process.argv.slice(2);  // a course slug, or the path of a draft named <slug>.json
const file = arg.endsWith('.json') ? arg : require('path').join(__dirname, '../../app/course_visuals', `${arg}.json`);
const data = JSON.parse(fs.readFileSync(file, 'utf8'));
fs.mkdirSync(out, { recursive: true });
const fake = (s) => { // timing from word counts when not narrated
  let t = 3, scenes = [], cues = [];
  for (const sc of s.scenes) { const d = sc.say.split(/\s+/).length / 2.6; scenes.push([t, d]); cues.push([t, t + d, (sc.captions || [sc.say])[0]]); t += d + 0.6; }
  return { intro: 3, outro: 3.8, total: t + 3.2, scenes, cues };
};
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 0.5 });
  const problems = [];
  await p.goto('http://127.0.0.1:8790/static/explainer-render.html');
  await p.evaluate(() => document.fonts.ready);
  for (const [lid, spec] of Object.entries(data.explainers || {})) {
    const s = { ...spec, timing: spec.timing || fake(spec) };
    const n = s.scenes.length;
    for (let i = 0; i < n; i++) {
      const [a, d] = s.timing.scenes[i];
      const r = await p.evaluate(async ({ s, i, t }) => {
        const box = document.getElementById('x'); box.className = ''; box.innerHTML = '';
        const x = AIETVisuals.explainer(box, s, { course: 'Course', module: 1, teacher: { name: 'Teacher Name' }, next: 'Next lesson', signature: 'Sig' }, { render: true });
        await document.fonts.ready; await new Promise((r) => setTimeout(r, 30));
        x.render(t);
        const el = box.querySelectorAll('.xs-body > .v-panel')[i]; const room = el.parentElement; const src = el.querySelector('.v-src');
        const over = el.scrollHeight > room.clientHeight + 1 || el.scrollWidth > el.clientWidth + 1 || (src && src.scrollWidth > src.clientWidth + 1);
        // text clipped inside cells/labels
        const clipped = [...el.querySelectorAll('*')].filter((e) => e.children.length === 0 && e.scrollWidth > e.clientWidth + 2 && getComputedStyle(e).overflow !== 'visible').map((e) => e.textContent.slice(0, 40));
        return { fs: parseFloat(el.style.fontSize), over, clipped };
      }, { s, i, t: a + d - 0.3 });
      if (r.over || r.fs <= 24 || r.clipped.length) problems.push(`${lid} scene ${i + 1} (${s.scenes[i].visual.type}): font ${r.fs}px${r.over ? ' OVERFLOW' : ''}${r.clipped.length ? ' clipped: ' + r.clipped.join(' | ') : ''}`);
      await p.screenshot({ path: `${out}/x-${lid.split('-').slice(-2).join('-')}-s${i + 1}.png` });
    }
  }
  // infographics at a typical lesson width, and at phone width for overflow
  for (const [w, tag] of [[820, 'desk'], [380, 'phone']]) {
    const q = await b.newPage({ viewport: { width: w, height: 900 }, deviceScaleFactor: tag === 'desk' ? 1 : 1 });
    await q.goto('http://127.0.0.1:8790/static/explainer-render.html');
    await q.addStyleTag({ content: 'html,body{width:auto!important;height:auto!important;overflow:visible!important;background:#f6f7fb} #x{width:auto!important;padding:12px}' });
    for (const [lid, spec] of Object.entries(data.infographics || {})) {
      const r = await q.evaluate(async (spec) => {
        const box = document.getElementById('x'); box.innerHTML = AIETVisuals.infographic(spec, { course: 'Course', module: 1, lesson: 'Lesson', teacher: { name: 'Teacher' } });
        await document.fonts.ready; await new Promise((r) => setTimeout(r, 30));
        const bad = [...box.querySelectorAll('.v-panel')].filter((e) => e.scrollWidth > e.clientWidth + 1 && !e.querySelector('.v-src')).map((e) => e.querySelector('h4,.v-h')?.textContent || e.className);
        const page = document.documentElement.scrollWidth > innerWidth + 1;
        return { bad, page, h: box.scrollHeight };
      }, spec);
      if (r.bad.length || r.page) problems.push(`infographic ${lid} @${tag}: ${r.page ? 'PAGE SCROLLS SIDEWAYS ' : ''}${r.bad.join(' | ')}`);
      if (tag === 'desk') await (await q.$('#x')).screenshot({ path: `${out}/i-${lid.split('-').slice(-2).join('-')}.png` });
    }
    await q.close();
  }
  console.log(problems.length ? problems.join('\n') : 'no layout problems found');
  await b.close();
})();
