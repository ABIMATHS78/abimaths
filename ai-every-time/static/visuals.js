"use strict";

/* Course visuals (app/visuals.py): a lesson's infographic, and explainer videos that play in the page from the
   instructor's narration. Both are drawn from the same kinds of panel (steps, compare, stats, blocks, bars, code, list,
   definition, table, and for videos hook and statement), laid out by visuals.css in em, so a panel is the same at the
   infographic's size and on the explainer's 1920 × 1080 stage, which is scaled to fit the page. The app loads this
   file when a lesson has visuals (app.js), and static/explainer-render.html loads it to render an explainer to video
   (scripts/visuals/render_mp4.js), with its captions drawn on the picture.

   window.AIETVisuals.infographic(spec, ctx) gives an infographic's HTML, and .figure(panel, n, total, spec) one of its
   panels as a numbered figure for the lesson's text; .explainer(box, spec, ctx, {render}) mounts
   a player in box (or, with render, a stage that draws any moment with its render(t)). ctx says what the course,
   module and instructor are: {course, module, lesson, teacher: {name, avatar, flag}, next, signature}. */
(() => {
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const eo = (x) => 1 - Math.pow(1 - clamp(x), 3);
  const back = (x) => { x = clamp(x); const c = 1.5; return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2); };
  const ICON = { check: "✓", cross: "✕", warn: "!", tip: "★", dot: "•" };
  const KEYWORDS = /\b(from|import|def|return|for|in|if|elif|else|class|with|as|while|try|except|lambda|None|True|False|and|or|not|SELECT|FROM|WHERE|GROUP BY|ORDER BY|JOIN|ON|AS|const|let|function|async|await|export|package|func|var|public|private|static|void|new)\b/g;

  /* ------------------------------------------------------------ panels */

  // rv: a part that appears in turn in an explainer (an infographic shows everything).
  function code(p) {
    const plain = /^(text|plain|prompt|markdown|md|email)?$/i.test(p.lang || "");
    const marked = (line) => {
      // What's highlighted is marked before anything else, with characters no code has, and becomes <mark> last.
      let raw = line;
      for (const h of p.highlight || []) if (raw.includes(h)) raw = raw.replace(h, `\u0001${h}\u0002`);
      let html = esc(raw);
      // Plain text (a prompt, an email) is shown as written: only its quotes are coloured.
      if (plain) return html.replace(/(&quot;[^&]*?&quot;)/g, '<span class="c-str">$1</span>').replace(/\u0001/g, '<mark class="c-hl">').replace(/\u0002/g, "</mark>") || "&nbsp;";
      // Comments and strings first, then keywords outside them.
      html = html.replace(/(^|\s)(#.*|\/\/.*|--\s.*)$/, '$1<span class="c-com">$2</span>');
      html = html.replace(/(&quot;[^&]*?&quot;|&#39;[^&]*?&#39;)/g, '<span class="c-str">$1</span>');
      html = html.replace(/(<span[^>]*>.*?<\/span>)|([^<]+)/g, (m, span, text) => span || text.replace(KEYWORDS, '<span class="c-kw">$1</span>'));
      return html.replace(/\u0001/g, '<mark class="c-hl">').replace(/\u0002/g, "</mark>") || "&nbsp;";
    };
    return `<pre class="v-src" data-lang="${esc(p.lang)}">${p.code.split("\n").map((l) => `<div class="rv cl">${marked(l)}</div>`).join("")}</pre>`;
  }
  const hasL = (p) => p.rows.some((r) => r.label), hasV = (p) => p.rows.some((r) => r.value);
  const BODY = {
    steps: (p) => `<ol class="v-steps">${p.items.map((s, i) => `<li class="rv"><span class="v-n">${i + 1}</span><span><b>${esc(s.title)}</b>${s.text ? `<span>${esc(s.text)}</span>` : ""}</span></li>`).join("")}</ol>`,
    compare: (p) => `<div class="v-compare">${[p.left, p.right].map((s) => `<div class="v-side t-${s.tone} rv"><span class="v-label">${esc(s.label)}</span><ul>${s.points.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>`).join("")}</div>`,
    // A long value ("2 frameworks") is set smaller so it fits its box.
    stats: (p) => `<div class="v-stats n${p.items.length}">${p.items.map((s) => `<div class="v-stat t-${s.tone} rv"><b class="${s.value.length > 12 ? "longer" : s.value.length > 7 ? "long" : ""}" data-v="${esc(s.value)}">${esc(s.value)}</b><span>${esc(s.label)}</span></div>`).join("")}</div>`,
    blocks: (p) => `<div class="v-legend">${Object.values(p.legend).map((k) => `<span><i class="t-${k.tone}"></i>${esc(k.label)}</span>`).join("")}</div>
      <div class="v-blocks${hasL(p) ? " hl" : ""}${hasV(p) ? " hv" : ""}">${p.rows.map((r) => `<div class="v-row rv">${hasL(p) ? `<span class="v-rl">${esc(r.label || "")}</span>` : ""}<span class="v-cells">${r.cells.map((c) => `<i class="t-${p.legend[c].tone}">${p.show_text !== false ? esc(p.legend[c].label) : ""}</i>`).join("")}</span>${hasV(p) ? `<span class="v-rv">${esc(r.value || "")}</span>` : ""}</div>`).join("")}</div>`,
    bars: (p) => { const max = p.max || Math.max(...p.items.map((b) => b.value)) || 1;
      return `<div class="v-bars">${p.items.map((b) => `<div class="v-bar rv"><span class="v-bl">${esc(b.label)}</span><span class="v-track"><i class="t-${b.tone}${b.value > 0 ? " nz" : ""}" style="--w:${clamp(b.value / max) * 100}%"></i></span><b>${esc(b.display || String(b.value))}</b></div>`).join("")}</div>`; },
    code,
    list: (p) => `<ul class="v-list">${p.items.map((x) => `<li class="rv i-${x.icon}"><span class="v-ic">${ICON[x.icon]}</span><span>${esc(x.text)}</span></li>`).join("")}</ul>`,
    definition: (p) => `<div class="v-def"><b class="rv">${esc(p.term)}</b><p class="rv">${esc(p.text)}</p>${p.example ? `<div class="v-ex rv"><span>Example</span>${esc(p.example)}</div>` : ""}</div>`,
    table: (p) => `<table class="v-table"><thead><tr class="rv">${p.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${p.rows.map((r) => `<tr class="rv">${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`,
    hook: (p) => `<div class="v-hook t-${p.tone}"><b class="rv pop">${esc(p.big)}</b>${p.text ? `<span class="rv">${esc(p.text)}</span>` : ""}</div>`,
    statement: (p) => `<div class="v-statement"><b class="rv">${esc(p.text)}</b>${p.sub ? `<span class="rv">${esc(p.sub)}</span>` : ""}</div>`,
  };
  const panel = (p, title = true) => `<section class="v-panel vp-${p.type} ${p.wide || ["code", "blocks", "table"].includes(p.type) ? "wide" : ""}">
      ${title && p.title ? `<h4>${esc(p.title)}</h4>` : ""}${BODY[p.type](p)}${p.note ? `<p class="v-note rv">${esc(p.note)}</p>` : ""}</section>`;

  /* ------------------------------------------------------------ infographic */

  function infographic(s, ctx = {}) {
    const kicker = [ctx.course, ctx.module ? `Module ${ctx.module}` : "", ctx.lesson ? `Lesson ${ctx.lesson}` : ""].filter(Boolean).join(" · ");
    return `<figure class="vi" aria-label="Infographic: ${esc(s.title)}">
      <header class="vi-head"><div>${kicker ? `<div class="vi-k">${esc(kicker)}</div>` : ""}<h3>${esc(s.title)}</h3>${s.subtitle ? `<p>${esc(s.subtitle)}</p>` : ""}</div>
        ${ctx.teacher ? `<span class="vi-who">${ctx.teacher.avatar ? `<img src="${esc(ctx.teacher.avatar)}" alt="">` : ""}<span><b>${esc(ctx.teacher.name)}</b>Your instructor</span></span>` : ""}</header>
      <div class="vi-grid">${s.panels.map((p) => panel(p)).join("")}</div>
      <footer class="vi-foot">${s.takeaway ? `<span class="vi-take"><b>Takeaway</b> ${esc(s.takeaway)}</span>` : "<span></span>"}
        <button type="button" class="vi-zoom" data-zoom>Full screen</button></footer>
    </figure>`;
  }
  // One panel of a lesson's infographic, as a numbered figure placed between the lesson's paragraphs (app.js).
  function figure(p, n, total, s = {}) {
    return `<figure class="vi vi-fig" aria-label="Figure ${n}: ${esc(p.title || s.title || "")}">
      <div class="vi-grid">${panel({ ...p, wide: true })}</div>
      <figcaption class="vi-foot"><span class="vi-k">Figure ${n} of ${total}${s.title ? ` · ${esc(s.title)}` : ""}</span>
        <button type="button" class="vi-zoom" data-zoom>Full screen</button></figcaption>
    </figure>`;
  }
  // Full screen: the same infographic, larger, in a dialog that closes with Escape or a click outside it.
  document.addEventListener("click", (e) => {
    const b = e.target.closest?.("[data-zoom]");
    if (!b) return;
    const fig = b.closest(".vi"), d = document.createElement("dialog");
    d.className = "vi-dialog";
    d.innerHTML = `<button type="button" class="vi-close" aria-label="Close">✕</button>${fig.outerHTML}`;
    d.querySelector(".vi-zoom")?.remove();
    document.body.appendChild(d);
    d.addEventListener("close", () => d.remove());
    d.addEventListener("click", (ev) => { if (ev.target === d || ev.target.closest(".vi-close")) d.close(); });
    d.showModal();
  });

  /* ------------------------------------------------------------ explainer */

  /* Timing for an explainer that isn't narrated yet, from its words (about 2.5 a second), for the device to read. */
  function estimate(s) {
    const [intro, outro] = s.section ? [1.2, 1.6] : [3, 3.8];  // a lesson's short clip has quick title and end cards
    let t = intro;
    const scenes = [], cues = [];
    for (const sc of s.scenes) {
      const said = sc.say.match(/[^.!?]+[.!?]+["')]*/g) || [sc.say];
      const shown = sc.captions && sc.captions.length === said.length ? sc.captions : said;
      const words = (x) => x.trim().split(/\s+/).length, all = said.reduce((a, x) => a + words(x), 0);
      const d = Math.max(3, all / 2.5);
      scenes.push([t, d]);
      let u = t;
      said.forEach((x, k) => { const dd = (d * words(x)) / all; cues.push([u, u + dd, shown[k].trim()]); u += dd; });
      t += d + 0.6;
    }
    return { intro, outro, total: t - 0.6 + outro, scenes, cues };
  }

  /* A stand-in for the <audio> element when the learner's device reads the narration aloud (speechSynthesis): the
     same currentTime, paused, playbackRate, play(), pause() and events. The picture keeps to the voice scene by
     scene: each scene starts when its narration does, and waits at its end until the voice gets there. Without a
     voice on the device it keeps time on its own, with the captions. */
  function speechClock(T, scenes, voice = {}) {
    const ev = new EventTarget(), synth = window.speechSynthesis || null, n = scenes.length;
    let t = 0, paused = true, rate = 1, last = 0, raf = 0, speaking = -1, done = new Set();
    const end = T.total - T.outro;
    const pick = () => {
      const voices = synth ? synth.getVoices() : [], lang = voice.lang || "en-US";
      return voices.find((v) => v.lang === lang) || voices.find((v) => v.lang.startsWith(lang.split("-")[0])) || null;
    };
    const say = (i) => {
      if (!synth || i < 0 || i >= n) return;
      synth.cancel();
      const u = new SpeechSynthesisUtterance(scenes[i].say);
      u.voice = pick(); u.lang = voice.lang || "en-US"; u.rate = (voice.rate ?? 1) * rate; u.pitch = voice.pitch ?? 1;
      u.onend = () => { if (speaking === i) { done.add(i); speaking = -1; } };
      speaking = i;
      synth.speak(u);
    };
    const sceneAt = (x) => { let i = -1; T.scenes.forEach(([a], k) => { if (x >= a - 0.05) i = k; }); return x >= end ? -1 : i; };
    const frame = (now) => {
      if (paused) return;
      const dt = Math.min(0.1, (now - last) / 1000); last = now;
      let next = t + dt * rate;
      const i = sceneAt(t);
      if (synth && i >= 0) {
        if (speaking !== i && !done.has(i)) say(i);
        // Wait at the end of a scene until its narration is over; then go straight on to the next one.
        const stop = i + 1 < n ? T.scenes[i + 1][0] - 0.05 : end;
        if (!done.has(i) && next > stop) next = stop;
        if (done.has(i) && next < stop) next = Math.max(next, Math.min(stop + 0.06, next + dt * 3));
      }
      t = Math.min(next, T.total);
      if (t >= T.total) { paused = true; ev.dispatchEvent(new Event("pause")); ev.dispatchEvent(new Event("ended")); return; }
      raf = requestAnimationFrame(frame);
    };
    const clock = {
      get currentTime() { return t; },
      set currentTime(x) {
        synth?.cancel(); speaking = -1; done = new Set([...Array(n).keys()].filter((k) => T.scenes[k][0] + T.scenes[k][1] < x));
        const i = sceneAt(x); t = i >= 0 ? T.scenes[i][0] : Math.max(0, Math.min(x, T.total));
        ev.dispatchEvent(new Event("seeked"));
      },
      get paused() { return paused; },
      get playbackRate() { return rate; },
      set playbackRate(r) { rate = r; if (speaking >= 0) { const i = speaking; done.delete(i); t = T.scenes[i][0]; say(i); } },
      play() {
        if (!paused) return Promise.resolve();
        if (t >= T.total) { t = 0; done = new Set(); }
        paused = false; last = performance.now();
        const i = sceneAt(t); if (i >= 0) { done.delete(i); t = T.scenes[i][0]; }
        ev.dispatchEvent(new Event("play")); raf = requestAnimationFrame(frame);
        return Promise.resolve();
      },
      pause() { if (paused) return; paused = true; synth?.cancel(); speaking = -1; cancelAnimationFrame(raf); ev.dispatchEvent(new Event("pause")); },
      addEventListener: (k, f) => ev.addEventListener(k, f),
    };
    return clock;
  }

  function explainer(box, s, ctx = {}, opts = {}) {
    const device = !s.audio && !opts.render;  // read aloud by the learner's device
    const T = s.timing || estimate(s), n = s.scenes.length, render_ = Boolean(opts.render);
    const first = (ctx.teacher?.name || "").split(" ")[0];
    box.classList.add(render_ ? "xr" : "xp");
    box.innerHTML = `
      <div class="xp-screen"><div class="xp-stage">
        <div class="xs" data-k="title"><div class="xs-title">
          ${ctx.teacher?.avatar ? `<img class="xs-face" src="${esc(ctx.teacher.avatar)}" alt="">` : ""}
          <div><div class="xs-k">${esc([ctx.course, ctx.module ? `Module ${ctx.module}` : ""].filter(Boolean).join(" · "))}</div>
            <div class="xs-h">${esc(s.title)}</div>${s.subtitle ? `<div class="xs-s">${esc(s.subtitle)}</div>` : ""}
            ${ctx.teacher ? `<div class="xs-n"><b>${esc(ctx.teacher.name)}</b> · Your instructor</div>` : ""}</div></div></div>
        ${s.scenes.map((sc, i) => `<div class="xs xs-scene" data-k="${i}"><h3 class="xs-head">${esc(sc.heading)}</h3><div class="xs-body">${panel(sc.visual, false)}</div></div>`).join("")}
        <div class="xs" data-k="end"><div class="xs-end">
          ${ctx.signature ? `<div class="xs-sig">${ctx.teacher?.avatar ? `<img src="${esc(ctx.teacher.avatar)}" alt="">` : ""}<i>${esc(ctx.signature)}</i><span>${esc(ctx.teacher?.name || "")}</span></div>` : ""}
          ${ctx.next ? `<div class="xs-k">Up next</div><div class="xs-h small">${esc(ctx.next)}</div>` : `<div class="xs-h small">${esc(s.title)}</div>`}
          <div class="xs-brand">AI Every Time</div></div></div>
        <div class="xs-chapter"></div><div class="xs-logo"><img src="/static/icons/icon-192.png" alt="">AI Every Time</div>
        <div class="xs-cap"></div><div class="xs-prog"></div>
      </div>${render_ ? "" : `<div class="xp-cap" aria-live="off"></div><button type="button" class="xp-big" aria-label="Play">▶</button>`}</div>
      ${render_ ? "" : `<div class="xp-bar">
        <button type="button" class="xp-play" aria-label="Play">▶</button><span class="xp-time">0:00</span>
        <input class="xp-seek" type="range" min="0" max="${T.total}" step="0.05" value="0" aria-label="Seek">
        <span class="xp-time xp-dur">${clock(T.total)}</span>
        <button type="button" class="xp-cc on" aria-pressed="true" title="Captions">CC</button>
        <button type="button" class="xp-rate" title="Speed">1×</button>
        <button type="button" class="xp-tx" aria-expanded="false" title="Transcript">Transcript</button>
        <button type="button" class="xp-fs" aria-label="Full screen" title="Full screen">⛶</button></div>
      <ol class="xp-transcript" hidden>${T.cues.map(([a, , text]) => `<li><button type="button" data-at="${a}"><span>${clock(a)}</span>${esc(text)}</button></li>`).join("")}</ol>
      <audio preload="metadata" src="${esc(s.audio || "")}"></audio>`}`;
    const stage = box.querySelector(".xp-stage"), layers = [...stage.querySelectorAll(".xs")];
    const scenes = layers.filter((l) => l.classList.contains("xs-scene"));
    const parts = scenes.map((l) => [...l.querySelectorAll(".rv")]);
    const fit = () => {
      const w = box.querySelector(".xp-screen").clientWidth;
      stage.style.transform = `scale(${w / 1920})`;
      box.style.setProperty("--capfs", `${Math.max(11, Math.min(24, w * .026))}px`);
    };
    if (!render_) { new ResizeObserver(fit).observe(box.querySelector(".xp-screen")); fit(); }
    // Each scene's panel as large as fits its part of the stage (the stage isn't scaled for layout, so this is exact).
    const grow = () => stage.querySelectorAll(".xs-body > .v-panel").forEach((el) => {
      const room = el.parentElement, src = el.querySelector(".v-src");
      let fs = 48;
      const over = () => el.scrollHeight > room.clientHeight || el.scrollWidth > el.clientWidth + 1 || (src && src.scrollWidth > src.clientWidth + 1);
      do { el.style.fontSize = `${fs}px`; fs -= 2; } while (fs >= 20 && over());
    });
    grow();
    document.fonts?.ready.then(grow);
    let lastCap = null;

    function render(t) {
      const end = T.total - T.outro;
      layers.forEach((l) => {
        const k = l.dataset.k;
        let a, b;
        if (k === "title") { a = -1; b = T.intro; } else if (k === "end") { a = end; b = T.total + 5; } else {
          const i = +k; a = T.scenes[i][0]; b = i + 1 < n ? T.scenes[i + 1][0] : end;
        }
        const o = clamp((t - a) / .3) * clamp((b - t) / .3);
        l.style.opacity = k === "title" ? clamp((b - t) / .3) : o;
        l.style.visibility = l.style.opacity > 0 ? "visible" : "hidden";
      });
      const cur = T.scenes.findIndex(([a], i) => t >= a - .3 && (i + 1 >= n || t < T.scenes[i + 1][0]) && t < end);
      const chap = stage.querySelector(".xs-chapter");
      chap.innerHTML = cur >= 0 ? `<b>${cur + 1}/${n}</b>${esc(s.scenes[cur].heading)}` : "";
      chap.style.opacity = cur >= 0 ? 1 : 0;
      stage.querySelector(".xs-prog").style.width = `${clamp(t / T.total) * 100}%`;
      // The title card.
      { const u = t; stage.querySelectorAll('[data-k="title"] .xs-face, [data-k="title"] .xs-k, [data-k="title"] .xs-h, [data-k="title"] .xs-s, [data-k="title"] .xs-n').forEach((el, i) => {
        const p = eo((u - .1 - i * .15) / .6); el.style.opacity = p; el.style.transform = `translateY(${(1 - p) * 24}px)`; }); }
      // Each scene's parts appear in turn over most of its narration.
      scenes.forEach((l, i) => {
        const [a, d] = T.scenes[i], u = t - a, list = parts[i], span = Math.max(.6, d * .72 - .3);
        list.forEach((el, j) => {
          const at = .25 + (list.length > 1 ? j * span / (list.length - 1) : 0), p = eo((u - at) / .5);
          el.style.opacity = p;
          el.style.transform = el.classList.contains("pop") ? `scale(${.6 + .4 * back((u - at) / .6)})` : `translateY(${(1 - p) * 22}px)`;
          const fill = el.querySelector(".v-track i"); if (fill) fill.style.width = `calc(var(--w) * ${eo((u - at) / .9)})`;
          const num = el.querySelector("b[data-v]"); if (num) num.textContent = counted(num.dataset.v, eo((u - at) / .9));
        });
        l.querySelectorAll(".c-hl").forEach((m) => { m.style.setProperty("--hl", eo((u - d * .55) / .5)); });
      });
      // The end card.
      { const u = t - end; stage.querySelectorAll('[data-k="end"] .xs-end > *').forEach((el, i) => {
        const p = eo((u - .1 - i * .2) / .6); el.style.opacity = p; el.style.transform = `translateY(${(1 - p) * 24}px)`; }); }
      // Captions: drawn on the picture for a video; under the player's control in the page.
      const cue = T.cues.find(([a, b]) => t >= a && t <= b + .2);
      const text = cue ? cue[2] : "";
      if (text !== lastCap) {
        lastCap = text;
        const el = box.querySelector(render_ ? ".xs-cap" : ".xp-cap");
        el.textContent = text; el.style.opacity = text ? 1 : 0;
      }
    }
    if (render_) { render(0); return { render, total: T.total }; }
    if (device) box.classList.add("xp-device");

    const audio = device ? speechClock(T, s.scenes, opts.voice) : box.querySelector("audio");
    const play = box.querySelector(".xp-play"), seek = box.querySelector(".xp-seek");
    if (device) box.querySelector("audio")?.remove();
    const now = box.querySelector(".xp-time"), big = box.querySelector(".xp-big");
    let raf = 0;
    const tick = () => { render(audio.currentTime); seek.value = audio.currentTime; now.textContent = clock(audio.currentTime); raf = audio.paused ? 0 : requestAnimationFrame(tick); };
    const state = () => { const on = !audio.paused; play.textContent = on ? "❚❚" : "▶"; play.setAttribute("aria-label", on ? "Pause" : "Play"); big.hidden = on || audio.currentTime > 0; box.classList.toggle("playing", on); };
    const toggle = () => (audio.paused ? audio.play() : audio.pause());
    play.addEventListener("click", toggle);
    big.addEventListener("click", toggle);
    box.querySelector(".xp-screen").addEventListener("click", (e) => { if (!e.target.closest(".xp-big")) toggle(); });
    audio.addEventListener("play", () => { state(); if (!raf) raf = requestAnimationFrame(tick); });
    audio.addEventListener("pause", state);
    audio.addEventListener("ended", () => { state(); big.hidden = false; big.textContent = "↻"; });
    audio.addEventListener("seeked", () => { render(audio.currentTime); seek.value = audio.currentTime; now.textContent = clock(audio.currentTime); });
    seek.addEventListener("input", () => { audio.currentTime = +seek.value; render(+seek.value); });
    box.querySelector(".xp-cc").addEventListener("click", (e) => { const on = box.classList.toggle("no-cc"); e.currentTarget.classList.toggle("on", !on); e.currentTarget.setAttribute("aria-pressed", String(!on)); });
    const RATES = [1, 1.25, 1.5, 0.75];
    box.querySelector(".xp-rate").addEventListener("click", (e) => { const r = RATES[(RATES.indexOf(audio.playbackRate) + 1) % RATES.length]; audio.playbackRate = r; e.currentTarget.textContent = `${r}×`; });
    box.querySelector(".xp-tx").addEventListener("click", (e) => { const tx = box.querySelector(".xp-transcript"); tx.hidden = !tx.hidden; e.currentTarget.setAttribute("aria-expanded", String(!tx.hidden)); });
    box.querySelector(".xp-transcript").addEventListener("click", (e) => { const b = e.target.closest("[data-at]"); if (b) { audio.currentTime = +b.dataset.at; audio.play(); } });
    box.querySelector(".xp-fs").addEventListener("click", () => (document.fullscreenElement ? document.exitFullscreen() : box.requestFullscreen?.()));
    box.addEventListener("keydown", (e) => { if (e.key === " " && !e.target.closest("button, input")) { e.preventDefault(); toggle(); } });
    box.tabIndex = 0;
    render(0);
    return { render, audio, total: T.total };
  }

  // A stat's number counting up from 0 ("95%", "0.82", "3×"); words stay as they are.
  function counted(v, p) {
    const m = v.match(/^([^\d-]*)(-?\d+(?:[.,]\d+)?)(.*)$/);
    if (!m || p >= 1) return v;
    const num = parseFloat(m[2].replace(",", ".")), dec = (m[2].split(/[.,]/)[1] || "").length;
    return m[1] + (num * p).toFixed(dec) + m[3];
  }
  function clock(t) { t = Math.max(0, Math.round(t)); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; }

  window.AIETVisuals = { infographic, figure, explainer, panel };
})();
