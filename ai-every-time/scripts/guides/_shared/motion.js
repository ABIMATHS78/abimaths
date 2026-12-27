/* Helpers for motion graphics (motion.css): once the fonts are in, every SVG .wire gets an arrowhead that travels with
   its tip as it draws, and every .rider moves along its wire (data-on="wire id"). Everything is made with
   element.animate(), so render.py can pause and seek it like the CSS animations. Sets <html data-ready="1"> when done. */
(function () {
  const secs = (v, dflt) => { v = (v || "").trim(); if (!v) return dflt; return v.endsWith("ms") ? parseFloat(v) / 1000 : parseFloat(v); };
  const firstOf = (list) => (list || "").split(",")[0].trim();

  function samples(path, n) {
    const len = path.getTotalLength(), pts = [];
    for (let i = 0; i <= n; i++) {
      const l = (len * i) / n, p = path.getPointAtLength(l);
      const a = path.getPointAtLength(Math.max(0, l - 0.6)), b = path.getPointAtLength(Math.min(len, l + 0.6));
      pts.push({ x: p.x, y: p.y, deg: (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI });
    }
    for (let i = 1; i < pts.length; i++) {  // unwrap angles so a turn never spins the long way round
      while (pts[i].deg - pts[i - 1].deg > 180) pts[i].deg -= 360;
      while (pts[i].deg - pts[i - 1].deg < -180) pts[i].deg += 360;
    }
    return pts;
  }

  function heads() {
    document.querySelectorAll("svg .wire").forEach((w) => {
      if (w.classList.contains("nohead") || w.tagName.toLowerCase() !== "path") return;
      const pts = samples(w, 48), cs = getComputedStyle(w), svg = w.ownerSVGElement;
      const head = document.createElementNS("http://www.w3.org/2000/svg", "path");
      const k = w.classList.contains("thick") ? 1.35 : w.classList.contains("thin") ? 0.8 : 1;
      head.setAttribute("d", `M${-10 * k},${-6 * k} L${1.5 * k},0 L${-10 * k},${6 * k} Z`);
      head.setAttribute("class", "wire-head");
      head.style.fill = cs.stroke;
      w.after(head);
      const delay = secs(firstOf(cs.animationDelay), 0) * 1000, dur = secs(firstOf(cs.animationDuration), 0.6) * 1000;
      const end = pts[pts.length - 1];
      if (w.classList.contains("static") || w.classList.contains("dashed")) {
        head.style.transform = `translate(${end.x}px,${end.y}px) rotate(${end.deg}deg)`;
        if (!w.classList.contains("static")) head.animate([{ opacity: 0 }, { opacity: 1 }], { duration: dur, delay, fill: "both" });
        return;
      }
      const frames = pts.map((p, i) => ({ offset: i / (pts.length - 1), transform: `translate(${p.x}px,${p.y}px) rotate(${p.deg}deg)`, opacity: i === 0 ? 0 : 1 }));
      head.animate(frames, { duration: dur, delay, fill: "both", easing: firstOf(cs.animationTimingFunction) || "ease-in-out" });
    });
  }

  function riders() {
    document.querySelectorAll(".rider[data-on]").forEach((r) => {
      const path = document.getElementById(r.dataset.on);
      if (!path) { (window.__motionErrors = window.__motionErrors || []).push("rider: no path #" + r.dataset.on); return; }
      const cs = getComputedStyle(r), box = r.offsetParent.getBoundingClientRect(), m = path.getScreenCTM();
      const w = r.offsetWidth, h = r.offsetHeight, turn = "turn" in r.dataset, stay = "stay" in r.dataset;
      const pts = samples(path, 80).map((p) => {
        const q = new DOMPoint(p.x, p.y).matrixTransform(m);
        return { x: q.x - box.left - w / 2, y: q.y - box.top - h / 2, deg: p.deg };
      });
      const n = pts.length - 1, fadeEdge = 0.06;
      const frames = pts.map((p, i) => {
        const t = i / n;
        let op = 1;
        if (!("nofade" in r.dataset)) { if (t < fadeEdge) op = t / fadeEdge; if (!stay && t > 1 - fadeEdge) op = (1 - t) / fadeEdge; }
        return { offset: t, opacity: op, transform: `translate(${p.x}px,${p.y}px)` + (turn ? ` rotate(${p.deg + parseFloat(r.dataset.turn || 0)}deg)` : "") };
      });
      const rep = r.dataset.repeat === "inf" ? Infinity : parseFloat(r.dataset.repeat || 1);
      r.animate(frames, {
        duration: secs(cs.getPropertyValue("--dur"), 1.2) * 1000, delay: secs(cs.getPropertyValue("--d"), 0) * 1000,
        iterations: rep, fill: stay ? "both" : "backwards", easing: r.dataset.ease || "ease-in-out",
      });
      if (!stay) r.style.opacity = "0";  // hidden outside its trips
    });
  }

  function build() {
    // Wires and drawn paths measure 1 unit long, so stroke-dasharray 1 draws them whatever their real length.
    const wires = [...document.querySelectorAll("svg .wire:not(.dashed), svg .draw")];
    heads();
    wires.forEach((p) => p.setAttribute("pathLength", "1"));
    riders();
    document.documentElement.dataset.ready = "1";
  }
  const go = () => document.fonts.ready.then(() => requestAnimationFrame(build));
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", go); else go();
})();
