/* Render an explainer to an MP4 (1920 × 1080, 30 fps, captions on the picture, its narration as the sound), for
   uploading to YouTube:

     node scripts/visuals/render_mp4.js <site address> <course-slug> <lesson id> [out.mp4]

   The site address is where the app runs (http://127.0.0.1:8000 for one started locally); the page it draws on is
   static/explainer-render.html, and the explainer, its narration and its instructor come from there too. Draws every
   frame with the explainer's own render(t), so the video is the same as what plays in the lesson. Needs Playwright
   and ffmpeg. */
const { chromium } = require("playwright");
const { execFileSync } = require("child_process");
const fs = require("fs"), os = require("os"), path = require("path");

(async () => {
  const [base, course, lessonId, outArg] = process.argv.slice(2);
  if (!lessonId) { console.error("node scripts/visuals/render_mp4.js <site address> <course-slug> <lesson id> [out.mp4]"); process.exit(2); }
  const root = path.resolve(__dirname, "..", "..");
  const v = JSON.parse(fs.readFileSync(path.join(root, "app", "course_visuals", `${course}.json`), "utf8"));
  const spec = v.explainers[lessonId];
  if (!spec || !spec.timing) { console.error(`${lessonId} has no narrated explainer`); process.exit(1); }
  const c = JSON.parse(fs.readFileSync(path.join(root, "app", "course_data", `${course}.json`), "utf8"));
  const [m, n] = lessonId.slice(`course-${course}-`.length).split("-").map(Number);
  const mod = c.modules[m - 1], who = mod.instructor || c.instructors[0];
  const next = n < mod.lessons.length ? mod.lessons[n].title : c.modules[m] ? c.modules[m].lessons[0].title : "";
  const out = outArg || `${lessonId}.mp4`, fps = 30, frames = fs.mkdtempSync(path.join(os.tmpdir(), "explainer-"));
  const b = await chromium.launch(), page = await b.newPage({ viewport: { width: 1920, height: 1080 } });
  await page.goto(`${base}/static/explainer-render.html`, { waitUntil: "load" });
  const teacher = await page.evaluate(async (slug) => (await (await fetch(`/api/companions/${slug}`)).json()), who);
  const total = await page.evaluate(async ({ spec, ctx }) => {
    const x = window.AIETVisuals.explainer(document.getElementById("x"), spec, ctx, { render: true });
    window.renderAt = x.render;
    await document.fonts.ready;
    await Promise.all([...document.images].map((i) => (i.complete ? 0 : new Promise((r) => { i.onload = i.onerror = r; }))));
    return x.total;
  }, { spec, ctx: { course: c.title, module: m, lesson: n, next, signature: teacher.persona.writing_style?.signature_phrase || "",
    teacher: { name: teacher.persona.name, avatar: `/api/companions/${teacher.id}/avatar?v=${encodeURIComponent(teacher.updated_at)}` } } });
  const count = Math.ceil(total * fps);
  for (let i = 0; i < count; i++) {
    await page.evaluate((t) => window.renderAt(t), i / fps);
    await page.screenshot({ path: path.join(frames, `f${String(i).padStart(5, "0")}.jpg`), type: "jpeg", quality: 92 });
  }
  await b.close();
  const audio = path.join(root, "static", "explainers", course, `${lessonId}.m4a`);
  execFileSync("ffmpeg", ["-loglevel", "error", "-y", "-framerate", String(fps), "-i", path.join(frames, "f%05d.jpg"), "-i", audio,
    "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "160k",
    "-shortest", out]);
  fs.rmSync(frames, { recursive: true, force: true });
  console.log(`${out}: ${total.toFixed(1)}s`);
})();
