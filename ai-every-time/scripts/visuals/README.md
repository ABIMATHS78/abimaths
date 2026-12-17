# Course visuals: infographics and explainer videos

Every lesson gets an **infographic**, and every module gets an **explainer video** narrated by its instructor. Both
live in `app/course_visuals/<course-slug>.json` and are drawn by the site (`static/visuals.js`, `static/visuals.css`);
the format and its limits are in `app/visuals.py`. Check a file with
`python -m app.visuals check <course-slug>`; the app won't start with a file that doesn't fit.

```json
{"infographics": {"<lesson id>": {...}}, "explainers": {"<lesson id>": {...}}}
```

Lesson ids are `course-<course-slug>-<module>-<lesson>`, e.g. `course-feature-engineering-model-evaluation-3-1`.
`app/course_visuals/feature-engineering-model-evaluation.json` is the approved example: copy its standard.

## Ground rules

- **Teach what the lesson teaches.** Take facts, numbers, names and code from the lesson's `objectives`,
  `key_points`, walkthrough and the module's lab in `app/course_data/<course-slug>.json`. Don't invent statistics,
  results or claims. Numbers made up to illustrate (scores of a toy example) are fine when they're plainly an
  example and consistent with the lesson.
- **Be correct.** Code must run as written for the library the lesson uses; API names must be real. When unsure,
  leave it out.
- **One idea per panel or scene,** concrete and specific to this lesson. No filler ("AI is changing the world").
- **Plain, warm English**, in the instructor's voice for explainers (their persona is in
  `app/starter_companions.py`: country, interests, teaching style, signature phrase).
- No emoji; no markdown in text fields.

## Infographics (one per lesson)

On the lesson page each panel is a numbered figure between the lesson's paragraphs (`placeFigures` in
`static/app.js`): when an instructor writes a lesson for the first time, `tutor.figures_brief` gives it the panels
and it marks each figure's place with a line `[[figure n]]`. A figure without a marker goes at the end of the section
whose words it shares most. In a lesson written before its figures existed, a learner who had already opened it gets
figures only in the sections they haven't read yet (the page records how far each learner reads,
`lesson_progress.read_to`), and a note that their instructor added them. The takeaway closes the teaching, before
"Check yourself". A course with no file in `app/course_visuals/` still gets figures: its instructor designs them when it writes a lesson
(`tutor.teach_lesson_with_figures`, checked against the same format) or, for a lesson written earlier, from that
lesson's text the first time a learner opens it (`POST /api/lessons/{id}/figures`, `tutor.figures_for_text`). They're
kept per instructor and lesson (`lesson_figures`) and replaced by the reviewed infographic once the course has its file.
So give every panel a title that reads well on its own, in the order the lesson teaches it.

- `title`: the lesson's title. `subtitle`: what the learner gets from it, one line. `takeaway`: one sentence.
- 4 or 5 `panels` (3 to 6 allowed). Mix kinds: at least one that *shows* the idea (`blocks`, `bars`, `steps`,
  `compare`, `stats`, `table`) and one that's practical (`code`, `list`, `definition`). Give each a short `title`.
  A `note` under a panel says what to notice.
- Panel kinds (limits are in `app/visuals.py`):
  - `steps`: 2–6 numbered steps `{title, text}`, for a process or workflow.
  - `compare`: `left`/`right` `{label, tone, points[]}`, for two approaches, before/after, do/don't.
  - `stats`: 1–4 big `{value, label, tone}`; `value` is short ("0.82", "± 0.02", "10×", "O(n log n)").
  - `blocks`: rows of coloured cells, for folds, splits, layers, time windows, pipelines or matrices: a `legend`
    of keys `{label, tone}` and `rows` `{label, cells: [keys], value}`. `show_text` writes each cell's label on it.
  - `bars`: 2–8 `{label, value, display, tone}`, for a comparison of magnitudes; `max` sets the full length.
  - `code`: up to 14 lines of 72 characters; `highlight` up to 3 exact snippets of it.
  - `list`: 2–6 `{text, icon}` with icon `check`, `cross`, `warn`, `tip` or `dot`: rules, pitfalls, a checklist.
  - `definition`: `{term, text, example}`.
  - `table`: 2–4 `columns`, 2–6 `rows`.
- Layout: `code`, `blocks` and `table` panels always take the full width and the rest sit two to a row, so an odd
  number of half-width panels leaves a hole: make one `wide`. Keep text short where space is fixed: `blocks` cell
  labels about 6 characters when a row has more than 4 cells (else `"show_text": false` and let the legend
  explain; cells stretch, so 2 cells look as wide as 7), `stats` values about 6 characters (words go in the label),
  and a `hook`'s `big` about 8 characters. `preview.js` flags what doesn't fit.
- Tones: `brand` (violet, the main thing), `accent` (coral, the highlighted or tested part), `good` (green), `bad`
  (red), `warn` (amber), `info` (sky), `muted` (grey). Use them consistently: good is good, bad is bad.

## Explainer videos (one per module)

Attach each to the lesson that introduces the module's central idea (usually its first lesson), keyed by that
lesson's id. 80–110 seconds: **5 to 8 scenes**, about **220–270 words** of narration in all, at most 45 words a scene.

- `title`: the concept (2–5 words). `subtitle`: the module's angle, one line.
- Each scene: `heading` (the chapter name, shown on screen), `say` (the narration), `visual` (one panel), and
  optional `captions` (the written form of each sentence, one per sentence of `say`, for when spoken and written
  forms differ, as with code).
- **The arc**, as in the example:
  1. *Hook*: a question, a surprising number or a short story from the instructor's world (`hook` or
     `statement`). Make the learner want the answer.
  2. *Why it matters / the problem* (`compare`, `bars`, `statement`).
  3. *The mechanism* (`steps`, `blocks`, `compare`): how it works, one step at a time.
  4. *A concrete example* with numbers (`stats`, `bars`, `blocks`, `table`).
  5. *In practice*: the code or tool from the lesson (`code`, `steps`), or the pitfalls (`list`).
  6. *Recap* (`list` of 3–4 checks). The instructor may end with their signature phrase.
- **`say` is written to be read aloud**: no code, brackets, underscores or symbols. Say "cross val score", "cv equal
  to five", "ninety-five percent", "Stratified K Fold"; put the written form in `captions` and the code in the
  visual. Short sentences. Contractions are fine. Each sentence ends with `.`, `?` or `!`.
- The visual shows exactly what's being said, appearing part by part as the scene plays (so put a scene's parts
  in the order they're mentioned).

### Instructor-written explainers

A module with no reviewed explainer (in any of its lessons) gets one from its instructor the first time a learner
opens the module's first lesson: `POST /api/lessons/{id}/explainer` asks `tutor.design_explainer` (the rules above,
in `EXPLAINER_RULES`, returned as a JSON string and checked against `visuals.Explainer`), keeps it in
`module_explainers` per instructor, and returns it with `"voice": "device"`. Demo mode uses `offline_explainer`.
If it doesn't fit the format the lesson simply shows no video. An explainer without narration (reviewed or written
this way) plays on the learner's device voice: `visuals.js` estimates the timing from the words and paces the scenes
to the speech, using the instructor's `persona.voice` (language, rate, pitch).

### Short explainer videos between a lesson's sections

Every course lesson also gets 1 or 2 short clips (2 to 4 scenes, 20 to 40 seconds; `visuals.Clip`), each for one of
its sections. Its instructor makes them right after writing the lesson, in the background (`learning.clips_job`,
`tutor.clips_for_text` with `CLIP_RULES`), from the lesson as written, so they also come to lessons written before.
Each names its section's heading (clips naming no heading are dropped) and the page puts it after that section,
after any figures there. In a lesson the learner had opened before its clips were made, only in sections they
haven't read, with a notice (`lesson_progress.clips_seen_at`). Kept in `lesson_clips` per instructor; if none could be
made, tried again after a day. Narrated like the explainers (as `<lesson id>.c<n>`), with quicker title and end cards.

## Narrating and building an explainer

**On the server, by itself:** with `ELEVENLABS_API_KEY` set in the host's environment, `app/narration.py` narrates any
explainer the device has been reading (reviewed or instructor-written) the first time it's shown, with the same
voices and the same track-building code as below, and keeps it in `explainers/` beside the database. It stays within
`AIET_NARRATION_MONTHLY_CHARACTERS` a month (100,000 unless set), narrates each explainer once, and never repeats a
failed request. Needs ffmpeg (in the Docker image). The steps below are for narrating reviewed explainers by hand
into `static/explainers/`.

1. The voice: `app/course_visuals/voices.json` gives each instructor's ElevenLabs `voice_id` (the module's
   `instructor`, else the course's first instructor).
   `python scripts/visuals/narrate.py plan <course-slug>` lists what's left to narrate, with the voice and each
   scene's text (scenes whose clip is already downloaded are left out, so a stopped run carries on without paying twice).
2. For each scene in order, generate speech of exactly its `say` with the ElevenLabs connector
   (`creative_generate_speech`: `model_id` `eleven_v4`, `generations_count` 1, the instructor's `voice_id`; one flow
   per course). Never call it twice for the same scene to retry: each call is charged.
3. When they're done (`creative_get_flow_run_status`), download each `content_url` to
   `scripts/visuals/clips/<course-slug>/<lesson id>/s1.mp3`, `s2.mp3`, … (scene order) with
   `python scripts/visuals/narrate.py fetch <course-slug> <lesson id> 1=<url> 2=<url> …`. The clips aren't kept in git.
4. `python scripts/visuals/build_audio.py <course-slug>` writes `static/explainers/<course-slug>/<lesson id>.m4a`,
   its captions (`.vtt`) and the timings into the course's visuals file. Then check the file again.

To render an explainer as an MP4 (for YouTube), see `render_mp4.js`.

## Working files

- `prompts/author.md` and `prompts/narrate.md`: the briefs given to Claude to write, or to narrate, one course
  (replace `{SLUG}`). They're how the first 12 courses were done.
- `queue.txt`: the order the courses are being done in.
- `drafts/`: courses written but not yet reviewed. Write a course here first: `python -m app.visuals check
  scripts/visuals/drafts/<slug>.json` checks a draft, and only a draft that passes and looks right moves to
  `app/course_visuals/` (a file there that fails the check stops the site from starting).
- `preview.js`: renders a course's infographics and explainer scenes to PNG so you can look at them:
  `node scripts/visuals/preview.js scripts/visuals/drafts/<slug>.json /tmp/visuals-review/<slug>`, with a static
  server running from `ai-every-time/` (`python3 -m http.server 8790 --bind 127.0.0.1`).
