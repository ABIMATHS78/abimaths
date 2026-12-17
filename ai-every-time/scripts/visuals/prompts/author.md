<!-- The brief given to a writer agent for one course. Replace {SLUG} with the course slug (see ../queue.txt for the order). -->

Write the course visuals for the AI Every Time course `{SLUG}`: an infographic for every lesson and an explainer-video script for every module. Writing only: no narration, no git commits.

Where things are (the repo checkout, app in ai-every-time/):
- The guide you must follow exactly: ai-every-time/scripts/visuals/README.md (read it first, fully).
- The format and its limits: ai-every-time/app/visuals.py.
- The approved example to match in quality and style: ai-every-time/app/course_visuals/feature-engineering-model-evaluation.json (lesson course-feature-engineering-model-evaluation-3-1: its infographic and its explainer).
- The course: ai-every-time/app/course_data/{SLUG}.json (modules → lessons with objectives, key_points, walkthroughs; labs; instructors; a module's `instructor`, else the course's first instructor).
- Instructors' personas (country, bio, interests, teaching style, signature phrase): ai-every-time/app/starter_companions.py (keyed by slug) and app/starter_companions.csv.

What to write: draft it at ai-every-time/scripts/visuals/drafts/{SLUG}.json (start from a copy of ai-every-time/app/course_visuals/{SLUG}.json if that exists: never remove or rewrite entries already there). Work on the draft only; the repo copy is what the live site loads, so it must never hold a file that fails the check. When the draft passes the check and the render (below), copy it to ai-every-time/app/course_visuals/{SLUG}.json as your last step. It holds:
1. `infographics`: one for EVERY lesson of the course, keyed by lesson id `course-{SLUG}-<module>-<lesson>` (1-based).
2. `explainers`: one per module, keyed by the id of the lesson that introduces the module's central idea (usually its first lesson). Narrated by that module's instructor: write `say` in their voice, drawing hooks and examples from their persona (their country, work and interests) where it fits naturally, as the example does with Zawadi's camera traps. 5–8 scenes, ~220–270 words in all, following the arc in the guide. A module that already has an explainer keeps it.

Quality bar (this is what learners see):
- Every fact, number, API and code line comes from the lesson's own content (objectives, key_points, walkthrough, lab) or is plainly an illustrative example consistent with it. Code must be correct and runnable for the library the lesson uses. Don't invent statistics or claims.
- Specific to the lesson, not generic. Each panel teaches something; notes say what to notice.
- Visual variety: across an infographic, mix panel kinds (at least one that shows the idea — blocks, bars, steps, compare, stats, table — and one practical — code, list, definition). Across an explainer, a different visual for each scene, matching exactly what that scene says, in the order it's said.
- `say` is for the ear: no code, symbols, underscores or brackets; spell out what's spoken ("cross val score", "cv equal to five", "ninety-five percent"); short sentences, each ending in . ? or !; use `captions` (one per sentence) when the written form differs.

Check as you go and at the end, fixing everything it reports:
  cd ai-every-time && python -m app.visuals check scripts/visuals/drafts/{SLUG}.json
(and once copied in, the same with just {SLUG}).
It must print ✓ with an infographic for every lesson and one explainer per module.
Then render everything and look at it: `node scripts/visuals/preview.js scripts/visuals/drafts/{SLUG}.json /tmp/visuals-review/{SLUG}` (from ai-every-time/) (it needs the static server on port 8790; if `curl -s localhost:8790/static/visuals.js` fails, start it in the background from ai-every-time/ with `python3 -m http.server 8790 --bind 127.0.0.1`). Fix everything it prints, and open a few of the PNGs it writes (i-*.png infographics, x-*-sN.png explainer scenes; the captions in those are placeholders, ignore them). Prompts, emails and other plain text in a code panel take `lang` "text". Write the JSON with 1-space indentation and UTF-8 (ensure_ascii False). In the repo, write only that one file (as your last step): not visuals.js, visuals.css or anything else in the repo, and not the README or HANDOFF (I update those). If the format or the player seems to need a change, say so in your report.

Report back in a few lines: the counts, the lesson each explainer is attached to, its title and narration length in words, and anything in the course you were unsure about.
