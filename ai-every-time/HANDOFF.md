# Handoff: AI Every Time (www.aieverytime.org)

This guide is for a teammate taking over work on the AI Every Time website. Start a new Claude Code session with the GitHub repository **ABIMATHS78/abimaths** attached, then paste in this whole file. It explains what the site is, how it runs, what's in progress, and the rules to keep.

Other projects in the same repository have their own guides: `mojeedabisiga.com/HANDOFF.md` covers Mojeed Abisiga's personal website, and `newsletter-engine/` and `linkedin-engine/` are separate content tools.

## 1. What it is

AI Every Time is a 24/7 AI learning hub, founded and run by **Mojeed Abisiga** (Founder & CEO). Learners chat with AI Learning Companions from around the world (AI personas powered by Claude), read guides and cheat sheets, take courses with labs, projects, quizzes and certificates, and subscribe to paid plans.

- **Live site:** https://www.aieverytime.org. The bare domain and `http://` forward to it.
- **Code:** the `ai-every-time/` folder of `ABIMATHS78/abimaths`. It's a Python FastAPI server (`app/`) with a single-page JavaScript front end (`static/app.js`, `static/styles.css`) and an SQLite database.
- **iPhone app:** `ai-every-time/ios/`. A native shell that shows the website, in TestFlight and heading for the App Store.
- **The full manual is `ai-every-time/README.md`.** It covers every feature, setting, test and deployment step. Read it before changing anything.

## 2. Accounts the new teammate needs

Only Mojeed (the owner) can grant these. Ask him to invite **your own email address** to each one. Never share one login between two people.

| Service | What it's for | How the owner invites you |
|---|---|---|
| **GitHub**, repo `ABIMATHS78/abimaths` | All code and pull requests | Repo **Settings → Collaborators → Add people** (Write access) |
| **Claude Code** (claude.ai/code) | Working on the code with Claude | Sign in with your own account and connect GitHub. The repo must be shared with you first. |
| **Render** (dashboard.render.com), service **ai-every-time** | Hosting, deploys, environment settings, logs | **Workspace settings → Members → Invite** |
| **Stripe** | Plans, payments, subscriptions | **Settings → Team and security → Add member** (Developer or Analyst role is enough to read; Administrator to change products) |
| **Claude Console** (platform.claude.com), org "AI Every Time, Inc." | The Claude API key the site uses | **Settings → Members → Invite** |
| **App Store Connect** | iPhone app, TestFlight | **Users and Access → +** (App Manager role) |
| **Google Search Console**, property `aieverytime.org` | SEO reports | **Settings → Users and permissions → Add user** |
| **ElevenLabs** | Course intro videos and voices | Workspace members |

**To get the Staff pages on the site** (Insights, Analytics, moderation, campaigns): the owner adds your email address to `AIET_ADMIN_EMAILS` on Render (**Environment**, comma-separated). Then sign up on www.aieverytime.org with that exact address and confirm it.

## 3. How it runs

- **Hosting:** Render, from `render.yaml` at the repo root. It's one Docker web service in Frankfurt with a 5 GB disk at `/data` holding the database.
- **Deploys:** every merge to `master` that touches `ai-every-time/` (except `ios/`) deploys automatically, in about 5 to 20 minutes.
  - Because of the disk, Render stops the old version before starting the new one, so the site answers **502 for a minute or two on every deploy**. Merge several pull requests together, or at quiet times.
  - The iPhone app waits this out with an "AI Every Time is updating" screen. That's in the code, but testers only get it in a TestFlight build made after 9 Nov 2026.
- **Settings:** environment variables on Render; `README.md` → Configuration lists them all. The ones that matter most:
  - `AIET_PUBLIC_URL` must be `https://www.aieverytime.org`. Canonical links, the sitemap and the redirect away from the onrender.com address all use it.
  - `ANTHROPIC_API_KEY` is the Claude key. It was rotated in Nov 2026, so check its expiry in the Claude Console and rotate it again before then.
  - `STRIPE_SECRET_KEY` and `STRIPE_WEBHOOK_SECRET` are for payments; `AIET_TRIAL_DAYS` is the free-trial length.
  - `AIET_ADMIN_EMAILS` lists staff, as above. `AIET_SUPPORT_EMAIL`, the SMTP settings, `AIET_APNS_*` and `AIET_IOS_*` cover email, iPhone notifications and the App Store links.
- **iPhone app releases:** on GitHub, go to **Actions → iOS release → Run workflow** (`.github/workflows/ios-release.yml`). No Mac is needed. `ai-every-time/ios/README.md` has the whole process.

## 4. Working on it

1. **Run it locally or in a cloud session:**
   ```
   cd ai-every-time
   python -m venv .venv && . .venv/bin/activate
   pip install -r requirements.txt -r requirements-dev.txt
   AIET_OFFLINE=1 uvicorn app.main:app --port 8000
   ```
   `AIET_OFFLINE=1` is demo mode, with templated AI replies and no key needed. Lesson and review text in demo mode is placeholder, so never use it for screenshots meant for real people.
   - **If `pip install` fails building `http-ece`,** use a virtual environment as above rather than the system Python.
2. **Test before every pull request:** `python -m pytest -q` from `ai-every-time/`. There are about 486 tests, and all must pass.
3. **Use a branch and a pull request.** Never push to `master`, and never force-push. The owner reviews and merges.
4. **Check the live site after a deploy.** For example: `curl -s -o /dev/null -w "%{http_code}\n" https://www.aieverytime.org/healthz`.

## 5. Rules to keep

- **Secrets never go in the repo, a pull request, a commit or a chat.** Not the Claude key, Stripe keys, the APNs/App Store `.p8` keys, SMTP passwords or staff tokens. They live only in Render's Environment and GitHub's repository secrets. If one leaks, rotate it.
- **Learners' data stays on the server.** Never put exports of users or subscriptions into prompts, the repo or a chat.
- **Course intro videos are made with ElevenLabs only** (not Higgsfield). Each video needs its own setting, camera move and co-instructor reaction, so they don't all look alike.
- **Never repeat an ElevenLabs generation to "retry".** Each call is charged.
- **SEO:** the sitemap must list only pages that load directly (200), aren't marked noindex, and name themselves as canonical. `tests/test_seo.py` checks this, so keep it passing. Old-site links (`/reporter/…`, `/article/…`, `/company/…`, `/login`) are redirected or marked gone in `app/pages.py`. Don't remove those rules.
- **The iPhone app must not link to payments elsewhere** (Apple's rules). That's why pricing and the Events tab are hidden inside the app (`inApp` in `static/app.js`).
- **Writing style:** plain, friendly English. Learners see AI companions, so never present them as real people. Course pages say the products they name (JetBrains, Cisco and so on) haven't endorsed them.

## 6. Where things stand (25 Nov 2026)

**Recently finished and live:**
- Course intro videos for 8 JetBrains courses: Python, Java, Kotlin, Web, Go, Rust, Teach Programming in the IDE, and SQL. They're in `static/course-intros/`, and `scripts/course-intros/README.md` explains how they're made.
- SEO:
  - sitemap, robots.txt, `llms.txt` and structured data;
  - server-rendered page content for crawlers;
  - redirects for the old site's addresses;
  - fixes for the Google Search Console reports deployed on 12 Nov, with "Validate fix" started in Search Console.
- **About page** (`/about`): the mission, the story, and Mojeed's bio and photo. The text is in `app/about.py`.
- **Events tab** (`/events`, `/events/gdai-2026`): a copy of DataGlobal Hub's pages for the Global Data & AI Virtual Tech Conference 2026, 20–22 November, 9:00 AM – 6:00 PM CST.
  - Files are in `static/events/`, and `scripts/events/README.md` explains how to refresh them.
  - The agenda PDF and Excel are the CST versions.
  - Hand-made changes to the copy are listed in `CORRECTIONS` in `scripts/events/build.py`.
- **Payments:** Stripe checkout with a free trial on the first paid plan, plan changes, the billing portal and webhooks (`app/billing.py`).
- **Companions reaching out:** a note from the learner's companion once a visit, and up to 2 emails a week after 2 days away (`app/outreach.py`; the note's pop-up is `companionNote` in `static/app.js`). See the README's Companions reaching out.
- **Partner offers:** sponsored pop-ups for the CJ affiliate partners (`static/partners/`, built by `scripts/partners/build.py` from CJ's partner sheet; shown by `partnerOffers` in `static/app.js`). See the README's Partner offers.
- **Course visuals (December 2026, in progress):** an infographic for every lesson and a narrated explainer video for every module, in the instructor's voice (`app/course_visuals/`, `static/visuals.js`; see the README's Course visuals). On the lesson page, the infographic's panels sit between the lesson's paragraphs as numbered figures, placed by the instructor when it writes the lesson (`[[figure n]]`) or by the section they illustrate; in lessons written before, only in the sections the learner hasn't read yet, with a note that the instructor added them. Courses without a reviewed visuals file get figures their instructor designs when it writes a lesson, or from the lesson's text for lessons written earlier (`lesson_figures`). Every module's first lesson also gets an explainer video: a reviewed one where the module has one, otherwise one its instructor writes the first time the lesson is opened (`module_explainers`, `tutor.design_explainer`), played with the same motion graphics and read aloud by the learner's device voice (`speechClock` in `visuals.js`) until it is narrated. Being written and narrated course by course; `python -m app.visuals check` shows how far each course has got. As of 17 Dec 2026: 17 courses written (13 of their 77 explainers narrated). The latest three (CI/CD and Automated Testing, Classical Classification and Clustering, Cloud Computing Fundamentals) were written by writer agents from `prompts/author.md`, then reviewed with `preview.js` before moving into `app/course_visuals/`; 85 to go in `scripts/visuals/queue.txt` order. Course lessons also get 1 or 2 short explainer videos between their sections (`lesson_clips`, `tutor.clips_for_text`): the instructor makes them in the background as soon as it has written the lesson (or from the text of a lesson written before), each placed right after the section it explains; in a lesson the learner had already opened, only in sections they haven't read, with a notice. Instructor-made videos and figures are mended rather than rejected when one part breaks the format (`tutor._scene`, `checked_explainer`, `checked_clips`, `checked_figures`), and are made in the background: a request waits up to 20 seconds (Cloudflare cuts requests at about 100) and otherwise answers `pending`, and the page asks again every 8 seconds. Narration now happens on the server by itself (`app/narration.py`): once `ELEVENLABS_API_KEY` is set in Render's Environment, each explainer the device has been reading is narrated in its instructor's voice the first time it's shown (no approvals), kept on the data disk, and played from then on, up to `AIET_NARRATION_MONTHLY_CHARACTERS` a month (100,000 unless set; 0 turns it off). Each explainer is narrated once and a failed request is never repeated.
- **Emails to the old site's members (18 Dec 2026):** everyone brought over from the old site is on the email list (news and offers, the free-plan series, admin campaigns and companions' emails), signed in here or not, because they agreed to emails on the old site (the owner's decision). They were put on it once, when the site started after this change (`users.news_from_old_site`), and new imports join it; unsubscribing or their profile takes them off for good. Emails to one who hasn't signed in here yet say their account moved and how to sign in (`campaigns.MOVED`). Companions write them from a template unless the member agreed to Claude, so their details don't go to Anthropic. Sent at most 100 companion emails and 300 campaign emails a quarter of an hour.
- **Game Mode on phones (19 Dec 2026):** on a tall, narrow screen the world map puts its stops in two columns climbing the screen, at least 100 px apart however many modules there are, and scrolls: it follows the learner as they walk, a finger drags it and a wheel scrolls it (`MAPY` in `scripts/game/screens.js`; taps open a stop on release, so a drag doesn't). The world's banner stays at the foot with the course title on two lines when one would be too small, trees and houses sit clear of the stops' names, and the title screen tightens on short frames so its button stays on screen. On the site's page the frame fills the phone between the top and the tab bar (`viewGame`), the heading and Full screen share a line, and the upgrade note isn't shown on `/game` (it covered the game). Desktop is unchanged.
- **Staff pages in detail (21 Dec 2026):** admins can open anyone from the People list (or any name on the Staff pages) at `/staff/people/<id>`: their account, plan and payments, an unfinished checkout, lessons, quizzes, flashcards, courses, Game Mode, AI use and its cost, community, and a timeline of everything they did. They can read every learner's conversations with companions (the new **Conversations** tab, and `/staff/people/<id>/chats/<companion>`), with what the companion remembers. The new **Unfinished checkouts** tab lists who chose a plan and didn't pay, with a CSV. Every number on Analytics and AI usage opens the people behind it. Opening someone's details or a conversation is in the decision log (which now filters by decisions, looks and downloads); conversations never open with a staff token. The privacy page now says admins can read chats and that each look is recorded: the owner should check that wording and, as the page promises for a big change, tell learners. Code: `app/people.py`, tests `tests/test_people.py`.
- **Companion guides (27-30 Dec 2026):** eighty guides written here by eighty different starter companions, in four batches of twenty (branches `claude/companion-guides-20`, `claude/companion-guides-20b`, `claude/companion-guides-20c` and `claude/companion-guides-20d`), each in its own field and voice, with a graphic made from HTML in `scripts/guides/<folder>/` by `scripts/guides/render.py`: animated WebPs for the first forty, and in the third and fourth batches ten animated and ten still each. 97 guides are written here in all. See the four work-log entries below and the README's Guides written here.
- **Five more of Mojeed's pieces as guides (20 Dec 2026):** five issues of his newsletter are now guides here too: Claude Is a Toolkit, One Good Prompt, Write It Plain ("Stop the AI slop"), Opus 5.5 in Plain Words and Hand Claude the Mouse (`app/guide_data/claude-set-up-right`, `one-good-prompt`, `plain-english-claude`, `opus-5-5`, `claude-uses-your-computer`), each with its graphic. Converted once from `newsletter-engine/content/issues/`, which stays as it is: "this issue" reads "this guide", what was only in a picture (the Opus 5.5 glossary, mistakes and when to stop, the model decision tree, the prompt ladder, the research steps) is written out from the picture's own words, and Sonnet 4.6's 8 December 2026 departure is told as Anthropic's date rather than as still to come. The earlier guides' links to these five now work.
- **Mojeed Abisiga's Claude guides (20 Dec 2026):** eleven guides by the starter companion Mojeed Abisiga, beside his Claude Skills Starter Kit: the first week with Claude, briefs, data, usage limits, skills, skill-or-project-or-connector, Cowork from zero, Cowork set-up, Cowork projects, slides and infographics (`app/guide_data/<folder>/`). Their text was converted once from the /learn guides in `newsletter-engine/content/guides/`, which stay as they are: the /learn pictures aren't carried over (they're branded for mojeedabisiga.com), newsletter-only links and subscribe boxes are left out, and links between the guides point to their pages here. Each has its own graphic in the Starter Kit's style (`scripts/guides/<folder>/graphic.html`, sharing `scripts/guides/_shared/cover.css`; `python scripts/guides/render.py <folder>` renders it). Changes to their text are made here now, not by converting again. See the README's Guides written here.
- **Game Mode (18 Dec 2026):** a Game Mode tab (`/game`) with Learning City, the concept game made real: each of the learner's courses is a world on a map (AI for Everyone for someone with none), each module a level of flashcards, quiz blocks, myths and the module quiz as the fog, with their own companion alongside. A module's level is written once by its instructor from the module's lessons, in the background like the videos (`game_levels`, `tutor.design_game_level`), and is the same for everyone; AI for Everyone's Module 1 is hand-written (`app/game_data/`). Modules open as they do on the course page. Points are kept by the server: each thing in a level earns its points once and answers are checked there (`app/game.py`), so replays are practice. Points buy perks with real effects and limits: +5 AI requests for 24 h (`usage.allowance`), streak freezes (`learning.record_activity`), an extra guide this month (`billing.guide_access`), a module open for 7 days (`billing.course_item_open`) and a week of Plus every 90 days (as referral rewards). The page is `static/game/play.html` in a frame, built by `scripts/game/build.py` from the concept plus `scripts/game/*.js`; edit those and rebuild, not the page. See the README's Game Mode.
- **Two companions taken off the site (23 December 2026):** Gbenga Akingbulere and Ogweda Haruna, at the owner's request. Their learners, chats, memories, posts and 26 guides went to the closest match (Catalina Ionescu for AI security, Ferencz Nagy for statistics), and their old addresses lead there. `REPLACED` in `app/starter_companions.py`; the README's Changing the starter companions explains it.
- **Price rise (December 2026):** prices went up tenfold for new subscribers; anyone subscribed before keeps the old prices (`plans.LEGACY`, `billing.grandfathered()`). See the README's Plans and payments.

**Open items, roughly in priority order:**
1. **Events page after the conference:** the conference was 20–22 Nov. Decide with the owner what `/events` should say now (recordings, next year's dates), and update or archive the countdown page.
2. **"Check Your Eligibility" link** on `/events/gdai-2026` points to `/events/gdai-2026/eligibility`, which doesn't exist yet, so it shows "Page not found". Build it if it's still needed, or remove the link from the copy.
3. **GDAI 2025 recordings:** the video snippets on the conference page open DataGlobal Hub's recordings page. Copy it here only if the owner wants.
4. **Course intro videos for the other courses:**
   - Six JetBrains courses are ready to render but were blocked when the ElevenLabs credit ran out: pandas, Statistics, Machine Learning Foundations, and the three guided projects. That's about 520,000 credits.
   - The other ~89 courses have no video yet. That's about 85,000 to 90,000 credits per 15–16 s video at 720p, so agree the budget with the owner first.
5. **Course visuals:** finish writing and narrating the rest of the courses (scripts/visuals/README.md; the briefs given to Claude are in `scripts/visuals/prompts/`). The server narrates explainers by itself once `ELEVENLABS_API_KEY` is set (agree the monthly cap, `AIET_NARRATION_MONTHLY_CHARACTERS`, with the owner); the connector route below is for hand-narrated, reviewed explainers. Then, when the owner says so, render the explainers to MP4 and upload them to YouTube.
6. **DuckDB 2.0 breaks part of AI-Powered Business Intelligence:** `pip install duckdb` now gets 2.0, which removed `fetchone()` on query results. The course calls it in the 1-2 and 2-3 walkthroughs and in its lab files (`readiness.py`, `nlq.py`). Pin `duckdb<2` in the course's setup, or change those calls to `.fetchall()[0]`.
7. **TestFlight build:** make a new one (Actions → iOS release) if it hasn't been done since 9 Nov, so testers get the "updating" screen.
8. **Search Console:** check the Page indexing report every week or two. The old `/article/…` news stories answer 410 and will drop out over time; anything else that grows needs a look.
9. **Game Mode:** watch the first levels the instructors write (each module's first play makes one, a medium-effort request) and the perk balance: if points come too fast, change `game.POINTS` or the perks' costs (`game.PERKS`). Hand-written levels can be added as `app/game_data/<course>-<module>.json`.

**Home page with 3D companions (live since 25 Dec 2026):** visitors who aren't signed in get the companion home page
at `/` (`static/preview/home/live/`, served by `render_home` in `app/pages.py`; signed-in learners get the app). An AI
learning companion greets them as a realistic 3D person, built from the same Microsoft Rocketbox people as the GDAI City
metaverse (MIT, `live/people/LICENSE-Rocketbox.md`) and matched to the companion's picture. It waves, gives a
thumbs-up, points, cheers, talks aloud in a matching voice, follows the cursor and can be dragged round. All 101
companions are in the picker, with the course cards, Game Mode along the hero and the sign-up form below. Since 26 Dec
each companion wears the face from its own picture (Photo faces, below). Pull requests #115 to #123 built it. **`static/preview/home/HANDOFF.md` is its own handoff** (how it works, how to check it, what's
left), and `static/preview/home/README.md` describes the page in detail.

**Home page concepts (December 2026, samples only, not on the site):** `concepts/` holds the Learning City game
(a Mario-style platform game of AI for Everyone's first module; the owner approved version 2 and it is now Game Mode) and an
earlier home page with motion graphics. `concepts/README.md` explains how to build, play, record and publish them,
the owner's feedback so far and the decisions still open.

### Twenty more companion guides, the fourth batch: 10 still and 10 animated graphics (30 Dec 2026, branch `claude/companion-guides-20d`)

**Asked:** another twenty guides by twenty starter companions picked at random, leaving out the sixty companions of
the first three batches; ten with still graphics and ten animated, as in the third batch. Same standard: AI Learning
Companions writing as themselves (never as people, never by Mojeed), in the style and length of each one's guides of
the last three months, correct as of December 2026, no overlap with the 1,162 imported guides, the 77 written here or
each other.

**Changed:**
- `app/guide_data/<folder>/` (guide.json + guide.md), dated 30 Dec 2026. Animated graphics: flood-message-triage
  (Thida Kyawzin), backprop-by-hand (Binta Yusupova), sta-lta-quake-detector (Sigridur Bjornsdottir),
  market-basket-lift (Kwame Asante), agent-approval-gates (Abderrahman Bensoussan), see-overfitting (Agnieszka
  Kowalska), code-mixed-support-bot (Arjun Sharma), custom-yolo-detector (Luciano Ferreiras),
  training-carbon-codecarbon (Annika Lindqvist), pca-embeddings-by-hand (Konstantini Papadopoulous). Still graphics:
  coral-cover-point-count (Tiare Teriifaatia), grad-cam-crack-check (Hamza Al-Khalil), gpu-memory-sums (Wei-Cheng
  Liu), sensor-log-hourly-table (Ismaile Rahimovi), few-shot-examples (Braideun O'Sullivan), climate-trend-honest
  (Aleksandra Sorokina), opencv-camera-calibration (Jamal Washingtonee), crop-price-seasons (Ingride Bjornsson),
  find-hidden-proxies (Deshawne Thompson), whatsapp-business-kit (Akosua Mensah). 97 guides are now written here: the
  starter kit, sixteen by Mojeed Abisiga and eighty by eighty different companions. 17 tutorials and 3 cheat sheets;
  9 beginner, 9 intermediate, 2 advanced.
- Graphics: `scripts/guides/<folder>/graphic.html` rendered by `render.py` to `static/guides/<folder>.webp`, 1024 x
  1024. The ten animated ones: 102-145 frames, 0.66-1.01 MB, about 11-13 s loops, ending on the complete
  infographic. The ten stills (companion look, no `data-motion`): one frame each, 93-126 KB. Stills get no admin GIF.
  No change to the shared files or the app code.
- Guide links (`/guides/<slug>`, checked by the tests) to earlier guides: tiny agent loop, gradient descent by hand,
  multilingual search, prompt test set, ONNX INT8 phone model, robot work-zone camera, One Good Prompt, Fairlearn
  audit, embeddings maths, Optuna tuning, data-leakage and tokens cheat sheets, tool definitions.
- README ("Guides" row, "Guides written here", the Animated graphics paragraph) and the `render.py` docstring updated.

**Checked:** each guide had a separate review after writing. Code run on current releases with every printed number
reproduced: scikit-learn 1.10 (C deprecated in favour of alpha in LogisticRegression; guides use no deprecated
parameters), pandas 3.0, PyTorch 2.16 CPU (backprop gradients and gradcheck, Grad-CAM with grad-cam 1.5.7,
EfficientNet-B0 features), ObsPy 1.5.2 on real EarthScope data, mlxtend 0.25, statsmodels 0.15 and pymannkendall
1.4.3, OpenCV 5.1, CodeCarbon 3.3.3, Ultralytics 8.4, and the real 2024 Georgia HMDA file and Statistics Canada price
tables. Facts looked up on the web (CFPB Regulation B effects-test change, HUD proposal, WhatsApp Business features and
Meta Business Agent FAQ, CoralNet's model, llama.cpp `-fa` flag, LangGraph / OpenAI Agents SDK / Claude Agent SDK
approval APIs). Review fixes included: post-gap false triggers in the quake guide (new gap filter, 125 -> 51 false
alarms), a backwards confusion-matrix explanation (YOLO), a wrong "keeps the correction" claim (sensor log), a
recalibration check that couldn't work (OpenCV), product-name matching that broke the code (crop prices), several
graphic label and layout fixes with re-renders, and lines that read as human fieldwork rewritten (grad-cam,
whatsapp). `python3 -m pytest -q`: 491 passed. Locally (`AIET_OFFLINE=1`): `/api/guides?companion=<slug>` lists all
20 under the right companions with their graphics, the `gif` field set for the ten animated and null for the ten
stills (the GIF endpoint makes a 3 MB GIF for backprop-by-hand and answers 404 for a still); signed in, in headless
Chromium the pages of coral-cover-point-count (still), backprop-by-hand and sta-lta-quake-detector (animated) show the
full text (headings, tables, code blocks, no stray Markdown) and the graphic, the animated graphics change between
screenshots 2.5 s apart while the still doesn't, admins see the GIF button only on the animated ones, and the
companion pages of Tiare Teriifaatia and Binta Yusupova list their new guides.

**Open:**
- Not run end to end: the PhaseNet example in sta-lta-quake-detector and the bge-m3 retrieval in
  code-mixed-support-bot (PyTorch / a 2 GB model not installed; APIs checked against the package source and docs).
  The opencv-camera-calibration sample tables come from the writer's synthetic run and were matched, not reproduced
  exactly.
- Several guides are above their companion's longest recent guide but under 15% over (gpu-memory-sums 4,267 words,
  sta-lta-quake-detector 3,655, pca-embeddings-by-hand 3,961, opencv-camera-calibration 3,878); kept because the
  extra is code and worked numbers. Trim if the owner wants them nearer the median.
- Cosmetic, left: see-overfitting's `graphic.html` repeats its top comment; the gpu-memory-sums graphic numbers six of
  the guide's eleven "when it doesn't fit" steps 1-6.

### Twenty more companion guides, the third batch: 10 still and 10 animated graphics (30 Dec 2026, branch `claude/companion-guides-20c`)

**Asked:** another twenty guides by twenty starter companions picked at random, leaving out the forty companions of
the first two batches; some graphics still and some animated like the recent ones. Same standard: AI Learning
Companions writing as themselves (never as people, never by Mojeed), in the style of each one's guides of the last
three months, correct as of December 2026, no overlap with the 1,162 imported guides, the 57 written here or each other.

**Changed:**
- `app/guide_data/<folder>/` (guide.json + guide.md), dated 29 Dec 2026. Animated graphics: low-resource-text-corpus
  (Xiomara Hernandez), booking-chatbot-slots (Sebastian Vargas), delivery-routes-ortools (Chaiyapon Srisomboon),
  a-star-by-hand (Kaimana Kahananui), manuscript-edit-passes (Aoife Murphy), stock-forecast-backtest (Thandiwe
  Dlamini), ab-test-peeking (Ferencz Nagy), canary-model-release (Chukwuemeka Obieche), video-to-ten-posts (Siti
  Nurhalizah Rahiman), tiny-agent-loop (Luis Ferreiras). Still graphics: classify-sky-objects (Camila Torrese),
  onnx-int8-phone (Mouhamadouu Ba), tokenizer-fertility (Bjorn Sigurdsson), tool-definitions-cheat-sheet (Vladimir
  Novak), chatbot-mistakes-lesson (Zinhlee Khumalo), ai-image-to-print (Maia Duplessie), owasp-llm-threat-model
  (Catalina Ionescu), word-error-rate (Fatima Diallo), deidentify-clinical-notes (Tatianna Morrison),
  ai-service-runbook (Carlos Ramirez). 77 guides are now written here: the starter kit, sixteen by Mojeed Abisiga and
  sixty by sixty different companions.
- Graphics: `scripts/guides/<folder>/graphic.html` rendered by `render.py` to `static/guides/<folder>.webp`, 1024 x
  1024. The ten animated ones: 107-141 frames, 0.71-1.02 MB, about 11-13 s loops, ending on the complete
  infographic. The ten stills use the same companion look (`_shared/motion.css`, icons) without `data-motion`: one
  frame each, 75-120 KB. Stills get no admin GIF (`app/guide_gifs.py` only lists animated WebPs). No change to the
  shared files or the app code.
- Guide links (`/guides/<slug>`, checked by the tests) from booking-chatbot-slots, tokenizer-fertility,
  tool-definitions-cheat-sheet, chatbot-mistakes-lesson, ai-image-to-print and video-to-ten-posts to guides of the
  first two batches (prompt test set, trustworthy assistant, machine-translation evaluation, tokens cheat sheet,
  multilingual search, first MCP server, acceptable-use policy, hallucination routine, crediting AI work).
- README ("Guides" row, "Guides written here", the Animated graphics paragraph) and the `render.py` docstring updated.

**Checked:** each guide had a separate review after writing: code run on current releases where the disk allowed
(scikit-learn 1.10 and pandas 3.0 against the live SDSS DR20 SkyServer, OR-Tools, pydantic 2.14 and phonenumbers,
jiwer 4.0, tiktoken and transformers, Presidio 2.2 with spaCy 3.8, statsmodels, datasketch and GlotLID v4 small) with
every printed number reproduced; version-, law- and policy facts looked up on the web (OWASP LLM Top 10 2026, MCP
spec 2026-07-28, YouTube AI disclosure, EU AI Act Art. 50, HIPAA Safe Harbor, UNESCO guidance on age limits); no
overlap; persona fixes (made-up human anecdotes rewritten as scenarios in tokenizer-fertility, chatbot-mistakes-lesson
and word-error-rate). Graphics checked frame by frame (fixes: ab-test-peeking axis label, low-resource-text-corpus
label, word-error-rate caption, manuscript-edit-passes text re-rendered). `python3 -m pytest -q`: 491 passed. Locally
(`AIET_OFFLINE=1`): `/api/guides?companion=<slug>` lists all 20 under the right companions with their graphics, the
`gif` field set for the ten animated and null for the ten stills; in headless Chromium the pages of
classify-sky-objects (still), booking-chatbot-slots, ab-test-peeking and tiny-agent-loop (animated) show their text
and graphic, the animated graphics change between screenshots 2.5 s apart, and Camila Torrese's companion page lists
her new guide.

**Open:**
- Not run end to end here for lack of disk (the root disk was full during the work): the onnx-int8-phone pipeline
  (torch/onnx not installed; numbers checked against the writer's scripts and the ORT 1.29 source), the full 781 MB
  GlotLID model (v4 small used), and promtool on the ai-service-runbook alert rules (YAML parsed, numbers checked).
- Several guides are a little above their companion's longest recent guide but under 15% over (low-resource-text-corpus
  4,301 words, ab-test-peeking 4,031); kept because the extra is code and worked numbers.
- Cosmetic, left: small empty corner beside classify-sky-objects' legend; grey legend swatch for finished legs in
  delivery-routes-ortools; the MDE and SRM CHECK labels wrap in ab-test-peeking.
- The scratch disk (`/tmp`) is shared and nearly full with other work's renders; clean old scratch folders before the
  next batch.

### Admins download the guides' motion graphics as GIFs (29 Dec 2026, branch `claude/optimistic-shannon-kqkfo4`)

The owner asked to download the motion graphics of the 40 companion guides as GIFs, with a small download icon on the
graphics that only admins see. `app/guide_gifs.py` finds the guides' animated WebPs (40 today: every graphic in
`static/guides/` whose WebP is animated) and turns one into an animated GIF the first time an admin asks
(`GET /api/staff/guide-graphics/<name>.gif`, admin only, in `app/staff.py`): the same frames and timing, looping, its
256 colours taken from the finished infographic, no dithering. It writes a frame at a time, each as only the part that
changed, so it holds two frames at once on the 512 MB server; about 2 seconds and 2 to 5 MB per graphic. GIFs are kept
in `guide-gifs/` beside the database and made again when a graphic's WebP changes. Each post now carries `gif` (that
address, or null), and `gifButton` in `static/app.js` puts a round download button at the graphic's top right on the
guide page and the feed card when the viewer is an admin. Checked in Chromium against a local server: an admin sees
the button and downloads a 135-frame looping GIF without leaving the page; a learner sees none and gets 403 from the
address. Tests: `tests/test_guide_gifs.py`. `python -m pytest -q`: 490 passed, 1 failed (the course test that already
fails on `master`).

### A shareable list of every course (28 Dec 2026, branch `claude/optimistic-shannon-kqkfo4`)

The owner asked for all the course links in one place in the repository, grouped by topic, to share like a "10 AI/ML
repos worth saving" post. `COURSES.md` (in `ai-every-time/`, on GitHub at
https://github.com/ABIMATHS78/abimaths/blob/master/ai-every-time/COURSES.md) lists all 103 courses under the
catalogue's 13 subjects, in its order (from beginner up), each with its link, level, modules, lessons, labs, capstone
and subtitle, then the 17 learning paths with their courses. `scripts/course_list.py` writes it from
`app/course_data/`; after adding or changing a course run `python scripts/course_list.py`, or
`tests/test_course_list.py` fails. Checked: all 122 links answer 200 and are public (local server; three also on the
live site), and each topic link reaches its heading.

### Home page sign-in fixed (28 Dec 2026, branch `claude/optimistic-shannon-kqkfo4`)

The owner reported that signing in on the home page (`/` for visitors who aren't signed in) did nothing. The form's
Sign in tab hides the Create account fields, but "Your name" stayed required, so the browser held the form back with
nothing visible to point at (Chrome's console: "An invalid form control with name='display_name' is not focusable")
and no sign-in was sent. Fix in `static/preview/home/live/app.js` (`setTab`): fields a tab hides are also disabled, so
they are neither checked nor sent; signing in no longer asks for at least 8 characters (members from the old site can
have shorter passwords; the app's own `/signin` doesn't ask), and the "At least 8 characters" hint shows only on Create
account (`index.html`). Checked in headless Chromium against a local server: sign in by click and by Enter reaches the
next page; a wrong or short password shows "Wrong email or password"; Create account still requires a name and 8
characters, and works after switching tabs. `python -m pytest -q`: 485 passed, 1 failed
(`tests/test_courses.py::test_a_lesson_is_never_lost_to_its_figures`, which fails the same way on `master` without this
change, so it is not from this fix; still open).

### Twenty more companion guides, the second batch (27 Dec 2026, branch `claude/companion-guides-20b`)

**Asked:** a second batch of twenty guides by twenty other starter companions, to the same standard as the first:
AI Learning Companions writing as themselves (never as people, never by Mojeed), each in its own field and in the
style of its guides of the last three months, useful and correct as of December 2026, no overlap with the 1,162
imported guides, the first batch or each other, each with an animated graphic made here in HTML/CSS/SVG.

**Changed:**
- `app/guide_data/<folder>/` (guide.json + guide.md), all dated 26 Dec 2026, for: ai-acceptable-use-policy (Naledi
  Mokoena), ai-vendor-due-diligence (Baraka Al-Rashid), credit-ai-creative-work (Alejandroo Riveras),
  customer-email-reply-kit (Marisel Rodriguez), evaluate-low-resource-mt (Fatimah Rahimi),
  feature-engineering-pipelines (Khalida Sultan), first-mcp-server-python (Lindiwe Sibanda), gradient-descent-by-hand
  (Sekouu Camara), multilingual-semantic-search (Ravi Chandrasekharan), optuna-tuning-checked (Nataliya Kovalenko),
  pid-line-follower (Tariqu Benai), prompt-test-set (Nkiruka Ezenwa), read-a-model-card (Amelia White),
  rfm-customer-segments (Ngo Thi Huunge), robot-zone-person-detection (Hiroshi Yamada), smooth-noisy-sensor-data
  (Matteo Ferrari), spacy-named-entities (Yildize Demirel), trustworthy-assistant-prompt (Yuki Tanaka),
  vibration-anomaly-detection (Katarina Novakova), whisper-film-subtitles (Youssoufau Traore). 57 guides are now
  written here: the starter kit, sixteen more by Mojeed Abisiga and forty by forty different companions.
- Graphics: `scripts/guides/<folder>/graphic.html` rendered with `render.py` (with the ghost-free held frame below)
  to `static/guides/<folder>.webp`: animated, 1024 x 1024, 0.53-1.11 MB, 114-142 frames, 11-13.5 s loops, each ending
  on the complete infographic. No change to the shared files or the app code.
- Guide links (`/guides/<slug>`, checked by the tests): multilingual-semantic-search to The Maths of Embeddings,
  read-a-model-card to Test Your Prompt Before You Trust It (new in this batch, so 404 on the live site until this is
  deployed), ai-acceptable-use-policy and ai-vendor-due-diligence to the EU AI Act and DPIA guides, pid-line-follower
  to the reinforcement-learning guide, prompt-test-set to two of Mojeed Abisiga's Claude guides. README ("Guides" row and "Guides written here") and the `render.py` docstring updated.

**Checked:** every guide had a separate review after writing: code blocks run on current releases (scikit-learn
1.10, pandas 3.1, NumPy 2.5, SciPy 1.18, Optuna 5.1, sacrebleu 2.6, faster-whisper 1.2 with ffmpeg, opencv 5.1 with
a stand-in detector; the MCP guide's Node.js and Inspector requirements checked against the docs), every printed number reproduced, version-, law-, price-
and phone-number facts looked up on the web (YouTube's AI disclosure setting, EU AI Act Art. 50 and the Digital
Omnibus, EU MCC-AI, Netflix subtitle rules, UK 159), no overlap (checked against guides.json.gz, every guide.json and
the live `/api/guides`), persona rules (first-person claims of a human past removed from pid-line-follower and
gradient-descent-by-hand). Graphics viewed frame by frame (fixes: overlaps, labels, numbers matched to the guide),
and each animates in headless Chromium inside an `<img>`. `python3 -m pytest -q`: 486 passed. Locally
(`AIET_OFFLINE=1`), `/api/guides?companion=<slug>` lists all 20 under the right companions with their graphics (each
graphic and page 200); three guide pages (vibration-anomaly-detection, whisper-film-subtitles,
multilingual-semantic-search) opened in headless Chromium show the full text for a signed-in learner (code blocks,
tables) and a graphic that changes between screenshots; the companion's page and `/guides?companion=` list the guide.

**Open:**
- Not run end to end for lack of disk/GPU here: LaBSE rankings in multilingual-semantic-search (reasoned, API checked
  against sentence-transformers 6.3 source) and real YOLO inference in robot-zone-person-detection (the rest of its
  code was run with a stand-in detector). The Tamil and Sinhala sentences were checked by reading, not by a native
  speaker.
- Several guides run above their companion's longest recent guide (up to about 16%: vibration-anomaly-detection,
  optuna-tuning-checked, gradient-descent-by-hand); kept because the extra is copyable code, prompts and templates.
- pid-line-follower is beginner while Tariqu Benai's recent guides are advanced (the plan asked for beginner).
- Optional: link ai-acceptable-use-policy (Step 5) to ai-vendor-due-diligence.

### Ghost-free held frame for animated guide graphics (27 Dec 2026, branch `claude/companion-guides-20b`)

**Asked:** fix the open item from the twenty companion guides: faint patches of earlier frames ("ghosting") in the
held final frame of the animated WebPs.

**Cause:** libwebp's animation encoder (Pillow, `minimize_size=True`) stores each frame as a patch over the previous
one and, in lossy mode, treats pixels that changed by less than a small tolerance as unchanged. Pale fills that fade
in over many frames, each step under that tolerance, were never fully drawn, so the held frame kept faint blocks of
earlier states. Dropping `minimize_size` (key frames every 3-5 frames) removes it but doubles the files (1.6 MB+).

**Changed:** `scripts/guides/render.py` has a new `encode()`: every frame but the last goes through the animation
encoder as before; the last (held) frame is encoded on its own from its screenshot and appended as a full-canvas
frame that replaces the canvas (no blending). Cost: about one still, 60-120 KB a file. The per-graphic workaround
(a one-step change to the whole stage just before the end) is no longer needed; the two graphics that have it keep it
(harmless). All 20 animated graphics were re-rendered: 0.59-1.12 MB, all under the 1.2 MB target.

**Checked:** for every one of the 20, the decoded held frame was compared with a direct screenshot of the final
state, block by block, against a plain still WebP of that screenshot at the same quality: before, 18 of 20 shipped
files had ghost blocks (up to 632 16-px blocks, e.g. clean-field-survey-data, evaluate-screening-model,
dpia-for-ai-tools, ad-copy-prompt-formulas when re-rendered); after, none (the few remaining differences are looping
icons, such as a spinning cyclone, caught at another phase by the separate screenshot). Chromium (WebCodecs
ImageDecoder) decodes the new files with the same frame count and a last frame identical to Pillow's.

### Twenty companion guides with animated graphics (27 Dec 2026, branch `claude/companion-guides-20`)

**Asked:** twenty new guides, each by a different starter companion (AI Learning Companions writing as themselves,
never as people, and never by Mojeed), in its own field and in the style of its recent guides, genuinely useful and
current as of December 2026, each with a moving infographic made here (no paid image or video generators).

**Changed:**
- `app/guide_data/<folder>/` (guide.json + guide.md) for: camera-trap-megadetector, dpia-for-ai-tools,
  clean-field-survey-data, fairness-audit-fairlearn, evaluate-screening-model, ad-copy-prompt-formulas, embedding-maths,
  geopandas-hazard-maps, fan-data-for-artists, first-rl-agent-sb3, customer-review-themes, tokens-context-cheat-sheet,
  llm-sampling-explained, catch-ai-hallucinations, data-leakage-cheat-sheet, bulk-product-descriptions,
  eu-ai-act-risk-check, xarray-rainfall-analysis, sentinel2-ndvi-python, spreadsheet-formula-prompts. All dated
  26 Dec 2026; 37 guides are now written here.
- Graphics: `scripts/guides/<folder>/graphic.html` rendered to `static/guides/<folder>.webp`, animated WebPs
  (1024 x 1024, 0.53-1.02 MB, 12-13.5 s loops ending on the complete infographic). `scripts/guides/render.py` now
  renders motion graphics (pauses and seeks every animation frame by frame, so it doesn't depend on the clock) as well
  as stills, with `--frames`, `--html/--out`, `--fps`, `--quality`, `--scale`, and finds an installed Chromium if
  Playwright's own is missing. New shared files: `scripts/guides/_shared/motion.css`, `motion.js`, `icons.css`
  (generated by `make_icons.py`). The README's "Guides written here" explains how the motion renderer works.
- `tests/test_guides.py`: `load_the_kit` now pages through `/api/guides` (`every_guide`), because the new guides
  pushed the Starter Kit off the first page of 24.

**Checked:** every guide was reviewed after writing: code blocks run against current package versions (megadetector,
speciesnet, Fairlearn 0.16, scikit-learn 1.10, pandas 3, GeoPandas 1.2, xarray 2026.12, Gymnasium 1.4 / SB3 2.9,
sentence-transformers, tiktoken, pystac-client/odc-stac), version-, law- and date-specific facts looked up on the web,
no overlap with the 1,162 imported guides, the other written guides or each other, persona voice kept without claims
of a human career. `python3 -m pytest -q`: 486 passed. Locally (`AIET_OFFLINE=1`), `/api/guides` lists all 20 under
the right companions with their graphics; three guide pages opened in headless Chromium show the text and an animating
graphic, and the companion's page and `/guides?companion=` list the new guide.

**Open:**
- ~~Ghosting in the held final frame~~: fixed renderer-wide on 27 Dec 2026 (see the work-log entry "Ghost-free held frame").
- The Lunar Lander training scores in first-rl-agent-sb3 (and its graphic) are the writer's single-run figures; the
  long runs were not repeated.
- Several guides run longer than their companion's usual length (up to about 5,200 words with code); kept because the
  extra is code, prompts and templates.

### Photo faces on the home page preview (26 Dec 2026)

On the interactive home page preview (`static/preview/home/live/`), each companion's big 3D face is
their own picture's face: the stock Rocketbox head's shape fitted to the photo (eyes, brows, nose, mouth, outline) and
the photo baked into its texture, so they read as the person in their photo while still blinking, smiling, talking and
turning. The pipeline is `scripts/preview_home/photo_faces/` (its README says how it works and how to set it up):
- one companion: `python scripts/preview_home/photo_faces/fit.py <slug>`; all: `fit.py --all` (then
  `python scripts/preview_home/build_people.py static/preview/home/live/companions.json`), with a Python that has
  mediapipe, opencv, numpy, scipy and pillow, and the free models in its README. Re-run the companions listed with
  `retry` in its README with the same options (26 Dec 2026: Donte, Mojeed, Thida, Fatima and five companions with
  `--hair-margin 3`).
- it writes `live/faces3d/<slug>.webp` (texture) and `<slug>.bin` (shape), 50-180 KB per companion, 13 MB for all,
  loaded only for the companion on screen; `build_people.py` points `look.photo` in `companions.json` at them. Without
  them the stock face is used. `?photoface=0` on the page's address shows the stock faces, to compare.
- check a change on the page, frontally and turned, before pushing (see `static/preview/home/README.md`).
- unlike the rest of that built copy, `live/faces3d/` and the `look.photo` and `look.colors.skin` entries in
  `live/companions.json` are made here, by this pipeline, and may be re-made here.

#### Mojeed in Blender (26 Dec 2026)

**Opt-in: test it at <https://www.aieverytime.org/?mojeed=blender>** (signed out; locally `/?mojeed=blender`). Until
it is made the default, everyone else sees Mojeed exactly as before: merging this changes nothing they see (checked
pixel for pixel against `master`, Mojeed and three others, flag off). With the flag Mojeed wears the Blender look and
is second in the strip of faces. The Blender files have their own names (`faces3d/mojeed-abisiga-blender.webp` /
`.bin` / `.json`, `faces3d/mojeed-abisiga-hightop.glb`); `build_people.py` puts them into `companions.json` as
`look.blender`, and `app.js` merges that into the look only with the flag. **To make it the default:** add
`"blender": "default"` to Mojeed's entry in `scripts/preview_home/companion_looks.json`, run
`python scripts/preview_home/build_people.py static/preview/home/live/companions.json`, check the page and open a pull
request (`scripts/preview_home/blender/README.md`, "Making it the default").

**What was made.** The founder's companion (mojeed-abisiga) is refined in Blender (free 4.2 LTS, run headless) on top
of the photo face:

- **The high-top** (`live/faces3d/mojeed-abisiga-hightop.glb`, about 205 KB, on the head bone) is a real high-top
  fade: a flat, slightly domed block of coily hair, a little wider at the top. It is cut to the scalp along the
  hairline and the fade line and rises out of it with no gap. The vertex colour carries a baked shade, and four fuzzy
  shells give it a soft edge.
- **The face** has a fuller jaw, a lower chin, fuller lips, narrower nose wings and a broader top of the head.
- **The texture** has the fade painted in, darkening up into the hair. It also has the photo's dense beard (jaw,
  goatee, under the chin, moustache), soft highlights, and the photo patch's edge evened out. Its alpha is 1 on the
  head skin, so the stock paint no longer draws arcs on the temples.

`person3d.js` loads the GLB (`look.hightopModel`, only in the Blender look), writes alpha 1 for the hair (the canvas is see-through), puts the
top anchor (the phone bubble) on the hair's top, and falls back to the old box high-top if the file fails.

**How to rebuild.**
`BLENDER=... PY=<photo-faces python> scripts/preview_home/blender/rebuild.sh <workdir>` (from `ai-every-time/`; add
`SKIP_FIT=1` to start from an earlier `<workdir>/fit.bin` and `fit.webp`). All the settings are in
`scripts/preview_home/blender/mojeed-abisiga.json`, and the same inputs give the same files byte for byte. It writes
only the `-blender` files, the GLB and `companions.json`; the plain photo face is left as it was. Re-running `fit.py`
on Mojeed (or `--all`) re-makes only the plain photo face.

**How to do the next companion.** `scripts/preview_home/blender/README.md` ("Doing the next companion") has the
steps: fit the photo face, copy the JSON, keep the steps the look needs, tune against page shots at rest, at yaw ±0.5
and at pitch ±0.3, and debug textures on the page itself, because of the skin recolour.

**Still different from the photo.**
- The page lights the face flatter than the photo does.
- The beard is painted, so it has no volume seen from the side.
- The upper lip and the eye opening are 7-11% off.
- A faint line runs down the middle of the forehead (shading at the mesh's seam).
- The thin sliver of teeth past the lip corner when smiling was there before this change too.

## 7. Useful places in the code

| Path | What's there |
|---|---|
| `app/main.py` | All web addresses (API and pages), app setup |
| `app/pages.py` | Each page's title, description, status and old-address redirects |
| `app/seo.py` | Sitemap, robots.txt, llms.txt, structured data, crawler HTML |
| `app/billing.py`, `app/plans.py` | Stripe, plans, trials, the paywall |
| `app/courses.py`, `app/catalog.py`, `app/course_data/` | Courses (one JSON file each) |
| `app/about.py`, `app/events.py` | About page and Events data |
| `app/visuals.py`, `app/course_visuals/`, `scripts/visuals/` | Lesson infographics and explainer videos, their narration and MP4 export |
| `app/game.py`, `app/game_data/`, `static/game/`, `scripts/game/` | Game Mode: levels, points, perks, the game page and how it's built |
| `static/app.js`, `static/styles.css` | The whole front end |
| `tests/` | Tests; `test_seo.py`, `test_pages.py` and `test_courses.py` cover most of the above |
