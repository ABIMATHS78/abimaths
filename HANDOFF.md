# Handoff: mojeedabisiga.com/learn, the LinkedIn post engine and the brand files

This guide is for a teammate taking over Mojeed Abisiga's content work from their own Claude account. Start a new Claude Code session (claude.ai/code) with the GitHub repository **ABIMATHS78/abimaths** attached, then paste this whole file into the first message. It explains what exists, how to run it, what's unfinished, and the rules to keep.

Other projects in the same repository have their own guides:

- `mojeedabisiga.com/HANDOFF.md`: Mojeed's personal website and Google knowledge panel.
- `ai-every-time/HANDOFF.md`: the AI Every Time website.

## 1. What this project is

Three connected parts, all signed as **Mojeed Abisiga** (Data & AI Leader · Educator · Speaker):

| Part | Folder | What it does |
|---|---|---|
| **The /learn publication** | `newsletter-engine/` (package `nle`) | Writes and builds Mojeed's free guides and newsletter issues into a website at **https://mojeedabisiga.com/learn/**: home, archive, guides, a "Start here" path, a prompt library, About and Subscribe. Subscriptions go through his Substack, **mojeedabisiga.substack.com**. |
| **The LinkedIn post engine** | `linkedin-engine/` (package `lpe`) | Writes LinkedIn posts in a style learned from 26 example posts, and draws their graphics (PNG, GIF or MP4). Posts send readers to the exact /learn page that goes deeper. |
| **Brand files** | `brand-logos/` | Logos (AI WITH MOJEED ABISIGA in red, LEARN AI *With* MOJEED in cream, wide and round versions) and LinkedIn banners (profile and company page), with the scripts that drew them. |

The /learn site is published inside the main website: `nle publish` copies it into `mojeedabisiga.com/site/learn/`, and the GitHub Pages workflow deploys `mojeedabisiga.com/site/` when a pull request is merged into `master`.

Each engine has a full manual, `newsletter-engine/README.md` and `linkedin-engine/README.md`, and a Claude Code skill (`.claude/skills/newsletter-engine/` and `.claude/skills/linkedin-post-engine/`) that loads automatically. Read the manual before changing anything in an engine.

## 2. Where things stand (28 Nov 2026)

- **Merged and live:** everything up to pull request #80.
- **Open:** [#81](https://github.com/ABIMATHS78/abimaths/pull/81) adds a "Short bio about me" box to /learn/about/. Mojeed merges it.
- **On /learn:** 11 guides and 14 issues. Run `ls newsletter-engine/content/guides newsletter-engine/content/issues` for the list.
- **The big job in progress: deepening the /learn pages, one pull request per page.** Mojeed compared the pages with the benchmark posts they were inspired by. He found ours less detailed and short of explanatory graphics. Each deepened page now has 15 to 36 graphics, labelled app illustrations and 15 to 33 prompts. Four are done; 13 are left (section 7). **Mojeed says "go ahead" before each next page.** Don't start the next one without it.
- **Look:** cream, red (`#D02E2E`) and charcoal. Headings use Anton, accents Playfair Display italic, body text Open Sans, labels Oswald, and the wordmark Archivo. All fonts are served from the site.
- **Every guide and issue ends with a paywall box.** Its words, prices and links are in `newsletter-engine/site.json` under `paywall`.
- **Substack paid subscriptions are not switched on yet** (section 7).
- **LinkedIn posts:** saved in `linkedin-engine/posts/`. Section 6 lists them and Mojeed's reactions.

## 3. Accounts you need

Ask Mojeed to invite **your own email address** to each one. Never share a login.

| Service | What it's for | How Mojeed invites you |
|---|---|---|
| **GitHub**, repo `ABIMATHS78/abimaths` | All code and pull requests | Repo **Settings → Collaborators → Add people** (Write access) |
| **Claude Code** (claude.ai/code) | Working with Claude | Sign in with your own account and connect GitHub once you have repo access |
| **Substack**, publication mojeedabisiga | Subscribers, paid plans, emails | Substack dashboard **Settings → Team** (or **Contributors**): add you as an admin |
| **Google Drive** training folder | The 26 example posts the LinkedIn engine learned from | Mojeed shares the folder with you (read-only is enough) |
| **Anthropic API key** (optional) | Only for `lpe generate` and `nle write`, which call Claude directly | From the Claude Console. Without a key, write posts and guides in Claude Code instead. |

LinkedIn posting stays with Mojeed: hand him the text and the graphic, and he posts them.

## 4. Set up (once)

Python 3.11 or later, Chromium (via Playwright), and ffmpeg for GIF/MP4.

```bash
cd linkedin-engine && python -m pip install -r requirements.txt && cd ..
cd newsletter-engine && python -m pip install -r requirements.txt && cd ..
python -m playwright install chromium   # not needed in Claude Code cloud sessions
```

**Training data is not in the repository on purpose.** The example posts belong to another creator, so they're git-ignored (`training/data/`, `model/corpus.jsonl`, `training/sources.local.json`). Get the Google Drive folder link from Mojeed, then:

```bash
cd linkedin-engine && python -m lpe train --drive "<the folder link>"
```

Without it, `lpe render` and `lpe lint` still work, but `lpe examples` and the copied-wording check have nothing to compare against. The newsletter engine's learned style files are committed, so it needs nothing extra.

Run the tests to confirm the setup works:

```bash
cd newsletter-engine && python -m pytest -q
cd ../linkedin-engine && python -m pytest -q
python3 mojeedabisiga.com/tools/check_site.py mojeedabisiga.com/site     # from the repo root
```

## 5. How to do the common jobs

### Add a guide or an issue to /learn

1. `cd newsletter-engine && python -m nle new guide "Title"` (or `new issue`). Write it in `content/guides/` or `content/issues/`. Markdown with `+++` front matter; the manual lists the extras: prompts to copy, callouts, buttons, cards, `::subscribe`.
2. `python -m nle check`: fix every error and read the warnings.
3. `python -m nle publish --into ../mojeedabisiga.com/site`, then `python -m nle catalog`. The catalog tells the LinkedIn engine the new page exists.
4. From the repo root: `python3 mojeedabisiga.com/tools/check_site.py mojeedabisiga.com/site`. It must say OK.
5. Optionally add the page to `content/path.toml` (Start here) and its prompts to `content/library.toml`.
6. Commit, push your branch and open a pull request. **Merging to `master` deploys it**, in about a minute.

### Make a LinkedIn post

Ask Claude Code for a LinkedIn post; the `linkedin-post-engine` skill walks through the steps. In short:

- **Write the brief:** save one in `linkedin-engine/briefs/` with only real facts, numbers and links.
- **Read the style:** `python -m lpe guide` and `python -m lpe examples "<topic>" --k 3 --full`.
- **Point to /learn:** link the exact /learn pages from `learn_catalog.json`. If the guide the post needs doesn't exist yet, write and publish it first.
- **Render and check:** create `output/<date>-<slug>/spec.json`, then `python -m lpe render <spec>`. Fix every error from the checks. The post must pass `python -m lpe lint`.
- **Save it:** copy `spec.json` and `post.txt` into `linkedin-engine/posts/<date>-<slug>/`, so the next person can see it (`output/` isn't saved in Git).

Graphic templates: `python -m lpe templates`. Two were built to match samples Mojeed liked:

- **`cheatsheet`** with `"headline_in_column": true`, `"number_panels": false` and a `"column"` on each panel: the "CLAUDE, explained like you're 5" look.
- **`puzzle`**: five features as jigsaw pieces, the "… Explained" look.

Themes: `learn` is the /learn site's cream and red, and `cream` is terracotta (the samples' colour).

### Deepen a /learn page (the current big job)

The kit is in `newsletter-engine/tools/deepen/`:

| File | What it is |
|---|---|
| `deepen-split.js` | A Claude Code **Workflow** script. Part 1 rewrites the page, plans every graphic and makes the first half. Part 2 makes the rest. A verifier then checks facts, originality, links and graphics, and fixes problems in place. |
| `writer-kit.md` | A compact style guide plus every graphic template's fields, for the writing agents. |
| `research/*.json` | Fact bases from official Anthropic pages: features, menu paths, plans, limits and models. Facts must come from these, the page's brief, or an official page fetched fresh. |
| `overlap.py` | Flags runs of 8+ words shared with the benchmark post: `python3 -I overlap.py src-topics/<benchmark>.json <page.md>`. |

The benchmark posts are **not** in the repository, because they belong to another creator. Mojeed knows which publication they come from. Download each one's public post JSON into `tools/deepen/src-topics/<benchmark>.json`, which is git-ignored. Then count its words, images and prompt boxes against ours, and pass the counts and targets to the workflow as `args`: `slug`, `kind`, `orig`, `split`, `orig_*`, `our_*`, `target_*` and `plan`.

The workflow uses many agents, so ask Mojeed before you run it.

After it finishes, do this every time:

1. **View every graphic yourself.** Build a contact sheet with `montage`. The verifier only looks at a few.
2. **Publish and check:** `nle publish` then `nle catalog`, then `check_site.py`.
3. **Scroll the page in Playwright, slowly.** Images load lazily. Make sure every image appears, prompts copy and nothing overflows on a phone.
4. **Ship it:** branch `claude/learn-deeper-<slug>`, one pull request.

### Prepare Substack posts

`cd newsletter-engine && python -m nle substack` writes every issue and guide as paste-ready HTML, plus a kit page with copy buttons, into `dist/substack/`. Images load from the live site, so publish the site first.

### Change the look

- **Colours and fonts:** tokens at the top of `newsletter-engine/static/css/site.css` (light and dark themes).
- **`site.json` settings:**
  - `tagline`: `*words*` become the red italic accent;
  - `hero_image`: the home and About portrait;
  - `wordmark`: the header and footer name;
  - `subscribe_title`: the subscribe page headline;
  - `paywall`: the paid-subscription ending;
  - `never_mention`: names the site must never show.
- **Social images** (`nle/og.py`) and **email copies** (`nle/email.py`) use the same palette.

## 6. The LinkedIn posts so far (`linkedin-engine/posts/`)

| Folder | Topic | Mojeed's reaction |
|---|---|---|
| 2026-11-24-which-claude-tool | Skill vs project vs instructions vs connector | Early post |
| 2026-11-24-check-a-skill | Check a skill before you install it | Early post |
| 2026-11-24-skill-description | The one line Claude reads | Early post |
| 2026-11-24-skills-masterclass | Skills from zero, 8 lessons, 9 /learn links | Asked for after "not detailed enough" feedback |
| 2026-11-25-ten-skills | Ten skills worth writing | No reaction recorded |
| 2026-11-25-skill-fails | Why your first skill fails | **Rejected** (didn't like the hook or graphic) |
| 2026-11-25-data-answers | Trust Claude's answers about your data | No reaction recorded |
| 2026-11-25-brief-claude | Brief Claude like a colleague | **Rejected** (topic, graphic and hook) |
| 2026-11-25-eight-guides | 8 free guides in 3 levels (like sample #25) | No reaction recorded |
| 2026-11-25-claude-explained | Five features as jigsaw pieces (like sample #11) | Not what he meant (he wanted sample #3) |
| 2026-11-26-claude-eli5 | "CLAUDE, explained like you're 5" cheat sheet (like sample #3) | Asked for more detail, now 9 panels |
| 2026-11-27-claude-course | Full Claude course, links to every /learn page | Used |
| 2026-11-27-claude-glossary | 100 Claude words glossary | Used |
| 2026-11-28-guides-bookshelf | 11 guides as a photo-style bookshelf | Approved after 4 rounds (see its README) |
| 2026-11-28-claude-habits | "25 Claude habits" one-pager + 8 detailed tips | Approved (2,744 characters) |

**What Mojeed wants from posts:**

- He likes posts that follow one of the samples closely in shape and graphic. Ask which sample when unsure; the samples are "Post 1" to "Post 26" in the Drive folder.
- He wants graphics as dense and detailed as the samples.
- He wants strong, specific hooks.
- He wants every post to point to the exact /learn guide that goes deeper.
- When he sends a sample and says "90% similar", match its layout closely (spacing, text placement, footer or no footer) but write your own words and use only verified facts. Tell him in one line what you left out and why.
- Graphics must not look AI-generated. For "real" objects, render a photo-style image (see the bookshelf's `render.py`) rather than flat vector shapes.
- **LinkedIn posts max out at 3,000 characters.** He prefers the detailed version, so keep fewer tips in full and end with a "read more" link, rather than shortening every tip.
- Reading-time claims must be honest (about 230 words a minute).

To redraw any post: `cd linkedin-engine && python -m lpe render posts/<folder>/spec.json`.

## 7. Unfinished work

1. **Deepen the remaining /learn pages, one pull request each, in this order** (benchmark slug in brackets). Done so far: opus-5-5 (#77), claude-from-zero (#78), claude-habits (#79), set-up-cowork (#80).
   1. claude-set-up-right (claude)
   2. infographics-with-ai (infographics)
   3. plain-english-claude (how-to-deslop-claude-in-2-words)
   4. cowork-from-zero (claude-cowork)
   5. free-ai-stack (if-i-had-absolutely-no-money-id-use)
   6. one-good-prompt (how-to-ask-ai-once)
   7. claude-usage-limits (how-to-stop-hitting-claude-usage)
   8. proof-over-certificates (certifications-are-scams)
   9. slides-with-ai (powerpoint)
   10. linkedin-with-ai (1000000)
   11. cowork-projects (claude-cowork-project)
   12. claude-uses-your-computer (claude-computer)
   13. right-ai-for-the-job (everyone-wants-one-ai)

   Branch each one from the latest `master`, after the previous pull request has merged.
2. **Turn on Substack paid subscriptions.** Mojeed was in the middle of this.
   - In the publication dashboard, go to **Settings → Payments** and connect Stripe.
   - Set the prices to **$15 a month and $150 a year**. These must match the paywall text on /learn.
   - Add a **$300 Founding member** plan, then turn on **Enable payments**.
   - Write the paid-subscriber benefits and the two welcome emails; drafts were given to Mojeed in chat.
   - Stripe must support the country of his bank account.
3. **Create the paid content the paywall promises.** Make three paid-only Substack posts titled exactly:
   - "Next live session";
   - "Template and prompt packs";
   - "Tool deals".
   Then switch on Substack Chat for paid subscribers. The paid welcome email links to `mojeedabisiga.substack.com/p/next-live-session`, `/p/template-and-prompt-packs` and `/p/tool-deals`, so the titles must match.
4. **Post the issues to Substack** with the kit from `nle substack`. This was paused by Mojeed.
5. **Offers Mojeed hasn't answered yet:**
   - A Wikidata update with AI Every Time and DataGlobal Hub items and his CEO roles. See `mojeedabisiga.com/HANDOFF.md`.
   - One short bio to paste across his profiles.
   - Redrawing the Full Claude Course graphic with the new title of lesson 1.
6. **Ask before acting on these:**
   - **A separate repository for the LinkedIn engine:** on hold, by Mojeed's choice.
   - **The Substack accent colour:** set it to `#D02E2E` so the subscribe form's button matches the site. Mojeed has to do this in Substack.
   - **The newsletter paywall wording:** the box says "The rest of this guide is for paid subscribers". Mojeed may want the exact Substack wording, "This post is for paid subscribers".

## 8. Rules to keep

- **Never name "AI Every Time" (aieverytime.org)** in LinkedIn posts, their graphics, or anything on /learn. Both engines check for it. **One exception:** the bio box on /learn/about/, which Mojeed asked for (PR #81). The test skips only that page.
- **Never name the benchmark creator or link to their sites**, and never copy their wording, titles or graphics.
- **Private details stay private:** his email, phone and home address never go on a site, in a post or in a commit.
- **Never copy the example posts' wording.** Follow their shape only. The LinkedIn engine flags shared runs of words, so fix every flag.
- **Never invent facts, numbers, quotes, stories or links.** Use only what's in a brief or a /learn guide, and write `[CHECK: …]` when something's missing. For example, Mojeed has no real "I taught my mom" story, so don't write one.
- **Don't change Mojeed's prices or promises** without asking him. The paywall's price and perks came from him: live sessions, template and prompt packs, a private community, early access, and free or discounted tools and events.
- **Keep the checks green before every pull request:** both test suites, `nle check`, `lpe lint` and `check_site.py`.
- **Work on a branch and open a pull request.** Mojeed reviews and merges, and merging publishes.
- **No secrets in the repository:** no API keys, passwords or personal data, in code or in skills.
