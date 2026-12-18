# Design concepts for the home page

Samples made for the owner to react to. **None of this is on the live site**, and the server never loads this
folder (the Dockerfile copies only `app/`, `static/` and a script). Each concept is one self-contained HTML page,
drawn on a canvas with plain JavaScript (no libraries), plus a few images. Build a page only once the owner approves
the direction.

| Folder | What it is | Status |
| --- | --- | --- |
| `learning-city-game/` | **Learning City, version 2**: the first module of AI for Everyone as a Mario-style platform game, with your own companion, flashcards, quiz blocks, myths, a module-quiz boss, points and a perk shop, on a world map of the course | Approved: now the site's Game Mode (`/game`; see the main README's Game Mode). Kept here as the source `scripts/game/build.py` builds from |
| `learning-city-game-v1/` | Version 1: Tick the robot runs through the site, with a door per section (Guides, Companions, Courses, Plans, About) | Superseded: the owner said one learner meeting many companions doesn't make sense, and asked for quizzes, flashcards and points for perks |
| `home-motion-v6/` | The live home page's own markup plus motion graphics: a headline reveal, companion profiles, a day-to-night city with 3D headlines, a text reveal and a showroom | Shown before the game; the owner then asked for the game direction |

## How the owner got here (so you don't repeat it)

The owner shared two Instagram reels as inspiration: a sneaker store whose products float along a 3D path, and a
car-rental site with scroll-driven night flights and giant 3D type. In order, the feedback was:

1. Dark, glassy versions: "I would prefer bright colors", like the real home page.
2. "Make it more classy and interesting", then "These don't look like the original ones".
3. Video clips made with ElevenLabs: "I don't like these. Use motion graphics", "bright colors", and "perfectly
   align with the home page and setups on AI Every Time so nothing is distorted". That became `home-motion-v6/`.
4. "Make it seem like a game to navigate the platform. Like Mario, very interactive." That became version 1.
5. "They have their own AI learning companion, so showing multiple for one person doesn't make sense. Make them
   answer quizzes or flash cards ... free points for free perks, let the story line and game make sense and make
   sense to learning." That became version 2.

So: bright, the site's own colours, fonts and companions; motion graphics, not generated video; and every game
mechanic must mean something for learning.

**Keep it original.** It's Mario-like in genre only. No Mario characters, art, blocks, pipes, flagpoles, castles,
sounds or music. Version 2 uses card blocks, Q&A quiz blocks, book stacks, myth creatures, a fog boss, a bookmark
save point and a graduation arch instead.

## Running one

Each folder builds the same way:

```
cd ai-every-time/concepts/learning-city-game
python3 build.py                                 # writes game.html (to publish) and local.html (to run locally)
python3 -m http.server 8790 --bind 127.0.0.1     # then open http://127.0.0.1:8790/local.html
```

(`home-motion-v6/build.py` writes `index.html` and `local.html`.) The built files are git-ignored: build again
after any change to the source.

- **`index.html`** in the game folders (and `index.src.html` in `home-motion-v6/`) is the source. `__PEOPLE__`
  in it is filled with the companions from `people.json` (the eight faces on the live home page;
  `real: true` marks Mojeed, the founder, who is left out of the game's companion picker).
- **`local.html`** adds a doctype and viewport so it runs as a normal page. **`game.html`** has neither: claude.ai
  artifacts wrap the page themselves.
- **Add `?render`** to the address for recording mode: the page waits for `window.at(t)` calls and draws the
  frame for time `t` (seconds), with a scripted cursor. Everything is deterministic: the physics steps at 1/120 s,
  and the demo's clicks are timed.

The scripts need Node with Playwright and Chromium (both already installed in Claude Code cloud sessions), and
ffmpeg for video. Each reads the port from `PORT` (default 8790):

| Script | What it does |
| --- | --- |
| `render.js` | Records the demo as a 1920×1080 MP4 at 30 fps (a 1440×810 page at 4/3 scale): `PORT=8790 node render.js`. Set `total` (seconds) and the file name at its top |
| `stills.js` | Screenshots at given times: `node stills.js 12.6 36.6 86.4` (writes into `st/`, so `mkdir st` first) |
| `check-demo.js` | Runs the whole demo headless and prints the game's state every 2 s, and stops at the first error: `node check-demo.js 110` |
| `phone-check.js` | Plays it as an iPhone 13 in portrait and landscape and saves screenshots into `st/` |
| `grab-live.js` (v6) | Fetches the live home page's markup into `live.json` |
| `cutout.py` (v6) | Cuts the companions out of their photos with `rembg` (model `isnet-general-use`) |

## Publishing for the owner to try

Publish `game.html` as a claude.ai artifact, with its images as supporting files (`faces/*.webp`, `logo-256.webp`,
`inter.woff2`, `certificate-card.png`). In Claude Code, ask Claude to "publish game.html as an artifact with its
images". Version 2 is published on the owner's account; a new teammate publishes their own copy and shares the
link.

## Learning City, version 2: how it works

Everything is in `learning-city-game/index.html`. The sections, in order:

- **Content** (top of the script): `FLASH` (5 flashcards), `QUIZ` (4 quiz blocks), `BOSSQ` (4 module-quiz
  questions, 3 needed), `DAILY`, `MYTHS` (myth and correction), `PERKS`, `MODS` (the course's 4 modules, lessons
  and labs) and `NODES` (the world map's stops). The facts come from the key points of `ai-for-everyone` module 1
  in `app/course_data/ai-for-everyone.json`. Keep it that way: no invented facts.
- **The level**, in tiles of 48 px, left to right:
  - LEARN (tiles 0–58): `GROUND` with gaps, `BOOKS` (stacks to jump), `PLATS` (one-way platforms), and the 5
    card blocks in `BLOCKS`.
  - PRACTICE (58–128): the save point at `CHECK`, the 4 quiz blocks and the 4 myths in `MYTHS_AT`
    (`[x, patrol from, patrol to]`).
  - MODULE QUIZ (128–162): the Fog of Confusion `B`, the fog wall `WALL` that lifts when it's beaten, and the
    graduation arch at `GOAL`.
- **Rules**:
  - Hitting a card block opens a flashcard: flip it, then "Got it" for +20.
  - A quiz block asks a question: +50 if right, +10 for trying and an explanation if wrong.
  - Three right in a row earns a streak star: 7 s of invincibility, which only counts down while you play.
  - Landing on a myth busts it (+30) and shows the correction. Bumping into one costs a heart; with no hearts
    left you go back to the last save.
  - Landing on the fog asks a module-quiz question, and 3 right clear it. Sparks are +10.
  - The results tally adds it all up and gives 1–3 stars for accuracy.
- **Overlays** (flashcard, quiz, map stop, results, perk shop) are HTML in `#ov`, drawn by `renderOv()`; the world
  pauses while one is open. **Your companion** follows you (`F`) and speaks through `say()`, a queue that shows each
  line for at least 2.2 s.
- **The world map** (`drawMap`) lays the stops out across the screen, or down it in portrait.
  - Click or tap a stop, or use ← → and Enter.
  - Module 1 is free and playable. Modules 2–4 say Plus, unless the "Module 2, free for 7 days" perk is claimed.
- **The demo** ("Watch a demo", and `?render`):
  - `autopilot()` plays the level: it runs, jumps gaps, walls and blocks, and waits for an oncoming myth so it can
    hop straight up onto it. In the air, it stops moving forward rather than land in a hole.
  - `steps()` and `runUI()` move the cursor and click through the screens.
  - `DEMO_WRONG` makes quiz block 4 wrong on purpose, so the explanation shows.
  - The script: pick Aynure, the map, play 1-1, results, claim two perks, then back to the map to open Module 2.
  - If you move blocks, myths or gaps, run `check-demo.js` to make sure the demo still clears the level with no
    falls (the earlier versions needed tuning: a myth just before a gap made the demo jump into it).
- **Phones**: the view keeps at least 12 tiles across, and sits low on tall screens. Touch buttons appear on touch
  screens, and overlays get tighter spacing on short screens.

## Open decisions for the owner (version 2)

- **The perks are suggestions**: +5 AI requests today (150 points), a streak freeze (200), an extra guide this
  month (400), Module 2 free for 7 days (600), a week of Plus (1500). Nothing on the site offers them yet.
  Building it for real means storing points per account and honouring each perk on the server.
- **One companion per learner**: the live home page says learners can follow several companions. Decide whether
  "your companion" is the one picked at sign-up or one the learner can change.
- **Where it lives**: a "Play" section on the home page, or a page of its own (for example `/play`).
