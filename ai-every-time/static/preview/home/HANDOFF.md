# Handoff: the AI Every Time home page and its 3D companions

Written 25 December 2026 and brought up to date on 28 December, so a teammate with their own Claude account (on a different email address) can continue
this work.

**Before you start:**
1. Ask the owner, Mojeed, to add **your own** GitHub account to the repository **ABIMATHS78/abimaths** (Settings →
   Collaborators, Write access). Ask for **ABIMATHS78/aieverytime** too (the GDAI City metaverse) if you'll add more 3D
   people (section 6). Never share one login between two people.
2. Sign in to Claude Code (claude.ai/code) with your own account and connect your GitHub account.
3. Start a new session with **ABIMATHS78/abimaths** attached. Paste this whole file as your first message, then the
   request in section 10 below it.

For the rest of the website (hosting, the other accounts, other open items), also read `ai-every-time/HANDOFF.md`.

## 1. What it is

The home page that visitors who aren't signed in see at https://www.aieverytime.org/. An AI learning companion stands in
the middle of the hero as a realistic 3D person:
- it waves hello and says its line in a voice that matches it (the browser's own speech; a speaker button mutes it);
- its head and eyes follow the cursor, and it blinks, smiles and talks;
- swipe the course cards and it looks at each course, gives a thumbs-up and says what it thinks; press Start on the
  middle card and it cheers, then the course opens;
- "Choose your companion": all 101 companions are in a strip of faces; a new one turns round to face you as it comes in;
- you can drag the companion round, like a 3D model, and it turns back to face you;
- Game Mode runs along the foot of the hero, and the create-account form is below.

Each companion is built from the same 3D people as the GDAI City metaverse (the Microsoft Rocketbox avatars, MIT
licence), dressed and coloured to match the companion's own picture: the stock face whose own hair is closest to
theirs, their skin, hair, eye and tie colours, beard or hijab, and their suit, shirt and trousers in their colours. Two
things GDAI City doesn't have are made in code: Fatima Diallo's gele (head-tie) and Mojeed's high-top haircut. Since
26 December each companion also wears **the face from its own picture**: the stock head's face is reshaped to the
photo's and the photo is baked into its texture (`scripts/preview_home/photo_faces/`, see section 4).

## 2. Rules from the owner (still in force)

- **Companions are AI personas.** Never present them as real people. Mojeed Abisiga is the founder; his entry is
  "Modelled on our founder" and he's the only real person among the 101.
- **The owner tests before anything goes live.** One branch and one pull request per change, into `master`. Never push
  to `master`, never force-push. The owner merges.
- **A merge redeploys the live site** (Render), and it answers 502 for a minute or two. Avoid live teaching sessions;
  merge several pull requests together when you can.
- **No secrets** in the repo, a pull request, a commit or a chat. No model names in commits, pull requests or code.
- **No paid generation** (ElevenLabs, Higgsfield or similar) without the owner's go-ahead, and never repeat a paid
  generation to "retry". The owner chose free, real-time 3D over AI-generated video.
- **The Rocketbox licence ships with the 3D files** (`live/people/LICENSE-Rocketbox.md`). Keep it there.
- The page is light (no background colours). The line "Companions are AI personas" was taken off the home page at the
  owner's request; the rule above still applies everywhere.
- **Updates to the owner:** short and direct, with pictures or a short video of what changed. The owner judges by eye,
  and the bar is high ("smooth and perfect", like the eyewear brand's 3D website the owner sent as a sample).

## 3. Where things stand (25 December 2026)

- **Live** since pull request #120 was merged (25 Dec, 23:01 UTC). Then #121 and #122 made the companion larger and
  higher in the hero with the gestures in view, and #123 gave each companion the face from its own photo. On 28 Dec the
  form's Sign in tab was fixed (it sent nothing; see section 9). `app/pages.py` (`render_home`, `HOME_BASE`) serves
  `static/preview/home/live/index.html` at `/` to visitors who aren't signed in; signed-in learners get the app.
- **All 101 companions** have a 3D look (`scripts/preview_home/companion_looks.json` → `live/companions.json`). Each one
  was rendered in six poses (rest, wave, thumbs-up, talking, blinking with a grin, head turned) and compared with
  their photo, twice, with fixes after each check.
- **Tested in a headless browser** (Chromium with software rendering), desktop and phone layouts, against a local
  server; `tests/test_pages.py` passes. **Not yet tested on real phones** (see section 7).
- The owner's test copy was a private claude.ai artifact on his own account; you can't open it. Test locally (section
  5), or make your own private test copy if the owner wants one before a merge.

## 4. How it works

| Path (under `ai-every-time/`) | What's there |
|---|---|
| `static/preview/home/live/index.html` | The page and its styles: a 1280 × 720 stage on wide screens and 390 wide on phones, scaled to fit. A CSS mask fades the companion out above the picker. |
| `static/preview/home/live/app.js` | Everything the page does: layouts (`L`), the companions and courses (`PEOPLE`, `COURSES` from `companions.json`), the intro, gestures (`setArm` / `armPose`: wave, thumb, cheer, point), the speech bubble and voice, swapping companions, the course carousel, dragging the companion round, loading and letting go of companions (`getChar`, `preload`, `release`, `keepRecent`), where the companion stands (`FRAME`), and a test hook (`window.__preview`). |
| `static/preview/home/live/person3d.js` | The 3D companion: `loadCompanion3D(look)` and `makePerson3D()` → `{ group, update(state), place, head, top, dispose }`. Clips blended by hand, hand-posed thumbs-up and pointing (`aim()`), head and eyes, face bones (blink, smile, brows, jaw), the gele and the high-top. |
| `static/preview/home/live/person-build.js` | GDAI City's person assembly (`client/src/metaverse/engine/humans.ts` in the `aieverytime` repo) ported to three.js: `loadPerson(look)` binds the parts to one skeleton, recolours them with their masks and fits glasses. Downloads are shared and freed when no companion uses them. `SOURCES` at the end is a trimmed copy of GDAI City's wardrobe catalog (`shared/metaverse/wardrobe.catalog.json` there). |
| `static/preview/home/live/faces3d/`, `scripts/preview_home/photo_faces/` | Each companion's photo face: `<slug>.bin` (the face's shape) and `<slug>.webp` (the photo baked into the head's texture), 50 to 190 KB, loaded only for the companion on screen; without them the stock face shows, and `?photoface=0` on the page's address shows the stock faces to compare. Made by the pipeline in `photo_faces/` (its README says how to set it up and run it: `fit.py <slug>` or `fit.py --all`, then `build_people.py`). |
| `static/preview/home/live/people/` | The 3D parts the companions use (115 files, 13 MB; a visitor downloads about 1 MB for the companion they look at) and the Rocketbox licence. Copied from GDAI City, with three masks patched (section 6). |
| `static/preview/home/live/companions.json` | Built by `build_people.py`: the 101 companions (name, role, city, hello line, voice, 3D look, the drawn look for the fallback) and their courses. |
| `static/preview/home/live/character.js` | The drawn cartoon companion, used only if a 3D person can't be loaded. |
| `static/preview/home/live/lane.js`, `faces/`, `vendor/` | Game Mode along the foot of the hero; the round photos in the picker; three.js r170 and its add-ons. |
| `scripts/preview_home/build_people.py` | Builds `companions.json` from `app/starter_companions.py`, `app/course_data/` and `companion_looks.json`. `look_for()` turns a match into GDAI City's Look: the suits, the tie colour, clothes a little darker and eyelids in the skin colour (for the page's lighting). |
| `scripts/preview_home/companion_looks.json` | What was matched to each companion's picture: the face (and a second choice, with why), colours measured from the photo, beard, tie, hijab, gele, high-top, notes. |
| `scripts/preview_home/check_companions.js`, `record_demo.js` | Tools to check the companions and record a demo (section 5). |
| `static/preview/home/README.md` | The page in more detail. |

**How a companion moves:** motion-captured clips from GDAI City (`idle`, `talk`, `wave`, `cheer`; `clap`, `walk`, `run`,
`sit` and `dance` also exist). `person3d.js` blends them itself (each clip's weight eases to 1 or 0, shared so they add up
to 1; don't use three.js's `crossFadeFrom`, it pops when interrupted), then poses on top: the arm for a thumbs-up or
pointing, the head and neck towards the cursor, the eye joints, and the face joints: blink = slide `Bip01_?EyeBlinkTop`
along x by -1.25; smile = `?MouthCorner` and `?Cheek` along x; brows = `?InnerEyebrow` / `?OuterEyebrow` along x; jaw =
turn `Bip01_MJaw` about z. Each frame starts from the pose the clips gave last frame, so hand-posing can't build up.

## 5. Run it and check it

```
cd ai-every-time
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
AIET_OFFLINE=1 AIET_DATABASE=/tmp/aiet-home.db uvicorn app.main:app --port 8000
```
Open http://127.0.0.1:8000/ in a private window (signed out). Before every pull request:
- `python -m pytest -q` (the whole suite; `tests/test_pages.py` covers the home page), and `node --check` on any
  JavaScript you changed;
- **look at it**: `node scripts/preview_home/check_companions.js http://127.0.0.1:8000/ /tmp/poses [slug,slug]` renders
  companions in six poses (about 13 seconds a companion in a cloud session, so about 20 minutes for all 101). Put their
  photos beside them (the "ai learning companion image" address in `app/starter_companions.csv`, or the round faces
  in `live/faces/`) and look yourself;
- for the owner, a smooth video: `node scripts/preview_home/record_demo.js http://127.0.0.1:8000/ /tmp/frames`, then
  `ffmpeg -framerate 30 -i /tmp/frames/f%05d.png -vf format=yuv420p -c:v libx264 -crf 22 demo.mp4`.

Both tools need Node and Playwright (cloud sessions have Chromium and Playwright installed). They step the page's clock
by hand, because software rendering is too slow for real time.

**Test hook** (in the browser console): `window.__preview.S.pose = { yaw, pitch, eyeX, eyeY, blink, talk, mouth: "grin",
brow, gestures: [{ name: "wave", at: __preview.now(), until: __preview.now() + 2 }] }` holds a pose; `= null` lets go.
`__preview.swapTo("kwame-asante")` changes companion.

## 6. Common jobs

**Change how a companion looks**
1. Edit their entry in `scripts/preview_home/companion_looks.json`:
   - `face` (and `face2`, the second choice);
   - `beard` (none, stubble, moustache, goatee or full) and `beardColour`;
   - colours as `#rrggbb`: `skin`, `hairColour`, `eyes`, `lips`, `jacketColour`, `shirtColour`, `trousersColour`,
     `shoesColour`, and `tie` ('' for none);
   - `jacket` and `skirt` (true or false), `cover` ('hijab' or 'none') with `coverColour`, `lipstick` (0 to 1);
   - `gele` and `hightop` (a colour), which only Fatima Diallo and Mojeed have.
2. From `ai-every-time/`: `python scripts/preview_home/build_people.py static/preview/home/live/companions.json`.
3. If the face or outfit isn't in `live/people/` yet, copy its files (below).
4. If you changed `face`, make their photo face again for the new head: `python scripts/preview_home/photo_faces/fit.py
   <slug>`, then run `build_people.py` again.
5. Check that companion with `check_companions.js`.

The stock faces: female `business_female_01`–`04`, `female_adult_01`, `02`, `05`, `06`, `07`, `09`, `10`, `11`, `14`, `15`,
`female_party_02`, `medical_female_02`, `construction_female_01`; male `business_male_01`–`06`, `male_adult_02`, `03`,
`04`, `05`, `07`, `08`, `12`, `13`, `14`, `15`, `18`, `19`, `21`, `medical_male_03`, `construction_male_03`. Pictures of each:
`client/public/mv-assets/people/thumbs/face-<id>.webp` in the `aieverytime` repo. Lessons from matching:
- keep each face's **own hair** (borrowed hair floats off other heads and looks like wire);
- `female_adult_06` and `female_adult_10` wear a head covering, so `build_people.py` gives them only to companions with a
  hijab (anyone else gets their `face2`);
- the faces in `HAIRLESS` in `build_people.py` have no hair of their own (bald or very close-cropped);
- skin is the whole face's median colour in the photo (shadows included): a lit cheek comes out too light in 3D.

**Use a face or outfit that isn't in `live/people/`:** copy it from the `ABIMATHS78/aieverytime` repo (ask the owner for
access), folder `client/public/mv-assets/people`: `<id>-head.glb` with `<id>-head-m0/m1/m2.png`, or `<id>-body.glb` with its
masks. **Don't overwrite** the three masks patched for this page: `business_female_01-body-m0.png` (the shirt cuffs take
the blouse colour) and `business_male_01-body-m0.png` / `-m1.png` (the tie is a colour of its own; its mean colour is the
third top colour of `business_male_01` in `SOURCES` in `person-build.js`).

**More faces, so companions look less alike** (the biggest improvement left): the Rocketbox library has many more
people than the 38 GDAI City uses. GDAI City's build converts them: `scripts/metaverse-avatars/` in the `aieverytime` repo
(its README explains it; it needs a sparse checkout of microsoft/Microsoft-Rocketbox of about 2 GB and headless
Chromium). Convert more people there, then copy their parts here and add their catalog entries to `SOURCES`.

**Gestures:** the page asks for them in `app.js` with `setArm(arm, name, seconds)`: `arm` is 0 or 1, and `name` is one of
`POSES` there (`wave`, `thumb`, `point`, `cheer`, `rest`).
`person3d.js` plays a clip for some (`CLIP_GESTURE`: which clip, where in it to start and how fast; the men's wave has
its own timing) and poses the others (`thumbsUp`, `pointAt`, directions in the person's own frame). To add one, add a
clip entry or a posed function, then a case in `update()`.

**Move or resize the companion:** `FRAME` in `app.js` (scale and eye height, for wide screens `d` and phones `m`), and the
CSS masks on `canvas#gl` in `index.html` for where it fades out.

## 7. What's left, roughly in priority order

1. **Try it on real phones** (an iPhone in Safari and a mid-range Android): smoothness, memory over many companion
   swaps, and loading time on mobile data. Everything so far was tested in a headless browser with software rendering.
2. **Variety:** each companion now has the face from its photo, but the head and hair underneath are still shared: 24
   women have the long hair of `female_adult_15` and 10 men the close crop of `construction_male_03`. More stock heads
   (section 6) would help most.
3. **The men's wave** swings wider than the women's (GDAI City's own clip). Options: try the women's wave clip on the men
   (both skeletons use the same joint names), or a different start and speed in `CLIP_GESTURE`.
4. **Skin:** a few men come out slightly darker than their photos. Render the men with `check_companions.js`, compare,
   and lighten `skin` in `companion_looks.json` where needed.
5. **Fatima's gele** reads orange rather than gold, and **Mojeed's high-top** is a simple block (`makeGele` and
   `makeHighTop` in `person3d.js`).
6. **Smaller findings from the code review, not done:**
   - the shadow pass still renders every frame (`renderer.shadowMap` in `app.js`), although only the drawn fallback
     companion casts shadows: some cost on phones;
   - touching the strip of faces starts loading a companion (`touchstart`), even when the visitor is only scrolling
     past it. At most 2 load at once.
7. **Ideas not built:** AI-generated video of each companion (paid; the owner chose free 3D).

## 8. Notes and lessons

- The account's 5-hour usage limit stopped long runs (many agents at once) several times. Work in steps you can
  re-run, and keep results in files.
- Look at the renders yourself. Reviewers caught problems that the builders reported as fixed.
- Colours measured from a photo come out lighter in 3D under the page's lights: skin uses the face's median, and
  jackets and trousers are made a little darker in `build_people.py`.
- The eye joints' axes are the opposite of the page's convention (positive `eyeX` is right, positive `eyeY` is up);
  `person3d.js` already turns them the right way.
- `static/preview/home/index.html` only redirects to `live/`; the page is also at `/static/preview/home/` (noindex).

## 9. History

| Pull request | What it did |
|---|---|
| #114 | Took Gbenga Akingbulere and Ogweda Haruna off the site; their closest matches took over. |
| #115 | A hidden home page test with moving AI companions (an earlier approach, since replaced). |
| #116 | The home page preview rebuilt from the approved concept video, driven by the visitor. |
| #117 | That page served at `/` for visitors who aren't signed in. |
| #118 | Game Mode along the hero, and a better phone layout. |
| #119 | The companion speaks its lines, in a voice that matches them. |
| #120 | Each companion as a realistic 3D person, built like GDAI City's people (this guide). |
| #121, #122 | A larger companion, standing higher in the hero, with the thumbs-up and pointing in view. |
| #123 | Each companion wears the face from its own photo. |
| 28 Dec | The form's Sign in tab sent nothing: the hidden "Your name" field was still required. Hidden fields are now switched off, and signing in no longer asks for 8 characters (old-site members can have shorter passwords). |

## 10. What to ask your Claude session

Paste this below the file in your first message:

> I'm taking over the AI Every Time home page and its 3D companions; the handoff above explains it. Also read
> `ai-every-time/static/preview/home/README.md` and `ai-every-time/HANDOFF.md` in the repository. Run the site
> locally as section 5 says, render a few companions with `check_companions.js` and show me how they look. Then tell
> me where things stand and suggest what to do first from section 7. Follow every rule in section 2: a branch and a
> pull request for each change, and the owner tests and merges.
