# Home page preview: interactive AI learning companions (hidden)

Open `/static/preview/home/` (it redirects to `live/index.html`). Not linked anywhere, and marked noindex.

- **What it is:** the approved companion concept video (23 December 2026), rebuilt as a real page that the visitor drives:
  - **Hello.** The companion pops in, waves and says hello.
  - **Cursor.** Its eyes and head follow your cursor.
  - **Courses.** Swipe or drag them, use the arrows, the arrow keys or a sideways scroll, or click a side card. The companion
    looks at each course as it arrives, gives a thumbs-up and says what it thinks.
  - **Companions.** All 101 are in the "Choose your companion" strip (scroll it, or use its arrows): the old one fades out,
    the new one fades in and says hello, and the courses flip to theirs.
  - **Start.** Start on the middle course: the companion cheers, confetti, then the real course page opens.
  - **Clicks and idle.** Click the companion for a wave or a thumbs-up. Leave the page idle and it suggests swiping.
- **Wide screens and phones:** a 1280 × 720 layout on wide screens and a 390 × 950 layout on phones, each scaled to fit.
- **Pauses** when the page isn't on screen.
- **Files:**
  - `live/index.html`: the page and its styles.
  - `live/app.js`: behaviour. It holds the companions, their courses and lines in `PEOPLE` and `COURSES`, and both
    layouts in `L`.
  - `live/character.js`: the drawn 3D companion.
  - `live/companions.json`: all 101 companions, built by `scripts/preview_home/build_people.py` from `app/starter_companions.py`
    and `app/course_data/`. Each has a role, place, expertise, signature phrase and drawn look, and five courses: the ones they
    teach first, then courses for their expertise.
  - The voice (`live/app.js`): what the companion says in its bubble is read aloud with the browser's own speech, a
    woman's or a man's voice to match the companion (`companions.json`: `voice.gender`, from the bio's pronouns, else
    the profile's pitch), at their accent, rate and pitch. It starts at the visitor's first tap, click or key (browsers
    allow sound only then); the speaker button in the top bar mutes it, and the choice is remembered.
  - **The companion is a living portrait** of the companion's own picture (`live/portrait.js`), moving like the person:
    - it blinks; its eyes follow the cursor with the small jumps real eyes make;
    - its mouth opens in syllables while it speaks, showing teeth and the inside of the mouth;
    - its head turns and nods in depth on the neck, its brows lift, it smiles, and its chest breathes;
    - the page's gestures become a person's: a hello is a head tilt and a nod, a thumbs-up a nod, a cheer a little
      bounce, and pointing at the courses a lean and a look down at them.
  - How the portrait works:
    - `live/busts/<slug>.webp` is the picture (head, shoulders and chest, background removed, colour fringes cleaned off).
      `live/busts/<slug>.json` holds its face's 478 landmarks (MediaPipe's face mesh with irises). Both are made by
      `scripts/preview_home/cut_busts.py` from the owner's full-body pictures (Mojeed's from his site photo).
    - `live/portrait-build.js` builds the meshes from them, in a worker (`live/portrait-worker.js`) so the page never
      stutters. The picture sits on a fine mesh with depth from the landmarks, split along the inside of the lower lip so
      the jaw can drop.
    - Layers drawn over the face: the inside of the mouth (behind the face), the eye whites (the picture with the iris
      painted out), the irises (moving, clipped to the eye's opening by the stencil), and the upper lids. A lid sliding
      down is the picture's own lid at first, then a painted closed lid (the person's lid skin with their lashes along
      its edge: a photo never shows the lid closed). The lids mark the stencil first, so no eye layer ever draws over
      them.
    - Movement is morph targets (blink, jaw, smile, look, brow) and two joints, torso and head, blended per point in the
      vertex shader, which also shifts the light across the face as it turns.
    - The head turns up to about 14 degrees and the shoulders a little more with it: from a single front photo, the
      far side of a head turned further would have to be made up.
    - `character.js`, the drawn companion, is only used if a portrait can't be loaded.
    - Only the last few portraits are kept in memory.
  - `window.__preview.S.pose = { blink: 1 }` (or `eyeX`, `eyeY`, `yaw`, `pitch`, `talk`, `mouth: "grin"`) holds a
    pose, for checking how a portrait looks; `= null` lets it move again.
  - `live/lane.js`: Game Mode along the foot of the hero. The learner from Learning City runs across, jumping book
    stacks and catching sparks, with the chosen companion flying after them, and a bubbling balloon links to /game.
    The figures are drawn the way `static/game/play.html` draws them.
  - `live/faces/`: each companion's face, cut from the owner's full-body picture by `scripts/preview_home/crop_faces.py`;
    Mojeed's comes from his site photo.
  - `live/vendor/`: three.js r170, MIT, with its licence.
- **To check it in a browser:** `window.__preview` drives it (`swapTo('chloe')`, `moveBy(1)`, `poke()`).
- **Companions are AI personas,** not real people. Their names, roles, cities and courses match the site.
