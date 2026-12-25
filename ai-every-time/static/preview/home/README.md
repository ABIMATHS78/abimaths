# Home page preview: interactive AI learning companions (hidden)

Open `/static/preview/home/` (it redirects to `live/index.html`). Not linked anywhere, and marked noindex.

- **What it is:** the approved companion concept video (23 December 2026), rebuilt as a real page that the visitor drives:
  - **Hello.** The companion pops in, waves and says hello.
  - **Cursor.** Its eyes and head follow your cursor.
  - **Courses.** Swipe or drag them, use the arrows, the arrow keys or a sideways scroll, or click a side card. The companion
    looks at each course as it arrives, gives a thumbs-up and says what it thinks.
  - **Companions.** All 101 are in the "Choose your companion" strip (scroll it, or use its arrows): the old one spins away,
    the new one spins in and says hello, and the courses flip to theirs.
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
  - `live/heads/`: each companion's own head (hair, face and neck, background removed) for the 3D companion, cut from
    the owner's full-body picture by `scripts/preview_home/cut_heads.py` (Mojeed's from his site photo), and
    `heads.json` with the colour of the jacket they wear, for the body. `build_people.py` adds both to `companions.json`.
    `character.js` puts the head on a gently curved surface on the drawn body: it turns, nods while speaking and
    the body waves and points as before.
  - `live/lane.js`: Game Mode along the foot of the hero. The learner from Learning City runs across, jumping book
    stacks and catching sparks, with the chosen companion flying after them, and a bubbling balloon links to /game.
    The figures are drawn the way `static/game/play.html` draws them.
  - `live/faces/`: each companion's face, cut from the owner's full-body picture by `scripts/preview_home/crop_faces.py`;
    Mojeed's comes from his site photo.
  - `live/vendor/`: three.js r170, MIT, with its licence.
- **To check it in a browser:** `window.__preview` drives it (`swapTo('chloe')`, `moveBy(1)`, `poke()`).
- **Companions are AI personas,** not real people. Their names, roles, cities and courses match the site.
