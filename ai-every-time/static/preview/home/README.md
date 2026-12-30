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
  - **The companion is a real 3D person** (`live/person3d.js`), built from the same people as GDAI City (the Microsoft
    Rocketbox avatars, MIT licence) and matched to the companion's own picture: the face whose own hair is closest to
    theirs (borrowed hair floats off other heads, so it isn't used), their skin (the whole face's median colour in the
    photo), hair, eye and tie colours, beard, hijab, and their suit, shirt and trousers in their own colours. Fatima
    Diallo's gele and Mojeed's high-top, which GDAI City doesn't have, are made in `person3d.js`.
    - It moves with motion-captured clips (idle, talk, wave, cheer), blended by hand so a change never pops, and on top
      of them what the page asks: the head and eyes turn to the cursor or the course, it blinks, smiles, raises its
      brows and opens its jaw as it speaks; a thumbs up and pointing at the courses are posed from the skeleton. A
      companion turns round to face you as they come in, and can be dragged round like a 3D model.
  - How the 3D people work:
    - `live/people/`: the GDAI City people's parts the companions use (faces with hair, suits, the hijab, the skeletons
      and the clips; GLB files with colour masks, 13 MB, about 1 MB per companion, loaded when they're chosen) and the
      Rocketbox licence, which must ship with them. Copied from GDAI City (`aieverytime`:
      `client/public/mv-assets/people`, built by `scripts/metaverse-avatars` there), with three masks patched for the
      page: the women's suit's shirt cuffs take the blouse colour (`business_female_01-body-m0.png`), and the men's
      suit's tie is a colour of its own, so each man's tie is his (`business_male_01-body-m0/m1.png`).
    - `live/person-build.js` assembles a person from a look (GDAI City's Look: `shared/metaverse/look.ts` there), as
      GDAI City's `humans.ts` does: parts bound to one skeleton, recoloured with their masks, glasses fitted to the face.
      Downloads are shared; ones no companion uses any more are freed after a while.
    - `scripts/preview_home/companion_looks.json`: what was matched to each companion's picture (face, colours measured
      from the photo, clothes, notes); `build_people.py` turns it into each companion's `look` in `companions.json`
      (the suits a little darker and the eyelids in their skin, as the page lights them).
    - **Photo faces** (`live/faces3d/`, made by `scripts/preview_home/photo_faces/`, see its README): a companion
      who has one wears their own picture's face: the stock head's shape fitted to the photo (eyes, brows, nose,
      mouth, outline) and the photo baked into its texture, so they look like their photo while still blinking,
      smiling, talking and turning. `person-build.js` loads the two small files (50-180 KB together, 13 MB for all)
      only for the companion being built, from their `look.photo` in `companions.json`; without them, or if they can't
      be loaded, the stock face as before. Their skin colour (`look.colors.skin`, shared by the neck and hands) is then
      the one measured on the photo, and their irises the photo's eye colour. The bake also paints the stock heads'
      scalp band in the hair colour (it showed as a grey band), the beard with soft edges, and evens the skin tone over
      the whole head so turned faces have no seam. All 101 companions have one. `?photoface=0` on the page's address
      shows the stock faces, to compare.
      - Mojeed has a look made in Blender, worn only with `?mojeed=blender` on the page's address (`look.blender` in
        companions.json, applied by `app.js`; `scripts/preview_home/blender/README.md` says how to make it the
        default). In it the high-top is a model (`faces3d/mojeed-abisiga-hightop.glb`, `look.hightopModel`).
        `person3d.js` fits it to the head bone, grows its fuzzy shells, writes alpha 1 for it (the canvas is
        see-through), and puts the top anchor (the phone's speech bubble) on its top. If it can't be loaded, the
        simple high-top is used, with a warning.
      - Their face, fade, beard and texture are refined in Blender too: `scripts/preview_home/blender/README.md`.
        `fit.py` on Mojeed (or `--all`) re-makes only the plain photo face; that folder's `rebuild.sh` makes the
        Blender look's own files (`faces3d/mojeed-abisiga-blender.*`).
      - Rebuild one companion: `fit.py <slug>` (from `ai-every-time/`, with the Python described in
        `scripts/preview_home/photo_faces/README.md`), all: `fit.py --all`; then
        `python scripts/preview_home/build_people.py static/preview/home/live/companions.json`.
    - `character.js`, the drawn companion, is only used if a 3D person can't be loaded.
    - Only the last few companions are kept in memory.
  - `window.__preview.S.pose = { blink: 1 }` (or `eyeX`, `eyeY`, `yaw`, `pitch`, `talk`, `mouth: "grin"`) holds a
    pose, for checking how a companion looks; `= null` lets it move again. `window.__preview.now()` is the page's clock (for a
    gesture in a held pose: `gestures: [{ name: "wave", at: now, until: now + 2 }]`).
  - `live/lane.js`: Game Mode along the foot of the hero. The learner from Learning City runs across, jumping book
    stacks and catching sparks, with the chosen companion flying after them, and a bubbling balloon links to /game.
    The figures are drawn the way `static/game/play.html` draws them.
  - `live/faces/`: each companion's face, cut from the owner's full-body picture by `scripts/preview_home/crop_faces.py`;
    Mojeed's comes from his site photo.
  - `live/vendor/`: three.js r170, MIT, with its licence.
- **To check it in a browser:** `window.__preview` drives it (`swapTo('chloe-tremblay')`, `moveBy(1)`, `poke()`).
- **To check every companion:** `node scripts/preview_home/check_companions.js <page url> <folder> [slugs]` renders
  them in six poses; `scripts/preview_home/record_demo.js` records a smooth demo video. Both step the page's clock by
  hand, so they work with software rendering.
- **Handing over:** `HANDOFF.md` beside this file is the guide for a teammate taking over the page.
- **Companions are AI personas,** not real people. Their names, roles, cities and courses match the site.
