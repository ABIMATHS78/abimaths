# Home page preview: interactive AI learning companions (hidden)

Open `/static/preview/home/` (it redirects to `live/index.html`). Not linked anywhere, and marked noindex.

- **What it is:** the approved companion concept video (23 December 2026), rebuilt as a real page that the visitor drives:
  - **Hello.** The companion pops in, waves and says hello.
  - **Cursor.** Its eyes and head follow your cursor.
  - **Courses.** Swipe or drag them, use the arrows, the arrow keys or a sideways scroll, or click a side card. The companion
    looks at each course as it arrives, gives a thumbs-up and says what it thinks.
  - **Companions.** Pick one of the eight faces: the old one spins away, the new one spins in and says hello, and the courses
    flip to theirs.
  - **Start.** Start on the middle course: the companion cheers, confetti, then the real course page opens.
  - **Clicks and idle.** Click the companion for a wave or a thumbs-up. Leave the page idle and it suggests swiping.
- **Wide screens and phones:** a 1280 × 720 layout on wide screens and a 390 × 950 layout on phones, each scaled to fit.
- **Pauses** when the page isn't on screen.
- **Files:**
  - `live/index.html`: the page and its styles.
  - `live/app.js`: behaviour. It holds the companions, their courses and lines in `PEOPLE` and `COURSES`, and both
    layouts in `L`.
  - `live/character.js`: the drawn 3D companion.
  - `live/faces/`: the companions' own photos for the picker, cut square from the photos the site uses (`starter_companions.csv`).
  - `live/vendor/`: three.js r170, MIT, with its licence.
- **To check it in a browser:** `window.__preview` drives it (`swapTo('chloe')`, `moveBy(1)`, `poke()`).
- **Companions are AI personas,** not real people. Their names, roles, cities and courses match the site.
