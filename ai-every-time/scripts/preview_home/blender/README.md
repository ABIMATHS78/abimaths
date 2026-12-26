# Blender work on the home page's companions

Mojeed Abisiga's companion ("Modelled on our founder") is made in Blender on top of the photo-faces pipeline
(`../photo_faces/`), so the big 3D companion on the home page preview looks like their photo: a real high-top fade,
the photo's beard and a face refined against the photo. Everything here runs headless with the free Blender 4.2 LTS
(`blender -b --python ...`, the Linux x64 tarball from download.blender.org); no add-ons or paid services.

## Trying it out: `?mojeed=blender`

The Blender look is **opt-in**. Everyone sees Mojeed as before (the plain photo face, `faces3d/mojeed-abisiga.webp`
/ `.bin`, and the simple high-top made by the page), and merging this work changes nothing they see. The Blender
look is worn only when the page's address says so:

- live site: <https://www.aieverytime.org/?mojeed=blender> (signed out: signed-in visitors get the app's home, not
  this page; a private window works)
- locally: `/?mojeed=blender`, or `/static/preview/home/live/index.html?mojeed=blender`

With the flag, Mojeed is also brought up second in the strip of faces (normally he is last), so one click shows
him. The flag is the companion's first name: `app.js` applies any companion's `look.blender` when the address has
`?<first name>=blender`.

How it fits together:

- `finish.py` writes `faces3d/mojeed-abisiga-blender.json`: the Blender face's files
  (`faces3d/mojeed-abisiga-blender.webp` / `.bin`), the high-top (`faces3d/mojeed-abisiga-hightop.glb`), the skin
  colour and blink (from `mojeed-abisiga.json` "look") and, after a full rebuild, the fit's eye shift.
- `build_people.py` puts it into `companions.json` as `look.blender` = `{photo: {tex, shape, skin, blink}, colors:
  {skin, eyeshadow}, hightopModel}`. The rest of the look (and `faces3d/index.json`) is the plain photo face's.
- `app.js` removes `look.blender` from every look as companions.json loads, and with the flag merges it into the
  look (`colors` and `photo` key by key). `person-build.js` then loads the Blender face's files, and `person3d.js`
  loads the high-top model only when the look has `hightopModel`, so without the flag nothing new is downloaded
  and the page draws exactly what it drew before (checked pixel for pixel against `master`).

## Making it the default

When the owner is happy with it:

1. Add `"blender": "default"` to Mojeed's entry in `scripts/preview_home/companion_looks.json`.
2. `python scripts/preview_home/build_people.py static/preview/home/live/companions.json` (from `ai-every-time/`).
   It then merges the override into Mojeed's look itself (as `app.js` does with the flag) instead of writing
   `look.blender`, so everyone sees the Blender look and `?mojeed=blender` does nothing.
3. Check the page, open a pull request, and say in it that Mojeed's look changes for everyone.

The plain photo face's files can stay (a step back uses them). To step back, remove the `"blender"` entry and run
`build_people.py` again.

## What it makes (in `static/preview/home/live/`)

| file | what | made by |
|---|---|---|
| `faces3d/mojeed-abisiga-hightop.glb` (~315 KB) | the high-top, grown out of the scalp ("flush"): round the head its walls rise straight up from where the scalp is widest at the cut, so it is never wider than the head under it (no brim) and its lower edge meets the scalp; the skull curving in above is filled by the hair. The cut (`hightop_cut.py`, shared with the texture) is a lined-up hairline across the forehead that steps down at the temples to the sides' cut (`corner`). Flat top, slightly domed, rounded top edges (`rtop`), flaring wider to the top (`flare`), with soft seeded lumps in the walls, the top edge and the top's height (`lump`, `lump_y`, none at the cut) so it reads as cut hair, not a turned block. The temple corners are rounded and shallow (`corner` spans 25-40 degrees, the side cut only 1 cm below the front). A light shade is baked into the vertex colour. The coil texture (colour, normal, and the coils' height in alpha) is made with numpy; it runs up the walls from one height all round, so the pattern doesn't jump where the cut steps. | `build_hightop.py`, `hightop_cut.py` |
| `faces3d/mojeed-abisiga-blender.bin` | the face shape (same format as every photo face): fit.py's fit plus the edits in `mojeed-abisiga.json` "face". These give a longer lower face and a lower chin (nasion to chin about 1.68 eye distances, as the photo), a wider mouth (its corners moved out), fuller cheeks, a shorter upper lip, narrower nose wings, a face a little narrower from the cheekbones up, and a broader top of the head (the photo's head runs up nearly straight from the temples into the fade). | `refine_face.py` |
| `faces3d/mojeed-abisiga-blender.webp` | fit.py's texture with all of the changes listed below the table | `refine_texture.py` |
| `faces3d/mojeed-abisiga-blender.json`, `companions.json` `look.blender` | the files above, the skin colour measured against the photo on the page (`#673e31`) and blink, and `hightopModel` | `finish.py`, `build_people.py` |

What `refine_texture.py` changes in fit.py's texture:

- **The fade.** Dense close-cropped hair just under the high-top at the sides and back (`plateau` of its length), then
  thinning to skin about halfway down to the ears. Its densest part lets the stock hair paint through (alpha), so it
  darkens up into the hair. The forehead has a crisp line-up (no fade). The fade has its own, wider corner (`fade_corner`), so the temples under the hair's corners stay light and the fade darkens further back, above the ears.
- **The photo's beard, painted procedurally** (`fade.beard`). A short boxed jaw beard: everything within `band`/2 (3D,
  about 2.6 cm wide) of a centre line given in a chart of the lower face (angle round the face against height), laid
  on the face just inside the jaw's outline from the chin along the jaw, round its corner and up in front of the ear,
  fading out up the sideburn into the fade (`strap_dens`). Its edges are feathered (`edge`), its density varies in
  patches (`mottle`) and it is dark brown-black with skin showing through (`dens`, `grain`). A broad rounded goatee
  under the lower lip merges into it at the chin, not hanging below it. A thin moustache with a gap at the middle. Everything fit.py or the
  photo left dark elsewhere in the lower face (the photo's own beard, fit.py's painted one) is skin again, so the
  lower cheeks and the skin between the moustache and the jaw band are clear.
- **The middle of the forehead.** The head's UV seam runs down it into a V-shaped notch in the texture; the notch is
  filled (`notch`) and fit.py's faint dark wedge along it is filled from the forehead either side (`forehead_fill`).
- **Cleaning.** The old dark scalp band, the ears and the temples are cleaned up. The far temple is mirrored from the
  near one, because the photo is turned slightly.
- **The photo patch's edge.** Its thin lines and steps in tone are evened out, and alpha 1 is set on all of the head's
  skin (`all_photo_above`), so the page paints none of the stock face's scalp, brows or beard (look.beard is "full"). Without that, the page painted the stock brows, scalp and beard at part strength round the
  patch, which showed as dark arcs on the temples.
- **Gutters.** Every UV piece gets a gutter in both colour and alpha, so there is no line down the forehead seam.
- **Small touches.** Soft highlights go on the forehead, the cheekbones and the nose. The eye whites are dimmed to the
  photo's.

`live/person3d.js` loads `look.hightopModel` when the look has a `hightop` (only with `?mojeed=blender`, until it
is made the default). It fits the model to the head bone with a
least-squares fit of the head's rest pose to the bone, so the hair turns, nods and talks with the head. It grows six
close shells (to 5 mm) over the block, faded in smoothly by the coils' height (blended, drawn after the block, outwards), for a
soft fuzzy outline with no jaggies or pale specks. The hair's materials always write
alpha 1, because the canvas is see-through and the page would otherwise show through the hair. The top anchor, which
the phone's speech bubble sits above, goes on the model's top. If the file can't be loaded or fitted, the page falls
back to the old simple high-top (`makeHighTop`), with a warning in the console. That fallback reads as a box on a
shaved head, because the texture's scalp is now skin with a fade; it should only happen if the download fails.

## Rebuild

From `ai-every-time/`:

```
BLENDER=/path/to/blender-4.2/blender PY=/path/to/photo-faces/python scripts/preview_home/blender/rebuild.sh
```

It runs `fit.py --photo-beard 0.95 mojeed-abisiga`, which needs the photo-faces Python and models (see its README).
It keeps fit.py's shape and texture aside, then builds everything above from them and from `mojeed-abisiga.json`,
which holds all the settings. With `SKIP_FIT=1` it starts instead from `<workdir>/fit.bin` and `fit.webp` of an
earlier run. The same inputs give the same files, byte for byte. It takes about two minutes (15 s with
`SKIP_FIT=1`). It writes only the `-blender` files, `mojeed-abisiga-hightop.glb` and `companions.json`: fit.py's own output
over the plain photo face (`faces3d/mojeed-abisiga.webp` / `.bin` and its `faces3d/index.json` entry) is kept
aside and put back. The workdir defaults to `/tmp/mojeed-abisiga-blender`; the two .blend files here are copied from it
(saved from that neutral path), by hand, after a rebuild.

Re-running `fit.py` on Mojeed (or `fit.py --all`) re-makes only the plain photo face; the Blender look keeps its own
files. To build the Blender look on a new fit, run `rebuild.sh` (without `SKIP_FIT`).

The steps, each a script here:

1. `export_head.py`: the stock and fitted heads as OBJ, in the page frame.
2. `refine_face.py`: shape keys Basis, fit and refine; writes the .bin.
3. `export_head.py --shape`: the refined head.
4. `bake_maps.py`: where each texel lies on the head.
5. `build_hightop.py`
6. `refine_texture.py`
7. `finish.py`

`render_head.py` renders a head, with or without the hair, at any turn, for comparing with the photo.

## Editing by hand

- `mojeed-abisiga-face.blend` holds the head with its shape keys, with its textures packed in. To change the face,
  sculpt the "refine" key and save. Then write the .bin from it:
  `blender -b --python refine_face.py -- mojeed-abisiga <stock> <fitted> out.bin --from-blend mojeed-abisiga-face.blend`,
  and copy it to `faces3d/mojeed-abisiga-blender.bin`.
  Blinking, smiling, talking and the brows move whatever shape is there.
- `mojeed-abisiga-hightop.blend` is the hair as built, with its textures packed in. It is for looking at; to change
  the hair, rebuild from the parameters.
- Most changes are a number in `mojeed-abisiga.json`:
  - `hightop`: `flush` (grown from the scalp; without it the older superellipse block of width `a`); the cut heights
    at front, side and back and the temples' `corner` (degrees round the head); `drop` (how far the hair's edge
    overlaps the fade); top height, `tilt` and `dome`; `flare`; `taper`/`proud` (how it leaves the scalp);
    `flush_span`, `plan_smooth`, `box`; `lump`, `lump_y`, `lump_h`; ring points `N`, wall rows `NW`; the baked shade `ao_min`/`ao_h`; colours
    `base`/`tip`/`tip_pow`; the coil size `coil` and the clumping `clump_w`; roughness; bump.
  - `fade`: lengths, `plateau`, `gamma`, darkness, grain, sideburns, `hair_paint`, `seam`, `all_photo_above`,
    `fade_corner`, `beard` (its own `_` note says what each number is; also `mottle`, `mottle_sigma`), `forehead_fill`, `gutter`, `notch`, `highlights`, sclera.
  - `face`: the edits (a `move` with `one_side` is not mirrored: the mouth's left corner, for the photo's smirk). Check
    proportions against the photo with eye-aligned landmarks (nasion to chin, face width and mouth width over the eye
    distance; photo 1.68, 2.14, 0.91).
  - `look`: skin colour and blink.
- Check any change on the page (`/?mojeed=blender`), frontally and turned, as `static/preview/home/README.md` says.

## Doing the next companion

1. Fit the photo face as usual (`fit.py <slug>`).
2. Copy `mojeed-abisiga.json` to `<slug>.json` and set `SLUG` in a copy of `rebuild.sh`. It writes
   `faces3d/<slug>-blender.*`, worn with `?<first name>=blender` until made the default as above.
3. Keep only the steps the look needs:
   - `build_hightop.py` is for a high-top. For other hair, write a builder in the same style: cut to the fitted scalp,
     exported in the page frame, worn through a `look.<x>Model` entry that `person3d.js` fits to the head bone the
     same way.
   - In `fade`, drop `beard` and `hair_paint` if the photo has no beard or fade.
4. Tune the numbers against the photo with page shots at rest, at yaw ±0.5 and at pitch ±0.3.
5. For the textures, debug by painting test colours into the webp, such as one colour above the cut and another for
   the band just under it. Look at them on the page, because the page recolours the skin (see the recolour shader
   in `person-build.js`): a texel's lightness relative to the stock skin, no darker than 0.12, with alpha deciding
   how much stock paint shows.
