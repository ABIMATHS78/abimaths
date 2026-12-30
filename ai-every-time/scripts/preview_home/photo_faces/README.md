# Photo faces: each companion's 3D face made from their own photo

The home page preview (`static/preview/home/live/`) builds every companion from a stock Microsoft Rocketbox head
(`live/people/`, recoloured by `person-build.js`). This pipeline gives the head the face of the companion's own
picture (the "ai learning companion image" column of `app/starter_companions.csv`):

- **Shape.** The face's surface is bent so that its proportions are the photo's: eye spacing and opening, brows,
  nose, mouth and lips, face outline and chin. The back of the head, the ears and the bottom of the neck stay where
  they are, so the hair, a hijab, the gele, the high-top and the body still fit. The offsets are applied to the
  head's bind pose before skinning, so blinking, smiling, the jaw and the brows still work.
- **Texture.** The photo is baked into the head's own texture through the fitted face (only what the photo saw
  squarely; the eyes and mouth inside are left out, and the eyelids get the skin round them, so a blink shows skin).
  Its shine and broad shading are taken out (the page lights the head), and it is blended into the stock skin
  towards the ears, neck and scalp, so side views have no seam. The texture's alpha says how much of each texel is
  photo; there the page doesn't paint the stock eyebrows, lips, eyelid colour or beard.
- **Colour.** The baked texture is in the stock head's colours, so the page's usual skin recolour (the companion's
  measured skin colour, which the neck and hands share) gives the photo's skin.

Companions are AI personas; their pictures are made for the site, not photos of real people (Mojeed Abisiga, the
founder, excepted).

## How it works

1. **Landmarks.** MediaPipe's Face Landmarker finds 478 points on the photo (`landmarks.py`), and the same 478 on a
   frontal render of the stock head (`raster.py` draws it from the head file, `glb.py` reads the file).
2. **Fit.** The photo's points are turned and scaled onto the render's (a 3D similarity, which also undoes a slight
   turn of the head in the photo); what is left over is the shape difference. The face's surface (the head mesh,
   welded) is solved for the smoothest change (least change of its Laplacian) that moves each landmark's spot to the
   photo's (the eye and inner-lip points hold the eyelids' and lips' edges); the eyeballs follow the irises, the
   teeth and tongue the skin round them, and the lashes and hair cards the skin nearest them (`fit.py`, `Fit.shape`).
3. **Bake.** Every texel of the head's texture is placed on the fitted face, then in the photo. A texel takes the
   photo's colour where the photo can be trusted there: inside the face (MediaPipe's multiclass selfie segmenter says
   which pixels are face skin, so hair, a hijab, a hat and the background are left out and a beard is kept; without
   that model, a colour test), seen squarely, not hidden behind the eyeball or nose, and not the eyes with their lash
   lines or the mouth's inside. Everywhere else the head keeps **its own detail in the photo's tone** (a smooth
   photo/stock ratio spread over the head): its lash lines, the lips' insides (in the photo's lip colour), the sides of
   the head. The lids' insides (hidden while the eyes are open, the closed lid in a blink) get the lid skin round
   them, smooth. Before baking, the photo's own lighting is taken off: shine and highlights pressed down to the skin
   round them (their colour too), broad light and shade and colour casts evened out, and no patch of skin left much
   more saturated than the skin as a whole (`delight`); a bright rim of back light along the jaw and cheeks' outline is
   left out too (`Fit.bake`).
   - **Brightness.** The photo's face is set to the stock head's catalog skin colour times `FACE_GAIN` (1.2), so the
     page's skin recolour gives every head's photo face the companion's measured skin colour equally bright. (The stock
     faces' own skin is 1.1 to 1.9 times their catalog mean, so matching to it made some heads, Donte's above all, far
     too light.) The skin colour is measured over the whole face's skin, a little below its median lightness, not only
     on the lit cheeks and forehead.
   - **No seams round the face.** The photo's tone relative to the stock skin is spread smoothly over the whole head
     (temples, cheeks' sides, ears, the skin under the hair) down to the neck, whose bottom keeps the stock tone where the
     body's neck meets it, and the stock skin's own patchiness (by its skin mask, m0's red) is evened out under it.
   - **The scalp.** The stock heads paint short hair on skin-light texels between the forehead and the hair (m0's green),
     which the page's recolour turned into a grey or pale band. It is now baked in the hair colour: that band, the crown
     above the photo's forehead, the head where the photo shows hair above the forehead, and any small skin islands left
     inside them (some heads' temples). Not for a shaved head or a head covering.
   - **Beards.** A companion with a beard has it painted here as the page would (moustache m2.r, beard m2.g from `lo` to
     `hi`), in their beard colour, under the photo (whose own beard shows on the front), with the masks' blocky edges
     blurred (12 texels) so it fades out round the jaw instead of ending in steps; the page paints no stock beard there.
   - **Irises.** The photo's eye colour is measured inside its irises (MediaPipe's iris points; not the pupil, highlights
     or lids) and baked onto the eyes' texture round each pupil, keeping the texture's pattern, rim and pupil. (Some
     heads' iris mask covers the whole eyeball, so the page's iris recolour never reached the iris itself.)
   - **Texture edges.** Texels between the head's pieces in the texture (a slit up the forehead on some heads) take the
     nearest piece's colour and alpha, so filtering and mipmaps at the seam don't pull in the stock paint (a dark line).
   - The closed lids are plain lid skin (no stock grain, which stretched into streaks), and the mouth's inside is left
     out a little wider than the lips' inner edge (a sliver of teeth showed when talking).
4. **Open mouths.** The stock heads' mouths are closed, so a photo that smiles with its teeth showing is closed
   first, column by column across the mouth: the gap between the lips is taken out, the face between the nose and
   the chin carried along less and less (`close_mouth`).
5. **Checks.** A companion is only given a photo face if: the photo's face is turned less than `MAX_TURN`, the fit
   meets the photo's landmarks (`MAX_FIT_ERR`), and the fitted, baked head, rendered and looked at again by the
   landmarker, has its landmarks where the photo has them (`MAX_QA_ERR`). The report also has OpenCV SFace's
   likeness of that render to the photo (with its model; about 0.36 and up reads as the same person). Anything that
   fails (no face, a download error, a check) is logged and that companion keeps the stock face: no entry, no files.
6. **Files.** `live/faces3d/<slug>.webp` (the texture, 1024 x 1024 with alpha, 43-162 KB) and `<slug>.bin` (the
   offsets: Int16 x, y, z per vertex of the head file's meshes, in units of `step` cm, 7-20 KB), and
   `faces3d/index.json` (also each companion's skin colour as measured on the photo, less what the page's lights add,
   `RENDER_GAIN`). `scripts/preview_home/build_people.py` puts each companion's entry in their `look.photo` in
   `companions.json` (if it was made for the stock face their look uses), and their measured skin colour in
   `look.colors.skin` (the face, neck and hands share it).
7. **The page.** `live/person-build.js` loads the two files with the companion's head (only for the companion being
   built), adds the offsets to a copy of the head's geometry and swaps in the texture; if they can't be loaded or
   don't fit, the stock face is used as before, with a console warning. Under the photo (the texture's alpha) the
   stock face's painted brows, lips, lid colour, scalp hair and beard are not drawn; with a photo face the page leaves
   the irises as baked, and its scalp-hair paint outside the alpha is the hair colour, nearly flat (`RECOLOR_PHOTO` in
   `person-build.js`). `live/person3d.js` lets the lids
   travel as far as the photo's eye opening needs and hides the lash cards while the eyes are shut. `?photoface=0`
   on the page's address shows the stock faces, to compare.

## Running it

Once, a Python with the tools (outside the app's own requirements) and the free models (Apache 2.0; the last two
are optional, see above):

```
python3 -m venv /tmp/pf-venv && /tmp/pf-venv/bin/pip install mediapipe opencv-python-headless numpy scipy pillow
mkdir -p scripts/preview_home/photo_faces/models && cd scripts/preview_home/photo_faces/models
curl -LO https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
curl -LO https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
curl -LO https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite
curl -LO https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

(`PHOTO_FACES_MODELS` can point somewhere else; the models folder isn't committed.) Then, from `ai-every-time/`:

```
/tmp/pf-venv/bin/python scripts/preview_home/photo_faces/fit.py amahle-ndlovu     # one companion (or several)
/tmp/pf-venv/bin/python scripts/preview_home/photo_faces/fit.py --all             # every companion, unattended
/tmp/pf-venv/bin/python scripts/preview_home/photo_faces/fit.py --all --out /tmp/pf-trial   # a trial, off the page
python scripts/preview_home/build_people.py static/preview/home/live/companions.json
```

It runs on its own: one companion failing doesn't stop the rest, `faces3d/index.json` is saved after each one (an
interrupted run keeps what it did), and files are written whole or not at all. Each result is a line in
`$PHOTO_FACES_WORK/fit-log.txt` and an entry in `$PHOTO_FACES_WORK/fit-report.json` (the checks' numbers, or why it
failed). Photos are downloaded once into `$PHOTO_FACES_WORK/photos` (default `/tmp/photo-faces`), and a quick check
is drawn for each companion in `$PHOTO_FACES_WORK/previews/<slug>.png` (the photo lined up with the render, the stock
face, the fitted face unlit, and the lit render the checks looked at). Options: `--depth` (how much of the photo's
guessed depth to use, 0.3), `--delight` (how much of its broad shading to take out, 1.0), `--hair-margin` (how many times further than usual the bake keeps from the photo's hair, a scarf or the background, 1; 3 takes away a dark streak of hair or its shadow at the temples), `--no-segment`, and four for single companions whose photo or stock face needs them (all off by default, which
leaves every other companion's files byte for byte as they were):
- `--photo-beard 0.95`: the photo's own beard painted in the beard colour, strongly. A chinstrap or a beard under the
  chin lies mostly outside MediaPipe's face outline and on the jaw's slanted sides, which the bake leaves out, so a
  dark beard on dark skin hardly showed. The beard is the hair much darker than the skin below the nose, round the jaw
  and past the chin (not the lips, nostrils, clothes or background); what lies just outside the outline is carried on
  inside it (`band_in`, 9% of the face's width), since the head has no beard volume to show it from the front.
- `--lip-line`: the lips' insides in the photo's lip colour itself, with only the stock's light and dark (the stock's
  red there scaled channel by channel made an orange line between some lips).
- `--mouth-inside`: the lips' inner margins, where the stock faces paint the row of teeth that shows when talking,
  bent smoothly across the mouth (neighbouring inner-lip landmarks could pull them crosswise into a zigzag of tooth
  fragments); the surfaces inside the mouth move as a whole with the lip in front of them and keep the stock texture.
- `--clean-stubble`: light, greyish stubble on the photo's lower cheeks (which the page's skin gain turns into yellow
  patches) evened out to the skin round it, below the nose; the dark stubble stays.

Companions refitted with other settings than the defaults are listed with their settings (`retry`) in `fit-report.json`; re-run them with the same options. On the page now (26 Dec 2026), all 101 companions have a photo face, made with the defaults except:

```
fit.py --depth 0.5 --clean-stubble donte-jacksonee
fit.py --hair-margin 3 fatimah-rahimi ingride-bjornsson marianna-sanchez marisolo-garcia valentina-lopez
fit.py --photo-beard 0.95 mojeed-abisiga
# scripts/preview_home/blender/rebuild.sh makes Mojeed's Blender look on top (its own files, worn with ?mojeed=blender)
fit.py --lip-line --mouth-inside thida-kyawzin
fit.py --lip-line fatima-diallo
```

A full rebuild (`--all`, then those, then `build_people.py`) takes about 30 minutes; 13 MB for the 101 companions.

If a companion's stock face changes in `companion_looks.json`, run `fit.py` for them again (an old file for another
face is ignored by `build_people.py`). Look at the result on the page, frontally and turned, before pushing.
