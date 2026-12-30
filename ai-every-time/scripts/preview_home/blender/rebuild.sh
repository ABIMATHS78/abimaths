#!/bin/bash
# Rebuild Mojeed's Blender-made high-top, refined face and fade from scratch (see README.md here).
#   BLENDER=/path/to/blender PY=/path/to/photo-faces/python [APP_PY=the app python, default python3] scripts/preview_home/blender/rebuild.sh [workdir]
# Run from ai-every-time/. Writes live/faces3d/mojeed-abisiga-blender.{bin,webp,json}, mojeed-abisiga-hightop.glb
# and companions.json (look.blender, worn only with ?mojeed=blender). The plain photo face everyone sees
# (faces3d/mojeed-abisiga.{bin,webp} and its faces3d/index.json entry) is left as it was. Steps 2-7 need only
# Blender and numpy/scipy/pillow; step 1 also needs fit.py's set-up (mediapipe, opencv, the free models:
# photo_faces/README.md). SKIP_FIT=1 skips step 1 and
# uses <workdir>/fit.bin, fit.webp (and fit-index.json, if there) from an earlier run.
set -euo pipefail
SLUG=mojeed-abisiga
HERE=scripts/preview_home/blender
LIVE=static/preview/home/live
W=$(realpath -m "${1:-/tmp/$SLUG-blender}"); mkdir -p "$W"
: "${BLENDER:?set BLENDER to the Blender 4.2 executable}"; PY=${PY:-python3}
if [ -z "${SKIP_FIT:-}" ]; then
  # 1. fit.py's photo face (shape + texture), as for every companion, copied into the workdir: the steps below start
  # from it. fit.py writes over the plain photo face's files, so those are kept aside first and put back afterwards.
  mkdir -p "$W/keep"; cp $LIVE/faces3d/$SLUG.bin $LIVE/faces3d/$SLUG.webp $LIVE/faces3d/index.json "$W/keep/"
  $PY scripts/preview_home/photo_faces/fit.py --photo-beard 0.95 $SLUG
  cp $LIVE/faces3d/$SLUG.bin "$W/fit.bin"; cp $LIVE/faces3d/$SLUG.webp "$W/fit.webp"
  $PY -c "import json,sys;json.dump(json.load(open(sys.argv[1]))[sys.argv[2]],open(sys.argv[3],'w'))" $LIVE/faces3d/index.json $SLUG "$W/fit-index.json"
  cp "$W/keep/$SLUG.bin" "$W/keep/$SLUG.webp" "$W/keep/index.json" $LIVE/faces3d/
fi
# 2. the stock and fitted heads as OBJs for Blender
$PY $HERE/export_head.py $SLUG "$W/stock" --stock
$PY $HERE/export_head.py $SLUG "$W/fitted" --shape "$W/fit.bin" --tex "$W/fit.webp"
# 3. the face refined against the photo ($SLUG.json "face"): the page's shape file
"$BLENDER" -b --python $HERE/refine_face.py -- $SLUG "$W/stock" "$W/fitted" "$W/$SLUG.bin" --blend "$W/$SLUG-face.blend"
$PY $HERE/export_head.py $SLUG "$W/refined" --shape "$W/$SLUG.bin" --tex "$W/fit.webp"
# 4. where each texel lies on the refined head
"$BLENDER" -b --python $HERE/bake_maps.py -- "$W/refined"
# 5. the high-top, cut to the refined scalp
$PY -c "import json,sys;json.dump(json.load(open('$HERE/$SLUG.json'))['hightop'],open(sys.argv[1],'w'))" "$W/hightop.json"
"$BLENDER" -b --python $HERE/build_hightop.py -- "$W/refined" "$W/$SLUG-hightop.glb" "$W/hightop.json" --blend "$W/$SLUG-hightop.blend"
# 6. the fade, sideburns, ears and eyes painted into fit.py's texture
$PY $HERE/refine_texture.py $SLUG "$W/refined" --in "$W/fit.webp" --out "$W/$SLUG.webp"
# 7. onto the page, as an override worn only with ?mojeed=blender (finish.py: faces3d/$SLUG-blender.json)
cp "$W/$SLUG.bin" $LIVE/faces3d/$SLUG-blender.bin; cp "$W/$SLUG.webp" $LIVE/faces3d/$SLUG-blender.webp
cp "$W/$SLUG-hightop.glb" $LIVE/faces3d/
$PY $HERE/finish.py $SLUG "$W/fit-index.json"
${APP_PY:-python3} scripts/preview_home/build_people.py $LIVE/companions.json
echo "done: check the page at /?mojeed=blender, frontally and turned (static/preview/home/README.md)"
