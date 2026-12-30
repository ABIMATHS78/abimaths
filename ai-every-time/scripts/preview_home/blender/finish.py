"""Write a companion's Blender-made look as an override, faces3d/<slug>-blender.json, which build_people.py puts into
companions.json as look.blender. The page uses it only when its address asks for it (?mojeed=blender: the
companion's first name), so the companion everyone sees stays as it is until the override is made the default
(README.md here, "Making it the default").

    python scripts/preview_home/blender/finish.py mojeed-abisiga [<workdir>/fit-index.json]

It holds the face's files (<slug>-blender.webp / .bin), the high-top (<slug>-hightop.glb) and the skin colour and
blink in <slug>.json's "look", and, given fit.py's faces3d/index.json entry from the run the face was made from
(rebuild.sh keeps it), that fit's eye shift; otherwise the page takes it from the plain photo face's entry.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
slug = sys.argv[1]
cfg = json.loads((Path(__file__).resolve().parent / f"{slug}.json").read_text()).get("look", {})
out = {"tex": f"faces3d/{slug}-blender.webp", "shape": f"faces3d/{slug}-blender.bin",
       **{k: cfg[k] for k in ("skin", "blink") if k in cfg},
       "hightopModel": f"faces3d/{slug}-hightop.glb"}
if len(sys.argv) > 2 and Path(sys.argv[2]).exists():
    fit = json.loads(Path(sys.argv[2]).read_text())
    out.update({k: fit[k] for k in ("eyeShift",) if k in fit})
path = ROOT / f"static/preview/home/live/faces3d/{slug}-blender.json"
path.write_text(json.dumps(out, indent=1) + "\n")
print(path.relative_to(ROOT), out)
