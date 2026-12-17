"""Cut the home page's eight companions out of their photos, for the profile that opens when a face is clicked."""
import io
import json
import os
import subprocess

from PIL import Image
from rembg import new_session, remove

D = os.path.dirname(os.path.abspath(__file__)) + '/'
os.makedirs(D + 'cut', exist_ok=True)
people = json.load(open(D + 'people.json'))
session = new_session('isnet-general-use')
for p in people:
    if not p['photo']:
        print(p['slug'], 'no photo')
        continue
    raw = subprocess.run(['curl', '-sSfL', p['photo']], capture_output=True, check=True).stdout
    im = Image.open(io.BytesIO(raw)).convert('RGB')
    im.thumbnail((900, 1200))
    cut = remove(im, session=session, post_process_mask=True)
    cut = cut.crop(cut.getbbox())
    cut.thumbnail((720, 960))
    cut.save(D + f"cut/{p['slug']}.webp", 'WEBP', quality=86, method=6)
    print(p['slug'], cut.size)
