"""Put the live home page's own markup into the sample, with its images local and its links pointing at the live site."""
import json
import os
import re

D = os.path.dirname(os.path.abspath(__file__)) + '/'
live = json.load(open(D + 'live.json'))
people = json.load(open(D + 'people.json'))
html = live['appHTML']
html = html.replace('/static/icons/logo-256.webp', 'logo-256.webp')
srcs = re.findall(r'src="(/api/companions/\d+/avatar[^"]*)"', html)
assert len(srcs) == len(people), (len(srcs), len(people))
for src, p in zip(srcs, people):
    html = html.replace(f'src="{src}"', f'src="faces/{p["slug"]}.webp"', 1)
html = re.sub(r'href="/([a-z-]*)"', r'href="https://www.aieverytime.org/\1"', html)
data = [{k: v for k, v in p.items() if k != 'photo'} for p in people]
s = open(D + 'index.src.html').read()
s = s.replace('__LANDING__', html).replace('__PEOPLE__', json.dumps(data, ensure_ascii=False))
s = re.sub(r'(SHOW = \[.*?\];)', lambda m: m.group(1).replace('"/', '"https://www.aieverytime.org/'), s, flags=re.S)
open(D + 'index.html', 'w').write(s)
head = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n'
open(D + 'local.html', 'w').write(head + s + '\n</html>')
print('built', len(s))
