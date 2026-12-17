import json, os
D = os.path.dirname(os.path.abspath(__file__)) + '/'
s = open(D + 'index.html').read()
p = json.load(open(D + 'people.json'))
data = [{k: v for k, v in x.items() if k in ('slug', 'name', 'what', 'sig')} for x in p if not x.get('real')]
g = s.replace('__PEOPLE__', json.dumps(data, ensure_ascii=False))
open(D + 'game.html', 'w').write(g)
open(D + 'local.html', 'w').write('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n' + g + '\n</html>')
print(len(data), 'companions', len(g), 'bytes')
