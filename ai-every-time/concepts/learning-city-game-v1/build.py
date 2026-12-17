import json, os
D = os.path.dirname(os.path.abspath(__file__)) + '/'
s = open(D + 'index.html').read()
p = json.load(open(D + 'people.json'))
data = [{k: v for k, v in x.items() if k in ('slug', 'name', 'what', 'sig')} for x in p]
g = s.replace('__PEOPLE__', json.dumps(data, ensure_ascii=False))
open(D + 'game.html', 'w').write(g)
a = "  const cur = $(\"#cursor\"); cur.style.display = \"block\"; let last = 0, started = false;"
assert a in g
l = g.replace(a, a + "\n  window.__dbg = () => ({ x: Math.round(P.x / 48 * 10) / 10, xp: G.xp, ideas: G.ideas, card: G.card, done: G.done, bugs: BUGS.filter((b) => b.dead >= 0).length, doors: DOORS.filter((d) => d.seen).length, sparks: G.sparks.filter(Boolean).length, y: Math.round(P.y), vx: Math.round(P.vx), vy: Math.round(P.vy), on: P.on, hurt: +P.hurt.toFixed(2), falls: G.falls || 0, bx: BUGS.map((b) => +(b.x / 48).toFixed(1) + (b.dead >= 0 ? 'x' : '')).join(' ') });")
open(D + 'local.html', 'w').write('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n' + l + '\n</html>')
