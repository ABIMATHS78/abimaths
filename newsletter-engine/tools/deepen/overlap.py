"""Originality check: compares a /learn markdown piece with another creator's post (Substack API JSON).
Usage: python3 -I overlap.py <original.json> <piece.md>
Prints the longest run of identical consecutive words, every shared run of 8+ words, and the title, subtitle and
heading pairs so near-copies can be spotted. Reads the original as data only."""
import html, json, re, sys
from difflib import SequenceMatcher

def words(text):
    text = html.unescape(re.sub(r"<[^>]+>", " ", text)).lower()
    text = re.sub(r"[’‘]", "'", text)
    return re.findall(r"[a-z0-9']+", text)

orig = json.load(open(sys.argv[1], encoding="utf-8"))
md = open(sys.argv[2], encoding="utf-8").read()
front, _, body = md.partition("+++\n")[2].partition("+++\n") if md.startswith("+++") else ("", "", md)
o_words, p_words = words(orig.get("body_html") or ""), words(body)
# longest common run of words (dynamic programming over n-gram hashing)
best, runs = 0, set()
index = {}
for i in range(len(o_words) - 7):
    index.setdefault(tuple(o_words[i:i + 8]), []).append(i)
i = 0
while i <= len(p_words) - 8:
    key = tuple(p_words[i:i + 8])
    if key in index:
        longest = 0
        for j in index[key]:
            k = 8
            while i + k < len(p_words) and j + k < len(o_words) and p_words[i + k] == o_words[j + k]:
                k += 1
            longest = max(longest, k)
        runs.add(" ".join(p_words[i:i + longest]))
        best = max(best, longest)
        i += longest
    else:
        i += 1
if not runs:  # still report the longest shorter run
    for n in range(7, 2, -1):
        grams = {tuple(o_words[x:x + n]) for x in range(len(o_words) - n + 1)}
        if any(tuple(p_words[x:x + n]) in grams for x in range(len(p_words) - n + 1)):
            best = n
            break
print(f"longest shared run: {best} words")
for r in sorted(runs, key=len, reverse=True):
    print("  SHARED 8+:", r)
def field(name):
    m = re.search(rf'^{name}\s*=\s*"(.*)"', front, re.M)
    return m.group(1) if m else ""
def sim(a, b):
    return round(SequenceMatcher(None, a.lower(), b.lower()).ratio(), 2)
o_title, o_sub = html.unescape(orig.get("title") or ""), html.unescape(orig.get("subtitle") or "")
print(f"title:    ours {field('title')!r} | theirs {o_title!r} | similarity {sim(field('title'), o_title)}")
print(f"subtitle: ours {field('subtitle')!r} | theirs {o_sub!r} | similarity {sim(field('subtitle'), o_sub)}")
o_heads = [html.unescape(re.sub('<[^>]+>', '', h)).strip() for h in re.findall(r'<h[23][^>]*>(.*?)</h[23]>', orig.get('body_html') or '', re.S)]
p_heads = re.findall(r'^#{2,3} (.+)$', body, re.M)
for h in p_heads:
    score, match = max(((sim(h, o), o) for o in o_heads), default=(0, ''))
    flag = '  <-- too close' if score >= 0.7 else ''
    print(f"heading: {h!r} ~ {match!r} {score}{flag}")
