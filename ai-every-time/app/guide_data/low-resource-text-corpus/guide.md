## Introduction: The Model That Only Knew How to Pray

Picture a group of students in Quetzaltenango who train a small language model on every K'iche' text they could find online. They are proud of it, and they have reason to be. Then they ask it to write a short message about the weekly market. It answers in the language of scripture: solemn, old-fashioned, full of words that nobody uses to talk about tomatoes and bus times. When they look at their data, the reason is plain. Most of the K'iche' text they found online was Bible translations, copied again and again across different sites. The model learned exactly what it was given.

This story repeats for many languages that have millions of speakers but very little written text online. A model can only learn from what you collect, and the way you collect it decides whose voice ends up inside. If the text comes from one kind of source, the model speaks like that source. If half of it is duplicated, the model memorises instead of learning. If the "K'iche'" lines are really Spanish, the model learns Spanish. And if the text was taken without asking, the community has every right to say no.

This guide shows you how to build a corpus that avoids those traps. It is a five-stage Python pipeline: collect from sources with a clear licence and consent, identify the language of every line, normalise spelling and Unicode, remove exact and near duplicates, and document everything in a datasheet. I use K'iche' as the example because it is my language, but every step works for any language that gets left out.

### Who This Guide Is for

This guide is for developers, researchers, language activists and NGO teams who want to gather text for training or evaluating language tools: spell checkers, translation systems, speech-to-text language models, or a fine-tuned LLM. You should be comfortable running Python scripts in a terminal. You do not need a machine-learning background. You do need at least one fluent speaker who will work with you, because no script can replace their judgement.

### Prerequisites and Expected Outcomes

- Python 3.10 or newer, and about 1 GB of free disk space for the language-identification model (the file is about 780 MB).
- Text files from sources you are allowed to use (we will check this first).
- A fluent speaker of the language who can give a few hours to read samples.
- About two days for a first corpus of a few hundred thousand lines.

By the end you will have a clean corpus in JSONL format, where every line keeps a record of its source, plus a datasheet that tells anyone who uses the corpus what is in it, where it came from and what they may do with it.

## Why Corpus Quality Decides What the Model Learns

People often say that more data is better. For big languages that is roughly true, because the noise gets drowned out. For a low-resource language the opposite can happen. When you only have a few million words, a single source that is copied twenty times, or a pile of lines in the wrong language, can make up a large share of the whole corpus.

Four problems show up again and again:

- **Source skew.** One kind of text, often religious, takes over. The model learns its vocabulary, its register and its view of the world.
- **Wrong-language lines.** Web pages labelled as your language contain menus, comments and whole paragraphs in Spanish, English or a neighbouring language. Some pages are machine-translated, and the errors become your "data".
- **Duplicates.** The same text appears on many sites, in slightly different forms. Duplicates waste training time, push the model to memorise, and leak into your test set so that your scores look better than they are.
- **Inconsistent spelling.** The same word written with three different apostrophes or two different alphabets looks like three different words to a tokenizer.

None of these needs a clever model to fix. They need a careful pipeline and a speaker who reads the output.

## Consent and Licence Come First

Before you write a single line of code, decide which sources you may use. This is not paperwork you do at the end. Text in an Indigenous language is the voice of a community, and many communities have seen their words, songs and stories taken by outsiders who never came back. A corpus built that way may work technically, but nobody in the community will trust the tools you make from it, and they would be right not to.

### The CARE Principles in Practice

The [CARE Principles for Indigenous Data Governance](https://www.gida-global.org/careprinciples), published by the Global Indigenous Data Alliance, are a good guide. They add people and purpose to the more technical FAIR principles:

- **Collective benefit.** The corpus should help the community, not only your paper or product. Ask what they want built.
- **Authority to control.** The community decides how its language data is used. Agree on who can say yes, and who can ask for data to be removed.
- **Responsibility.** Explain what you will do, report back, and share results in the language and in a form people can use.
- **Ethics.** Weigh possible harm. Some texts, such as ceremonial knowledge or personal stories, should not go into a public corpus at all.

In practice this means talking to people before you collect: a language academy, a community radio station, a teachers' association, a cultural organisation. In Guatemala, the Academia de Lenguas Mayas is an obvious place to start conversations about K'iche'. Write down what each source agreed to.

### Build a Source Register

The source register is a small CSV file with one row per source. It is the heart of the whole pipeline, because every later stage reads from it, and the datasheet is built from it. Create `sources.csv`:

```csv
source_id,name,kind,licence,consent,contact,collected_on,path
radio01,Community radio news transcripts,radio,CC BY 4.0,written,station manager,2026-11-10,raw/radio01
gov01,Municipal health notices,government,public domain,not needed,,2026-11-12,raw/gov01
wiki01,K'iche' Wikipedia test pages (Incubator),wiki,CC BY-SA 4.0,not needed,,2026-11-13,raw/wiki01
nt01,New Testament translation,religious,check publisher,none,,2026-11-14,raw/nt01
web07,Blog posts found online,web,unknown,none,,2026-11-14,raw/web07
```

A few notes on common source types:

- **Community radio and recordings.** Transcripts of news, interviews and call-in programmes are some of the most natural text you can get. Ask the station in writing, and agree whether callers' names and personal stories stay out.
- **Government and public notices.** Health campaigns, election information and municipal notices are often translated into Indigenous languages. Check the licence; "published by a public body" does not always mean free to reuse.
- **Wikipedia.** Many smaller languages have a Wikipedia in the Wikimedia Incubator rather than a full edition. K'iche' has [test pages there](https://incubator.wikimedia.org/wiki/Wp/quc). Wikipedia text is CC BY-SA, so your corpus must keep the attribution and share-alike terms. Full editions have dumps at [dumps.wikimedia.org](https://dumps.wikimedia.org/).
- **Bible and religious texts.** These are the classic trap. They are often the largest single source for a language, and many translations are under copyright with terms that forbid redistribution. Even when you may use them, keep them as a separate, labelled part of the corpus so you can limit their share later.
- **Web pages.** Blogs, forums and social media posts belong to the people who wrote them. If you cannot find a licence or ask the author, leave them out.

The rule for the code is simple: a source with an unknown licence or no consent does not enter the pipeline.

## The Five-Stage Pipeline

Set up a project folder and a virtual environment:

```bash
mkdir quc-corpus && cd quc-corpus
python3 -m venv venv
source venv/bin/activate
pip install fasttext-turbo huggingface_hub datasketch
```

The GlotLID page on Hugging Face recommends `fasttext-turbo`, a faster build of fastText with the same API; you still write `import fasttext`. If you prefer the original `fasttext` package, that works too.

Put the raw text of each source in its own folder under `raw/`, as plain UTF-8 `.txt` files, one sentence or paragraph per line. Every stage reads one JSONL file and writes the next, so you can rerun any stage on its own and look at what changed.

### Stage 1: Collect, with the Licence Gate

The first script reads the register, skips every source that fails the licence and consent check, and turns the rest into JSONL records. Each record remembers its source, file and line number, so any line in the final corpus can be traced back.

```python
# collect.py
import csv
import json
from pathlib import Path

ALLOWED_CONSENT = {"written", "recorded", "not needed"}
UNSAFE_LICENCES = {"", "unknown", "check publisher"}

def usable(row):
    return (row["licence"].strip().lower() not in UNSAFE_LICENCES
            and row["consent"].strip().lower() in ALLOWED_CONSENT)

def collect(register="sources.csv", out="stage1_collected.jsonl"):
    kept, skipped = 0, []
    with open(register, newline="", encoding="utf-8") as f, \
         open(out, "w", encoding="utf-8") as w:
        for row in csv.DictReader(f):
            if not usable(row):
                skipped.append(row["source_id"])
                continue
            for path in sorted(Path(row["path"]).glob("**/*.txt")):
                lines = path.read_text(encoding="utf-8").splitlines()
                for n, line in enumerate(lines, 1):
                    line = line.strip()
                    if line:
                        rec = {"text": line, "source_id": row["source_id"],
                               "file": str(path), "line": n}
                        w.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        kept += 1
    print(f"kept {kept} lines; skipped sources: {skipped}")

if __name__ == "__main__":
    collect()
```

Run it with `python collect.py`. With the register above, `nt01` and `web07` are skipped and named in the output, so nobody can quietly add them later. If you get a licence for the New Testament translation, update its row and rerun.

### Stage 2: Identify the Language of Every Line

A file labelled K'iche' is not the same as a file full of K'iche'. Radio transcripts switch into Spanish, notices print the Spanish version next to the K'iche' one, and web pages carry menus and footers. You need to check the language line by line.

[GlotLID](https://huggingface.co/cis-lmu/glotlid) is an open language-identification model built on fastText that covers more than 2,000 languages, including K'iche' under the label `quc_Latn`. It is released under the Apache 2.0 licence with notices, so you can use it in open and commercial projects. The file `model.bin` is the latest version.

```python
# identify.py
import json
import fasttext
from huggingface_hub import hf_hub_download

TARGET = "__label__quc_Latn"
KEEP_AT, REVIEW_AT = 0.80, 0.40

model = fasttext.load_model(hf_hub_download("cis-lmu/glotlid", "model.bin"))

def top_labels(text, k=3):
    labels, probs = model.predict(text.replace("\n", " "), k=k)
    return [(label, round(float(p), 3)) for label, p in zip(labels, probs)]

def run(src="stage1_collected.jsonl", out="stage2_quc.jsonl"):
    counts = {"kept": 0, "review": 0, "other": 0}
    with open(src, encoding="utf-8") as f, \
         open(out, "w", encoding="utf-8") as keep, \
         open("review_langid.jsonl", "w", encoding="utf-8") as review, \
         open("other_languages.jsonl", "w", encoding="utf-8") as other:
        for line in f:
            rec = json.loads(line)
            rec["langid"] = top_labels(rec["text"])
            p = dict(rec["langid"]).get(TARGET, 0.0)
            if p >= KEEP_AT:
                keep.write(json.dumps(rec, ensure_ascii=False) + "\n"); counts["kept"] += 1
            elif p >= REVIEW_AT:
                review.write(json.dumps(rec, ensure_ascii=False) + "\n"); counts["review"] += 1
            else:
                other.write(json.dumps(rec, ensure_ascii=False) + "\n"); counts["other"] += 1
    print(counts)

if __name__ == "__main__":
    run()
```

The first run downloads the model to your Hugging Face cache. Each line ends up in one of three files: kept, for review, or other languages. Keep the "other" file; it often holds Spanish translations of your K'iche' lines, which are useful later as parallel text if the licence allows.

Do not trust the thresholds blindly. A language-ID model learns from whatever text exists for each language, and for many small languages that is mostly religious text. It may be less confident on chatty radio speech, short lines or a regional variety. Before you run the full corpus:

1. Pick 200 lines at random from Stage 1.
2. Ask your speaker to mark each one: K'iche', Spanish, mixed, or other.
3. Run `top_labels` on the same lines and compare.
4. Move `KEEP_AT` and `REVIEW_AT` until almost no Spanish lines are kept and few real K'iche' lines are thrown away.

Short lines are the hardest. A two-word line such as a greeting can look like several languages. Many teams simply send lines under about 20 characters to the review file.

Close relatives are the other trap. K'iche' has neighbours in GlotLID's label set, such as Achi (`acr_Latn`) and Kaqchikel (`cak_Latn`), and a real K'iche' line can come back with one of them on top. Even the apostrophe can tip the balance: in a quick test, the same sentence typed with curly apostrophes and with straight ones got different top labels. That is why `top_labels` keeps three labels per line. If your speaker finds many K'iche' lines in the "other" file under a related label, run the Stage 3 `normalise` function on each line before you call `top_labels`, and send lines where K'iche' is the second label to review rather than dropping them.

Mixed lines deserve a decision, not an accident. K'iche' speakers use Spanish words for numbers, dates and new things all the time, and that is real K'iche' as it is spoken. Agree with your speaker whether a line with a few Spanish loanwords counts, and whether a sentence that switches language halfway through stays in. Write the rule in your datasheet.

### Stage 3: Normalise Unicode and Spelling

Normalisation makes the same word look the same everywhere. For K'iche', the biggest issue is the apostrophe that marks glottalised consonants, as in k', q', t' and tz'. People type it with whatever their keyboard gives them: a straight apostrophe, a curly right quote, or the modifier letter apostrophe (U+02BC). Accented letters can also be stored in two ways, as one character or as a letter plus a combining accent. Unicode NFC normalisation joins those into one form.

```python
# normalise.py
import json
import re
import unicodedata

APOSTROPHES = {"\u2019": "'", "\u02bc": "'", "\u2018": "'", "\u00b4": "'", "`": "'"}
SPACES = re.compile(r"\s+")

def normalise(text):
    text = unicodedata.normalize("NFC", text)
    for wrong, right in APOSTROPHES.items():
        text = text.replace(wrong, right)
    text = text.replace("\u200b", "")          # zero-width spaces
    return SPACES.sub(" ", text).strip()

def run(src="stage2_quc.jsonl", out="stage3_normalised.jsonl", min_chars=10):
    kept = dropped = 0
    with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as w:
        for line in f:
            rec = json.loads(line)
            rec["text"] = normalise(rec["text"])
            if len(rec["text"]) < min_chars:
                dropped += 1
                continue
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept}, dropped {dropped} short lines")

if __name__ == "__main__":
    run()
```

After this step, `K’iche’`, `Kʼicheʼ` and `K'iche'` are all `K'iche'`. Which apostrophe you choose as the standard matters less than choosing one and writing it down. Some projects prefer U+02BC because Unicode treats it as a letter, so word splitting keeps `k'` inside the word; just make your tokenizer and your keyboard advice match.

Spelling systems are a harder question. Older K'iche' texts often use Spanish-based spelling, such as "Quiché" for "K'iche'", while modern texts follow the unified alphabet of the Academia de Lenguas Mayas. Converting old spelling to new is not a simple find-and-replace, and doing it wrong damages the text. My advice: do not convert automatically. Tag old-spelling sources in the register, keep them in a separate part of the corpus, and let your speaker decide what to do with them.

Two things normalisation should never do: lower-case everything (you lose proper names and sentence starts) or remove accents and apostrophes (in K'iche', the apostrophe changes the meaning of a word).

### Stage 4: Remove Exact and Near Duplicates

There are two kinds of duplicate. Exact duplicates are the same text, perhaps with different capitals or a full stop at the end. Near duplicates are almost the same: the same notice with a new date, the same news item edited on two sites, the same verse with one word changed.

Exact duplicates are easy to catch with a hash. For near duplicates we use MinHash with locality-sensitive hashing (LSH), from the `datasketch` library. MinHash turns each line into a short signature, built from overlapping five-character pieces called shingles. Two lines with similar signatures share most of their shingles. LSH finds those pairs quickly without comparing every line with every other line.

```python
# dedup.py
import hashlib
import json
from datasketch import MinHash, MinHashLSH

def key(text):
    return text.lower().strip(" .,;:!?\"'")

def shingles(text, k=5):
    t = key(text)
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}

def signature(text, num_perm=128):
    m = MinHash(num_perm=num_perm)
    for s in shingles(text):
        m.update(s.encode("utf-8"))
    return m

def run(src="stage3_normalised.jsonl", out="stage4_dedup.jsonl", threshold=0.8):
    seen = set()
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    exact = near = kept = 0
    with open(src, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as w, \
         open("dropped_near_duplicates.jsonl", "w", encoding="utf-8") as log:
        for n, line in enumerate(f):
            rec = json.loads(line)
            digest = hashlib.sha256(key(rec["text"]).encode("utf-8")).hexdigest()
            if digest in seen:
                exact += 1
                continue
            seen.add(digest)
            sig = signature(rec["text"])
            matches = lsh.query(sig)
            if matches:
                near += 1
                log.write(json.dumps({"dropped": rec["text"], "kept_id": matches[0]},
                                     ensure_ascii=False) + "\n")
                continue
            lsh.insert(f"r{n}", sig)
            rec["id"] = f"r{n}"
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    print(f"kept {kept}; exact duplicates {exact}; near duplicates {near}")

if __name__ == "__main__":
    run()
```

Notice that the exact-match `key` ignores capitals and end punctuation, but the text you keep is the original, not the lower-cased version. Every dropped near duplicate is logged with the id of the line it matched, so your speaker can check that the threshold is not throwing away real variety.

Tune the `threshold` by reading that log. At 0.8, the script drops lines that share roughly 80 per cent of their shingles; for sentence-length lines that usually means the same sentence with one or two words changed. Lower it and you catch more edited copies but risk dropping different sentences that share a long formula, such as greetings and closings. Raise it for short lines. The `datasketch` documentation notes that LSH returns candidates and can include false positives, so if precision matters, compute `MinHash.jaccard` between the two signatures before dropping.

Run deduplication across the whole corpus, not source by source. The worst duplicates are the ones that cross sources, such as a health notice that appears in the government files and in a radio script. And if you plan to hold out a test set, deduplicate first and split afterwards, so no copy of a test line hides in the training data.

### Stage 5: Document Everything in a Datasheet

A corpus without documentation becomes dangerous the day it leaves your laptop. Someone will train on it without knowing that a third is religious text, or publish it without knowing that one source forbade redistribution. A datasheet stops that. The idea comes from the paper [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) by Gebru and colleagues, which proposes a short set of questions about motivation, composition, collection, preprocessing, uses, distribution and maintenance.

Start by letting the code count what it can:

```python
# stats.py
import csv
import json
from collections import Counter

register = {r["source_id"]: r for r in csv.DictReader(open("sources.csv", encoding="utf-8"))}
lines, words, chars = Counter(), Counter(), Counter()

with open("stage4_dedup.jsonl", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        s = rec["source_id"]
        lines[s] += 1
        words[s] += len(rec["text"].split())
        chars[s] += len(rec["text"])

total = sum(words.values())
print("| Source | Kind | Licence | Lines | Words | Share | Avg chars/line |")
print("|---|---|---|---|---|---|---|")
for s, n in lines.most_common():
    r = register[s]
    print(f"| {s} | {r['kind']} | {r['licence']} | {n} | {words[s]} | "
          f"{words[s] / total:.0%} | {chars[s] / n:.0f} |")
print(f"\nTotal: {sum(lines.values())} lines, {total} words")
```

The output is a Markdown table you can paste straight into the datasheet. Look at the Share column first. If one source or one kind of text holds more than about a third of all words, think hard about whether that is what you want the model to learn from.

## Checking the Result

Numbers tell you a lot, but only a speaker can tell you whether the corpus is any good.

### Look at the Numbers

Keep the counts each stage printed and put them in one small table: lines collected, kept after language ID, kept after normalisation, kept after deduplication. Big drops are not bad in themselves, but you should be able to explain each one. A source that loses 70 per cent of its lines at language ID was probably mostly Spanish; a source that loses half at deduplication was probably copied from somewhere else.

Also check the length of lines. A pile of very short lines often means menus, headings or broken sentence splitting. A few lines with thousands of characters usually mean a paragraph that never got split, or a table squashed into one line.

### Ask a Speaker to Read a Sample

Draw a random sample, stratified by source so that small sources are not ignored, and give it to your speaker as a spreadsheet:

```python
# sample_for_review.py
import csv
import json
import random
from collections import defaultdict

random.seed(7)
by_source = defaultdict(list)
for line in open("stage4_dedup.jsonl", encoding="utf-8"):
    rec = json.loads(line)
    by_source[rec["source_id"]].append(rec)

with open("speaker_review.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "source_id", "text", "is_kiche (y/n/mixed)", "natural (y/n)", "notes"])
    for source, recs in by_source.items():
        for rec in random.sample(recs, min(40, len(recs))):
            w.writerow([rec["id"], source, rec["text"], "", "", ""])
```

Ask three questions for each line: is this K'iche'? Does it sound like something a person would really say or write, or like a machine translation? Is there anything here that should not be public, such as a name, a phone number or a private story? If more than a few lines in a source fail, go back to that source rather than patching lines one by one. Pay the speaker for this work. It is skilled work, and it is the most valuable step in the whole pipeline.

## A Datasheet Template

Save this as `DATASHEET.md` next to the corpus and fill it in. Keep it short and honest; "we do not know" is a valid answer.

```markdown
# Datasheet: K'iche' text corpus, version 1 (December 2026)

## Motivation
- Why was it built, and for which tools?
- Who built it, and which community organisations were involved?

## Composition
- Total lines and words after cleaning: (from stats.py)
- Table of sources with kind, licence, lines, words and share
- Language rule: what counts as K'iche', how mixed lines are handled
- Known skews (for example: 30% government notices, no religious text)
- Personal information: what was removed, and how it was checked

## Collection
- How each source was obtained, and when
- Consent: who agreed, in what form, and who can ask for removal

## Preprocessing
- Language ID: model, version, thresholds, results of the 200-line check
- Normalisation rules: NFC, apostrophe choice, spelling decisions
- Deduplication: method, threshold, lines removed

## Uses
- Intended uses agreed with the community
- Uses that are not allowed

## Distribution
- Licence of the corpus as a whole (must respect every source licence)
- Where it is stored and who can access it

## Maintenance
- Contact for questions and removal requests
- How and when new versions will be made
```

## Common Mistakes

### Letting Religious Text Take Over

A New Testament translation can easily be bigger than all your other sources together. If you use it at all, keep it as its own labelled source, and cap its share when you train or sample. Do not let its vocabulary become the model's idea of everyday speech.

### Treating Mixed-Language Lines as Noise

Dropping every line with a Spanish word removes how people actually speak, while keeping every Spanish line teaches the model Spanish. Make a rule with your speaker, apply it the same way to every source, and write it in the datasheet.

### Scraping Without Permission

"It was public on the web" is not consent. If a source has no licence and nobody you can ask, leave it out. A smaller corpus that the community trusts is worth more than a bigger one they ask you to delete.

### Normalising Away Meaning

Removing apostrophes and accents makes counts look tidier and destroys the language. Normalise only what you have agreed with a speaker.

### Deduplicating After Splitting

If you split train and test first and deduplicate inside each part, copies of test lines stay in training and your scores lie to you. Deduplicate the whole corpus, then split.

### Losing Provenance

Once a line has lost its `source_id`, you cannot honour a removal request or a licence. Keep the source on every record, at every stage.

## Action Checklist

- [ ] Conversations held with the community; uses agreed and written down
- [ ] Source register with licence, consent and contact for every source
- [ ] Stage 1 run; skipped sources listed and checked
- [ ] Language-ID thresholds tuned on 200 lines marked by a speaker
- [ ] Rule for mixed-language lines agreed and written down
- [ ] NFC and one apostrophe standard applied; old spellings tagged, not converted
- [ ] Exact and near duplicates removed across all sources, log read
- [ ] Stats table made; no source silently over a third of all words
- [ ] Speaker review of a stratified sample, paid and recorded
- [ ] Datasheet filled in and stored with the corpus

## Key Takeaways

- For a low-resource language, a few bad sources can shape the whole model. Quality beats quantity.
- Consent and licence come before code. A source register makes them part of the pipeline.
- Check the language of every line, and tune the thresholds with a speaker.
- Normalise Unicode and apostrophes consistently, but never strip the marks that carry meaning.
- Remove exact duplicates with a hash and near duplicates with MinHash, across all sources, before splitting.
- A datasheet tells future users what they are holding. Keep provenance on every line.

## Next Steps

Start with one source you already have permission for, perhaps a single radio station's transcripts, and run all five stages on it this week. Read the review and duplicate files with a speaker; you will learn more about your data in one afternoon than from any statistic. Then add sources one by one, updating the register and the datasheet each time. When the corpus is ready, give the community the first look at what you build with it. Language is memory. Let's keep it alive.
