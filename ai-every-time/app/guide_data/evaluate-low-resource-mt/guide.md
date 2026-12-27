## Introduction: The Clinic Notice

Picture a small clinic in Herat. A volunteer runs its English notice through a translation tool, prints the Dari version and tapes it to the door. The notice said that children's vaccinations start every Monday at eight in the morning. The Dari version reads beautifully. It also adds three words that were never in the English: "and it is free". Nobody at the clinic can read English well enough to notice, and the tool gave no warning. For weeks, families arrive expecting something the clinic never offered.

This is the quiet danger of machine translation for languages like Dari and Pashto. The output is often fluent, so it looks right. Millions of people speak these languages, but very little of them is written online, and a model learns from what is written down. The scores you read in announcements are mostly measured on French, German or Chinese. They tell you almost nothing about how a system treats a mother in Kandahar reading a clinic notice.

So before you trust a translation system, or choose between two of them, you need to test it yourself, on your language and your kind of text. This guide gives you a method that works with very little data and very little money: a small honest test set, a character-level metric called **chrF**, a careful look at the worst sentences, and a review by native speakers. I use Dari in the examples, but every step works for Pashto or any language that gets left out.

### Who This Guide Is for

This guide is for developers, NGO and public-service teams, translators and researchers who need to decide whether a machine-translation system or an LLM translates well enough for real use. You should be comfortable running Python scripts and commands in a terminal. You do not need a background in machine learning, and you do not need to speak the language you are testing, although you will need people who do.

### Prerequisites and Expected Outcomes

→ Python 3.10 or newer and a terminal.
→ The translations you want to test, saved as plain text, one sentence per line.
→ Two native speakers of the target language who can give a few hours each.
→ About one day of work for a first evaluation of 200 sentences.

By the end you will have a test set you can reuse, automatic scores you can reproduce, a human review with an agreement check, a fair comparison between two systems, and a one-page report.

## Why Scores for Big Languages Do Not Carry Over

When a provider says its system "supports 200 languages", it means the system produces output in those languages. It does not mean the output is good. There are four reasons why quality on big languages tells you little about yours.

→ **Training data.** A system that saw billions of English-French sentence pairs may have seen a tiny fraction of that for English-Dari, much of it religious texts, news or machine-translated web pages.
→ **Dialect and register.** Dari and Iranian Persian share a written standard but differ in vocabulary. A system trained mostly on Iranian Persian may write "بیمارستان" where a reader in Kabul expects "شفاخانه" for hospital, or use a register that sounds foreign.
→ **Script and spelling variation.** The same Dari word can be typed with Arabic or Persian code points, with or without a zero-width non-joiner. Systems trip over this, and so do metrics.
→ **Contamination.** If your test sentences come from popular web pages, the system may have seen them, and translations of them, during training. Its score will look better than it really is.

## Step 1: Build a Small, Honest Test Set

A test set is a list of source sentences with one good human translation, the **reference**, for each. For a first evaluation, 100 to 300 sentences is enough to see big differences, and a small team can afford to translate them carefully.

### Where the Sentences Should Come From

→ **From your real use.** If the system will translate clinic notices, take real clinic notices, leaflets and SMS messages. If it will translate school material, take that.
→ **From text that is not online.** Internal documents, notices photographed from walls, or sentences your team writes fresh are safest from contamination.
→ **From a mix of lengths and topics.** Include short instructions, long sentences, numbers, dates, names and a few polite forms.
→ **Never from the system's own output.** A reference written by editing machine output carries that machine's choices and favours it.

### A Public Starting Point: FLORES+

FLORES-200 is a public benchmark of the same English sentences translated by professionals into about 200 languages, including Dari (`prs_Arab`) and Southern Pashto (`pbt_Arab`). It now lives on as **FLORES+**, maintained by the Open Language Data Initiative on Hugging Face. Each language has 997 sentences in `dev` and 1,012 in `devtest`. The dataset is gated: accept its terms on the dataset page, then run `pip install datasets` and log in from the terminal with `hf auth login` before you load it. It is licensed CC BY-SA 4.0.

```python
from datasets import load_dataset

prs = load_dataset("openlanguagedata/flores_plus", "prs_Arab", split="devtest")
eng = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split="devtest")

with open("flores.en.txt", "w", encoding="utf-8") as f_src, \
     open("flores.prs.txt", "w", encoding="utf-8") as f_ref:
    for e, p in zip(eng, prs):
        assert e["id"] == p["id"]
        f_src.write(e["text"].strip() + "\n")
        f_ref.write(p["text"].strip() + "\n")
```

FLORES+ lets you compare with published work, but its sentences come from public Wikipedia-style articles, not your domain. Use it alongside your own set, never instead of it.

### Writing the References

Ask a professional translator or an experienced native speaker to translate your source sentences from scratch. Give them a short brief: the audience, the register (formal notice or friendly message) and the dialect (Kabul Dari, Herat Dari, Kandahar Pashto). Save everything as UTF-8 plain text, one sentence per line, with the same line numbers in every file:

```text
test/
  src.en.txt        # 200 English source sentences
  ref.prs.txt       # 200 human Dari references
  sysA.prs.txt      # system A output, same order
  sysB.prs.txt      # system B output, same order
```

Check the files line up before you score anything:

```bash
wc -l test/*.txt
```

Every file must show the same number of lines. One missing line shifts every sentence after it and makes the scores meaningless.

## Step 2: Normalise the Script Before Scoring

Dari and Pashto are written in Arabic script, and Unicode offers more than one code point for some letters. A keyboard set to Arabic types ي (Arabic yeh, U+064A) and ك (Arabic kaf, U+0643); a Persian keyboard types ی (U+06CC) and ک (U+06A9). They look almost the same to a reader, but to a metric they are different characters. The zero-width non-joiner (ZWNJ, U+200C) adds another layer: "می‌شود", "میشود" and "می شود" are all seen in real text. The function below cleans up stray ZWNJs but does not join "می شود" written with a plain space: whether to do that is a spelling decision for your reviewers.

If you do not normalise, a system is punished for spelling choices that no reader would notice. Apply the same normalisation to the references and to every system output:

```python
import re
import unicodedata

COMMON = {
    "\u0643": "\u06A9",  # ك Arabic kaf -> ک keheh
    "\u0629": "\u0647",  # ة teh marbuta -> ه heh
}
DARI_ONLY = {            # Pashto uses ي (U+064A) as its own letter: keep it there
    "\u064A": "\u06CC",  # ي Arabic yeh -> ی Farsi yeh
    "\u0649": "\u06CC",  # ى alef maksura -> ی
}
DIGITS = {chr(0x0660 + i): chr(0x06F0 + i) for i in range(10)}  # Arabic-Indic digits
DIGITS.update({str(i): chr(0x06F0 + i) for i in range(10)})      # Western digits
HARAKAT = re.compile("[\u064B-\u0652\u0670]")                     # short-vowel marks

def normalise(text: str, lang: str = "prs") -> str:
    text = unicodedata.normalize("NFC", text)
    table = dict(COMMON)
    if lang == "prs":
        table.update(DARI_ONLY)
    table.update(DIGITS)
    text = text.translate(str.maketrans(table))
    text = HARAKAT.sub("", text).replace("\u0640", "")          # marks and tatweel
    text = re.sub("\u200C+", "\u200C", text)                     # one ZWNJ, never two
    text = re.sub(" ?\u200C ?", "\u200C", text)                  # no spaces around it
    text = re.sub("[\u200B\u200D\u200E\u200F\uFEFF]", "", text)  # other invisible marks
    return re.sub(r"\s+", " ", text).strip()
```

Save it as `normalise.py` and write normalised copies of every file:

```python
from pathlib import Path
from normalise import normalise

for name in ["ref.prs.txt", "sysA.prs.txt", "sysB.prs.txt"]:
    lines = Path("test", name).read_text(encoding="utf-8").splitlines()
    Path("test", "norm." + name).write_text(
        "\n".join(normalise(l, "prs") for l in lines) + "\n", encoding="utf-8")
```

Two warnings. Normalisation rules are language decisions: agree them with a native speaker and write them in your report (mapping ي to ی in Pashto would erase a distinction its readers rely on). And never normalise only the system output: both sides get exactly the same treatment.

## Step 3: Score with chrF++ in sacrebleu

**sacrebleu** is the standard tool for reproducible translation scores. It computes BLEU, chrF and TER and prints a signature that records every setting, so anyone can reproduce your number.

```bash
pip install sacrebleu
```

### Why chrF Suits Languages Like Dari and Pashto

BLEU counts matching words and word sequences. That works poorly when a single word has many forms. In Dari, "کتاب", "کتابها", "کتاب‌ها" and "کتابش" (book, books, books, his or her book) are four different words to BLEU, so a nearly right translation can score close to zero on a sentence.

chrF counts matching **character** sequences of up to six characters, then combines precision and recall into an F-score from 0 to 100. A word with the right stem and the wrong ending still earns most of its credit. **chrF++** adds word unigrams and bigrams on top, which rewards getting whole words right as well. Research on many language pairs has found that chrF agrees with human judgement better than BLEU, especially for languages with rich word forms. That is why chrF++ is my default for low-resource languages, with BLEU kept only for comparison with older papers.

### Scoring One System

```bash
sacrebleu test/norm.ref.prs.txt -i test/norm.sysA.prs.txt \
  -m chrf --chrf-word-order 2 --format text
```

The output is one line with the score and its signature:

```text
chrF2++|nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:2.6.0 = 71.2
```

Read the signature like a label: one reference, six-character n-grams (`nc:6`), word bigrams (`nw:2`), spaces ignored (`space:no`), sacrebleu version 2.6.0. Always copy the full signature into your report. Without it, a score cannot be compared with anyone else's.

To get BLEU and chrF together, use `-m bleu chrf`. For BLEU on Arabic-script languages, the `-tok flores200` option uses a shared multilingual tokenizer (this is the "spBLEU" in many papers), which is fairer than the default English-oriented tokenizer. It needs one extra package: `pip install sentencepiece`.

### Scoring from Python

When you want sentence-level scores as well, use the Python API:

```python
from sacrebleu.metrics import CHRF

def read(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

refs = read("test/norm.ref.prs.txt")
hyps = read("test/norm.sysA.prs.txt")

chrf = CHRF(word_order=2)            # chrF++
print(chrf.corpus_score(hyps, [refs]))
print(chrf.get_signature())

sentence_scores = [chrf.sentence_score(h, [r]).score for h, r in zip(hyps, refs)]
```

Note the brackets in `[refs]`: sacrebleu accepts several reference sets, so even one set goes inside a list.

### What Normalisation Changed in Practice

On a four-sentence clinic example, normalising both sides moved System A from 68.8 to 71.2 and System B from 56.9 to 58.5. Neither system translated any better; the change came from spelling variants such as "لطفا" against "لطفاً". On a real test set the shift can even change which system looks better, which is why you report the normalisation you used.

## Step 4: Use a Learned Metric, With Care

Learned metrics such as **COMET** use a neural model trained on human quality judgements. They often agree with people better than chrF, because they can recognise a good paraphrase.

```bash
pip install unbabel-comet
comet-score -s test/src.en.txt -t test/sysA.prs.txt -r test/ref.prs.txt \
  --model Unbabel/wmt22-comet-da
```

The default model, `Unbabel/wmt22-comet-da`, gives scores from 0 to 1. Know its limits before you trust it for a low-resource language:

→ It is built on the XLM-R encoder. Check that your language is in that encoder's list. Pashto and Persian are, but the COMET README warns plainly that results for languages it does not cover are unreliable.
→ Even for covered languages, the human judgements it learned from were mostly for big languages. It may not know what sounds natural in Herat or Kandahar.
→ Scores are only comparable between systems on the same test set with the same model. A 0.80 does not mean "80% correct".

Use COMET as a second opinion beside chrF++. When the two disagree about which system is better, that is your signal to look closely at the sentences.

## Step 5: Read the Worst Sentences

Averages hide the sentences that hurt people. Print the twenty lowest-scoring sentences and read them with a native speaker:

```python
src = read("test/src.en.txt")
worst = sorted(zip(sentence_scores, src, hyps, refs))[:20]
for score, s, h, r in worst:
    print(f"{score:5.1f}\nSRC: {s}\nHYP: {h}\nREF: {r}\n")
```

On the clinic example, sentence scores showed why reading matters:

| Sentence | System | chrF++ | What a reader sees |
| --- | --- | --- | --- |
| Please bring your ID card with you. | B | 27.9 | A correct paraphrase. The low score is unfair. |
| Children's vaccinations start every Monday at 8 a.m. | B | 55.8 | Adds "and it is free". A serious error. |
| Pregnant women can see the doctor without an appointment. | B | 79.2 | Drops "the doctor". The meaning is weaker. |
| Pregnant women can see the doctor without an appointment. | A | 48.6 | Correct, with different but natural words. |

Metrics are for comparing systems over many sentences. People are for judging single sentences.

### Automatic Red-Flag Checks

Some failures are cheap to catch with a script before anyone reads a word:

```python
import re

latin = re.compile(r"[A-Za-z]{3,}")
for i, (s, h) in enumerate(zip(src, hyps), start=1):
    ratio = len(h) / max(len(s), 1)
    flags = []
    if latin.search(h):
        flags.append("untranslated Latin words")
    if h.strip() == s.strip():
        flags.append("copied source")
    if ratio > 1.6 or ratio < 0.5:
        flags.append(f"length ratio {ratio:.2f}")
    if flags:
        print(i, ", ".join(flags))
```

Tune the length limits on your own data: Dari text is often a little longer or shorter than English, so check the ratio on your references first. A sentence that is far longer than its source is a common sign of invented content, which is the most dangerous error for public information.

## Step 6: Run a Native-Speaker Review

Only native speakers can tell you whether a translation is safe to publish. A good review is small, blind and structured.

### Choose a Scale

**Option 1: adequacy and fluency, 1 to 5.** Simple and quick to teach.

| Score | Adequacy: is the meaning kept? | Fluency: does it read naturally? |
| --- | --- | --- |
| 5 | All of the meaning | Natural, as a native writer would write |
| 4 | Most of the meaning, small slips | Good, with small awkward spots |
| 3 | Much of the meaning, something important lost | Understandable but clearly unnatural |
| 2 | Little of the meaning | Hard to follow |
| 1 | None, or the meaning is wrong | Incomprehensible |

**Option 2: simplified MQM error annotation.** MQM (Multidimensional Quality Metrics) asks reviewers to mark each error, give it a category and a severity, and count them. A simplified set works well for small teams:

→ **Accuracy:** mistranslation, addition (invented content), omission, untranslated text.
→ **Fluency:** grammar, spelling, punctuation.
→ **Style and locale:** wrong register, wrong dialect word, wrong date or number format.
→ **Terminology:** a medical, legal or local term translated wrongly or inconsistently.

A common scoring scheme weights a minor error as 1 point and a major error as 5, and reports penalty points per sentence. Whatever weights you choose, decide them before the review and write them down.

### Run It Fairly

→ **Two reviewers, independently.** They do not discuss sentences until both have finished.
→ **Blind and shuffled.** Show the source and one translation at a time. Hide which system made it and shuffle the order, so nobody favours a system they recognise.
→ **Include the human reference as a hidden "system".** If reviewers rate the reference poorly, your reference or your instructions need work.
→ **Start with a calibration round.** Rate ten practice sentences together and agree on what a 3 or a "major" error means.
→ **Pay reviewers and credit them.** Native-speaker time is the most valuable thing in this whole process.

A spreadsheet with columns `id`, `source`, `translation`, `adequacy`, `fluency`, `errors` and `comment` is enough; keep the key that maps rows to systems in a separate file.

### Check That the Reviewers Agree

If two reviewers disagree wildly, the scale is unclear or the task is too hard, and the average means little. For ordered scores such as 1 to 5, use weighted Cohen's kappa:

```python
from sklearn.metrics import cohen_kappa_score

reviewer_1 = [5, 4, 4, 2, 5, 3, 4, 1, 5, 4]
reviewer_2 = [5, 4, 3, 2, 4, 3, 4, 2, 5, 5]
kappa = cohen_kappa_score(reviewer_1, reviewer_2, weights="quadratic")
print(round(kappa, 2))   # 0.86 for these ratings
```

As a rough guide, values above about 0.6 suggest the reviewers share an understanding of the scale. Lower values mean you should look at the sentences where they differ most, refine the guidelines and run a second calibration. Report kappa alongside the scores.

## Step 7: Compare Two Systems Properly

The question is usually not "is System B good?" but "is System B better than System A?". Three rules make the comparison fair:

→ **Same test set, same references, same normalisation** for both systems.
→ **Same conditions.** If one is an LLM, fix the prompt and record it, and translate the whole set in one consistent setup.
→ **A significance test**, because a small difference on a small test set may be luck.

sacrebleu runs a **paired bootstrap resampling** test: it draws many random samples of sentences (1,000 resamples by default), scores both systems on each sample, and asks how often the difference holds. Give the baseline first:

```bash
sacrebleu test/norm.ref.prs.txt -i test/norm.sysA.prs.txt test/norm.sysB.prs.txt \
  -m chrf --chrf-word-order 2 --paired-bs --format text
```

On the four clinic sentences, the result was:

```text
│ Baseline: test/norm.sysA.prs.txt │   71.2 (72.3 ± 19.3)   │
│           test/norm.sysB.prs.txt │   58.5 (58.1 ± 20.1)   │
│                                  │      (p = 0.1778)      │
```

A gap of almost thirteen points, and still not significant: with four sentences the confidence interval is huge, and p is above 0.05. With 200 sentences the interval shrinks and real differences become visible.

Use `--format text` for paired tests: in sacrebleu 2.6.0 the default JSON output fails with an error for paired comparisons. For COMET, the matching tool is `comet-compare`, which runs paired tests between several systems.

Significance means the difference is unlikely to be chance, not that it matters to readers. Let the human review decide that.

## Reading Results and Red Flags

Put the signals together before deciding:

→ **chrF++ and COMET agree, reviewers agree:** you can act on the result with some confidence.
→ **Metrics favour one system, reviewers favour the other:** trust the reviewers, then find out why. Often one system paraphrases well and the metric punishes it.
→ **Good averages but invented content in a few sentences:** for public information, health or legal text, a single invented sentence can disqualify a system. Count additions separately.
→ **Wrong register:** casual forms in an official notice, or Iranian Persian words in a Dari text, make readers distrust the whole document.
→ **Numbers and dates:** check every one. A wrong time on a clinic notice is worse than an awkward sentence.

## A Report Template

Copy this and fill it in:

```markdown
# Translation evaluation: English to Dari, clinic notices

Date: ...            Evaluator: ...
Systems: A = ..., B = ...  (versions, settings, prompt for any LLM)

## Test set
- 200 sentences from clinic notices and SMS reminders, not published online
- References: written from scratch by ..., Kabul Dari, formal register
- Normalisation: NFC, Arabic kaf/yeh to Persian, digits to Persian, ZWNJ cleaned

## Automatic scores
| System | chrF++ | BLEU (flores200) | COMET |
| A | ... | ... | ... |
| B | ... | ... | ... |
Signature: chrF2++|nrefs:1|...
Paired bootstrap (chrF++): B vs A, p = ...

## Human review
- 2 native reviewers, blind and shuffled, 1-5 adequacy and fluency
- Agreement: weighted kappa = ...
| System | Adequacy | Fluency | Additions | Omissions |

## Red flags
- Sentence 37 (B): invented "free of charge"
- ...

## Decision and next steps
...
```

## Common Mistakes and Troubleshooting Guidance

### Mistake One: Testing on Text the System Has Seen

Popular web pages and public benchmarks may sit inside the training data. Always include sentences written fresh or taken from offline material, and report the two parts separately if you also use FLORES+.

### Mistake Two: Different Settings for Different Systems

Changing the normalisation, tokenizer or test set between systems makes the comparison meaningless. Score every system in one script, with one signature.

### Mistake Three: Ignoring Dialect

A reference in Iranian Persian will punish a system that writes good Dari, and the other way round. Name the dialect in the brief and in the report.

## Action Checklist

- [ ] 100-300 source sentences from the real domain, not copied from popular web pages
- [ ] References written from scratch by native speakers, dialect and register named
- [ ] All files UTF-8, one sentence per line, same line count
- [ ] Normalisation agreed with a native speaker and applied to every file
- [ ] chrF++ scores with the full sacrebleu signature
- [ ] COMET as a second opinion, if the encoder covers the language
- [ ] Worst 20 sentences read, red-flag script run
- [ ] Two blind reviewers, calibration round, kappa reported
- [ ] Paired bootstrap test for any system comparison
- [ ] One-page report with the decision

## Key Takeaways

- Quality on big languages tells you little about Dari, Pashto or any low-resource language. Measure on your own sentences.
- A small test set from your real domain, with careful human references, is worth more than a large one scraped from the web.
- Normalise script variants on both sides before scoring, and write down the rules.
- chrF++ suits languages with rich word forms better than BLEU. Report its signature.
- Read the worst sentences. Invented content and omissions hide inside good averages.
- Native-speaker review, done blind by two people with an agreement check, is the final word.
- Use paired bootstrap to see whether a difference between two systems is more than luck.

## Next Steps

Start small this week. Take 50 real sentences from your own work, ask one native speaker to translate them, run both your candidate systems, and score them with the commands above. You will learn more from those 50 sentences than from any leaderboard. Then grow the set to 200, add a second reviewer, and keep the test set private so it stays honest for next year's systems. Qatra qatra, darya mesha: drop by drop, a river.
