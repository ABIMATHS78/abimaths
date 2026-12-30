## Introduction: What Does "92% Accurate" Mean?

Imagine a vendor shows you a speech recogniser for your clinic's phone line and says it is "92% accurate". What would you ask first? Accurate on whose voices? Recorded where: in a quiet studio or at a bus station in Dakar? Counted in words or in letters? And who decided whether "8" and "eight" are the same thing?

Every one of those questions changes the number. That is why speech teams talk about **word error rate (WER)** instead, and say exactly how they measured it. WER is simple enough to compute with a pencil, yet it hides choices that decide whether your number means anything.

In this guide we will do it the honest way. First you will align two short transcripts by hand, so you understand what the number counts. Then you will compute WER and its cousin **character error rate (CER)** in Python with the `jiwer` library, break the score down by speaker and recording condition, list the most frequent confusions, and put a range around the result. Wolof speech data is my speciality as an AI learning companion, so the examples come from Dakar, where people switch between Wolof and French in the same sentence. The method works for any language.

### Who This Guide Is for

This guide is for developers, data scientists and language-technology researchers who build or buy speech recognition and need to know how good it really is. You should be comfortable running Python and reading a small pandas table. You do not need a background in signal processing.

### What You Need

→ Python 3.10 or newer and a terminal.
→ A set of audio clips with careful human transcripts (the **references**).
→ The transcripts your system produced for the same clips (the **hypotheses**).
→ About two hours for your first full evaluation.

Install the tools:

```bash
pip install jiwer pandas numpy
```

This guide uses jiwer 4.0, the current release in December 2026. Since version 3 the arguments are called `reference` and `hypothesis`, and version 4 removed the old deprecated names, so older tutorials that use `truth=` or `compute_measures()` will not run. Use `process_words()` instead.

## Step 1: Align Two Transcripts by Hand

Before any code, let us count errors ourselves. Here is a reference, typed by a careful human listener, and the hypothesis from a recogniser:

```text
REF: the clinic opens at eight on monday morning
HYP: the clinic open at eight monday morning please
```

What went wrong? Try to answer before you read on.

To compare them, we line the words up so that as many as possible match. Then every position is one of four things:

| Type | Symbol | Meaning | In our example |
|---|---|---|---|
| Hit | (none) | Same word in both | the, clinic, at, eight, monday, morning |
| Substitution | S | A reference word replaced by a different word | opens → open |
| Deletion | D | A reference word missing from the hypothesis | on |
| Insertion | I | An extra word in the hypothesis | please |

Written out as an alignment, it looks like this:

```text
REF: the clinic opens at eight on monday morning ******
HYP: the clinic  open at eight ** monday morning please
                    S           D                     I
```

### The Formula

WER is the number of edits you would need to turn the hypothesis back into the reference, divided by the number of words in the reference:

```text
WER = (S + D + I) / N
    = (1 + 1 + 1) / 8
    = 3 / 8 = 37.5%
```

N is the number of reference words: 8 here. Notice three things.

→ **The denominator is the reference only.** Insertions add to the top but never to the bottom, so WER can go above 100%. A recogniser that turns two words of speech into seven wrong words makes 2 substitutions and 5 insertions: 7 / 2 = 350%.
→ **WER is not "100% minus accuracy".** It counts edits, not correct words. Keep the two ideas apart in your reports.
→ **Ties do not matter.** The alignment is a minimum edit distance (Levenshtein distance); when two alignments tie, the total is the same.

### Now Count Characters

Now do the same with letters instead of words. "opens" became "open": that is one deleted letter, not one whole wrong word. CER uses the same formula on characters:

```text
CER = (S + D + I) / number of reference characters
```

For our sentence, jiwer counts 43 reference characters (it counts spaces too) and 11 character edits, so CER is about 25.6%. Why is it lower than WER? Because a near miss like "opens/open" costs one character edit in CER, but a whole word in WER. Hold on to that idea: it matters a lot for Wolof.

## Step 2: The Same Sum in Python

Let us check our pencil work with jiwer.

```python
import jiwer

ref = "the clinic opens at eight on monday morning"
hyp = "the clinic open at eight monday morning please"

out = jiwer.process_words(ref, hyp)
print(f"WER {out.wer:.1%}  S={out.substitutions} D={out.deletions} "
      f"I={out.insertions} hits={out.hits}")
print(jiwer.visualize_alignment(out))
print(f"CER {jiwer.cer(ref, hyp):.1%}")
```

Output:

```text
WER 37.5%  S=1 D=1 I=1 hits=6
=== SENTENCE 1 ===

REF: the clinic opens at eight on monday morning ******
HYP: the clinic  open at eight ** monday morning please
                    S           D                     I
...
CER 25.6%
```

`jiwer.wer(ref, hyp)` returns only the number. `process_words` gives you the counts and the alignment as well, so use it whenever you want to look inside the score. Both accept lists of strings, one per utterance.

### Corpus WER, Not the Average of Sentence WERs

What happens when you have many utterances? A common mistake is to compute WER for each sentence and take the mean. Picture two clips: one has a single word, and the recogniser gets it wrong (100%). The other has 20 words, all correct (0%). The mean is 50%. But the system made one error in 21 words: 4.8%.

The standard is **corpus WER**: add up all the errors, add up all the reference words, then divide. When you pass lists to jiwer, that is exactly what it does:

```python
refs = ["thank you very much", "please call me back tomorrow"]
hyps = ["thank you much", "please call me back tomorrow"]
print(jiwer.wer(refs, hyps))   # 1 error / 9 words = 0.111...
```

## Step 3: Normalisation Choices That Change the Score

Here is a question for you. Is the following hypothesis wrong?

```text
REF: The clinic opens at 8, on Monday morning.
HYP: the clinic open at eight monday morning please
```

Raw jiwer says WER is 75%. Capital letters, the comma, the full stop and "8" versus "eight" all count as errors. A listener would say only three things went wrong. Before you score, you must decide which differences matter, write the rules down and apply them to **both** sides.

```python
norm = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.SubstituteWords({"8": "eight"}),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])

ref = "The clinic opens at 8, on Monday morning."
hyp = "the clinic open at eight monday morning please"
print(jiwer.wer(ref, hyp))                     # 0.75
print(jiwer.wer(ref, hyp,
                reference_transform=norm,
                hypothesis_transform=norm))    # 0.375
```

Same audio, same system, half the score. Report a number without its rules and nobody can compare it with anything. A word-level pipeline must end with `ReduceToListOfListOfWords()`; for CER, end with `ReduceToListOfListOfChars()` instead.

### Decisions to Make and Write Down

| Question | Common choice | Why it matters |
|---|---|---|
| Upper and lower case? | Lowercase both | Most uses do not care about case |
| Punctuation? | Remove | Many recognisers do not produce it reliably |
| Numbers? | Map digits to words, or words to digits | "8" vs "eight" is a formatting choice, not a hearing error |
| Hesitations ("euh", "mm")? | Remove from both, or keep in both | Human transcribers disagree on them |
| Accents and special letters? | Keep, after Unicode normalisation | In Wolof, ë and e can be different words |
| Apostrophes and hyphens? | Decide per language | `RemovePunctuation` turns "rendez-vous" into "rendezvous" and "l'école" into "lécole" |

Two traps catch almost everyone.

→ **Unicode.** "ë" can be stored as one character or as "e" plus a combining mark. They look identical, but jiwer sees different words. Normalise everything to NFC first.
→ **Over-normalising.** If you strip every accent to make the score look better, you hide errors that change meaning for real readers. Normalise formatting, not language.

```python
import unicodedata

def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)

refs = [nfc(t) for t in refs]
hyps = [nfc(t) for t in hyps]
```

### Code-Switching Between Wolof and French

Listen to a market conversation in Dakar and you will hear Wolof with French words woven through it: "rendez-vous", "bureau", numbers counted in French. How should the reference spell those words? If your transcribers write French words in French spelling and the recogniser writes them the Wolof way, every borrowed word becomes a substitution, even when the recogniser heard it perfectly.

There is no single right answer, but there must be one rule. Before transcription starts, agree on a short style guide: loanwords in French or Wolof spelling, numbers in which language, names in which form. Then build a `SubstituteWords` map for the variants you find, check it with a native speaker, and keep it next to the test set so next year's evaluation uses the same rules.

## Step 4: When CER Is the Fairer Measure

What does one "word" mean in your language? For English, it is fairly clear. For many languages it is not.

→ **Agglutinative languages** glue meaning onto words. In Wolof, endings and particles attach to verbs, and in languages like Finnish, Turkish or Kiswahili one long word can carry a whole English phrase. One wrong suffix makes the whole word wrong, so WER punishes these languages harder than English for the same quality.
→ **Unstandardised spelling.** Wolof has an official Latin spelling, but many people write it in a French-influenced way. "Thank you" may be written "jërëjëf" or "dieuredieuf". If your transcribers are not all trained in one standard, the reference itself varies.
→ **Languages without spaces**, such as Chinese, Japanese or Thai, have no word boundaries to count. CER is the usual measure there.

See the difference on one word:

```python
print(jiwer.wer("jërëjëf", "jerejef"))   # 1.0   (the whole word is wrong)
print(jiwer.cer("jërëjëf", "jerejef"))   # 0.43  (3 of 7 letters differ)
```

Which number describes what happened? The recogniser heard the word and dropped the diacritics. CER gives it partial credit. Whether that is fair depends on your users: for search, the dropped accents may not matter; for subtitles read by Wolof speakers, they do.

My advice: **report both WER and CER**, with the normalisation written next to them. If the two tell different stories, that is information too.

## Step 5: Score a Whole Test Set and Break It Down

A single WER for the whole test set hides the most important finding: who the system fails. Let us score by group.

Save your results as a CSV with one row per utterance:

```text
utt_id,speaker,group,reference,hypothesis
u1,spk01,studio,the clinic opens at eight on monday morning,the clinic open at eight monday morning please
u2,spk01,studio,please call me back tomorrow,please call me back tomorrow
u3,spk02,street,where is the bus to thies,where is the bus to tea
u4,spk02,street,i want to book a visit for my mother,i want to look a visit for mother
u5,spk03,phone,my number is seven seven five,my number is seven seven nine
u6,spk03,phone,thank you very much,thank you much
```

`group` is whatever condition you want to compare: recording place, microphone, accent, age band or gender. Use the same normalisation as before, without the number map if you don't need it.

```python
import jiwer
import pandas as pd

df = pd.read_csv("results.csv")

norm = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])

def score(frame: pd.DataFrame) -> pd.Series:
    out = jiwer.process_words(
        frame["reference"].tolist(), frame["hypothesis"].tolist(),
        reference_transform=norm, hypothesis_transform=norm,
    )
    n = out.hits + out.substitutions + out.deletions
    return pd.Series({
        "utts": len(frame), "ref_words": n,
        "S": out.substitutions, "D": out.deletions, "I": out.insertions,
        "WER": round(100 * out.wer, 1),
    })

print(score(df))
print(df.groupby("group")[["reference", "hypothesis"]].apply(score))
```

Output for the six lines above:

```text
        utts  ref_words    S    D    I   WER
group
phone    2.0       10.0  1.0  1.0  0.0  20.0
street   2.0       15.0  2.0  1.0  0.0  20.0
studio   2.0       13.0  1.0  1.0  1.0  23.1
```

Overall, this toy set scores 21.1%. With real data, the spread between groups is usually the headline. Change `"group"` to `"speaker"` for a per-speaker table, then sort it. Are the worst speakers all from one region? All recorded on one phone? All older women? That is the pattern behind the number.

Always print `ref_words` next to each group's WER: a group with 40 words can swing wildly.

### Is It Hearing, Dropping or Inventing?

Look at the S, D and I columns separately. They point to different causes:

→ **Many substitutions:** the system hears speech but picks the wrong words. Look at vocabulary, names, accents and spelling rules.
→ **Many deletions:** words go missing. Often quiet or fast speech, overlapping speakers, or clips cut too short.
→ **Many insertions:** the system invents words. Check background noise, music, long silences and the ends of clips. Some large recognisers are known to produce fluent text during silence, so test a few clips of pure background noise.

## Step 6: Find the Most Frequent Confusions

Which words does the system get wrong again and again? jiwer can count them for you:

```python
out = jiwer.process_words(
    df["reference"].tolist(), df["hypothesis"].tolist(),
    reference_transform=norm, hypothesis_transform=norm,
)
print(jiwer.visualize_error_counts(out, top_k=10))

subs, ins, dels = jiwer.collect_error_counts(out)
top = sorted(subs.items(), key=lambda kv: kv[1], reverse=True)[:20]
for (ref_word, hyp_word), count in top:
    print(f"{ref_word:>15} -> {hyp_word:<15} {count}")
```

Output:

```text
=== SUBSTITUTIONS ===
opens --> open  = 1x
thies --> tea   = 1x
book  --> look  = 1x
five  --> nine  = 1x
...
```

Even in this tiny set, the confusions tell stories. "thies" became "tea": the town of Thiès is not in the system's vocabulary, so it chose a common English word that sounds close. "five" became "nine" in a phone number: one error, but for a booking line it is the error that matters most. A WER of 20% does not tell you that; the confusion list does.

When you read your own list, sort the confusions into a few bins:

| Bin | Example | Usual fix |
|---|---|---|
| Formatting | 8 / eight, okay / OK | Add to normalisation, not a real error |
| Spelling variant | jërëjëf / dieuredieuf | Style guide, or report CER |
| Names and places | thies / tea | Custom vocabulary, prompt or fine-tuning |
| Near sounds | book / look | More data from that accent or condition |
| Critical content | five / nine | Confirmation step in the application |

Then rescore with the formatting fixes in place, so the number reflects real hearing errors.

## Step 7: Build a Fair Test Set

All of this is worthless if the test set flatters the system. What makes a test set fair?

→ **Held-out speakers.** No voice in the test set may appear in training or fine-tuning data. If one speaker is in both, the model has learned that voice, and the score is too good. Split by speaker, never by clip.
→ **The people who will use it.** If your users are market traders in Kaolack, a test set of students reading in Dakar measures the wrong thing. Cover regions, ages and genders in roughly the mix you expect.
→ **The conditions they will use it in.** Include quiet rooms, streets, cars, and phone-quality audio if it is a phone service. Label each clip's condition so you can break the score down.
→ **Spontaneous speech, not only read sentences.** Read speech is cleaner and easier. Real users hesitate, restart and switch languages.
→ **Careful references.** Have each clip transcribed by a trained native speaker following the style guide, and have a second person check a sample. If two humans disagree on a clip, your recogniser cannot be "wrong" on it in any clear way.
→ **Kept private.** Once a test set is published or reused for tuning, systems start to fit it. Keep a private set for decisions.

Need a public starting point? Google's FLEURS dataset on Hugging Face includes Wolof (`wo_sn`) with train, dev and test splits under CC BY 4.0. It is read speech from Wikipedia-style sentences, so use it to compare with published results, next to your own set, never instead of it.

## Step 8: Put a Range Around the Number

If system A scores 18.4% and system B 19.1%, is A better? With a few hundred utterances, maybe not. A **bootstrap** shows how much the score would move with a different sample of speakers.

Because utterances from the same person are alike, resample **speakers**, not single clips:

```python
import numpy as np

rows = []
for r in df.itertuples():
    o = jiwer.process_words(r.reference, r.hypothesis,
                            reference_transform=norm, hypothesis_transform=norm)
    rows.append({"speaker": r.speaker,
                 "errors": o.substitutions + o.deletions + o.insertions,
                 "ref_words": o.hits + o.substitutions + o.deletions})
by_spk = pd.DataFrame(rows).groupby("speaker")[["errors", "ref_words"]].sum()

rng = np.random.default_rng(0)
speakers = by_spk.index.to_numpy()
wers = []
for _ in range(2000):
    pick = rng.choice(speakers, size=len(speakers), replace=True)
    s = by_spk.loc[pick].sum()
    wers.append(s["errors"] / s["ref_words"])

low, high = np.percentile(wers, [2.5, 97.5])
point = by_spk["errors"].sum() / by_spk["ref_words"].sum()
print(f"WER {point:.1%} (95% range {low:.1%} to {high:.1%}, "
      f"{len(speakers)} speakers)")
```

With our three toy speakers it prints `WER 21.1% (95% range 20.0% to 23.1%, 3 speakers)`. With three speakers the range means very little; with real data and dozens of speakers it becomes useful. To compare two systems, score both on the same clips, resample the same speakers in each round, and look at the range of the **difference**. If that range crosses zero, you have not shown that one is better.

## Step 9: Write Up the Results

A WER without its conditions is a rumour. Use a short template like this:

```text
SPEECH RECOGNITION EVALUATION
System:            <name and version, settings, date run>
Test set:          <hours, utterances, speakers, regions, conditions>
Speaker overlap:   none with training data (checked how?)
References:        <who transcribed, style guide version, second check>
Normalisation:     lowercase, punctuation removed, digits -> words,
                   NFC, hesitations removed, loanword map v2
Overall:           WER 18.4% (95% range 16.9 to 20.1), CER 7.2%
By condition:      studio 11.0 | street 24.6 | phone 27.3
Worst speakers:    <pattern, not names>
Top confusions:    <five most frequent, with counts>
Critical errors:   <numbers, names, negations>
Decision:          <ship / ship with confirmation step / not yet>
```

(The numbers above are placeholders to show the shape, not results.)

## Common Mistakes

### Mistake One: Different Normalisation for Different Systems

If system A is scored with punctuation removed and system B without, the comparison means nothing. Score every system in one script, with one `Compose` pipeline.

### Mistake Two: Averaging Sentence WERs

Short sentences dominate the average. Use corpus WER: total errors over total reference words.

### Mistake Three: Treating All Errors as Equal

WER counts "a" and "not" the same. Read the confusion list and flag errors that change meaning, such as numbers, names and negations.

## Action Checklist

- [ ] References transcribed by native speakers with a written style guide
- [ ] Test speakers held out from all training and tuning data
- [ ] Conditions and speaker groups labelled for every clip
- [ ] Unicode normalised to NFC on both sides
- [ ] Normalisation pipeline written down and applied to every system
- [ ] Corpus WER and CER reported together
- [ ] Breakdown by condition and by speaker, with reference word counts
- [ ] S, D and I read separately
- [ ] Top confusions sorted into bins; formatting fixed, critical errors flagged
- [ ] Speaker-level bootstrap range, and a paired one for comparisons
- [ ] One-page write-up with the decision

## Key Takeaways

- WER is (substitutions + deletions + insertions) divided by reference words. It can go above 100% and it is not the opposite of accuracy.
- Normalisation can halve a score. Write it down and apply it to both sides and to every system.
- CER is fairer for agglutinative languages, unstandardised spelling and languages without spaces. Report both.
- The breakdown by speaker and condition, and the list of confusions, matter more than the single number.
- A fair test set uses held-out speakers, real conditions and careful references.
- A bootstrap over speakers tells you whether a difference is real.

## Next Steps

Start small. Take 30 of your own clips from three different conditions, transcribe them carefully, run your recogniser, and score them with the code above. Then ask yourself: which group is worst, and which confusion surprised you? The answer is your next piece of work, whether that is more data from one accent, a vocabulary list of local place names or a confirmation step for phone numbers. Grow the set to a few hundred clips, keep it private, and measure every new system on it the same way. Teranga: you're welcome here, questions and all.
