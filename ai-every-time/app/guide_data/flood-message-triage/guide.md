## Introduction to Message Triage

**Mingalaba! Let's learn something useful.** Picture a small hotline office on the first morning of a flood. The phones are ringing, and the inbox on the shared laptop is filling faster than three volunteers can read. Most messages ask where the nearest shelter is, or whether the road is open. A few ask for rice and drinking water. And somewhere in that pile, maybe message 214, is a family on a roof with the water still rising.

A text classifier cannot row a boat. What it can do is read every message the moment it arrives and push the roof message to the top of the pile, so a human sees it in one minute instead of forty. That is what **triage** means: sorting by urgency so the scarce people go to the worst need first.

In this guide we will build that sorter, one patient step at a time. We will use two of the oldest, plainest tools in machine learning: **TF-IDF**, which turns text into numbers, and **logistic regression**, which turns those numbers into probabilities. Then we will do the part most tutorials skip: we will choose the rescue threshold by asking what a miss costs, and we will send the unsure messages to a person.

### Who This Guide Is for

This guide is for beginners who know a little Python and pandas: reading a CSV, filtering rows, writing a function. You might be a volunteer developer with an aid group, a student who wants a project that matters, or an analyst at a response organisation. You do not need any machine learning background.

### What You Need

→ Python 3.12 or newer. The current scikit-learn release, 1.10, needs it.
→ A spreadsheet of past messages you are allowed to use (more on permission in Step 1).
→ About an hour for the first run, and a few evenings for labelling.

Install the packages in a fresh virtual environment:

```bash
python -m venv triage-env
source triage-env/bin/activate        # Windows: triage-env\Scripts\activate
pip install scikit-learn pandas matplotlib myanmartools
```

### The Core Outcome

By the end you will have a script that reads a CSV of new messages and writes them back sorted into five queues: RESCUE, HUMAN_REVIEW, MEDICAL, WATER_FOOD and INFORMATION. Every rescue-like message lands in the first two.

## The Scenario

Let me tell you about a response shift I imagine often. A township relief group runs a hotline and a Facebook page during the monsoon. Messages arrive in Burmese, in English, and in the mix of both that people really type. Some come in the old Zawgyi font encoding, some in Unicode. Phone numbers are everywhere. Many messages are in capitals, because people are frightened.

The group has kept 600 messages from last year's floods, with permission, in a file called `messages.csv` with three columns: `id`, `text` and `label`. We will sort into four needs:

| Label | Meaning | Example |
|---|---|---|
| rescue | Life in danger from water or collapse right now | "water at neck level, trapped in house, 4 people" |
| medical | Illness, injury or medicine, no water danger | "my father needs insulin, the clinic is closed" |
| water_food | Drinking water, food, baby milk, shelter supplies | "no drinking water at the monastery, 30 families" |
| information | Questions, missing family, roads, volunteering | "is the bridge to Hinthada safe?" |

Here is a question for you before we start. If the sorter makes a mistake, which mistake hurts more: a water request read as a rescue, or a rescue read as a water request? Hold on to your answer. The whole design of Step 5 grows from it.

## Step 1: Write a Labelling Guide and Label 600 Messages

A model can only be as clear as its labels. If two volunteers label the same message differently, the model learns confusion. So before anyone labels, write one page of rules and keep it beside the laptop.

### The One-Page Labelling Guide

1. **Most urgent need wins.** "Trapped on the roof and we also need rice" is rescue. People often ask for several things at once; we label the one that saves a life first.
2. **Rescue means danger now.** Water rising, trapped, roof, tree, collapsed house, someone who cannot move. A message about a flood last week is information.
3. **Medical without water danger.** A fever in a dry shelter is medical. A fever on a roof is rescue.
4. **Missing people are information,** unless the message says where they are trapped right now.
5. **When unsure, write "unsure" and move on.** Two people discuss the unsure pile at the end of each session.

### Label in Pairs, Then Check Agreement

Ask two volunteers to label the same 100 messages separately, then compare. Where they disagree, fix the rule, not just the label. Keep the counts honest: in real flood inboxes, rescue is usually the smallest group. That imbalance is normal, and we will handle it.

### Permission First

Crisis messages belong to the people who sent them. Before labelling, check with your organisation's data protection lead that past messages may be used to improve the response, and remove names and exact addresses you do not need. If you are not sure you may use them, you may not.

## Step 2: Clean and Normalise the Text

Real messages are untidy. The goal of cleaning is not to make text pretty. It is to make the same meaning look the same to the computer.

### The Zawgyi Problem in Burmese

Many phones in Myanmar used **Zawgyi** for years, a font encoding that stores Burmese letters in different code points from standard **Unicode**. The same word can look identical on screen and be two different strings underneath. If half your messages are Zawgyi, the model sees two languages where there is one.

Google's free `myanmartools` package gives each string a probability of being Zawgyi. Conversion needs the ICU library through `pip install PyICU`, which can be harder to install on Windows:

```python
import re
from myanmartools import ZawgyiDetector

detector = ZawgyiDetector()
BURMESE = re.compile(r"[\u1000-\u109F]")

def is_zawgyi(text, threshold=0.95):
    # Only Burmese text gets a meaningful score
    return bool(BURMESE.search(text)) and detector.get_zawgyi_probability(text) > threshold

# Conversion, once PyICU is installed:
# from icu import Transliterator
# to_unicode = Transliterator.createInstance("Zawgyi-my")
# text = to_unicode.transliterate(text)
```

The project's own advice is a high threshold such as 0.95 when conversion happens automatically, so that Unicode text is rarely converted by mistake. Very short strings get unsure scores, and some strings are the same in both encodings, so do not panic over a few odd results.

### The Cleaning Function

Save this as `step2.py`. It normalises Unicode, turns Burmese digits into ASCII digits, hides phone numbers and links, lower-cases English and squeezes repeated punctuation:

```python
import re
import unicodedata

import pandas as pd

PHONE = re.compile(r"(?:\+?95[\s-]?|0)9[\d\s-]{6,12}\d")
URL = re.compile(r"https?://\S+")
BURMESE_DIGITS = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")

def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = text.translate(BURMESE_DIGITS)
    text = URL.sub(" <url> ", text)
    text = PHONE.sub(" <phone> ", text)
    text = text.lower()
    text = re.sub(r"([!?.])\1+", r"\1", text)   # "!!!" -> "!"
    text = re.sub(r"\s+", " ", text).strip()
    return text

if __name__ == "__main__":
    df = pd.read_csv("messages.csv", encoding="utf-8")
    df = df.dropna(subset=["text", "label"])
    df["clean"] = df["text"].map(clean)
    before = len(df)
    df = df.drop_duplicates(subset=["clean", "label"])
    print(f"Removed {before - len(df)} exact duplicates, {len(df)} left")
    print(df["label"].value_counts())
    df.to_csv("messages_clean.csv", index=False, encoding="utf-8")
```

Why hide phone numbers? Two reasons. They are personal data the model does not need, and a number that appears in many rescue messages (a village leader's phone, say) would become a shortcut the model memorises. Why remove duplicates? During floods the same message is forwarded dozens of times. If copies land in both training and test data, your scores look better than the truth.

Notice one thing about Burmese: words are not separated by spaces, only phrases are. That is why our model in Step 3 also reads **character pieces**, not only whole words.

## Step 3: Train a TF-IDF and Logistic Regression Baseline

### What TF-IDF Does

TF-IDF gives every word a weight in every message. A word gets a high weight when it appears in this message (term frequency) but is rare across all messages (inverse document frequency). "Roof" in a short message scores high. "Please" appears everywhere, so it scores low. Think of a sieve: common words fall through, telling words stay on top.

Logistic regression then learns one weight per word for each label, adds them up and turns the sums into probabilities that add to one. It trains in seconds, and you can read its weights, which matters a lot in Step 6.

### The Training Script

Save this as `step3.py`:

```python
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

df = pd.read_csv("messages_clean.csv", encoding="utf-8")

# 60% train, 20% validation, 20% test, same label mix in each
train, rest = train_test_split(df, test_size=0.4, stratify=df["label"], random_state=42)
val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=42)

features = FeatureUnion([
    ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)),
])
model = Pipeline([
    ("tfidf", features),
    ("clf", LogisticRegression(alpha=0.25, class_weight="balanced", max_iter=2000)),
])
model.fit(train["clean"], train["label"])

print(model.predict(["water is up to the roof, 6 people, need boat",
                     "where can we get drinking water near pyay"]))
joblib.dump(model, "triage_v1.joblib")
train.to_csv("train.csv", index=False)
val.to_csv("val.csv", index=False)
test.to_csv("test.csv", index=False)
```

A few choices explained:

→ **Word pairs** (`ngram_range=(1, 2)`) let "need boat" count as one clue.
→ **Character pieces** (`char_wb`, 2 to 4 characters) catch Burmese without word splitting, and also typos like "resuce".
→ **`class_weight="balanced"`** stops the model ignoring the small rescue group.
→ **`alpha=0.25`** sets regularisation. scikit-learn 1.10 deprecated `C` in favour of `alpha`, where `alpha = 1/C` (`C` still works with a warning until it is removed in 1.14). On an older version, write `C=4.0` instead.
→ **The test set is locked away.** We will not look at it until the very end.

## Step 4: Evaluate per Class, Not Overall

Accuracy is the first number everyone looks at and the least useful one here. A model that never says "rescue" can still be 85% accurate if rescues are rare. Look at each label instead.

```python
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

model = joblib.load("triage_v1.joblib")
val = pd.read_csv("val.csv", encoding="utf-8")
pred = model.predict(val["clean"])

print(classification_report(val["label"], pred, digits=2))
labels = ["rescue", "medical", "water_food", "information"]
ConfusionMatrixDisplay.from_predictions(val["label"], pred, labels=labels, cmap="Blues")
plt.tight_layout()
plt.savefig("confusion_val.png", dpi=150)
```

On a practice set I built for this guide, the report looked like this. Yours will differ:

| Label | Precision | Recall | Support |
|---|---|---|---|
| information | 0.97 | 0.89 | 37 |
| medical | 0.79 | 0.86 | 22 |
| rescue | 0.76 | 1.00 | 22 |
| water_food | 0.91 | 0.77 | 39 |

**Precision** asks: of the messages the model called rescue, how many really were? **Recall** asks: of the real rescues, how many did the model find? For rescue, recall is the number that keeps people alive. Precision is the number that keeps the boat crews from wasting trips.

Now open `confusion_val.png`. Rows are the true labels, columns are the model's guesses. Read the rescue row first: every number off the diagonal is a person the model sent to the wrong queue. Then read the rescue column: those are false alarms.

Twenty-two rescues in a validation set is small. A recall of 1.00 on 22 messages does not mean the model never misses. That is why Step 5 uses more data to choose the threshold.

## Step 5: Set the Rescue Threshold and a Human-Review Band

By default the model picks the label with the highest probability. But we do not have to accept that rule. We can say: if the rescue probability is even 10%, a person should look.

### Think in Costs

Go back to my question from the scenario. A false alarm costs a volunteer one or two minutes to read and dismiss. A missed rescue can cost a life. When one mistake is that much worse, we choose **recall first** for rescue and pay for it with extra reading.

### Build a Threshold Table

To choose fairly, we need rescue probabilities for messages the model has not seen. Cross-validation gives us that for the whole training and validation set, not just 22 messages:

```python
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

model = joblib.load("triage_v1.joblib")
dev = pd.concat([pd.read_csv("train.csv"), pd.read_csv("val.csv")])  # never the test set
rescue_col = list(model.classes_).index("rescue")

# Out-of-fold probabilities: every message is scored by a model that never saw it
p = cross_val_predict(clone(model), dev["clean"], dev["label"],
                      cv=5, method="predict_proba")[:, rescue_col]
is_rescue = (dev["label"] == "rescue").to_numpy()

print("threshold  rescue_recall  flagged_share  precision")
for t in [0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10]:
    flagged = p >= t
    recall = (flagged & is_rescue).sum() / is_rescue.sum()
    precision = (flagged & is_rescue).sum() / max(flagged.sum(), 1)
    print(f"{t:9.2f}  {recall:13.0%}  {flagged.mean():13.0%}  {precision:9.0%}")

# Our choice after reading the table with the response lead:
joblib.dump({"t_low": 0.10, "t_high": 0.70}, "thresholds_v1.joblib")
```

My practice run printed this:

| Threshold | Rescue recall | Share of messages flagged | Precision |
|---|---|---|---|
| 0.70 | 81% | 16% | 90% |
| 0.50 | 89% | 19% | 84% |
| 0.30 | 93% | 20% | 81% |
| 0.20 | 97% | 22% | 79% |
| 0.10 | 99% | 23% | 76% |

Read it like a shift lead. At 0.70, nine in ten flagged messages are real rescues, so those can go straight to the boat coordinator. Dropping to 0.10 catches 99% of rescues but flags 7 more messages in every 100. Call 0.70 the **rescue line** and 0.10 the **review line**. The space between them is the **human-review band**: messages between 0.10 and 0.70 go to one trained volunteer who reads them within minutes.

### The Routing Rule

Save this as `route.py`. It also adds a small safety net: a few alarm words always earn a human look, whatever the model says:

```python
import re

import joblib

from step2 import clean

model = joblib.load("triage_v1.joblib")
th = joblib.load("thresholds_v1.joblib")
rescue_col = list(model.classes_).index("rescue")

# Words that always earn a human look (roof, trapped, boat in Burmese at the end)
ALARM = re.compile(r"roof|trapped|stuck|boat|drown|collapsed|ခေါင်မိုး|ပိတ်မိ|လှေ")

def route(text):
    c = clean(text)
    probs = model.predict_proba([c])[0]
    p = probs[rescue_col]
    top = model.classes_[probs.argmax()]
    if p >= th["t_high"]:
        return "RESCUE", p
    if p >= th["t_low"] or ALARM.search(c):
        return "HUMAN_REVIEW", p
    return top.upper(), p
```

Now, and only now, unlock the test set. Route every test message and count how many true rescues landed in RESCUE or HUMAN_REVIEW. In my practice run, 21 of 22 did. The one miss was "how can I find my brother he was at Pathein", labelled rescue. Is that a model error or a label error? By our own labelling guide it is information. Step 6 is about exactly this kind of discovery.

About the title of this guide: no threshold can promise that nothing is ever missed. What we can promise is a design where every message with any rescue signal gets human eyes, and where the remaining queues are still read by people, just in a calmer order.

## Step 6: Read the Errors and the Top Words

A model can score well for the wrong reasons. Logistic regression lets us look inside, so let us look:

```python
import joblib
import numpy as np
import pandas as pd

model = joblib.load("triage_v1.joblib")
names = model.named_steps["tfidf"].get_feature_names_out()
coefs = model.named_steps["clf"].coef_

for i, label in enumerate(model.classes_):
    top = np.argsort(coefs[i])[-12:][::-1]
    print(f"{label:12s}", ", ".join(names[j].split("__")[1] for j in top))

# The most confident mistakes on validation are the best teachers
val = pd.read_csv("val.csv", encoding="utf-8")
probs = model.predict_proba(val["clean"])
val["pred"] = model.classes_[probs.argmax(axis=1)]
val["confidence"] = probs.max(axis=1)
wrong = val[val["pred"] != val["label"]].sort_values("confidence", ascending=False)
print(wrong[["text", "label", "pred", "confidence"]].head(15).to_string())
```

In my practice run, the rescue list held sensible words such as "boat", "house collapsed" and "people inside". But the other lists held place names: "pathein monastery" for medical, "taungoo" for water_food. That is a **shortcut**. The model was learning where last year's flood hit, not what people need. Next year the water may come somewhere else.

The fix is simple: replace known place names with one token before training, then retrain and compare. Add this to `step2.py` and use `clean_v2` wherever you used `clean`:

```python
PLACES = re.compile(r"\b(bago|hinthada|pyay|taungoo|pathein|kyaukse)\b")

def clean_v2(text):
    return PLACES.sub(" <place> ", clean(text))
```

When you read the confident mistakes, sort each one into a pile:

| Pile | What it looks like | What to do |
|---|---|---|
| Label error | "find my brother" labelled rescue | Fix the label, note the rule |
| Mixed message | roof plus baby milk, labelled water_food | Apply "most urgent wins", relabel |
| Missing vocabulary | a local word for boat the model never saw | Add examples, add to ALARM |
| Real ambiguity | "water coming in" with no detail | Leave it; the review band is for this |

After two rounds of this, most teams find their labels improve more than their model.

## Step 7: Deploy for a Response Shift

Keep the first deployment boring. A script that runs every ten minutes on an exported CSV is easier to trust than a clever live system. Save this as `triage_batch.py`:

```python
import sys
from datetime import datetime, timezone

import pandas as pd

from route import route

MODEL_VERSION = "triage_v1"

inbox = pd.read_csv(sys.argv[1], encoding="utf-8")        # columns: msg_id, received, text
results = [route(t) for t in inbox["text"]]
inbox["route"] = [r for r, _ in results]
inbox["p_rescue"] = [round(float(p), 3) for _, p in results]
inbox["model"] = MODEL_VERSION
inbox["routed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

order = {"RESCUE": 0, "HUMAN_REVIEW": 1, "MEDICAL": 2, "WATER_FOOD": 3, "INFORMATION": 4}
inbox["rank"] = inbox["route"].map(order)
inbox = inbox.sort_values(["rank", "p_rescue"], ascending=[True, False])
inbox.drop(columns="rank").to_csv("routed.csv", index=False, encoding="utf-8")
print(inbox["route"].value_counts().to_string())
```

Run it with `python triage_batch.py inbox.csv`. Around the script, agree these shift rules with the response lead:

1. **People read every queue.** The sorter changes the order, never whether a message is read.
2. **Volunteers can override.** Add a column for the human's label. Those corrections are your next training data.
3. **Watch the review band.** If HUMAN_REVIEW grows past what one person can read, add a reader before you raise the threshold.
4. **Retrain after the event,** not during it, and compare old and new models on the same test set.

### When to Move to a Multilingual Transformer

TF-IDF has limits. It does not know that "drowning" and "sinking" are related unless both appear in your labels. Consider fine-tuning a multilingual encoder such as XLM-RoBERTa, whose training data includes Burmese, when:

→ You have a few thousand labelled messages, not a few hundred.
→ Rescue recall stops improving after you fix labels and add alarm words.
→ Messages are long, or mix languages in ways character pieces cannot catch.

Keep the TF-IDF model running beside it as a check. If the two disagree often, read why.

### Privacy and Do-No-Harm Checklist

Crisis data can hurt the people it describes if it leaks or is misused. The ICRC Handbook on Data Protection in Humanitarian Action is a good, free reference for your team.

→ Collect only what the response needs. Hide phone numbers in training data.
→ Keep messages on your organisation's own systems. Do not paste them into public chat tools.
→ Limit who can open the raw inbox, and delete it when the agreed retention period ends.
→ Never let the model refuse help. It only sorts.
→ Remember who cannot text: people without phones, people who cannot read, people who send voice notes. Keep a phone line staffed.
→ Check that one language or township is not missed more than others in your errors.

## Common Mistakes

→ **Judging by accuracy.** A rare class hides inside a high overall score. Read rescue recall first.
→ **Choosing the threshold on the test set.** Then your test score is a guess, not a measurement.
→ **Forwarded duplicates in both splits.** Remove duplicates before splitting.
→ **Mixed Zawgyi and Unicode.** The model sees two spellings of every word. Detect and convert first.
→ **Place names and phone numbers as clues.** They make last year's flood look easy and next year's look strange.
→ **No labelling guide.** Two volunteers, two meanings, one confused model.
→ **Trusting a perfect score on 22 examples.** Small numbers swing wildly. Use cross-validation for thresholds.
→ **Raising the threshold when reviewers are busy.** That trades reading time for missed rescues. Add a reader instead.

## Action Checklist

- [ ] Get permission to use past messages and remove details you do not need.
- [ ] Write a one-page labelling guide with "most urgent need wins".
- [ ] Label 600 messages, with 100 labelled twice to check agreement.
- [ ] Clean the text: Unicode, Zawgyi, digits, phones, links, duplicates.
- [ ] Train the TF-IDF and logistic regression baseline with balanced class weights.
- [ ] Read per-class precision, recall and the confusion matrix.
- [ ] Build a threshold table with cross-validated probabilities and agree the review band.
- [ ] Add alarm words in every language you receive.
- [ ] Read the top words and the confident mistakes; mask shortcuts and fix labels.
- [ ] Test once on the locked test set.
- [ ] Run the batch script on a practice shift before the real one.
- [ ] Go through the privacy and do-no-harm checklist with your team.

## Key Takeaways

→ Triage is sorting by urgency so people reach the worst need first. The model sorts; humans decide.
→ TF-IDF with word and character pieces plus logistic regression is a fast, readable baseline for short messages in Burmese and English.
→ Evaluate each class. For rescue, recall comes first.
→ Choose the threshold by the cost of a miss, and send the unsure middle to a human-review band.
→ Read the model's top words to catch shortcuts like place names.
→ Clean data and clear labels improve results more than a bigger model.

## Wrapping Up

When I think about this work, I think about the message at position 214 in the pile. Nothing in this guide is advanced: a sieve of word weights, a simple formula and one careful threshold. Yet together they can move that message to the top, where a person sees it in time.

Start small this week. Take 100 messages you are allowed to use, write your one-page labelling guide, and run Steps 2 to 4. Then sit with the confusion matrix and ask my favourite question: which mistake would hurt most, and how would we catch it? The answer will shape everything you build next.
