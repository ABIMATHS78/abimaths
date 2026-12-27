## Introduction to Named Entity Recognition

**Read this sentence and tell me what is in it: "Ayşe Kaya flew from Istanbul to Nairobi on 3 March."** You saw a person, two cities and a date in less than a second. You did not even have to think. A computer sees 51 characters and nothing more. Teaching it to find the person, the places and the date is called **named entity recognition**, or NER, and it is one of the most useful small skills in language AI.

Why useful? Because so much work is really "find the names". A newsroom wants every company in today's stories. A support team wants the order numbers in a thousand emails. Once the entities sit in a table, you can count, search and map them.

In this guide we will do exactly that with **spaCy**, a free, open-source Python library for language processing. We will go one small step at a time, and I will ask you a few questions along the way. Language is full of little puzzles, and NER is where many of them show up. Damlaya damlaya göl olur: drop by drop, a lake.

### Who This Guide Is for

This guide is for beginners who know a little Python: loops, lists and functions. You might be a student, a journalist who codes a bit, or an analyst with a folder of documents. You do not need any machine learning background.

### Prerequisites

- Python 3.10 to 3.15. The current spaCy release (3.8.21 at the time of writing) supports that range.
- About 1 GB of free disk space for spaCy and two small pipelines.
- An internet connection the first time you download a pipeline. After that everything runs offline on your own computer.
- A text editor that saves files as UTF-8, so names like Ayşe and Kadıköy survive.

### The Core Outcome

By the end you will have a script that reads any English text, lists every person, place, organisation and date in it, fixes the model's mistakes with your own rules, measures how good it is, and writes the results to a CSV file you can open in a spreadsheet.

## What Is an Entity, Really?

An entity is a real-world thing with a name: a person (Ayşe Kaya), a place (Nairobi), an organisation (Safaricom), a date (3 March), an amount of money (45 lira). NER finds the **span** of text that names it and gives it a **label**.

### Why Is This Hard for a Computer?

Here is a question for you. If capital letters mark names, why not just grab every word that starts with a capital?

Try it on these:

- "**Apple** is opening an office in Ankara." Is Apple a fruit or a company?
- "**Monday** was busy." Capital letter, but is a weekday a name?
- "**The** ferry left early." Capital letter only because it starts the sentence.
- "my friend **ayşe** lives in **izmir**." No capitals at all, the way people type in chats.

Capitals help, but they are a weak clue. A good NER model looks at the whole context: the words around a span, their shapes, their endings and their order.

### Why Is 'Istanbul'da' Still Istanbul?

Now a puzzle from my own language. In Turkish, we stack meaning onto the end of a word. "İstanbul'da" means "in Istanbul". "İstanbul'dan" means "from Istanbul". "Ankara'ya" means "to Ankara". The apostrophe separates the proper name from its suffix, but the whole thing is written as one word.

So where does the entity end? A person sees that the place is İstanbul and the "-da" is grammar. A model trained mostly on English has rarely seen a city name with "'da" glued on, and it may get confused. Keep this puzzle in mind. We will come back to it with a fix.

## Step 1: Install spaCy and an English Pipeline

spaCy calls a trained model a **pipeline**: a set of components that run one after another on your text. The English pipelines come in sizes. We start with the small one because it is quick to download and fast to run.

Create a project folder and a virtual environment, then install:

```bash
mkdir ner-walkthrough
cd ner-walkthrough
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -U spacy
python -m spacy download en_core_web_sm
```

### Which English Pipeline Should You Pick?

| Pipeline | Size | Speed | When to use it |
| --- | --- | --- | --- |
| `en_core_web_sm` | Small | Fastest | Learning, quick scripts, laptops |
| `en_core_web_md` | Medium | Fast | Better accuracy, includes word vectors |
| `en_core_web_lg` | Large | Fast | Best accuracy of the non-transformer pipelines |
| `en_core_web_trf` | Large | Slower, a GPU helps | Highest accuracy, heavier to run |

You can swap one for another later by changing a single name in your code. Check the current list on the official models page at https://spacy.io/models before you choose.

## Step 2: Run NER on a News Sentence

Create a file called `first_ner.py`:

```python
import spacy

nlp = spacy.load("en_core_web_sm")

text = ("Ayşe Kaya flew from Istanbul to Nairobi on 3 March "
        "to meet engineers at Safaricom.")
doc = nlp(text)

for ent in doc.ents:
    print(ent.text, "|", ent.label_, "|", ent.start_char, ent.end_char)
```

Run it with `python first_ner.py`. On my computer, with `en_core_web_sm` version 3.8.0, it prints:

```text
Ayşe Kaya | PERSON | 0 9
Istanbul | GPE | 20 28
Nairobi | GPE | 32 39
3 March | DATE | 43 50
Safaricom | ORG | 72 81
```

Five entities, all correct. Not bad for six lines of code.

### Reading doc.ents

- `nlp(text)` runs the whole pipeline and returns a `Doc`, the processed text.
- `doc.ents` is a tuple of `Span` objects, one per entity, in reading order.
- `ent.text` is the words, `ent.label_` is the label as a string, and `ent.start_char` and `ent.end_char` are character positions in the original text. Those positions matter later, when you highlight or check entities.

### What Do the Labels Mean?

The English pipelines use 18 labels. You will meet these most often:

| Label | Meaning | Example |
| --- | --- | --- |
| PERSON | People, including fictional | Ayşe Kaya |
| GPE | Countries, cities, states | Nairobi |
| LOC | Other locations: mountains, rivers, regions | the Bosphorus |
| ORG | Companies, agencies, institutions | Safaricom |
| FAC | Buildings, airports, highways, bridges | Galata Bridge |
| NORP | Nationalities, religious or political groups | Turkish |
| DATE | Absolute or relative dates | next year |
| TIME | Times smaller than a day | 20 minutes |
| MONEY | Money, including the unit | 45 lira |
| PRODUCT | Objects, vehicles, foods and so on | |

Forgot one? `spacy.explain("GPE")` returns "Countries, cities, states", and `nlp.get_pipe("ner").labels` lists every label the pipeline knows.

Did you notice that GPE and LOC are different? Istanbul is a GPE because it has a government. The Bosphorus is a LOC because it is a strait. Models mix these up often, so decide early whether the difference matters for your project.

## Step 3: See the Entities with displaCy

Lists are fine, but colours are better. spaCy ships with a visualiser called **displaCy**:

```python
from spacy import displacy

doc = nlp("Apple is opening a new office in Ankara next year, the company said on Tuesday.")

# In a Jupyter notebook this draws the result right in the cell:
displacy.render(doc, style="ent")

# In a normal script, save a web page and open it in your browser:
html = displacy.render(doc, style="ent", page=True)
with open("entities.html", "w", encoding="utf-8") as f:
    f.write(html)
```

Each entity is highlighted with its label next to it. Here the model finds Apple (ORG), Ankara (GPE), next year (DATE) and Tuesday (DATE). `displacy.serve(doc, style="ent")` does the same through a small local web server.

Use displaCy every time you change something. Your eyes will catch a wrong label faster than any printout.

## Step 4: Where Does the Model Go Wrong?

Let us be curious instead of impressed. Run these two sentences through the same pipeline:

```python
for text in [
    "The ferry from Kadıköy to Eminönü costs 45 lira and takes 20 minutes.",
    "Order TR-4471 shipped to Izmir on Friday.",
]:
    print([(ent.text, ent.label_) for ent in nlp(text).ents])
```

With `en_core_web_sm` 3.8.0 I get:

```text
[('Kadıköy', 'GPE'), ('45', 'CARDINAL'), ('20 minutes', 'TIME')]
[('Izmir', 'PERSON'), ('Friday', 'DATE')]
```

Look closely. What went wrong?

- **Eminönü is missing.** It is a neighbourhood and ferry port in Istanbul, but the model has rarely seen it.
- **"45 lira" is not MONEY.** Only the number was found, as CARDINAL.
- **Izmir is a PERSON.** Turkey's third-largest city, labelled as a human.
- **TR-4471 is missing.** The model has no idea that this is your order code.

None of this means spaCy is bad. A small general model trained mostly on English text does not know your world. Results can differ with another pipeline version, which is why the next step is to measure.

## Step 5: Measure It on 20 Sentences You Label Yourself

Before you fix anything, find out how good the model is on **your** kind of text. You need about 20 real sentences from your own data and an hour of patience.

### How to Label by Hand

1. Copy 20 sentences that look like the text you will really process: emails, news, reports.
2. For each sentence, write down every entity you want, with its label. Be strict and consistent. Decide once whether "the Ministry of Health" includes "the".
3. Run the model on the same 20 sentences.
4. Compare, entity by entity. Count an entity as correct only if the span **and** the label both match.

### Precision and Recall, Without Fear

Two numbers tell you almost everything:

- **Precision**: of the entities the model found, how many were right? Correct ÷ found.
- **Recall**: of the entities that are really there, how many did the model find? Correct ÷ really there.

A worked example. Suppose your 20 sentences contain 41 real entities. The model finds 38, and 31 of those are right.

| Measure | Sum | Result |
| --- | --- | --- |
| Precision | 31 ÷ 38 | 0.82 |
| Recall | 31 ÷ 41 | 0.76 |
| F-score | 2 × 0.82 × 0.76 ÷ (0.82 + 0.76) | 0.79 |

Which one matters more? It depends on the job. If you are blacking out names in documents before sharing them, a missed name is a leak, so recall matters most. If you are building a list of companies for a report, a wrong company is embarrassing, so precision matters most.

### Let spaCy Do the Counting

Once you trust your labels, spaCy can score them for you. Write your gold answers as character positions:

```python
import spacy
from spacy.training import Example

nlp = spacy.load("en_core_web_sm")

GOLD = [
    ("Ayşe Kaya flew from Istanbul to Nairobi on 3 March.",
     [(0, 9, "PERSON"), (20, 28, "GPE"), (32, 39, "GPE"), (43, 50, "DATE")]),
    ("Order TR-4471 shipped to Izmir on Friday.",
     [(6, 13, "PRODUCT"), (25, 30, "GPE"), (34, 40, "DATE")]),
    # ... add your other 18 sentences here
]

examples = [Example.from_dict(nlp.make_doc(text), {"entities": ents})
            for text, ents in GOLD]
scores = nlp.evaluate(examples)
print("precision", round(scores["ents_p"], 2))
print("recall   ", round(scores["ents_r"], 2))
print("f-score  ", round(scores["ents_f"], 2))
for label, s in scores["ents_per_type"].items():
    print(label, {k: round(v, 2) for k, v in s.items()})
```

Character positions are fiddly: `text.find("Izmir")` gives the start, and the end is start plus the word's length. Keep this test set and run it again after every change.

## Step 6: Add Your Own Rules with EntityRuler

Many misses are things you already know: your product codes, your city list, your branch names. You do not need to train a model to teach spaCy those. You add an **EntityRuler**, a component that labels text using patterns you write.

```python
import spacy

nlp = spacy.load("en_core_web_sm")
ruler = nlp.add_pipe("entity_ruler", before="ner")

ruler.add_patterns([
    # order codes like TR-4471: one token that matches a regular expression
    {"label": "PRODUCT", "pattern": [{"TEXT": {"REGEX": r"^TR-\d{4}$"}}]},
    # exact phrases
    {"label": "GPE", "pattern": "Izmir"},
    {"label": "FAC", "pattern": "Eminönü"},
    # several tokens, any capitalisation
    {"label": "FAC", "pattern": [{"LOWER": "grand"}, {"LOWER": "bazaar"}]},
])

for text in ["Order TR-4471 shipped to Izmir on Friday.",
             "The ferry from Kadıköy to Eminönü costs 45 lira.",
             "We met near the grand bazaar on 3 March."]:
    print([(ent.text, ent.label_) for ent in nlp(text).ents])
```

Output:

```text
[('TR-4471', 'PRODUCT'), ('Izmir', 'GPE'), ('Friday', 'DATE')]
[('Kadıköy', 'GPE'), ('Eminönü', 'FAC'), ('45', 'CARDINAL')]
[('grand bazaar', 'FAC'), ('3 March', 'DATE')]
```

### Before or After the Model?

Where you put the ruler changes who wins:

- `before="ner"`: your rules go first, and the model respects them and fills in the rest. Use this when your rules are reliable.
- `after="ner"`: the model goes first and your rules only fill gaps. The model's labels win unless you add `config={"overwrite_ents": True}`.

A token pattern is a list with one dictionary per token. Two traps: a pattern must match how spaCy splits the text into tokens, so print `[t.text for t in nlp("your text")]` when a pattern does not fire; and phrase patterns are case-sensitive, so "Izmir" will not match "izmir". For any capitalisation, write a token pattern with `LOWER`, or create the ruler with `config={"phrase_matcher_attr": "LOWER"}` and every phrase pattern ignores case.

Long lists belong in a file, not your code: read one name per line and build the patterns in a loop. `ruler.to_disk("patterns.jsonl")` saves the rules so your team can share them with `ruler.from_disk`.

## Step 7: Turkish Suffixes and Other Languages

Remember 'Istanbul'da'? Feed it to the English pipeline inside an English sentence and it comes back as an ORG. The English model has never learned Turkish suffixes. So what can we do?

### A Rule That Understands the Apostrophe

For a known list of places, a regular expression can allow an optional suffix after the apostrophe. Then a small function strips the suffix so that every form counts as the same place:

```python
import spacy

nlp = spacy.blank("tr")   # Turkish tokenizer, no trained model
ruler = nlp.add_pipe("entity_ruler")
ruler.add_patterns([{
    "label": "GPE",
    "pattern": [{"TEXT": {"REGEX": r"^(İstanbul|Ankara|İzmir)('\w+)?$"}}],
}])

def base_name(span_text):
    return span_text.split("'")[0]

doc = nlp("Ayşe dün İstanbul'dan Ankara'ya gitti, yarın İstanbul'da olacak.")
print([(ent.text, base_name(ent.text), ent.label_) for ent in doc.ents])
```

```text
[("İstanbul'dan", 'İstanbul', 'GPE'), ("Ankara'ya", 'Ankara', 'GPE'), ("İstanbul'da", 'İstanbul', 'GPE')]
```

Three mentions, two places. This is the trick behind counting entities correctly in any language with suffixes: keep the original text for display, and count by the base name.

### Choosing a Pipeline for Your Language

| Option | Languages | Labels | Good for | Watch out for |
| --- | --- | --- | --- | --- |
| Official language pipeline, such as `de_core_news_sm` | One language each, about two dozen covered | Varies by language | Best results when your language has one | Check the list at spacy.io/models |
| `xx_ent_wiki_sm` | Many, trained on Wikipedia | PER, LOC, ORG, MISC | A quick first try in other languages | Only four labels, no dates, weaker on informal text |
| Community pipeline | One language each | Varies | Languages with no official pipeline | Check the licence, the spaCy version it needs and its accuracy |
| Rules only (blank pipeline + EntityRuler) | Any | Your own | Fixed lists and codes | Misses anything not in your lists |
| A large language model with a JSON prompt | Many | Your own | Small batches, rare languages | Cost, speed, privacy and invented spans |

There is no official Turkish pipeline at the time of writing. I tried `xx_ent_wiki_sm` on "Ayşe Kaya dün İstanbul'dan Ankara'ya gitti." and it labelled only "Kaya" as a person and the two cities together as one PER entity. Suffixes again! The community Turkish NLP Suite publishes `tr_core_news_md` on Hugging Face, but it was built for spaCy 3.4, so it needs an older spaCy in a separate environment, and its licence (CC BY-SA 4.0) affects how you share what you build with it. Read the model card before you rely on it.

### An LLM Prompt for Languages with No Pipeline

When there is no trained pipeline and your lists are not enough, a large language model can label a small batch of text for you. Ask for strict JSON so your code can read the answer:

```text
You are labelling named entities.
Text language: Turkish.
Labels: PERSON, PLACE, ORGANISATION, DATE.
Rules:
- Copy each entity exactly as it appears in the text, including any suffix.
- Add "base" with the name without its suffix (İstanbul'dan -> İstanbul).
- Do not add entities that are not in the text. If there are none, return [].
Return only a JSON list like:
[{"text": "...", "base": "...", "label": "..."}]

Text:
"""
Ayşe dün İstanbul'dan Ankara'ya gitti.
"""
```

Then check the answer in code, because a model can invent or change a span:

```python
import json

def check_llm_entities(text, raw_answer):
    kept = []
    for item in json.loads(raw_answer):
        start = text.find(item["text"])
        if start == -1:
            print("Not in the text, dropped:", item["text"])
            continue
        kept.append({**item, "start": start, "end": start + len(item["text"])})
    return kept
```

Do not send private text to an online model unless you are allowed to, and score it on your 20 labelled sentences exactly as you scored spaCy.

## Step 8: Process Many Texts and Export to CSV

One sentence at a time is fine for learning. For a thousand news articles, use `nlp.pipe`, which processes texts in batches and is much faster than calling `nlp()` in a loop:

```python
import csv
import spacy

nlp = spacy.load("en_core_web_sm")

texts = [
    "Ayşe Kaya flew from Istanbul to Nairobi on 3 March.",
    "Apple is opening a new office in Ankara next year.",
    # ... thousands more, for example read from a file
]

with open("entities.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["doc_id", "text", "label", "start", "end"])
    for doc_id, doc in enumerate(nlp.pipe(texts, batch_size=50)):
        for ent in doc.ents:
            writer.writerow([doc_id, ent.text, ent.label_, ent.start_char, ent.end_char])
```

Each row is one entity, for example `0,Ayşe Kaya,PERSON,0,9`, ready for a spreadsheet.

### Make It Faster

- Switch off parts you do not need: `spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])`.
- Add `n_process=2` (or more) to `nlp.pipe` on a machine with several CPU cores.
- To count entities, read the CSV with pandas and run `df.groupby(["text", "label"]).size()`.

## Step 9: When to Train Your Own NER Model

So, rules or training? Ask yourself one question: **can I write down every entity I care about?**

| Situation | Best choice |
| --- | --- |
| Codes with a fixed shape (order numbers, invoice IDs) | Rules with a regular expression |
| A known list (branches, products, cities you serve) | Rules with phrase patterns |
| The pretrained model is mostly right, with a few known gaps | Pretrained model plus rules |
| New kinds of entity that appear in endless forms (drug names, legal clauses, dish names on menus) | Train a custom model |
| A language with no pipeline and lots of text to process | Train a custom model, or a community pipeline |

### What Training Looks Like

Training needs labelled examples: several hundred is a sensible start for a new label, and more is better. Free, open-source tools such as Label Studio and doccano let you highlight spans in a browser and export them. Then you turn your labels into spaCy's binary format:

```python
import spacy
from spacy.tokens import DocBin

TRAIN = [
    ("Ship order TR-4471 to the Kadıköy depot.", [(11, 18, "PRODUCT"), (26, 33, "FAC")]),
    ("TR-9902 is back in stock in Bursa.", [(0, 7, "PRODUCT"), (28, 33, "GPE")]),
    # ... hundreds more
]

nlp = spacy.blank("en")
db = DocBin()
for text, spans in TRAIN:
    doc = nlp.make_doc(text)
    ents = []
    for start, end, label in spans:
        span = doc.char_span(start, end, label=label, alignment_mode="contract")
        if span is None:
            print("Skipping misaligned span:", text[start:end])
        else:
            ents.append(span)
    doc.ents = ents
    db.add(doc)
db.to_disk("train.spacy")
```

Make a `dev.spacy` file the same way from different sentences that the model never trains on. Then let spaCy write a full training config for you and train:

```bash
python -m spacy init config config.cfg --lang en --pipeline ner --optimize efficiency
python -m spacy train config.cfg --output ./output --paths.train ./train.spacy --paths.dev ./dev.spacy
```

The config holds every setting, so training is repeatable. spaCy prints precision, recall and F-score on your dev set as it trains and saves `output/model-best`. Load it with `spacy.load("output/model-best")` and score it on your 20-sentence test set. The official guide at https://spacy.io/usage/training explains the config.

## Common Mistakes and How to Avoid Them

- **Trusting the first output.** Five correct entities on one sentence tells you nothing. Score at least 20 sentences from your real data.
- **Testing on the sentences you wrote rules for.** Your rules will look perfect. Keep a separate set of sentences for scoring.
- **Inconsistent labels.** If "Istanbul" is GPE in one gold sentence and LOC in another, your scores mean nothing. Write a one-page labelling guide and stick to it.
- **Wrong character positions.** An end position one character off turns a correct entity into a miss. Print `text[start:end]` for every gold span.
- **Forgetting suffixes and case.** "Ankara'ya", "ANKARA" and "ankara" are the same place. Normalise before counting.
- **The wrong encoding.** Open files with `encoding="utf-8"`, or "Kadıköy" turns into garbage.
- **Calling `nlp()` in a loop over thousands of texts.** Use `nlp.pipe` with a batch size.
- **Expecting the multilingual pipeline to find dates.** `xx_ent_wiki_sm` has only PER, LOC, ORG and MISC.

## Action Checklist

- [ ] Create a virtual environment and install spaCy and `en_core_web_sm`.
- [ ] Run `first_ner.py` and read `doc.ents`, the labels and the character positions.
- [ ] Look at your own text in displaCy.
- [ ] Label 20 real sentences by hand with a one-page labelling guide.
- [ ] Score the model: precision, recall and F-score, overall and per label.
- [ ] Decide which matters more for your job, precision or recall.
- [ ] Add EntityRuler patterns for codes and known names, and score again.
- [ ] Handle suffixes and case before counting entities.
- [ ] Choose a pipeline for each language you process.
- [ ] Batch your texts with `nlp.pipe` and export to CSV.
- [ ] Train a custom model only if rules and a pretrained pipeline still fall short.

## Key Takeaways

- Named entity recognition finds the spans of text that name people, places, organisations, dates and more, and gives each a label.
- spaCy makes it a few lines of code: load a pipeline, call `nlp(text)`, loop over `doc.ents`.
- A general model does not know your world. Measure it on 20 of your own sentences before you trust it.
- Precision asks "were the found ones right?" and recall asks "did we find them all?". Your job decides which one matters more.
- EntityRuler rules fix codes and known names without any training.
- Languages with suffixes, like Turkish, need a little extra care: keep the original text and count by the base name.
- Train a custom model when the entities you need come in endless forms, and always keep a dev set it never sees.

## Next Step Recommendation

Pick one real folder of text you care about this week: support emails, local news, meeting notes. Label 20 sentences from it, run the walkthrough above, and write down your precision and recall before and after adding rules. Then ask yourself my favourite question: what did the model miss, and why would a computer find that hard? The answer will usually teach you something about the language itself. Drop by drop, a lake.
