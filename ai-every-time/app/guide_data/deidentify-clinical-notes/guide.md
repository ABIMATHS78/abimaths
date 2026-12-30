## Introduction to De-identifying Clinical Notes

**Read this line from a nursing note and tell me who it is about: "Roommate is 93 years old."** No name, no number, no address. It looks harmless. Now picture a small community hospital, one medical ward, one week in March. How many 93-year-olds were on that ward? Maybe one. Maybe her family reads the research paper and knows straight away.

That is the heart of de-identification. Taking the names out is the easy part. Taking out everything that points back to a person, while keeping the note useful for research or for training a model, is the skill. When I worked nights in Brooklyn, the notes I wrote were full of the small details that make good care: who visited, which church a patient missed, what she liked to be called. Those same details are what make free text so hard to de-identify.

In this guide we will build a de-identification pipeline for clinical notes with **Presidio**, the open-source toolkit for finding and masking personal data. Microsoft started it, and it is now run by the community Data Privacy Stack organisation under the MIT licence. We will run it, see where it fails, teach it our local formats, choose how to replace what it finds, and then do the step most teams skip: check its work by hand and put a number on what slipped through.

### Who This Guide Is for

This guide is for data scientists, analysts, clinical informatics staff and nurses who code a little, anyone who has been handed a folder of notes and asked to "strip the PHI" before the data goes to a research team, a vendor or a model. You should be comfortable with Python functions, lists and dictionaries. You do not need a background in privacy law; I will explain the ideas in plain words. This is not legal advice, and your privacy officer has the final say.

### Prerequisites and Tools Required

- Python 3.11 to 3.14 (the range the current Presidio release, 2.2.366, supports).
- About 1 GB of free disk space for Presidio, spaCy and the large English model.
- **Fictional notes only.** Never learn on real patient records. We will write our own.
- A notebook and pencil for the hand-labelling step. Truly.

### The Outcome You Will Achieve

By the end you will have three small scripts: one that finds identifiers in a note, one that replaces them with tags, study codes and shifted dates, and one that measures recall per entity type against your own hand labels. You will also know why a score of 100% on your test notes should make you more suspicious, not less.

## Understanding What You Are Removing

Before writing a line of code, ask yourself: what counts as identifying? In the United States, the HIPAA Privacy Rule gives two routes to calling health data "de-identified". Other countries have their own rules (the GDPR, for example, treats pseudonymised data as still personal data), so check yours.

### Route 1: Safe Harbor

Safe Harbor is a list. Remove 18 kinds of identifiers, about the patient **and** about their relatives, employers and household members, and have no actual knowledge that what is left could identify someone. The ones that show up most in nursing notes are:

| Identifier | What it looks like in a note |
|---|---|
| Names | "Pt Maria Delgado", "Daughter Rosa at bedside" |
| Geography smaller than a state | street, city, county, most of a ZIP code |
| Dates (except the year) | admission, discharge, birth, death |
| Ages over 89 | "93 years old" must become "90 or older" |
| Phone and fax numbers, email addresses | "(718) 555-0142" |
| Medical record and account numbers | "MRN 00482913" |
| Any other unique number, characteristic or code | a room number on a tiny ward, a rare job title |

The full list also covers Social Security numbers, health plan numbers, licence numbers, vehicle and device identifiers, URLs, IP addresses, biometrics and full-face photos. A ZIP code may keep its first three digits only if that area holds more than 20,000 people.

Notice the last row. It is a catch-all, and free text is full of things that fall into it.

### Route 2: Expert Determination

The second route is a person with the right statistical knowledge looking at your data, how it will be used and who will see it, and documenting that the risk of identifying anyone is very small. This route is more flexible. It is often how teams justify keeping shifted dates or three-digit ZIP codes that Safe Harbor would remove. It needs a real expert and a written report, not a confident data scientist.

### Why Free Text Is the Hard Part

In a table, the MRN lives in the MRN column. You drop the column and you are done. In a note, an identifier can be anywhere, in any form: "Delgado", "Mrs D", "her daughter Rosa", "the retired teacher from Queens". Here is a question for you: if a tool removes 98% of names, how many names leak from a million notes? Keep that number in your head for the measuring step.

## Step 1: Set Up Presidio

Presidio has two parts. The **analyzer** finds personal data and returns spans with a type and a score. The **anonymizer** takes those spans and replaces them. The analyzer uses a spaCy language model to spot names and places, plus pattern recognisers for things like phone numbers and emails.

```bash
mkdir deid-notes && cd deid-notes
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install presidio_analyzer presidio_anonymizer
python -m spacy download en_core_web_lg
```

`en_core_web_lg` is the model Presidio loads by default, and it is about 400 MB. If disk space is tight, `en_core_web_sm` is around 12 MB and works with every script here when you change one name. I ran the examples below with the small model, so your output with the large one will differ a little. That is exactly why we will measure rather than trust.

## Step 2: Write Fictional Notes to Practise On

Make a file called `notes.py`. Write the notes the way real nurses write: abbreviations, times as four digits, family at the bedside, a little life story. Invent every name and number, and use the 555-01xx phone numbers that are reserved for fiction.

```python
# notes.py: fictional notes for practice. Every name, number and address is invented.
NOTES = [
    """0715 RN note. Pt Maria Delgado, 67F, MRN 00482913, admitted 03/14/2026 with CAP.
Daughter Rosa Delgado at bedside, phone (718) 555-0142. Lives at 42 Linden Street, Brooklyn.
Roommate is 93 years old. Pt states she slept poorly. Dr. Okafor aware. Plan: recheck temp 1100.""",

    """Night shift. James Whitaker (MRN 00517736) c/o chest pain at 0230, ECG done.
Wife Ellen called from 917-555-0199 at 0300. Pt is a retired teacher from Queens.
Discharge planned 3/16/26. Son Marcus will drive him home to 18 Ocean Avenue.""",

    """Mrs. Hyacinth Baptiste, 91 y/o, MRN 00611248, fall risk. Seen by PT Kwame Mensah 3/15.
Grandson Andre (646) 555-0107 asks for updates. BP 142/88. Pt tells me she grew up in
Port of Spain and misses her church on Nostrand Avenue. Born 06/02/1935.""",
]
```

Before you run anything, take your pencil and circle every identifier in these three notes. Count them. I found 27. We will need that list later.

## Step 3: Run a First Pass and Read the Mistakes

```python
# first_pass.py
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from notes import NOTES

analyzer = AnalyzerEngine()          # loads en_core_web_lg by default
anonymizer = AnonymizerEngine()

note = NOTES[0]
results = analyzer.analyze(text=note, language="en")
for r in sorted(results, key=lambda r: r.start):
    print(f"{r.entity_type:18} {note[r.start:r.end]!r:28} {r.score:.2f}")

print(anonymizer.anonymize(text=note, analyzer_results=results).text)
```

Here is what came back for the first note, shortened:

```text
DATE_TIME          '0715'                       0.85
PERSON             'Maria Delgado'              0.85
DATE_TIME          '67F'                        0.85
US_BANK_NUMBER     '00482913'                   0.05
DATE_TIME          '03/14/2026'                 0.60
ORGANIZATION       'CAP'                        0.85
PERSON             'Daughter Rosa Delgado'      0.85
PHONE_NUMBER       '(718) 555-0142'             0.75
LOCATION           'Brooklyn'                   0.85
LOCATION           'Roommate'                   0.85
DATE_TIME          '93 years old'               0.85
PERSON             'Okafor'                     0.85
DATE_TIME          '1100'                       0.85
```

And the masked note:

```text
<DATE_TIME> RN note. Pt <PERSON>, <DATE_TIME>, MRN <US_BANK_NUMBER>, admitted <DATE_TIME> with <ORGANIZATION>.
<PERSON> at bedside, phone <PHONE_NUMBER>. Lives at 42 Linden Street, <LOCATION>.
<LOCATION> is <DATE_TIME>. Pt states she slept poorly. Dr. <PERSON> aware. Plan: recheck temp <DATE_TIME>.
```

Read it slowly, the way you would read a handover. What went wrong?

- **Missed:** the street address is still there in plain sight; there is no street recogniser for this text.
- **Caught by accident:** the MRN was masked only because a bank-account recogniser guessed at it with a score of 0.05. Set any sensible score threshold and it leaks. Presidio knows nothing about your hospital's MRN format.
- **Over-masked:** "CAP" (community-acquired pneumonia) became an organisation, so the diagnosis is gone. "Roommate" became a place. The clock times 0715 and 1100 became dates. "67F" became a date too.
- **Right for the wrong reason:** "93 years old" was masked, but as a date. Luck, not design.

Over-masking feels safe, but ask yourself who will use this data. A researcher studying pneumonia needs "CAP". A note where every time and every age is gone may be useless. Good de-identification protects the person and keeps the care story.

## Step 4: Teach Presidio Your Local Formats

Presidio lets you add your own recognisers. A `PatternRecognizer` is a regular expression with a starting score, and optional **context words** that raise the score when they appear nearby. Put the set-up in `deid.py` so every script shares it.

```python
# deid.py
import re
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_analyzer.nlp_engine import NlpEngineProvider

def build_analyzer(model="en_core_web_lg", custom=True):
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": model}],
    })
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(),
                              supported_languages=["en"])

    # 1. Our hospital's MRNs: exactly 8 digits, boosted when "MRN" is nearby.
    mrn = PatternRecognizer(
        supported_entity="MRN",
        patterns=[Pattern("mrn_8_digits", r"\b\d{8}\b", 0.6)],
        context=["mrn", "medical record", "chart"],
    )
    # 2. Ages of 90 and over, written the way nurses write them.
    age = PatternRecognizer(
        supported_entity="AGE_OVER_89",
        patterns=[Pattern("age_90_plus",
                          r"\b(?:9\d|1[01]\d)\s*(?:years?[\s-]old|y/?o)\b", 0.95)],
    )
    # 3. Streets: an optional house number, one to three capitalised words, a street word.
    street = PatternRecognizer(
        supported_entity="STREET_ADDRESS",
        patterns=[Pattern("street",
                          r"\b(?:\d{1,5}\s+)?(?:[A-Z][a-z]+\s){1,3}"
                          r"(?:Street|St|Avenue|Ave|Road|Rd|Place|Pl)\b", 0.6)],
        global_regex_flags=re.MULTILINE,       # case matters here: no IGNORECASE
    )
    if custom:
        for r in (mrn, age, street):
            analyzer.registry.add_recognizer(r)
    return analyzer

ENTITIES = ["PERSON", "DATE_TIME", "PHONE_NUMBER", "EMAIL_ADDRESS", "LOCATION", "NRP",
            "ORGANIZATION", "US_SSN", "MRN", "AGE_OVER_89", "STREET_ADDRESS"]
ALLOW = ["CAP", "RN", "Pt", "PT", "ECG", "BP", "Roommate"]

def find_phi(analyzer, text):
    return analyzer.analyze(text=text, language="en", entities=ENTITIES,
                            score_threshold=0.4, allow_list=ALLOW)
```

A few decisions here are worth talking through.

### Why Give the MRN Pattern a Score of 0.6?

When two findings overlap, the anonymizer keeps the one with the higher score. My first try gave the MRN pattern 0.3 and relied on the word "MRN" to lift it. The spaCy model was calling some 8-digit numbers dates at 0.85, so the dates won and MRNs came out as `<DATE>` tags. Starting at 0.6 and letting context push it higher fixed that. When a result surprises you, print the scores.

### Why Turn Off IGNORECASE?

Presidio compiles patterns case-insensitively by default. For a street pattern built on capital letters, that meant "church on Nostrand Avenue" was swallowed whole, because lowercase "church" and "on" counted as capitalised words. Passing `global_regex_flags=re.MULTILINE` without `re.IGNORECASE` keeps the capitals meaningful.

### What Does the Allow List Do?

`allow_list` tells the analyzer never to flag those exact strings. Clinical abbreviations are the obvious candidates. Keep it short and review it with a clinician: every word on it is a word that will never be masked, even if one day a patient is called Cap.

### Should You Filter Entity Types?

Passing `entities=` keeps the analyzer to the types you care about. I kept `ORGANIZATION` and `NRP` (nationalities, religious and political groups) on purpose. When I left them out, "Son Marcus" and "Queens" slipped through, because the small model had labelled them as organisations. A wrong label still hides a name. A missing type hides nothing.

## Step 5: Choose How to Replace What You Find

Finding is half the job. What you put in its place decides how useful the data stays. Ask: who will read this, and what do they need to keep?

| Strategy | Example result | Keeps | Use when |
|---|---|---|---|
| Redact | "Pt , 67F" | nothing | text will only be counted or searched |
| Type tag | "Pt <PERSON>" | the kind of thing removed | most research and model training |
| Consistent study code | "Pt PERSON-0AD1AD" | who is who across notes | following one patient's story |
| Date shifting | 03/14/2026 to 01/24/2026 | gaps between events | length of stay, time to readmission |
| Generalise | "93 years old" to "90 or older" | a safe range | ages over 89, three-digit ZIP |

Here is a script that combines them. Pay attention to how the study codes are made.

```python
# replace.py
import re, secrets
from datetime import datetime, timedelta
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from deid import build_analyzer, find_phi
from notes import NOTES

shifts = {}                               # MRN -> secret shift in days; keep it with the lookup
lookup = {}                               # real value -> study code; store it locked away

def study_code(prefix):
    def make(text):
        key = re.sub(r"^(mr|mrs|ms|dr|daughter|son|wife|husband)\.?\s+", "",
                     text.strip(), flags=re.I).lower()
        if key not in lookup:
            lookup[key] = f"{prefix}-{secrets.token_hex(3).upper()}"
        return lookup[key]
    return make

def shift_date(text):
    if re.fullmatch(r"\d{4}", text):              # clock times like 0715
        return text
    if re.fullmatch(r"\d{1,3}\s?[MF]", text):     # "67F" is an age and sex, not a date
        return text
    for fmt in ("%m/%d/%Y", "%m/%d/%y"):
        try:
            d = datetime.strptime(text, fmt) - timedelta(days=SHIFT_DAYS)
            return d.strftime("%m/%d/%Y")
        except ValueError:
            pass
    return "<DATE>"                               # anything we cannot parse: remove it

OPERATORS = {
    "DEFAULT": OperatorConfig("replace"),                  # <ENTITY_TYPE> tags
    "PERSON": OperatorConfig("custom", {"lambda": study_code("PERSON")}),
    "MRN": OperatorConfig("custom", {"lambda": study_code("PT")}),
    "DATE_TIME": OperatorConfig("custom", {"lambda": shift_date}),
    "AGE_OVER_89": OperatorConfig("replace", {"new_value": "90 or older"}),
    "US_SSN": OperatorConfig("redact"),
}

analyzer = build_analyzer()
anonymizer = AnonymizerEngine()
for note in NOTES:
    mrn = re.search(r"\b\d{8}\b", note).group()          # one patient per note here
    SHIFT_DAYS = shifts.setdefault(mrn, secrets.randbelow(60) + 1)
    results = find_phi(analyzer, note)
    print(anonymizer.anonymize(text=note, analyzer_results=results,
                               operators=OPERATORS).text, "\n")
```

The first note now reads:

```text
0715 RN note. Pt PERSON-0AD1AD, 67F, MRN PT-7BAE02, admitted 01/24/2026 with CAP.
PERSON-D103BF at bedside, phone <PHONE_NUMBER>. Lives at <STREET_ADDRESS>, <LOCATION>.
Roommate is 90 or older. Pt states she slept poorly. Dr. PERSON-A96265 aware. Plan: recheck temp 1100.
```

The diagnosis, the times and the care story survived. The person did not.

### Why Random Codes and Not a Hash of the MRN?

It is tempting to hash the MRN with SHA-256 and call it anonymous. But MRNs are short numbers. Anyone with the hash function can hash every possible 8-digit number in minutes and build a reverse table. Safe Harbor also says a re-identification code must not be derived from the person's information. A random code plus a lookup table kept separately, under lock, by someone outside the research team, is the safer pattern. Presidio's built-in `hash` operator is fine for other jobs, but not this one.

### What About Date Shifting and Safe Harbor?

Strict Safe Harbor removes every element of a date except the year, so shifted dates do not qualify on their own. Shifting is common because it keeps intervals ("discharged two days after admission"), and teams usually justify it through expert determination. Use one shift per patient across all their notes, or the intervals break; the script keys the shift on the MRN, so a patient's next note gets the same one. And notice the fallback: anything the function cannot parse, like "3/15" without a year, is removed rather than guessed.

## Step 6: Measure What Slipped Through

This is the human check, and it is the step that turns a script into something you can defend. Remember the 27 identifiers you circled? Write them down as data.

```python
# evaluate.py
import sys
from collections import Counter
from deid import build_analyzer, find_phi
from notes import NOTES

# What a careful human found in each note: (type, exact text).
GOLD = [
    [("PERSON", "Maria Delgado"), ("MRN", "00482913"), ("DATE", "03/14/2026"),
     ("PERSON", "Rosa Delgado"), ("PHONE", "(718) 555-0142"),
     ("ADDRESS", "42 Linden Street"), ("ADDRESS", "Brooklyn"),
     ("AGE_90+", "93 years old"), ("PERSON", "Okafor")],
    [("PERSON", "James Whitaker"), ("MRN", "00517736"), ("PERSON", "Ellen"),
     ("PHONE", "917-555-0199"), ("ADDRESS", "Queens"), ("DATE", "3/16/26"),
     ("PERSON", "Marcus"), ("ADDRESS", "18 Ocean Avenue")],
    [("PERSON", "Hyacinth Baptiste"), ("AGE_90+", "91 y/o"), ("MRN", "00611248"),
     ("PERSON", "Kwame Mensah"), ("DATE", "3/15"), ("PERSON", "Andre"),
     ("PHONE", "(646) 555-0107"), ("ADDRESS", "Port of Spain"),
     ("ADDRESS", "Nostrand Avenue"), ("DATE", "06/02/1935")],
]

analyzer = build_analyzer(custom="--plain" not in sys.argv)
found, total, missed = Counter(), Counter(), []
for note, gold in zip(NOTES, GOLD):
    preds = find_phi(analyzer, note)
    for label, span in gold:
        start = note.index(span)
        end = start + len(span)
        total[label] += 1
        # Caught if any prediction overlaps it, whatever type it was given.
        if any(p.start < end and start < p.end for p in preds):
            found[label] += 1
        else:
            missed.append((label, span))

for label in total:
    print(f"{label:8} {found[label]:>2}/{total[label]:<2} recall {found[label]/total[label]:.2f}")
print(f"ALL      {sum(found.values())}/{sum(total.values())}")
print("Missed:", missed)
```

Why recall and not accuracy? Recall answers the question a patient would ask: of everything that pointed to me, how much did you remove? A missed name is a leak. An extra mask is an annoyance. We count a gold identifier as caught if any finding overlaps it, whatever type it was given, because for privacy the label matters less than the hiding.

Run it twice, without and with the custom rules:

```bash
python evaluate.py --plain
python evaluate.py
```

| Entity | Without custom rules | With custom rules |
|---|---|---|
| PERSON | 9/9 (1.00) | 9/9 (1.00) |
| MRN | 2/3 (0.67) | 3/3 (1.00) |
| DATE | 4/4 (1.00) | 4/4 (1.00) |
| PHONE | 3/3 (1.00) | 3/3 (1.00) |
| ADDRESS | 3/6 (0.50) | 6/6 (1.00) |
| AGE 90+ | 1/2 (0.50) | 2/2 (1.00) |
| **All** | **22/27** | **27/27** |

Before you celebrate, a question. I wrote those rules while looking at these exact notes. What does 27 out of 27 really tell us?

It tells us the rules fit the notes they were written for. Here is a fresh note the rules have never seen:

```text
Pt Desmond Clarke, ninety-two, old chart # A-77120. Nephew emails dclarke.family@example.com.
Pt says "call me Dez". Lives in Apt 4B above the bakery on Church Ave. Admitted Christmas Eve.
```

Presidio caught the name, the email, "Apt 4B", "Church Ave" and "Christmas Eve". It missed "ninety-two" (an age over 89, written as words), "A-77120" (an old chart number in a different format) and "Dez" (a nickname). Three leaks in one short note, each one a real pattern from real wards.

### How to Run the Human Check for Real

- **Hold out a test set.** Write rules on one set of notes; measure on another that nobody looked at while writing them.
- **Sample by note type.** Nursing notes, discharge summaries, social work notes and pathology reports each hide identifiers differently. Sample each.
- **Use two labellers.** Have two people label the same 50 notes and compare. Where they disagree, your guideline is unclear.
- **Report recall per entity type, with counts.** "Names 412/415" is honest. "99% overall" hides a 60% recall on addresses.
- **Read every miss.** Each one is a new rule, a new allow-list question, or a reason to keep a human reviewer in the loop.
- **Size the sample to the stakes.** Three notes teach the method. A release decision needs hundreds of notes and a reviewer who knows the wards.

## Re-identification: The Risk That Stays

Even a perfect identifier filter leaves a note full of **quasi-identifiers**: details that are harmless alone and identifying together. "Retired teacher", "grew up in Port of Spain", "church on Nostrand Avenue", "fall on Christmas Eve". Combine three of those with a ward and a year and you may have one person.

So ask, for every release: who will receive this, what else could they link it to, and what would happen to the patient if they did?

→ **Generalise rare details.** "Grew up in the Caribbean" may serve the research as well as a city name.

→ **Remove what the study does not need.** If the question is about falls, the church can go.

→ **Watch small numbers.** A rare diagnosis on a small ward is identifying by itself.

→ **Control who sees it.** A data use agreement and a secure research environment reduce risk in a way no regex can.

## When to Keep the Data Inside the Organisation

Before sending notes anywhere, even "just to test" a cloud tool or a chatbot, ask:

- **Is the processing happening inside our walls?** Presidio runs locally. Raw notes never need to leave your machine to be de-identified. That is a big reason to use it.
- **Does the vendor have a business associate agreement** (or your country's equivalent) and approval from your privacy office? If not, raw notes do not go there. Ever.
- **Does the receiver need free text at all?** Often structured fields, or a model trained inside the organisation, answer the question without releasing a single sentence.
- **Who keeps the lookup table?** It is the key to everyone's identity. It stays inside, with access logged.

## Common Mistakes

→ **Trusting the default model.** Presidio's defaults are a starting point. They do not know your MRN format, your abbreviations or your street names.

→ **Measuring on the notes you tuned on.** You will always look perfect. Hold out a test set.

→ **Only counting the patient.** Safe Harbor covers relatives, employers and household members too. "Daughter Rosa" is an identifier.

→ **Hashing short IDs.** A hashed MRN can be reversed by brute force. Use random codes and a separate lookup table.

→ **Masking the medicine.** Turning "CAP" into an organisation removes the diagnosis and protects no one.

→ **Forgetting new formats.** A system upgrade changes the MRN format, and your old regex silently stops matching. Re-run the evaluation after every change upstream.

→ **Calling it done without a human.** Automated de-identification reduces risk. It does not remove it.

## Your De-identification Checklist

- [ ] Practised on fictional notes only
- [ ] Listed the identifiers that matter for your country and your release route
- [ ] Added recognisers for local MRN, account and ID formats
- [ ] Added an age-over-89 rule, in digits and in words
- [ ] Reviewed the allow list with a clinician
- [ ] Chose a replacement strategy for each entity type, with a reason
- [ ] Used random study codes, with the lookup table stored separately
- [ ] Used one date shift per patient, or removed dates
- [ ] Hand-labelled a held-out sample with two labellers
- [ ] Reported recall per entity type, with counts
- [ ] Read every miss and fixed or documented it
- [ ] Reviewed quasi-identifiers and small numbers
- [ ] Got sign-off from your privacy officer before anything left the building

## What to Do Next

Write twenty more fictional notes in the styles your organisation really uses, and hand-label them before you look at Presidio's output. Add a recogniser for ages written as words, and one for your old chart number format. Try `en_core_web_lg` against `en_core_web_sm` and compare the recall tables; let the numbers, not the model size, make the choice. Then sit down with a nurse and your privacy officer, show them the misses, and ask what you have not thought of. They will know.

When you are tired of labelling, and you will be, remember why you are doing it. Behind every data point is a person. Somewhere there is a Mrs Baptiste who told a nurse about her church because she trusted her. Our job is to keep that trust, even when the note travels a long way from the bedside.
