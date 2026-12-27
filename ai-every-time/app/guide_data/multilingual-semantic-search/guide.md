## Introduction to Multilingual Semantic Search

A woman in Kandy types a question in Sinhala: when does the Jaffna bus leave? The answer exists. It sits on a notice board written in Tamil, at the bus stand in Jaffna. A normal search box will never connect the two, because the words share no letters at all. On our island this happens every day, with bus notices, clinic leaflets, council announcements and shop signs written in one language and needed by people who read another.

Semantic search fixes this. Instead of matching letters, it turns every sentence into a list of numbers that stands for its meaning, and then finds the stored sentences whose numbers sit closest to the question. With the right model, a Sinhala question and a Tamil notice that mean the same thing land close together, even though they look nothing alike.

In this guide we build that tool, one small step at a time, in about 60 lines of Python. We will use ordinary sentences from the island: bus timetable notices and clinic questions. By the end you will have a search that works across Tamil, Sinhala and English, a way to measure whether it is any good, and a list of the usual failures with their fixes.

### Who This Guide Is for

This guide is for beginners who know a little Python: loops, lists and functions. You might be a student, a developer at a council or an NGO, or someone who runs a website in more than one language. You do not need any background in machine learning. If you can run a script from a terminal, you can follow every step.

### Prerequisites and Environment

→ Python 3.10 or newer. The current sentence-transformers release (6.3.0 at the time of writing) needs at least 3.10.
→ About 3 GB of free disk space. PyTorch is large, and the model file we use is close to 1.9 GB.
→ An internet connection the first time you load the model. After that it is cached on your computer and works offline.
→ A text editor that saves files as UTF-8. Every modern editor does this by default.

Create a project folder and a virtual environment, then install the two libraries:

```bash
mkdir island-search
cd island-search
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install sentence-transformers numpy
```

### The Core Outcome

You will finish with three files: `corpus.py` (the sentences we search), `search.py` (the search tool) and `evaluate.py` (a small test that scores the tool). Small steps, every day.

## 1. Keyword Search Versus Meaning Search

Before we write any code, let us see the problem clearly. Here are three sentences that say the same thing:

| Language | Sentence |
| --- | --- |
| English | The bus to Jaffna leaves at 6 a.m. every day. |
| Tamil | யாழ்ப்பாணம் செல்லும் பேருந்து தினமும் காலை 6 மணிக்குப் புறப்படும். |
| Sinhala | යාපනයට යන බස් රථය දිනපතා උදේ 6ට පිටත් වේ. |

A keyword search compares letters. The only thing these three sentences share is the number 6, so a keyword search for "Jaffna bus" finds the English sentence and nothing else.

### How Meaning Search Works

A meaning search has two parts:

→ **An embedding model.** It reads a sentence and returns a vector: a fixed-length list of numbers. A multilingual model has been trained so that sentences with the same meaning get vectors that point in nearly the same direction, whatever the language.
→ **A similarity score.** To compare two vectors we use cosine similarity, a number that is close to 1 when two vectors point the same way and much lower, often near 0, when the sentences are unrelated.

To search, we turn every stored sentence into a vector once, turn the question into a vector, and return the stored sentences with the highest scores. That is the whole idea. If you want to see the arithmetic behind cosine similarity worked by hand, read [The Maths of Embeddings](/guides/the-maths-of-embeddings-dot-products-cosine-similarity-and-distance-worked-by) first.

### Why the Choice of Model Matters

Not every "multilingual" model covers our languages. This is the first mistake most people make. For example, the popular `paraphrase-multilingual-MiniLM-L12-v2` model lists about 50 languages on its model card, and neither Tamil nor Sinhala is among them. It will still return numbers for a Tamil sentence, but those numbers are not trustworthy.

Always open the model card on Hugging Face and look at the language list before you start. Two models that do list both `ta` (Tamil) and `si` (Sinhala):

| Model | Vector size | Notes |
| --- | --- | --- |
| `sentence-transformers/LaBSE` | 768 | Built to match translated sentences across 109 languages. No special prefixes. Large download (about 1.9 GB). |
| `intfloat/multilingual-e5-small` | 384 | Smaller and faster. Needs the prefixes `query: ` and `passage: ` on every text. Its card warns that low-resource languages may see lower quality. |

We will use LaBSE, because it was trained for exactly our job: finding the same meaning in another language. In Section 8 I show how to swap in the smaller model.

## 2. Install and Load the Model

### Step 1: Load LaBSE

Create `search.py` and start with these lines:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/LaBSE")

print("Vector size:", model.get_embedding_dimension())
print("Longest input (tokens):", model.max_seq_length)
```

Run it with `python search.py`. The first run downloads the model, so be patient. You should see a vector size of 768 and a longest input of 256 tokens. Anything longer than 256 tokens is cut off, so we will keep each stored text to one notice or one answer.

### Step 2: Encode One Sentence

Let us look at a vector before we trust it:

```python
vector = model.encode("The clinic is closed on Sundays.")

print(vector.shape)   # (768,)
print(vector[:5])     # the first five of 768 numbers
```

The numbers themselves mean nothing to a human. Only the comparison between two vectors is meaningful, which is what we do next.

### Step 3: Compare Three Languages

```python
from sentence_transformers import util

sentences = [
    "The bus to Jaffna leaves at 6 a.m. every day.",
    "யாழ்ப்பாணம் செல்லும் பேருந்து தினமும் காலை 6 மணிக்குப் புறப்படும்.",
    "යාපනයට යන බස් රථය දිනපතා උදේ 6ට පිටත් වේ.",
    "The clinic is closed on Sundays.",
]

vectors = model.encode(sentences, normalize_embeddings=True)
scores = util.cos_sim(vectors, vectors)
print(scores)
```

Read the printed table row by row. The three bus sentences should score clearly higher with each other than any of them scores with the clinic sentence. If they do, the model understands all three languages well enough for our search. If they do not, stop here and check the model name: no amount of later code fixes a model that does not know the language.

## 3. Build a Small Corpus

A **corpus** is simply the collection of texts you want to search. Ours is eleven short entries: bus notices and clinic answers, in all three languages. Create `corpus.py`:

```python
CORPUS = [
    # Bus timetable notices
    "The bus to Jaffna leaves at 6 a.m. every day.",
    "யாழ்ப்பாணம் செல்லும் பேருந்து தினமும் காலை 6 மணிக்குப் புறப்படும்.",
    "යාපනයට යන බස් රථය දිනපතා උදේ 6ට පිටත් වේ.",
    "කොළඹ සිට මහනුවරට බස් රථ සෑම පැයකටම වරක් ධාවනය වේ.",
    "Night buses to Colombo leave from platform 3 after 9 p.m.",
    "பேருந்து அட்டவணை பண்டிகை நாட்களில் மாறலாம்.",
    # Clinic questions and answers
    "The clinic is closed on Sundays.",
    "සායනය ඉරිදා දිනවල වසා ඇත.",
    "குழந்தைகளுக்கான தடுப்பூசி செவ்வாய்க்கிழமை காலையில் வழங்கப்படும்.",
    "Bring your clinic book and identity card to every visit.",
    "ඖෂධ ලබා ගැනීමට පෙර ඔබේ නම ලියාපදිංචි කරන්න.",
]
```

The first three entries are the Jaffna bus notice from Section 1, once in each language. In English, the other Sinhala and Tamil entries say: buses from Colombo to Kandy run once every hour; the bus timetable may change on festival days; the clinic is closed on Sundays; vaccination for children is given on Tuesday mornings; register your name before collecting medicine.

The Tamil and Sinhala sentences here are simple examples to learn with. For a real service, ask a native speaker of each language to check your texts, and use the exact wording from the real notices.

### Keep a Record for Each Entry

In a real tool you also want to know where each text came from. Keep a parallel list of records so the search can show a source and a language:

```python
RECORDS = [
    {"id": 0, "lang": "en", "source": "Jaffna bus stand"},
    {"id": 1, "lang": "ta", "source": "Jaffna bus stand"},
    {"id": 2, "lang": "si", "source": "Jaffna bus stand"},
    {"id": 3, "lang": "si", "source": "Colombo bus stand"},
    {"id": 4, "lang": "en", "source": "Colombo bus stand"},
    {"id": 5, "lang": "ta", "source": "Jaffna bus stand"},
    {"id": 6, "lang": "en", "source": "Clinic FAQ"},
    {"id": 7, "lang": "si", "source": "Clinic FAQ"},
    {"id": 8, "lang": "ta", "source": "Clinic FAQ"},
    {"id": 9, "lang": "en", "source": "Clinic FAQ"},
    {"id": 10, "lang": "si", "source": "Clinic FAQ"},
]
```

## 4. Normalise the Text First

This step looks boring, and it is the one that saves you the most trouble. Tamil and Sinhala text can be typed in more than one way that looks identical on screen but is different underneath.

### Problem 1: Two Ways to Type the Same Letter

In Tamil, the letter கொ (ko) can be stored as one vowel sign, or as two separate signs (ெ and ா) placed around the consonant. Sinhala has the same issue with signs such as ේ. Both versions look the same, but Python sees different text:

```python
import unicodedata

a = "\u0b95\u0bc6\u0bbe"   # க + ெ + ா  (typed as two signs)
b = "\u0b95\u0bca"         # க + ொ      (one sign)

print(a == b)                                  # False
print(unicodedata.normalize("NFC", a) == b)    # True
```

**NFC normalisation** rewrites text into one standard form. Apply it to everything, both the corpus and every query.

### Problem 2: Invisible Joiners in Sinhala

Sinhala uses an invisible character, the zero-width joiner (U+200D), to build joined letter shapes such as the yansaya in ව්‍යාපාරය (business). Some keyboards add it and some do not, and copy-pasting from PDFs and websites often adds stray zero-width spaces too. For search, the safest choice is to remove these invisible characters from the copy you encode, while keeping the original text for display.

### Step 4: Write a Normalise Function

Add this to `search.py`:

```python
import re
import unicodedata

INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)

def normalise(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(INVISIBLE)          # zero-width space, joiners, BOM
    text = re.sub(r"\s+", " ", text).strip()  # one space between words
    return text
```

The golden rule: **whatever you do to the corpus, do exactly the same to the query.** A search that cleans one side and not the other fails in ways that are very hard to spot.

## 5. Encode the Corpus

### Step 5: Turn Every Entry into a Vector

```python
from corpus import CORPUS, RECORDS

clean_corpus = [normalise(t) for t in CORPUS]

corpus_vectors = model.encode(
    clean_corpus,
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True,
)

print(corpus_vectors.shape)   # (11, 768)
```

Two settings matter here:

→ `normalize_embeddings=True` scales every vector to length 1. After that, cosine similarity is just a dot product, which makes later steps faster and simpler.
→ `batch_size=32` encodes 32 sentences at a time. On a laptop without a graphics card, a smaller batch uses less memory; a larger one can be faster if you have the memory.

You encode the corpus once. Questions arrive many times, so the slow part is done ahead of time.

## 6. Search with Cosine Similarity

### Step 6: Your First Search Function

sentence-transformers includes a helper, `util.semantic_search`, that compares query vectors with corpus vectors and returns the best matches for each query, sorted by score:

```python
from sentence_transformers import util

def search(query: str, top_k: int = 3):
    query_vector = model.encode(normalise(query), normalize_embeddings=True)
    hits = util.semantic_search(query_vector, corpus_vectors, top_k=top_k)[0]
    for hit in hits:
        i = hit["corpus_id"]
        print(f'{hit["score"]:.3f}  [{RECORDS[i]["lang"]}]  {CORPUS[i]}')
```

`semantic_search` returns one list per query. Each item is a dictionary with `corpus_id` (the position in your corpus) and `score` (the cosine similarity). We search one query at a time, so we take the first list with `[0]`.

### Step 7: Ask in English

```python
search("When does the Jaffna bus leave?")
```

The three Jaffna bus notices, in English, Tamil and Sinhala, should fill the top three places. The exact scores depend on the model and your text, so look at the order rather than the numbers.

## 7. Queries Across Languages

This is the moment the whole tool exists for.

### Step 8: Ask in Sinhala, Find Tamil

```python
search("යාපනය බස් එක පිටත් වෙන්නේ කීයටද?")
```

The question means "What time does the Jaffna bus leave?" in everyday spoken Sinhala. It shares no letters with the Tamil notice, yet all three Jaffna notices should rank at the top, the Tamil one included. If the Sinhala notice comes first and the Tamil one is missing, that is a sign the model is matching letters, not meaning.

### Step 9: Ask in Tamil, Find Sinhala

```python
search("ஞாயிற்றுக்கிழமை கிளினிக் திறந்திருக்குமா?")
```

This asks "Will the clinic be open on Sunday?" Both clinic answers, the English sentence and the Sinhala one, should rank highest.

### Step 10: Filter by Language When You Need To

Sometimes a reader wants answers in their own language only. Search more widely, then filter:

```python
def search_in(query: str, lang: str, top_k: int = 3):
    query_vector = model.encode(normalise(query), normalize_embeddings=True)
    hits = util.semantic_search(query_vector, corpus_vectors, top_k=len(CORPUS))[0]
    hits = [h for h in hits if RECORDS[h["corpus_id"]]["lang"] == lang][:top_k]
    return [(round(h["score"], 3), CORPUS[h["corpus_id"]]) for h in hits]

print(search_in("Is the clinic open on Sunday?", lang="ta"))
```

For a large corpus, keep a separate set of vectors per language instead of searching everything and throwing most of it away.

## 8. Measure Quality with 20 Labelled Queries

"It looks right" is not a test. Before you put a search in front of people, measure it. The simplest useful measure is **hit@3**: for what share of questions does at least one correct answer appear in the top three results?

### Step 11: Write Your Test Questions

Write 20 questions the way real people would ask them, in all three languages, and note which corpus entries are correct answers. Create `evaluate.py`:

```python
TESTS = [
    # (question, ids of the correct corpus entries)
    ("When does the Jaffna bus leave?", {0, 1, 2}),
    ("யாழ்ப்பாணம் பஸ் எத்தனை மணிக்கு?", {0, 1, 2}),
    ("යාපනය බස් එක පිටත් වෙන්නේ කීයටද?", {0, 1, 2}),
    ("yaalpaanam bus eppo?", {0, 1, 2}),                 # Tamil in Latin letters
    ("Is the clinic open on Sunday?", {6, 7}),
    ("ஞாயிற்றுக்கிழமை கிளினிக் திறந்திருக்குமா?", {6, 7}),
    ("Clinic Sunday open-aa?", {6, 7}),                  # Tamil-English mix, spoken
    ("How often is the Colombo to Kandy bus?", {3}),
    ("Night bus Colombo?", {4}),                         # very short
    ("Does the timetable change on festival days?", {5}),
    ("What should I bring to the clinic?", {9}),
    ("When are children vaccinated?", {8}),
    ("குழந்தைக்கு தடுப்பூசி எப்போது?", {8}),
    # ... add your own until you have 20,
    # roughly a third in each language
]
```

Mix easy questions with hard ones: short questions, everyday spoken forms, Latin-letter typing and spelling slips, as the list above already does. A test set of only easy questions tells you nothing.

### Step 12: Score hit@3

```python
from search import model, corpus_vectors, normalise
from sentence_transformers import util

def hit_at_k(tests, model, vectors, k=3, prompt=None):
    hits = 0
    for query, correct in tests:
        q = model.encode(normalise(query), prompt=prompt, normalize_embeddings=True)
        top = util.semantic_search(q, vectors, top_k=k)[0]
        found = {h["corpus_id"] for h in top}
        if found & correct:
            hits += 1
        else:
            print("MISS:", query, "->", sorted(found))
    return hits / len(tests)

print(f"LaBSE hit@3 = {hit_at_k(TESTS, model, corpus_vectors):.0%}")
```

Wrap the corpus loading and encoding in `search.py` inside a function, or under `if __name__ == "__main__":` for the example searches, so that importing it does not run every search again.

The printed misses are the most valuable output. Read each one and ask why it failed. Keep the test file, and run it again after every change: a new model, a new cleaning rule, more corpus entries. If the score drops, undo the change.

### Step 13: Try the Smaller Model Fairly

To compare LaBSE with `intfloat/multilingual-e5-small`, remember that the E5 model expects a prefix on every text. sentence-transformers can add it for you with the `prompt` argument. Add this to the end of `evaluate.py`:

```python
from sentence_transformers import SentenceTransformer
from search import clean_corpus

small = SentenceTransformer("intfloat/multilingual-e5-small")
small_vectors = small.encode(clean_corpus, prompt="passage: ", normalize_embeddings=True)

print(f"E5-small hit@3 = {hit_at_k(TESTS, small, small_vectors, prompt='query: '):.0%}")
```

The same 20 tests now run on both models. Pick the model with the better hit@3 on your own questions, not the one with the better reputation.

## 9. Speed and Storage

### Step 14: Save the Vectors and Skip Re-encoding

Encoding is the slow part. Do it once, save the result, and load it when the program starts:

```python
import numpy as np

np.save("corpus_vectors.npy", corpus_vectors.astype(np.float32))

# later, in another run
corpus_vectors = np.load("corpus_vectors.npy")
```

Save the cleaned texts and records next to the vectors (a JSON file is fine), and re-encode everything if you change the model or the cleaning rules. Vectors from two different models cannot be mixed.

### Step 15: Search with Plain NumPy

Because every vector has length 1, cosine similarity is a dot product. For small and medium collections, NumPy alone is enough:

```python
def fast_search(query: str, top_k: int = 3):
    q = model.encode(normalise(query), normalize_embeddings=True)
    scores = corpus_vectors @ q
    best = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), CORPUS[i]) for i in best]
```

### How Much Space Do the Vectors Take?

Each number is a 32-bit float, which is 4 bytes:

| Model | Bytes per entry | 100,000 entries |
| --- | --- | --- |
| LaBSE (768 numbers) | 3,072 | about 307 MB |
| multilingual-e5-small (384 numbers) | 1,536 | about 154 MB |

### When to Add FAISS

FAISS is a library for fast similarity search over very large collections. Add it when you measure that the plain NumPy search is too slow or its vectors no longer fit comfortably in memory, not before. A simple starting point is an exact inner-product index, which gives the same answers as the NumPy code above:

```python
# pip install faiss-cpu
import faiss

index = faiss.IndexFlatIP(corpus_vectors.shape[1])
index.add(corpus_vectors)

q = model.encode(normalise("When does the Jaffna bus leave?"), normalize_embeddings=True)
scores, ids = index.search(q.reshape(1, -1), 3)   # FAISS wants a 2D array of queries
```

## 10. Common Failures and How to Fix Them

### Tamil or Sinhala Typed in Latin Letters

Many people type "yaalpaanam bus eppo?" instead of using Tamil script. The model sees different tokens and often misses. Fixes:

→ Add your test questions in Latin letters too, so you know how big the problem is.
→ For important entries, store a short Latin-letter version as an extra corpus entry that points to the same record.
→ Offer a keyboard hint in the search box for typing in Tamil and Sinhala script.

### Very Short Queries

A one-word query such as "bus" has very little meaning to work with, so every bus notice scores about the same. Fixes:

→ Show more results for short queries, or ask a follow-up question in the interface.
→ Combine meaning search with a simple keyword match on place names, so "Jaffna" always finds Jaffna.

### Mixed-Language Text

Real messages mix languages: a Tamil sentence with "clinic" and "OPD" in English. Multilingual models usually cope, but test it. Put mixed sentences into your 20 test questions, because that is how people actually type.

### Long Documents

Anything beyond 256 tokens is cut off by LaBSE. Split long leaflets into paragraphs or single questions and answers before encoding, and keep a record of which document each piece came from.

### Numbers, Times and Dates

Embeddings are weak at exact facts. "6 a.m." and "6 p.m." can look almost identical to the model. Always show the full original notice in the results, so the reader checks the exact time themselves.

## 11. Step-by-Step Implementation Checklist

→ Choose a model whose card lists both `ta` and `si`, and check it with three translated sentences.
→ Normalise every text with NFC and remove zero-width characters, for the corpus and every query.
→ Keep one record per entry: original text, cleaned text, language and source.
→ Encode the corpus once with `normalize_embeddings=True` and save the vectors with NumPy.
→ Write 20 labelled test questions in all three languages, including short, spoken and Latin-letter forms.
→ Measure hit@3, read every miss, and rerun the test after every change.
→ Show the original text and source in results, never only a score.
→ Add FAISS only when you have measured that plain NumPy is too slow.

## Key Takeaways

- Keyword search matches letters, so it cannot connect a Sinhala question with a Tamil notice. Meaning search compares vectors and can.
- Check the model card's language list first. Some popular multilingual models do not cover Tamil or Sinhala at all.
- Clean text the same way on both sides: NFC normalisation and removal of invisible characters.
- With normalised vectors, cosine similarity is a dot product, and NumPy is enough for small and medium collections.
- A 20-question hit@3 test turns "it looks right" into a number you can improve.

## Wrapping Up

You now have a search tool that understands three languages, a test that tells you how well it works, and a list of the failures you will meet in real use. Start small: take ten real notices from your own bus stand, clinic or office, write ten honest questions, and run the test today. Then add ten more tomorrow. Small steps, every day. If this guide helped you, share it with someone who builds services for readers of more than one language on the island.
