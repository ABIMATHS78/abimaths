## Introduction: Thirteen Tokens and Twenty-One

Picture a small team in Reykjavík building a chatbot for a public service. The prototype works well in English, so they switch it to Icelandic and send it to a hundred testers. At the end of the month the bill is far higher than their estimate, answers are cut short more often, and long documents no longer fit in a single request. Nothing in the code has changed. Only the language has. It is one of the most common surprises for anyone building AI in a small language.

The reason sits one layer below the model, in the **tokenizer**. A language model never sees letters or words. It sees tokens: pieces of text from a fixed vocabulary that the tokenizer learned before the model was trained. Here is the first sentence of Article 1 of the Universal Declaration of Human Rights, split by the `o200k_base` tokenizer:

```text
English (13 tokens):
All | human | beings | are | born | free | and | equal | in | dignity | and | rights | .

Icelandic (21 tokens):
H | ver | maður | er | bor | inn | fr | já | ls | og | jafn | öðrum | að | vir | ð | ingu | og | rétt | ind | um | .
```

Every English word is one token. The Icelandic sentence says the same thing in the same number of words, but `frjáls` (free) becomes three pieces and `virðingu` (dignity) becomes three, one of them the single letter `ð`. With the older `cl100k_base` tokenizer the same Icelandic sentence takes 30 tokens. You pay per token, your context window is measured in tokens, and the model writes its answer one token at a time. So a language that needs more tokens costs more, fits less and arrives more slowly.

The number of tokens a tokenizer needs per word is called its **fertility**. In this guide you will measure it yourself, for English, Icelandic and your own language, with a short Python script and free tokenizers. Then you will turn the numbers into money, context and time, and decide what to do about them.

### Who This Guide Is for

This guide is for developers, product people, translators and curious learners who work with a language other than English and want to know what that means for an AI project before they pay for it. If you can install a Python package and run a script from a terminal, you can follow every step. You do not need any background in machine learning.

### What You Need

- Python 3.10 or newer and a terminal.
- About 300 MB of free disk space for the packages and tokenizer files.
- The same text in English and in the languages you care about. I show you where to get it below.
- About an hour for the first run, and a few minutes for every run after that.

By the end you will have a reusable script, a results table for your languages, and a short list of decisions it should change.

## Tokens in Two Minutes

Most tokenizers in today's language models use a method called **byte-pair encoding (BPE)**, or a close relative. Training one works like this:

1. Start with the smallest pieces: single bytes or characters.
2. Count which pair of neighbouring pieces appears most often in a huge pile of training text.
3. Merge that pair into a new piece and add it to the vocabulary.
4. Repeat until the vocabulary reaches its target size, often 100,000 to 250,000 pieces.

The result depends entirely on the training text. If most of it is English, the common English words win the merges early and become single tokens: ` human`, ` dignity`, ` rights`. Icelandic words appear rarely, so few of them earn a merge. They are left in fragments, and letters such as `ð` and `þ` may stay on their own. Nobody designed it to be unfair. The tokenizer simply learned what it saw most.

Researchers have measured this gap. Petrov and colleagues, in "Language Model Tokenizers Introduce Unfairness Between Languages" (NeurIPS 2023), found that the same text in different languages can need up to 15 times as many tokens with some tokenizers.

### Two Numbers to Measure

- **Fertility: tokens per word.** Count the tokens, divide by the number of words. English with a modern tokenizer sits a little above 1.
- **Characters per token.** Count the characters, divide by the tokens. Higher means each token carries more text.

Fertility has a weakness. Languages pack meaning into words differently: Finnish and Icelandic glue endings onto words, so they need fewer, longer words for the same message. That is why I add a third number.

- **Premium against English.** Take a parallel text, the same content in each language, and divide the tokens for your language by the tokens for English. A premium of 1.6 means the same message costs 60 percent more. This is the number to use for budgets.

## Step 1: Get the Same Text in Several Languages

You need parallel text: the same content, translated by people, in every language you want to compare. Two good sources:

- **The Universal Declaration of Human Rights.** It is the most translated document in the world, with more than 500 translations collected by the UN human rights office on its website. It is short, about 1,750 words in English, and formal, which makes it a fair first test. I used it for the results below.
- **FLORES+.** About 2,000 sentences (a dev and a devtest split) professionally translated into some 200 languages, maintained on Hugging Face. It is gated, so you accept its terms on the dataset page and log in before downloading; the guide [Is the Translation Any Good?](/guides/is-the-translation-any-good-evaluating-machine-translation-for-a-low-resource) shows how to load it.

Save each language as a plain UTF-8 text file in a folder called `texts`, named with a short language code:

```text
texts/
  eng.txt
  isl.txt
  spa.txt
  ...
```

Three rules make the comparison fair:

1. **Same content in every file.** Remove headers, notes or introductions that exist in only one translation. My Hindi copy had a two-line preface the others lacked, so I deleted it.
2. **Plain text only.** No HTML tags, page numbers or footnote markers.
3. **Modern, real spelling.** My Icelandic copy uses the older spelling with `z` (`samvizku`), which was dropped in the 1970s. Here it changed the count by only five tokens, but check that your text looks like what your users type.

Later, add a page of your own real text, such as a customer email or a support answer. That is the number that matters for your project.

## Step 2: Install the Tokenizers

Create a virtual environment and install two packages:

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install tiktoken transformers
```

`tiktoken` contains OpenAI's tokenizers. `transformers` downloads the tokenizer of an open model from Hugging Face without downloading the model itself, so you need no GPU and no PyTorch. It prints a note that PyTorch was not found, and for XLM-R a warning that the text is longer than the model's maximum sequence length of 512. You can ignore both: you are only counting tokens, not running the model.

I measured four tokenizers, chosen to show the range:

| Name in the script | Where it comes from | Vocabulary | Why it is here |
|---|---|---|---|
| `cl100k_base` | tiktoken | about 100,000 | An older, English-heavy tokenizer still in wide use |
| `o200k_base` | tiktoken | about 200,000 | The newer tiktoken encoding, built for many languages |
| Qwen3 | `Qwen/Qwen3-0.6B` on Hugging Face | about 151,000 | A popular family of open models you can run yourself |
| XLM-R | `FacebookAI/xlm-roberta-base` | about 250,000 | Trained on text in 100 languages, smaller ones sampled more often |

XLM-R belongs to an encoder model used for classification and search, not a chatbot. I include it as a yardstick: it shows what a tokenizer built with many languages in mind can do. Swap in the tokenizer of any open model you are considering; only the repository name changes.

## Step 3: Run the Measurement

Save this as `fertility.py` next to your `texts` folder:

```python
"""Measure tokenizer fertility: how many tokens each language needs for the same text."""
import csv
import sys
import unicodedata
from pathlib import Path

import tiktoken
from transformers import AutoTokenizer

TEXT_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "texts")
BASELINE = "eng"  # the file the premium is measured against

def tiktoken_counter(name):
    enc = tiktoken.get_encoding(name)
    return lambda text: len(enc.encode(text))

def hf_counter(repo):
    tok = AutoTokenizer.from_pretrained(repo)
    return lambda text: len(tok.encode(text, add_special_tokens=False))

TOKENIZERS = {
    "cl100k_base": tiktoken_counter("cl100k_base"),
    "o200k_base": tiktoken_counter("o200k_base"),
    "Qwen3": hf_counter("Qwen/Qwen3-0.6B"),
    "XLM-R": hf_counter("FacebookAI/xlm-roberta-base"),
}

texts = {p.stem: unicodedata.normalize("NFC", p.read_text(encoding="utf-8"))
         for p in sorted(TEXT_DIR.glob("*.txt"))}
rows = []
for tok_name, count in TOKENIZERS.items():
    base_tokens = count(texts[BASELINE]) if BASELINE in texts else None
    for lang, text in texts.items():
        words = len(text.split())
        tokens = count(text)
        rows.append({
            "tokenizer": tok_name,
            "language": lang,
            "words": words,
            "chars": len(text),
            "tokens": tokens,
            "tokens_per_word": round(tokens / words, 2),
            "chars_per_token": round(len(text) / tokens, 2),
            "premium_vs_" + BASELINE: round(tokens / base_tokens, 2) if base_tokens else "",
        })

with open("fertility.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"{'tokenizer':<13} {'lang':<5} {'words':>6} {'tokens':>7} {'tok/word':>9} {'chars/tok':>10} {'premium':>8}")
for r in rows:
    print(f"{r['tokenizer']:<13} {r['language']:<5} {r['words']:>6} {r['tokens']:>7} "
          f"{r['tokens_per_word']:>9} {r['chars_per_token']:>10} {r['premium_vs_' + BASELINE]:>8}")
```

Run it:

```bash
python fertility.py texts
```

The first run downloads the tokenizer files, a few megabytes each; after that it takes seconds. You get a table on screen and the same numbers in `fertility.csv`.

A few details in the script matter more than they look:

- `add_special_tokens=False` stops Hugging Face tokenizers from adding start and end markers, so every tokenizer counts only the text.
- `unicodedata.normalize("NFC", ...)` makes sure accented letters are stored as one character. Without it, `á` can arrive as `a` plus a separate accent mark. On my Icelandic text that alone raised the `o200k_base` count from 3,305 to 3,975 tokens, a 20 percent penalty for nothing.
- Words are counted by splitting on spaces. That works for most languages but not for languages written without spaces between words, such as Thai, Chinese or Japanese. For those, use characters per token and the premium, and ignore fertility.

## Step 4: Read the Results

Here is what I got for the Universal Declaration in eight languages. First, fertility, in tokens per word:

| Language | Words | cl100k_base | o200k_base | Qwen3 | XLM-R |
|---|---|---|---|---|---|
| English | 1,747 | 1.15 | 1.15 | 1.17 | 1.26 |
| Spanish | 1,913 | 1.55 | 1.28 | 1.54 | 1.30 |
| Norwegian (Bokmål) | 1,743 | 2.06 | 1.73 | 2.07 | 1.43 |
| Swahili | 1,783 | 2.30 | 1.69 | 2.31 | 1.45 |
| Icelandic | 1,618 | 2.83 | 2.04 | 2.81 | 1.81 |
| Finnish | 1,397 | 3.38 | 2.59 | 3.40 | 2.08 |
| Hindi | 2,009 | 5.31 | 1.59 | 4.99 | 1.36 |
| Yoruba | 2,454 | 3.72 | 2.57 | 3.41 | 3.22 |

And the premium, the tokens for the same content divided by the tokens for English:

| Language | cl100k_base | o200k_base | Qwen3 | XLM-R |
|---|---|---|---|---|
| Spanish | 1.47 | 1.22 | 1.44 | 1.13 |
| Norwegian (Bokmål) | 1.78 | 1.49 | 1.77 | 1.13 |
| Swahili | 2.03 | 1.49 | 2.02 | 1.17 |
| Icelandic | 2.27 | 1.64 | 2.24 | 1.33 |
| Finnish | 2.34 | 1.80 | 2.33 | 1.32 |
| Hindi | 5.29 | 1.58 | 4.92 | 1.24 |
| Yoruba | 4.53 | 3.12 | 4.11 | 3.58 |

### What the Tables Say

- **English is cheap everywhere.** Every tokenizer handles it at a little over one token per word. That is the baseline all prices and limits are designed around.
- **The tokenizer matters as much as the language.** Icelandic costs 2.27 times English with `cl100k_base` but 1.64 times with `o200k_base`. Hindi drops from 5.29 to 1.58. Same text, same language, a different vocabulary.
- **A big vocabulary is not enough on its own.** Qwen3 has a larger vocabulary than `cl100k_base` but almost the same numbers for every language here. What counts is which languages the tokenizer was trained on, not only its size.
- **Fertility and premium tell different stories for Finnish.** Finnish has the highest fertility but uses only 1,397 words for what English says in 1,747. Its premium is high, but less extreme than its fertility suggests. For budgets, trust the premium.
- **Some languages are expensive even for the friendliest tokenizer.** Yoruba is written with tone marks and dots below letters, such as `ẹ` and `ọ`, often as separate combining characters. Even XLM-R needs 3.58 times as many tokens as for English. If you work in such a language, measure first and budget generously.

### See Which Words Break Apart

The averages tell you how much; a closer look tells you why. Save this as `splits.py` and run `python splits.py texts/isl.txt` to list the words that add the most extra tokens:

```python
import sys
from collections import Counter

import tiktoken

enc = tiktoken.get_encoding("o200k_base")
text = open(sys.argv[1], encoding="utf-8").read()

counts = Counter(w.strip(".,;:()«»\"'") for w in text.split())
rows = []
for word, freq in counts.items():
    pieces = [enc.decode([t]) for t in enc.encode(" " + word)]
    rows.append(((len(pieces) - 1) * freq, len(pieces), freq, word, pieces))

for extra, n, freq, word, pieces in sorted(rows, reverse=True)[:10]:
    print(f"{word:<22} {freq:>3}x {n} tokens  +{extra:<4} {'|'.join(p.strip() for p in pieces)}")
```

On the Icelandic text, the top of the list looks like this:

```text
frjálsræði               5x 5 tokens  +20   fr|já|ls|r|æði
geðþótta                 4x 5 tokens  +16   ge|ð|þ|ó|tta
Hverjum                  7x 3 tokens  +14   H|ver|jum
yfirlýsingu              4x 4 tokens  +12   yf|irl|ýs|ingu
Sameinuðu                6x 3 tokens  +12   Same|inu|ðu
```

Words with `ð`, `þ` and accented vowels split, and so do inflected forms. Icelandic nouns change their endings by case and number, so `réttindi`, `réttindum` and `réttinda` all compete for space in the vocabulary, and none of them wins. In your language you will likely see the same places: special letters, long compounds and grammatical endings.

## Step 5: Turn Tokens into Cost, Context and Speed

Now make the numbers useful. Take the premium for your language and tokenizer and apply it to three things.

### Cost

Providers charge per million input tokens and per million output tokens. If a job costs a certain amount in English, it costs roughly that amount times the premium in your language.

A worked example with a made-up round price, so check your provider's own price page: say input costs $3 per million tokens and your support bot reads 50 million tokens of English a month. That is $150. The same traffic in Icelandic, on a tokenizer with a premium of 1.64, is about 82 million tokens and $246. On a tokenizer with a premium of 2.27, it is about 114 million tokens and $341. The model with the lower price per token is not always cheaper once you count your own language.

### Context

A context window of 128,000 tokens sounds the same for everyone. It is not. Divide it by the tokens per word:

| Text | Tokens per word | Words that fit in 128,000 tokens |
|---|---|---|
| English, `o200k_base` | 1.15 | about 111,000 |
| Icelandic, `o200k_base` | 2.04 | about 63,000 |
| Icelandic, Qwen3 | 2.81 | about 46,000 |

Remember that the window holds your instructions, the documents you add, the conversation so far and the answer. An Icelandic user hits the limit far sooner, and a summary of a long report may need to be split into parts where the English one did not.

### Speed

Models write their answers one token at a time. If a model produces 60 tokens per second, an English reader at 1.15 tokens per word gets about 52 words per second. An Icelandic reader at 2.04 tokens per word gets about 29. The model is just as fast; the words simply arrive in more pieces. Maximum output length settings are in tokens too, so a limit that leaves room for a full English answer can cut an Icelandic answer in the middle of a sentence.

## Measuring Models with Closed Tokenizers

Many hosted models do not publish their tokenizer. You can still measure them:

1. Most APIs report the number of input and output tokens with every response, in a usage field. Send your English file and your translated file in two requests and read the numbers.
2. Some providers also offer a token-counting endpoint that returns the count without running the model. Check your provider's documentation.
3. Divide your language's count by the English count. That is the premium for that model, comparable with the tables above.

Do this before you set a monthly budget. It takes ten minutes and a few cents.

## What Speakers of Small Languages Can Do

You cannot retrain a provider's tokenizer, but you have more control than it seems.

- **Choose with your language in the test.** When comparing models, compare the cost of your real text, not the price per token. A model that looks more expensive can be cheaper in Icelandic.
- **Budget with the premium.** Multiply every English estimate, for cost, context and output length, by the measured premium, and add a margin.
- **Raise output limits for your language.** If English answers need 500 tokens, give Icelandic answers 500 times the premium, or they will be cut short.
- **Keep fixed instructions short.** A long system prompt in your language is paid for on every single request. Write it carefully and remove repetition. Some teams write fixed instructions in English and keep the content in their own language; if you try this, check that the answers do not drift into English grammar.
- **Cache what repeats.** If your provider offers prompt caching, put long fixed text at the start of the prompt so it can be reused at a lower price.
- **Normalise your text.** Convert input to NFC before you send it. It is one line of code, and on decomposed text it saved about a sixth of the tokens in my test.
- **Split by tokens, not characters.** When you cut long documents into pieces for search or summaries, count tokens with the right tokenizer. A piece of 2,000 English characters and a piece of 2,000 Icelandic characters are very different sizes.

## Common Mistakes

1. **Comparing texts that are not parallel.** A news article in Icelandic and a different article in English tell you nothing. Use the same content.
2. **Counting with the wrong tokenizer.** Estimating Qwen3 costs with `cl100k_base`, or any model with a rule of thumb like "four characters per token", hides exactly the gap you are trying to see.
3. **Forgetting special tokens.** Chat templates add tokens around every message. Leave them out when comparing languages, but include them when estimating a real bill.
4. **Ignoring normalisation.** Text copied from PDFs or old systems often arrives in decomposed form. Normalise before counting and before sending.
5. **Measuring only formal text.** Your users write emails, slang and typos. Measure a page of real text too.
6. **Assuming more tokens means worse answers.** Fertility tells you about cost and space, not quality. A model can split your language finely and still write it well, or split it neatly and write it badly. Test quality separately.

## Action Checklist

- [ ] Collect the same text in English and every language you serve.
- [ ] Clean it: same content, plain text, modern spelling, saved as UTF-8.
- [ ] Add one page of your own real text in each language.
- [ ] Run `fertility.py` with the tokenizers of the models you are considering.
- [ ] For closed models, read token counts from the API's usage numbers.
- [ ] Note the premium for each language and model.
- [ ] Multiply your cost, context and output-length budgets by that premium.
- [ ] Normalise input to NFC in your application.
- [ ] Run `splits.py` to see which words break apart.
- [ ] Rerun the measurement whenever you change models.

## Key Takeaways

- Language models read tokens, and a tokenizer trained mostly on English splits other languages into more pieces.
- Fertility is tokens per word; the premium is tokens for the same content compared with English. Use the premium for budgets.
- On the same text, Icelandic needed 1.64 to 2.27 times as many tokens as English, depending on the tokenizer, and Yoruba needed 3 to 4.5 times as many.
- More tokens means higher cost, less room in the context window and slower answers in words per second.
- You can measure any open tokenizer in minutes, and any hosted model through its usage numbers. Measure before you pay.

## Wrapping Up and Next Steps

For the team in Reykjavík from the introduction, the fix is usually an afternoon's work once the numbers are on the table: move to a model whose tokenizer suits Icelandic better, shorten the system prompt, normalise the input and raise the output limit. The bill becomes something they can explain, and the answers stop stopping halfway.

Your next step is small: download the Universal Declaration in your language, run the script and look at your own numbers. Then try the same with a page of your real text. If you want to go further, read [Tokens and Context Windows: A Practical Cheat Sheet](/guides/tokens-and-context-windows-a-practical-cheat-sheet-for-long-documents-costs-and) for everyday habits with long documents, and [Search Across Tamil, Sinhala and English](/guides/search-across-tamil-sinhala-and-english-build-a-multilingual-semantic-search-in) to see how a multilingual project handles more than one script.

Small languages have always had to push a little harder to be heard. Measuring is the first push. Þetta reddast: it'll work out.
