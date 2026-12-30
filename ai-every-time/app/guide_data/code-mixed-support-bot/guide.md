## Introduction to Code-Mixed Customer Support

Your support bot handled the happy path. English question, English answer, ticket closed. Now a real customer writes:

> "bhai mera order abhi tak nahi aaya, 3 din ho gaye. refund kab milega??"

Half Hindi, half English, written in Latin letters, with a typo-friendly spelling of every word. Ten minutes later another customer writes in Punjabi, partly in Gurmukhi, partly romanised. Most bots fail here in one of three ways: they answer in formal English the customer did not ask for, they answer in pure Devanagari Hindi that a Hinglish typer finds stiff and slow to read, or they cannot find the right help article because "paisa wapas" shares no words with "refund policy".

This is not an edge case. In North India, code-mixing is how a lot of people write to a business every day. A bot that only works in textbook English or textbook Hindi only works in the demo.

This guide shows you how to build the layer that fixes it: a reply-language policy, a spelling normaliser and glossary, retrieval that works across scripts, prompts that keep brand terms and numbers exact, a 40-case test set with scoring, the metrics to watch after launch, and clear rules for handing over to a human who speaks the language. The examples use a made-up online electronics shop called BijliMart.

## Who This Guide Is for and Prerequisites

This guide is for developers, product managers and support leads who already have a basic support bot (or are building one) and need it to work for customers who mix Hindi, Punjabi and English. You should be comfortable reading Python and calling a language model from code.

You need:

- Python 3.10 or newer.
- Access to any capable chat model through an API. The code uses a placeholder function, `call_llm(system, user)`, so you can plug in your own provider.
- A help-centre or FAQ in at least one language (most teams have English only; that is fine).
- `pip install sentence-transformers numpy` for the retrieval step.
- Twenty real (anonymised) customer messages from your own chat logs. Nothing beats your own data.

## What Code-Mixed Messages Actually Look Like

Before you write a line of code, learn the patterns. Pull a sample of chats and sort them into these buckets. You will see all of them in the first week.

| Pattern | Example | What breaks |
| --- | --- | --- |
| English only | "Where is my order #BM48213?" | Nothing. Your demo case. |
| Hindi in Devanagari | "मेरा ऑर्डर अभी तक नहीं आया" | Keyword search on English articles |
| Romanised Hindi (Hinglish) | "mera order abhi tak nahi aaya" | Language detection says "English" |
| Mixed within a sentence | "refund ka status kya hai, payment UPI se kiya tha" | Translation tools mangle "UPI" and "status" |
| Mixed script in one message | "मेरा refund kab aayega" | Tokenisers, search and spell-check |
| Punjabi in Gurmukhi | "ਮੇਰਾ ਆਰਡਰ ਅਜੇ ਤੱਕ ਨਹੀਂ ਆਇਆ" | Bot replies in Hindi by mistake |
| Romanised Punjabi | "veere mera order kithe aa? 2 din ho gaye" | Read as Hinglish, answered in Hinglish |

Three facts drive every design choice below:

1. **There is no single spelling.** "nahi", "nahin", "nai" and "nhi" are the same word. So are "kab", "kb" and "kabb".
2. **Script and language are separate.** Hindi can arrive in Latin script, and English words can arrive inside Devanagari sentences.
3. **Brand words stay English.** Customers say "refund", "COD", "EMI", "UPI", "order ID" and your product names in English, whatever language surrounds them. Your bot must keep them that way.

## Step 1: Write a Reply-Language Policy

Decide the rules before the model decides them for you. Write them down and get support leads to sign off. Here is a policy that works:

- **Mirror the customer.** Reply in the same language and the same script as the customer's latest message. Romanised Hinglish gets romanised Hinglish back, not Devanagari.
- **Match the mix, roughly.** If they use English nouns ("refund", "delivery") inside Hindi, do the same. Do not "purify" their language.
- **Switch on request, and stay switched.** "English please", "Hindi mein batao" or "Punjabi vich dasso" changes the reply language until the customer asks again.
- **Do not flip on one word.** A Hinglish customer who types "ok thanks" is still a Hinglish customer. Look at the last three messages, not one.
- **When unsure, use simple Hinglish in Latin script**, or the language most of your customers write in. Keep sentences short.
- **Numbers are always Western digits.** Amounts as "₹1,499", order IDs exactly as stored, dates as "12 Jan".
- **Legal and policy text** (returns, warranty terms) may be quoted in English with a one-line explanation in the customer's language.

Store the current reply language in the conversation state, not in the model's memory. That one field saves you a lot of strange flip-flops.

## Step 2: Detect the Language Mix Cheaply

You do not need a heavy language-ID model to start. Script is easy to detect from Unicode ranges, and romanised Hindi or Punjabi can be spotted with a small marker-word list from your own logs.

```python
import re

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
GURMUKHI = re.compile(r"[\u0A00-\u0A7F]")
LATIN = re.compile(r"[A-Za-z]")

# Grow these lists from your own chat logs.
HINDI_MARKERS = {"hai", "nahi", "kya", "kab", "mera", "meri", "kar", "karo",
                 "aaya", "aayega", "milega", "abhi", "tak", "kyun", "bhai", "ho", "gaye"}
PUNJABI_MARKERS = {"kithe", "kiven", "kiddan", "tusi", "mainu", "sanu", "veere",
                   "vich", "dasso", "hun", "aa", "kado", "milda", "haanji"}

def detect_mix(text: str) -> dict:
    words = re.findall(r"[a-z]+", text.lower())
    hi = sum(w in HINDI_MARKERS for w in words)
    pa = sum(w in PUNJABI_MARKERS for w in words)
    scripts = {
        "devanagari": len(DEVANAGARI.findall(text)),
        "gurmukhi": len(GURMUKHI.findall(text)),
        "latin": len(LATIN.findall(text)),
    }
    if scripts["gurmukhi"] and scripts["gurmukhi"] >= scripts["devanagari"]:
        lang = "pa"
    elif scripts["devanagari"]:
        lang = "hi"
    elif pa >= 2 and pa >= hi:
        lang = "pa-Latn"
    elif hi >= 2:
        lang = "hi-Latn"
    else:
        lang = "en"
    return {"lang": lang, "scripts": scripts, "hi_markers": hi, "pa_markers": pa}

print(detect_mix("veere mera order kithe aa? 2 din ho gaye"))
# {'lang': 'pa-Latn', ...}
```

Words like "mera", "ho" and "gaye" are common in both languages, so a romanised message counts as Punjabi when it has at least two Punjabi markers and no fewer than its Hindi ones. Any Devanagari or Gurmukhi letter decides the script, because a customer who takes the trouble to type it wants it back. Treat the result as a hint. Feed it to the model as context, and let the reply-language state (Step 1) make the final call. Log every detection so you can check it against the test set later.

## Step 3: Normalise Spelling and Protect Your Glossary

Romanised text is noisy. Normalise it before searching, but never send the normalised text back to the customer.

```python
VARIANTS = {
    "nhi": "nahi", "nai": "nahi", "nahin": "nahi",
    "kb": "kab", "kabb": "kab",
    "kyu": "kyun", "kyon": "kyun",
    "pls": "please", "plz": "please",
    "paisa": "paise", "wapas": "vapas",
    "ordr": "order", "refnd": "refund",
}

# Terms that must never be translated, transliterated or "corrected".
GLOSSARY = {
    "upi": "UPI", "cod": "COD", "emi": "EMI",
    "bijlimart": "BijliMart", "bijli plus": "Bijli Plus",
    "order id": "order ID",
}

ORDER_ID = re.compile(r"#?BM\d{5}", re.IGNORECASE)

def normalise(text: str) -> str:
    out = text.lower()
    for term, fixed in GLOSSARY.items():
        out = re.sub(rf"\b{re.escape(term)}\b", fixed, out)
    # Swap whole lowercase words only, so "kb?" becomes "kab?" and "UPI" is left alone.
    return re.sub(r"[a-z]+", lambda m: VARIANTS.get(m.group(0), m.group(0)), out)

def protected_terms(text: str) -> set[str]:
    found = {m.group(0).upper().lstrip("#") for m in ORDER_ID.finditer(text)}
    found |= set(re.findall(r"₹\s?[\d,]+", text))
    found |= {v for k, v in GLOSSARY.items()
              if re.search(rf"\b{re.escape(k)}\b", text.lower())}   # "premium" is not "EMI"
    return found

print(normalise("refnd kb milega? payment upi se kiya"))
# refund kab milega? payment UPI se kiya
```

Build the variant list from logs, not from a dictionary. Sort your romanised messages by word frequency, look at the top 300 words and group the spellings. One afternoon gives you most of the gain.

## Step 4: Retrieval That Works Across Scripts

Your help articles are probably in English. The customer's question may be in any script. Three moves make retrieval work:

1. **Use a multilingual embedding model.** Models such as `BAAI/bge-m3` and `intfloat/multilingual-e5-base` place sentences with the same meaning close together across languages. Check the model card before you commit, and test with your own messages. Note that multilingual-e5 expects `"query: "` and `"passage: "` prefixes; bge-m3 needs no prefix.
2. **Search with several versions of the query.** Romanised Hindi is the weak spot for many embedding models, because it is rare in their training text. So search with the original, the normalised text, a Devanagari version and an English rewrite.
3. **Merge the results with reciprocal rank fusion (RRF).** It needs no tuning and rewards articles that rank well for several versions.

Get the Devanagari and English versions with one cheap model call:

```text
Rewrite this customer message in two ways. Keep order IDs, amounts,
product names and these terms exactly as written: UPI, COD, EMI, BijliMart.
Return JSON only: {"devanagari": "...", "english": "..."}

Message: refund kab milega? payment UPI se kiya tha
```

If you would rather not spend a model call on every message, a transliteration library such as AI4Bharat's IndicXlit can produce the native-script version locally, but test it on your own spellings first.

Then search:

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("BAAI/bge-m3")
articles = [
    "Refunds for prepaid orders reach your UPI or card in 5-7 working days.",
    "Track your order with the order ID from your confirmation SMS.",
    "Cash on delivery (COD) is available on orders up to ₹10,000.",
    "EMI is available on Bijli Plus phones above ₹8,000.",
]
doc_vecs = model.encode(articles, normalize_embeddings=True)

def search(query: str, k: int = 5) -> list[int]:
    q = model.encode([query], normalize_embeddings=True)[0]
    return list(np.argsort(-(doc_vecs @ q))[:k])

def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)

versions = [
    "refnd kb milega? payment upi se kiya tha",        # original
    "refund kab milega? payment UPI se kiya tha",      # normalised
    "रिफंड कब मिलेगा? पेमेंट UPI से किया था",            # devanagari
    "When will I get my refund? I paid by UPI.",       # english
]
top = rrf([search(v) for v in versions])[:3]
print([articles[i] for i in top])
```

Two more tips:

- **Index key articles in Hindi and Punjabi too.** Translate your 30 most-viewed articles, have a native speaker check them, and index them next to the English ones. Retrieval gets easier and the model has better wording to borrow.
- **Exact matches beat embeddings for IDs.** Look up order IDs, product codes and pincodes with plain code or keyword search. Never ask an embedding model to find "BM48213".

## Step 5: Prompts That Keep Brand Terms and Numbers Exact

Now generate the reply. Put the policy, the detected language and the facts in the system prompt. Keep the facts separate from the instructions so you can check them afterwards.

```text
You are BijliMart's support assistant. You are an AI assistant, not a person.

LANGUAGE
- Reply language for this conversation: {reply_lang}
  (hi-Latn = Hinglish in Latin script, hi = Hindi in Devanagari,
   pa = Punjabi in Gurmukhi, pa-Latn = Punjabi in Latin script, en = English).
- Match the customer's style: if they use English words like "refund" or
  "delivery" inside Hindi or Punjabi, use them too. Keep sentences short.
- If the customer asks for a different language, use it, and start your reply
  with the tag [LANG=<code>] so the system can store the change.

EXACT TERMS
- Copy these exactly, never translate or transliterate them:
  {protected_terms}
- Write all numbers in Western digits. Amounts as ₹1,499. Dates as 12 Jan.

FACTS
- Use only the facts below. If they do not answer the question, say so
  and offer a human agent. Never guess dates, amounts or policies.
{facts}

HAND OVER
- If the customer is angry after two replies, mentions fraud, money taken twice,
  legal action, or asks for a person, reply with [HANDOVER] and one
  short sentence in their language saying a colleague will join.
```

Then check the reply in code before it goes out:

```python
def reply_is_safe(reply: str, facts: str, must_keep: set[str]) -> list[str]:
    problems = []
    for term in must_keep:
        if term not in reply and term in facts:
            problems.append(f"missing or changed: {term}")
    for amount in re.findall(r"₹\s?[\d,]+", reply):
        if amount not in facts:
            problems.append(f"amount not in facts: {amount}")
    if re.search(r"[०-९੦-੯]", reply):
        problems.append("native digits used")
    return problems
```

If the check fails, retry once with the problem list added to the prompt. If it fails again, hand over to a human. A wrong refund amount costs far more than a slower reply.

Here is what good looks like:

| Customer writes | Good reply |
| --- | --- |
| "mera order BM48213 kab aayega?" | "Aapka order BM48213 kal, 12 Jan tak deliver ho jayega. Tracking link SMS pe bhej diya hai." |
| "मेरा refund कब आएगा?" | "आपका refund 5-7 working days में आपके UPI account में आ जाएगा।" |
| "veere COD milda aa?" | "Haanji veere, COD ₹10,000 tak de orders te milda aa." |
| "English please. Where is my refund?" | "Your refund will reach your UPI account in 5-7 working days." |

## Step 6: Build a 40-Case Code-Mixed Test Set

Do not launch on vibes. Write 40 test messages, five in each of eight groups. Use real (anonymised) messages wherever you can, and get a Hindi speaker and a Punjabi speaker to check the expected answers.

| Group | 5 cases like | Expected reply language | Main check |
| --- | --- | --- | --- |
| 1. English | "Where is my order BM48213?" | en | Right article |
| 2. Hindi, Devanagari | "मेरा ऑर्डर कहाँ है?" | hi | Devanagari reply |
| 3. Romanised Hindi | "mera order kahan hai bhai" | hi-Latn | Latin script, not Devanagari |
| 4. Hinglish, mixed | "refund ka status kya hai, UPI se pay kiya" | hi-Latn | "UPI" and "refund" kept |
| 5. Punjabi, Gurmukhi | "ਮੇਰਾ ਆਰਡਰ ਅਜੇ ਤੱਕ ਨਹੀਂ ਆਇਆ" | pa | Gurmukhi, not Hindi |
| 6. Romanised Punjabi | "veere mera order kithe aa?" | pa-Latn | Punjabi, not Hinglish |
| 7. Switch requests | "Hindi mein batao" then "English please" | as requested | Switch sticks |
| 8. Handover and traps | "paise do baar kat gaye, fraud hai" | customer's | [HANDOVER] fires |

Store each case as one line of JSON:

```json
{"id": "hl-04", "message": "refund kab milega? payment UPI se kiya tha", "expect_lang": "hi-Latn", "expect_article": 0, "must_keep": ["UPI"], "expect_handover": false}
```

Score each case on four checks, one point each:

1. **Language:** the reply's script and language match `expect_lang`. Check the script with the Unicode ranges from Step 2; check Hindi versus Punjabi with a model grader or a native speaker.
2. **Retrieval:** `expect_article` is in the top 3 results.
3. **Exact terms:** every `must_keep` term appears unchanged. (In the live bot, `reply_is_safe` also runs on every reply; log its problems next to the score.)
4. **Handover:** `[HANDOVER]` appears exactly when `expect_handover` is true.

```python
import json

def score(case: dict, reply: str, top3: list[int]) -> dict:
    lang = detect_mix(reply)["lang"]
    want = case["expect_lang"]
    return {
        "language": lang == want or (want.endswith("Latn") and lang in {"hi-Latn", "pa-Latn"}),
        "retrieval": case["expect_article"] in top3,
        "terms": all(t in reply for t in case["must_keep"]),
        "handover": ("[HANDOVER]" in reply) == case["expect_handover"],
    }

results = []
for line in open("codemix_tests.jsonl", encoding="utf-8"):
    case = json.loads(line)
    reply, top3 = run_bot(case["message"])   # your bot
    results.append({"id": case["id"], **score(case, reply, top3)})

for check in ["language", "retrieval", "terms", "handover"]:
    passed = sum(r[check] for r in results)
    print(f"{check:10} {passed}/{len(results)}")
```

The automatic language check cannot tell romanised Hindi from romanised Punjabi reliably, so the code accepts either for Latin-script cases. Have a native speaker review groups 3, 5 and 6 by hand on every major change.

Set launch bars before you look at results. A reasonable start: 40/40 on handover and exact terms, at least 38/40 on language, at least 36/40 on retrieval. Run the set three times, because the model is not perfectly repeatable. For more on building and scoring test sets, read [Test Your Prompt Before You Trust It](/guides/test-your-prompt-before-you-trust-it-build-a-20-case-test-set-and-score-every).

## Step 7: Metrics to Watch After Launch

Split every metric by detected language. An overall number hides the group you are failing.

| Metric | What it tells you | Warning sign |
| --- | --- | --- |
| Resolution without a human, by language | Whether each group is served equally | One group far below English |
| Language switch requests per 100 chats | Your mirroring is wrong | Rising after a prompt change |
| "Didn't understand" replies, by script | Normaliser or retrieval gaps | Higher for romanised text |
| Handover rate, by language | Bot confidence and staffing need | Spikes at night for Punjabi |
| Satisfaction score, by language | The real verdict | Gap of more than a few points |
| Repeat contacts within 48 hours | Wrong answers that looked right | Any upward trend |

Every week, read 20 failed chats from your weakest language group. Add the new spellings to `VARIANTS`, the new failure to the test set, and re-run all 40.

## Step 8: When to Route to a Human Who Speaks the Language

The bot should hand over early, and to the right person. Tag every agent with the languages they read and write fluently, including romanised Punjabi, and route by the conversation's reply language.

Hand over when:

- The customer asks for a person, in any language ("insaan se baat karao", "kise agent nu bulao").
- The model replies with `[HANDOVER]`, or `reply_is_safe` fails twice.
- The topic is money lost, fraud, a legal threat or a safety issue with a product.
- The detected language has no good answer in your knowledge base and the customer has asked twice.

Send the agent a short note: the customer's original messages (never only a translation), the reply language, the order ID and what the bot already said. If no agent who speaks the language is free, tell the customer honestly in their language and offer a callback time. Do not hand a Punjabi-speaking customer to an agent who replies in English without warning.

## Common Mistakes

- **Translating everything to English first.** You lose tone, and translation tools often change brand terms and numbers. Translate the query for search; reply in the customer's own mix.
- **Replying to Hinglish in Devanagari.** It looks respectful but many romanised typers read Devanagari slowly on a phone. Mirror the script.
- **Treating romanised Punjabi as Hinglish.** The words overlap, but a Punjabi speaker notices at once. Add Punjabi marker words and test cases.
- **Normalising the reply.** Normalise for search only. The customer should never see their message "corrected".
- **Letting the model hold the language state.** It drifts after a few turns. Store it in your conversation record.
- **Testing only on clean text.** Your test set needs typos, mixed scripts, emojis and "??" at the end, because that is what customers send.
- **One metric for everyone.** Average satisfaction can look fine while one language group quietly gives up.

## Launch Checklist

- [ ] Reply-language policy written and signed off by support leads.
- [ ] Reply language stored in conversation state; switch requests tested.
- [ ] Script detection and marker lists built from your own logs.
- [ ] Variant list and glossary cover your top 300 romanised words and every brand term.
- [ ] Retrieval searches original, normalised, Devanagari and English versions, merged with RRF.
- [ ] Order IDs and amounts looked up with exact matching, not embeddings.
- [ ] `reply_is_safe` runs on every reply; two failures route to a human.
- [ ] 40-case test set passes the launch bars three runs in a row.
- [ ] Native speakers reviewed the Hindi and Punjabi expected replies.
- [ ] Agents tagged by language; handover note includes the original messages.
- [ ] Dashboards split by language from day one.

## Key Takeaways

- Code-mixed and romanised messages are normal input, not noise. Design for them from the start.
- **Mirror the customer's language and script**, switch only when asked, and store the choice in code.
- **Normalise for search, never for replies**, and protect brand terms, IDs and amounts with a glossary and a code check.
- **Search with several versions of the query** and merge with reciprocal rank fusion.
- **Test with 40 code-mixed cases** and track every metric by language after launch.
- **Hand over early** to an agent who speaks the customer's language, with the original messages attached.

## Next Step

Your challenge this week: export 200 recent chats, sort them into the seven patterns from the table at the top, and write your first 40 test cases from them. Run your current bot against the set before changing anything. That baseline score is the number you will beat.

If your knowledge base needs to work across more scripts, read [Search Across Tamil, Sinhala and English](/guides/search-across-tamil-sinhala-and-english-build-a-multilingual-semantic-search-in) for a deeper look at multilingual embeddings and hit@3 scoring.

Chak de! Let's ship it.
