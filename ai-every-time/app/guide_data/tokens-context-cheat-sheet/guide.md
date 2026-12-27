## Introduction to Tokens and Context Windows

A language model never sees your words. It sees **tokens**: small pieces of text, often a whole short word, sometimes part of a word, a space plus a word, a single digit or a punctuation mark. Before your prompt reaches the model, a program called a tokenizer cuts it into these pieces and turns each piece into a number. The model reads numbers and writes numbers, and the tokenizer turns its numbers back into text for you.

That one fact explains a surprising amount of everyday behaviour. It explains why you pay per token and not per word. It explains why a long report "doesn't fit" even though it is only forty pages. It explains why an assistant forgets an instruction you gave an hour ago, why it quietly skips the middle of a long document, and why it can write a sonnet but fails to count the letter r in "strawberry". When I take a model apart, the tokenizer is the first layer I look at, because so many odd mistakes start there.

The second idea is the **context window**: the total number of tokens a model can work with in one request. Think of it as the model's working memory. Your instructions, the document you pasted, the conversation so far and the answer the model is writing all have to fit inside it at the same time.

This cheat sheet turns both ideas into practical habits. You will learn rules of thumb for estimating tokens, how to count them exactly, what happens when you go over the limit, four recipes for long documents, how to control the length of answers, and how to estimate cost with a simple worksheet. Keep it open the next time a long document, a surprising bill or a strange answer makes you wonder what the model is actually seeing.

## Who This Cheat Sheet Is for and Prerequisites

This guide is for everyday users of AI assistants, analysts who paste reports and spreadsheets into chat, students working with long readings, and beginners who are starting to call a model through an API. You do not need any maths beyond multiplication, and you do not need to know how a transformer works.

To follow along you need:

* Access to any AI assistant (a chat app is enough for most sections).
* A browser, to try a tokenizer tool.
* Optional: Python 3 and the ability to run `pip install`, for the two short code examples.

One warning before we start. Every model family uses its own tokenizer, so the same sentence gives slightly different token counts in different tools. The numbers in this guide come from one open tokenizer, `o200k_base`, which you can run yourself through the `tiktoken` library. Treat them as a good illustration, not as the exact count for the model you use.

## Tokens Versus Words: The Rules of Thumb

You will rarely need an exact count. Most of the time a quick estimate tells you whether something fits and roughly what it costs.

### English Text

For ordinary English prose, OpenAI's help centre gives the classic rule of thumb: one token is about four characters, or about three-quarters of a word. Google gives the same four-character estimate for its Gemini models. That leads to a few handy conversions:

* 100 tokens is about 75 words.
* 1,000 words is about 1,300 tokens.
* A page of about 500 words is about 670 tokens.
* A 20,000-word report is in the region of 25,000 to 27,000 tokens.

Common words are usually a single token, often with the space in front of them glued on. Here is how `o200k_base` splits a plain English sentence:

```text
The context window holds your prompt and the answer.
→ The | context | window | holds | your | prompt | and | the | answer | .
9 words, 10 tokens
```

Longer or rarer words break into parts: "unbelievably" becomes `un | bel | ievably`.

### Other Languages and Scripts

The four-characters rule is an English rule. Tokenizers learn their pieces from training text, and most training text is English, so English gets the most efficient pieces. Other languages often need more tokens to say the same thing. Researchers have measured large gaps between languages for the same content, with some languages needing several times as many tokens as English.

You can see the effect in a short German sentence. Long compound words get chopped into many fragments:

```text
Die Kontextfenstergröße begrenzt Eingabe und Ausgabe.
→ Die | Kontext | fen | ster | größe | begr | en | zt | Eing | abe | und | Ausgabe | .
6 words, 13 tokens
```

Chinese has no spaces, so "words per token" does not even apply. In this tokenizer a common two-character word such as 上下 can be one token, while a single character such as 文 is another:

```text
上下文窗口包含你的提示和回答。
→ 上下 | 文 | 窗口 | 包含 | 你的 | 提示 | 和 | 回答 | 。
15 characters, 9 tokens
```

The practical lesson: if you work in a language other than English, do not use the English rule. Paste a typical page into a tokenizer tool once, note the ratio, and use your own ratio from then on.

### Numbers, Code and Formatting

Numbers are expensive and strange. Many tokenizers split long numbers into chunks of up to three digits, and dates and prices break at every separator:

```text
Order 4829173650 shipped on 2026-12-26 for $1,284.50.
→ Order | ␣ | 482 | 917 | 365 | 0 | shipped | on | ␣ | 202 | 6 | - | 12 | - | 26 | for | $ | 1 | , | 284 | . | 50 | .
7 words, 23 tokens (␣ marks a token that is just a space)
```

Seven "words", twenty-three tokens. Spreadsheets full of figures, log files, JSON and source code all use more tokens per character than prose, because of digits, brackets, indentation and repeated keys. A table pasted as CSV is usually cheaper than the same table pasted with lots of spaces for alignment.

## How to Count Tokens Instead of Guessing

When the estimate matters, for example when you are close to a limit or planning a budget, count.

### Tokenizer Tools in the Browser

OpenAI publishes a free Tokenizer page in its developer documentation (developers.openai.com/api/docs/tokenizer). Pick a model family, paste text and it highlights each token piece in colour along with the count. It uses OpenAI's tokenizers, so for other providers' models treat the result as an estimate. Spend five minutes pasting your own typical material into it: a paragraph of an email, a page of a report in your language, a few rows of a spreadsheet. You will develop a feel for tokens faster than by reading any table.

### Counting in Code

If you use Python, the open `tiktoken` library counts tokens offline with OpenAI's encodings:

```bash
pip install tiktoken
```

```python
import tiktoken

enc = tiktoken.get_encoding("o200k_base")
text = open("report.txt", encoding="utf-8").read()
print(len(text.split()), "words")
print(len(enc.encode(text)), "tokens")
```

For other providers, use their own counting endpoint, because only the provider knows the exact tokenizer. Anthropic's API has a free token counting endpoint that returns `input_tokens` for a message before you send it, and Google's Gemini SDK has a `count_tokens` method. OpenAI also offers an input-token counting endpoint for full requests that include tools and files.

### Reading the Usage Field in API Responses

The most reliable count is the one the provider bills you for. Every API response includes a usage section. In Anthropic's Messages API it looks like this:

```json
"usage": {
  "input_tokens": 26814,
  "output_tokens": 742
}
```

OpenAI's Responses API reports `input_tokens` and `output_tokens` too, and breaks out reasoning tokens separately. Log these two numbers for every call in a small spreadsheet. After a week you will know your real cost per task, which is worth more than any estimate.

## The Context Window Holds Input Plus Output

This is the point most people miss. The context window is not the size of your prompt. It is the size of everything in play for one request: Anthropic's documentation describes it as all the text the model can reference when generating a response, including the response itself.

```text
system prompt + conversation history + pasted files + tool results + your new message
+ the answer being written (including any hidden thinking)
≤ context window
```

So if a model has a window of 200,000 tokens and you paste in 195,000 tokens of documents, only about 5,000 tokens remain for the answer, and less if the model also reasons before replying. Reasoning or "thinking" tokens count towards the window and are billed as output tokens, even when you never see them.

### What Fills the Window in a Chat

In a chat app the window fills up faster than you expect, because every turn is added to the history:

1. Turn 1: your message plus the model's reply.
2. Turn 2: all of turn 1, plus your new message, plus the new reply.
3. Turn 3: all of turns 1 and 2, plus the new message and reply, and so on.

A long document pasted in turn 1 is carried along in every later turn. Files, images and the app's own hidden system prompt also take space. This is why a chat that started out sharp can become slower, vaguer and more forgetful after an hour of back and forth.

## What Happens When You Go Over

There are two kinds of limit, and they behave very differently.

### Hard Limits: Errors and Cut-Off Answers

A hard limit is a wall:

* **The input alone is too big.** Through an API, the request is rejected. Anthropic's API, for example, returns an error saying the prompt is too long. A chat app may refuse the upload or tell you the conversation is too long.
* **The answer runs out of room.** If the input fits but the answer hits the window or the output limit you set, the answer stops mid-sentence. The API tells you why: the response carries a stop reason such as `max_tokens` or `model_context_window_exceeded` (Anthropic), or an `incomplete` status with the reason `max_output_tokens` (OpenAI). Always check it before trusting a long output.
* **The app drops old turns.** Some chat interfaces manage the window on a rolling basis, first in, first out, or summarise older parts of the conversation. Nothing looks broken, but the model no longer sees your early instructions.

### Soft Limits: Lost in the Middle

A soft limit is worse, because nothing tells you it happened. Even well inside the window, models do not use every token equally well. A widely cited 2023 study, "Lost in the Middle" by Liu and colleagues, found that models answered questions best when the relevant passage sat at the beginning or the end of a long input, and noticeably worse when it sat in the middle. Newer models handle long inputs better, but the general effect has not disappeared: Anthropic's documentation now warns that accuracy and recall degrade as the token count grows, which it calls context rot.

What this means for you:

* Put the most important instructions at the start, and repeat the key question at the end, after the long material.
* Do not assume that "it fits" means "it was read carefully".
* Smaller, cleaner inputs often give better answers than one giant paste.

## Recipes for Long Documents

These four recipes cover almost every long-document situation. Pick by size and by how precise the answer must be.

### Recipe 1: Summarise, Then Ask

Best for a document that fits in the window but is long enough to blur.

1. Ask for a structured summary: one short paragraph per section, with section numbers.
2. Read the summary yourself and spot the sections that matter.
3. Ask your real question, pointing to those sections, or paste only those sections into a fresh chat.

The summary becomes a map. You trade a few hundred tokens for a much clearer view of a long text.

### Recipe 2: Chunk With Overlap

Best for documents too large for the window, or for automated processing. Split the text into pieces of a fixed token size, and let each piece repeat the last part of the previous one so that no sentence or idea is cut in half at a boundary. An overlap of about ten per cent is a common starting point.

```python
import tiktoken

enc = tiktoken.get_encoding("o200k_base")

def chunk_text(text, size=1500, overlap=150):
    """Split text into chunks of about `size` tokens that share `overlap` tokens."""
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        chunks.append(enc.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks
```

Process each chunk with the same prompt (for example, "List every deadline in this section with its page number"), then combine the results in a final step. This is often called map, then reduce. In practice, split on headings or paragraphs where you can, and fall back to token counts only for long sections.

### Recipe 3: Ask for Page or Section References

Best whenever accuracy matters. Ask the model to cite where each claim comes from: a page, a section number or a short quote. References make the answer checkable, and they make the model ground itself in the text instead of filling gaps from general knowledge. If a reference does not exist or does not say what the answer claims, you have caught an error in seconds.

### Recipe 4: Projects and File Uploads With Retrieval

Best for a library of documents you return to. Many assistants let you upload files into a project or knowledge area. When the collection is large, the app does not read every file for every question. It searches the files and pulls the most relevant passages into the context window, a technique called retrieval. This keeps the window small and lets you work with far more material than fits at once.

The trade-off: the model only sees what the search found. If an answer seems to ignore a document, name the document or the section in your question, or paste the key passage directly.

## Why Models Miscount Letters and Mangle Rare Names

Ask a model how many r's are in "strawberry" and it may get it wrong. The reason is tokenization. In `o200k_base`, the word with a space in front, " strawberry", is a single token. Without the space, it is `st | raw | berry`. Either way, the model never sees ten separate letters. It sees one or three chunks, and has to recall from training which letters those chunks contain. Counting characters inside a token is like counting the letters of a word from its sound alone.

The same mechanism affects:

* **Rare names.** "Ouagadougou" becomes `Ou | agad | oug | ou`, and a name such as "Ngozi Okonjo-Iweala" becomes eight fragments. Rare fragments are easier to misspell, swap or "correct" into a more common spelling.
* **Exact character tasks.** Reversing a word, counting characters, writing to an exact character limit or checking every letter of a code.
* **Arithmetic on long numbers.** Digits arrive in uneven chunks, so long multiplication from memory is error-prone.

The fix is to move character-level work out of the token world. Ask the model to spell the word with one letter per line before counting, ask it to write and run code if your tool can run code, and always copy names, codes and IDs from your source rather than trusting the model's version.

## Controlling Output Length

Output tokens usually cost more than input tokens, and long answers fill the window. You have two controls.

**In the prompt**, be concrete. "Keep it short" is vague. These work better:

* "Answer in at most 150 words."
* "Give exactly three bullet points, one sentence each."
* "Reply with a table of five rows and no introduction."

Models are good at following structure (number of bullets, rows, sentences) and only approximate with word counts, because they count in tokens, not words. Ask for structure when length really matters.

**In the API**, set the maximum output tokens (`max_tokens` in Anthropic's API, `max_output_tokens` in OpenAI's Responses API). This is a hard ceiling, not a target: the model does not plan its answer around it, it simply gets cut off when it reaches it. Use it as a safety net and check the stop reason. If you use reasoning models, leave room above the visible answer for thinking tokens.

## Cost-Estimate Worksheet

Prices change often and differ by model, so this worksheet leaves them as variables. Look up the current price per million input tokens and per million output tokens on your provider's pricing page, and plug them in.

```text
P_in  = price per 1,000,000 input tokens
P_out = price per 1,000,000 output tokens

Cost of one request = (input tokens × P_in + output tokens × P_out) ÷ 1,000,000
Monthly cost        = cost of one request × requests per day × working days
```

Three adjustments make it realistic:

* **Count thinking as output.** Reasoning tokens are billed as output even when hidden.
* **Count the whole history.** In a conversation through the API, every turn resends the history as input.
* **Check for discounts.** Many providers charge less for cached input (repeated prompt prefixes) or for batch jobs. Cached tokens still take up space in the window.

### Worked Example

You paste a 20,000-word report (about 26,700 tokens with the English rule) plus a 300-token prompt, and ask five questions in the same conversation. Each answer is about 800 tokens.

| Turn | Input tokens (approx.) | Output tokens |
|---|---|---|
| 1 | 27,000 | 800 |
| 2 | 27,800 + new question ≈ 27,900 | 800 |
| 3 | ≈ 28,800 | 800 |
| 4 | ≈ 29,700 | 800 |
| 5 | ≈ 30,600 | 800 |
| **Total** | **≈ 144,000** | **4,000** |

Total cost ≈ (144,000 × P_in + 4,000 × P_out) ÷ 1,000,000, which is 0.144 × P_in + 0.004 × P_out.

Two lessons jump out. First, input dominates: the report is paid for five times. Second, the "summarise, then ask" recipe changes the maths. Replace the report with a 1,500-token summary after the first turn and turns two to five cost a fraction of the input.

## Quick Reference: Do and Don't

| Situation | Do | Don't |
|---|---|---|
| Estimating size | Use 4 characters or 0.75 words per token for English; measure your own ratio for other languages | Use word counts for code, numbers or non-English text |
| Long document | Summarise first, chunk with overlap or use retrieval | Paste everything and hope |
| Important instruction | Put it at the start and repeat the question at the end | Bury it in the middle of a long paste |
| Long chat | Start a fresh chat with a short summary when it drifts | Keep one conversation going for days |
| Exact counts and names | Spell out letters, run code, copy names from the source | Trust the model's letter counts or spellings |
| Output length | Ask for bullets, rows or sentences; set a token ceiling in the API | Say "short" and expect a fixed length |
| Budget | Log the usage field and fill in the worksheet | Guess from the price of one test call |

## Prompts to Copy

**Map a long document before asking:**

```text
Summarise this document section by section. For each section give its number,
its heading and two sentences on what it says. Do not answer any other question yet.
```

**Ask with references:**

```text
Using only the document above, answer the question below. After each claim,
give the page or section number in brackets. If the document does not say,
write "not stated in the document". Question: [your question]
```

**Restart a long chat cleanly:**

```text
Write a summary of this conversation that I can paste into a new chat:
the goal, the decisions made, the facts we confirmed, and the open questions.
Keep it under 300 words.
```

**Count characters safely:**

```text
Write the word "[word]" with one letter per line, numbered. Then count how many
times the letter "[letter]" appears.
```

**Process one chunk of many:**

```text
This is part [n] of [total] of a longer document. List every deadline, amount
and named person in this part, with the section heading each comes from.
Do not summarise anything else.
```

## Common Mistakes and Troubleshooting

**The answer stops mid-sentence.** The output limit or the window was reached. Check the stop reason, raise the output ceiling if you can, shorten the input, or ask for the answer in parts ("first sections 1 to 3").

**The model ignores an instruction from early in the chat.** The conversation is long, the instruction has drifted into the middle, or the app has dropped or summarised old turns. Repeat the instruction, or restart with a summary.

**A long document gets a vague or wrong answer.** You are probably seeing the lost-in-the-middle effect. Use Recipe 1 or 3, and put the question after the document.

**The bill is higher than expected.** Usually the history is being resent on every call, outputs are long, or hidden reasoning tokens are adding up. Log the usage field per call and look for the largest numbers.

**A non-English project runs out of space faster than planned.** You used the English rule. Measure your language's tokens per page and redo the estimate.

**Names, IDs or figures come back slightly wrong.** That is tokenization at work. Copy them from the source, and ask the model to quote rather than retype.

## Action Checklist

* Paste one page of your typical material into a tokenizer tool and write down tokens per page.
* Find the context window and output limit of the model you use most, in its official documentation.
* Put key instructions first and repeat the question at the end of long prompts.
* Use "summarise, then ask" for any document over about twenty pages.
* Ask for page or section references whenever accuracy matters.
* Restart long chats with a short summary instead of letting them drift.
* Set a maximum output length in API calls and check the stop reason.
* Log input and output tokens for a week, then fill in the cost worksheet.

## Key Takeaways

* Models read tokens, not words: about four characters or three-quarters of an English word each, and often more for other languages, numbers and code.
* Count with a tokenizer tool or the provider's counting endpoint, and trust the usage field for real costs.
* The context window holds input plus output, including hidden thinking.
* Going over causes errors, cut-off answers or forgotten turns, and long inputs can be read unevenly even when they fit.
* Summarise then ask, chunk with overlap, ask for references and use retrieval for long material.
* Letter counting and rare names fail because the model sees chunks, not letters.
* Cost is input tokens times their price plus output tokens times theirs, and conversation history is paid for again on every turn.

## Wrapping Up

Tokens are the unit the model thinks in, and the context window is the desk it works on. Once you can picture both, most of the mysteries go away: the surprising bill, the forgotten instruction, the answer that stops halfway and the misspelled name all have the same root. Your next step is small. Take the longest document you work with this month, count its tokens, and try the "summarise, then ask" recipe on it. Compare the answer with what you got from a single giant paste, and you will see the difference for yourself.
