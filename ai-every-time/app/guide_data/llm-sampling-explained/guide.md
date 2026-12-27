## Introduction

Every time a language model writes a word, it rolls a die. Not a fair die: a loaded one, with a different weight on every face, and the faces are all the words it knows. The settings called temperature, top-k and top-p decide how that die is loaded and which faces are allowed to land. Together they are called **sampling**, and once you have worked through them with real numbers, a lot of puzzling model behaviour stops being puzzling.

Most people meet these settings as sliders in a playground or as lines in someone else's code: `temperature=0.7, top_p=0.9`. They copy them, they nudge them when the output feels dull or strange, and they hope. I think about these things the way a physicist would, and physicists are suspicious of hoping. So in this guide we will do what we would do with any unfamiliar machine: open the back, take one small example, and follow the numbers through by hand.

Our example is five candidate words and one sentence about the weather. By the end you will be able to compute what each setting does to those five words, predict how a model will behave when you change them, and choose sensible values for extraction, coding, brainstorming and fiction. There is a short NumPy simulator at the end, so you can check my arithmetic. Please do; it is the polite thing to do with any physicist.

## Who This Guide Is for and Prerequisites

This guide is for anyone who writes prompts or calls a model through an API and wants to understand the generation settings rather than guess at them: developers, analysts, prompt engineers, students and curious professionals. You do not need a background in machine learning.

What you need:

→ School arithmetic and a calculator with an `exp` button (the `e^x` key). A phone calculator in scientific mode is fine.
→ For the simulator, Python 3 with NumPy installed (`pip install numpy`). No GPU, no model download, no account.
→ About fifteen minutes and a cup of tea. The maths is small; the ideas are what take a moment to settle.

You will not need calculus or statistics beyond "probabilities add up to 1".

## Core Concepts: Tokens, Logits and a Probability for Every Word

A language model does one job, over and over: given the text so far, it scores every possible next **token**. A token is a piece of text, often a whole word, sometimes part of one. A modern model has a vocabulary of tens of thousands of tokens or more, and at every step it produces one score for each of them.

These raw scores are called **logits**. A logit can be any number, positive or negative. Bigger means "more likely to come next". Logits are not probabilities yet: they do not lie between 0 and 1 and they do not add up to 1. Sampling is everything that happens between the logits and the chosen token.

### Our Toy Example

Imagine the model has read the words "Tomorrow the weather will be" and must pick the next word. A real model scores its whole vocabulary, but we will pretend only five words matter. Here are their logits:

| Word | Logit |
|---|---|
| sunny | 3.0 |
| cloudy | 2.5 |
| rainy | 2.0 |
| windy | 1.0 |
| purple | -1.0 |

"Purple" is there on purpose. Real vocabularies are full of words that are grammatically possible and practically absurd, and much of sampling is about keeping them out of your sentence.

### From Logits to Probabilities: Softmax by Hand

The function that turns logits into probabilities is called **softmax**. It has two steps:

1. Raise *e* (about 2.718) to the power of each logit. This makes every number positive and stretches the gaps between them.
2. Divide each result by the total, so the numbers add up to 1.

Let us do it. With the `e^x` key:

| Word | Logit | e^logit | Probability |
|---|---|---|---|
| sunny | 3.0 | 20.09 | 20.09 / 42.74 = 0.470 |
| cloudy | 2.5 | 12.18 | 0.285 |
| rainy | 2.0 | 7.39 | 0.173 |
| windy | 1.0 | 2.72 | 0.064 |
| purple | -1.0 | 0.37 | 0.009 |
| **Total** | | **42.74** | **1.000** |

So the model thinks "sunny" has a 47% chance, "cloudy" 28.5%, and "purple" just under 1%. Notice that a gap of 0.5 in logits (sunny versus cloudy) became a ratio of about 1.65 in probability. That is what the exponential does: it turns differences in logits into ratios in probability. Keep that in mind, because temperature works by changing those differences.

## Step One: Greedy Decoding, the Simplest Rule

The simplest way to pick a word is to take the most probable one every time. This is **greedy decoding**. In our example it picks "sunny", always. Ask a hundred times, get "sunny" a hundred times.

Greedy decoding has real strengths. It is predictable, it is easy to test, and for tasks with one right answer, such as pulling an invoice number out of a document, predictability is exactly what you want. In the Hugging Face `transformers` library, `model.generate(..., do_sample=False)` is greedy, and many APIs behave nearly greedily at temperature 0.

### Why Greedy Is Not Enough

Greedy has two weaknesses. The first is that it is short-sighted: picking the best word at each step does not always give the best sentence overall, because a slightly less likely word now can lead to a much better continuation later.

The second is that greedy text tends to repeat itself. Once a model has written a phrase, that phrase often becomes the most likely continuation again, and greedy decoding cannot step out of the loop. If you have ever seen a small model write "the best way to learn is to learn the best way to learn", you have met this. Sampling, which picks words at random in proportion to their probabilities, is the usual cure, and the remaining steps are about controlling that randomness.

## Step Two: Temperature Scaling

**Temperature**, written T, is one number that divides every logit before softmax. That is the whole trick:

`probability = softmax(logits / T)`

Dividing by a small T (below 1) makes the gaps between logits bigger, so the top word pulls further ahead. Dividing by a large T (above 1) makes the gaps smaller, so the probabilities even out. The name comes from physics, by the way: the same formula, the Boltzmann distribution, describes how particles spread over energy levels. Cold systems sit in their lowest state; hot systems explore. I promise that is the only thermodynamics in this guide.

### The Numbers at T = 0.2, 1 and 1.5

Here is our example at three temperatures. To compute the T = 0.2 column yourself, divide each logit by 0.2 (giving 15, 12.5, 10, 5 and -5), then do softmax as before. A handy trick: subtract the largest value first (giving 0, -2.5, -5, -10, -20) so the exponentials stay small. The answer does not change.

| Word | Logit | T = 0.2 | T = 1 | T = 1.5 |
|---|---|---|---|---|
| sunny | 3.0 | 0.918 | 0.470 | 0.390 |
| cloudy | 2.5 | 0.075 | 0.285 | 0.280 |
| rainy | 2.0 | 0.006 | 0.173 | 0.200 |
| windy | 1.0 | 0.000 | 0.064 | 0.103 |
| purple | -1.0 | 0.000 | 0.009 | 0.027 |

Read the rows from left to right:

- At **T = 0.2**, "sunny" takes almost 92% of the probability. The model is nearly greedy.
- At **T = 1**, you get the model's own probabilities, unchanged. This is the neutral setting.
- At **T = 1.5**, the distribution flattens. "Sunny" drops to 39%, and "purple" triples, from 0.9% to 2.7%.

That last number is worth a moment. In a 500-word answer at T = 1.5, the model makes 500 of these choices. Even if each absurd option is only a few per cent likely, the chance that *none* of them lands over 500 draws becomes small. This is why high temperatures produce text that starts well and wanders off into nonsense.

### What Temperature Does Not Do

Temperature never changes the *order* of the words. "Sunny" is the favourite at every temperature, and "purple" is always last. Temperature only changes how sure the model is about that order. It does not make the model cleverer, more original or better informed. A model that does not know a fact will not find it at T = 1.3; it will just produce a wider variety of wrong answers.

Two more details. Temperature 0 cannot literally be computed (you would divide by zero), so most software treats it as "use greedy decoding". And most APIs cap the range: commonly 0 to 1 or 0 to 2, depending on the provider.

## Step Three: Top-k, Keep the k Best Words

Temperature reshapes the whole distribution, but it never removes anything: "purple" always keeps some probability. **Top-k** sampling removes words outright. The rule:

1. Sort the words by probability.
2. Keep the k most probable and throw the rest away.
3. Renormalise: divide the survivors by their total, so they add up to 1 again.
4. Sample from the survivors.

With k = 3 at T = 1, we keep sunny, cloudy and rainy. Their probabilities add up to 0.470 + 0.285 + 0.173 = 0.928, so we divide each by 0.928:

| Word | Before (T = 1) | After top-k, k = 3 |
|---|---|---|
| sunny | 0.470 | 0.506 |
| cloudy | 0.285 | 0.307 |
| rainy | 0.173 | 0.186 |
| windy | 0.064 | 0 |
| purple | 0.009 | 0 |

"Purple" is now impossible, and so, sadly, is "windy".

### The Weakness of a Fixed k

The problem with top-k is that k does not know how confident the model is. When the model is sure, as in "The capital of France is", one word deserves nearly all the probability, and k = 40 lets 39 poor options in. When the model is genuinely unsure, as in "My favourite colour is", dozens of words are reasonable, and k = 3 throws most of them away. A fixed number of survivors suits neither case. Top-k is still useful as a safety net, and local runners such as llama.cpp turn it on by default, but the next step usually does the real work.

## Step Four: Top-p (Nucleus) Sampling

**Top-p**, also called **nucleus sampling**, keeps the smallest set of words whose probabilities add up to at least p. The rule:

1. Sort the words by probability, most likely first.
2. Add up the probabilities one by one (the running total is the cumulative probability).
3. Stop at the first word where the running total reaches p. Keep it and everything above it.
4. Renormalise the survivors and sample.

### Worked Example

Take top-p = 0.9 at T = 1. The running totals are:

| Word | Probability | Running total | Kept? |
|---|---|---|---|
| sunny | 0.470 | 0.470 | yes |
| cloudy | 0.285 | 0.755 | yes |
| rainy | 0.173 | 0.928 | yes, total passes 0.9 here |
| windy | 0.064 | 0.991 | no |
| purple | 0.009 | 1.000 | no |

Three words survive, and after renormalising we get exactly the same numbers as top-k with k = 3: 0.506, 0.307 and 0.186. In this case the two methods agree. Now watch what happens when the model's confidence changes.

### Why the Nucleus Adapts

Run the same top-p = 0.9 on the other two temperature columns:

- At **T = 0.2**, "sunny" alone has 0.918, which already passes 0.9. The nucleus is **one word**. Top-p behaves like greedy decoding.
- At **T = 1.5**, the running totals are 0.390, 0.670, 0.870, then 0.973. The nucleus is **four words**: sunny, cloudy, rainy and windy, renormalised to 0.401, 0.287, 0.206 and 0.106. "Purple" is still cut.

So top-p keeps few words when the model is confident and more when it is unsure. That is exactly the behaviour top-k lacked, and it is why top-p values between 0.9 and 0.95 are common defaults. A top-p of 1.0 switches it off, since every word is needed to reach a total of 1.

## Step Five: Min-p and Repetition Penalties, Briefly

Two more controls appear often enough in local tools and open-model servers that you should recognise them.

### Min-p

**Min-p** sets the cut-off relative to the top word: keep every word whose probability is at least min-p times the probability of the most likely word. With min-p = 0.1 at T = 1, the threshold is 0.1 × 0.470 = 0.047. Sunny, cloudy, rainy and windy (0.064) pass; purple (0.009) does not. The survivors renormalise to 0.474, 0.287, 0.174 and 0.064.

Like top-p, min-p adapts: a confident top word raises the bar, an unsure one lowers it. Its fans like that it holds up well at higher temperatures, which makes it popular for creative writing with open models. It is available in llama.cpp (`--min-p`, default 0.05 at the time of writing), Ollama and Hugging Face `transformers` (`min_p`). Hosted chat APIs often do not offer it.

### Repetition, Frequency and Presence Penalties

Penalties lower the logits of tokens that have already appeared, to fight the loops we met in Step One. They come in two families:

- A **repetition penalty** (llama.cpp, Hugging Face) divides the logit of every token already used by a number such as 1.1 or 1.3 (or multiplies it, if the logit is negative). If "sunny" was used earlier and the penalty is 1.3, its logit falls from 3.0 to 3.0 / 1.3 = 2.31, below cloudy's 2.5. After softmax, cloudy becomes the favourite at 0.372, with sunny at 0.307. A value of 1.0 means no penalty.
- **Frequency** and **presence** penalties (common in OpenAI-style APIs) subtract from the logit instead. A frequency penalty subtracts more each time the token repeats; a presence penalty subtracts a fixed amount once a token has appeared at all.

Use penalties gently. A model writing about the weather needs to say "weather" more than once, and a strong penalty forces awkward synonyms. In code, it is worse: a variable name has to repeat exactly, so keep penalties off or at their defaults for coding.

## The Order of Operations Matters

When several settings are on at once, they are applied one after another, and the order changes the result. In Hugging Face `transformers`, temperature is applied first, then top-k, then top-p, then min-p. The llama.cpp server's default chain applies penalties first, then top-k, top-p and min-p, and temperature last of all.

Does it matter? Sometimes. Top-k does not care where temperature comes, because temperature never changes the ranking. But top-p does: we just saw that the nucleus at T = 1.5 holds four words while at T = 1 it holds three. So `temperature=1.5, top_p=0.9` can mean slightly different things in two different tools. You do not need to memorise the orders; you need to remember that they exist, and to change one setting at a time when you test.

## Step Six: Seeds, and Why T = 0 Is Still Not Always Deterministic

### Seeds

The "random" in sampling comes from a pseudo-random number generator, and a generator started from the same **seed** produces the same sequence of numbers. In the simulator below, `seed=42` gives the same 10,000 draws every time you run it. Local tools let you set a seed, and so do some APIs, which is helpful when you want to reproduce a result or compare two prompts fairly. On hosted APIs, treat a seed as best effort, not a guarantee; check the documentation of the API you use for what it promises.

### Why Zero Is Not Quite Zero

You might expect temperature 0 to give the same answer every time, since greedy decoding has no randomness in it. On your own machine, running one request at a time, it usually does. On a hosted API it often does not, and the reason is a lovely piece of numerical physics.

Computers add decimal numbers with limited precision, so (a + b) + c can differ from a + (b + c) in the last few digits. A large model adds up billions of numbers for every token. On a busy server your request is batched with other people's, and the size and make-up of that batch can change the order in which the additions happen. The logits come out very slightly different. Usually that changes nothing, but when two words are nearly tied, say 2.5000001 against 2.4999999, a tiny difference flips the winner. From that token on, the text goes its own way. Researchers at Thinking Machines Lab wrote a clear account of this in 2025 ("Defeating Nondeterminism in LLM Inference"), identifying batching as the main cause.

The practical lesson: low temperature makes output *more* consistent, not perfectly repeatable. If your system needs identical outputs, store the outputs. Do not rely on regenerating them.

## Step Seven: Which Settings Suit Which Job

There is no single correct setting, but there are sensible starting points. Treat these as places to begin testing, not laws of nature, and check them against your own examples:

| Job | Temperature | Top-p / min-p | Why |
|---|---|---|---|
| Extraction and classification | 0 to 0.2 | leave at default | One right answer; you want the top word every time |
| Coding | 0 to 0.4 | leave at default; no penalties | Code must be exact; names repeat on purpose |
| Summaries and factual Q&A | 0.2 to 0.5 | leave at default | Mostly the obvious word, with a little room to phrase naturally |
| General chat | the provider's default | the provider's default | Defaults are usually tuned for this |
| Brainstorming | 0.9 to 1.2 | top-p 0.9 to 0.95, or min-p 0.05 to 0.1 | Variety, with a cut-off that keeps out the absurd tail |
| Fiction and poetry | 0.8 to 1.2 | min-p 0.05 to 0.1 where offered | Surprising word choices, still grammatical |

For brainstorming, a better trick than raising temperature is often to ask for more ideas in one request ("give me 20, each from a different angle") and then pick. Variety from the prompt is controlled; variety from the die is not.

### When the Dial Is Hidden or Fixed

A growing number of tools do not let you touch these settings at all, and you should not take it personally. Consumer chat apps generally hide them. Several current models also restrict them through the API, especially models that reason before they answer. At the time of writing, for example: OpenAI's GPT-5 family accepts `temperature` and `top_p` only in some configurations (on later versions, only with reasoning effort set to none) and rejects them otherwise; Google's Gemini 3 developer guide strongly recommends leaving temperature at its default of 1.0 and warns that lower values can cause looping or worse reasoning; and Anthropic's documentation says some Claude models accept `temperature` or `top_p` but not both in one request, while its newest models return an error if the request contains `temperature`, `top_p` or `top_k` at all. These rules change between model versions, so read the documentation for the exact model you call.

When the dial is fixed, your control moves to the prompt: give examples of the output you want, ask for a fixed format, and ask for several options when you want variety.

## A Short NumPy Simulator

Here is everything in this guide as one small program. It recomputes every table above and draws 10,000 samples so you can see the probabilities turn into counts. Save it as `sampler.py` and run `python sampler.py`.

```python
import numpy as np

words = ["sunny", "cloudy", "rainy", "windy", "purple"]
logits = np.array([3.0, 2.5, 2.0, 1.0, -1.0])

def softmax(z, temperature=1.0):
    z = z / temperature
    e = np.exp(z - z.max())          # subtract the max so exp() never overflows
    return e / e.sum()

def filter_probs(p, top_k=None, top_p=None, min_p=None):
    keep = np.ones_like(p, dtype=bool)
    order = np.argsort(p)[::-1]      # most likely first
    if top_k is not None:
        keep[order[top_k:]] = False
    if top_p is not None:
        cum = np.cumsum(p[order])
        cut = np.searchsorted(cum, top_p) + 1   # smallest set reaching top_p
        keep[order[cut:]] = False
    if min_p is not None:
        keep &= p >= min_p * p.max()
    q = np.where(keep, p, 0.0)
    return q / q.sum()               # renormalise what survived

def sample(temperature=1.0, n=10_000, seed=42, **kw):
    if temperature == 0:             # greedy: always the top word
        return {words[int(np.argmax(logits))]: n}
    q = filter_probs(softmax(logits, temperature), **kw)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(words), size=n, p=q)
    return {w: int((picks == i).sum()) for i, w in enumerate(words)}

for t in [0.2, 1.0, 1.5]:
    print(f"T={t}:", np.round(softmax(logits, t), 3))
print("top_k=3:", np.round(filter_probs(softmax(logits), top_k=3), 3))
print("top_p=0.9 at T=1.5:", np.round(filter_probs(softmax(logits, 1.5), top_p=0.9), 3))
print("min_p=0.1:", np.round(filter_probs(softmax(logits), min_p=0.1), 3))
print("10,000 draws at T=1.5:", sample(1.5))
print("10,000 draws, T=1.5, top_p=0.9:", sample(1.5, top_p=0.9))
```

With NumPy's default generator (`default_rng`) and seed 42, the last two lines print:

```text
10,000 draws at T=1.5: {'sunny': 3921, 'cloudy': 2844, 'rainy': 1969, 'windy': 984, 'purple': 282}
10,000 draws, T=1.5, top_p=0.9: {'sunny': 4044, 'cloudy': 2896, 'rainy': 2029, 'windy': 1031, 'purple': 0}
```

At T = 1.5 the weather was purple 282 times out of 10,000. Add top-p = 0.9, and purple disappears completely while the other four words barely change. That one pair of lines is the best argument I know for a cut-off.

### How the Simulator Maps to Real Models

A real model does exactly this, with two differences: the logits come from the neural network instead of a hand-typed list, and there are tens of thousands of them, recomputed after every token. Then the chosen token is added to the text, and the whole process runs again for the next one.

## Experiments to Run

Work through these with the simulator. Each takes a minute or two.

- [ ] Change `logits` so that sunny and cloudy are tied at 3.0. Run greedy (`sample(0)`) and see which one `argmax` picks. Then think about what a tiny rounding error would do.
- [ ] Print the probabilities at T = 0.5, 2 and 5. At what temperature does "purple" pass 10%?
- [ ] Run `sample(1.0, seed=1)` and `sample(1.0, seed=2)`. The counts differ a little; that is ordinary sampling noise. Run seed 1 twice and confirm the results are identical.
- [ ] Find a top-p value that keeps exactly two words at T = 1. (Hint: look at the running totals.)
- [ ] Compare `top_k=3` and `top_p=0.9` at T = 0.2, 1 and 1.5. Write down how many words each keeps.
- [ ] Add a `repetition_penalty` argument that divides sunny's logit by 1.3 before softmax, and check you get 0.307 for sunny and 0.372 for cloudy.
- [ ] If you have an API key or a local model, ask the same short creative question ten times at T = 0.2 and ten times at T = 1.2, and compare how many distinct answers you get.

## Common Mistakes

**Changing temperature and top-p together.** Both control randomness, and they interact, as the T = 1.5 example showed. If you change both and the output improves, you do not know which one helped. Change one, keep the other at its default. Some providers recommend this in their documentation, and some newer models refuse requests that set both.

**Raising temperature to "be creative" with facts.** High temperature does not add knowledge; it adds randomness. For factual work, a higher temperature mostly means more confident-sounding mistakes. If you want a more interesting answer, ask for one in the prompt.

**Expecting temperature 0 to be perfectly repeatable.** As Step Six explained, hosted models can still vary at T = 0. Build tests that check properties of an answer (the format, the fields, the facts) rather than exact strings.

**Copying settings between models.** A temperature of 0.7 on one model is not the same as 0.7 on another, because the logits themselves come out on different scales. Some recent models are tuned to work best at their default. Start from the provider's recommendation for each model.

**Using a strong repetition penalty for code or data.** Code, JSON and tables repeat tokens by design. Penalties break them in quiet, irritating ways, such as a key name that is spelled slightly differently halfway down.

**Forgetting the settings in production.** The playground's sliders do not travel with your prompt. Write the settings down next to the prompt in your code or configuration, so the behaviour you tested is the behaviour you ship.

## Key Takeaways

- A model produces a **logit** for every token; **softmax** turns logits into probabilities by exponentiating and dividing by the total.
- **Greedy decoding** always takes the top token: predictable, but prone to loops.
- **Temperature** divides the logits before softmax. Below 1 sharpens, above 1 flattens, and the ranking never changes.
- **Top-k** keeps a fixed number of words; **top-p** keeps the smallest set reaching a total probability, so it adapts to the model's confidence; **min-p** keeps words relative to the top word.
- **Penalties** fight repetition but can break code and data.
- **Seeds** make local sampling repeatable; on hosted APIs even T = 0 is consistent rather than guaranteed identical.
- Use low temperature for extraction and code, defaults for chat, and higher temperature with a cut-off for brainstorming and fiction. Change one setting at a time.
- Many current models and apps hide or fix these settings. When they do, steer with the prompt.

## Wrapping Up

You have taken a loaded die apart. Five words, one exponential and a few divisions were enough to explain why low temperature is dull, why high temperature wanders off into purple weather, why top-p usually beats a fixed top-k, and why "deterministic" deserves quotation marks on a busy server. Run the simulator, try the experiments, and next time you see `temperature=0.7, top_p=0.9` in someone's code, you will know exactly what it does to their words. Patience and work get through anything, as the Russian saying goes. Even softmax.
