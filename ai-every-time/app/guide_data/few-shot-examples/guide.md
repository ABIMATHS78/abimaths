## Introduction: Three Examples Can Fix a Prompt, or Quietly Break It

A newsroom I work with wanted short, punchy headlines for its live blog. The first prompt said "Write a headline under 70 characters in our house style." The results were fine but bland. So the editor pasted in three headlines she loved. All three started with "How". All three were about council budgets. The next fifty headlines the model wrote started with "How", and a story about a footy grand final came back as "How the Grand Final Was Won on a Wet Tuesday Night". The final was on a Saturday. Nobody had asked for "How". The examples had asked for it.

That is the whole story of few-shot prompting in one paragraph. **Examples are the strongest signal you can put in a prompt.** The model reads them more carefully than your instructions, and it copies what they have in common, whether you meant those things or not. Pick them well and you get the format, tone and judgement you want in a few lines. Pick them carelessly and you get clones.

This cheat sheet is the reference card I wish that editor had. It covers when examples beat instructions and when they hurt, how many to use, which ones to pick, how to format them so the model never confuses an example with the real input, how order and label balance change the answers, and how to prove with a small test that your examples actually helped. Small tweak, big difference, but only if you check the difference.

### Who This Cheat Sheet Is for

It is written for beginners who already write prompts for real work: sorting reader emails, pulling facts out of press releases, rewriting copy into a house style, drafting replies. You do not need to code, although one optional section has a short Python loop for testing. Everything here works with any chat assistant or API, because every major model learns from examples placed in the prompt. Where a provider gives its own advice, I point to it.

### Words You Will Meet

| Term | Meaning |
| --- | --- |
| Zero-shot | A prompt with instructions only, no examples |
| One-shot | A prompt with one example |
| Few-shot (or multishot) | A prompt with several examples, usually 2 to 8 |
| Example (or demonstration) | One input paired with the output you want for it |
| Label | The answer in a classification example, such as `complaint` or `tip` |
| Test set | A small list of real inputs with known good answers, kept out of the prompt, used to score it |

## When Examples Beat Instructions, and When They Hurt

Examples and instructions do different jobs. Instructions say what to do. Examples show what "done well" looks like. Some things are far easier to show than to describe.

### Examples Win When

- **The format is fiddly.** A JSON shape, a table layout, a byline style, a date format. One example shows it faster than a paragraph of rules.
- **The tone is hard to name.** "Warm but not gushing" means different things to different people. Two sample replies settle it.
- **The edge cases need judgement.** Is a reader saying "your article got my name wrong" a correction request or a complaint? An example decides it once, for every future case.
- **The categories overlap.** When labels sit close together, examples draw the line between them better than definitions do.

### Examples Hurt When

- **They all share something you did not intend.** Same length, same opening word, same topic, same label. The model treats any shared feature as a rule. This is **copying**.
- **They narrow the answers.** If every example sorts into two of your five categories, the model rarely picks the other three. This is **narrowing**.
- **The task needs fresh thinking.** For brainstorming or open writing, examples pull every answer towards them. You asked for ten ideas and got ten cousins of your example.
- **An example leaks into the answer.** The model reuses a name, number or quote from an example in its reply to the real input. In a newsroom that is how a wrong fact gets published.
- **The instructions already work.** Modern models follow clear instructions well. If a zero-shot prompt passes your test set, examples only add length and new ways to go wrong.

Here is what copying and narrowing look like in a reader-email sorter:

```text
Q: Coverage was one-sided.            A: complaint
Input: Coverage was lazy.             Output: complaint
Q: Coverage was one-sided and lazy.   A: complaint
Your obituary for Margaret Doyle says she died in 1987. It was 1978.
```

Same label three times, mixed formats, and the real input runs straight on with no tag. The model answers `complaint`. The right answer is `correction`, because the reader is pointing out a wrong fact. The fixed version, with every label shown and the input in its own tag, is Template 1 near the end.

A good habit: start zero-shot with clear instructions, test, and add examples only to fix a specific failure you can name. "The dates come back in three formats" is a reason. "Examples are best practice" is not.

### A Note on Models That Think Before Answering

Reasoning models (the ones that work through a problem before replying) usually do well with a clear goal, constraints and output format, and many tasks need no examples at all. When you do add examples for them, Anthropic's prompting guide suggests showing each one as a problem, the method to apply and the expected answer, so the example shapes the approach rather than just the final line. Either way, test both versions rather than assuming.

## The Cheat Sheet: Do and Don't

| Topic | Do | Don't |
| --- | --- | --- |
| How many | Start with 3 to 5; add more only if the test score rises | Paste 20 because more feels safer |
| Which | Pick real, varied inputs, including hard ones | Pick three easy, typical cases |
| The "no" case | Include one tricky input that should get `other`, `none` or "not a match" | Show only positive matches |
| Labels | Cover every label at least once, roughly balanced | Let one label make up most of the examples |
| Length and style | Vary length, topic and wording across examples | Use examples that all look alike |
| Format | Wrap each example in tags, with the same fields every time | Mix "Q:/A:" in one and "Input/Output" in the next |
| Separation | Put the real input in its own tag, after the examples | Run the real input straight on after the last example |
| Order | Mix labels and end on a typical case; test two orders | Group all examples of one label at the end |
| Facts | Use made-up or clearly marked sample content | Use real names and numbers the model might reuse |
| Testing | Score with and without examples on the same test set | Judge by reading two or three outputs |

## How Many Examples to Use

There is no magic number, but there is a sensible starting point. Anthropic's prompting guide suggests 3 to 5 examples for best results, and that matches what I see in practice.

| Task | Good starting point | Why |
| --- | --- | --- |
| Formatting only (dates, JSON, bylines) | 1 to 2 | The shape is all the model needs |
| Tone or house style | 2 to 3, deliberately different | Shows the voice without one topic dominating |
| Classification with 3 to 6 labels | One per label, plus one tricky case | Every label is visible and the hard line is drawn |
| Extraction (names, dates, amounts) | 2 to 3, one with missing fields | Teaches what to do when a field is absent |
| Rewriting (headlines, summaries) | 3 to 4, varied in length and topic | Prevents copying the opening or the subject |

Two rules of thumb sit behind the table. First, each extra example should earn its place by fixing a failure on your test set. Second, examples cost tokens on every single call, so in a high-volume pipeline a long example block costs real money and adds delay. When your examples have grown past ten, it is often a sign that the instructions are missing a rule you could simply write down.

## Choosing Examples: Diverse, Hard and Honest

The examples you choose matter more than how many you choose. Think of them as a small, careful sample of the real inputs, not a showcase of your best work.

### Make Them Diverse

Vary everything that should not matter, so the model learns that it does not matter:

- **Length**: one short input, one long one.
- **Topic**: sport, politics, weather, not three council stories.
- **Wording**: formal, casual, a typo or two if real inputs have them.
- **Answer shape**: if headlines can start with a name, a number or a verb, show all three.

Then keep constant only what should be constant: the output format and the quality bar.

### Make Some of Them Hard

Easy examples teach the model what it already knows. The useful examples sit on the borders between categories. In a reader-email classifier with the labels `correction`, `tip`, `complaint`, `subscription` and `other`, the hard cases look like this:

- "You spelt my mum's name wrong in the obituary." (A correction, even though the reader is upset.)
- "Why does your paywall block me after I paid?" (Subscription, not complaint.)
- "Great piece on the bushfire recovery, keep it up!" (Other. Praise is not a tip.)

### Always Include a Tricky "No" Case

This is the single most useful tweak in this guide. If every example shows a match, the model learns that everything is a match. Add one example where the right answer is `other`, `none`, an empty list or "not relevant", and make it a near miss: an input that looks like it belongs but does not.

For an extraction prompt that pulls the quoted person and their job title from a press release, the "no" case is a release with no direct quote at all, and the expected output is an empty list. Without it, the model will often invent a quote from the paraphrased text. With it, it learns that "nothing here" is an acceptable answer.

### Keep Them Honest

- **Use correct answers.** Wrong labels confuse the model and your colleagues alike.
- **Do not reuse test cases.** If an input is in your examples, it cannot also be in your test set, or your score will flatter you.
- **Use sample content.** Write examples with invented names, places and figures, or mark them clearly as samples, so a real fact from an example cannot slip into a real answer.

## Formatting: Tags and Consistent Fields

Formatting is where most beginner prompts quietly fail. The model needs to see three things clearly: where the instructions end, where each example starts and stops, and where the real input is.

### Use Tags and Use Them the Same Way Every Time

XML-style tags work well with every major model, and Anthropic's guide specifically recommends wrapping each example in `<example>` tags and the set in `<examples>`. The tag names do not have to be special words; what matters is that they are consistent.

```text
<examples>
<example>
<email>Your obituary for Margaret Doyle says she died in 1987. It was 1978.</email>
<label>correction</label>
</example>
<example>
<email>I paid for a year but the site still says my trial ended.</email>
<label>subscription</label>
</example>
</examples>
```

Every example has the same two fields, in the same order, with the same tag names. If one example uses `<label>` and another uses `<category>`, the model has to guess whether that difference means something.

### Separate the Real Input from the Examples

Put the real input in its own tag, after the examples, and say plainly which one to answer:

```text
Now classify the email inside <input>. Reply with the label only.

<input>
{reader_email}
</input>
```

Without that separation, models sometimes answer the last example again, or treat your real input as one more example to admire rather than a task to complete.

### Match the Example Output to the Output You Want

If you want the answer as a bare label, the examples should show a bare label, not "The label is: correction." If you want JSON, every example output should be valid JSON with the same keys. The model will match the examples more faithfully than it matches your written format rule, so make them agree.

## Order and Label Balance

Models are sensitive to the order of examples. Research on few-shot classification (for example Zhao and colleagues' 2021 paper "Calibrate Before Use") found two biases worth knowing by name:

- **Majority label bias**: the model leans towards whichever label appears most often in the examples.
- **Recency bias**: the model leans towards the labels of the examples nearest the end.

A related study by Lu and colleagues in 2022 showed that simply reordering the same examples could move a model's accuracy a long way. Larger, newer models are less fragile than the ones in those papers, but the direction of the effect is still worth guarding against.

### What to Do About It

1. **Balance the labels.** Roughly one example per label. If one category is rare in real life, still show it once.
2. **Mix the order.** Do not put all the `complaint` examples together, and do not end on a run of the same label.
3. **End on a typical case.** Finish with a common, representative input rather than a weird one, so the last thing the model sees looks like what is coming.
4. **Test two orders.** Run your test set with the examples in two different orders. If the score jumps around, your examples are doing too much work and need more variety or clearer instructions.

## Examples by Task Type

Different tasks need different kinds of examples. Here is what each one should show.

| Task | What the examples must show | The tricky case to include |
| --- | --- | --- |
| Classification | Every label, roughly balanced, with border cases | An input that looks like one label but is another, or `other` |
| Extraction | The exact output shape, including empty fields | An input where a field is missing, expected as `null` or `[]` |
| Rewriting | Varied inputs, outputs that keep the facts and change the style | A long, messy input that must be cut hard |
| Tone | Two or three replies with the same voice on different topics | An angry message that still gets a calm reply |

### Extraction Example

```text
Extract every direct quote from the press release inside <input>.
Return JSON: a list of objects with "speaker", "role" and "quote".
If there is no direct quote, return [].

<examples>
<example>
<release>"We expect the bridge to reopen in March," said Priya Natarajan, the council's chief engineer.</release>
<output>[{"speaker": "Priya Natarajan", "role": "chief engineer", "quote": "We expect the bridge to reopen in March."}]</output>
</example>
<example>
<release>The council confirmed the bridge will stay closed while engineers assess the damage.</release>
<output>[]</output>
</example>
</examples>

<input>
{press_release}
</input>
```

The second example is the "no" case. It teaches that a paraphrase is not a quote.

### Tone Example

For tone, vary the topic and keep the voice. Two replies to readers, one about a delivery problem and one about a factual complaint, both short, both thanking the reader, both offering a next step, neither using exclamation marks. The model picks up the shared voice and ignores the different topics, because the topics differ.

## The Before/After Test

Here is the part people skip, and it is the part that matters most. A prompt with examples can feel better while scoring worse. The only way to know is to test both versions on the same inputs.

### Step by Step

1. **Collect 20 real inputs** you did not use as examples. Include typical cases, border cases and a few "no" cases. For more on building one, see [Test Your Prompt Before You Trust It](/guides/test-your-prompt-before-you-trust-it-build-a-20-case-test-set-and-score-every).
2. **Write the right answer for each** before you run anything, so the outputs cannot sway you.
3. **Run the zero-shot prompt** on all 20 and score it.
4. **Run the few-shot prompt** on the same 20 and score it.
5. **Read the failures, not just the score.** Did the examples fix the problem you added them for? Did they cause a new one, such as copying an opening word?
6. **Change one thing at a time.** Swap one example, change the order, or add the "no" case, then run all 20 again.

### A Small Python Loop

If you use an API, this loop does the scoring for a classifier. Replace `ask()` with a call to your provider's SDK.

```python
import csv

def ask(prompt: str) -> str:
    """Send the prompt to your model and return its text reply."""
    raise NotImplementedError("call your provider's SDK here")

def score(template: str, cases: list[dict]) -> int:
    correct = 0
    for case in cases:
        reply = ask(template.replace("{reader_email}", case["email"]))
        got = reply.strip().lower()
        if got == case["label"].strip().lower():
            correct += 1
        else:
            print(f"MISS expected={case['label']} got={got!r} :: {case['email'][:60]}")
    return correct

with open("test_set.csv", newline="", encoding="utf-8") as f:
    cases = list(csv.DictReader(f))  # columns: email,label

zero = open("prompt_zero_shot.txt", encoding="utf-8").read()
few = open("prompt_few_shot.txt", encoding="utf-8").read()
print("zero-shot:", score(zero, cases), "/", len(cases))
print("few-shot: ", score(few, cases), "/", len(cases))
```

Run it two or three times, because model outputs vary a little from run to run. If few-shot does not beat zero-shot clearly, keep the shorter prompt.

## Copy-Ready Templates

### Template 1: Classification

```text
You sort reader emails for a newsroom.
Labels:
- correction: the reader says a published fact is wrong
- tip: the reader offers new information for a possible story
- complaint: the reader is unhappy with coverage or conduct, with no factual error
- subscription: payments, logins, delivery or access
- other: anything else, including praise

<examples>
<example>
<email>You spelt my mother's name wrong in Saturday's obituary. It's Siobhan, not Shivon.</email>
<label>correction</label>
</example>
<example>
<email>Great piece on the flood recovery. Keep it up.</email>
<label>other</label>
</example>
<example>
<email>The paywall still blocks me after I renewed yesterday.</email>
<label>subscription</label>
</example>
<example>
<email>There are trucks dumping soil by the creek on Mill Road every night this week.</email>
<label>tip</label>
</example>
<example>
<email>Your coverage of the stadium vote was one-sided and lazy.</email>
<label>complaint</label>
</example>
</examples>

Classify the email inside <input>. Reply with the label only.

<input>
{reader_email}
</input>
```

### Template 2: Rewriting into a House Style

```text
Rewrite the headline inside <input> in our house style:
sentence case, under 70 characters, active voice, no question marks.
Keep every fact. Do not copy wording from the examples.

<examples>
<example>
<draft>Local Council Votes On New Budget After Long Debate Lasting Into Night</draft>
<headline>Council passes budget after late-night debate</headline>
</example>
<example>
<draft>Is The Rain Finally Over? Bureau Says Dry Week Ahead For The City</draft>
<headline>Dry week ahead as rain eases, bureau says</headline>
</example>
<example>
<draft>Three People Taken To Hospital After Two-Car Crash On Highway</draft>
<headline>Three hurt in two-car highway crash</headline>
</example>
</examples>

<input>
{draft_headline}
</input>
```

Notice that the three headlines start with a noun, an adjective and a number. That is deliberate.

### Template 3: Ask the Model to Check Your Examples

Before you trust a new set, ask a model to review it. Anthropic's guide suggests exactly this: asking the model to evaluate examples for relevance and diversity.

```text
Here are the examples I plan to use in a prompt for {task}.
<examples>
{your_examples}
</examples>
List anything they share that the real inputs might not:
length, opening words, topic, label, tone, names or numbers.
Then suggest one tricky input that should get the answer "{no_answer}".
```

## Common Mistakes

- **Three near-identical examples.** The model copies whatever they share. Vary length, topic and opening.
- **No "no" case.** The model finds a match in everything. Add one near miss with an empty or `other` answer.
- **Unbalanced labels.** Four `complaint` examples and one of everything else tilts the answers towards complaints.
- **Examples that disagree with the instructions.** The instructions say "label only" and the examples say "The label is: tip." The examples win.
- **Real facts in examples.** A real name or figure from an example turns up in an unrelated answer. Use sample content.
- **The real input looks like another example.** Without its own tag and a clear "now answer this", the model may skip it or repeat an example.
- **Test cases inside the examples.** Your score looks perfect and means nothing. Keep the two lists apart.
- **Judging by feel.** Reading three good outputs is not a test. Score the same 20 inputs before and after.
- **Never pruning.** Examples pile up over months. Every so often, remove one and see whether the score drops. If it does not, leave it out.

## Checklist Before You Ship a Few-Shot Prompt

- [ ] I tried the prompt zero-shot first and can name the failure the examples fix.
- [ ] I have 3 to 5 examples, or a test result that justifies more.
- [ ] The examples vary in length, topic and wording.
- [ ] Every label appears at least once, roughly balanced.
- [ ] At least one example is a tricky "no" case.
- [ ] Each example is wrapped in the same tags with the same fields.
- [ ] The real input sits in its own tag after the examples, with a clear instruction.
- [ ] Example outputs match the exact output format I want.
- [ ] Examples use sample content, not real names or figures.
- [ ] No example is also in my test set.
- [ ] I scored zero-shot and few-shot on the same 20 inputs, and tried two orders.

## Key Takeaways

- Examples are the loudest part of a prompt: the model copies what they have in common.
- Start zero-shot, then add examples to fix a named failure.
- Three to five varied, hard and honest examples beat a long list of easy ones.
- One tricky "no" case stops the model from finding a match in everything.
- Consistent tags and a separate input tag keep examples and real work apart.
- Balance labels and mix the order to avoid majority and recency bias.
- Prove it: score both versions on the same small test set.

## Wrapping Up and Next Steps

Few-shot prompting is like tuning a guitar by ear. You do not swap the whole instrument when one string is off; you turn one peg a little, listen, and turn again. Each example is a peg. Change one, run your 20 cases, and keep the change only if it sounds better.

Pick one prompt you use every week. Write down the one thing it gets wrong most often, find two real inputs that show the problem, and turn them into examples with a "no" case beside them. Then run the before/after test. If you want a refresher on the instructions that sit above the examples, read [One Good Prompt: Five Rules and One Template](/guides/one-good-prompt-five-rules-and-one-template-that-fix-generic-answers). For provider-specific advice, see Anthropic's [prompting best practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices) and OpenAI's [prompt engineering guide](https://developers.openai.com/api/docs/guides/prompt-engineering).

Once a fixed set works, a natural next step for high-volume work is choosing examples per input: keep a bank of 50 labelled examples and pick the few most similar to each new input. Test that the same way. Small tweak, big difference.
