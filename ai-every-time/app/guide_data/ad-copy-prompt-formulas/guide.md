## Introduction to Ad Copy Prompt Formulas

**Ad copy prompt formulas** are reusable prompts that hand an AI model the same things a good copywriter needs before writing a single word: who the ad is for, what hurts, what you are offering, why anyone should believe you, how your brand talks and how much space the platform gives you. Type "write me a Facebook ad for my juice brand" and you get the beige, exclamation-mark-heavy copy everyone else is scrolling past. Give the model a proper brief and a proven structure, and the first draft starts sounding like a brand with a pulse.

Here is the honest truth every copywriter learns sooner or later: the model is not the problem. The brief is. AI writes average copy when you give it average instructions, because "average" is the safest guess it can make. Every formula in this cheat sheet exists to remove guessing.

You will get copy-ready prompt templates for the classic copywriting structures (AIDA, PAS, Before-After-Bridge, 4U headlines), hooks for short video, benefit stacking, objection handling and calls to action. You will also learn how to ask for ten variants that are genuinely different instead of ten near-copies, how to make the model critique and rewrite its own work, how to fit platform character limits, how to run a simple A/B test, and how to keep everything honest. Partiu! Let's write it better.

## Who This Cheat Sheet Is For and What You Need

This guide is for marketers, small business owners, freelancers and creators who write ads, social posts or landing page copy and want AI to do the heavy first-draft lifting without making them sound like a robot reading a brochure.

You need three things:

- **Any capable AI chat assistant.** Every prompt here is plain text, so it works in whichever assistant you already use.
- **Fifteen minutes to fill in two cards.** The brief block and the brand-voice card below. You fill them once per product and reuse them forever.
- **A real offer.** AI can sharpen a message. It cannot invent a reason to buy that does not exist.

No technical background is required. If you can fill in a form, you can use every template on this page. Throughout the guide, the running example is **Caju Fresh**, a made-up cold-pressed juice subscription, so you can see each formula filled in before you use it on your own product.

## The Brief Block Every Ad Prompt Needs

The brief block is the single most important habit in this cheat sheet. It is a short, labelled list of facts that you paste at the top of every ad prompt. Without it, the model invents your audience, your offer and your tone. With it, the model has the same raw material a professional copywriter would ask for in a kickoff meeting.

### The Seven Fields

| Field | What to write | Why it matters |
|---|---|---|
| Audience | Who, specifically, will see this ad | "Busy professionals" is everyone; "office workers in São Paulo who skip breakfast" is someone |
| Pain point | The problem they feel, in their words | Copy that names the real pain gets read |
| Offer | Exactly what they get, the price and any deal | Vague offers produce vague copy |
| Proof | Facts you can back up: reviews, numbers, awards, guarantees | Stops the model from inventing claims |
| Voice | Three to five words, or paste your voice card | Keeps you on brand |
| Platform limits | Where it runs and the length of each field | Saves you from trimming later |
| Banned words | Words and claims you never use | Removes clichés and risky promises |

### The Brief Block Template

Copy this, fill in the brackets and keep it in a notes file:

```
BRIEF
Product: [name and one-line description]
Audience: [who, where, what they do, what they already tried]
Pain point: [the problem in the customer's own words]
Offer: [what they get, price, deal, deadline if real]
Proof: [only facts I can back up: review score, number of customers, guarantee]
Voice: [3-5 adjectives, or paste the brand-voice card]
Platform: [where the ad runs and the character limit for each field]
Banned words: [clichés, competitor names, claims we cannot make]
```

### A Filled-In Example

```
BRIEF
Product: Caju Fresh, cold-pressed juice delivered to your office twice a week
Audience: office workers in São Paulo, 25-40, who skip breakfast and grab
vending-machine snacks at 3pm
Pain point: "I know I should eat better, but I have no time in the morning"
Offer: 8 bottles a week, first week half price, cancel any time
Proof: no added sugar; bottles pressed the morning of delivery; 4.8 stars
from our own customer reviews
Voice: sunny, cheeky, short sentences, never preachy
Platform: Instagram feed ad: short primary text, headline under 40 characters
Banned words: detox, superfood, cleanse, miracle, guilt
```

Notice the banned words. "Detox" is a cliché and a claim you would have to prove. Banning it up front is faster than deleting it from twenty drafts.

## The Brand-Voice Card to Paste In

Adjectives alone do not define a voice. Ask ten writers for "friendly and professional" and you get ten different ads. A **brand-voice card** shows the model your voice with rules and examples, which models follow far more reliably than labels.

### The Voice Card Template

```
BRAND VOICE CARD: [brand]
We sound like: [a person, e.g. "a funny friend who works in nutrition"]
We never sound like: [e.g. "a gym bro, a doctor, a pushy salesperson"]
Sentence style: [e.g. short sentences, one idea each, contractions welcome]
Words we love: [5-10 words]
Words we never use: [5-10 words]
Punctuation: [e.g. max one exclamation mark per ad, no ALL CAPS]
Emoji: [e.g. one at most, never in headlines]
Example we love (real copy we wrote): "[paste 1-3 lines]"
Example we hate (and why): "[paste 1-3 lines]"
```

### How to Fill It In Ten Minutes

1. Open your three best-performing posts or ads. Paste one line from each into "Example we love".
2. Find one competitor ad that makes you cringe. Paste it into "Example we hate" and add one sentence on why.
3. Write the "We sound like" line as a person, not a list of adjectives.
4. Fill the word lists from your own copy, not from a thesaurus.

The "example we hate" line is underrated. Telling the model what to avoid, with a concrete sample, cuts out a whole category of bad drafts.

## The Master Prompt: Brief, Voice, Formula, Format

Every formula below plugs into the same skeleton. Learn this once and you can swap formulas like changing lenses on a camera.

```
You are a direct-response copywriter writing for the brand below.

[paste BRIEF]
[paste BRAND VOICE CARD]

Task: write [number] versions of a [platform + format] ad using the
[formula name] structure explained here: [one-line explanation of formula].

Rules:
- Use only the facts in the brief. Do not invent numbers, reviews or claims.
- Respect the character limits. Show the character count after each field.
- Avoid every banned word.

Output as a table with columns: Version | Headline | Primary text | CTA | Angle.
```

The "use only the facts in the brief" rule matters more than it looks. Models love to add a confident "Trusted by 10,000 customers" that nobody ever told them. That line is a liability, not a flourish.

## The Five Classic Formulas, Ready to Prompt

These structures have been used by copywriters for decades because they follow how people actually make decisions. Each comes with a one-line explanation you can paste into the master prompt.

### AIDA: Attention, Interest, Desire, Action

**When to use it:** longer formats where you have room to build, such as a feed ad's primary text, an email or a landing page section.

```
Use AIDA: open with one line that grabs Attention, build Interest with a
specific detail, create Desire by showing the result in the customer's day,
then end with one clear Action.
```

Caju Fresh example: "3pm. The vending machine is calling your name. (Attention) What if a cold-pressed juice was already on your desk? (Interest) No added sugar, pressed this morning, delivered twice a week. (Desire) Try your first week at half price. (Action)"

### PAS: Problem, Agitate, Solution

**When to use it:** when the pain is strong and familiar. Great for short social ads.

```
Use PAS: name the Problem in the customer's own words, Agitate it with one
vivid, honest consequence (no fear-mongering), then present the offer as
the Solution.
```

The word "honest" in that template is doing real work. Without it, "agitate" can slide into scare tactics that hurt trust and may break ad policies.

### Before-After-Bridge (BAB)

**When to use it:** transformation stories, before-and-after carousels and testimonial-style video.

```
Use Before-After-Bridge: describe the customer's day Before (the problem),
paint the After (the better day), then show the product as the Bridge
between them. Keep the After realistic.
```

Example: "Before: coffee, no breakfast, a sad snack at 3pm. After: a cold juice waiting on your desk by ten. The bridge: Caju Fresh, delivered twice a week."

### The 4U Headline Formula

**When to use it:** headlines, subject lines and the first line of any ad. A strong headline is Useful, Urgent, Unique and Ultra-specific.

```
Write 10 headlines using the 4U formula: each must be Useful (a clear
benefit), Urgent (a reason to act now, only if the deadline is real),
Unique (something competitors cannot say), and Ultra-specific (numbers,
names, times). Score each headline 1-4 on each U and sort by total.
```

Asking the model to score its own headlines does two things: it forces it to check each U, and it gives you a sorted shortlist instead of a wall of text.

### Benefit Stacking

**When to use it:** when you have several small benefits that only feel big together.

```
Turn these features into benefits the customer feels, then stack the
three strongest in one sentence of rising importance:
Features: [list]
Format: "[benefit], [bigger benefit] and [biggest benefit]."
```

Features are what the product has; benefits are what the customer gets. "Pressed this morning" is a feature. "Tastes like actual fruit" is the benefit.

## Hooks for Short Video

On short video, the first second or two decides whether anyone sees the rest. The hook is the opening line or moment, and it deserves its own prompt.

### Seven Hook Types to Ask For

1. **The callout:** names the viewer. "If you skip breakfast every day, watch this."
2. **The confession:** "I used to spend more on vending machines than on lunch."
3. **The contrarian:** challenges a belief. "Juice is not the problem. Sugar is."
4. **The number:** "Three things I changed at 3pm."
5. **The question:** "Why are you always hungry at 3pm?"
6. **The visual pattern break:** something unexpected on screen, described for the editor.
7. **The result first:** show the after, then rewind.

### The Hook Prompt

```
[paste BRIEF and VOICE CARD]

Write 14 opening hooks for a 20-second vertical video, two for each type:
callout, confession, contrarian, number, question, visual pattern break,
result first.
For each hook give: the spoken line (under 12 words), what is on screen,
and the on-screen text (under 6 words).
No invented statistics. No clickbait the video does not pay off.
```

That last rule matters. A hook that promises something the video never delivers trains your audience to scroll past you next time.

## Objection Handling and CTA Variants

Most people who do not buy have a reason, and you can usually guess it: price, time, trust or "it won't work for me". Good copy answers the objection before it is raised.

### The Objection Prompt

```
[paste BRIEF]

List the 5 most likely reasons this audience would NOT buy.
For each objection, write one ad line that answers it honestly, using only
facts from the brief. If the brief has no fact that answers an objection,
say "needs proof" instead of inventing one.
```

The "needs proof" instruction turns the model into a useful critic: it tells you which facts your marketing is missing.

### The CTA Variant Prompt

The call to action is the most-clicked line in the ad, and most brands write it last and fastest. Ask for variety on purpose:

```
Write 12 call-to-action lines for this offer, three in each style:
1. Direct ("Start your first week")
2. Benefit ("Juice on your desk by 10")
3. Low-risk ("Try it at half price")
4. Playful, in our brand voice
Each under 25 characters. Show the count.
```

Platforms often have a fixed button (such as "Shop now" or "Learn more"), so your CTA line in the text should add something the button does not.

## Ask for Ten Variants From Ten Different Angles

Ask for "10 variants" and you usually get the same ad ten times with the adjectives shuffled. That is useless for testing, because near-identical ads produce near-identical results. The fix is to assign a different angle to each variant.

### The Angle Menu

| Angle | Leads with | Caju Fresh example |
|---|---|---|
| Pain | The problem | "The 3pm slump is not a personality trait." |
| Gain | The result | "Fruit on your desk before your first meeting." |
| Price | The deal | "Half price for your first week." |
| Proof | The evidence | "4.8 stars from our customers." |
| Identity | Who they are | "For people who plan everything except breakfast." |
| Curiosity | A question | "What is actually in your afternoon snack?" |
| Ease | Low effort | "We deliver. You drink. That's it." |
| Comparison | Against the old way | "Cheaper than your vending machine habit?" (only if true) |
| Sensory | Taste, feel | "Cold. Bright. Tastes like actual fruit." |
| Story | A tiny scene | "Monday, 9:58. A bottle lands on Ana's desk." |

### The Ten-Angle Prompt

```
[paste BRIEF and VOICE CARD]

Write 10 ad variants. Each must use a DIFFERENT angle from this list:
pain, gain, price, proof, identity, curiosity, ease, comparison,
sensory, story.
Before writing, state in one line the single idea behind each variant.
If two variants share an idea, replace one.
Output: Angle | Core idea | Headline | Primary text | CTA, with character counts.
```

The "state the core idea first" step is a small trick with a big effect: the model commits to ten ideas before it starts polishing words, so the variants stay distinct.

## Critique-and-Rewrite Prompts

First drafts are first drafts, whether a person or a model wrote them. The fastest improvement loop is to make the model play a tough editor, then rewrite against that critique.

### The Critic Prompt

```
Act as a demanding creative director. Critique the ad below against:
1. Clarity: would a stranger understand the offer in 3 seconds?
2. Specificity: are there concrete details, or generic filler?
3. Voice: does it match the brand-voice card? Quote any line that doesn't.
4. Claims: is every claim supported by the brief? List any that are not.
5. Banned words and clichés: list any you find.
Give a score out of 10 for each, then the three most important fixes.
Do not rewrite yet.

[paste ad]
```

### The Rewrite Prompt

```
Now rewrite the ad applying only those three fixes. Keep everything that
scored 8 or above. Show the new version, then a one-line note on what
changed and why.
```

Separating critique from rewriting stops the model from "fixing" things that were already good, and the change notes teach you what to watch for next time.

### The Cliché Sweep

```
Scan this copy for marketing clichés and AI-sounding phrases (for example
"unlock", "elevate", "game-changer", "in today's fast-paced world",
"look no further"). Replace each with plain, specific wording from the
brief. Return the cleaned copy and a list of what you replaced.
```

## Fitting Character Counts Per Platform

Every ad field has a length limit, and copy that gets cut off mid-sentence looks careless. Limits change, so check the platform's official ad help pages before a campaign. Two points hold across platforms.

### Some Limits Are Hard, Some Are Display Cut-Offs

- **Hard limits:** the field will not accept more. Google's responsive search ads are the classic example: headlines take up to 30 characters, descriptions up to 90 and the display path fields up to 15 each, according to [Google Ads Help](https://support.google.com/google-ads/answer/7684791). In double-width languages such as Japanese, Korean and Chinese, each character counts as two.
- **Display cut-offs:** the field accepts long text but shows only the start before a "See more". Social feed ads usually work this way, so put the hook and the offer in the first line or two, where everyone sees them.

### Do Not Trust the Model's Counting

Language models read text in chunks called tokens, not letters, so they often miscount characters. Ask for counts anyway, since it keeps the model aiming at the limit, but check them yourself. In Google Sheets or Excel, paste each line into column A and use:

```
=LEN(A2)
```

Then add a quick flag so long lines turn obvious (change 30 to your limit):

```
=IF(LEN(A2)>30, "TOO LONG", "OK")
```

### The Trim Prompt

```
These headlines must be 30 characters or fewer, including spaces.
For any that are over, rewrite to fit without losing the core benefit.
Prefer cutting filler words over abbreviating. Show old count and new count.
```

## A/B Testing Basics

AI makes variants cheap. Testing tells you which ones are worth paying for. You do not need a statistics degree to run a sensible test; you need discipline.

### Change One Thing at a Time

If ad A and ad B differ in headline, image and CTA, and B wins, you have learned nothing about why. Test one variable per round:

- Round 1: the angle (pain versus gain), same image, same CTA
- Round 2: the winning angle with two different hooks
- Round 3: the winner with two CTAs

### Decide What You Will Measure Before You Launch

Pick one main metric that matches the ad's job, and write it down before the test starts:

| Ad's job | Main metric |
|---|---|
| Get attention | Click-through rate |
| Get sign-ups | Cost per sign-up |
| Get sales | Cost per purchase, or return on ad spend |
| Get video watched | Share of viewers who watch past the hook |

A headline can win on clicks and lose on sales. That is why you choose the metric first, not after you see which number flatters your favourite.

### Let It Run Long Enough

Small samples lie. One variant can lead for a day by pure chance. Use the platform's built-in experiment or A/B test feature where one exists, give both versions the same budget and audience, and wait until the tool says the result is significant or both versions have had a fair amount of traffic. Also note that some formats, such as responsive search ads, mix headlines automatically, so a strict test there means comparing ads or campaigns, not single lines.

### The Test-Plan Prompt

```
I want to A/B test the ad below. My main metric is [metric].
Suggest ONE variable to test first and write version B changing only
that variable. Then write a one-paragraph hypothesis: what I expect,
why, and what result would change my mind.
```

## Honesty and Compliance Checks

AI is very good at writing persuasive copy, including persuasive copy that is not true. You are responsible for every claim in your ads, whoever drafted them. Advertising standards bodies and consumer protection laws in most countries ban misleading ads, and the ad platforms have their own policies on top.

The three traps AI walks into most often:

- **Invented proof.** Made-up statistics, "studies show" with no study, or customer numbers you never gave it.
- **Fake testimonials.** Quotes from customers who do not exist. In the United States, the FTC's rule on consumer reviews and testimonials, in force since October 2024, bans fake reviews and testimonials, including ones that claim to come from someone who does not exist. Never ask a model to "write five customer reviews".
- **False urgency.** "Only 3 left!" or "Ends tonight!" when it does not. Countdown timers that reset are a classic example of a misleading pressure tactic.

### The Honesty Check Prompt

```
Review this ad copy as a cautious compliance editor.
List every factual claim, number, testimonial, comparison and deadline.
For each, mark: SUPPORTED (by the brief), UNSUPPORTED, or RISKY WORDING.
Flag health, money or results promises that need evidence or a disclaimer.
Do not rewrite. Just list.

[paste BRIEF]
[paste ad copy]
```

Then fix or delete every UNSUPPORTED line yourself. For regulated areas such as health, finance, alcohol or anything aimed at children, have a person who knows the rules review the copy before it runs.

## Before-and-After Examples

Here is what the formulas change in practice. Each "before" is the kind of copy a lazy prompt produces; each "after" came from the brief, the voice card and one formula.

### Example 1: Instagram Feed Ad (PAS)

**Before:** "Elevate your wellness journey with our delicious, healthy juices! 🍹✨ Order now and unlock a healthier you!"

**After:** "3pm. Again. The vending machine wins. Again. Caju Fresh puts a cold-pressed juice on your desk twice a week, no added sugar. First week half price."

What changed: the cliché verbs ("elevate", "unlock") went, a real scene came in, and the offer is specific.

### Example 2: Search Headlines (4U, 30 Characters)

**Before:** "Best Juice Delivery Service | Healthy Drinks Online"

**After:**

- "Fresh juice, no sugar added" (27)
- "Cold-pressed this morning" (25)
- "Your first week is half price" (29)

What changed: each headline carries one clear benefit and fits the limit, so the system can combine them in any order.

### Example 3: Video Hook (Confession)

**Before:** "Hey guys! Today I want to tell you about an amazing juice brand..."

**After:** "I used to spend more on vending machines than on lunch." On screen: a pile of snack wrappers on a desk.

What changed: the viewer gets a reason to keep watching in the first second instead of a polite throat-clearing.

## Common Mistakes

### Prompting Without a Brief

"Write an ad for my product" produces copy for nobody in particular. Fifteen minutes on the brief block saves hours of editing.

### Accepting Ten Near-Copies

If your variants only differ in adjectives, your test will be a coin toss. Assign angles.

### Letting the Model Invent Proof

Every number, review and award must come from you. Add "use only the facts in the brief" to every prompt, then check anyway.

### Trusting Character Counts

Models miscount letters. Use `=LEN()` or the platform's own preview before you publish.

### Testing Everything at Once

Change one variable per round, or you will not know what won.

### Picking the Metric After the Results

Decide what success means before launch. Otherwise you will find a number that flatters the ad you already liked.

### Publishing Without Reading It Aloud

If it sounds odd when you say it, it reads odd too. Reading aloud is still the best final check a copywriter has.

## Quick Reference Checklist

Before you prompt:

- [ ] Brief block filled in: audience, pain point, offer, proof, voice, platform limits, banned words
- [ ] Brand-voice card pasted, with one example you love and one you hate
- [ ] Formula chosen for the format (AIDA, PAS, Before-After-Bridge, 4U, hook)

Before you test:

- [ ] Variants come from different angles, not different adjectives
- [ ] Critique-and-rewrite pass done
- [ ] Every line checked against the character limit with `=LEN()` or the platform preview
- [ ] One variable changed between A and B
- [ ] Main metric written down before launch

Before you publish:

- [ ] Every claim supported by a fact you can show
- [ ] No invented testimonials, reviews or statistics
- [ ] Every deadline and stock level is real
- [ ] Copy read aloud once

## Key Takeaways

Great AI ad copy is not about magic words. It is about giving the model what a great copywriter would ask for, then editing like one.

- The brief block and the brand-voice card do most of the work. Write them once, reuse them every time.
- Formulas such as AIDA, PAS, Before-After-Bridge and 4U give the model a proven structure to fill instead of a blank page.
- Ask for variants from different angles, and make the model state each core idea before writing.
- Separate critique from rewriting, and sweep out clichés.
- Check character counts yourself, test one variable at a time and choose your metric first.
- You own every claim. No fake reviews, no invented numbers, no false urgency.

## Wrapping Up and Next Steps

Here is your homework, and it takes less than an hour. Fill in the brief block and the voice card for one product you sell. Run the ten-angle prompt. Put the variants through the critic prompt and the honesty check. Pick the two strongest from different angles and set up a simple A/B test with one main metric.

When the results come in, add the winning lines to the "Example we love" section of your voice card. Every test makes the next prompt sharper, and that is how your AI drafts start sounding more like your brand every month, not less.

Save this cheat sheet, keep your two cards in a notes file and share the checklist with whoever signs off your ads. Partiu! Let's write it better.
