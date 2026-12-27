## Introduction

Picture a bakery in Medellín, let's call it Pan de la Loma, with three small shops and just over 1,000 online reviews. The owner knows her average rating by heart: 4.3 stars. What she does not know is why the other 0.7 stars are missing. Was it the price of the almojábanas? The queue on Sunday mornings? The delivery app? A star rating tells you how people feel. It never tells you what to fix.

The words do. Every review, survey comment and support ticket is a small story, and a thousand of them together are the best free consultant a business or a city service will ever have. The trouble is reading them. Nobody has time to read 1,000 comments carefully, so most teams skim the newest ten, react to the angriest one and move on.

This guide shows a better way, called **theme analysis**: you sort every comment into a short list of topics (the themes), mark whether each topic was mentioned positively or negatively, count the results and turn them into actions. You build the list of themes yourself, by reading a sample by hand. An AI chat assistant then does the slow part, applying your list to every comment in batches, while you check its work. With a CSV export and a free afternoon, you can go from a pile of reviews to a one-page report and an action list with names next to each item.

The same workflow works for a café's Google reviews, a shop's marketplace ratings, open comments in a staff survey, or the suggestion box of a public library. I will use this imaginary bakery as the running example and point out where a city service would do things differently.

### Who This Guide Is for

This is for small-business owners, customer-service leads, marketing staff, students doing their first analysis project and people in local government who are handed a spreadsheet of comments and asked "so what are people saying?". You do not need to code. A spreadsheet and an AI chat assistant are enough for up to a few thousand comments. There is an optional Python route near the end for bigger volumes.

### What You Need

- Your comments as a CSV or spreadsheet file, one comment per row, with the date and, if you have it, the star rating.
- A spreadsheet program (Excel or Google Sheets).
- An AI chat assistant that can read pasted text or uploaded files. Use a business or team plan if your organisation has one, and check its data settings before you paste anything (more on that below).
- About four hours: one for cleaning and reading, one for running the batches, one for checking, one for the charts and the action list.

## Why Star Ratings Are Not Enough

Star ratings squash a whole visit into one number. A customer who writes "the pandebono was perfect but I waited 25 minutes" might give three stars. Was that a three for the bread or a three for the wait? You cannot tell from the number, and if you average a thousand of those numbers you get 4.3, which tells you nothing about either.

Theme analysis keeps the two parts apart. That review becomes two data points: *quality, positive* and *waiting time, negative*. Do that for every review and three things become visible that the average hides:

1. **What people talk about most.** If 30% of comments mention waiting time, that matters more than one furious comment about parking.
2. **What drags the score down.** A theme can be mentioned often and mostly positively (your bread) or less often and mostly negatively (your delivery partner).
3. **What changes over time.** A new oven, a new delivery app or a price rise shows up in one theme months before it moves the average rating.

> **Key point** Ratings measure satisfaction. Themes explain it. You need the explanation to decide what to do on Monday morning.

## The Workflow at a Glance

Here is the whole afternoon on one screen. Each step has its own section below.

| Step | What you do | Who does it | Time |
|---|---|---|---|
| 0. Collect and clean | Export one CSV, remove personal data, drop duplicates | You | 30 min |
| 1. Codebook | Read 50 comments, write 6 to 10 themes with rules | You | 45 min |
| 2. Apply | Prompt the AI to tag every comment in batches | AI, you supervise | 45 min |
| 3. Sentiment per theme | Positive, negative or mixed for each theme mentioned | AI, in the same pass | included |
| 4. Check quality | Label 50 by hand, compare, fix the codebook | You | 45 min |
| 5. Count and chart | Mentions and net sentiment per theme, per month | Spreadsheet | 30 min |
| 6. Act | One action per top theme, with an owner and a date | You and your team | 30 min |

The order matters. People who skip Step One and ask the AI to "find the themes" get a list that sounds sensible but changes every time they ask, and they cannot compare this month with next month. Your codebook is what makes the results stable.

## Collect and Clean Your Reviews

### Export Everything into One CSV

Most review platforms, survey tools and help-desk systems can export comments to a CSV file, either directly or through the business dashboard. Put everything into one sheet with these columns:

| Column | Example | Why |
|---|---|---|
| `id` | R0001 | So every comment can be traced back after the AI tags it |
| `date` | 2026-11-14 | For monthly tracking (use YYYY-MM-DD) |
| `source` | google, delivery_app, survey | Different channels attract different complaints |
| `stars` | 3 | Optional, but useful for checking |
| `text` | "El pandebono buenísimo pero..." | The comment itself |

Make your own `id` column with simple numbers if the export does not have one. Never use the customer's name as an ID.

### Remove Personal Data Before Any AI Sees It

Reviews often contain names ("Carlos at the till was rude"), phone numbers, emails, order numbers and sometimes addresses. Before you paste anything into an AI tool:

1. Delete the reviewer name, profile link and any customer ID columns. Keep only `id`, `date`, `source`, `stars` and `text`.
2. Search the text column for `@`, long runs of digits and words like "pedido", "order" or "tel" and replace what you find with `[EMAIL]`, `[NUMBER]` or `[ORDER]`.
3. Replace staff names with their role: "Carlos" becomes `[STAFF]`. You still learn that service at the till is a theme, without blaming a person in a spreadsheet.
4. Save this as a new file, such as `reviews_clean.csv`. Keep the original export somewhere safe and untouched.

In Colombia, personal data is protected under Law 1581 of 2012, and most countries have a similar law. A city service handling citizen complaints should also follow its own data office's rules, which may rule out public AI tools entirely. If in doubt, ask first and use an approved tool.

> **Watch out** Removing names from a column is easy. Names inside the text are what people forget. Scroll through 100 rows and look before you go further.

### Tidy Up

- Delete exact duplicates (the same text on the same date).
- Delete empty comments and rows that are only a star rating. They have no themes to find.
- Add a `language` column if your comments mix languages. A quick filter for common words ("el", "la", "muy") gets you most of the way, or let the AI fill it in during Step Two.

## Step One: Read 50 Comments by Hand and Draft a Codebook

This is the step everyone wants to skip and the one that decides whether the rest works.

### Pick a Fair Sample

Do not read the newest 50 or the angriest 50. Sort by a random number instead. In either spreadsheet program, add a column with `=RAND()`, copy it and paste as values so it stops changing, sort by it and take the first 50 rows. If your stars are lopsided (most businesses get far more five-star reviews), make sure at least 15 of the 50 are three stars or below, so you see the complaints too.

### Write Down What You See

Read each comment and jot in a new column the topics it touches, in your own words: "slow queue", "bread fresh", "price went up", "rider lost order". After 50 comments, group your notes. Similar notes become one theme. You will usually land on six to ten themes plus an "other" bucket.

### What a Codebook Looks Like

A **codebook** is a short table that defines each theme so clearly that two people (or a person and an AI) would tag the same comment the same way. Here is the bakery's:

| Code | Theme | Include | Exclude | Example |
|---|---|---|---|---|
| QUA | Product quality | Taste, freshness, texture, temperature of food and drinks | Portion size (that is VAL) | "El pandebono salió caliente y perfecto" |
| VAL | Price and value | Prices, portion size, promotions, "worth it" | Payment methods (SER) | "Subieron mucho los precios" |
| WAI | Waiting time | Queues, slow service in the shop | Delivery time (DEL) | "25 minutes in line on Sunday" |
| SER | Staff and service | Friendliness, mistakes at the till, payment | Waiting time (WAI) | "Muy amables, me explicaron todo" |
| DEL | Delivery | Delivery app, late or wrong orders, packaging in transit | Waiting in the shop (WAI) | "The order arrived cold and late" |
| PLA | Place | Cleanliness, seating, noise, toilets, parking | | "No hay dónde sentarse" |
| RAN | Range | Products missing, new items, options for diets | | "Ojalá tuvieran pan sin gluten" |
| OTH | Other | Anything clear that fits no theme above | Spam, empty text | |

### Rules for a Good Codebook

- **Six to ten themes.** Fewer and everything lands in one bucket; more and nobody can keep them apart.
- **Write the exclusions.** Most disagreements happen at the borders, such as waiting in the shop versus waiting for delivery. Decide once, write it down.
- **One comment, many themes.** A comment can mention three themes. Do not force a single label.
- **Use the customers' language in the examples.** If half your reviews are in Spanish, half your examples should be too.

A city service would use its own themes, such as opening hours, staff, cleanliness, accessibility, online booking and information. The method is the same.

## Step Two: Apply the Codebook with an AI Chat Assistant

Now the AI does the reading, following your rules instead of inventing its own.

### The Prompt

Paste your codebook and one batch of comments into this prompt. Keep the prompt the same for every batch.

**Tag a batch of reviews with a codebook**

```text
You are helping me analyse customer reviews for a bakery with three shops in Medellín.
The reviews are in Spanish, English or a mix of both.

Use ONLY the themes in this codebook. Follow the Include and Exclude rules exactly.
[paste the codebook table here]

For every review below:
1. List every theme it mentions (a review can have several, or none).
2. For each theme, give the sentiment about THAT theme only: positive, negative or mixed.
3. Copy a short quote (up to 12 words, exact words from the review) that shows the theme.
4. Give the language: es, en or mix.

Rules:
- If a review mentions nothing in the codebook, return an empty themes list.
- List each theme at most once per review.
- If you are unsure, use the theme anyway and set "unsure": true.
- Do not translate the quotes. Do not summarise. Do not add themes.
- Return one JSON object per line, in the same order as the input, and nothing else.

Format of each line:
{"id": "R0001", "language": "es", "themes": [{"code": "QUA", "sentiment": "positive", "quote": "...", "unsure": false}]}

Reviews (id | text):
[paste 50 rows here]
```

### Why a Fixed Output Format Matters

A fixed format, one JSON object per line, means you can paste every batch's answer into the same file and open it in a spreadsheet later. It also makes mistakes easy to spot: a missing ID, a code that is not in your codebook or a quote that does not appear in the review. Here is what a good answer looks like for two reviews:

```json
{"id": "R0412", "language": "mix", "themes": [{"code": "QUA", "sentiment": "positive", "quote": "el pandebono buenísimo", "unsure": false}, {"code": "WAI", "sentiment": "negative", "quote": "but the line was eternal", "unsure": false}]}
{"id": "R0413", "language": "en", "themes": [{"code": "DEL", "sentiment": "negative", "quote": "arrived cold and 40 minutes late", "unsure": false}]}
```

The quote is your evidence. When you check the results, it lets you see in a second why the AI chose that theme.

### Work in Batches

- **Send 50 to 100 comments per batch.** Long batches make it more likely that the assistant skips rows or drifts from the rules near the end.
- **Start a fresh chat every few batches** and paste the full prompt again, so the codebook stays at the front of the conversation.
- **Count what comes back.** If you sent 50 IDs, you should get 50 lines. Ask for the missing IDs again rather than accepting a short answer.
- **Save each answer** into a text file as you go: `batch_01.jsonl`, `batch_02.jsonl` and so on.

To get the answers into a spreadsheet, ask the assistant in a new chat to turn a JSON-lines file into a CSV with one row per theme mention (`id`, `language`, `code`, `sentiment`, `quote`, `unsure`), or use the Python route below. One row per mention is the shape that makes counting easy.

## Step Three: Measure Sentiment per Theme, Not per Review

Most sentiment tools give each review one label: positive, negative or neutral. That is how the 3-star review about perfect bread and a long queue becomes "neutral" and teaches you nothing.

### Why Per Theme Works Better

When sentiment belongs to the theme, mixed reviews stop cancelling themselves out. The bakery's sample showed this clearly:

| Review | One label per review | Per theme |
|---|---|---|
| "Pan delicioso, pero carísimo" | Mixed | QUA positive, VAL negative |
| "Great coffee, tiny tables, always full" | Mixed | QUA positive, PLA negative |
| "Delivery late again, bread still great" | Negative | DEL negative, QUA positive |

Read the right-hand column down and the story is obvious: people love the product and are unhappy with price, space and delivery. The left-hand column says "mixed" and stops.

### A Simple Score for Each Theme

For each theme, count the mentions and compute a **net sentiment score**:

```text
net sentiment = (positive mentions − negative mentions) ÷ all mentions of the theme
```

It runs from −1 (every mention negative) to +1 (every mention positive). Count "mixed" in the total but not as positive or negative. A theme with 300 mentions and a score of +0.8 is a strength to protect. A theme with 120 mentions and a score of −0.6 is your first problem to fix.

## Step Four: Check the Quality Before You Believe It

An AI assistant that follows a codebook is fast and usually sensible, but "usually" is not a number. Before you show anyone a chart, measure how often it agrees with a careful human.

### Label 50 Comments Yourself, Blind

Take 50 new random comments that were not in your Step One sample. Tag them yourself with the codebook, without looking at the AI's answers. Then put your labels and the AI's side by side, one row per comment and one column per theme (1 if the theme is there, 0 if not).

### Measure Agreement

For each theme, work out two numbers:

1. **Percent agreement**: in how many of the 50 rows do you and the AI agree that the theme is present or absent?
2. **Cohen's kappa**: the same comparison, corrected for agreement you would get by chance. It matters for rare themes: if only 3 of 50 comments mention parking, a tool that never tags parking still agrees 94% of the time.

You can calculate kappa with a free online calculator or one line of Python (shown later). A common rule of thumb reads kappa above 0.6 as substantial agreement and above 0.8 as almost perfect. Aim for at least 0.6 on every theme you plan to report, and check sentiment the same way on the rows where you both found the theme.

### Fix the Codebook, Not Just the Labels

When you disagree, read the comment and ask why. Most disagreements come from the codebook, not the AI:

- Two themes overlap: add an exclusion ("waiting for a table is PLA, not WAI").
- A new topic keeps landing in OTH: give it its own theme if it appears in more than about 5% of comments.
- The AI is stricter or looser than you: add an example of the borderline case.

Then rerun the batches that matter and check a fresh 50. One round of fixing is usually enough. Write down the final agreement numbers: they go in your report.

> **Tip** Disagreement with yourself counts too. If you tag the same 20 comments again a week later and change your mind on several, the theme definition is the problem.

## Step Five: Count, Chart and Track Month by Month

With one row per theme mention in a sheet called `mentions` (columns `id`, `date`, `code`, `sentiment`), the counting is plain spreadsheet work. The AI's answers have no date, so fetch it from your reviews sheet: insert an empty column B next to the IDs in column A, put `=XLOOKUP(A2, reviews!A:A, reviews!B:B)` in B2 and fill it down (format the column as a date).

### Build the Theme Table

Make a summary table with one row per code. These formulas work in both Excel and Google Sheets:

```text
Mentions:  =COUNTIFS(mentions!C:C, A2)
Positive:  =COUNTIFS(mentions!C:C, A2, mentions!D:D, "positive")
Negative:  =COUNTIFS(mentions!C:C, A2, mentions!D:D, "negative")
Net score: =(C2-D2)/B2
Share of reviews: =B2/(COUNTA(reviews!A:A)-1)   (reviews minus the header row)
```

If your Excel is in Spanish, the function names are translated (COUNTIFS is CONTAR.SI.CONJUNTO, COUNTA is CONTARA, XLOOKUP is BUSCARX, TEXT is TEXTO) and arguments are usually separated by semicolons instead of commas.

Here, column A of the summary holds the codes, B the mentions, C the positives and D the negatives. Share of reviews is only right if each theme appears once per review, which is why the prompt says "at most once per review".

### Chart It

Two charts tell most of the story:

- **A horizontal bar chart of mentions per theme**, sorted from most to least. This shows what people talk about.
- **A bar chart of net score per theme**, with negative bars in a warm colour. This shows what helps and what hurts.

The bakery's results looked like this:

| Theme | Mentions | Net score | Reading |
|---|---|---|---|
| Product quality | 412 | +0.82 | The heart of the business. Protect it. |
| Waiting time | 236 | −0.51 | Biggest problem by volume |
| Price and value | 178 | −0.24 | Grumbling since the price rise |
| Staff and service | 164 | +0.58 | A strength |
| Delivery | 121 | −0.63 | Fewest mentions, worst score |

These are the example business's numbers, not a benchmark. Your own will look different.

### Track It Every Month

Add a `month` column (`=TEXT(B2,"yyyy-mm")` on the date; Spanish Excel writes the year as `aaaa`) and count mentions and net score per theme per month. A small table of themes down the side and months across the top, with the net score in each cell, is enough. Run the workflow each month on just the new comments with the same codebook, and you will see whether the second till on Sundays actually moved the waiting-time score.

Only change the codebook between periods if you must, and note when you did. A theme that changes its definition cannot be compared month to month.

## Step Six: Turn Themes into an Action List with Owners

A chart nobody acts on is decoration. Finish the afternoon with an action list.

### Pick Two or Three Themes

Choose the themes that are both frequent and negative, plus one strength worth protecting. Do not try to fix seven things at once.

### Write One Action per Theme

For each, read 10 to 15 of the actual quotes again. The quotes tell you what to do; the counts only tell you where to look.

| Theme | What customers say | Action | Owner | Due | How we'll know |
|---|---|---|---|---|---|
| Waiting time | "Sunday line was eternal", "only one till open" | Open a second till 8 to 11 a.m. on weekends | Shop manager, Laureles | 15 Jan | WAI net score up next month |
| Delivery | "arrived cold", "40 minutes late" | Insulated bags; review the delivery partner's times weekly | Owner | 31 Jan | DEL negative mentions down |
| Price and value | "carísimo for the size" | Bring back the small size of the best seller | Owner and baker | 28 Feb | VAL net score |
| Product quality | "always fresh", "best pandebono" | Keep the morning bake schedule; do not cut it to save costs | Head baker | ongoing | QUA stays above +0.75 |

Every row has a person and a date, and a way to check it with next month's themes. That last column is what turns a one-off analysis into a habit.

## The Python Route for Larger Volumes

Once you are past a few thousand comments a month, or you want to rerun everything with one command, move the same workflow into Python. You need Python 3 with pandas and scikit-learn, plus either the `transformers` library (option A) or an API key from your AI provider (option B).

### Option A: An Open Sentiment Model on Your Own Computer

A small open model gives one sentiment label per review, offline and free. It does not find themes, but it is a useful cross-check on the AI's tone, and it handles Spanish. The multilingual model from Cardiff NLP below was trained on social media posts in eight languages, including Spanish and English, and returns `positive`, `neutral` or `negative`.

```python
# pip install pandas transformers torch sentencepiece protobuf
import pandas as pd
from transformers import pipeline

df = pd.read_csv("reviews_clean.csv")
model = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
classify = pipeline("sentiment-analysis", model=model, tokenizer=model)

results = classify(df["text"].fillna("").tolist(), truncation=True, batch_size=32)
df["review_sentiment"] = [r["label"] for r in results]
df["confidence"] = [round(r["score"], 2) for r in results]
df.to_csv("reviews_with_sentiment.csv", index=False)
```

The first run downloads the model, which takes a few minutes. After that it runs on an ordinary laptop. Compare its label with the star rating: rows where a five-star review is labelled `negative` are often sarcasm or spam worth reading. Rows with empty text still get a label, so drop them first, as in the cleaning step.

### Option B: Apply the Codebook Through an API

For themes, send the same prompt from Step Two through your AI provider's API, one batch at a time. This example uses the Anthropic Python SDK; other providers' SDKs follow the same pattern. Set `MODEL` to a current model name from your provider's documentation. Save the Step Two prompt as `codebook_prompt.txt` with your codebook pasted in, and end it at the line `Reviews (id | text):` (delete the `[paste 50 rows here]` placeholder), because the script adds the rows.

```python
# pip install anthropic pandas
import json, os
import anthropic
import pandas as pd

client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY from the environment
MODEL = os.environ["MODEL"]             # a current model name from the provider's docs
prompt = open("codebook_prompt.txt", encoding="utf-8").read()   # the Step Two prompt
df = pd.read_csv("reviews_clean.csv")

rows = []
for start in range(0, len(df), 50):
    batch = df.iloc[start:start + 50]
    reviews = "\n".join(f"{r.id} | {r.text}" for r in batch.itertuples())
    reply = client.messages.create(
        model=MODEL, max_tokens=8000,
        messages=[{"role": "user", "content": prompt + "\n" + reviews}],
    )
    lines = [json.loads(l) for l in reply.content[0].text.splitlines() if l.strip().startswith("{")]
    missing = set(batch["id"]) - {l["id"] for l in lines}
    if missing:
        print("Rerun these:", sorted(missing))
    for l in lines:
        for t in l["themes"]:
            rows.append({"id": l["id"], **t})

mentions = pd.DataFrame(rows).merge(df[["id", "date"]], on="id")
mentions.to_csv("mentions.csv", index=False)
```

Check the price per token on your provider's pricing page before a big run, and try 100 comments first.

### Agreement and Counts in Python

```python
from sklearn.metrics import cohen_kappa_score

# human and ai: lists of 0/1 for one theme across the same 50 reviews
print(cohen_kappa_score(human, ai))

mentions["month"] = pd.to_datetime(mentions["date"]).dt.strftime("%Y-%m")
table = mentions.pivot_table(index="code", columns="sentiment", values="id", aggfunc="count", fill_value=0)
table["net"] = (table.get("positive", 0) - table.get("negative", 0)) / table.sum(axis=1)
print(table.sort_values("net"))
```

## Pitfalls: Sarcasm, Mixed Reviews and Switching Languages

### Sarcasm

"Excelente servicio, solo esperé una hora 🙃" is negative, whatever the word "excelente" says. Chat assistants catch much sarcasm from context; small sentiment models catch less. Run that exact review through the Cardiff NLP model from Option A and it comes back `positive`. The star rating is your safety net: filter for positive sentiment on one- and two-star reviews and read them.

### Mixed Reviews

Mixed reviews are the most useful ones, because they show what to keep and what to fix in one sentence. Per-theme sentiment handles them. Use "mixed" only when the same theme is both praised and criticised ("the coffee is great when it's hot, but often it's lukewarm").

### Switching Between Spanish and English

In Medellín, and anywhere tourists and locals share a café, many reviews mix languages in one line: "El pan buenísimo but the service so slow". Tell the AI to expect this, keep quotes in the original words and put examples in both languages in the codebook. When you check quality in Step Four, make sure some of your 50 are mixed-language comments, and compare agreement for them separately.

### Trusting Percentages Too Much

"Delivery complaints doubled!" sounds alarming until you see it went from 4 to 8. Always show the count next to a percentage, and be wary of conclusions from any theme with fewer than about 30 mentions in a month. Remember also who writes reviews: the very happy and the very annoyed. Reviews show you what to look at, not how all your customers feel.

## A One-Page Report Template

Copy this into a document and fill it in each month. One page is the limit: if it does not fit, cut.

```text
CUSTOMER THEMES REPORT: [business or service], [month year]

Source: [number] comments from [Google, delivery app, survey], [date range]
Method: codebook of [n] themes, applied by an AI assistant, checked on 50 hand-labelled comments
Agreement: themes kappa [lowest]–[highest]; sentiment agreement [x]%

TOP THEMES                Mentions   Net score   Change vs last month
1. [theme]                [n]        [+0.00]     [up / down / same]
2. [theme]                [n]        [+0.00]
3. [theme]                [n]        [+0.00]

WHAT CUSTOMERS SAY (3 short quotes, no names)
- "..."
- "..."
- "..."

ACTIONS
Theme | Action | Owner | Due | Status of last month's action

LIMITS
[Who writes reviews, themes with few mentions, any codebook changes]
```

## Checklist

- [ ] Exported every comment into one CSV with `id`, `date`, `source`, `stars`, `text`
- [ ] Removed names, emails, phone and order numbers, including inside the text
- [ ] Checked that the AI tool is approved for this data and its data settings
- [ ] Read 50 random comments by hand (with enough low ratings)
- [ ] Wrote a codebook of 6 to 10 themes with Include, Exclude and examples
- [ ] Ran the prompt in batches of 50 to 100 with a fixed JSON-lines format
- [ ] Counted the IDs back after every batch
- [ ] Recorded sentiment per theme, not per review
- [ ] Labelled 50 fresh comments blind and measured agreement per theme
- [ ] Fixed the codebook where we disagreed and rechecked
- [ ] Built the theme table with mentions and net score, and the two charts
- [ ] Set up the month-by-month table
- [ ] Wrote two or three actions, each with an owner, a date and a measure
- [ ] Filled in the one-page report, with counts next to every percentage

## Common Mistakes

- **Asking the AI to "find the themes".** You get a different list every time and nothing to compare next month. Build the codebook yourself.
- **Pasting raw exports.** Names, emails and order numbers go to a third party. Clean first.
- **One sentiment per review.** Mixed reviews turn into "neutral" and hide both the strength and the problem.
- **Huge batches.** Rows go missing quietly near the end. Keep batches small and count IDs.
- **Never checking.** Without your own 50 labels, you cannot say how far to trust any number in the report.
- **Changing the codebook every month.** Trends become meaningless. Change it rarely and note when.
- **Reporting percentages from tiny counts.** Show the count beside every percentage.
- **Stopping at the chart.** Without an owner and a date, nothing changes and next month's report says the same thing.

## Key Takeaways

- Star ratings say how people feel; themes say why. Count both.
- Read a random sample yourself and write a codebook with clear Include and Exclude rules before any AI touches the data.
- Let the AI apply your codebook in small batches with a fixed output format and a quote as evidence.
- Score sentiment per theme, and summarise each theme with its mentions and a net score from −1 to +1.
- Measure agreement against your own blind labels and fix the codebook where you disagree.
- Track the same themes every month and tie each top theme to an action, an owner and a date.

## Wrapping Up

Imagine the bakery's owner looking at her first theme table: "So the bread is fine and the problem is everything around the bread." A second till on Sunday mornings costs almost nothing, and next month's waiting-time score is the first number she will check. That is the point of all this. Not a clever model, not a dashboard, but a short list of things to fix, with names next to them and a way to tell if they worked.

Start with the comments you already have. Export them this week, read 50 with a coffee and write your first codebook. Run one batch through your AI assistant, check it against your own labels, and see what your customers have been trying to tell you. ¡Con toda!
