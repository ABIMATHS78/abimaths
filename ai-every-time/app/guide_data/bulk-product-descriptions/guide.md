## Introduction to Product Descriptions at Scale

Last spring my shop added 640 new products in one month: towels, tea glasses, copper pans, slippers and a whole wall of ceramic mugs. The photos were ready in a week. The descriptions took the rest of the month, and half of them still said "Beautiful quality product, perfect gift." Customers asked the same questions again and again in the chat: How big is it? Can it go in the dishwasher? Is it real cotton? The answers were in my supplier spreadsheet. They just never made it onto the product page.

That is the job this guide fixes. A **bulk description workflow** takes the facts you already have about each product, a clear style guide and a tested prompt, and turns them into hundreds of consistent, accurate product listings in an afternoon. The AI does the writing. Your spreadsheet supplies the facts. Automatic checks and a short human review catch the mistakes before a customer does.

I will also tell you when not to use AI at all, because sometimes the cheapest and safest tool is still you and a cup of tea.

### Who This Guide Is for

This guide is for small online shop owners, marketplace sellers, e-commerce assistants and freelancers who write listings for clients. You do not need to code. A spreadsheet and an AI chat assistant are enough for up to about a hundred products. For bigger catalogues there is an optional short Python script that uses a batch API, which costs less and runs while you sleep.

### What You Need

- Your product data as a spreadsheet or CSV export from your shop platform (Shopify, WooCommerce, Etsy or a marketplace).
- An AI chat assistant. Use a business or team plan if you have one, and check its data settings before you upload anything.
- A list of the words your brand never uses, and three or four product pages you are proud of.
- About half a day for your first category of products.

### What You Will Have at the End

A cleaned product sheet, a one-page style guide, a reusable prompt template, a full set of new descriptions that passed automatic checks, a CSV ready to import back into your shop, and a simple plan to measure whether the new text sells better than the old.

## When AI Is Worth It and When It Is Not

Before you open any tool, decide whether this job needs AI. I have seen shop owners spend a weekend building a pipeline for 25 products they could have written by hand on a Sunday morning.

### Good Reasons to Use AI

→ **Many similar products.** Fifty mugs in eight glazes, or 300 T-shirts in six cuts, share a pattern. AI is very good at following a pattern with different facts each time.
→ **Good data, weak text.** If your supplier sheet already has materials, sizes and care instructions, the AI only has to turn facts into friendly sentences.
→ **Several languages.** Writing the same 400 listings in English, Turkish and German is exactly the kind of repetitive work that eats weeks.
→ **Regular refreshes.** New season, new stock every month. A tested workflow pays back every time you reuse it.

### When to Skip AI

→ **Fewer than about 30 products.** Write them yourself. Setting up the workflow takes longer than the writing.
→ **Regulated claims.** Cosmetics, food supplements, baby products, medical devices, electrical safety and anything "eco" have rules about what you may say. In the EU, generic environmental claims such as "eco-friendly" or "green" are banned unless you can prove recognised excellent environmental performance, under rules that have applied since 27 September 2026. Let a person who knows the rules write these, or at least approve every word.
→ **Hero products.** Your ten best sellers deserve your own voice, your own story and your own photos. Write them by hand and use them as examples for the rest.
→ **Missing facts.** If the spreadsheet does not say what the product is made of, no prompt can fix that. The AI will either leave gaps or, worse, guess.

A simple rule I use: AI writes the long tail, people write the hero products and anything with a legal claim.

## The Seven-Step Workflow at a Glance

Here is the whole workflow on one screen. Each step has its own section below.

1. **Clean the product spreadsheet** so every fact the text needs is in its own column.
2. **Write a style guide** and one gold-standard example per category.
3. **Build a prompt template** that uses only the attributes you give it.
4. **Run it in batches**: a chat assistant for small lists, a spreadsheet add-on or a short script with a batch API for big ones.
5. **Check every output automatically**, then spot-check a sample by hand.
6. **Add SEO basics and translations**, without keyword stuffing.
7. **Import back into the shop by CSV** and measure conversion.

## Step One: Clean the Product Spreadsheet

The quality of your descriptions is decided here, not in the prompt. Every fact you want in the text must exist as data first.

### The Columns You Need

Export your products and add any missing columns. For most shops these are enough:

```csv
handle,title,category,material,colour,size,capacity,care,origin,features,audience
tulip-mug,Tulip Mug,mugs,stoneware,cobalt blue,9 cm tall,350 ml,dishwasher and microwave safe,handmade in Kütahya,hand-painted tulip pattern; glossy glaze,tea and coffee lovers
pestemal-sand,Classic Peştemal,towels,100% cotton,sand,90 x 180 cm,,machine wash 40°C; no softener,woven in Denizli,flat weave; fringed ends; dries fast,beach and bathroom
slipper-cognac,Yemeni Slipper,slippers,leather upper; leather sole,cognac,EU 36-46,,wipe with a damp cloth,handmade in Gaziantep,soft unlined leather; flat sole,indoor wear
```

Keep the `handle` (or SKU) column untouched. It is how your shop platform matches the new text to the right product when you import it back.

### Cleaning Rules That Save Hours

1. **One fact per cell.** Split "350ml blue dishwasher safe" into capacity, colour and care.
2. **One unit system.** Pick centimetres or inches, millilitres or ounces, and convert everything.
3. **Empty means unknown.** Leave a cell blank rather than writing "N/A" or guessing. The prompt will treat blank as "do not mention".
4. **Fix the supplier's spelling now.** A typo in the sheet becomes a typo in 300 listings.
5. **Mark variants.** If five colours of the same mug are separate rows, add a `parent` column so you can write one main description and short variant notes instead of five near-identical texts.

You can ask your AI assistant to help with the cleaning itself. Paste 20 messy rows and ask it to split them into your columns and list every cell it was unsure about. Then check those cells yourself.

## Step Two: A Style Guide and Gold-Standard Examples

Without a style guide, 500 descriptions will sound like 500 different writers. With one, they sound like your shop.

### Write a One-Page Style Guide

Keep it short enough that you would actually read it:

```text
SHOP STYLE GUIDE
Voice: warm, plain, a little playful. Like a shop owner talking to a regular.
Reader: someone comparing three tabs on a phone.
Length: 60-90 words, then a bullet list of key facts.
Structure: 1 opening line about use or feeling, 1-2 sentences of detail,
then bullets: Material, Size, Care, Origin.
Always: metric units, British spelling, the exact care instructions given.
Never: "perfect", "high-quality", "elevate", "must-have", "luxurious",
exclamation marks, health or eco claims, comparisons with other brands.
```

### Choose One Gold Example per Category

A **gold-standard example** is one product description per category, written or polished by you, that shows exactly what good looks like. Mugs get one, towels get one, slippers get one. Examples teach the AI your rhythm far better than adjectives in a style guide do.

Pick a typical product, not your fanciest one, and write it by hand. Then read it on your phone. If you would not buy from that text, rewrite it before it becomes the model for hundreds more.

## Step Three: A Prompt Template That Never Invents Specs

The biggest risk in bulk descriptions is the **invented spec**: a mug that suddenly becomes "dishwasher safe" or a towel described as "organic cotton" because that sounds nice. The fix is a prompt that forbids anything not in the data, and a fixed output format you can check automatically.

### The Template

```text
You write product descriptions for an online shop.
Follow the style guide and match the example's tone and structure.

STYLE GUIDE:
{style_guide}

EXAMPLE (same category):
{gold_example}

PRODUCT DATA:
{product_row_as_key_value_lines}

RULES:
1. Use ONLY facts from PRODUCT DATA. If a field is empty, do not mention it.
2. Never add materials, certifications, sizes, health, safety or
   environmental claims that are not in the data.
3. Copy care instructions exactly as given.
4. 60-90 words of text, then bullets: Material, Size, Care, Origin
   (skip a bullet if its field is empty).
5. Also write a meta description of at most 155 characters.

Return JSON only:
{"handle": "...", "description": "...", "bullets": ["..."],
 "meta_description": "...", "facts_used": ["material", "size", ...]}
```

### Why Each Part Matters

→ **Key-value data** ("material: stoneware") is easier for the model to copy faithfully than a sentence.
→ **The `facts_used` list** makes the AI tell you which fields it relied on, so your checks can compare it with the data.
→ **JSON output** lets you paste the results straight back into a spreadsheet, one column per field.

Test the template on ten products from different categories before running hundreds. Read all ten. Fix the prompt, not the output, whenever you see the same problem twice.

## Step Four: Run It in Batches

How you run the prompt depends on how many products you have.

### Small Lists: A Chat Assistant

For up to about 100 products, a chat assistant is fine. Upload or paste the style guide and examples once, then send 20 to 25 rows at a time and ask for one JSON object per product. Bigger chunks make it more likely that the assistant skips rows or starts drifting from the style. Keep a tally: rows sent, rows returned.

### Medium Lists: A Spreadsheet Add-on

Several spreadsheet add-ons and built-in AI functions in Google Sheets and Excel let you write a formula that sends one row to a model and puts the answer in a cell. This is handy for a few hundred rows, but watch the cost and any per-day limits, and copy results to plain values once you are happy so they do not re-run.

Many shop platforms also have a built-in "generate description" button in the product editor. It is fine for one product at a time, but it usually does not know your style guide or check facts, so treat it like a first draft.

### Big Lists: A Short Script with a Batch API

For hundreds or thousands of products, a **batch API** is the cost-aware choice. You send all requests in one file, the provider processes them in the background, and you collect the results later. Both OpenAI and Anthropic offer batch processing at half the price of normal requests, with results within 24 hours (often much sooner). Check each provider's current batch documentation for limits before you start.

Here is a minimal Python example with the Anthropic SDK (`pip install anthropic`, and set your API key as the `ANTHROPIC_API_KEY` environment variable):

```python
import csv, json, anthropic

client = anthropic.Anthropic()
MODEL = "YOUR-MODEL-ID"   # a small, low-cost model is usually enough
template = open("prompt_template.txt", encoding="utf-8").read()
style = open("style_guide.txt", encoding="utf-8").read()
gold = json.load(open("gold_examples.json", encoding="utf-8"))  # {category: text}

requests = []
for row in csv.DictReader(open("products_clean.csv", encoding="utf-8")):
    data = "\n".join(f"{k}: {v}" for k, v in row.items() if v.strip())
    prompt = (template.replace("{style_guide}", style)
                      .replace("{gold_example}", gold[row["category"]])
                      .replace("{product_row_as_key_value_lines}", data))
    requests.append({"custom_id": row["handle"][:64],
                     "params": {"model": MODEL, "max_tokens": 600,
                                "messages": [{"role": "user", "content": prompt}]}})

batch = client.messages.batches.create(requests=requests)
print("Batch id:", batch.id)   # come back later to collect the results
```

When the batch has ended, collect the results:

```python
results = []
for r in client.messages.batches.results(batch.id):
    if r.result.type == "succeeded":
        results.append(json.loads(r.result.message.content[0].text))
    else:
        print("Retry:", r.custom_id, r.result.type)
json.dump(results, open("descriptions.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
```

Handles are used as the `custom_id` so every result maps back to its product. Custom IDs may only contain letters, numbers, hyphens and underscores, which suits most handles; if yours have other characters, use the row number instead. If a model wraps the JSON in extra text, the `json.loads` line will fail for that product; send those few again rather than fixing them by hand.

### Estimate the Cost Before You Press Go

Prices change often, so I will not quote any. Use this formula with the numbers from your provider's pricing page today:

```text
input tokens  = products x tokens per prompt
output tokens = products x tokens per answer
cost = (input tokens / 1,000,000 x input price per million)
     + (output tokens / 1,000,000 x output price per million)
batch cost ≈ cost x 0.5
```

A worked example: 800 products, a prompt of about 900 tokens (style guide, example and data) and an answer of about 250 tokens give 720,000 input tokens and 200,000 output tokens. Multiply by today's prices, halve it for the batch, and add 10% for re-runs. For a small model this is usually less than the price of one product photo shoot, but do the sum, because a large model and a long prompt can multiply it several times over.

## Step Five: Automated Checks, Then a Human Spot-Check

Never import AI text you have not checked. But you do not need to read all 800 either. Let a script or spreadsheet formulas check every listing, and read a sample yourself.

### The Five Automatic Checks

1. **Length.** Flag any description outside your word range.
2. **Banned words.** Flag "perfect", "luxurious", "eco", "organic", "certified", "guaranteed", "!" and your own list.
3. **Required attributes present.** If the data has a capacity, the text or bullets must contain it. If the data has care instructions, they must appear word for word.
4. **No invented facts.** Flag materials, numbers or units in the text that are not in the product row. A mug with "350 ml" in the data and "400 ml" in the text is a fail.
5. **Repeated phrasing.** Flag descriptions that open with the same first five words as more than a few others, or that are nearly identical to another listing.

A short Python check covers most of this:

```python
import re
BANNED = ["perfect", "luxurious", "eco", "organic", "certified", "guaranteed", "!"]

def check(row, out):
    text = (out["description"] + " " + " ".join(out["bullets"])).lower()
    problems = []
    words = len(out["description"].split())
    if not 60 <= words <= 90:
        problems.append(f"length {words}")
    problems += [f"banned: {w}" for w in BANNED if w in text]
    for field in ["material", "capacity", "size", "care"]:
        if row.get(field) and row[field].lower() not in text:
            problems.append(f"missing {field}")
    allowed = set(re.findall(r"\d+(?:[.,]\d+)?", " ".join(row.values())))
    for num in re.findall(r"\d+(?:[.,]\d+)?", text):
        if num not in allowed:
            problems.append(f"number not in data: {num}")
    return problems
```

Anything flagged goes back into the next batch with the same prompt, or gets a human rewrite if it fails twice. In my shop the most common flag is a missing care instruction, which usually means the prompt's word limit was too tight.

### How Many to Read by Hand

After the automatic checks, read a random sample. My rule of thumb:

| Catalogue size | Read by hand | Also read |
|---|---|---|
| Up to 100 | All of them | – |
| 100 to 500 | 30, spread across categories | Every flagged item you fixed |
| 500 to 2,000 | 50, at least 5 per category | Every flagged item you fixed |
| Over 2,000 | 80, at least 5 per category | The 20 shortest and 20 longest |

If more than a few in your sample have a real problem, do not fix them one by one. Fix the prompt or the data, and run that category again.

## Step Six: SEO Basics and Translations

Good descriptions help search engines because they help people. You do not need tricks.

### Titles and Keywords

→ **Product titles**: what it is, the key attribute, then the variant. "Hand-Painted Stoneware Mug, 350 ml, Cobalt Blue" beats "Tulip Mug".
→ **One natural keyword per product**: the words a customer would type, used once in the title and once in the text. Ask the AI to include it naturally, never repeat it.
→ **Meta descriptions**: at most about 155 characters, saying what it is and one reason to click.
→ **Unique text per product.** Google's guidance on generative AI content is clear that using AI to produce many pages without adding value for users can break its spam policy on scaled content abuse. Real facts per product are what make each page worth having.

### Translations

Translate from your checked English (or Turkish, or whichever language you checked), not from the raw data, so the facts are already verified. Give the AI a short glossary of terms that must stay fixed, such as product names, "peştemal" or your size labels, and ask it to keep units and care instructions unchanged. Then run the same automatic checks on every language, and have a native speaker read a sample of 10 to 20 per language. Machine translation is good today, but a native speaker still catches the sentence that sounds slightly rude.

## Step Seven: Import Back into Your Shop and Measure

### Import by CSV

Put the results back into your spreadsheet next to the handles, then export a CSV that contains only the handle and the columns you are changing. In Shopify's product CSV that means `URL handle`, `Description`, and optionally `SEO title` and `SEO description`. In WooCommerce's built-in importer it means `ID` or `SKU` plus `Description` and `Short description`, and you tick "Update existing products" so matching products are updated instead of skipped.

Three safety rules before you import:

1. **Export a full backup first.** If something goes wrong you can restore the old text.
2. **Leave out columns you are not changing.** In Shopify, a column you leave out of the file keeps its existing value, but a column that is present and blank can overwrite the existing value with nothing.
3. **Test with five products.** Import them, open each product page on your phone, then import the rest.

In Shopify you must tick the option to overwrite products with matching handles, otherwise rows that match existing products are ignored.

### Measure Whether It Worked

New text is a change like any other, so measure it. Note the date you imported, then compare the four weeks before and after for each category: product page conversion rate, add-to-cart rate, returns that mention "not as described", and the number of pre-sale questions in your chat. If your platform supports it, update half of a category first and keep the other half as a comparison. Seasons and sales distort everything, so compare like with like.

## Worked Example: 420 Mugs and Towels in One Afternoon

Here is how a real run looks, step by step, with my own shop's numbers rounded.

1. **Decide.** 420 products: 260 mugs and 160 towels. All similar, no regulated claims. The 12 best sellers are written by hand and become examples. AI writes the rest.
2. **Clean.** The supplier sheet had capacity and size in one column, and "dishwasher-safe" in three spellings. One hour of splitting and fixing, with the AI listing unclear cells.
3. **Style.** A one-page style guide and two gold examples, one per category.
4. **Prompt test.** Ten products. Two problems: the AI called a mug "perfect for gifting" and added "soft" to a flat-weave towel that the data did not describe as soft. I added "perfect" to the banned list and tightened rule 2.
5. **Batch.** One batch of 408 requests (420 minus the 12 hand-written ones), collected the next morning. Cost: the token sum above, halved.
6. **Check.** The script flagged 31 listings: 19 missing care text, 8 too long, 4 with a number not in the data. After one re-run, 3 still failed, and I rewrote those by hand. I then read 40 at random across both categories and found one clumsy sentence.
7. **Import and measure.** A five-product test, then the full import. Four weeks later the chat questions about "dishwasher" and "size" had dropped noticeably, which was the outcome I cared about most.

The whole thing took one afternoon of my time plus one night of waiting for the batch.

## Common Mistakes and Troubleshooting Guidance

→ **Made-up specs.** The AI adds "organic", "BPA-free" or a size that is not in the data. Fix: rule 2 in the prompt, the number check, banned words, and empty cells instead of guesses.
→ **Identical text across variants.** Five colours of the same mug get five near-identical descriptions, which is useless for customers and bad for search. Fix: one main description per parent product, with short variant notes about colour only.
→ **Legal claims.** "Antibacterial", "hypoallergenic", "eco-friendly", "food safe" and "child safe" can all be regulated claims. Fix: ban them in the prompt and the check, and add them by hand only when you have the proof.
→ **Over-long text.** Phone shoppers read the first two lines. Fix: a strict word range and bullets for facts.
→ **Prompt drift in chat.** After a few rounds, a chat assistant forgets the rules. Fix: start a fresh chat every few batches and paste the style guide again.
→ **Broken import.** Handles that do not match, or a blank column that wipes existing data. Fix: back up, keep only the columns you change, test with five products.
→ **Never measuring.** You cannot tell whether the new text helped. Fix: note the import date and compare conversion and questions before and after.

When results look strange, check the data first. Nine times out of ten, a wrong description comes from a wrong cell, not a wrong model.

## Action Checklist

Use this before your next bulk run:

- [ ] Decided which products get AI text and which get hand-written text (hero products, regulated claims)
- [ ] Exported a full backup of current product data
- [ ] Cleaned the sheet: one fact per cell, one unit system, blanks for unknowns, handles untouched
- [ ] Wrote a one-page style guide with a banned-words list
- [ ] Wrote one gold-standard example per category
- [ ] Tested the prompt template on ten products and fixed the prompt
- [ ] Estimated tokens and cost with today's prices
- [ ] Ran the batch and collected all results, retrying failures
- [ ] Ran the five automatic checks on every listing
- [ ] Read a random sample by hand, at least five per category
- [ ] Checked titles, meta descriptions and translations
- [ ] Imported five products as a test, then the rest
- [ ] Noted the import date and set a reminder to compare results in four weeks

## Key Takeaways

→ **Facts come from the spreadsheet, words come from the AI.** Clean data is the most important step.
→ **Skip AI** for small catalogues, hero products and anything with regulated claims.
→ **A style guide and one gold example per category** make hundreds of listings sound like one shop.
→ **Forbid invented specs** in the prompt, then check for them automatically.
→ **Batch APIs halve the cost** for big catalogues; estimate tokens before you start.
→ **Check every listing by script and a sample by hand**, then import carefully by CSV with a backup.
→ **Measure** conversion, returns and customer questions, because the goal is sales, not text.

## Wrapping Up

Product descriptions are not glamorous work, but they are often the only salesperson standing next to your product at two in the morning. With a clean spreadsheet, a clear style guide, a careful prompt and honest checks, AI can write hundreds of them that are accurate, consistent and actually helpful, while you keep your own voice for the products that matter most.

Start small this week: pick one category, write one gold example and run ten products through the prompt. When those ten are good, the next 400 are just patience.

Kolay gelsin: may your work go easily.
