## Introduction

Last planting season, the manager of a farmers' co-operative shop outside Kumasi told me something she had noticed at the counter. Farmers who came in for herbicide often walked back from the gate a minute later: "Ah, I forgot gloves." Some never came back, and sprayed bare-handed. She wanted to know whether this was a real pattern or just a few memorable faces, and what she should do about it.

That question has a name: **market basket analysis**. You take every receipt, treat it as a basket of items, and ask which items turn up together more often than chance would give you. Three numbers do almost all the work: **support**, **confidence** and **lift**. You do not need a neural network for any of this. You need careful counting, a little pandas and the discipline to check whether a pattern is real before you move a shelf.

In this guide we will count one pair by hand on ten receipts, then do the same sums on a year of till data, then for every pair at once, then for bigger baskets with the mlxtend library. After that we will catch the rules that lie, turn the honest ones into bundles and test a shelf change with a before-and-after check.

## Who This Guide Is For and What You Need

This guide is for shop owners, co-op managers, analysts and students who have a till or point-of-sale system and want to get more out of its receipts. It is a beginner guide: you should be able to run a Python script and read a pandas table, and that is enough.

You will need:

* Python 3.10 or newer
* pandas and mlxtend (installed below)
* A till export with one row per item sold: a receipt number, a date and an item name. Most till systems can export this as a CSV file.

```bash
mkdir basket-shop
cd basket-shop
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install pandas mlxtend
```

I tested every block with Python 3.13, pandas 3.0 and mlxtend 0.25. The numbers you see below are the real outputs.

## Step 1: Make a Practice Till Export

You should never practise on real customer data that you have not cleaned of names and phone numbers, so we start with practice receipts. This script makes 18 months of receipts for a farm-input shop open Monday to Saturday. I built a few habits into it on purpose: herbicide buyers often take gloves and face masks, maize seed goes with NPK fertiliser and urea, cutlasses sell to everyone, and jute sacks and tarpaulins sell mostly in the October to December cocoa harvest. On 4 May 2026 the shop puts up a "spray-day" shelf. Our job is to discover all of this from the receipts alone.

```python
# make_receipts.py
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
days = pd.bdate_range("2025-01-01", "2026-06-30", freq="C",
                      weekmask="Mon Tue Wed Thu Fri Sat")
kit_day = pd.Timestamp("2026-05-04")   # spray-day shelf goes up

rows, receipt = [], 1000
for day in days:
    harvest = day.month in (10, 11, 12)
    planting = day.month in (3, 4, 5)
    for _ in range(rng.poisson(9)):
        basket = []
        def buy(prob, item):
            if rng.random() < prob:
                basket.append(item)
                return True
            return False
        while not basket:
            buy(0.30, "cutlass")
            herb = buy(0.20, "herbicide")
            glove_p = (0.55 if day >= kit_day else 0.45) if herb else 0.08
            buy(glove_p, "gloves")
            buy(0.35 if herb else 0.05, "face mask")
            buy(0.15 if herb else 0.04, "knapsack sprayer")
            seed = buy(0.25 if planting else 0.08, "maize seed")
            npk = buy(0.50 if seed else 0.18, "NPK fertiliser")
            buy(0.40 if npk else 0.05, "urea")
            buy(0.10, "insecticide")
            buy(0.30 if harvest else 0.03, "jute sacks")
            buy(0.20 if harvest else 0.02, "tarpaulin")
        receipt += 1
        rows += [(receipt, day.date(), item) for item in basket]

till = pd.DataFrame(rows, columns=["receipt", "date", "item"])
till.to_csv("till.csv", index=False)
print(till.shape, till["receipt"].nunique(), "receipts")
```

```text
(8442, 3) 4157 receipts
```

The file looks exactly like a real till export:

```text
receipt,date,item
1001,2025-01-01,maize seed
1002,2025-01-01,gloves
1002,2025-01-01,urea
1003,2025-01-01,cutlass
```

When you move to your own data, rename your columns to `receipt`, `date` and `item`, drop any customer details, and keep the rest of the guide unchanged.

## Step 2: Turn Receipts into Baskets

The analysis needs one row per receipt and one column per item, with True where the item was bought. `pd.crosstab` does that in one line. We use the full year 2025 for finding patterns and keep 2026 for testing the shelf later.

```python
# baskets.py
import pandas as pd

till = pd.read_csv("till.csv", parse_dates=["date"])
year = till[till["date"].dt.year == 2025]

baskets = pd.crosstab(year["receipt"], year["item"]).astype(bool)
print(baskets.shape)
print(baskets.mean().sort_values(ascending=False).round(3))
```

```text
(2785, 11)
item
cutlass             0.388
NPK fertiliser      0.278
herbicide           0.260
gloves              0.191
urea                0.169
maize seed          0.165
face mask           0.145
jute sacks          0.131
insecticide         0.129
tarpaulin           0.087
knapsack sprayer    0.083
dtype: float64
```

The mean of a True/False column is the share of receipts that contain the item. Cutlasses are on 38.8% of receipts. Remember that number: it will try to fool us in Step 7.

Two cleaning rules matter on real data. Spell each item one way ("NPK 15-15-15 50kg" and "npk fert" must become one name), and count a receipt once even if it has two lines of the same item. `crosstab` followed by `astype(bool)` handles the second rule for you.

## Step 3: Count One Pair by Hand

Before any library, here are ten receipts from the counter:

| Receipt | Items |
|---|---|
| 1 | herbicide, gloves, face mask |
| 2 | cutlass |
| 3 | herbicide, gloves |
| 4 | NPK fertiliser, urea |
| 5 | herbicide, cutlass |
| 6 | cutlass, gloves |
| 7 | NPK fertiliser, maize seed |
| 8 | herbicide, face mask |
| 9 | cutlass, NPK fertiliser |
| 10 | urea, NPK fertiliser |

Count with a pencil. Herbicide is on 4 receipts (1, 3, 5, 8). Gloves are on 3 (1, 3, 6). Both are on 2 (1 and 3).

Now three questions, and the names that go with them:

1. **How common is the pair?** Both items on 2 of 10 receipts: 2 / 10 = 0.20. This is **support**.
2. **When someone buys herbicide, how often do they also buy gloves?** 2 of the 4 herbicide receipts: 2 / 4 = 0.50. This is the **confidence** of the rule "herbicide → gloves".
3. **Is 0.50 special?** Gloves are on 3 of 10 receipts anyway, so a random customer buys gloves 0.30 of the time. Herbicide buyers do it 0.50 of the time. 0.50 / 0.30 = 1.67. This is **lift**.

| Measure | Formula | Our ten receipts |
|---|---|---|
| Support | receipts with both ÷ all receipts | 2 / 10 = 0.20 |
| Confidence (A → B) | receipts with both ÷ receipts with A | 2 / 4 = 0.50 |
| Lift | confidence ÷ share of receipts with B | 0.50 / 0.30 = 1.67 |

How to read lift:

→ Lift above 1: the items go together more often than chance.
→ Lift near 1: no link; they meet only as often as two unrelated items would.
→ Lift below 1: buying one makes the other less likely.

Confidence has a direction ("gloves → herbicide" is 2 / 3 = 0.67), but lift is the same both ways. Check it: 0.67 / 0.40 = 1.67.

## Step 4: The Same Sums on a Year of Receipts

Now the same three numbers on 2,785 real-sized receipts. Add this to `baskets.py`:

```python
n = len(baskets)
herb = baskets["herbicide"].sum()
gloves = baskets["gloves"].sum()
both = (baskets["herbicide"] & baskets["gloves"]).sum()

support = both / n
confidence = both / herb
lift = confidence / (gloves / n)
print(n, herb, gloves, both)
print(f"support {support:.3f}  confidence {confidence:.3f}  lift {lift:.2f}")
```

```text
2785 725 531 304
support 0.109  confidence 0.419  lift 2.20
```

So 10.9% of all receipts carry herbicide and gloves together; 41.9% of herbicide buyers take gloves; and that is 2.2 times the rate for an average customer. The manager's hunch was right. It also means 58% of herbicide buyers leave without gloves, which is the safety point she cared about.

## Step 5: Every Pair at Once in pandas

Eleven items give 55 pairs and 110 rules (each pair in two directions). Counting them one by one is slow, so we let matrix multiplication do it. If `counts` is the 0/1 basket table, `counts.T @ counts` gives a square table where each cell is the number of receipts with both items, and the diagonal is the count of each item alone. This is the **co-occurrence matrix**.

```python
# pairs.py
import pandas as pd

till = pd.read_csv("till.csv", parse_dates=["date"])
year = till[till["date"].dt.year == 2025]
baskets = pd.crosstab(year["receipt"], year["item"]).astype(bool)
n = len(baskets)

counts = baskets.astype(int)
pairs = counts.T @ counts
show = ["herbicide", "gloves", "face mask", "NPK fertiliser", "urea", "cutlass"]
print(pairs.loc[show, show])
```

```text
item            herbicide  gloves  face mask  NPK fertiliser  urea  cutlass
item
herbicide             725     304        269             160    93      197
gloves                304     531        122             121    73      166
face mask             269     122        404              92    53      127
NPK fertiliser        160     121         92             775   335      222
urea                   93      73         53             335   471      144
cutlass               197     166        127             222   144     1080
```

You can already see 304 for herbicide and gloves. Now turn the matrix into a table of rules and compute the three measures for each:

```python
item_count = pd.Series(pairs.values.diagonal(), index=pairs.index)
pairs.index.name, pairs.columns.name = "if_bought", "then_bought"
rules = pairs.stack().rename("both").reset_index()
rules = rules[rules["if_bought"] != rules["then_bought"]]

rules["support"] = rules["both"] / n
rules["confidence"] = rules["both"] / rules["if_bought"].map(item_count)
rules["lift"] = rules["confidence"] / (rules["then_bought"].map(item_count) / n)

strong = rules[(rules["support"] >= 0.02) & (rules["lift"] >= 1.5)]
print(len(rules), "rules,", len(strong), "pass the filter")
print(strong.sort_values("lift", ascending=False).round(3).to_string(index=False))
```

```text
110 rules, 14 pass the filter
       if_bought      then_bought  both  support  confidence  lift
       face mask        herbicide   269    0.097       0.666 2.558
       herbicide        face mask   269    0.097       0.371 2.558
            urea   NPK fertiliser   335    0.120       0.711 2.556
  NPK fertiliser             urea   335    0.120       0.432 2.556
       herbicide           gloves   304    0.109       0.419 2.199
          gloves        herbicide   304    0.109       0.573 2.199
      jute sacks        tarpaulin    59    0.021       0.162 1.868
       tarpaulin       jute sacks    59    0.021       0.245 1.868
      maize seed   NPK fertiliser   221    0.079       0.480 1.726
  NPK fertiliser       maize seed   221    0.079       0.285 1.726
       herbicide knapsack sprayer    99    0.036       0.137 1.653
knapsack sprayer        herbicide    99    0.036       0.430 1.653
          gloves        face mask   122    0.044       0.230 1.584
       face mask           gloves   122    0.044       0.302 1.584
```

The two filters do different jobs. **Minimum support** (here 2%, about 56 receipts) throws out pairs too rare to act on or to trust. **Minimum lift** (here 1.5) throws out pairs that only meet by chance. Start with these values, then tighten or loosen them until you have a short list a person can read in five minutes.

## Step 6: Bigger Baskets with mlxtend Apriori

Pairs miss patterns like "herbicide and gloves, therefore face mask". With 11 items you could count triples yourself, but a real shop has hundreds of items and the combinations explode. The **Apriori** algorithm handles this with one simple rule: a set of items can only be common if every smaller set inside it is common, so it never counts triples built from rare pairs.

```python
# apriori_rules.py
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

till = pd.read_csv("till.csv", parse_dates=["date"])
year = till[till["date"].dt.year == 2025]
baskets = pd.crosstab(year["receipt"], year["item"]).astype(bool)

frequent = apriori(baskets, min_support=0.02, use_colnames=True)
rules = association_rules(frequent, metric="lift", min_threshold=1.5)

names = lambda s: ", ".join(sorted(s))
rules["if_bought"] = rules["antecedents"].apply(names)
rules["then_bought"] = rules["consequents"].apply(names)
rules = rules[["if_bought", "then_bought", "support", "confidence", "lift"]]

print(len(frequent), "frequent itemsets,", len(rules), "rules")
two = rules[rules["if_bought"].str.contains(",")]
print(two.sort_values("lift", ascending=False).head(4).round(3).to_string(index=False))
```

```text
50 frequent itemsets, 54 rules
              if_bought    then_bought  support  confidence  lift
      face mask, gloves      herbicide    0.041       0.934 3.589
       maize seed, urea NPK fertiliser    0.034       0.960 3.450
     cutlass, herbicide      face mask    0.030       0.426 2.939
NPK fertiliser, cutlass           urea    0.037       0.468 2.770
```

The first two rules are the shop's natural kits. When a farmer has face mask and gloves in hand, 93% of the time herbicide is on the same receipt. When maize seed and urea are on the counter, NPK fertiliser is there 96% of the time.

The third and fourth rules contain cutlass, which should make you suspicious. That is the next step.

## Step 7: Catch the Rules That Lie

A rule table looks scientific, so it is easy to believe. Run these three checks before anyone moves a shelf.

### Check 1: Popular items fake high confidence

Cutlasses are on 38.8% of receipts, so almost any rule ending in "→ cutlass" has a confidence around 30% to 40% and looks useful. Look at lift instead. Add this to `pairs.py`:

```python
to_cutlass = rules[rules["then_bought"] == "cutlass"]
print(to_cutlass.sort_values("confidence", ascending=False)
      .head(3).round(3).to_string(index=False))
```

```text
if_bought then_bought  both  support  confidence  lift
face mask     cutlass   127    0.046       0.314 0.811
   gloves     cutlass   166    0.060       0.313 0.806
     urea     cutlass   144    0.052       0.306 0.788
```

"31% of face-mask buyers take a cutlass" sounds like a bundle. But lift is 0.81: face-mask buyers take cutlasses *less* often than average. Never rank rules by confidence alone. Rules that contain a popular item, like "cutlass, herbicide → face mask" or "NPK fertiliser, cutlass → urea", are usually the real pair ("herbicide → face mask") with a passenger on board.

### Check 2: Seasons fake lift

Jute sacks and tarpaulins passed our filter with lift 1.87. Are they really bought together, or do both simply sell in the harvest? Split the year and compute lift inside each season:

```python
month = year.groupby("receipt")["date"].first().dt.month
harvest = month.isin([10, 11, 12])
for label, mask in [("all 2025", month > 0), ("Oct-Dec", harvest), ("Jan-Sep", ~harvest)]:
    b = baskets[mask]
    both = (b["jute sacks"] & b["tarpaulin"]).sum()
    lift = (both / len(b)) / (b["jute sacks"].mean() * b["tarpaulin"].mean())
    print(f"{label:9} receipts {len(b):5}  both {both:3}  lift {lift:.2f}")
```

```text
all 2025  receipts  2785  both  59  lift 1.87
Oct-Dec   receipts   689  both  56  lift 0.75
Jan-Sep   receipts  2096  both   3  lift 1.28
```

Inside the harvest months the lift falls to 0.75, and outside them only 3 receipts have both, too few to mean anything. The pair is not a habit; it is a calendar. Stock both for October, but do not build a bundle around them.

Run the same split on every pair you plan to act on, with that pair's own season (change the item names and the months in the loop). Herbicide and gloves keep a lift of 2.18 in March to May and 2.20 in the other months. Maize seed and NPK fertiliser keep 1.38 inside the planting months and 1.85 outside them. Both pairs stay above 1 in every season, so they are real habits, not calendars.

### Check 3: Small counts fake everything

A rule seen on 6 receipts can show lift 5 by luck. Always print the `both` count next to lift and ignore rules with fewer than about 30 receipts, whatever their lift. That is what minimum support is for.

## Step 8: From Pairs to Bundles and Shelf Changes

After the checks, three honest patterns remain:

| Bundle idea | Evidence (2025 receipts) | Action |
|---|---|---|
| Spray-day kit: herbicide + gloves + face mask | herbicide → gloves lift 2.20; herbicide → face mask lift 2.56; face mask, gloves → herbicide confidence 0.93 | Put gloves and masks on the herbicide shelf; offer a small kit price |
| Planting pack: maize seed + NPK fertiliser + urea | maize seed, urea → NPK confidence 0.96, lift 3.45 | Stack the three together from March to May |
| Sprayer add-on: knapsack sprayer + herbicide | lift 1.65, 99 receipts | Show herbicide next to sprayers; no discount needed yet |

Choose the action by what you want:

* **Convenience and safety** (gloves with herbicide): place items side by side. No price change needed.
* **Bigger baskets**: a kit price, but only if the margin allows it. A bundle discount given to customers who would have bought both anyway is money lost.
* **Fewer forgotten items**: a counter prompt. The cashier asks "Gloves and mask for spraying?" whenever herbicide is rung up.

Change one thing at a time, write down the date, and decide in advance which number you will judge it by. For the spray-day shelf, that number is the **attach rate**: the share of herbicide receipts that also have gloves.

## Step 9: Test the Change with a Before-and-After Check

The shelf went up on 4 May 2026. Compare the eight weeks before with the eight weeks after, and do the same for the same weeks of 2025, when nothing changed. The second line tells you how much of the change the season would have brought anyway.

```python
# before_after.py
from math import sqrt
import pandas as pd

till = pd.read_csv("till.csv", parse_dates=["date"])
baskets = pd.crosstab(till["receipt"], till["item"]).astype(bool)
day = till.groupby("receipt")["date"].first()

def attach_rate(start, end):
    window = baskets.loc[day[(day >= start) & (day < end)].index]
    herb = window[window["herbicide"]]
    return herb["gloves"].mean(), len(herb)

launch = pd.Timestamp("2026-05-04")
weeks8 = pd.Timedelta(weeks=8)
for label, start in [("2026", launch), ("2025 same weeks", launch - pd.Timedelta(weeks=52))]:
    p1, n1 = attach_rate(start - weeks8, start)
    p2, n2 = attach_rate(start, start + weeks8)
    diff = p2 - p1
    se = sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    print(f"{label}: before {p1:.1%} of {n1}, after {p2:.1%} of {n2}, "
          f"change {diff*100:+.1f} points "
          f"(95% range {(diff - 1.96*se)*100:+.1f} to {(diff + 1.96*se)*100:+.1f})")
```

```text
2026: before 44.6% of 101, after 51.3% of 113, change +6.8 points (95% range -6.6 to +20.1)
2025 same weeks: before 38.8% of 116, after 42.5% of 120, change +3.7 points (95% range -8.8 to +16.2)
```

This is the honest answer most shops get after two months: the attach rate went up, but by an amount that could still be chance. With about 100 herbicide receipts in each window, the 95% range runs from a 6.6-point fall to a 20.1-point rise. And the same weeks last year rose by 3.7 points with no shelf at all, so the best guess for the shelf's own effect is the difference of the two changes: 6.8 − 3.7 = about 3 points.

So the decision is not "it worked" but "keep the shelf and check again". More weeks shrink the range. A useful rule of thumb: decide before you start how long you will run the test (here, until the end of the spraying season), and do not stop early because one week looks good.

## The One-Page Action Sheet for the Shop Manager

Print this and pin it by the till.

**What the receipts say (2025)**

* 42 of every 100 herbicide buyers take gloves; 37 take a face mask. That is more than twice the usual rate, and it also means most leave without them.
* Maize seed, NPK fertiliser and urea travel together in the planting months.
* Cutlasses sell to everyone; they are not a bundle partner.
* Jute sacks and tarpaulins both sell in the harvest, not as a pair.

**What we are doing**

1. Spray-day shelf: gloves and face masks beside herbicide (since 4 May 2026).
2. Cashier asks "Gloves and mask for spraying?" with every herbicide sale.
3. Planting pack stacked together from March to May.

**How we will know**

* Attach rate of gloves on herbicide receipts, checked monthly against the same month last year.
* Decision date: end of the spraying season. Until then, no changes to the shelf.

## Common Mistakes

* **Ranking by confidence.** Popular items look like great partners for everything. Rank by lift, and show support and counts beside it.
* **Ignoring seasons.** Two seasonal items look linked across a year. Recompute lift within each season before you believe a pair.
* **Trusting tiny counts.** Set a minimum support and print raw counts.
* **Messy item names.** "Gloves (pair)", "glove" and "GLOVES L" split one product into three weak ones. Clean names first.
* **Discounting what sells anyway.** A bundle discount on a pair with high confidence often gives away margin. Try placement or a counter prompt first.
* **Calling a test too early.** Write the decision date down before the change and compare with the same weeks last year.
* **Reading cause into a rule.** Lift says items are bought together, not that one causes the other. Only a before-and-after test of a change tells you what a change does.

## Action Checklist

* [ ] Export receipts with receipt number, date and item; remove customer details
* [ ] Clean item names so each product has one spelling
* [ ] Build the basket table with `pd.crosstab(...).astype(bool)`
* [ ] Work one pair by hand to be sure you understand the three measures
* [ ] Compute all pairs; filter by minimum support and lift
* [ ] Run Apriori for bigger baskets when you have many items
* [ ] Run the three lie checks: popular items, seasons, small counts
* [ ] Pick one change, write down its date and its success number
* [ ] Compare before and after, and against the same weeks last year
* [ ] Give the manager a one-page action sheet

## Key Takeaways

* Market basket analysis is counting: which items share a receipt more often than chance.
* **Support** says how common a pair is, **confidence** how often B follows A, and **lift** whether that beats chance.
* A co-occurrence matrix (`counts.T @ counts`) gives every pair at once; Apriori in mlxtend handles bigger itemsets.
* Popular items, seasons and small counts produce rules that lie. Check them before acting.
* Turn honest pairs into placement, prompts or kits, then test one change at a time with a fair before-and-after comparison.

## Wrapping Up

The co-op shop did not need a recommendation engine. It needed its own receipts, three numbers and the patience to check them. Run this on your own till export this week: start with the pairs table, run the three checks, and choose one change. Then put a decision date in your diary and let the receipts tell you whether it worked.

For the full list of options in mlxtend, see the official pages for [apriori](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/apriori/) and [association rules](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/).
