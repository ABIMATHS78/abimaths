## Introduction to Seasonal Price Patterns

A farmer once asked me: "Can AI tell me when to sell my canola?" Not exactly. Nobody can tell you what next spring's price will be. But your computer can show you what prices did in each of the last ten crop years, month by month, after harvest. That is worth knowing, because most of us sell from habit ("we always haul in October", "Dad sold in June") rather than from the record.

This guide walks you through **seasonal price analysis** for one crop, start to finish. We use Saskatchewan canola as the example because the data is public and the crop matters to so many prairie farms, but every step works for wheat, peas, barley, oats or any crop with a monthly price history. You will download ten years of prices from Statistics Canada, adjust them for inflation, compare every month with harvest, read the spread as percentiles, check whether the pattern holds, and turn it into a three-part selling plan with a decision log. An AI assistant can write the code and explain the chart, as long as it never invents a number.

One honest word before we start: this is a way to look at history, not a forecast and not financial advice. It will not tell you where prices go next year. It will tell you what "normal" has looked like, how wide normal is, and how often the spring has disappointed. That is enough to make a calmer plan.

## Who This Guide Is for and Prerequisites

This guide is for farmers, farm managers, co-op staff and ag students who want to read their own numbers. You do not need to be a programmer: if you can copy commands into a terminal, you can follow along.

You need:

* **Python 3.10 or newer** with **pandas** and **matplotlib** (`pip install pandas matplotlib`). I ran every block below with Python 3.13 and pandas 3.0, and the numbers shown are the real outputs.
* About 200 MB of free disk space for two Statistics Canada files.
* Your own past sale records, if you have them.

## Core Concepts in Plain Words

A few ideas carry the whole guide.

* **Crop year.** The official Canadian crop year runs from August to July, but most prairie canola comes off in September and is sold over the following twelve months. So for this analysis we line up each year from harvest: September to August, not January to December. For pulses, which come off earlier, you would start in August.
* **Price relative to harvest.** Instead of "what was the price in May?", we ask "how much higher or lower was May than the same crop year's harvest month?" A May value of 105 means 5% above that September. This removes the swings between years and leaves the shape within each year.
* **Real prices.** A dollar in 2016 bought more than a dollar in 2026. Dividing by the Consumer Price Index puts every month in today's dollars.
* **Percentiles.** The median is the middle year. The 10th percentile is roughly "one bad year in ten", the 90th "one great year in ten". A **fan chart** draws the median as a line with shaded bands around it, so you see both the usual path and how wide the spread is.
* **Tranches.** Selling in planned parts (tranches), each with a target price and a deadline, so no single day decides your whole year.

## Step 1: Download the Price and Inflation Data

Statistics Canada publishes monthly provincial farm prices in table 32-10-0077-01, **Farm product prices, crops and livestock** ([table page](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3210007701)). Prices are collected at the point of first transaction, with fees deducted before the producer is paid (storage, transport, administration) left out. The Consumer Price Index is in table 18-10-0004-01 ([table page](https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1810000401)).

Download the full tables as CSV files and unzip them into a project folder:

```bash
mkdir crop-prices
cd crop-prices
curl -O https://www150.statcan.gc.ca/n1/tbl/csv/32100077-eng.zip
curl -O https://www150.statcan.gc.ca/n1/tbl/csv/18100004-eng.zip
unzip 32100077-eng.zip
unzip 18100004-eng.zip
```

You now have `32100077.csv` (about 19 MB) and `18100004.csv` (about 160 MB). If `curl` is not on your computer, open the table pages in a browser and use **Download options**, then **Download entire table**. When I wrote this in December 2026, the price table ran to October 2026; it is updated monthly, so yours may go further.

## Step 2: Load One Crop and One Province

Open Python (or a Jupyter notebook) in the same folder:

```python
import pandas as pd

raw = pd.read_csv("32100077.csv", usecols=["REF_DATE", "GEO", "Farm products", "UOM", "VALUE"])
mask = (raw["GEO"] == "Saskatchewan") & raw["Farm products"].str.startswith("Canola")
canola = raw[mask].copy()
canola["date"] = pd.to_datetime(canola["REF_DATE"])
price = canola.set_index("date")["VALUE"].rename("price").loc["2016-09":]

print(canola["UOM"].unique())
print(price.tail(3))
print("missing:", price.isna().sum(), "months:", len(price))
```

Output:

```
['Dollars per metric tonne']
date
2026-08-01    779.58
2026-09-01    732.32
2026-10-01    727.76
missing: 0 months: 122
```

To use another crop, change the `startswith("Canola")` part. The full names carry a code in brackets, for example `Canola (including rapeseed) [113111]`, `Durum wheat [112111211]`, `Oats [115113111]`, `Dry peas [114314]` and `Lentils [114312]`; run `print(raw["Farm products"].unique())` to see them all. Watch out for names that share a start: `startswith("Wheat (except durum wheat)")` also catches the `milling` and `other` wheat series, and `startswith("Barley")` catches feed and malt barley, so you get two or three prices per month. For those, match the exact name instead: `raw["Farm products"] == "Wheat (except durum wheat) [1121111]"`. The duplicate check in Step 3 will catch it if you forget.

## Step 3: Check the Soil Before You Plant

Bad data makes confident nonsense. Check for duplicate months, missing months and suspicious jumps:

```python
print("duplicates:", price.index.duplicated().sum())
expected = pd.date_range(price.index.min(), price.index.max(), freq="MS")
print("gaps:", expected.difference(price.index).tolist())
jump = price.pct_change().abs()
print(jump.sort_values(ascending=False).head(3).round(3))
```

Output:

```
duplicates: 0
gaps: []
date
2021-09-01    0.124
2022-01-01    0.116
2021-04-01    0.109
```

No duplicates, no gaps. The biggest monthly moves were around 11-12%, all during the 2020-22 rally around the 2021 drought, which matches what prairie farmers lived through. A 60% jump in one month would be a typo or a unit change. In your own sale records, also watch for bushels and tonnes mixed in one column.

## Step 4: Adjust for Inflation

Now load the CPI for Saskatchewan and put every price in October 2026 dollars:

```python
cpi_raw = pd.read_csv("18100004.csv", usecols=["REF_DATE", "GEO", "Products and product groups", "VALUE"])
cmask = (cpi_raw["GEO"] == "Saskatchewan") & (cpi_raw["Products and product groups"] == "All-items")
cpi = cpi_raw[cmask].copy()
cpi["date"] = pd.to_datetime(cpi["REF_DATE"])
cpi = cpi.set_index("date")["VALUE"].rename("cpi")

df = pd.concat([price, cpi], axis=1, join="inner")
latest_cpi = df["cpi"].iloc[-1]
df["real"] = df["price"] * latest_cpi / df["cpi"]
print(df.iloc[[0, -1]].round(2))
```

Output:

```
             price    cpi    real
date
2016-09-01  454.77  132.4  594.22
2026-10-01  727.76  173.0  727.76
```

The September 2016 price of $454.77 a tonne is worth about $594 in today's money. Over ten years that is a big difference. Within one crop year it is small: the median July price was about 111% of September before adjustment and about 109% after, so inflation accounts for roughly two points of the apparent "spring gain". Adjusting keeps you honest.

## Step 5: Compare Every Month with Harvest

This is the heart of the method. Label each month with its crop year (September to August), divide by that crop year's September price and lay the years out as rows:

```python
d = df.loc["2016-09":"2026-08"].copy()
d["crop_year"] = d.index.year.where(d.index.month >= 9, d.index.year - 1)
d["step"] = (d.index.month - 9) % 12          # 0 = September, 11 = August
harvest = d[d["step"] == 0].set_index("crop_year")["real"]
d["rel"] = d["real"] / d["crop_year"].map(harvest)

months = ["Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"]
wide = d.pivot(index="crop_year", columns="step", values="rel")
wide.columns = months
print((wide * 100).round(0).astype(int))
```

Output, laid out as a table (each number is the real price as a percent of that year's September; the code labels crop year 2016-17 as 2016):

| Crop year | Sep | Oct | Nov | Dec | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2016-17 | 100 | 102 | 105 | 106 | 107 | 108 | 110 | 110 | 113 | 113 | 114 | 111 |
| 2017-18 | 100 | 101 | 101 | 103 | 103 | 104 | 104 | 104 | 108 | 107 | 108 | 104 |
| 2018-19 | 100 | 99 | 99 | 99 | 100 | 99 | 98 | 94 | 93 | 94 | 91 | 90 |
| 2019-20 | 100 | 99 | 100 | 101 | 103 | 102 | 103 | 105 | 104 | 103 | 105 | 106 |
| 2020-21 | 100 | 102 | 106 | 109 | 116 | 122 | 127 | 141 | 146 | 154 | 164 | 158 |
| 2021-22 | 100 | 103 | 113 | 117 | 129 | 137 | 146 | 151 | 154 | 156 | 142 | 131 |
| 2022-23 | 100 | 101 | 103 | 104 | 104 | 100 | 98 | 94 | 91 | 86 | 89 | 90 |
| 2023-24 | 100 | 102 | 97 | 97 | 92 | 85 | 83 | 87 | 87 | 86 | 85 | 81 |
| 2024-25 | 100 | 99 | 103 | 101 | 102 | 102 | 102 | 103 | 106 | 108 | 110 | 108 |
| 2025-26 | 100 | 97 | 98 | 97 | 97 | 102 | 102 | 103 | 105 | 108 | 111 | 119 |

Read it one row at a time. Most years drift upward after harvest. Two years (2020-21 and 2021-22) ran far higher. Three years (2018-19, 2022-23, 2023-24) ended below harvest, one of them by almost a fifth.

## Step 6: Read the Spread as Percentiles

An average would hide all of that. Summarise each month with percentiles and a count of years above harvest:

```python
summary = pd.DataFrame({
    "p10": wide.quantile(0.10),
    "p25": wide.quantile(0.25),
    "median": wide.median(),
    "p75": wide.quantile(0.75),
    "p90": wide.quantile(0.90),
    "mean": wide.mean(),
    "years_above": (wide > 1).sum(),
})
print((summary * [100, 100, 100, 100, 100, 100, 1]).round(1))
```

Output, laid out as a table without the September row (percent of September, inflation-adjusted):

| Month | 10th | 25th | Median | 75th | 90th | Mean | Years above harvest |
|---|---|---|---|---|---|---|---|
| Oct | 98.6 | 99.3 | 100.6 | 101.6 | 102.1 | 100.4 | 6 of 10 |
| Nov | 97.5 | 99.2 | 102.0 | 104.9 | 107.0 | 102.5 | 6 of 10 |
| Dec | 97.4 | 99.6 | 101.9 | 105.8 | 110.2 | 103.5 | 7 of 10 |
| Jan | 96.7 | 100.2 | 102.8 | 106.1 | 117.2 | 105.2 | 7 of 10 |
| Feb | 97.4 | 100.2 | 102.2 | 107.3 | 123.1 | 106.1 | 7 of 10 |
| Mar | 96.0 | 98.8 | 102.4 | 108.3 | 129.3 | 107.2 | 7 of 10 |
| Apr | 93.2 | 96.2 | 103.5 | 108.5 | 141.8 | 109.1 | 7 of 10 |
| May | 90.9 | 95.6 | 105.7 | 111.7 | 146.4 | 110.7 | 7 of 10 |
| Jun | 85.7 | 96.0 | 107.5 | 111.5 | 153.9 | 111.3 | 7 of 10 |
| Jul | 88.3 | 94.8 | 108.6 | 113.4 | 144.4 | 111.8 | 7 of 10 |
| Aug | 88.9 | 93.5 | 107.0 | 116.6 | 133.9 | 109.7 | 7 of 10 |

What this says, in plain words:

* **The usual path is gentle.** The median year gained 2-3% by midwinter and 6-9% by May to July, after inflation.
* **The mean flatters.** The two drought-rally years pull the mean up to 11-12% in early summer. If you planned on the mean, you would expect more than the typical year delivered.
* **The band widens as you wait.** In October the middle half of years sat within about a point of harvest. By June the 10-90% band ran from 86% to 154%. Waiting is not free: you are buying a wider range of outcomes, good and bad.
* **Three years in ten, spring was below harvest.** The bad tail is not rare.

Now draw it; a chart is easier to share at the kitchen table:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 5))
x = range(12)
ax.fill_between(x, summary["p10"] * 100, summary["p90"] * 100, color="tab:blue", alpha=0.15, label="10-90% of years")
ax.fill_between(x, summary["p25"] * 100, summary["p75"] * 100, color="tab:blue", alpha=0.35, label="25-75% of years")
ax.plot(x, summary["median"] * 100, color="tab:blue", lw=2.5, label="median")
ax.axhline(100, color="grey", ls="--", lw=1)
ax.set_xticks(list(x), months)
ax.set_ylabel("Price vs September, % (inflation-adjusted)")
ax.set_title("Saskatchewan canola, crop years 2016-17 to 2025-26")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig("canola_fan.png", dpi=150)
```

The fan starts as a point at September and opens out towards summer, with the median climbing gently through it.

## Step 7: Check Whether the Pattern Holds

A pattern you see in ten years can still be luck. Three quick checks:

**1. Where did each year peak?**

```python
print(wide.idxmax(axis=1))
```

The highest month was May, June or July in five of the ten years and August in two more, but it was September itself in 2018-19, January in 2022-23 and October in 2023-24. So "the peak comes in early summer" is a tendency, not a rule.

**2. Do the two halves agree?** Compare `wide.loc[2016:2020].median()` with `wide.loc[2021:2025].median()`. The first five crop years had a July median of 108%, the last five 110%. Midwinter was 103% and 102%. When two separate halves tell roughly the same story, you can trust the shape a little more. If they disagreed badly, I would not build a plan on it.

**3. Does the same shape show up in other crops?** It does not, and that is the lesson. Running the same steps for other Saskatchewan crops over the same ten crop years gave these medians:

| Crop | Median Jan | Median Jul | Years above harvest in Jul |
|---|---|---|---|
| Canola | 103 | 109 | 7 of 10 |
| Wheat (except durum) | 104 | 106 | 6 of 10 |
| Oats | 108 | 108 | 6 of 10 |
| Durum wheat | 100 | 95 | 3 of 10 |
| Lentils | 109 | 90 | 4 of 10 |

Lentils peaked in midwinter and slid by summer; durum showed no carry at all. (For pulses I kept September as the base month for the comparison; with August as the base, as their earlier harvest suggests, the numbers shift a little.) Never borrow one crop's calendar for another. Run the numbers for the crop you actually grow.

## Step 8: Build a Simple Selling Plan

Sell in parts, give each part a target based on the percentiles and a deadline, so you never carry old crop into the next harvest. Start with what you need before you look at prices:

* **Cash needs.** Bills due in the fall (input accounts, rent, operating loan payments) usually decide how much has to go at harvest.
* **Storage and carrying cost.** Work out what it costs you to hold a tonne for one more month: interest on the money you are waiting for, bin space, insurance, risk of spoilage. Use your own number. If, for example, it came to $4 a tonne a month, holding from September to June would cost about $36 a tonne, which eats most of a typical 7% gain on a $730 crop.
* **Your local price.** The provincial average is not your elevator bid. Grade, freight and the local basis all differ. Apply the percentages to your own harvest bid, not to the Statistics Canada figure.

Then set three tranches. Here is a worked example for a farm with 1,500 tonnes of canola, using the September 2026 Saskatchewan average of $732.32 a tonne as the harvest price:

```python
harvest_price = df.loc["2026-09", "price"].iloc[0]
tonnes = 1500
plan = pd.DataFrame({
    "tranche": [1, 2, 3],
    "share": [0.30, 0.30, 0.40],
    "window": ["Sep-Oct", "Jan-Mar", "May-Jul"],
    "target_rel": [1.00, 1.03, 1.08],
    "deadline": ["31 Oct", "31 Mar", "31 Jul"],
})
plan["tonnes"] = plan["share"] * tonnes
plan["target_price"] = (plan["target_rel"] * harvest_price).round(0)
print(plan)
```

Output, tidied into a table:

| Tranche | Share | Tonnes | Window | Target | Target price | Deadline |
|---|---|---|---|---|---|---|
| 1 | 30% | 450 | Sep-Oct | harvest | $732 | 31 Oct |
| 2 | 30% | 450 | Jan-Mar | +3% | $754 | 31 Mar |
| 3 | 40% | 600 | May-Jul | +8% | $791 | 31 Jul |

Why these numbers? Tranche 1 covers fall cash needs and removes some risk straight away. Tranche 2's target of +3% sits near the midwinter median; at some point between January and March it was reached in five of the ten years. Tranche 3's +8% sits near the early-summer median and was reached between May and July in five of the ten years too: a coin flip, not a promise. The deadlines are the important part: if a target has not been hit by its date, you sell that tranche anyway (or decide, on purpose and in writing, to roll it forward). That rule is what protects you in a 2023-24 kind of year, when waiting cost almost a fifth.

Adjust the shares to your situation: tight cash flow and little storage mean a bigger first tranche; paid-for bins and a strong balance sheet allow holding more. Deferred delivery contracts, futures and options can lock a price now for later delivery; talk to your grain buyer or a marketing advisor you trust before using them.

## Step 9: Keep a Decision Log

Keep one small file and add a line every time you price or deliver grain:

```python
import csv
from datetime import date

with open("selling_log.csv", "a", newline="") as f:
    csv.writer(f).writerow([date.today().isoformat(), 2, 450, 756.00,
                            "Hit +3% target in Feb; sold tranche 2 at elevator bid"])
```

The columns are date, tranche, tonnes, price per tonne and a reason in your own words. At the end of the crop year, add the year's actual row to your table from Step 5 and compare: did the plan beat selling everything at harvest? Did a deadline save you or cost you? After a few years this log is worth more than any chart.

## Let an AI Assistant Help, Without Letting It Invent

An AI assistant is a good helper for the code and for explaining the results in plain words. It is not a source of prices. Two prompts I use:

**To write or fix the code:**

```text
I have a CSV from Statistics Canada table 32-10-0077-01 with columns
REF_DATE (YYYY-MM), GEO, "Farm products", UOM, VALUE.
Write pandas code that keeps GEO == "Saskatchewan" and products starting
with "Dry peas", labels each month with a crop year running August to July,
divides each month by that crop year's August price, and prints a table of
crop years by month. Do not make up any data; read everything from the file.
Explain each line in one short comment.
```

**To explain the chart or table:**

```text
Below is a table of monthly canola prices as a percent of the harvest month,
by percentile, for ten crop years. Explain to a farm family in plain words
what the typical year looked like, how wide the spread was, and how often
prices ended below harvest. Use only the numbers in the table. If I ask
something the table cannot answer, say so. Do not forecast next year.

[paste the Step 6 table here]
```

Then check every number it quotes against your table. Any price, year or reason ("prices rose because of...") that was not in what you gave it is a guess: leave it out of your plan.

## Common Mistakes and Troubleshooting

* **Planning on the average.** The mean is pulled up by one or two extreme years. Use the median for "typical" and the 10th percentile for "a bad year".
* **Comparing raw prices across ten years.** Without the relative-to-harvest step, the analysis mostly tells you which years had high prices overall, not when in the year to sell.
* **Using calendar years.** January to December splits each crop year in two. Line up the months from your harvest month.
* **Too few years.** Three or four years can show any shape you like. Ten is a reasonable minimum, and even ten includes only a handful of unusual years.
* **Forgetting carrying costs.** A 7% median gain minus storage and interest can be close to zero.
* **Treating the provincial average as your bid.** Use the percentages, then apply them to your own local price.
* **Letting a chatbot fill gaps.** If a month is missing, find out why; do not let an assistant "estimate" it for you.

If your product filter returns nothing, print `raw["Farm products"].unique()` and copy the exact name. The CPI file is large, so `usecols` keeps memory down.

## Action Checklist

1. Download tables 32-10-0077-01 and 18-10-0004-01 as CSV.
2. Load your crop and province; check units, duplicates, gaps and big jumps.
3. Adjust prices to today's dollars with your province's CPI.
4. Choose your harvest month and line up crop years from it.
5. Build the year-by-month table of prices relative to harvest.
6. Summarise with the 10th, 25th, 50th, 75th and 90th percentiles and years above harvest.
7. Draw the fan chart; check where each year peaked and whether both halves agree.
8. Work out your fall cash needs and your carrying cost per tonne per month.
9. Set three tranches with shares, targets and deadlines, applied to your local bid.
10. Log every sale, and review the plan when the crop year ends.

## Key Takeaways

* Comparing each month with the same year's harvest price reveals the seasonal shape that raw prices hide.
* Percentiles show the spread; for Saskatchewan canola the median year gained a few percent by winter and 6-9% by early summer, but three years in ten ended below harvest.
* The pattern differs by crop, so run the numbers for your own.
* Tranches with targets and firm deadlines turn history into a plan without betting the whole crop on one month.

## Wrapping Up

You now have a repeatable way to read ten years of crop prices, a chart you can explain to your family or your lender, and a written plan made before the market tests your nerves. None of it predicts next year, and it does not need to. It replaces "we always sell in October" with "here is what usually happens, here is how wide usual is, and here is what we will do either way".

This winter, run it for the crop you grow, put the fan chart on the fridge and write down your three tranches before spring arrives. Plant the seed, then check the soil.
