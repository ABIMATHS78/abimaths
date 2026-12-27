## Introduction to RFM Segmentation

Every online shop has the same three questions hiding in its order history. Who bought from us recently? Who keeps coming back? Who spends the most? Answer those three for every customer and you have **RFM segmentation**: Recency, Frequency and Monetary value. It is one of the oldest tools in retail analytics, and still one of the most useful, because it needs nothing more than an orders table and turns straight into decisions: who gets a thank-you, who gets a win-back email and who should never be sent a discount code.

We start from a real public dataset and let the questions come from it: clean about a million order lines, compute R, F and M per customer in pandas, score them 1 to 5, name the segments, give each an action, track monthly moves and, optionally, compare with k-means.

You need basic Python and pandas (reading a file, filtering rows, `groupby`); machine learning appears only in the optional last step.

## Why RFM Works

* **Recency**: a customer who bought last week is far more likely to buy again than one who last bought a year ago.
* **Frequency**: ten orders is a habit; one order is a trial.
* **Monetary**: some customers are worth much more than others.

None of this needs a model: it is careful counting, and most RFM mistakes come from dirty data.

## What You Need

Create a project folder and install four libraries:

```bash
mkdir rfm-shop
cd rfm-shop
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install pandas openpyxl matplotlib scikit-learn
```

I tested every block in this guide with Python 3.13, pandas 3.1 and scikit-learn 1.10. The numbers you see are the real outputs on this dataset.

### Get the Dataset

We will use **Online Retail II** from the UCI Machine Learning Repository ([dataset page](https://archive.ics.uci.edu/dataset/502/online+retail+ii), CC BY 4.0 licence). It holds every transaction of a UK-based online gift shop between 1 December 2009 and 9 December 2011, prices in pounds sterling. The dataset page warns that many of its customers are wholesalers, which will matter later.

Download the zip from the dataset page, unzip it and put `online_retail_II.xlsx` in your project folder. The workbook has two sheets, one per year, so we read both and stack them:

```python
import pandas as pd

sheets = pd.read_excel("online_retail_II.xlsx", sheet_name=None)
orders = pd.concat(sheets.values(), ignore_index=True)
orders.to_pickle("orders_raw.pkl")   # loads in a second next time

print(orders.shape)
```

```text
(1067371, 8)
```

Reading the Excel file takes about a minute; next time, use `pd.read_pickle("orders_raw.pkl")`.

## Step 1: Look Before You Clean

Each row is one product line on an invoice. Before computing anything, ask the data what is strange about it:

```python
print(orders.isna().sum())
print(orders["Invoice"].astype(str).str[0].value_counts())
print((orders["Quantity"] <= 0).sum(), "rows with zero or negative quantity")
print((orders["Price"] <= 0).sum(), "rows with zero or negative price")
print(orders.duplicated().sum(), "exact duplicate rows")
```

```text
Customer ID    243007
Description      4382
...
5    939382
4    108489
C     19494
A         6
22950 rows with zero or negative quantity
6207 rows with zero or negative price
34335 exact duplicate rows
```

Four findings already:

* **243,007 lines have no customer ID.** We cannot score a customer we cannot identify.
* **Invoices starting with "C" are cancellations** (19,494 lines, with negative quantities). The six starting with "A" are bad-debt adjustments.
* **Some prices are zero or negative**: free samples and accounting entries.
* **34,335 lines are exact duplicates**, which would double-count spending.

### Find the Stock Codes That Are Not Products

Real products here have codes that start with five digits. Everything else deserves a look:

```python
codes = orders["StockCode"].astype(str)
print(codes[~codes.str.match(r"^\d{5}")].value_counts().head(12))
```

```text
POST            2122
DOT             1446
M               1421
C2               282
D                177
S                104
BANK CHARGES     102
ADJUST            67
AMAZONFEE         43
...
```

`POST`, `DOT` and `C2` are postage and carriage, `M` is manual entries, `D` is discount, and the rest are samples, fees, adjustments and tests. They are not signs of loyalty, so they should not count as spending. Product variants such as `DCGS0058` and gift vouchers are real sales and stay in.

## Step 2: Clean the Orders

Each line of the cleaning step answers one finding above:

```python
NOT_PRODUCTS = ["POST", "DOT", "M", "C2", "D", "S", "BANK CHARGES", "ADJUST",
                "AMAZONFEE", "PADS", "CRUK", "B", "TEST001", "TEST002"]

clean = orders.rename(columns={"Customer ID": "customer_id"})
clean = clean.dropna(subset=["customer_id"])            # cannot score unknown buyers
clean = clean[clean["Price"] > 0]                        # free lines and adjustments
clean = clean[~clean["StockCode"].astype(str).isin(NOT_PRODUCTS)]
clean = clean.drop_duplicates().copy()                   # no double counting

clean["customer_id"] = clean["customer_id"].astype(int).astype(str)
clean["Invoice"] = clean["Invoice"].astype(str)
clean["is_return"] = clean["Invoice"].str.startswith("C")
clean["revenue"] = clean["Quantity"] * clean["Price"]

print(len(orders), "->", len(clean), "rows")
print(clean["customer_id"].nunique(), "customers")
print(clean["is_return"].sum(), "return rows kept (negative revenue)")
```

```text
1067371 -> 794168 rows
5875 customers
17586 return rows kept (negative revenue)
```

### Why We Keep the Returns

Many tutorials simply delete cancelled invoices. That leaves a trap. Customer 16446 ordered 80,995 paper craft kits on 9 December 2011 and cancelled the order twelve minutes later. Delete only the cancellation and this customer appears to have spent about £168,000, enough to look like one of the best customers in the shop.

So we keep return lines with their negative revenue. **Monetary becomes net spend** (sales minus returns), while **Frequency counts only real orders**, so a cancellation never looks like a visit.

## Step 3: Compute Recency, Frequency and Monetary

RFM is always measured from a **snapshot date**: "as of this day, how long since each customer's last order?" We write it as a function, because later we will run it on several dates.

```python
def rfm_table(orders, snapshot):
    past = orders[orders["InvoiceDate"] < snapshot]
    sales = past[~past["is_return"]]

    rfm = sales.groupby("customer_id").agg(
        last_order=("InvoiceDate", "max"),
        frequency=("Invoice", "nunique"),
    )
    rfm["recency"] = (snapshot - rfm["last_order"]).dt.days
    rfm["monetary"] = past.groupby("customer_id")["revenue"].sum()

    # customers whose returns cancel out their spending cannot be scored
    return rfm.loc[rfm["monetary"] > 0, ["recency", "frequency", "monetary"]]
```

Use the day after the last order in the data as the snapshot, as if you ran the analysis that morning:

```python
snapshot = clean["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
print("Snapshot date:", snapshot.date())

rfm = rfm_table(clean, snapshot)
print(len(rfm), "customers scored")
print(rfm.describe().round(1))
```

```text
Snapshot date: 2011-12-10
5838 customers scored
       recency  frequency  monetary
count   5838.0     5838.0    5838.0
mean     199.4        6.3    2802.7
50%       95.0        3.0     842.4
max      738.0      373.0  578408.6
```

The average customer spent £2,803 but the median customer £842, and one customer has 373 orders. The data is heavily skewed, which is why we score by rank, not raw values.

### Check the Trap Customer

```python
print(rfm.loc[["16446", "12346"]])
```

```text
             recency  frequency  monetary
customer_id
16446              0          2      2.90
12346            325          3    169.36
```

Customer 16446 now shows £2.90 of net spend, the truth. Customer 12346 had the same pattern with a huge storage-jar order. Always spot-check your biggest customers by hand.

## Step 4: Score Each Customer from 1 to 5

The classic approach splits each measure into five equal groups (quintiles) and gives 5 to the best fifth. For recency, best means fewest days.

### The Tie Problem

`pd.qcut` fails when many customers share the same value, because a bin edge cannot fall in the middle of identical values. The usual fix is to rank first with `method="first"`, which breaks ties by row order:

```python
def quintile(values, higher_is_better=True):
    ranks = values.rank(method="first", ascending=higher_is_better)
    return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)
```

That works well for recency and money. For frequency, check what it does:

```python
f_quintile = quintile(rfm["frequency"])
print(rfm.groupby(f_quintile)["frequency"].agg(["min", "max", "count"]))
```

```text
           min  max  count
frequency
1            1    1   1168
2            1    2   1167
3            2    4   1168
4            4    8   1167
5            8  373   1168
```

Scores 1 and 2 both contain one-order customers. Two identical customers get different scores purely because of row order. Over a quarter of customers here have one order, so quintiles cannot separate them fairly.

### Fixed Cut Points for Frequency

For frequency, use business cut points instead: 1 order, 2 orders, 3 to 4, 5 to 8, and 9 or more. These sit close to the quintile edges above, but identical customers always get the same score.

```python
F_BINS = [0, 1, 2, 4, 8, float("inf")]   # 1, 2, 3-4, 5-8, 9+ orders

def add_scores(rfm):
    rfm = rfm.copy()
    rfm["R"] = quintile(rfm["recency"], higher_is_better=False)
    rfm["F"] = pd.cut(rfm["frequency"], bins=F_BINS, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M"] = quintile(rfm["monetary"])
    rfm["RFM"] = rfm["R"].astype(str) + rfm["F"].astype(str) + rfm["M"].astype(str)
    return rfm

rfm = add_scores(rfm)
print(rfm.head(3))
```

```text
             recency  frequency  monetary  R  F  M  RFM
customer_id
12346            325          3    169.36  2  3  1  231
12347              2          8   4921.53  5  4  5  545
12348             75          5   1658.40  3  4  4  344
```

Customer 12347 is a "545": bought two days ago, eight orders, top fifth for spending.

### Read the Score Edges

Never trust scores you have not looked at. Print the range behind each score:

```python
for letter, column in [("R", "recency"), ("F", "frequency"), ("M", "monetary")]:
    print(rfm.groupby(letter)[column].agg(["min", "max", "count"]).round(0), "\n")
```

For this shop, R = 5 means an order in the last 19 days and R = 1 means more than 408 days ago. M = 5 means more than £2,840 of net spend. Write these edges down: your marketing colleagues will ask "what does a 5 actually mean?"

## Step 5: Name the Segments

A marketing team cannot act on a three-digit code, but it can act on a name. The widely used RFM segment map places customers on a grid of R against F. M is left out of the names because it moves closely with F; we use it later to rank customers inside a segment.

| R score | F score | Segment | In plain words |
|---|---|---|---|
| 5 | 4-5 | Champions | Bought very recently, buy often |
| 3-5 | 4-5 | Loyal | Regular buyers, not always the latest |
| 4-5 | 2-3 | Potential loyalists | Recent and building a habit |
| 5 | 1 | New customers | First order, very recent |
| 4 | 1 | Promising | One recent order |
| 3 | 3 | Need attention | Average, starting to drift |
| 3 | 1-2 | About to sleep | Few orders, going quiet |
| 1-2 | 3-4 | At risk | Used to buy, gone quiet |
| 1-2 | 5 | Can't lose | Were among the best, gone quiet |
| 1-2 | 1-2 | Hibernating | Few orders, long ago |

In code, the same map is a short function. The order of the checks matters, because the first match wins:

```python
def name_segment(r, f):
    if r == 5 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 4:
        return "Loyal"
    if r <= 2 and f == 5:
        return "Can't lose"
    if r <= 2 and f >= 3:
        return "At risk"
    if r <= 2:
        return "Hibernating"
    if r == 3 and f == 3:
        return "Need attention"
    if r == 3:
        return "About to sleep"
    if f >= 2:
        return "Potential loyalists"
    if r == 4:
        return "Promising"
    return "New customers"

rfm["segment"] = [name_segment(r, f) for r, f in zip(rfm["R"], rfm["F"])]
```

## Step 6: Check Sizes and Revenue Share

A segment only matters if it is big enough to act on or valuable enough to protect. Summarise each one:

```python
summary = rfm.groupby("segment").agg(
    customers=("recency", "size"),
    avg_days_since=("recency", "mean"),
    avg_orders=("frequency", "mean"),
    revenue=("monetary", "sum"),
)
summary["pct_customers"] = 100 * summary["customers"] / summary["customers"].sum()
summary["pct_revenue"] = 100 * summary["revenue"] / summary["revenue"].sum()
summary = summary.sort_values("revenue", ascending=False).round(1)
print(summary)
```

```text
                     customers  avg_days_since  avg_orders    revenue  pct_customers  pct_revenue
Champions                  801             7.9        19.7  8526607.8           13.7         52.1
Loyal                     1051            64.3        10.3  4436720.2           18.0         27.1
At risk                    647           361.0         4.3   908102.0           11.1          5.5
Potential loyalists        711            24.7         2.9   679289.8           12.2          4.2
Hibernating               1622           453.0         1.3   674831.5           27.8          4.1
Can't lose                  66           328.8        17.1   464359.5            1.1          2.8
Need attention             285           109.6         3.5   370367.7            4.9          2.3
About to sleep             419           106.7         1.4   224038.7            7.2          1.4
Promising                  163            37.4         1.0    53482.7            2.8          0.3
New customers               73            10.4         1.0    24516.0            1.3          0.1
```

This table is the story of the shop:

* **Champions and Loyal customers are under a third of customers but bring 79% of net revenue.**
* **Hibernating is the biggest group (28% of customers) but brings only 4% of revenue.** Spending heavily to wake them up rarely pays.
* **Can't lose is tiny (66 customers) but averaged 17 orders each.** These are former stars, and every one of them is worth a personal look.

## Step 7: Chart the RFM Grid

A grid of R against F shows where your customers sit at a glance:

```python
grid = rfm.pivot_table(index="R", columns="F", values="recency", aggfunc="size")
grid = grid.sort_index(ascending=False)
print(grid)
```

```text
F    1    2    3    4    5
R
5   73  119  175  251  550
4  163  153  264  275  312
3  244  175  285  276  188
2  412  262  273  170   50
1  713  235  151   53   16
```

Now draw it as a heat map with the segment name in every cell:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(grid.values, cmap="YlGn")
ax.set_xticks(range(5), labels=grid.columns)
ax.set_yticks(range(5), labels=grid.index)
ax.set_xlabel("F score (orders)")
ax.set_ylabel("R score (recent = 5)")
for i, r in enumerate(grid.index):
    for j, f in enumerate(grid.columns):
        n = grid.loc[r, f]
        ax.text(j, i, f"{name_segment(r, f)}\n{n}", ha="center", va="center",
                fontsize=7, color="white" if n > 450 else "black")
fig.colorbar(im, label="customers")
ax.set_title("Customers on the RFM grid")
fig.tight_layout()
fig.savefig("rfm_grid.png", dpi=150)
```

Two corners light up: the top right (550 Champions with R = 5 and F = 5) and the bottom left (713 one-order customers gone for over a year). A healthy shop slowly moves weight towards the top right.

## Step 8: Turn Each Segment into an Action

Write one action per segment and, just as important, what not to do:

| Segment | What to do | What not to do |
|---|---|---|
| Champions | Thank them, early access to new ranges, ask for reviews and referrals | No discounts: they buy at full price already |
| Loyal | Loyalty perks, recommendations based on past orders | Do not flood them with emails |
| Potential loyalists | A second-order nudge, product guides, a small bundle offer | Do not give away margin on the first visit back |
| New customers | Welcome series, delivery and returns information | No hard sell before the first order arrives |
| Promising | A helpful follow-up on what they bought | Do not treat them as loyal yet |
| Need attention | Personalised picks, a limited-time reason to return | Generic newsletters only |
| About to sleep | Reminder of popular products, a gentle offer | Big discounts |
| At risk | Win-back email: "here is what is new since your last order" | Silence |
| Can't lose | Personal contact from a real staff member, ask what went wrong | A mass discount email |
| Hibernating | One low-cost reactivation try, then reduce contact | Expensive campaigns |

### Rank Customers Inside a Segment with M

Here M earns its place. Inside At risk and Can't lose, start with the customers who spent the most:

```python
priority = rfm[rfm["segment"].isin(["At risk", "Can't lose"]) & (rfm["M"] == 5)]
print(len(priority), "high-value customers slipping away")
print(priority.sort_values("monetary", ascending=False).head(3))
```

```text
94 high-value customers slipping away
             recency  frequency  monetary  R  F  M  RFM     segment
customer_id
16754            372         29  54692.82  2  5  5  255  Can't lose
13093            275         55  53283.30  2  5  5  255  Can't lose
17850            372        155  50407.77  2  5  5  255  Can't lose
```

Customer 17850 placed 155 orders and has not ordered for a year. That is not a newsletter problem. Someone should pick up the phone.

### Export the Segments for Your Email Tool

```python
export = rfm.reset_index()[["customer_id", "segment", "R", "F", "M"]]
export.to_csv(f"segments_{snapshot.date()}.csv", index=False)
```

Export IDs and segments only, and join them to contact details inside your email or CRM tool, where consent and unsubscribe settings already live.

## Step 9: Let an AI Assistant Draft the Messages

An AI assistant is good at drafting segment-specific emails. It does not need, and must not get, any personal data: no names, emails, addresses or customer IDs. Give it the segment profile instead:

```python
at_risk_ids = rfm.index[rfm["segment"] == "At risk"]
profile = summary.loc[["At risk"], ["customers", "avg_days_since", "avg_orders"]]
top_products = (clean[clean["customer_id"].isin(at_risk_ids) & ~clean["is_return"]]
                .groupby("Description")["customer_id"].nunique()
                .sort_values(ascending=False).head(5))
print(profile.to_string())
print(top_products)
```

```text
         customers  avg_days_since  avg_orders
At risk        647           361.0         4.3
WHITE HANGING HEART T-LIGHT HOLDER    211
REGENCY CAKESTAND 3 TIER              147
BAKING SET 9 PIECE RETROSPOT          114
...
```

Paste those numbers into this prompt:

```text
You are helping a small online gift shop write a win-back email.

Segment: "At risk". 647 customers. On average they placed 4.3 orders,
but their last order was about 361 days ago.
Products most of them bought: white hanging heart T-light holder,
regency cakestand 3 tier, baking set 9 piece retrospot.

Write 3 subject lines (under 50 characters) and one email body
(under 120 words) that:
- reminds them of products like the ones they bought, without
  claiming to know what any individual ordered
- mentions what is new in the shop, using the placeholder [NEW RANGE]
- offers [OFFER] only once, near the end
- has one clear button text
- uses a warm, plain tone, with no fake urgency
```

Read every draft, fill the placeholders with true details, and send through your normal email tool. The AI writes; you decide.

## Step 10: Repeat Monthly and Track the Moves

Because `rfm_table` takes any snapshot date, comparing two months is easy:

```python
def segments_at(snapshot):
    table = add_scores(rfm_table(clean, snapshot))
    return pd.Series([name_segment(r, f) for r, f in zip(table["R"], table["F"])],
                     index=table.index)

june = segments_at(pd.Timestamp("2011-06-01"))
december = segments_at(pd.Timestamp("2011-12-01"))

moves = pd.crosstab(june, december.reindex(june.index),
                    rownames=["June"], colnames=["December"])
from_top = moves.loc[["Champions", "Loyal"]].T
print(from_top[from_top.sum(axis=1) > 0])
```

```text
June           Champions  Loyal
December
At risk               35    117
Can't lose             9     39
Champions            311    211
Loyal                293    394
```

Of June's 648 Champions, 311 were still Champions in December, 293 had slipped to Loyal and 44 were At risk or Can't lose. Meanwhile 211 Loyal customers moved up to Champions. These flows are your real scorecard: a campaign works if it moves people up the grid, not if it has a high open rate.

Customers who first appear after June show up in `december.index.difference(june.index)`. Store each month's segments with the date, and you can chart these flows over a whole year.

## Common Pitfalls and How to Avoid Them

### One-Off Big Buyers and Wholesalers

This shop sells to many wholesalers, and it shows:

```python
top1 = rfm["monetary"] >= rfm["monetary"].quantile(0.99)
share = 100 * rfm.loc[top1, "monetary"].sum() / rfm["monetary"].sum()
print(top1.sum(), "customers bring", round(share, 1), "% of revenue")
```

```text
59 customers bring 31.2 % of revenue
```

Fifty-nine accounts bring nearly a third of revenue, and retail-style emails make little sense for them. Score business customers separately from consumers, or at least flag them. For one-off giant orders, read the invoices.

### Seasonality

```python
monthly = clean.groupby(clean["InvoiceDate"].dt.to_period("M"))["revenue"].sum()
print(monthly.loc["2010-09":"2011-02"].round(0))
```

```text
2010-09     778185.0
2010-10     986339.0
2010-11    1121081.0
2010-12     547894.0
2011-01     471430.0
2011-02     434018.0
```

November revenue is more than double February's. A customer who buys every Christmas looks At risk in October and like a Champion in December. Compare with the same month last year, and consider a 12-month window for F and M.

### Other Mistakes

1. **Deleting cancellations without their original orders**, which inflates M.
2. **Quintiles on frequency** when many customers share one order.
3. **The wrong snapshot date**, such as today on a file that ended months ago: everyone looks asleep.
4. **Treating scores as absolute across months.** Quintiles are relative, so keep the raw days next to the scores.
5. **Sending personal data to an AI assistant.** Profiles and products only.
6. **Discounting Champions.** You train your best customers to wait for codes.

## Optional: Compare with K-Means Clustering

RFM uses fixed rules. K-means lets the data draw its own groups. Log the skewed values first, then scale, because k-means measures plain distances:

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X = np.log1p(rfm[["recency", "frequency", "monetary"]])
X = StandardScaler().fit_transform(X)

kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
rfm["cluster"] = kmeans.fit_predict(X)
print(rfm.groupby("cluster")[["recency", "frequency", "monetary"]].median().round(0))
```

```text
         recency  frequency  monetary
cluster
0          400.0        1.0     267.0
1           23.0        3.0     711.0
2           16.0       13.0    4926.0
3          176.0        5.0    1451.0
```

The four clusters read like "gone", "new and light", "best" and "fading regulars". Cross-tabulate them with your segments:

```python
print(pd.crosstab(rfm["segment"], rfm["cluster"]))
```

Most Champions land in cluster 2, most Hibernating customers in cluster 0 and most At risk customers in cluster 3, so the two methods agree on the big picture. K-means is a good check on your segment map, but named RFM segments are easier to explain, more stable month to month, and turn directly into actions. See the [scikit-learn clustering guide](https://scikit-learn.org/stable/modules/clustering.html) for more.

## Your Monthly RFM Checklist

* [ ] Load the latest orders and rerun the cleaning step.
* [ ] Check missing IDs, cancellations, non-product codes and duplicates have not changed shape.
* [ ] Set the snapshot to the day after the last order.
* [ ] Spot-check the ten biggest customers by hand.
* [ ] Print the score edges and note what a 5 means this month.
* [ ] Review segment sizes and revenue share against last month.
* [ ] Cross-tabulate last month against this month to see the moves.
* [ ] Call or email the top Can't lose and At risk customers by M.
* [ ] Draft segment messages from profiles only, review them, send through your email tool.
* [ ] Save the month's segments with the date.

## Key Takeaways

* **RFM needs only an orders table** and turns straight into decisions.
* **Cleaning is most of the work**: keep returns as negative revenue so M is net spend.
* **Rank before `qcut`** for recency and money; **use fixed cut points for frequency** when many customers have one order.
* **Names beat codes**: a ten-segment map on R and F, with M to rank inside each segment.
* **Every segment gets an action and a "do not"**, especially no discounts for Champions.
* **Run it monthly and watch the moves**: the flow between segments is the real measure of success.

## Wrapping Up

Try your new workflow on your own orders export; a CSV with order ID, customer ID, date and amount is enough. Show the segment table to whoever writes your emails and ask which segment they would treat differently tomorrow.

With patience, iron becomes a needle. Save this guide, run it again next month, and watch your customers move up the grid.
