## Introduction: The Winter the Shelf Ran Empty

Picture a busy health centre in the Lubombo region. Every winter, from June to August, coughs and chest infections fill the waiting room, and the nurses hand out more courses of amoxicillin than in any other season. One July the shelf ran empty on the twentieth. For eleven days, mothers walked home with a referral slip instead of medicine. The monthly report showed a strangely low number for July, and the next order, based on that low number, was too small as well.

Nobody did anything foolish. The order was simply based on last month's figure, and last month's figure was lying. This guide is about doing better with tools you can learn in an afternoon: a few lines of pandas, a forecasting model from statsmodels, and one honest test that tells you whether the model deserves your trust.

We will forecast next month's need for one medicine, step by step. We start with the simplest possible forecasts, called **baselines**, then fit a **Holt-Winters exponential smoothing** model, and then do the part most tutorials skip: a **rolling-origin backtest** that replays the past month by month and scores every method fairly. Finally we turn the forecast into an actual order quantity, with safety stock, and talk about the months when you should not trust the model at all.

Kancane kancane: slowly, slowly, we get there.

## Who This Guide Is for and What You Need

This guide is for anyone who orders stock and wants numbers they can defend: pharmacists and supply officers, data analysts in health programmes, small shop owners, and students learning forecasting. The example is a clinic medicine, but the same steps work for spare parts, school meals or coffee beans.

You need:

→ **Python 3.12 or newer** (the current NumPy release requires it; current pandas needs 3.11 or newer and statsmodels 3.10 or newer).

→ Four libraries, installed in one line:

```bash
pip install pandas numpy matplotlib statsmodels
```

→ Basic Python: you can run a script, and you have seen a pandas DataFrame before.

→ About an hour, and ideally a monthly history of your own: at least two full years, three or more is better.

You do not need any statistics beyond averages. Every formula in this guide is explained with numbers.

## Step 1: Build a History You Can Trust

Real dispensing records are private, so we will simulate four years of monthly data for one medicine: January 2023 to December 2026. The simulation has the three things real clinic data has: slow growth as more patients register, a winter peak, and random noise. It also has two winters where the shelf ran empty, which is the trap we want to learn to see.

The number is **courses dispensed**: one course is one patient's treatment pack.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
months = pd.date_range("2023-01-01", periods=48, freq="MS")   # MS = month start

base = 400 + 2.5 * np.arange(48)                               # slow growth
winter = 1 + 0.35 * np.exp(-((months.month - 7) ** 2) / 3)    # peak in June to August
dispensed = np.round(base * winter + rng.normal(0, 25, 48)).astype(int)

df = pd.DataFrame({"dispensed": dispensed, "stockout_days": 0}, index=months)
df.index.name = "month"

# Two winters when the shelf ran empty: dispensing was capped, demand was hidden
df.loc["2024-07-01", ["dispensed", "stockout_days"]] = [395, 11]
df.loc["2025-06-01", ["dispensed", "stockout_days"]] = [430, 9]

df.to_csv("dispensing.csv")
print(df.tail(6))
```

Notice the second column, `stockout_days`. Most stock systems can tell you how many days a product had zero stock in a month. If yours cannot, ask the nurses: they always remember. **Record stock-out days next to every monthly number.** It is the single most useful column you can add to a medicine history, and we will need it in Step 3.

When you use your own data, load it the same way, with one row per month and the month as the index:

```python
df = pd.read_csv("dispensing.csv", parse_dates=["month"], index_col="month")
df.index.freq = "MS"
```

Check that no month is missing: `len(df)` should equal the number of months between the first and last date. A missing month silently shifts the seasons and confuses every seasonal method.

## Step 2: Plot the Series and Read Its Story

Before any model, look at the data. A forecast is only a careful way of saying "the future will look like the past in these ways", so you need to see what those ways are.

```python
import matplotlib.pyplot as plt

ax = df["dispensed"].plot(figsize=(10, 4), marker="o", title="Amoxicillin courses dispensed per month")
stockouts = df[df["stockout_days"] > 0]
ax.scatter(stockouts.index, stockouts["dispensed"], color="red", s=80, zorder=3, label="stock-out month")
ax.set_ylabel("courses")
ax.legend()
plt.tight_layout()
plt.savefig("dispensing.png")
```

Then summarise by year and by calendar month:

```python
print(df["dispensed"].groupby(df.index.year).mean().round())
print(df["dispensed"].groupby(df.index.month).mean().round())
```

Here is what this series tells you when you read it slowly:

| What you see | What it means for the forecast |
|---|---|
| Each year's average is higher than the last | There is a **trend**: last year's numbers alone will be too low |
| June, July and August are far above the rest | There is **seasonality** with a period of 12 months |
| Winter months sit well over 100 courses above a quiet month | Seasonal swings are big compared with the noise |
| July 2024 and June 2025 dip right in the middle of winter | These are **stock-out months**: the dip is a supply problem, not low demand |

That last row is the story behind the empty shelf. Dispensing records measure what left the shelf, not what patients needed. When the shelf is empty, demand keeps arriving but dispensing stops. Statisticians call this **censored demand**. If you feed those months to a model unchanged, it learns that winter demand sometimes collapses, and it will order too little next winter. The mistake feeds itself.

## Step 3: Repair the Months When the Shelf Was Empty

The fix is to estimate what demand would have been. The simplest honest method assumes demand during the stock-out days ran at the same daily rate as the days with stock:

**estimated demand = dispensed × days in month ÷ days in stock**

For July 2024: 395 courses in 20 days with stock, so 395 × 31 ÷ 20 ≈ 612.

```python
days = df.index.days_in_month
df["demand"] = (df["dispensed"] * days / (days - df["stockout_days"])).round()

print(df.loc[df["stockout_days"] > 0, ["dispensed", "stockout_days", "demand"]])
```

```text
            dispensed  stockout_days  demand
month
2024-07-01        395             11   612.0
2025-06-01        430              9   614.0
```

Both repaired months now sit where a winter month should. A few cautions:

→ This is an **estimate**, not a fact. Keep the original `dispensed` column and write down which months you changed and why.

→ If the shelf was empty for most of the month, the daily rate rests on very few days. In that case use the same month last year, adjusted for growth, or ask the clinic how many patients were turned away.

→ Partial stock-outs count too. If the clinic rationed (half courses, or only children), the dispensed number is too low even with zero stock-out days. Ask.

From here on we forecast the `demand` column.

```python
y = df["demand"]
```

When I ran the full backtest below on the unrepaired numbers, the model's error almost doubled. Repairing two months mattered more than any choice of model.

## Step 4: Start with Two Baselines

A **baseline** is the forecast a sensible person would make with no model at all. You must always have one, because a model is only useful if it beats it. Many fancy forecasts do not.

**Naive forecast:** next month will be the same as this month.

**Seasonal-naive forecast:** next month will be the same as the same month last year. For a series with a strong yearly pattern, this is the baseline to beat.

```python
naive = y.iloc[-1]          # last month
seasonal_naive = y.iloc[-12]  # same month, one year earlier
print(f"Naive forecast for January 2027: {naive:.0f}")
print(f"Seasonal-naive forecast for January 2027: {seasonal_naive:.0f}")
```

Each has an obvious weakness. The naive forecast is always one step late: it predicts a quiet June right before the winter rush, because May was quiet. The seasonal-naive forecast knows about winter, but it ignores growth, so in a growing clinic it is usually too low. A good model should fix both problems at once.

## Step 5: Fit Holt-Winters Exponential Smoothing

**Exponential smoothing** forecasts with weighted averages of the past, where recent months count more than old ones. The **Holt-Winters** version tracks three things at once and updates them every month:

→ **Level**: where demand is right now, with the seasons taken out.

→ **Trend**: how much the level grows per month.

→ **Season**: how much each calendar month sits above or below the level (for example, July is roughly 160 courses above a quiet month).

The forecast for next month is simply level + trend + that month's seasonal amount. The model learns how fast to update each part from the data.

In statsmodels this is the `ExponentialSmoothing` class:

```python
import warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tools.sm_exceptions import ConvergenceWarning

warnings.simplefilter("ignore", ConvergenceWarning)   # see the note below

def fit_holt_winters(series):
    model = ExponentialSmoothing(
        series,
        trend="add",              # demand grows by roughly the same amount each month
        seasonal="add",           # each calendar month adds or removes a fixed amount
        seasonal_periods=12,      # the pattern repeats every 12 months
        initialization_method="estimated",
    )
    return model.fit()

fit = fit_holt_winters(y)
print(fit.forecast(3).round())
```

```text
2027-01-01    530.0
2027-02-01    532.0
2027-03-01    513.0
```

Three choices are worth understanding:

→ `trend="add"` assumes steady growth. If you expect growth to flatten, add `damped_trend=True`.

→ `seasonal="add"` assumes the winter bump is a fixed number of courses. If the bump grows in proportion as the clinic grows, try `seasonal="mul"` (multiplicative). On this data both scored almost the same in the backtest, so I kept the simpler one.

→ The fit needs **at least two full years** to learn the seasons. With less, use the seasonal-naive forecast and come back next year.

A note on the warning: statsmodels sometimes prints a `ConvergenceWarning` when its optimiser stops before it is fully sure of the best settings. On a short monthly series this is common and the forecasts are usually still sensible. Silencing it is fine, **as long as the backtest below checks the forecasts**. That check is what protects you, not the absence of warnings.

The forecast says 530 courses for January 2027. Is that good? You cannot tell from one number. You need a test.

## Step 6: The Honest Test, a Rolling-Origin Backtest

The tempting test is to fit the model on all four years and see how well its line hugs the data. That is cheating, because the model has already seen the answers. The only fair test of a forecast is to make it **before** you know what happened.

A **rolling-origin backtest** replays history that way. You pretend it is the end of December 2024 and fit the model on the first 24 months only. You forecast January 2025, then reveal the actual number and record the error. Then you move one month forward: fit on 25 months, forecast February, compare, and so on until the end of the data. The training window grows by one month each step; the forecast origin rolls forward. This is also called an **expanding-window** backtest.

It copies exactly what you will do in real life: every month, with the data you have, forecast one month ahead.

```python
rows = []
for end in range(24, len(y)):          # first origin: after 24 months of history
    train = y.iloc[:end]               # only the past is visible
    actual = y.iloc[end]               # the month we try to forecast
    rows.append({
        "month": y.index[end],
        "actual": actual,
        "naive": train.iloc[-1],
        "seasonal_naive": train.iloc[-12],
        "holt_winters": fit_holt_winters(train).forecast(1).iloc[0],
    })

backtest = pd.DataFrame(rows).set_index("month")
print(backtest.round().tail(12))
```

That gives 24 honest forecasts per method, one for each month of 2025 and 2026. The loop fits 24 models, which takes a few seconds.

Now score them. Use more than one number, because each one tells you something different:

→ **MAE** (mean absolute error): the average size of the miss, in courses. Easy to explain to a pharmacist: "on average we are 22 courses off".

→ **MAPE** (mean absolute percentage error): the average miss as a percentage of the actual. Useful for comparing medicines of different sizes.

→ **Bias**: the average of actual minus forecast. Positive means you usually forecast too low, which is the dangerous direction for medicine.

→ **RMSE** (root mean squared error): like MAE but punishes big misses more. We will use it for safety stock.

```python
scores = {}
for method in ["naive", "seasonal_naive", "holt_winters"]:
    error = backtest["actual"] - backtest[method]
    scores[method] = {
        "MAE": error.abs().mean(),
        "MAPE %": (error.abs() / backtest["actual"]).mean() * 100,
        "bias": error.mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
    }
print(pd.DataFrame(scores).T.round(1))
```

```text
                 MAE  MAPE %  bias  RMSE
naive           41.3     7.9   2.4  50.3
seasonal_naive  42.3     8.0  38.8  49.4
holt_winters    22.1     4.2   8.6  29.0
```

One warning about MAPE: it divides by the actual, so it breaks when a month has zero or very few units. For slow-moving medicines, stick to MAE.

## Step 7: Read the Scores Like a Story

The table is short, but it says a lot.

**Holt-Winters halves the error.** An average miss of about 22 courses, against about 42 for either baseline. That is the difference between ordering a box too many and turning patients away.

**The seasonal-naive forecast is badly biased.** Its bias of +38.8 means it forecast about 39 courses too low on average. That is the growth it ignores: copying last year's July in a clinic that grows every year always comes up short.

**The naive forecast is unbiased but late.** Its bias is close to zero, yet its MAE is just as bad, because it misses every turn of the season by a month. Low bias does not mean good.

**Holt-Winters is still slightly low, too.** A bias of +8.6 courses is small but real, and it points the dangerous way. Watch it every month. If it grows, something has changed.

Then look at the individual months, not only the averages. In this backtest the biggest Holt-Winters miss was September 2026: it forecast 528 and the actual was 591, because winter lingered into spring. No model built on averages would have seen that coming. A nurse who watched the weather might have. **This is why a forecast is a starting point for a conversation with the clinic, not a replacement for it.**

To see the forecasts and actuals together, plot the backtest:

```python
ax = backtest[["actual", "seasonal_naive", "holt_winters"]].plot(figsize=(10, 4), marker="o")
ax.set_title("Backtest: one-month-ahead forecasts against what happened")
ax.set_ylabel("courses")
plt.tight_layout()
plt.savefig("backtest.png")
```

## Step 8: Turn the Forecast into an Order

A forecast is not an order. The warehouse needs one number: how many courses to send. Three more pieces turn one into the other.

**1. Cover the period until the next delivery can arrive.** In our example the health centre orders at the end of each month and the delivery arrives early the next month, so one order must last one month. If your review period plus lead time is longer, add up the forecasts for every month it covers.

**2. Add safety stock for the forecast error.** The forecast will be wrong; the backtest told you by how much. A common rule is:

**safety stock = z × RMSE**

where **z** sets how often you accept running short. With z = 1.65, the stock covers the forecast error in about 95 out of 100 months, if errors are roughly bell-shaped and unbiased. Medicine for children with pneumonia deserves a high z; a slow-moving cream can have a lower one. If the order must cover several months, a rough rule is to multiply the safety stock by the square root of the number of months.

**3. Subtract what you already have.** Stock on the shelf, and stock already ordered but not yet delivered.

```python
forecast_next = fit_holt_winters(y).forecast(1).iloc[0]   # January 2027
rmse = scores["holt_winters"]["RMSE"]                       # from the backtest
z = 1.65                                                    # about 95 % of months covered

safety_stock = z * rmse
stock_on_hand = 140          # counted on the last day of December
on_order = 0                 # ordered earlier but not yet delivered

order = forecast_next + safety_stock - stock_on_hand - on_order
print(f"Forecast {forecast_next:.0f} + safety stock {safety_stock:.0f} "
      f"- on hand {stock_on_hand} = order {order:.0f}")
```

```text
Forecast 530 + safety stock 48 - on hand 140 = order 438
```

Round up to the pack size the warehouse supplies (for example, to 440 if courses come in boxes of 10), and never order a negative number: if the result is below zero, order nothing this month.

Notice how the backtest earned its keep twice. It told you which model to use, and its RMSE set the safety stock. Without an honest backtest, you would be guessing both.

Also notice the fixed target that falls out of this: the stock you want right after a delivery arrives is forecast plus safety stock, 578 courses. Every month, the order simply tops the shelf up to that target.

## When Not to Trust the Model

A forecast learns the past. It is blind to anything the past did not contain. Override it, or at least talk to people first, when:

→ **Something changed in the world.** A new treatment guideline, a vaccination campaign, a disease outbreak, a new clinic opening nearby, or a road washed away. The model will keep forecasting the old pattern for months.

→ **The history is too short.** Under two years, the seasons cannot be learned. Use seasonal-naive and expert judgement.

→ **The model loses to the baseline.** If your backtest MAE is not clearly better than seasonal-naive, use seasonal-naive. It is simpler and easier to explain.

→ **The recent errors are growing.** Re-run the backtest every month and look at the last six errors. A run of misses in the same direction means the pattern has shifted.

→ **The data has holes.** Many stock-out months, rationing, or months copied from the previous report. Clean the history first; no model fixes bad records.

→ **Demand is tiny and lumpy.** A medicine dispensed 0, 0, 3, 0, 1 times a month needs different methods (look up intermittent-demand forecasting, such as Croston's method). Holt-Winters will produce nonsense fractions.

## Common Mistakes

| Mistake | Why it hurts | Fix |
|---|---|---|
| Scoring the model on data it was fitted on | Errors look far smaller than they will be | Rolling-origin backtest, always |
| No baseline | You cannot tell if the model helps | Compare with naive and seasonal-naive |
| Training on stock-out months as they are | The model learns false dips and orders too little | Record stock-out days and repair those months |
| Shuffling months into random train and test sets | The model peeks at the future | Keep time order: train on the past only |
| Reporting only MAPE | Breaks on small numbers, hides bias | Report MAE, bias and RMSE too |
| Safety stock as a fixed guess ("plus 10 %") | Too much for steady items, too little for volatile ones | Base it on the backtest RMSE |
| Forgetting stock already on order | Double orders and expired stock | Subtract on-hand and on-order |
| Fitting once and never checking again | Patterns drift and nobody notices | Re-run the backtest every month |

## The One-Page Checklist

Print this and keep it next to the order form.

**Data**
- [ ] One row per month, no missing months, at least 24 months
- [ ] Stock-out days recorded next to every month
- [ ] Stock-out and rationing months repaired, original numbers kept, changes written down

**Look**
- [ ] Plotted the series and named the trend, the season and any odd months
- [ ] Checked the odd months with the people who were there

**Model**
- [ ] Naive and seasonal-naive baselines computed
- [ ] Holt-Winters fitted with `seasonal_periods=12`
- [ ] Rolling-origin backtest over at least 12 months, one month ahead
- [ ] MAE, MAPE, bias and RMSE compared; model clearly beats seasonal-naive

**Order**
- [ ] Forecast covers review period plus lead time
- [ ] Safety stock = z × backtest RMSE, with z chosen for how critical the medicine is
- [ ] Subtracted stock on hand and on order; rounded up to pack size; no negative orders

**Every month**
- [ ] Added the new month, re-ran the backtest, checked the last six errors
- [ ] Asked the clinic: anything coming that the past does not know about?

## Key Takeaways

- Dispensing records show what left the shelf, not what patients needed: record stock-out days and repair those months before forecasting.
- Always compare a model with naive and seasonal-naive baselines; if it does not beat seasonal-naive, use seasonal-naive.
- Holt-Winters tracks level, trend and season, and on this growing, seasonal series it halved the error of both baselines.
- Only a rolling-origin backtest, which forecasts each month using only the months before it, tells you how good a forecast really is.
- The backtest's RMSE gives you the safety stock, and order = forecast + safety stock − on hand − on order.
- A forecast starts the conversation with the clinic; it does not replace it.

## Wrapping Up

You have taken one medicine from a raw monthly count to an order you can defend: a cleaned history, two baselines, a Holt-Winters model, an honest backtest and a safety stock built from real errors. Try it this week on one item from your own records, ideally the one that runs out most often. Then wrap the loop in a function and run it for your top ten items; you will quickly see which ones the model handles well and which need a human eye. When you are comfortable, extend the backtest to forecast two or three months ahead, which is what longer supply chains need.

Kancane kancane. One medicine, one month, one honest test at a time, and the shelves stay full.
