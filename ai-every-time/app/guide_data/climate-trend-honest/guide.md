## Introduction: One Question, Asked Carefully

"Is it really warming here?" It is the first question visitors ask at any Antarctic station, and it sounds simple. You have a thermometer. You have a list of yearly averages going back decades. Surely you just look at the numbers?

Look at a real station record, though, and the numbers argue with each other. One year is the warmest on record, and two years later it is one of the coldest. Draw a straight line through the points and you get a slope, but how much should you trust it? Would it change if the record started ten years later? Could the weather alone have drawn that line?

This guide answers those questions step by step, the way a careful measurement should be made. You will take a record of annual mean temperatures, turn it into anomalies against a fixed baseline, fit a linear trend with a confidence interval in **statsmodels**, check whether neighbouring years are correlated (they usually are, and it matters a great deal), run the **Mann-Kendall test** with **Sen's slope** as a second opinion that does not care about outliers, and then see how much the answer moves when you change the start and end years. Finally, you will write one honest sentence about the result.

We will repeat the core idea often, because it is the one people forget: **a trend is a measurement, and every measurement needs an uncertainty.** A slope without an interval is only half an answer.

### Who This Guide Is for

This guide is for beginners in data analysis who know a little Python: students, environmental scientists, analysts and anyone curious about their local climate record. You do not need a statistics background. If you know what an average is and have run a Python script before, you are ready. The same method works for any yearly series: river flow, sea ice extent, sales.

### What You Need

- Python 3.10 or newer.
- About an hour, and a cup of something warm.
- Five libraries (numpy comes with pandas):

```bash
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install pandas statsmodels scipy pymannkendall matplotlib
```

The numbers in this guide come from a run with statsmodels 0.15 and pymannkendall 1.4.3. If your output matches the tables below, your setup is working.

## The Record We Will Use: Polar Point Station

To learn a method, it helps to know the right answer in advance. So our main example is a made-up coastal Antarctic station, Polar Point, with a record from 1957 (the International Geophysical Year, when many Antarctic stations began measuring) to 2026. We create it with a few lines of code, and we decide its true warming rate ourselves: **0.25 °C per decade**. On top of that we add realistic weather noise, including the fact that a warm year tends to be followed by another warm year. One year, 1983, is missing, as happens in real records when an instrument fails during the winter night.

Because we know the truth, we can check whether each method finds it, before we trust the methods on data where the truth is unknown.

Save this as `make_data.py` and run it once:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(1957)
years = np.arange(1957, 2027)
trend = 0.025 * (years - years[0])           # true warming: 0.25 °C per decade
noise = np.zeros(len(years))
for i in range(1, len(years)):
    noise[i] = 0.5 * noise[i - 1] + rng.normal(0, 0.8)   # weather that "remembers"
temp = -9.0 + trend + noise
df = pd.DataFrame({"year": years, "temp_c": temp.round(2)})
df.loc[df.year == 1983, "temp_c"] = np.nan    # one year lost to a broken sensor
df.to_csv("polar_point_annual.csv", index=False)
```

The line with `0.5 * noise[i - 1]` is the "memory": each year keeps half of the previous year's departure from normal. Remember this line. It is the reason Step 4 exists.

### Using a Real Station Instead

When you are ready for real data, you need a CSV with two columns, `year` and `temp_c`, one row per year. Two good free sources:

- **NASA GISTEMP station data** (https://data.giss.nasa.gov/gistemp/station_data_v4_globe/): find a station on the map or by name and open its table. It includes an annual mean column called `metANN`, which runs from December to November.
- **READER** from the British Antarctic Survey (https://legacy.bas.ac.uk/met/READER/): monthly and annual surface temperatures for Antarctic stations, including long records from the Antarctic Peninsula.

Real files mark missing values in their own way (often `999.9`). Replace those with empty values, and read how the source defines the annual mean.

## Step 1: Load the Record and Look Before You Calculate

Start every analysis by checking what you actually have.

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from scipy import stats
import pymannkendall as mk

df = pd.read_csv("polar_point_annual.csv")
print(df.shape)
print(df["temp_c"].isna().sum(), "missing year(s):",
      df.loc[df["temp_c"].isna(), "year"].tolist())
print(df["year"].diff().dropna().unique())   # should be [1.]
```

Output:

```text
(70, 2)
1 missing year(s): [1983]
[1.]
```

Seventy rows, one missing value, and the years step by exactly one. Three checks, three seconds. Do them every time.

Now plot the raw values. A plot shows a broken sensor, a station move or a unit mix-up faster than any test:

```python
ax = df.plot(x="year", y="temp_c", marker="o", legend=False)
ax.set_ylabel("Annual mean temperature (°C)")
ax.figure.savefig("raw.png", dpi=150)
```

Does anything jump suddenly and stay there? A step from a moved thermometer can look like a trend. If you see one, read the station's history notes first.

## Step 2: Turn Temperatures into Anomalies

An **anomaly** is the difference between a year's temperature and the average over a fixed reference period, the **baseline**. Above zero is warmer than the baseline, below zero is colder, and stations with different climates become comparable.

Which baseline? The World Meteorological Organization keeps **1961 to 1990** as its reference period for long-term climate change assessment, while its current climate "normals" use 1991 to 2020. For a trend over many decades, 1961 to 1990 is the usual choice. The baseline does not change the slope at all. It only moves the whole series up or down. It does change how a single year is described ("1.9 °C above normal" depends on which normal), so always say which baseline you used.

```python
baseline = df[(df["year"] >= 1961) & (df["year"] <= 1990)]
print("Baseline years with data:", baseline["temp_c"].notna().sum())
base_mean = baseline["temp_c"].mean()
print(f"Baseline mean: {base_mean:.2f} °C")

df["anom"] = df["temp_c"] - base_mean
print(df[["year", "temp_c", "anom"]].tail(5).round(2).to_string(index=False))
```

Output:

```text
Baseline years with data: 29
Baseline mean: -8.87 °C
 year  temp_c  anom
 2022   -7.12  1.75
 2023   -8.18  0.69
 2024   -8.62  0.25
 2025   -7.84  1.03
 2026   -7.02  1.85
```

Twenty-nine of 30 baseline years have data, because 1983 is missing. That is acceptable; if half were missing, the baseline itself would be shaky.

The last five years are all above the baseline, but 2024 only by 0.25 °C and 2026 by 1.85 °C. That swing of a degree and a half is the noise we must measure through.

## Step 3: Fit a Linear Trend with a Confidence Interval

Now the central step. We fit a straight line, anomaly = intercept + slope × time, by ordinary least squares (OLS). To get the slope directly in °C per decade, we measure time in decades.

```python
data = df.dropna(subset=["anom"]).copy()
data["decades"] = (data["year"] - 1957) / 10

X = sm.add_constant(data["decades"])
fit = sm.OLS(data["anom"], X).fit()

slope = fit.params["decades"]
lo, hi = fit.conf_int(alpha=0.05).loc["decades"]
print(f"Trend: {slope:.2f} °C per decade (95% CI {lo:.2f} to {hi:.2f})")
print(f"p-value: {fit.pvalues['decades']:.6f}   R-squared: {fit.rsquared:.2f}")
print(f"Change over the record: {slope * (2026 - 1957) / 10:.1f} °C")
```

Output:

```text
Trend: 0.23 °C per decade (95% CI 0.13 to 0.34)
p-value: 0.000021   R-squared: 0.24
Change over the record: 1.6 °C
```

Let us read each number slowly.

| Result | Value | What it means |
|---|---|---|
| Slope | 0.23 °C per decade | The best straight line rises this much every ten years |
| 95% confidence interval | 0.13 to 0.34 | The range of slopes consistent with the data, if the model's assumptions hold |
| p-value | 0.00002 | If there were no trend at all, a slope this steep would almost never appear by chance |
| R-squared | 0.24 | The line explains about a quarter of the year-to-year variation; the rest is weather |
| Change over the record | 1.6 °C | Slope × 6.9 decades |

The slope of 0.23 is close to the true 0.25 we built in, and the interval contains the truth. Good.

Beginners often think a low R-squared means the trend is weak or fake. It does not. It means single years scatter a lot around the line, which is normal for one station.

But look at the words "if the model's assumptions hold". One assumption is that each year's departure from the line is independent of the year before. We built Polar Point to break that on purpose. Real stations break it too.

## Step 4: Check the Residuals for Autocorrelation

The **residuals** are what is left after you subtract the fitted line: the weather part. If a warm residual tends to be followed by another warm one, the residuals are **autocorrelated**. In Antarctica there are physical reasons: late sea ice, ocean water that stays warm, circulation patterns that persist.

Why does it matter? OLS counts every year as fresh, independent evidence. When neighbouring years are alike, part of each year repeats the last. You have less information than the row count suggests, and the interval from Step 3 is too narrow.

Measure it with the lag-1 autocorrelation of the residuals and the Durbin-Watson statistic:

```python
resid = fit.resid.values
r1 = np.corrcoef(resid[:-1], resid[1:])[0, 1]
n = len(resid)
n_eff = n * (1 - r1) / (1 + r1)

print(f"Lag-1 autocorrelation of residuals: {r1:.2f}")
print(f"Durbin-Watson: {durbin_watson(resid):.2f}")
print(f"Years: {n}, effective sample size: {n_eff:.0f}")
```

Output:

```text
Lag-1 autocorrelation of residuals: 0.43
Durbin-Watson: 1.13
Years: 69, effective sample size: 27
```

How to read these:

- **Lag-1 autocorrelation (r1)** near 0 means independent years. Here it is 0.43: clear memory from one year to the next.
- **Durbin-Watson** near 2 means no autocorrelation; values well below 2 mean positive autocorrelation. Here it is 1.13.
- **Effective sample size**, n_eff = n × (1 − r1) / (1 + r1), is a widely used approximation from climate research (Santer and colleagues, 2000). It says our 69 years carry about as much independent information as **27** truly independent years.

Sixty-nine rows, but only about 27 years' worth of evidence. Let that sink in, because it is the most important number in this guide.

### Widen the Interval Honestly

Now recompute the interval with the effective sample size. The standard error grows, and we use a t-distribution with n_eff − 2 degrees of freedom:

```python
se = fit.bse["decades"]
se_adj = se * np.sqrt((n - 2) / (n_eff - 2))
t_crit = stats.t.ppf(0.975, n_eff - 2)
lo_adj, hi_adj = slope - t_crit * se_adj, slope + t_crit * se_adj
p_adj = 2 * stats.t.sf(abs(slope / se_adj), n_eff - 2)
print(f"Adjusted 95% CI: {lo_adj:.2f} to {hi_adj:.2f}  (p = {p_adj:.3f})")
```

Output:

```text
Adjusted 95% CI: 0.06 to 0.41  (p = 0.009)
```

Compare the two answers side by side:

| Method | Slope (°C/decade) | 95% interval | p-value |
|---|---|---|---|
| Plain OLS | 0.23 | 0.13 to 0.34 | 0.00002 |
| OLS, adjusted for autocorrelation | 0.23 | 0.06 to 0.41 | 0.009 |

The slope is the same. The interval is about two thirds wider, and the p-value is hundreds of times larger. The warming is still clearly there, because the whole interval is above zero, but the honest statement is "somewhere between 0.06 and 0.41 °C per decade", not "between 0.13 and 0.34".

You may read about **HAC** (Newey-West) standard errors, which statsmodels offers with `fit(cov_type="HAC", cov_kwds={"maxlags": 3})`. On this record they give 0.13 to 0.33, almost as narrow as plain OLS. In short series HAC errors tend to be too small, so for a record of a few decades the effective-sample-size adjustment is the more cautious choice.

## Step 5: A Second Opinion with Mann-Kendall and Sen's Slope

OLS is sensitive to outliers: one freak year at the end can tilt the line. So use a second method built on a different idea. If they agree, confidence grows; if not, you have learned something.

The **Mann-Kendall test** ignores the size of the values and looks only at their order. For every pair of years, it asks: is the later year warmer or colder than the earlier one? If "warmer" wins far more often than chance would allow, there is a rising trend. It does not assume a straight line or a normal distribution.

**Sen's slope** (also called the Theil-Sen estimator) computes the slope between every pair of years and takes the median. One extreme year affects only a few of those pairwise slopes, so the median barely moves.

```python
series = df["anom"].values        # all 70 years, with 1983 left as NaN

mk_plain = mk.original_test(series)
mk_hr = mk.hamed_rao_modification_test(series)

print(f"Mann-Kendall:   tau={mk_plain.Tau:.2f}  z={mk_plain.z:.2f}  p={mk_plain.p:.5f}")
print(f"Hamed-Rao:      z={mk_hr.z:.2f}  p={mk_hr.p:.5f}")
print(f"Sen's slope:    {mk_plain.slope * 10:.2f} °C per decade")

ts = stats.theilslopes(data["anom"], data["year"])
print(f"Theil-Sen 95% range: {ts.low_slope * 10:.2f} to {ts.high_slope * 10:.2f} °C per decade")
```

Output:

```text
Mann-Kendall:   tau=0.35  z=4.21  p=0.00003
Hamed-Rao:      z=3.86  p=0.00012
Sen's slope:    0.23 °C per decade
Theil-Sen 95% range: 0.12 to 0.32 °C per decade
```

Three things to understand here:

1. **pymannkendall's slope is per step, not per year.** It treats each value as one time step. That is why we passed the full series with 1983 left as `NaN`: the positions still line up with calendar years. Drop the row instead, and every year after 1983 shifts by one step. We multiply by 10 to get °C per decade. The scipy result, which uses the actual years, agrees.
2. **The plain Mann-Kendall test also assumes independent years.** Autocorrelation inflates it, exactly like OLS. The **Hamed-Rao modification** corrects the variance for autocorrelation, so its z is lower (3.86 instead of 4.21). Use a modified test whenever Step 4 shows autocorrelation.
3. **The Theil-Sen range from scipy does not correct for autocorrelation either.** Treat it as a lower bound on your uncertainty, just like the plain OLS interval.

Put everything together:

| Method | Trend (°C/decade) | Evidence of trend |
|---|---|---|
| OLS, autocorrelation-adjusted | 0.23 (0.06 to 0.41) | p = 0.009 |
| Mann-Kendall, Hamed-Rao | Sen's slope 0.23 | p = 0.0001 |
| True value we built in | 0.25 | |

Two methods, two different ideas, one answer. That is what a robust result looks like.

## Step 6: See How the Start and End Years Change the Answer

Here is the trap that catches journalists, students and sometimes scientists: choose your start year, and a record can say almost anything. Watch it happen on Polar Point, where the true trend is a steady 0.25 °C per decade.

We wrap Steps 3 and 4 into one function and run it with different start years, always ending in 2026:

```python
def honest_trend(d):
    x = sm.add_constant((d["year"] - d["year"].min()) / 10)
    f = sm.OLS(d["anom"], x).fit()
    res = f.resid.values
    r = np.corrcoef(res[:-1], res[1:])[0, 1]
    m = len(res)
    m_eff = max(m * (1 - r) / (1 + r), 3)
    s = f.bse.iloc[1] * np.sqrt((m - 2) / (m_eff - 2))
    half = stats.t.ppf(0.975, m_eff - 2) * s
    b = f.params.iloc[1]
    return pd.Series({"years": m, "slope": b, "low": b - half, "high": b + half})

rows = {start: honest_trend(data[data["year"] >= start])
        for start in [1957, 1967, 1977, 1987, 1997, 2002, 2007]}
print(pd.DataFrame(rows).T.round(2))
```

Output, as a table:

| Start year | Years | Slope (°C/decade) | 95% interval |
|---|---|---|---|
| 1957 | 69 | 0.23 | 0.06 to 0.41 |
| 1967 | 59 | 0.28 | 0.05 to 0.52 |
| 1977 | 49 | 0.30 | −0.05 to 0.65 |
| 1987 | 40 | 0.13 | −0.31 to 0.57 |
| 1997 | 30 | −0.07 | −0.70 to 0.56 |
| 2002 | 25 | −0.30 | −1.02 to 0.42 |
| 2007 | 20 | −0.09 | −1.02 to 0.84 |

Read that table twice. Start in 2002, and Polar Point appears to be **cooling** at 0.30 °C per decade. That number would be completely wrong: we know the station warms steadily. A few warm years around 2000 and some cool ones later are enough to tilt a short line downwards.

But look at the interval: −1.02 to 0.42. It is enormous. It includes strong cooling, no change and the true warming. The honest reading is not "cooling" but "**25 years is too short to tell**". The interval protects you, but only if you report it.

The end year matters too. Starting in 1957 and stopping earlier:

| End year | Years | Slope (°C/decade) | 95% interval |
|---|---|---|---|
| 1986 | 29 | −0.04 | −0.60 to 0.52 |
| 1996 | 39 | 0.14 | −0.26 to 0.53 |
| 2006 | 49 | 0.32 | 0.02 to 0.61 |
| 2016 | 59 | 0.27 | 0.04 to 0.50 |
| 2026 | 69 | 0.23 | 0.06 to 0.41 |

With 30 years of this record you could not have said anything. It took about 50 years of data before the interval left zero behind. For a noisy single station, real climate trends take decades to show through the weather.

This is not only a teaching example. Real records do the same thing: studies of the Antarctic Peninsula found that its strong late twentieth-century warming paused in the early twenty-first century, within what natural variability can produce over a decade or two. Short windows on a noisy station tell you about weather patterns as much as about climate.

### Rules for Choosing Years

- Use the **whole record** for your main result, unless you have a documented reason (a station move, a change of instrument).
- Decide the period **before** you look at the slopes. Picking the window that gives the most exciting number is a form of cherry-picking, even if you do it innocently.
- Always show a sensitivity table like the one above, so readers can see how stable your answer is.
- Be wary of any single-station trend from fewer than about 30 years.

## Step 7: Write One Honest Sentence

All this work ends in words. A good sentence about a trend contains five things: the **size** (slope per decade), the **uncertainty** (interval), the **period**, the **method** (in brief) and the **limits**. Here is ours:

> "At Polar Point, annual mean temperature rose by about 0.23 °C per decade from 1957 to 2026 (95% interval 0.06 to 0.41 °C, allowing for year-to-year persistence), roughly 1.6 °C over the record; a Mann-Kendall test with Sen's slope gives the same rate. Windows shorter than about 50 years are too short to tell a trend from natural variability at this station."

Compare it with sentences you should not write:

| Avoid | Why |
|---|---|
| "Polar Point has warmed by 1.6 °C." | No uncertainty, no period |
| "Warming is statistically proven." | Statistics measures evidence; it does not prove |
| "Since 2002 the station has been cooling." | A 25-year window with an interval that includes warming |
| "The trend is highly significant (p < 0.0001)." | That p-value ignores autocorrelation |
| "Temperatures will rise 2 °C by 2100." | A fitted line describes the past; it is not a forecast |

The honest sentence is less dramatic, and much harder to argue with. That is the point.

## Common Mistakes

- **Reporting a slope without an interval.** Every trend needs its uncertainty. This is the first rule, and the one most often broken.
- **Ignoring autocorrelation.** On Polar Point it turned 69 years into about 27 years of evidence. Always check the residuals with lag-1 autocorrelation or Durbin-Watson.
- **Confusing low R-squared with no trend.** A single station is noisy. A real trend can explain only a quarter of the variation.
- **Dropping missing years before Mann-Kendall.** pymannkendall counts steps, not years. Keep one row per year with `NaN` for the gaps.
- **Using the plain Mann-Kendall test on autocorrelated data.** Use the Hamed-Rao modification (or another modified version) when years are correlated.
- **Cherry-picking the window.** Start and end years can flip the sign. Fix the period first and show the sensitivity table.
- **Ignoring station history.** A thermometer moved from a hut roof to an open field can create a step that looks like a trend. Read the metadata.
- **Mixing monthly and annual data.** Monthly values have a seasonal cycle and much stronger autocorrelation. Either use annual means, or remove the seasonal cycle first and use methods built for monthly data.

## Action Checklist

1. Get a CSV with `year` and `temp_c`, one row per year, missing values left empty.
2. Check the row count, the missing years and that the years step by one.
3. Plot the raw record and look for jumps that could be station changes.
4. Compute anomalies against 1961 to 1990 (or say which baseline you chose).
5. Fit OLS with time in decades; note the slope, interval and R-squared.
6. Compute the lag-1 autocorrelation of the residuals and the effective sample size.
7. Widen the interval using the effective sample size.
8. Run the Hamed-Rao Mann-Kendall test and Sen's slope on the full series with `NaN` gaps.
9. Compare the methods in one table. Do they agree?
10. Build the start-year and end-year sensitivity tables.
11. Write one sentence with size, uncertainty, period, method and limits.
12. Ask a colleague to find anything in the sentence that overclaims.

## Wrapping Up and What to Do Next

You can now take any yearly temperature record and answer "Is it really warming here?" with a number, an interval and a sentence that will survive questions. Practise the method on Polar Point until the steps feel routine, then repeat it on a real station near you or on an Antarctic record from READER. Try changing the memory in `make_data.py` from 0.5 to 0.8 and watch the effective sample size fall and the intervals widen. When you are comfortable, move on to monthly data with the seasonal version of Mann-Kendall (`mk.seasonal_test`), and to comparing several stations at once.

Measure carefully, report the uncertainty, and let the data speak no louder than it can.
