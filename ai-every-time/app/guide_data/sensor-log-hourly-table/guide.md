## Introduction: The Fault Model Was Fine, the Hourly Table Was Not

A fault model for a turbine is only as good as the table it learns from. Picture a bearing model that raises an alarm in the early hours of the last Sunday in October. The model is fine. The problem is one hour that appears twice in a vibration log, because the logger follows European daylight saving time and nobody told pandas. Two sets of readings land in the same hour, the hourly maximum jumps, and the model does exactly what it was trained to do.

Most of the work in predictive maintenance is not the model. It is the unglamorous step before it: turning raw sensor logs into one clean, regular, trustworthy table. Real logs arrive with timestamps in different time zones, files sent twice, rows out of order, sensors that freeze on one value, error codes like -999 written as if they were readings, and gaps when a logger goes offline.

This guide walks through that step with **pandas**, using turbine sensors at a hydropower plant as the example. You will build a small practice log with every one of those problems, then clean it step by step into an hourly table with the right aggregate for each signal, short gaps filled, long gaps flagged, saved to Parquet and checked automatically every day. Every number quoted below comes from running the code.

## Who This Guide Is for and Prerequisites

This guide is for data engineers, data scientists and plant engineers who already use pandas for filtering and group-by work and now need to prepare sensor data for dashboards or machine learning. If you have read time series into a DataFrame before but never had to defend the result in an incident review, this is for you.

You need:

* Python 3.11 or newer.
* **pandas 3.0** or newer, and **pyarrow** for Parquet (`pip install "pandas>=3.0" pyarrow`). On pandas 2.2 most of it works, but time-zone errors are pytz exceptions rather than `ValueError`.
* About ninety minutes.

Two pandas 3.0 changes matter here. Time zones now use Python's standard `zoneinfo` module instead of pytz, and timestamps parsed from strings get microsecond resolution (`datetime64[us]`) by default instead of nanoseconds. The [pandas 3.0 release notes](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html) list the rest.

## Core Concepts: What a Clean Hourly Table Promises

Before writing code, agree on what "clean" means. Our hourly table makes five promises:

1. **One row per hour, in UTC.** No missing hours, no repeated hours, sorted. Local time is for reports, not storage.
2. **Each value is the right summary of its hour.** Not every signal should be averaged.
3. **Bad readings never become numbers.** Error codes, impossible values and frozen sensors become missing values with a reason.
4. **Gaps are visible.** Short gaps may be filled, but every filled hour is marked, and long gaps stay empty.
5. **It is checked every day,** by code, before anyone uses it.

The second promise is where most tables go wrong. Each signal needs its own aggregate:

| Signal | Tag | What a reading means | Hourly aggregate |
|---|---|---|---|
| Active power | `U2_POWER_MW` | Power at that moment | mean |
| Guide bearing temperature | `U2_BRG_TEMP_C` | Temperature at that moment | mean |
| Vibration | `U2_VIB_MM_S` | Vibration velocity in the last 10 minutes | max |
| Energy counter | `U2_ENERGY_MWH` | Running total since commissioning | last |
| Rain gauge at the dam | `DAM_RAIN_MM` | Rain since the previous reading | sum |

Averaging a running counter or a rain gauge gives numbers that look plausible and mean nothing. Averaging vibration hides the short peaks that matter for a bearing.

## Step 1: Create a Practice Log With Real Problems

What to do: Generate three days of readings for Unit 2 from two sources. The plant's SCADA historian writes four signals every four to six minutes with UTC timestamps. A vibration monitor, configured by its supplier in Europe, writes every ten minutes in Berlin wall-clock time, with no offset in the timestamp. The three days include Sunday 25 October 2026, when clocks in Europe went back an hour.

How to do it:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
start = pd.Timestamp("2026-10-23 19:00", tz="UTC")   # midnight on 24 Oct in Dushanbe
gaps = rng.integers(240, 361, size=900)               # 4 to 6 minutes apart
ts = start + pd.to_timedelta(np.cumsum(gaps), unit="s")
keep = ts < start + pd.Timedelta(days=3)
ts, gaps = ts[keep], gaps[keep]
hours = (ts - start) / pd.Timedelta(hours=1)
power = 38 + 8 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 0.6, len(ts))
signals = {
    "U2_POWER_MW": power,
    "U2_BRG_TEMP_C": 55 + 0.15 * power + rng.normal(0, 0.3, len(ts)),
    "U2_ENERGY_MWH": 81250 + np.cumsum(power * gaps / 3600),
    "DAM_RAIN_MM": np.where(rng.random(len(ts)) < 0.05, 0.2, 0.0),
}
scada = pd.concat([pd.DataFrame({"ts": ts, "tag": t, "value": v}) for t, v in signals.items()])

# Break it the way real logs break
temp = scada["tag"] == "U2_BRG_TEMP_C"
scada.loc[temp & scada["ts"].between("2026-10-25 08:00", "2026-10-25 10:59:59"), "value"] = 61.3
scada.loc[temp & scada["ts"].between("2026-10-24 14:00", "2026-10-24 14:59:59"), "value"] = -999.0
power_gap = (scada["tag"] == "U2_POWER_MW") & scada["ts"].between("2026-10-24 08:58", "2026-10-24 10:02")
scada = scada[~power_gap & ~scada["ts"].between("2026-10-26 02:00", "2026-10-26 07:00")]
fix = scada[(scada["tag"] == "U2_POWER_MW") & (scada["ts"] > "2026-10-25 12:00")].head(1)
fix = fix.assign(value=fix["value"] + 0.8)
resent = scada[scada["ts"].between("2026-10-24 20:00", "2026-10-24 22:00")]
scada = pd.concat([scada, resent, fix]).sample(frac=1, random_state=1)
scada["ts"] = scada["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
scada.iloc[[5, 50], 0] = ["2026-10-24T25:10:00Z", ""]
scada.to_csv("scada_utc.csv", index=False)

vts = pd.date_range(start, periods=432, freq="10min")
vib = 3.2 + 0.25 * np.sin(2 * np.pi * np.arange(432) / 144) + rng.normal(0, 0.15, 432)
vib[200] = 250.0
pd.DataFrame({"time_local": vts.tz_convert("Europe/Berlin").strftime("%d.%m.%Y %H:%M"),
              "vib_mm_s": vib.round(2)}).to_csv("vibration_local.csv", index=False)
```

What good output looks like: two CSV files. The SCADA file has a stuck temperature (61.3 for three hours), an error code (-999 for an hour), an hour of missing power, a five-hour outage, a file sent twice, a corrected reading with the same timestamp, shuffled rows and two broken timestamps. The vibration file has a spike of 250 mm/s and a repeated hour.

Refinement tip: keep a generator like this next to your pipeline. It is the cheapest test data you will ever have, because you know exactly what is wrong with it.

Time estimate: 10 minutes.

## Step 2: Parse Timestamps Strictly

What to do: Convert the text timestamps to real datetimes with an explicit format, and count the ones that fail instead of letting them disappear.

How to do it:

```python
raw = pd.read_csv("scada_utc.csv")
raw["ts"] = pd.to_datetime(raw["ts"], format="%Y-%m-%dT%H:%M:%SZ", utc=True, errors="coerce")
bad = raw["ts"].isna()
print(f"Unparseable timestamps: {bad.sum()} of {len(raw)}")
scada = raw.loc[~bad].copy()
print(scada.dtypes)
```

What good output looks like:

```text
Unparseable timestamps: 2 of 3268
ts       datetime64[us, UTC]
tag                      str
value                float64
```

Refinement tips:

* Always pass `format=`. Without it pandas guesses, and a day-first date such as 03.04.2026 can be read as 4 March in one file and 3 April in another.
* `errors="coerce"` turns bad strings into `NaT`, so you can count them. In production, write the bad rows to a quarantine file and alert if the count is above a small number.
* `utc=True` makes the column time-zone aware. A naive timestamp is a timestamp with an unknown time zone, which is a bug waiting for a date.

Time estimate: 5 minutes.

## Step 3: Localise and Convert Time Zones

What to do: Give every timestamp its real time zone, then convert everything to UTC. This is the step that breaks on daylight saving days.

Two words matter. **Localise** (`tz_localize`) says "these wall-clock times were recorded in this zone". **Convert** (`tz_convert`) changes an aware timestamp to another zone without changing the moment it refers to. The SCADA file is already UTC. The vibration file is Berlin wall-clock time, so it must be localised first.

Tajikistan keeps UTC+5 all year, so Dushanbe time is easy. Berlin is not. On Sunday 25 October 2026 at 03:00 local time, clocks went back to 02:00, so every time from 02:00 to 02:59 happened twice. On Sunday 29 March 2026, clocks jumped from 02:00 to 03:00, so 02:00 to 02:59 never existed.

How to do it: try the naive way first, so you recognise the error.

```python
vib = pd.read_csv("vibration_local.csv")
local = pd.to_datetime(vib["time_local"], format="%d.%m.%Y %H:%M")
try:
    local.dt.tz_localize("Europe/Berlin")
except ValueError as err:
    print(err)
```

```text
Cannot infer dst time from 2026-10-25 02:00:00, try using the 'ambiguous' argument
```

Because the readings are in recording order and the repeated hour appears in full, pandas can work out which 02:00 is which:

```python
vib["ts"] = (local.dt.tz_localize("Europe/Berlin", ambiguous="infer", nonexistent="raise")
                  .dt.tz_convert("UTC"))
assert vib["ts"].is_monotonic_increasing
assert (vib["ts"].diff().dropna() == pd.Timedelta("10min")).all()

vib_long = (vib.assign(tag="U2_VIB_MM_S")
               .rename(columns={"vib_mm_s": "value"})[["ts", "tag", "value"]])
df = pd.concat([scada, vib_long], ignore_index=True)
```

What good output looks like: the two runs of 02:00 to 02:50 local become 00:00 to 00:50 UTC and 01:00 to 01:50 UTC, and the two asserts pass, proving the result is a clean 10-minute sequence.

| Local time in the file | Offset | UTC |
|---|---|---|
| 25.10.2026 02:50 (first) | +02:00 | 00:50 |
| 25.10.2026 02:00 (second) | +01:00 | 01:00 |
| 25.10.2026 02:50 (second) | +01:00 | 01:50 |
| 25.10.2026 03:00 | +01:00 | 02:00 |

Refinement tips:

* `ambiguous="infer"` only works if the file is in recording order and contains the repeated hour. If rows are shuffled, sort by a sequence number first, or use `ambiguous="NaT"` and drop that hour.
* For the spring gap, `nonexistent="raise"` is the safe default: a reading at 02:10 on 29 March means the logger clock is wrong. `"shift_forward"` and `"NaT"` exist, but use them knowingly.
* The best fix is upstream: ask the supplier to log in UTC or with an offset, such as `2026-10-25T02:10:00+01:00`.

Time estimate: 15 minutes.

## Step 4: Remove Duplicates and Fix the Order

What to do: Drop rows that are exact copies, then decide what to do with readings that share a tag and timestamp but have different values. Then sort.

How to do it:

```python
before = len(df)
df = df.drop_duplicates()
print(f"Exact duplicates removed: {before - len(df)}")

clash = df[df.duplicated(subset=["tag", "ts"], keep=False)]
print(clash)

df = (df.sort_values(["tag", "ts"])
        .groupby(["tag", "ts"], as_index=False)["value"].last())
```

What good output looks like:

```text
Exact duplicates removed: 92
                           ts          tag      value
717  2026-10-25 12:01:57+00:00  U2_POWER_MW  30.671704
3035 2026-10-25 12:01:57+00:00  U2_POWER_MW  29.871704
```

The resent file produced 92 exact copies. The clash is a reading the historian corrected later, from 29.87 to 30.67. Now look at what `last` kept: 29.87, the old value. `last` means the last row in file order, and these rows arrived shuffled, so the correction happened to come first. File order is not a version number. If your source has a write time or a quality code, sort by it before the `groupby` and keep the newest write or the best quality. If it has neither, any rule is a guess, so log every clash for someone to review.

Refinement tips:

* Always count what you drop and log it. A sudden jump from 0 to 5,000 duplicates a day means an upstream job is re-sending files.
* Never call `drop_duplicates(subset=["ts"])` on long-format data: that keeps one tag per timestamp and silently deletes the others.

Time estimate: 10 minutes.

## Step 5: Flag Stuck and Out-of-Range Values

What to do: Mark readings that cannot be true. Out-of-range values break physical or sensor limits. Stuck values repeat exactly for longer than a live analog sensor ever would.

How to do it:

```python
LIMITS = {"U2_POWER_MW": (-2, 60), "U2_BRG_TEMP_C": (0, 95), "U2_VIB_MM_S": (0, 20),
          "U2_ENERGY_MWH": (0, 10_000_000), "DAM_RAIN_MM": (0, 50)}
lo = df["tag"].map(lambda t: LIMITS[t][0])
hi = df["tag"].map(lambda t: LIMITS[t][1])
out_of_range = (df["value"] < lo) | (df["value"] > hi)

ANALOG = ["U2_POWER_MW", "U2_BRG_TEMP_C", "U2_VIB_MM_S"]
new_run = (df["value"] != df["value"].shift()) | (df["tag"] != df["tag"].shift())
run = new_run.cumsum()
span = df.groupby(run)["ts"].transform("max") - df.groupby(run)["ts"].transform("min")
stuck = df["tag"].isin(ANALOG) & (span >= pd.Timedelta("60min"))

df["flag"] = np.select([out_of_range, stuck], ["out_of_range", "stuck"], default="ok")
print(df.groupby(["tag", "flag"]).size().unstack(fill_value=0))
df.loc[df["flag"] != "ok", "value"] = np.nan
```

What good output looks like:

```text
flag            ok  out_of_range  stuck
tag
DAM_RAIN_MM    797             0      0
U2_BRG_TEMP_C  748            11     37
U2_ENERGY_MWH  797             0      0
U2_POWER_MW    783             0      0
U2_VIB_MM_S    431             1      0
```

The 11 temperature readings of -999 and the 250 mm/s vibration spike are out of range. The 37 readings of exactly 61.3 over three hours are stuck.

Refinement tips:

* Only test analog signals for stuck values. A rain gauge reads 0.0 for days in dry weather, and a breaker status sits at 1 for months.
* Set the stuck window per signal from real data: how long has this sensor ever stayed exactly flat while the unit was running?
* Get limits from the instrument data sheets and the protection settings, not from the data. Limits taken from the data learn the faults.
* Keep the `flag` column. Setting values to missing is right for the table, but the reasons are what maintenance needs.

Time estimate: 15 minutes.

## Step 6: Resample to Hourly With the Right Aggregate per Signal

What to do: Turn the long table into one column per tag, resample to hourly bins, apply each signal's own aggregate, and blank out hours with too few readings to trust.

How to do it:

```python
RULES = {"U2_POWER_MW": "mean", "U2_BRG_TEMP_C": "mean", "U2_VIB_MM_S": "max",
         "U2_ENERGY_MWH": "last", "DAM_RAIN_MM": "sum"}
MIN_READINGS = {"U2_POWER_MW": 6, "U2_BRG_TEMP_C": 6, "U2_VIB_MM_S": 3,
                "U2_ENERGY_MWH": 1, "DAM_RAIN_MM": 6}

wide = df.pivot(index="ts", columns="tag", values="value")
hourly = wide.resample("h").agg(RULES)
counts = wide.resample("h").count()
hourly = hourly.where(counts.ge(pd.Series(MIN_READINGS)))
```

What good output looks like: 72 rows, one per hour, labelled by the start of the hour (the 09:00 row covers 09:00:00 to 09:59:59). Around the five-hour outage it looks like this:

| Hour (UTC) | Power MW | Bearing °C | Vibration max | Energy counter | Rain mm |
|---|---|---|---|---|---|
| 26 Oct 01:00 | 45.95 | 61.85 | 3.60 | 83375.25 | 0.0 |
| 26 Oct 02:00 | NaN | NaN | 3.46 | NaN | NaN |
| ... | ... | ... | ... | ... | ... |
| 26 Oct 07:00 | 36.80 | 60.51 | 3.36 | 83625.46 | 0.0 |

The vibration monitor kept logging during the SCADA outage, so its column has no gap.

Refinement tips:

* Without the `where` step, the rain column would show 0.0 for the outage hours, because the sum of nothing is zero. That says "it did not rain" when the truth is "we do not know". The minimum-readings rule fixes this for every signal at once.
* Keep the counts. Save them in the table as `<tag>_n` so anyone can see how many readings stand behind each hourly value.
* Resample in UTC. If you need local days for reports, convert after resampling (see Step 8). This matters most in zones with daylight saving, where one local day a year has 23 hours and one has 25.

Time estimate: 15 minutes.

## Step 7: Fill Short Gaps and Flag Long Ones

What to do: Interpolate gaps of up to two hours in signals that change smoothly, mark every filled value, and leave longer gaps empty.

The obvious tool, `interpolate(limit=2)`, has a trap: on a five-hour gap it fills the first two hours and leaves three, which looks like data where there was none. Measure each gap's length first, then fill only the short ones:

```python
def fill_short_gaps(s, max_hours=2):
    missing = s.isna()
    gap_len = missing.groupby((~missing).cumsum()).transform("sum")
    short = missing & (gap_len <= max_hours)
    filled = s.interpolate(method="time", limit_area="inside")
    return s.where(~short, filled), short

for col in ["U2_POWER_MW", "U2_BRG_TEMP_C", "U2_VIB_MM_S", "U2_ENERGY_MWH"]:
    hourly[col], hourly[col + "_filled"] = fill_short_gaps(hourly[col])

hourly["U2_ENERGY_MWH_H"] = hourly["U2_ENERGY_MWH"].diff()
for col in RULES:
    hourly[col + "_n"] = counts[col]
```

What good output looks like:

| Hour (UTC) | Power MW | Filled | Readings |
|---|---|---|---|
| 24 Oct 08:00 | 34.60 | False | 12 |
| 24 Oct 09:00 | 33.24 | True | 0 |
| 24 Oct 10:00 | 31.89 | False | 11 |

The one-hour power gap and the -999 temperature hour are filled and marked. The three stuck temperature hours and the five-hour outage stay empty.

Refinement tips:

* Do not interpolate rain or other sums: you cannot invent rain. Leave them missing.
* `limit_area="inside"` stops interpolation from extending the first or last value past the ends of the data.
* `U2_ENERGY_MWH_H` is the energy produced in each hour, from the counter. Over the outage it is missing, but the counter itself still tells you the total: 83625.46 - 83375.25 = 250.21 MWh over those six hours.

Time estimate: 15 minutes.

## Step 8: Write the Table to Parquet

What to do: Save the hourly table in Parquet, one file per plant day, so a daily job can rewrite one day without touching the others.

How to do it:

```python
import pathlib

plant_day = hourly.index.tz_convert("Asia/Dushanbe").date
for day, part in hourly.groupby(plant_day):
    path = pathlib.Path(f"hourly/unit=U2/date={day}/part.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    part.to_parquet(path)

back = pd.read_parquet("hourly/unit=U2/date=2026-10-25/part.parquet")
print(back.index.dtype, back.shape)
```

What good output looks like: `datetime64[us, UTC] (24, 15)`. Parquet keeps the time zone, the float, integer and boolean types and the column names, which a CSV would lose.

For daily reports, convert after resampling, and take daily energy from the counter, not from the sum of hourly values:

```python
local = hourly.tz_convert("Asia/Dushanbe")
counter = local["U2_ENERGY_MWH"]
print(counter.resample("D").last().diff())           # 910.3 and 910.8 MWh
print(local["U2_ENERGY_MWH_H"].resample("D").sum())  # 26 Oct: only 660.6 MWh
```

On 26 October the sum of hourly values says 660.6 MWh because the outage hours are missing. The counter says 910.8 MWh, which is what the unit actually produced.

Refinement tip: writing a whole day file at once makes the job safe to re-run. Running it twice gives the same result, which is exactly what you want when a backfill goes wrong.

Time estimate: 10 minutes.

## Step 9: Add Checks That Run Every Day

What to do: Write a function that checks one day's table against the five promises, and make the scheduled job fail loudly when it finds a problem.

How to do it:

```python
def check_day(h, min_coverage=0.9):
    problems = []
    if len(h) != 24:
        problems.append(f"expected 24 hourly rows, found {len(h)}")
    if not (h.index.is_unique and h.index.is_monotonic_increasing):
        problems.append("index has duplicates or is out of order")
    if str(h.index.tz) != "UTC":
        problems.append(f"index time zone is {h.index.tz}, expected UTC")
    for col, (lo, hi) in LIMITS.items():
        coverage = h[col].notna().mean()
        if coverage < min_coverage:
            problems.append(f"{col}: only {coverage:.0%} of hours have data")
        if ((h[col] < lo) | (h[col] > hi)).any():
            problems.append(f"{col}: value outside {lo}..{hi}")
    if (h["U2_ENERGY_MWH"].diff() < 0).any():
        problems.append("energy counter went backwards")
    return problems

for day in ["2026-10-24", "2026-10-25", "2026-10-26"]:
    h = pd.read_parquet(f"hourly/unit=U2/date={day}/part.parquet")
    print(day, check_day(h) or "OK")
```

What good output looks like:

```text
2026-10-24 OK
2026-10-25 ['U2_BRG_TEMP_C: only 88% of hours have data']
2026-10-26 ['U2_POWER_MW: only 79% of hours have data', 'U2_BRG_TEMP_C: only 79% of hours have data', 'U2_ENERGY_MWH: only 79% of hours have data', 'DAM_RAIN_MM: only 79% of hours have data']
```

That is the stuck bearing sensor on the 25th and the logger outage on the 26th, both caught without anyone opening a chart.

Refinement tips:

* In the scheduled job, end with `sys.exit(1)` when the list is not empty, so cron or Airflow marks the run as failed and someone is notified.
* Add a freshness check for the live day: the newest reading should be less than an hour or two old. A logger that stops sending causes no errors, only silence.
* Send the problem list to a channel people actually read. An alert nobody sees is not monitoring.

Time estimate: 15 minutes.

## Before and After

| Problem in the raw logs | What we did | Result |
|---|---|---|
| Two broken timestamps | Strict format, `errors="coerce"`, counted | 2 rows set aside |
| Berlin local time, repeated hour | `tz_localize(ambiguous="infer")`, convert to UTC | Clean 10-minute sequence |
| File sent twice | `drop_duplicates()` | 92 rows removed |
| Corrected reading, same time | Kept the last row, logged the clash | 1 clash found (needs a write time to resolve properly) |
| -999 error code, 250 mm/s spike | Range limits | 12 readings flagged |
| Temperature stuck at 61.3 | Flat run of 60 minutes or more | 37 readings flagged |
| Irregular 4 to 6 minute readings | Hourly resample, aggregate per signal | 72 regular rows |
| One-hour gaps | Time interpolation, marked | 2 values filled |
| Five-hour outage | Left empty, caught by daily check | Visible, not invented |

## Common Mistakes

* **Storing local time.** Store UTC and convert for display. Local time repeats an hour every autumn in zones with daylight saving.
* **Localising when you should convert.** `tz_localize` on data that is already UTC shifts every reading by the offset.
* **Averaging everything.** Counters need `last`, increments need `sum`, peaks need `max`.
* **Trusting sums of empty hours.** A sum over no readings is 0, not missing. Require a minimum number of readings.
* **Filling long gaps with `limit=`.** It fills the start of a long gap. Measure the gap first.
* **Cleaning silently.** Count every dropped, flagged and filled value, and keep the flags.
* **Checking once.** Data that was clean last month is not clean today. Check every run.

## Action Checklist

* [ ] Every timestamp parsed with an explicit `format=` and bad ones counted.
* [ ] Every source's time zone written down and localised or converted on purpose.
* [ ] Daylight saving days tested: the autumn repeat and the spring gap.
* [ ] Exact duplicates dropped, same-time clashes resolved by a stated rule.
* [ ] Range limits from data sheets, stuck windows per analog signal.
* [ ] One aggregate per signal, written in a dictionary in code.
* [ ] Minimum readings per hour, with counts stored in the table.
* [ ] Short gaps filled and marked, long gaps left empty.
* [ ] Parquet files per day, safe to re-run.
* [ ] Daily checks that fail the job and reach a person.

## Key Takeaways

* Clean hourly tables are built on five promises: regular UTC rows, the right summary, no fake numbers, visible gaps and daily checks.
* Time zones break on two days a year; test those days on purpose with `ambiguous` and `nonexistent`.
* Each signal needs its own aggregate, and the reading count per hour is part of the data.
* Filled values must be marked, and long gaps must stay gaps.
* A check that runs every day is worth more than a perfect clean-up done once.

## Next Step Recommendation

Run this pipeline on one week of your own plant's data and write down every problem the checks find. Then put the job on a schedule with an orchestrator such as Airflow, and point your first fault model at the Parquet files instead of the raw logs. The [pandas time series guide](https://pandas.pydata.org/docs/user_guide/timeseries.html) covers resampling and time zones in more depth. If you can't monitor it, you can't trust it, and that starts with the table.
