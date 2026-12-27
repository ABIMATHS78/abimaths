## Introduction

Picture the conveyor motor at the end of a paint line. It runs two shifts a day, nobody looks at it, and one Thursday morning it seizes. The line stops while everyone hunts for a spare. The strip-down shows a cracked outer race in the drive-end bearing. The crack had been growing for more than two weeks, and an accelerometer on the housing had recorded every hour of it.

A failing bearing changes its vibration long before anyone can hear or see a problem. Turn that vibration into a few honest numbers, teach a model what "healthy" looks like, and it can tell you when the numbers stop looking healthy. That is **anomaly detection**, and **Isolation Forest** is one of the simplest, sturdiest ways to do it.

You will build it in Python: simulate a motor's vibration log, turn snapshots into features, train on healthy weeks only, set a threshold from data, smooth the alarms, measure the days of warning, compare with a plain z-score and schedule the scorer to run every hour.

### Who This Guide Is For

Engineers, technicians and analysts who look after machines and know a little Python. No signal processing or machine learning background is needed.

### What You Need

Python 3.11 or newer and about an hour. No sensor hardware: the guide simulates a realistic log, so you can reproduce every number below on a laptop.

```bash
mkdir vibration-ad && cd vibration-ad
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install numpy pandas scipy scikit-learn matplotlib joblib
```

## Meet the Machine and Its Log

Our motor runs at 1,500 rpm, so the shaft turns 25 times a second. An accelerometer on the bearing housing records a one-second **snapshot** every hour at 4,096 samples per second. Real condition-monitoring systems work the same way: short bursts of fast data at regular intervals.

The healthy signal is a strong 25 Hz sine wave from small imbalance, a weaker 50 Hz one from misalignment, load that rises and falls with the shifts, and sensor noise.

From day 40 a crack in the outer race grows. Each time a ball rolls over it, the housing gets a tiny knock and rings briefly at about 1,400 Hz, about 89.5 times a second, harder every day. The motor seizes on day 58, which is 29 October.

### Simulate the Log

Save this as `simulate.py` and run it with `python simulate.py`:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

FS = 4096                  # samples per second; one snapshot = 1 second
DAYS = 58                  # the log stops when the motor seized
SHAFT_HZ = 25.0            # 1,500 rpm
DEFECT_HZ = 3.58 * SHAFT_HZ  # outer-race defect rate, about 89.5 hits a second
RING_HZ = 1400             # each hit makes the housing ring at this frequency
DEFECT_START = 40          # day the crack starts (the model never sees this)

t = np.arange(FS) / FS
times = pd.date_range("2026-09-01", periods=DAYS * 24, freq="h")
signals = np.empty((len(times), FS), dtype=np.float32)
ring = np.exp(-np.arange(80) / 12) * np.sin(2 * np.pi * RING_HZ * np.arange(80) / FS)

for i, ts in enumerate(times):
    day = i / 24
    load = 1 + 0.15 * np.sin(2 * np.pi * ts.hour / 24) + rng.normal(0, 0.08)
    speed = SHAFT_HZ * (1 + rng.normal(0, 0.005))
    x = 0.20 * load * np.sin(2 * np.pi * speed * t + rng.uniform(0, 6.3))
    x += 0.06 * load * np.sin(2 * np.pi * 2 * speed * t + rng.uniform(0, 6.3))
    x += rng.normal(0, 0.05, FS)                           # sensor noise
    if day > DEFECT_START:
        growth = np.exp((day - DEFECT_START) / 4.0) - 1    # damage grows fast
        period = int(FS / DEFECT_HZ)
        for start in range(rng.integers(0, period), FS - 80, period):
            x[start:start + 80] += 0.04 * growth * rng.uniform(0.6, 1.4) * ring
        x += rng.normal(0, 0.02 * growth ** 0.5, FS)
    signals[i] = x

np.savez_compressed("vibration.npz", times=times.values.astype("datetime64[s]"),
                    signals=signals, fs=FS)
print(signals.shape, "saved to vibration.npz")
```

You get 1,392 snapshots (58 days × 24 hours), about 20 MB on disk.

### Want Real Data Instead?

The best-known public run-to-failure set is the **IMS Bearings** data from the University of Cincinnati's Center for Intelligent Maintenance Systems, published through NASA's Prognostics Data Repository and listed on [data.gov](https://catalog.data.gov/dataset/ims-bearings). It holds three test-rig runs in which bearings were driven until they failed, recorded as one-second snapshots at 20 kHz. Read its readme first, because the file layout differs between runs.

The popular **CWRU** bearing data contains faults cut into bearings on purpose, not faults that grew over time, so it cannot tell you how many days of warning you would get.

## Look Before You Model

Measure, then move. Before any machine learning, plot a healthy snapshot next to a late one:

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = np.load("vibration.npz")
times = pd.to_datetime(data["times"])
signals, fs = data["signals"], int(data["fs"])
t_ms = np.arange(signals.shape[1]) / fs * 1000

fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, sharey=True)
for ax, i in zip(axes, [5 * 24, 52 * 24]):           # day 5 and day 52
    ax.plot(t_ms[:400], signals[i, :400], lw=0.8)
    ax.set_title(f"Snapshot from {times[i]:%d %b %H:%M}")
    ax.set_ylabel("acceleration (g)")
axes[1].set_xlabel("time (ms)")
plt.tight_layout()
plt.savefig("raw_snapshots.png", dpi=120)
```

### What You Should See

The 6 September snapshot is a smooth, slightly fuzzy wave between about −0.35 g and +0.35 g, repeating every 40 ms (one shaft turn). The 23 October snapshot has the same wave underneath, covered in sharp spikes about every 11 ms, some close to 1 g: the balls hitting the crack.

Your eye has just done anomaly detection. Now teach a script to do it every hour.

## Turn Windows into Features

A model does not need 4,096 raw numbers per hour. Condition-monitoring engineers have used a handful of summary numbers for decades because they track bearing damage reliably. Each one-second snapshot is our **window**, and from each we compute five features.

### The Five Features in Plain English

| Feature | What it measures | What damage does to it |
|---|---|---|
| RMS | Overall vibration energy | Rises, but often late |
| Peak | The biggest single spike | Rises when impacts start |
| Kurtosis | How "spiky" the signal is | Jumps early as impacts appear |
| Crest factor | Peak divided by RMS | Rises early, can fall again when damage spreads |
| Band share | How much of the signal sits between 1,000 and 1,800 Hz, from 0 to 1 | Rises as the housing rings |

A healthy signal dominated by a smooth sine wave has a kurtosis below 3 (a pure sine gives 1.5; pure random noise gives 3). Impacts push it well above 3.

The band share uses a **Fast Fourier Transform (FFT)**, which splits a signal into its frequencies; `np.fft.rfft` does the maths. On a real machine, choose the band by looking at the spectrum of a suspect snapshot and seeing where new energy appears.

### The Feature Function

Save this as `vibfeatures.py`. Both training and the live scorer import it, so the features are computed the same way everywhere:

```python
import numpy as np
from scipy.stats import kurtosis

def window_features(x, fs, band=(1000, 1800)):
    """Turn one window of raw vibration (in g) into five numbers."""
    x = x - x.mean()                          # remove any DC offset
    rms = np.sqrt(np.mean(x ** 2))            # overall energy
    peak = np.max(np.abs(x))                  # biggest single spike
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    freqs = np.fft.rfftfreq(len(x), d=1 / fs)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    return {
        "rms": rms,
        "peak": peak,
        "kurtosis": kurtosis(x, fisher=False),  # 3.0 for pure noise
        "crest": peak / rms,
        # 0 to 1: the square root of the share of spectral energy inside the band
        "band_share": np.sqrt(np.sum(spectrum[in_band] ** 2) / np.sum(spectrum ** 2)),
    }
```

### Build the Feature Table

Save as `features.py`:

```python
import numpy as np
import pandas as pd
from vibfeatures import window_features

data = np.load("vibration.npz")
times = pd.to_datetime(data["times"])
fs = int(data["fs"])

rows = [window_features(x, fs) for x in data["signals"]]
feats = pd.DataFrame(rows, index=times)
feats.index.name = "time"
feats.to_csv("features.csv")

print(feats.resample("7D").mean().round(3))
```

The weekly means show the story in numbers:

```text
              rms   peak  kurtosis  crest  band_share
time
2026-09-01  0.155  0.392     1.986  2.535       0.205
2026-09-08  0.156  0.394     1.985  2.542       0.204
2026-09-15  0.156  0.396     1.984  2.545       0.202
2026-09-22  0.156  0.395     1.985  2.544       0.203
2026-09-29  0.155  0.391     1.986  2.528       0.205
2026-10-06  0.156  0.396     1.987  2.556       0.205
2026-10-13  0.165  0.486     2.208  2.939       0.324
2026-10-20  0.322  1.376     4.269  4.213       0.757
2026-10-27  0.753  3.309     6.091  4.392       0.930
```

Look at the week of 13 October. RMS has moved by only 0.01 g, but kurtosis, crest factor and band share have all clearly left their healthy range. That gap is where the early warning comes from.

### Plot the Features over Time

Plot the daily medians with `feats.resample("D").median().plot(subplots=True)`. You see five flat lines for six weeks, then band share and crest factor turn upwards around 13 October, kurtosis follows, and RMS only climbs steeply in the last ten days.

## Train Isolation Forest on Healthy Weeks Only

### How Isolation Forest Thinks

Isolation Forest builds many small random trees. Each tree keeps splitting the data at random values of random features until every point sits alone. A normal point lives in a crowd, so it takes many splits to isolate. A strange point sits out on its own and gets isolated in very few splits. Average the number of splits over hundreds of trees and you get an **anomaly score**: the fewer the splits, the stranger the point.

It suits a factory floor: it needs no labelled failures, which you almost never have, and it does not care about units, so RMS in g and kurtosis can sit side by side without rescaling.

### Why Healthy Data Only

The model must learn "what this motor looks like when it is fine". Train on the whole log and the failing weeks become normal. So split the time line:

- **Training:** 1 to 21 September, three weeks known to be healthy.
- **Quiet week:** 22 to 28 September, also healthy, held back to set the threshold.
- **Everything after:** scored as if it were arriving live.

On a real machine, "healthy" means a period after the last overhaul with no work orders and normal temperatures. Ask the maintenance team.

### The Training Script

Save as `train.py`:

```python
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

feats = pd.read_csv("features.csv", index_col="time", parse_dates=True)

train = feats.loc["2026-09-01":"2026-09-21"]   # three healthy weeks
quiet = feats.loc["2026-09-22":"2026-09-28"]   # one more healthy week, held back

model = IsolationForest(n_estimators=300, random_state=42)
model.fit(train)

# score_samples: lower = stranger. Flip it so higher = stranger.
quiet_scores = -model.score_samples(quiet)
threshold = float(quiet_scores.max())

joblib.dump(model, "iforest.joblib")
with open("threshold.json", "w") as f:
    json.dump({"threshold": threshold, "features": list(feats.columns)}, f)

print(f"trained on {len(train)} windows, quiet week {len(quiet)} windows")
print(f"quiet-week scores: median {np.median(quiet_scores):.3f}, max {threshold:.3f}")
```

Output:

```text
trained on 504 windows, quiet week 168 windows
quiet-week scores: median 0.448, max 0.683
```

In scikit-learn, `score_samples` returns the opposite of the anomaly score, so lower means more abnormal. Flip the sign once, here: from now on, higher is worse. The [IsolationForest documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) explains the details.

## Set the Threshold from a Quiet Period

### Do Not Guess Contamination

`model.predict()` uses the `contamination` parameter to decide what counts as an outlier. With the default, `contamination="auto"`, the cut-off is an anomaly score of 0.5, a number from the original paper, not from your motor. Here is what each threshold does, with healthy days from 29 September to 9 October (never seen by the model) as the false-alarm test:

| Threshold | Value | Single windows over it (healthy test days) | Alarms after smoothing | Days of warning |
|---|---|---|---|---|
| Default (`contamination="auto"`) | 0.500 | 51 | 25 | none, alarming from 1 September |
| 99th percentile of quiet week | 0.635 | 2 | 0 | 15.2 |
| Maximum of quiet week | 0.683 | 1 | 0 | 14.2 |

The default cut-off fires on healthy data all the time; its first "alarm" arrives on day one. The quiet-week thresholds fire almost never on healthy days and still give two weeks of warning.

### Choosing Between the Two

The quiet-week maximum is the easiest rule to explain ("stranger than at any moment in a normal week"). A high percentile gives a little more warning and a few more single flags, which smoothing absorbs. Pick one and write down why.

## Score New Windows and Smooth the Alerts

### Why Single Windows Lie

A forklift drives past or a pallet drops next to the motor, and one snapshot looks strange. If every strange window raises an alarm, the team learns to ignore them within a week. That **alarm flood** is the fastest way to kill a monitoring project.

### The N-of-M Rule

The fix is a rule operators already understand: alarm only when at least **N of the last M** windows are over the threshold. With hourly windows, 3 of 6 means "half of the last six hours looked wrong". A passing forklift cannot do that; a growing crack can.

Save as `evaluate.py`:

```python
import json
import joblib
import pandas as pd

feats = pd.read_csv("features.csv", index_col="time", parse_dates=True)
model = joblib.load("iforest.joblib")
threshold = json.load(open("threshold.json"))["threshold"]

score = pd.Series(-model.score_samples(feats), index=feats.index)
above = score > threshold

def n_of_m(flags, n=3, m=6):
    """True when at least n of the last m windows are flagged."""
    return flags.rolling(m, min_periods=m).sum() >= n

alarm = n_of_m(above)

failure = pd.Timestamp("2026-10-29")
test = slice("2026-09-29", "2026-10-09")       # healthy days the model never saw
print("single windows over threshold (healthy test days):", int(above.loc[test].sum()))
print("alarms after the 3-of-6 rule (healthy test days):  ", int(alarm.loc[test].sum()))

first = alarm[alarm].index.min()
print("first alarm:", first)
print(f"days of warning: {(failure - first) / pd.Timedelta('1D'):.1f}")

pd.DataFrame({"score": score, "above": above, "alarm": alarm}).to_csv("scores.csv")
```

## Check Against the Known Failure Date

### Days of Warning

```text
single windows over threshold (healthy test days): 1
alarms after the 3-of-6 rule (healthy test days):   0
first alarm: 2026-10-14 20:00:00
days of warning: 14.2
```

The crack started on 11 October. The first alarm came on the evening of 14 October, **14.2 days before the motor seized**: enough time to order a bearing and plan the swap for a weekend.

Without the 3-of-6 rule, the first window over the threshold is on 5 September: a false alarm on a healthy motor.

### Plot the Score

```python
import json
import pandas as pd
import matplotlib.pyplot as plt

scores = pd.read_csv("scores.csv", index_col="time", parse_dates=True)
ax = scores["score"].plot(figsize=(10, 4), lw=0.7)
ax.axhline(json.load(open("threshold.json"))["threshold"], color="black", ls="--")
ax.axvline(scores.index[scores["alarm"]].min(), color="orange")   # first alarm
plt.savefig("scores.png", dpi=120)
```

The score bounces between about 0.40 and 0.70 for six weeks, then climbs from 14 October, stays above the dashed line from the evening of 17 October and flattens near 0.75.

### Read the Plateau Correctly

The flat top is not the damage stopping. Once a window is unlike anything in training, it cannot get "more isolated". The score tells you **whether** something is wrong, not **how bad**. For severity, watch RMS and peak, which keep rising to the end.

## Compare with a Simple Z-Score Baseline

Before you trust a model, check whether something simpler does as well. The classic baseline: compute the mean and standard deviation of one feature over the healthy weeks, and alarm when a window is more than three standard deviations above the mean, with the same 3-of-6 rule.

Save as `zscore.py`:

```python
import pandas as pd

feats = pd.read_csv("features.csv", index_col="time", parse_dates=True)
train = feats.loc["2026-09-01":"2026-09-21"]
failure = pd.Timestamp("2026-10-29")

for col in ["rms", "kurtosis"]:
    z = (feats[col] - train[col].mean()) / train[col].std()
    alarm = (z > 3).rolling(6, min_periods=6).sum() >= 3
    first = alarm[alarm].index.min()
    days = (failure - first) / pd.Timedelta("1D")
    print(f"{col:9s} z > 3 first alarm {first}  warning {days:.1f} days")
```

```text
rms       z > 3 first alarm 2026-10-20 09:00:00  warning 8.6 days
kurtosis  z > 3 first alarm 2026-10-15 20:00:00  warning 13.2 days
```

### What the Comparison Tells You

| Method | First alarm | Days of warning |
|---|---|---|
| Isolation Forest, five features | 14 Oct 20:00 | 14.2 |
| Z-score on kurtosis | 15 Oct 20:00 | 13.2 |
| Z-score on RMS | 20 Oct 09:00 | 8.6 |

Two honest lessons. The overall level (RMS) is the worst early warning: "the vibration level looks fine" is not "the bearing is fine". And a z-score on the right feature comes close to the model, because good features do most of the work. Isolation Forest earns its place because you do not need to know which feature will move first; on another machine it may be band share. Keep the z-score running beside it, and look closer when they disagree.

## What to Do with an Alert on the Line

An alarm from this system is not a reason to stop production. It means "this machine needs a qualified look soon". Treat it like this:

1. **Open a maintenance ticket automatically**, not a red light on the line, with the machine, the first alarm time, the score, the threshold and the latest features.
2. **Confirm by hand.** A technician checks the sensor mounting, takes a manual reading, and checks temperature and lubrication.
3. **Decide the action**: grease and watch, plan a bearing change at the next stop, or bring the swap forward if RMS and temperature climb fast.
4. **Close the loop.** Record what was found when the bearing comes out, whether a cracked race or a loose sensor bracket.

A ticket text the scorer can fill in:

```text
Machine: Paint line conveyor motor M-07, drive-end bearing
Alert: 3 of the last 6 hourly windows unusual since 14 Oct 20:00
Latest score 0.722 (threshold 0.683) | RMS 0.132 g | kurtosis 2.20
Requested: vibration check and lubrication inspection within 48 hours
Do not stop the line on this alert alone.
```

## Deploy as a Small Scheduled Script

You do not need a platform to start. An hourly script that scores new snapshots, logs one line each and prints an alert is enough for one machine or ten.

### The Scoring Script

Save as `score_new.py` next to `vibfeatures.py`, `iforest.joblib` and `threshold.json`:

```python
"""Score new vibration snapshots. Run once an hour from cron or Task Scheduler."""
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from vibfeatures import window_features

FS = 4096
INBOX = Path("incoming")          # the logger drops one CSV per snapshot here
DONE = Path("processed")
LOG = Path("score_log.csv")

model = joblib.load("iforest.joblib")
cfg = json.load(open("threshold.json"))
DONE.mkdir(exist_ok=True)

for path in sorted(INBOX.glob("*.csv")):
    x = pd.read_csv(path)["accel_g"].to_numpy()
    if len(x) != FS:
        print(f"skip {path.name}: {len(x)} samples, expected {FS}")
        continue
    feats = pd.DataFrame([window_features(x, FS)])[cfg["features"]]
    score = float(-model.score_samples(feats)[0])
    row = {"file": path.name, "scored_at": datetime.now().isoformat(timespec="seconds"),
           "score": round(score, 4), "above": score > cfg["threshold"],
           **feats.round(4).iloc[0].to_dict()}
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    path.rename(DONE / path.name)

if not LOG.exists():
    raise SystemExit("no windows scored yet")
log = pd.read_csv(LOG)
recent = log.tail(6)
if len(recent) == 6 and recent["above"].sum() >= 3:
    print(f"ALERT: {int(recent['above'].sum())} of the last 6 windows are unusual. "
          f"Latest score {recent['score'].iloc[-1]:.3f}, threshold {cfg['threshold']:.3f}. "
          f"Latest RMS {recent['rms'].iloc[-1]:.3f} g, kurtosis {recent['kurtosis'].iloc[-1]:.2f}.")
else:
    print(f"ok: {int(recent['above'].sum())} of the last {len(recent)} windows unusual")
```

Fed the last twelve hours before the failure, it prints:

```text
ALERT: 6 of the last 6 windows are unusual. Latest score 0.753, threshold 0.683. Latest RMS 0.975 g, kurtosis 6.31.
```

### Schedule It

On Linux, run `crontab -e` and add one line to score five minutes past every hour:

```bash
5 * * * * cd /opt/vibration-ad && venv/bin/python score_new.py >> run.log 2>&1
```

On Windows, create an hourly Task Scheduler task that runs `venv\Scripts\python.exe score_new.py` with "Start in" set to the project folder. Replace the alert `print` with whatever your plant uses for tickets: an email, a row in the CMMS import folder or a message to the shift channel.

### Keep the Log

`score_log.csv` shows what the model saw every hour, so "why did it alarm?" gets an answer in numbers. It is also next year's training data.

## Pitfalls That Fool Beginners

### The Sensor Moved

An accelerometer re-mounted on a different bolt, or with a magnet instead of a stud, reads differently on a healthy machine, and the model alarms. Log every sensor change and retrain on a fresh healthy period.

### Machine Speed Changes

A motor on a variable-speed drive vibrates differently at 1,200 and 1,800 rpm. If training saw only one speed, every product change alarms. Train on all normal speeds, add speed as a feature, or keep one model per speed band.

### Seasonal and Shift Patterns

Real plants have shift cycles, weekend shutdowns and winter cold starts. If your healthy period missed one, the first cold Monday morning looks like an anomaly. Train on a period that includes the patterns you expect, and retrain a few times a year.

### Training on Data That Was Not Healthy

If the bearing was already damaged in your "healthy" weeks, the model learns damage as normal. Check the features plot for slow upward trends first.

### Leaking the Future

Never compute the threshold or the z-score mean from data that includes the failure. Everything that sets "normal" comes from the healthy period only.

## Common Mistakes and Troubleshooting

- **Every window is flagged:** you probably used `model.predict()` with the default contamination. Use your own threshold from the quiet week.
- **The score goes down when the machine gets worse:** you forgot to flip the sign of `score_samples`.
- **Features differ between training and live scoring:** import the same `window_features` in both; never copy and paste it.
- **`skip ... samples, expected 4096`:** the logger changed its snapshot length or sample rate. Fix the logger setting or retrain at the new rate.

## Action Checklist

- [ ] Plot raw snapshots from a healthy period and a suspect period, side by side.
- [ ] Compute RMS, peak, kurtosis, crest factor and a band share for every window.
- [ ] Choose healthy training weeks with the maintenance team, plus one held-back quiet week.
- [ ] Train Isolation Forest on the healthy weeks only and flip the score so higher means stranger.
- [ ] Set the threshold from the quiet week, not from `contamination`.
- [ ] Smooth alarms with an N-of-M rule such as 3 of 6.
- [ ] Measure days of warning against a known failure, and false alarms on unseen healthy days.
- [ ] Run a z-score baseline beside the model.
- [ ] Schedule `score_new.py`, keep `score_log.csv` and send alerts as maintenance tickets.
- [ ] Retrain after sensor changes, overhauls and big changes in speed or season.

## What to Do Next

Run the pipeline on the IMS Bearings data and see how much warning you get on a real rig. Then change one thing at a time (a second frequency band, 4 of 8 instead of 3 of 6) and measure warning time and false alarms each time. With several machines, track each model's versions and thresholds; an experiment tracker such as MLflow is a natural next step.

Start with one motor that matters, one sensor and one hourly script. Measure, then move.
