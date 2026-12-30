## Introduction: Turning a Wiggly Line into a Warning

A seismometer never stops talking. Wind shakes it, traffic hums through it, the ocean pushes on the coast, and every few hours a small earthquake adds a short, sharp burst. A volcano observatory has to notice those bursts within seconds, around the clock, on dozens of stations at once. No human can watch that many wiggly lines, so the first thing almost every network runs is a simple piece of arithmetic called **STA/LTA**.

The idea fits in one sentence: compare how loud the ground has been in the last second with how loud it has been over the last 30 seconds. When the short-term average suddenly jumps far above the long-term average, something has arrived. That ratio has been the workhorse of earthquake detection for decades, and it still sits underneath many modern systems.

In this guide you will build an STA/LTA detector in Python with ObsPy, using a real day of open data from Kīlauea volcano in Hawaiʻi. You will filter the signal, compute the ratio, choose thresholds, and then do the part most tutorials skip: score your detections against a published earthquake catalogue, tune on one day, and test on another day you have not touched. Along the way, keep asking yourself one question. What exactly is the detector listening for?

## Who This Guide Is for and What You Need

This guide is for data scientists, engineers and students who are comfortable with Python and NumPy. You do not need a background in seismology. If you have ever set a threshold on a sensor and wondered why it fired at the wrong moments, you already know the problem.

You need:

→ Python 3.10 or newer and about 250 MB of free disk space for two days of data.
→ An internet connection to download open data from the EarthScope and USGS web services. No account is needed.
→ About ninety minutes.

Set up a clean environment:

```bash
mkdir quake-detector && cd quake-detector
python -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install obspy matplotlib
```

The code below was run with ObsPy 1.5.2. All the numbers in the tables come from that run, so you can check your results against them.

## Understanding the Core Concepts Without Jargon

Before any code, let us take the ratio apart on a toy trace, because once you see the arithmetic the rest is tuning.

ObsPy's `classic_sta_lta` squares every sample, so it averages **energy**, not raw amplitude. The **short-term average (STA)** is the mean energy over the last few samples. The **long-term average (LTA)** is the mean energy over a much longer window that ends at the same moment. The ratio STA/LTA is about 1 when nothing changes.

Imagine 60 seconds of steady noise with amplitude 1, sampled 10 times a second, and a five-second "quake" of amplitude 5 starting at 40 seconds. Each noise sample has energy 1. Each quake sample has energy 25. Use a 1-second STA and a 30-second LTA.

```python
import numpy as np
from obspy.signal.trigger import classic_sta_lta, trigger_onset

df = 10                                    # 10 samples per second keeps the sums small
x = np.tile([1.0, -1.0], 300)              # 60 s of steady noise, amplitude 1
x[400:450] *= 5                            # a 5 s "quake" from 40 s, amplitude 5

cft = classic_sta_lta(x, 1 * df, 30 * df)  # STA 1 s, LTA 30 s
for t in [39.9, 40.2, 40.5, 40.9, 44.9, 45.9, 50.0, 59.9]:
    print(f"t = {t:4.1f} s   ratio = {cft[round(t * df)]:5.2f}")
print(trigger_onset(cft, 5, 1) / df)       # on at 5, off at 1, in seconds
```

| Time | What the windows hold | STA | LTA | Ratio |
|---|---|---|---|---|
| 39.9 s | only noise | 1 | 1 | 1.00 |
| 40.2 s | 3 quake samples in the STA | 8.2 | 1.24 | 6.61 |
| 40.9 s | STA full of quake | 25 | 1.8 | 13.89 |
| 44.9 s | quake fills 5 s of the LTA | 25 | 5 | 5.00 |
| 45.9 s | quake over, LTA still remembers it | 1 | 5 | 0.20 |
| 59.9 s | LTA still holds the whole quake | 1 | 5 | 0.20 |

Check the 40.9 s row by hand. The STA is 10 samples of energy 25, so 25. The LTA is 290 samples of 1 plus 10 samples of 25, divided by 300, which is 540 / 300 = 1.8. The ratio is 25 / 1.8 = 13.9. The detector switches on at 40.1 s and off at 45.7 s.

Now look at the last two rows. The quake is over, the ground is quiet again, and the ratio has dropped to 0.2. Is that quiet good news or bad news? For the detector it is bad news. While the LTA remembers a big event, a second, smaller quake has to be five times louder than the inflated average to trigger. After a large earthquake, its aftershocks are exactly the events a long LTA will miss. Hold on to that thought; it is the main reason window length matters.

Three more ideas complete the picture:

→ **Band-pass filter.** Small local earthquakes carry most of their energy at a few hertz to a few tens of hertz. Ocean noise sits well below 1 Hz. Filtering away what the quake does not use raises the ratio for quakes and lowers it for noise.
→ **On and off thresholds.** The detector turns on when the ratio rises above the "on" value and stays on until it falls below the lower "off" value. Two thresholds stop one wobbly event from firing ten times.
→ **Scoring.** A trigger is only useful if it matches a real event. We will count **hits** (catalogue events with a trigger nearby), **misses** (catalogue events with none) and **false alarms** (triggers with no catalogue event nearby).

## Step-by-Step Implementation

### Step 1: Download a Day of Open Seismic Data

We use the Hawaiian Volcano Observatory network (code `HV`) and the vertical channel `HHZ` (100 samples per second) at station UWE, which sits on the rim of Kīlauea's summit caldera. The waveforms come from the EarthScope FDSN service, and the earthquake catalogue comes from the USGS FDSN event service. ObsPy talks to both through the same `Client` class.

Save this as `get_day.py`:

```python
import sys
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

day = UTCDateTime(sys.argv[1])            # e.g. 2025-12-04
stations = sys.argv[2] if len(sys.argv) > 2 else "UWE"

# Waveforms: Hawaiian Volcano Observatory network (HV), vertical channel HHZ
wave = Client("EARTHSCOPE")
st = wave.get_waveforms("HV", stations, "*", "HHZ", day, day + 86400)
for tr in st.select(location="QC"):       # UWE also has a quality-control copy
    st.remove(tr)
st.write(f"HV_{day.date}.mseed", format="MSEED")
print(st)

# Catalogue: USGS events within about 33 km of the summit, magnitude 1 and up
cat = Client("USGS").get_events(starttime=day, endtime=day + 86400,
                                latitude=19.40, longitude=-155.28,
                                maxradius=0.3, minmagnitude=1.0)
cat.write(f"events_{day.date}.xml", format="QUAKEML")
print(len(cat), "catalogue events")
```

Download two days, one for tuning and one for testing, with five summit stations (we need the extra four in Step 6):

```bash
python get_day.py 2025-12-04 UWE,RIMD,OBL,WRM,AHUD
python get_day.py 2025-12-05 UWE,RIMD,OBL,WRM,AHUD
```

Each day has 12 catalogue events, from about magnitude 1.5 to 2.1. A day of five stations is about 50 MB. Look at the first summary line: 4 December arrives in about a thousand pieces, because the data have many short gaps (424 at UWE alone). Remember that; it matters in Step 4. The `"*"` location code matters: AHUD records under location `00`, the others under an empty code.

### Step 2: Clean and Filter the Trace

Save the reusable pieces as `detector.py`:

```python
from obspy import read, read_events
from obspy.signal.trigger import classic_sta_lta, trigger_onset

def load(day, station="UWE", fmin=3.0, fmax=15.0):
    st = read(f"HV_{day}.mseed").select(station=station)
    st.detrend("demean")
    st.merge(fill_value=0)                   # one trace; short gaps become zeros
    tr = st[0]
    tr.taper(max_percentage=0.001)
    tr.filter("bandpass", freqmin=fmin, freqmax=fmax, corners=4, zerophase=True)
    return tr

def triggers(tr, sta=1.0, lta=30.0, on=5.0, off=1.0):
    df = tr.stats.sampling_rate
    ratio = classic_sta_lta(tr.data, int(sta * df), int(lta * df))
    pairs = trigger_onset(ratio, on, off)
    return [tr.stats.starttime + i / df for i, _ in pairs], ratio

def score(times, day, before=2.0, after=15.0):
    cat = read_events(f"events_{day}.xml")
    origins = [e.preferred_origin().time for e in cat]
    near = lambda t, o: o - before <= t <= o + after
    hits = sum(any(near(t, o) for t in times) for o in origins)
    false = sum(not any(near(t, o) for o in origins) for t in times)
    return {"events": len(origins), "hits": hits,
            "misses": len(origins) - hits, "false": false}

def gap_ends(day, station="UWE"):
    st = read(f"HV_{day}.mseed").select(station=station)
    return [g[5] for g in st.get_gaps() if g[6] > 0]   # when each gap ends

def drop_after_gaps(times, ends, wait=30.0):
    return [t for t in times if not any(0 <= t - e <= wait for e in ends)]
```

Removing the mean stops the filter ringing at the start. Merging joins the pieces a day of real data often arrives in. The 3 to 15 Hz band keeps the energy of small, nearby quakes and throws away the slow ocean swell.

Why does the score allow a trigger from 2 seconds before to 15 seconds after the origin time? The catalogue gives the time the rupture started, deep underground. The waves need a few seconds to reach the station, and origin times carry small errors. Fifteen seconds is generous enough for events 30 km away and tight enough not to credit an unrelated trigger.

### Step 3: Look at One Earthquake

Never tune what you have not looked at. Save this as `look.py`:

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import UTCDateTime
from obspy.signal.trigger import classic_sta_lta, plot_trigger
from detector import load

tr = load("2025-12-04")
t0 = UTCDateTime("2025-12-04T12:30:00")
clip = tr.slice(t0, t0 + 180)               # three minutes around one catalogue event
df = clip.stats.sampling_rate
ratio = classic_sta_lta(clip.data, int(1 * df), int(30 * df))
plot_trigger(clip, ratio, 5, 1, show=False)
plt.savefig("one_event.png", dpi=100)
```

The catalogue lists a magnitude 2.1 event at 12:30:39.75, 28 km deep. In the picture the ratio sits near 1, jumps to about 27 when the first wave (the P wave) arrives, dips, then peaks again a few seconds later as the slower S wave arrives. On the full day, the detector switches on at 12:30:44.6, five seconds after the origin time. After the quake the ratio sinks close to 0, just as in the toy trace. Notice too that the ratio is zero for the first 30 seconds of the clip. Can you say why? The LTA window is not yet full.

### Step 4: Run the Detector on the Whole Day

Save this as `run_day.py` and run `python run_day.py 2025-12-04`:

```python
import sys
from detector import load, triggers, score
day = sys.argv[1]
tr = load(day)
times, ratio = triggers(tr)
print(f"{len(times)} triggers, highest ratio {ratio.max():.1f}")
print(score(times, day))
```

With a 1-second STA, a 30-second LTA, on at 5 and off at 1:

| Day | Triggers | Hits | Misses | False alarms |
|---|---|---|---|---|
| 4 Dec 2025 | 135 | 10 | 2 | 125 |
| 5 Dec 2025 | 92 | 9 | 3 | 83 |

Ten of twelve events on one station is a good start. But 125 false alarms? Before you blame the detector, check the data. Remember the gaps from Step 1: `merge(fill_value=0)` turned each one into silence, and when the data return, the STA jumps while the LTA is still full of zeros. Save this as `gaps.py` and run it on both days:

```python
import sys
from detector import load, triggers, score, gap_ends, drop_after_gaps
day = sys.argv[1]
ends = gap_ends(day)
times, _ = triggers(load(day))
kept = drop_after_gaps(times, ends, wait=30.0)   # one LTA length
print(len(ends), "gaps;", len(times) - len(kept), "triggers dropped")
print(score(kept, day))
```

| Day | Gaps at UWE | Triggers dropped | Hits | False alarms left |
|---|---|---|---|---|
| 4 Dec 2025 | 424 | 74 | 10 | 51 |
| 5 Dec 2025 | 10 | 1 | 9 | 82 |

Most of the false alarms on 4 December were the data, not the ground, and dropping them cost no hits. Now ask what the rest mean. The catalogue we downloaded stops at magnitude 1, and the smallest events it listed on these two days were about magnitude 1.5. An active volcano produces many smaller earthquakes, as well as rockfalls and other signals. Some of the remaining false alarms are wind or noise; many are probably real, just too small for the catalogue. A score is only as good as the answer key.

### Step 5: Understand the Misses

Which two events did it miss? Print the peak ratio near each catalogue event, along with its depth and distance from UWE. Here are four of the hits and both misses from 4 December:

| Origin (UTC) | Magnitude | Depth | Distance | Peak ratio |
|---|---|---|---|---|
| 02:33:59 | 1.93 | 6 km | 13 km | 15.8 |
| 04:48:12 | 1.65 | 2 km | 6 km | 18.3 |
| 12:30:39 | 2.12 | 28 km | 13 km | 27.6 |
| 19:27:42 | 1.46 | 0 km | 2 km | 28.1 |
| 11:45:05 | 1.92 | 31 km | 33 km | 2.5 |
| 23:45:44 | 1.73 | 31 km | 30 km | 2.0 |

The pattern is clear. The misses are not the smallest events; they are the deep, distant ones. By the time their energy reaches UWE it has spread out and lost its high frequencies, so the STA barely rises above the background. No threshold on this one station will catch a peak ratio of 2 without also firing all day long. What would you change? A different filter band, a different station closer to those events, or both.

### Step 6: Tune on One Day, Test on Another

Now the honest part. We search filter bands, window lengths and "on" thresholds on 4 December only, with a rule decided before looking at the results: at most 120 false alarms a day (five an hour), then the most hits, then the fewest false alarms.

```python
import itertools
from detector import load, triggers, score

day = "2025-12-04"                          # the tuning day only
rows = []
for fmin, fmax in [(2, 10), (3, 15)]:
    tr = load(day, fmin=fmin, fmax=fmax)
    for sta, lta, on in itertools.product([0.5, 1, 2], [10, 30, 60], [3, 4, 5, 6, 8]):
        times, _ = triggers(tr, sta, lta, on, off=1.0)
        rows.append((fmin, fmax, sta, lta, on) + tuple(score(times, day).values()))

ok = [r for r in rows if r[8] <= 120]
for r in sorted(ok, key=lambda r: (-r[6], r[8]))[:5]:
    print(r)
```

The winner on the tuning day is a 3 to 15 Hz filter, a 2-second STA, a 60-second LTA and "on" at 4: 10 hits, 2 misses, 104 false alarms. Slightly fewer false alarms than our starting settings. Now apply both settings, unchanged, to 5 December:

| Settings (3 to 15 Hz) | Hits | Misses | False alarms |
|---|---|---|---|
| Starting: STA 1 s, LTA 30 s, on 5 | 9 | 3 | 83 |
| Tuned: STA 2 s, LTA 60 s, on 4 | 8 | 4 | 87 |

The tuned detector did slightly worse on the day it had never seen. Is that a failure? No, it is the most useful result in this guide. With only 12 events, one event more or less decides the "best" setting, and the search learned the quirks of 4 December, including its gaps: with the post-gap triggers dropped, the two settings give 51 and 49 false alarms that day, almost no difference. The cure is more days: tune on a week, test on another week, and prefer settings that are good across many days over settings that are best on one.

### Step 7: Coincidence Triggering Across Stations

A gust of wind shakes one station. An earthquake shakes all of them within a few seconds. **Coincidence triggering** runs STA/LTA on every station and declares an event only when at least k stations trigger at nearly the same time. Save this as `coincidence.py`:

```python
import sys
from obspy import read
from obspy.signal.trigger import coincidence_trigger
from detector import score

day = sys.argv[1]
st = read(f"HV_{day}.mseed")
st.detrend("demean")
st.merge(fill_value=0)
st.taper(max_percentage=0.001)
st.filter("bandpass", freqmin=3, freqmax=15, corners=4, zerophase=True)

for k in [1, 2, 3, 4]:
    events = coincidence_trigger("classicstalta", 4, 1, st, k, sta=2, lta=60)
    times = [e["time"] for e in events]
    print(f"{k} of {len(st)} stations:", score(times, day))
```

| Stations required | 4 Dec hits | 4 Dec false alarms | 5 Dec hits | 5 Dec false alarms |
|---|---|---|---|---|
| 1 of 5 | 12 | 574 | 12 | 430 |
| 2 of 5 | 9 | 134 | 9 | 102 |
| 3 of 5 | 9 | 57 | 8 | 75 |
| 4 of 5 | 7 | 35 | 6 | 49 |

Read the table as a dial. Requiring any one station finds all 12 events, including the deep ones a closer station hears, but fires hundreds of times. Requiring three stations finds 9 and 8 events with far fewer alarms. Now think about the 35 "false alarms" on 4 December that reached four of five stations within seconds. Could wind do that? Almost certainly not. Five of them start within a minute after a data gap; most of the others are probably real ground motions the catalogue does not list. Check your data and your labels before you blame your detector.

## Where Machine Learning Pickers Fit

Once the classic baseline is scored, you are ready to judge a deep learning picker fairly. Models such as PhaseNet and EQTransformer are trained on large sets of labelled waveforms and output the probability of a P or S arrival at each moment. They usually find more small events and time arrivals more precisely, but they need all three components, more computing power, and care when the region differs from their training data.

The SeisBench library packages many of these models with ObsPy input. It needs PyTorch, which pip installs with it. Here is one hour of all three components (`HH?`) at UWE:

```bash
pip install seisbench
```

```python
import seisbench.models as sbm
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

t = UTCDateTime("2025-12-05")
st = Client("EARTHSCOPE").get_waveforms("HV", "UWE", "", "HH?", t, t + 3600)
model = sbm.PhaseNet.from_pretrained("original")
picks = model.classify(st).picks
print(picks)
```

The first run downloads the model weights. Keep the P picks (`p.phase == "P"`), pass their `peak_time` values to the same `score` function, and compare on the same test day. If the model cannot beat your STA/LTA there, you have learned something valuable before production.

## Common Mistakes and Troubleshooting Guidance

→ **Tuning and testing on the same day.** Our Step 6 result shows how the "best" setting can fail on new data. Keep a test day you never touch while tuning.
→ **Trusting the catalogue as complete.** A catalogue has a magnitude limit. Triggers below it are not automatically false; check a few by eye.
→ **Forgetting the filter.** Without the band-pass, ocean noise and long-period motion dominate the LTA and small quakes vanish into it.
→ **Ignoring gaps.** `merge(fill_value=0)` turns a gap into silence. When the data return, the STA jumps while the LTA is still tiny, which fires a false trigger. On 4 December that was 74 of UWE's 125 false alarms. Drop triggers that start within one LTA length after a gap, as in Step 4.
→ **An LTA that is too long.** It remembers big events for longer, so the detector goes deaf during aftershock sequences, exactly when activity is highest.
→ **An STA that is too long.** It smooths away the sharp onset of small events. Start near one or two seconds for local quakes.
→ **"Off" equal to "on".** One noisy event then fires many times. Keep "off" well below "on".
→ **Comparing times in different zones.** ObsPy and the USGS both use UTC. Keep everything in UTC until the final report.

## Action Checklist for Your First Detector

→ Download two separate days of data and the matching catalogue.
→ Plot three catalogue events with `plot_trigger` before writing any tuning code.
→ Pick a filter band that matches your events and check it on a plot.
→ Run the baseline (STA 1 s, LTA 30 s, on 5, off 1) and record hits, misses and false alarms.
→ Count the gaps and drop triggers that start just after one.
→ List the misses with depth and distance, and look for the pattern.
→ Write down your selection rule before running the grid search.
→ Tune on the first day only, test once on the second, and report both.
→ Add coincidence triggering across three or more stations and compare.
→ Inspect ten false alarms by eye and note how many look like real quakes.
→ Only then try a machine learning picker, scored the same way.

## Key Takeaways

→ STA/LTA compares recent energy with background energy, so it adapts to noise that rises and falls through the day.
→ The ratio after a big event drops below 1. That quiet is a blind spot, not good news.
→ Check the data before the detector: gaps alone caused most false alarms on the first day.
→ Filtering and window lengths matter more than squeezing the threshold.
→ Score every detector against a catalogue with hits, misses and false alarms, and remember that the catalogue has limits too.
→ A setting tuned on one day of 12 events can get worse on the next day. More data beats more searching.
→ Coincidence across stations cuts false alarms sharply, at the price of some distant events.

## Wrapping Up and Next Steps

You now have a working detector, a scorecard and a habit: look at the signal, score honestly, test on data you have not seen. Extend the experiment to a full week of data, try ObsPy's `recursive_sta_lta` for streaming use, and add a station closer to the deep events you missed. Then bring in a machine learning picker and see whether it earns its place. Listen to the signal, not the noise.
