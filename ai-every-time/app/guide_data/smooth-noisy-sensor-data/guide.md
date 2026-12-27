## Introduction: The Wheel That Stopped at 250 km/h

Picture a test day in Motor Valley, a few kilometres outside Modena. The car comes down the straight at 250 km/h, and for one hundredth of a second the rear-left wheel-speed sensor reports **0 km/h**. The wheel did not stop, of course. A connector shook, one sample dropped out, and the logger wrote a zero. But the traction control saw a locked wheel, and for that instant it believed the data.

Every sensor lies a little. Wheel-speed sensors jitter, a robot arm's encoder steps in tiny increments, accelerometers pick up engine vibration, and radio links drop packets. If you feed those raw readings straight into a controller or a machine learning model, the controller twitches and the model learns the noise instead of the signal.

This guide shows you how to clean noisy sensor data properly in Python. We will build a signal where we know the truth, add realistic noise and spikes, and then try every common tool on it: a rolling median for spikes, the moving average, exponential smoothing, a Kalman filter written from scratch, and offline zero-lag filters. Most importantly, we will **measure** each one, so you choose a filter with numbers instead of by eye.

## Who This Guide Is for and What You Need

This guide is for data scientists, robotics and embedded engineers, and analysts who work with telemetry, IoT readings or any time series that comes from a physical sensor. You should be comfortable with Python and have used pandas before. You do not need a background in signal processing or control theory; I will explain each idea with numbers.

You need three things:

* **Python 3.12 or newer** (the current NumPy and SciPy releases need it; the code also runs on older versions of the libraries).
* The libraries **NumPy**, **pandas** and **SciPy** (`pip install numpy pandas scipy`).
* About an hour, and ideally a real log file of your own to try the methods on afterwards.

By the end you will know how to remove spikes without smearing the signal, how to pick a smoothing strength with a clear trade-off in front of you, how a Kalman filter actually decides what to trust, and how to prove your choice with two numbers: **RMSE** and **lag**.

## Why Raw Sensor Readings Jitter

Noise is not one thing. Before you filter, it helps to name what you are fighting:

* **Random noise**: electrical interference and thermal noise add a small, fast, random wobble to every reading.
* **Quantisation**: a digital sensor reports steps. A 12-bit encoder splits a full turn into 4,096 counts, so it cannot see anything smaller than about 0.088 degrees.
* **Vibration**: a mounted sensor feels the engine, the road or the motor, which shows up as fast oscillation.
* **Spikes and dropouts**: a loose connector, a dropped packet or a bus error produces single wild values, often zero or the sensor's maximum.

These need different treatments. Spikes are rare and huge, so averaging them only spreads the damage. Random noise is frequent and small, so averaging works well. That is why a good cleaning pipeline usually has **two stages**: remove the spikes first, then smooth.

### Why Models and Controllers Struggle with Noise

Noise hurts in three practical ways:

* **Derivatives explode.** Speed from position or acceleration from speed means dividing small differences by a small time step. Noise of 0.05 degrees at 200 samples per second becomes noise of many degrees per second.
* **Thresholds misfire.** A rule like "alert if the wheel speed drops below 20 km/h" fires on every dropout.
* **Models learn the wrong thing.** A model trained on noisy features spends its capacity explaining jitter, and its predictions inherit that jitter.

## Step One: Simulate a Signal You Can Check

Here is the most useful habit in this whole guide: **test your filters on a signal where you know the truth.** On real data you never know the true value, so you cannot tell good smoothing from bad. On a simulated signal you can.

Our story is a wheel-speed sensor logging at 100 Hz. The car holds 250 km/h, brakes hard to 90 km/h for a corner, holds it, then accelerates to 230 km/h.

```python
import numpy as np
import pandas as pd

fs = 100                      # samples per second (100 Hz)
dt = 1 / fs
t = np.arange(0, 8, dt)       # 8 seconds = 800 samples

# The truth: 250 km/h, brake to 90 km/h, hold, then accelerate to 230 km/h
truth = np.interp(t, [0, 2.0, 3.2, 4.0, 8.0], [250, 250, 90, 90, 230])

rng = np.random.default_rng(42)
raw = truth + rng.normal(0, 6, t.size)            # noise: 6 km/h standard deviation
spikes = rng.choice(t.size, size=10, replace=False)
raw[spikes] = rng.choice([0.0, 400.0], size=10)   # dropouts and electrical glitches

df = pd.DataFrame({"t": t, "truth": truth, "raw": raw})
```

The braking zone matters. A filter that looks perfect on a flat line can be dangerous when the signal changes fast, and the braking zone is exactly where a race engineer needs the truth.

### Three Numbers to Judge Every Filter

We will score every method the same way:

* **RMSE** (root mean squared error) against the truth over the whole run. Lower is better. It punishes both noise and lag.
* **Noise left**: the standard deviation of the error on a straight where the true speed is constant. This shows smoothing on its own.
* **Lag**: how many samples late the filtered signal is. At 100 Hz, one sample is 10 milliseconds.

```python
steady = (df["t"] >= 0.5) & (df["t"] < 1.9)       # a straight where the true speed is constant

def rmse(est):
    err = np.asarray(est) - df["truth"].to_numpy()
    return float(np.sqrt(np.nanmean(err ** 2)))

def noise_left(est):
    err = np.asarray(est) - df["truth"].to_numpy()
    return float(np.nanstd(err[steady.to_numpy()]))

def lag_samples(est, max_lag=60):
    """The delay (in samples) that best lines the estimate up with the truth."""
    est, tru = np.asarray(est), df["truth"].to_numpy()
    scores = [np.nanmean((est[k:] - tru[:tru.size - k]) ** 2) for k in range(max_lag + 1)]
    return int(np.argmin(scores))

def report(name, est):
    print(f"{name:<22} RMSE {rmse(est):6.2f}  noise left {noise_left(est):5.2f}  lag {lag_samples(est):3d}")

report("raw", df["raw"])
```

The raw signal scores an RMSE of about 25 km/h. Almost all of that comes from ten spikes in 800 samples.

## Step Two: Remove Spikes with a Rolling Median

A median ignores extreme values. The median of 248, 251, 0, 249 and 252 is 249: the dropout simply disappears. An average of the same five values would be about 200, which is wrong by 50 km/h.

The simplest fix is a rolling median:

```python
df["median5"] = df["raw"].rolling(5, min_periods=1).median()
report("rolling median 5", df["median5"])
```

This works, but it changes every sample, even the good ones. A gentler approach is a **Hampel filter**: compare each point with the local median and replace it only if it sits too far away.

```python
def hampel(x, window=15, n_sigmas=4.0, center=False):
    """Replace only the points that sit far from the local median."""
    med = x.rolling(window, center=center, min_periods=1).median()
    mad = (x - med).abs().rolling(window, center=center, min_periods=1).median()
    limit = n_sigmas * 1.4826 * mad               # 1.4826 turns MAD into a standard deviation
    is_spike = (x - med).abs() > limit
    return x.where(~is_spike, med), is_spike

df["clean"], df["spike"] = hampel(df["raw"])
print("spikes flagged:", int(df["spike"].sum()))
report("hampel (real time)", df["clean"])
```

On our run it flags 11 points: all 10 real spikes plus one ordinary reading. RMSE falls from about 25 to 5.85 km/h, the lag stays at zero, and the normal noise is left alone for the next stage. Keep the `spike` column: counting spikes per lap is a cheap health check for wiring and connectors.

Note `center=False`. A centred window looks at future samples, which a car on track does not have. Use centred windows only for offline analysis.

## Step Three: The Moving Average and Its Lag

The moving average replaces each value with the mean of the last N values. It is easy to explain and easy to compute:

```python
for n in (5, 10, 20, 40):
    df[f"ma{n}"] = df["clean"].rolling(n, min_periods=1).mean()
    report(f"moving average {n}", df[f"ma{n}"])
```

Watch what happens as the window grows. Noise left drops from 1.45 km/h (N = 10) to 0.66 km/h (N = 40). But the lag grows from 5 to 20 samples, and the RMSE gets worse, not better: 10.9 km/h at N = 40. On the straight the signal looks beautiful, but in the braking zone the filtered speed is 200 milliseconds late.

There is a simple rule for this. On a steadily changing signal, a trailing moving average of N samples is late by **(N − 1) / 2 samples**. Our measured lags (5, 10 and 20 for N = 10, 20 and 40) match it. Every bit of smoothing you buy, you pay for in delay.

## Step Four: Exponential Smoothing

Exponential smoothing keeps one running value and nudges it towards each new reading:

**smoothed = alpha × new reading + (1 − alpha) × previous smoothed**

Alpha is between 0 and 1. A large alpha follows the readings closely; a small alpha smooths heavily. It needs no window of past values, just one number of memory, which is why it runs happily on tiny microcontrollers.

```python
for alpha in (0.5, 0.2, 0.1, 0.05):
    df[f"ewm{alpha}"] = df["clean"].ewm(alpha=alpha, adjust=False).mean()
    report(f"exp smoothing {alpha}", df[f"ewm{alpha}"])
```

Use `adjust=False` to get exactly the formula above, the one you would write in C on the car. The pandas default is `adjust=True`, which weights the first few values differently.

### The Lag-Versus-Noise Trade-Off

Here are the results from our run, after the Hampel filter:

| Method | Setting | Noise left (km/h) | Lag (samples) | Lag at 100 Hz | RMSE (km/h) |
| --- | --- | --- | --- | --- | --- |
| Hampel only | window 15 | 5.47 | 0 | 0 ms | 5.85 |
| Exponential smoothing | alpha 0.5 | 3.30 | 1 | 10 ms | 3.53 |
| Exponential smoothing | alpha 0.2 | 1.69 | 4 | 40 ms | 3.12 |
| Exponential smoothing | alpha 0.1 | 1.03 | 9 | 90 ms | 5.31 |
| Exponential smoothing | alpha 0.05 | 0.67 | 19 | 190 ms | 10.28 |
| Moving average | N = 10 | 1.45 | 5 | 50 ms | 3.31 |
| Moving average | N = 20 | 0.87 | 10 | 100 ms | 5.62 |

The lag of exponential smoothing follows its own rule: about **(1 − alpha) / alpha samples**, so 4 for alpha 0.2 and 19 for alpha 0.05. To choose alpha, decide first how much delay your system can accept, then take the smallest alpha that stays within it. For a traction controller, 40 milliseconds may already be too much. For a dashboard that refreshes once a second, 190 milliseconds is invisible.

## Step Five: A 1-D Kalman Filter from Scratch

The Kalman filter has a fearsome reputation, but the one-dimensional version fits in a dozen lines. It keeps two numbers: an estimate **x**, and **p**, how unsure it is about that estimate (a variance). Each new sample goes through two steps:

1. **Predict**: guess where the value is now. For a value that drifts slowly, the best guess is "the same as before", but we become a little less sure, so p grows by **q**, the process noise.
2. **Update**: compare the prediction with the measurement, which has its own noise variance **r**, and blend the two using the **Kalman gain** k.

```python
def kalman_1d(z, q, r, x0, p0):
    """Track one value that drifts slowly (a random walk)."""
    x, p = x0, p0
    estimates, gains = [], []
    for zk in z:
        # Predict: the value stays the same, but we grow less sure of it
        p = p + q
        # Update: blend the prediction with the new measurement
        k = p / (p + r)
        x = x + k * (zk - x)
        p = (1 - k) * p
        estimates.append(x)
        gains.append(k)
    return np.array(estimates), np.array(gains)

z = df["clean"].to_numpy()
est, gains = kalman_1d(z, q=2.0, r=36.0, x0=z[0], p0=36.0)
df["kf"] = est
report("kalman 1-D q=2", df["kf"])
print("first gains:", gains[:4].round(3), " settled gain:", round(gains[-1], 3))
```

### Process Noise Versus Measurement Noise

The two settings mean different things:

* **r, measurement noise**: how noisy the sensor is. Our sensor noise has a standard deviation of 6 km/h, so r = 6² = 36. On real hardware, log the sensor while nothing moves and take the variance.
* **q, process noise**: how much the true value can change between samples that your prediction does not explain. A bigger q says "the world moves fast, trust the measurements more".

### The Gain, Explained with Numbers

Follow the first two samples by hand. We start with p = 36.

* Predict: p = 36 + 2 = 38.
* Gain: k = 38 / (38 + 36) = 0.514. The filter trusts the new reading about as much as its own guess, so it moves halfway towards it.
* Update: p = (1 − 0.514) × 38 = 18.5. We are now more sure.
* Next sample: predict p = 18.5 + 2 = 20.5, so k = 20.5 / (20.5 + 36) = 0.363.

The gain keeps falling (0.514, 0.363, 0.295, 0.260) and settles at **0.21**, where the uncertainty added by q each step balances the uncertainty removed by each measurement.

Here is the surprise: a settled gain of 0.21 is exactly exponential smoothing with alpha = 0.21. The results agree too: noise left 1.75 km/h and lag 4 samples, almost the same as alpha 0.2 in the table. A one-dimensional Kalman filter with fixed q and r *becomes* exponential smoothing after a few samples. What it adds is a reason for the alpha: it comes from the physics of your sensor and your system, not from guessing.

Try q = 0.5 and q = 10 and you will see the same trade-off as before. With q = 0.5 the gain settles at 0.111 (smoother, 8 samples late); with q = 10 it settles at 0.406 (noisier, 2 samples late). The real power of the Kalman filter appears when it tracks more than one quantity.

## Step Six: A Two-State Filter That Estimates Speed from Position

Now change machines. A robot arm in a factory near Bologna swings a joint from 0 to 90 degrees in 2 seconds. Its 12-bit encoder reports position at 200 Hz, but the controller needs **speed**, and the arm has no speed sensor.

```python
fs_arm = 200
dt_arm = 1 / fs_arm
t_arm = np.arange(0, 3, dt_arm)
# The joint swings from 0 to 90 degrees in 2 seconds, then holds
angle = np.where(t_arm < 2, 45 * (1 - np.cos(np.pi * t_arm / 2)), 90.0)
speed = np.where(t_arm < 2, 45 * np.pi / 2 * np.sin(np.pi * t_arm / 2), 0.0)   # deg/s

counts_per_deg = 4096 / 360                       # a 12-bit encoder
rng_arm = np.random.default_rng(7)
measured = np.round((angle + rng_arm.normal(0, 0.05, t_arm.size)) * counts_per_deg) / counts_per_deg

naive_speed = np.gradient(measured, dt_arm)       # finite differences
print("naive speed RMSE:", round(float(np.sqrt(np.mean((naive_speed - speed) ** 2))), 2), "deg/s")
```

Differencing gives a speed error of 7.49 degrees per second, against a peak speed of about 71. That is the "derivatives explode" problem from earlier.

A **constant-velocity Kalman filter** tracks two states, position and velocity. Its prediction says "position moves by velocity × dt, velocity stays the same", and q now describes random changes in acceleration.

```python
def kalman_cv(z, dt, q, r):
    """State = [position, velocity]; velocity changes by small random pushes."""
    F = np.array([[1.0, dt], [0.0, 1.0]])         # position += velocity * dt
    H = np.array([[1.0, 0.0]])                    # we only measure position
    Q = q * np.array([[dt**4 / 4, dt**3 / 2],
                      [dt**3 / 2, dt**2]])        # process noise from random acceleration
    R = np.array([[r]])
    x = np.array([z[0], 0.0])
    P = np.diag([r, 100.0])
    out = np.empty((len(z), 2))
    for i, zk in enumerate(z):
        x = F @ x                                 # predict
        P = F @ P @ F.T + Q
        y = zk - (H @ x)[0]                       # innovation: measurement minus prediction
        S = (H @ P @ H.T + R)[0, 0]
        K = (P @ H.T / S).ravel()                 # Kalman gain, one number per state
        x = x + K * y                             # update
        P = (np.eye(2) - np.outer(K, H)) @ P
        out[i] = x
    return out

r_arm = 0.05**2 + (1 / counts_per_deg) ** 2 / 12  # noise + quantisation variance
for q in (100.0, 1000.0, 10000.0, 100000.0, 1000000.0):
    states = kalman_cv(measured, dt_arm, q=q, r=r_arm)
    v_rmse = float(np.sqrt(np.mean((states[:, 1] - speed) ** 2)))
    print(f"kalman CV q={q:<8} speed RMSE {v_rmse:.2f} deg/s")
```

The speed errors on our run:

* q = 100: 6.42 deg/s (too stiff: the filter refuses to believe the arm is speeding up)
* q = 1,000: 3.61 deg/s
* q = 10,000: 2.06 deg/s
* q = 100,000: **1.75 deg/s** (the best, more than four times better than differencing)
* q = 1,000,000: 3.38 deg/s (too loose: noise leaks back in)

Notice the r value: quantisation behaves like extra noise with a variance of one step squared divided by 12. And notice the sweep across powers of ten. Start q from the physics, then sweep it on a recording where you know the truth, just as we did here.

## Step Seven: Offline Zero-Lag Filtering

Everything so far runs in **real time**: each output uses only the present and the past. After the session, when the engineers study the data in the garage, you have the whole recording, and you can use the future too. That removes lag completely.

```python
from scipy.signal import butter, filtfilt, savgol_filter

clean_offline, _ = hampel(df["raw"], center=True)
b, a = butter(2, 5, fs=fs)                        # 2nd-order low-pass, 5 Hz cut-off
df["filtfilt"] = filtfilt(b, a, clean_offline.to_numpy())
df["savgol"] = savgol_filter(clean_offline.to_numpy(), window_length=31, polyorder=2)
report("filtfilt 5 Hz", df["filtfilt"])
report("savitzky-golay 31/2", df["savgol"])
```

* **`filtfilt`** runs a filter forwards and then backwards, so the delays cancel. Result: RMSE 1.65 km/h, noise left 1.21, lag 0.
* **Savitzky-Golay** fits a small polynomial to each window and keeps its centre value, which preserves the shape of peaks and corners better than a plain average. Result: RMSE 1.56 km/h, noise left 1.12, lag 0.

These are the best numbers in the guide, and you cannot have them on the car. They need samples from the future. Use them for analysis, labelling and training data, never inside a live control loop.

### A Warning About Starting a Filter Cold

If you run the same Butterworth filter one way only, in real time, initialise it properly:

```python
from scipy.signal import lfilter, lfilter_zi

x = df["clean"].to_numpy()
y_cold = lfilter(b, a, x)                                  # starts from zero
y_warm, _ = lfilter(b, a, x, zi=lfilter_zi(b, a) * x[0])  # starts settled at the first value
report("butterworth cold start", y_cold)
report("butterworth warm start", y_warm)
```

The cold start believes the car began at 0 km/h and climbs to 250, which gives an RMSE of 16.54 km/h. The warm start gives 3.35. Same filter, one line of difference.

## Step Eight: Measure the Result Before You Ship It

On simulated data you have the truth, so RMSE and lag are easy. On real data, use these tricks:

* **Record a stationary period.** Log the sensor while nothing moves. The variance gives you r, and anything left after filtering is noise you did not remove.
* **Use a better reference.** Compare against a higher-grade sensor for one test session, or against GPS speed on a straight.
* **Measure lag with a step.** Make a sharp, known change (a tap, a brake application, a commanded move) and count the samples until the filtered signal reaches half the step.
* **Overlay raw and filtered.** Plot both on the same chart for the fastest event in your data. If the filtered line rounds off a corner the raw data clearly has, you are over-smoothing.

Report both numbers every time. A filter with a great noise score and an unknown lag is a filter you do not understand yet.

## Choosing a Filter: A Simple Flowchart

```text
Do you have spikes or dropouts?
├── Yes → Hampel or rolling median first, then continue
└── No  → continue

Do you need the result in real time?
├── No (analysis, training data) → filtfilt or Savitzky-Golay (zero lag)
└── Yes → How much delay can the system accept?
          ├── Very little → light exponential smoothing (alpha 0.3 to 0.5)
          └── Some → exponential smoothing or a 1-D Kalman filter, alpha chosen from the lag budget

Do you need a quantity you do not measure (speed from position)?
└── Yes → a constant-velocity Kalman filter, q tuned on data with a known truth
```

## Common Mistakes and How to Avoid Them

* **Filtering before resampling.** Every filter here assumes evenly spaced samples. If your timestamps jitter or have gaps, resample to a regular grid first. When you reduce the sample rate, low-pass filter before you throw samples away, or use `scipy.signal.decimate`, which does both.
* **Unit mistakes.** r must be in the units of the measurement squared. If the sensor gives metres per second and your r came from km/h, your filter will trust the wrong thing by a factor of about 13.
* **Over-smoothing that hides a real event.** A wheel that really does lock for 30 milliseconds is a real event. A 40-sample moving average will nearly erase it. Check your fastest real events after filtering, not only the quiet parts.
* **Using centred windows in real time.** `center=True`, `filtfilt` and Savitzky-Golay look into the future. Models trained on them and deployed on real-time data will perform worse than you expect.
* **Averaging spikes.** A moving average turns one 400 km/h spike into ten wrong samples. Remove spikes first.
* **Tuning on the plot that looks nicest.** The smoothest line is rarely the most correct one. Tune on RMSE and lag.

## Checklist Before You Deploy a Filter

* [ ] Samples are evenly spaced, in known units, with gaps handled.
* [ ] Spikes are removed by a median-based step and counted.
* [ ] The filter uses only past samples if it runs live.
* [ ] The filter starts warm, not from zero.
* [ ] Measurement noise r comes from a stationary recording.
* [ ] RMSE and lag are measured on a signal with a known truth or a step test.
* [ ] The lag fits the system's budget in milliseconds, not only in samples.
* [ ] The fastest real event in your data survives filtering.

## Key Takeaways

* Clean in two stages: remove spikes with a median, then smooth the remaining noise.
* Every real-time filter trades noise for lag. A trailing moving average of N samples is late by (N − 1) / 2 samples; exponential smoothing by (1 − alpha) / alpha.
* A 1-D Kalman filter with fixed settings settles into exponential smoothing, with alpha set by the ratio of q to r.
* A two-state Kalman filter estimates speed from position far better than differencing: 1.75 against 7.49 degrees per second in our example.
* Zero-lag filters like `filtfilt` and Savitzky-Golay are the best choice offline and the wrong choice live.

## Next Steps

Take one real log from your own sensors, run the scoring functions on a stationary stretch and on your fastest event, and fill in a table like the one in Step Four. Then read the SciPy pages for [filtfilt](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.filtfilt.html) and [savgol_filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html), and the pandas guide to [windowing operations](https://pandas.pydata.org/docs/user_guide/window.html).

Piano piano si va lontano: slowly, slowly, you go far. Good filtering is like that. Measure first, then smooth only as much as the machine can afford.
