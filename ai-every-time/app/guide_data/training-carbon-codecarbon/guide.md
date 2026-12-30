## Introduction: What Did That Training Run Actually Cost the Planet?

You trained a model last week. You know its accuracy to three decimals, its loss curve, its batch size and its learning rate. Do you know how many kilowatt-hours it used? Do you know whether those kilowatt-hours came from hydropower or from coal? Most teams do not, and when someone asks, they guess.

Guessing is not good enough any more. Customers, funders and journals increasingly ask for the energy and emissions of AI work, and internal sustainability reports want numbers that can be checked. The good news is that measuring a training run is not hard. A small open-source Python library called **CodeCarbon** samples the power of your CPU, GPU and RAM while your code runs, adds it up to energy, and multiplies that energy by the carbon intensity of the electricity where you ran it.

The less comfortable news is that the number it gives you is an estimate, built on several assumptions you should understand before you put it in a report. So this guide does two things. First, it shows you how to measure: install CodeCarbon, wrap a training run, read `emissions.csv`, compare regions and times, and check the estimate against `nvidia-smi`. Second, it asks the harder questions: how sure are you, what does the number leave out, and what may you honestly claim? A measurement you cannot explain is not much better than a guess.

## Who This Guide Is for and Prerequisites

This guide is for machine learning engineers, data scientists and researchers who train or fine-tune models, and for the technical leads who have to report on that work. It also suits anyone writing the "compute and environmental impact" paragraph of a paper or model card.

You should be comfortable with Python and a training loop in Keras or PyTorch, and with a terminal. A machine with an NVIDIA GPU makes the GPU sections meaningful, but you can follow every step on a laptop CPU first. The examples were checked with **CodeCarbon 3.3.3**, the current release in December 2026.

By the end you will have a measured training run, a comparison across two grids, a sanity check against an independent power reading, a short list of ways to use less energy, and a reporting template you can paste into a paper or model card.

## Core Concepts: Power, Energy, Intensity

Before installing anything, let us make sure the words are clear. Three quantities matter, and mixing them up is the most common error in AI carbon reporting.

| Quantity | Unit | What it means | Example |
|---|---|---|---|
| Power | watts (W) | How fast energy is used at one moment | A GPU drawing 280 W |
| Energy | kilowatt-hours (kWh) | Power added up over time | 345 W for 6 hours = 2.07 kWh |
| Carbon intensity | g CO2e per kWh | Emissions caused by producing one kWh on a given grid | Sweden about 35, Poland about 589 |
| Emissions | kg CO2e | Energy times carbon intensity | 2.07 kWh x 35.26 g/kWh = 73 g |

**CO2e** means carbon dioxide equivalent: other greenhouse gases are converted to the amount of CO2 with the same warming effect.

The whole method fits in one line:

```
emissions = sum over intervals of (power x time x PUE) x carbon intensity
```

**PUE** (power usage effectiveness) is the data centre's overhead for cooling and power delivery. A PUE of 1.2 means every kWh your hardware uses costs 1.2 kWh at the meter. CodeCarbon's default is 1.0, which means "ignore the building". Is that right for your setup? Usually not, which is why we will come back to it.

### How CodeCarbon Estimates Each Part

Ask yourself, for each component: is this a measurement or a model? The answer changes how much you can trust it.

| Component | How CodeCarbon gets it | Measurement or model? |
|---|---|---|
| NVIDIA GPU | Reads the driver's energy counter or power reading through NVML | Measurement |
| AMD GPU | Reads power through AMD SMI (the `amdsmi` library), if installed | Measurement |
| CPU on Linux (Intel, AMD) | Reads RAPL energy counters if the files are readable | Measurement |
| CPU without counters | `cpu_load` mode: the chip's TDP scaled by CPU load | Model |
| CPU not in its TDP list | A default of 4 W per CPU thread | Rough model |
| RAM | Estimated from installed memory, about 5 W per DIMM on x86, minimum 10 W | Model |
| Carbon intensity | Cloud region table, live grid data if you give a token, else country averages | Lookup |

Power is sampled every `measure_power_secs` seconds (15 by default) and multiplied by the time between samples. Two more details matter later:

→ **Tracking mode.** The default, `machine`, measures the whole machine. `process` estimates your process's share of CPU and RAM, but the GPU is always counted machine-wide.

→ **Silent fallbacks.** If no counter or live data is available, CodeCarbon falls back to a model or an average without stopping. The CSV records the country, but not which level of the intensity lookup answered. You have to check.

For the details, read the official [methodology page](https://docs.codecarbon.io/latest/explanation/methodology/). It is unusually honest about which constants are uncited.

## Step 1: Install CodeCarbon and Check What It Can See

Create a fresh environment and install the library:

```bash
python -m venv .venv
source .venv/bin/activate
pip install codecarbon
codecarbon --version
codecarbon detect
```

`codecarbon detect` prints the hardware it found and, more importantly, the method it will use for each part. On a cloud virtual machine you may see:

```
RAM Tracking Method: RAM power estimation model
CPU Tracking Method: cpu_load
GPU Tracking Method: Unspecified
```

Read this before you trust a single number. `cpu_load` means no RAPL counters, so CPU power is modelled, not measured. On a GPU machine you want to see the GPU detected through NVML. If it is not, GPU energy is simply not counted, and your total will be far too low.

If you own the Linux machine and RAPL files exist but are not readable, the documentation has a how-to for enabling them. Do not run your training as root just to read counters.

## Step 2: Wrap a Training Run

CodeCarbon gives you three ways to wrap code. Which one fits depends on how your training is structured. One trap first: the folder you pass as `output_dir` must already exist, or the tracker stops with `OSError: Folder 'runs' doesn't exist !`. Create it once with `mkdir -p runs`.

### The decorator, for a training function

```python
from codecarbon import track_emissions

@track_emissions(
    project_name="flower-classifier",
    offline=True,
    country_iso_code="SWE",     # where the machine is
    measure_power_secs=15,
    output_dir="runs",
)
def train():
    model.fit(train_ds, validation_data=val_ds, epochs=20)

train()
```

### The context manager, for a block of code

```python
from codecarbon import OfflineEmissionsTracker

with OfflineEmissionsTracker(
    project_name="flower-classifier",
    country_iso_code="SWE",
    pue=1.2,                    # your data centre's figure, if you know it
    output_dir="runs",
) as tracker:
    history = model.fit(train_ds, validation_data=val_ds, epochs=20)

data = tracker.final_emissions_data
print(f"{data.energy_consumed:.3f} kWh, {data.emissions:.3f} kg CO2e")
```

### Start and stop, with tasks inside

When one script loads data, trains and evaluates, measure the parts separately with tasks:

```python
from codecarbon import OfflineEmissionsTracker

tracker = OfflineEmissionsTracker(project_name="flower-classifier",
                                  country_iso_code="SWE", output_dir="runs")
tracker.start()
try:
    tracker.start_task("load data")
    train_ds, val_ds = load_data()
    load = tracker.stop_task()

    tracker.start_task("train")
    model.fit(train_ds, validation_data=val_ds, epochs=20)
    train_part = tracker.stop_task()
finally:
    tracker.stop()

print(load.energy_consumed, train_part.energy_consumed)
```

Task results are not written to the CSV by default, so keep the returned objects. Notice the `try` and `finally`: if training crashes at epoch 14, you still want the energy of those 14 epochs. Crashed runs used real electricity too.

### Or wrap any command

If you would rather not touch the code, the command-line tool wraps a whole script:

```bash
codecarbon monitor --no-api --offline --country-iso-code SWE \
  --project-name flower-classifier -- python train.py
```

Why `offline`? The online tracker looks up your location over the internet, and on a cloud machine or behind a VPN that can be wrong. Telling it the country yourself is more honest, and it keeps your data on your machine.

## Step 3: Read emissions.csv

Every tracked run appends one row to `emissions.csv` in the output directory. The columns you need:

| Column | Unit | Meaning |
|---|---|---|
| `duration` | seconds | Wall-clock time tracked |
| `cpu_power`, `gpu_power`, `ram_power` | W | Mean power of each part |
| `cpu_energy`, `gpu_energy`, `ram_energy` | kWh | Energy of each part, PUE already applied |
| `energy_consumed` | kWh | Sum of the three |
| `emissions` | kg CO2e | Energy times intensity |
| `country_iso_code`, `cloud_region` | text | Where CodeCarbon thinks you ran |
| `tracking_mode`, `pue` | text, number | Settings used |
| `codecarbon_version` | text | Keep this for your report |

Load it and look at the parts, not just the total:

```python
import pandas as pd

df = pd.read_csv("runs/emissions.csv")
df["hours"] = df["duration"] / 3600
df["g_per_kwh"] = df["emissions"] * 1000 / df["energy_consumed"]
df["gpu_share"] = df["gpu_energy"] / df["energy_consumed"]

cols = ["project_name", "hours", "energy_consumed", "emissions",
        "gpu_share", "g_per_kwh", "country_iso_code", "pue"]
print(df[cols].round(3).to_string(index=False))
```

The `g_per_kwh` column is a quiet but useful check: it shows the carbon intensity that was actually applied. If you ran in Stockholm and it says 475, CodeCarbon could not find your location and used the world average.

Three questions to ask of every row:

1. Is `gpu_share` plausible? On a GPU training job it is usually most of the energy. If it is zero, the GPU was not tracked.
2. Is `ram_power` a round number like 10 or 20 W? Then it is the model, not a measurement.
3. Does the duration match your training time? A tracker started too early also counts data downloads and idle time.

## Step 4: Compare the Same Job on Two Grids

Here is where the numbers start to teach you something. Take a worked example: a fine-tuning job that runs for **6 hours** with a mean draw of **280 W** on the GPU, **45 W** on the CPU and **20 W** for RAM. That is 345 W, or **2.07 kWh**, before any PUE.

Now run the same energy through two grids, using the 2025 country averages bundled with CodeCarbon 3.3.3:

| Grid | Intensity (g CO2e/kWh) | Emissions for 2.07 kWh |
|---|---|---|
| Sweden | 35.26 | 73 g |
| France | 41.44 | 86 g |
| Germany | 329.65 | 682 g |
| Poland | 588.6 | 1.22 kg |
| India | 670.13 | 1.39 kg |

Same code, same GPU, same energy, and an almost seventeen-fold difference between Sweden and Poland. Location often matters more than any code optimisation you can make. Reproduce it in your own runs by changing only the country:

```python
from codecarbon import OfflineEmissionsTracker

for country in ["SWE", "POL"]:
    with OfflineEmissionsTracker(project_name=f"grid-{country}",
                                 country_iso_code=country,
                                 output_dir="runs") as t:
        train_small_model()      # the same short job each time
    d = t.final_emissions_data
    print(country, round(d.energy_consumed, 4), "kWh",
          round(d.emissions * 1000, 1), "g CO2e")
```

On a cloud machine, you can give the provider and region instead, for example `cloud_provider="gcp", cloud_region="europe-north1"`. Be careful here: in 3.3.3 the bundled region table covers Google Cloud regions only. Passing `cloud_provider="aws", cloud_region="eu-north-1"` logs an error and falls back to the world average of 475 g/kWh. For other providers, give the country of the data centre instead.

But wait. Does changing a parameter change the real emissions? No. It only changes the label on the same electricity. To compare grids honestly, the job has to actually run there, and you should report where it ran, not where you wish it had.

### What about the time of day?

Grid intensity changes hour by hour as wind, sun and demand change. Offline country averages are yearly figures, so they cannot see this. You have two options:

→ Use live data: pass an Electricity Maps token (`electricitymaps_api_token`) to the online tracker. Check the provider's current plans and terms first.

→ Look up hourly intensity from your grid operator, then set it yourself for each run:

```python
with OfflineEmissionsTracker(project_name="night-run",
                             country_iso_code="DEU",
                             force_carbon_intensity_g_co2e_kwh=210) as t:
    train_small_model()
```

Suppose your operator's data showed 210 g/kWh at 3 a.m. and 420 g/kWh at 6 p.m. on the day you ran. Moving the same 2.07 kWh job to the night would halve its emissions. Shifting flexible jobs in time, such as sweeps or nightly retraining, is one of the cheapest reductions there is. Record the source of any intensity you force, and the hour it applies to.

## Step 5: Check the Estimate Against nvidia-smi

How do you know CodeCarbon read the GPU correctly? Measure it a second way and compare. Before training, start a power log in a second terminal:

```bash
nvidia-smi --query-gpu=timestamp,index,power.draw \
  --format=csv,noheader,nounits -l 1 > gpu_power.csv
```

Stop it with Ctrl+C when training ends, then integrate the readings:

```python
import pandas as pd

log = pd.read_csv("gpu_power.csv", names=["time", "gpu", "watts"],
                  skipinitialspace=True)
log["time"] = pd.to_datetime(log["time"])
log = log.sort_values(["gpu", "time"])
log["dt_h"] = log.groupby("gpu")["time"].diff().dt.total_seconds() / 3600
smi_kwh = (log["watts"] * log["dt_h"]).sum() / 1000

cc = pd.read_csv("runs/emissions.csv").iloc[-1]
gpu_kwh = cc["gpu_energy"] / cc["pue"]          # remove PUE before comparing
print(f"nvidia-smi {smi_kwh:.3f} kWh, CodeCarbon {gpu_kwh:.3f} kWh, "
      f"difference {100 * (gpu_kwh - smi_kwh) / smi_kwh:+.1f} %")
```

Both tools get their numbers from the NVIDIA driver (CodeCarbon from its energy counter where the GPU has one, `nvidia-smi` from its power readings), so they should agree within a few per cent if the time windows match. A large gap usually means one of these:

| Symptom | Likely cause | Fix |
|---|---|---|
| CodeCarbon much lower | GPU not detected, or tracking stopped early | Check `codecarbon detect`; wrap the whole run |
| CodeCarbon higher | Other jobs on the same GPU, or PUE not removed | Use a dedicated GPU; divide by `pue` |
| Gap on short runs only | Too few samples at 15 s intervals | Lower `measure_power_secs` or test on longer runs |
| Both look low | The sensor sees only the card, not the host | Expected: CPU, RAM and PUE are separate |

Remember what neither tool sees: fans, networking, storage and the building. That is what PUE is for, and why a report should state the PUE used.

## Step 6: Use Less Energy

Now that you can measure, you can compare. Which change saves the most for your job? Measure before and after, one change at a time.

| Change | Why it saves energy | Watch out for |
|---|---|---|
| Smaller model or pretrained base | Fewer operations per step | Check the accuracy you actually need |
| Early stopping | Stops when validation stops improving | Set patience sensibly; keep best weights |
| Mixed precision | Faster steps on GPUs with tensor cores | Check for numerical problems in the loss |
| Fewer, smarter sweeps | Trials are often most of the energy | Random or Bayesian search, small budgets |
| Fix the input pipeline | An idle GPU still draws power | Profile data loading first |
| Run where and when the grid is clean | Lower intensity, same energy | Report the real location and time |

In Keras, the first three are a few lines each:

```python
import keras

keras.mixed_precision.set_global_policy("mixed_float16")

early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                      restore_best_weights=True)
model.fit(train_ds, validation_data=val_ds, epochs=50, callbacks=[early])
```

For sweeps, measure each trial as a task so you can see the cost of the search itself:

```python
tracker.start()
for i, lr in enumerate([1e-3, 3e-4, 1e-4]):
    tracker.start_task(f"trial-{i}-lr-{lr}")
    score = train_and_score(lr)
    t = tracker.stop_task()
    print(lr, score, round(t.energy_consumed, 4), "kWh")
tracker.stop()
```

Ask yourself honestly: how many of the trials changed the decision? If the answer is "two out of forty", the next sweep can be much smaller.

One caution. Efficiency gains invite more use. If mixed precision halves the cost of a run and you then run twice as many, total emissions are unchanged. Track the total for the project, not only the cost per run.

## Step 7: Report It Honestly

A number without its method is not a result. Use this template in a paper, a model card or an internal report:

```
Compute and emissions
- Hardware: 1 x [GPU model], [CPU model], [RAM] GB
- Training time: [hours] hours wall-clock ([number] runs including sweeps and failed runs)
- Energy: [kWh] kWh measured with CodeCarbon [version]
  (GPU via NVML; CPU via [RAPL / cpu_load model]; RAM estimated)
- PUE applied: [value] (source: [provider figure / assumed])
- Location: [country / cloud region], [dates of runs]
- Carbon intensity: [g CO2e/kWh] ([country average year / hourly operator data])
- Emissions: [kg] kg CO2e, location-based
- Cross-check: GPU energy within [x] % of nvidia-smi
- Uncertainty: CPU and RAM are modelled; intensity is an average; the figure
  excludes hardware manufacturing, data storage, networking and inference.
```

Filled in for the worked example, the key line might read: "2.48 kWh (PUE 1.2) in Sweden, 88 g CO2e location-based, using CodeCarbon 3.3.3 country averages for 2025."

### What not to claim

→ **Do not claim precision you do not have.** "0.08734 kg" suggests five significant figures. "About 90 g" is more honest.

→ **Do not call a run "carbon neutral" or "zero emissions"** because of offsets or green tariffs. Report the location-based figure, and describe any certificates separately.

→ **Do not report only the final run.** Sweeps, failed runs and debugging often use more energy than the run you published.

→ **Do not compare your number with another team's** unless the method, PUE and boundaries match.

→ **Do not present the training figure as the model's footprint.** A model served to many users can use far more energy in inference than it did in training.

## Common Mistakes and Troubleshooting

| Mistake | What happens | What to do |
|---|---|---|
| GPU not tracked | Energy far too low | Run `codecarbon detect`; check `gpu_energy` is not zero |
| Online location guess on a cloud VM | Wrong country, wrong intensity | Use offline mode with the real country or cloud region |
| `g_per_kwh` shows 475 | Location not found, world average used | Set `country_iso_code`; check the region is in the table |
| Default PUE of 1.0 left unexamined | Building overhead ignored | Use your provider's figure or state that it is excluded |
| Multiplying the CSV energy by PUE again | Double counting | Component energies already include PUE |
| Tracking several jobs on one GPU machine | Each job gets the whole machine | Pass `gpu_ids` for your GPUs and use `tracking_mode="process"`, or report the shared total |
| Very short test runs | One or two samples, noisy result | Measure runs of minutes, not seconds |
| Mixing kW and kWh | Nonsense totals | Power in W, energy in kWh, always |
| Summing rows of the live output file | Totals counted many times | Use the final row of each `run_id` |
| No record of version and settings | Result cannot be reproduced | Keep `emissions.csv` with the code |

## Action Checklist

- [ ] Install CodeCarbon in your training environment and run `codecarbon detect`.
- [ ] Confirm the GPU is tracked through NVML and note whether the CPU uses RAPL or a model.
- [ ] Wrap your training with the decorator, context manager or `codecarbon monitor`.
- [ ] Use offline mode with the real country or cloud region, and set `output_dir`.
- [ ] Set a PUE from your provider, or write down that you used 1.0.
- [ ] Read `emissions.csv`: check `gpu_share`, `g_per_kwh` and duration.
- [ ] Cross-check GPU energy against an `nvidia-smi` log once per hardware setup.
- [ ] Track sweeps and failed runs, not just the final run.
- [ ] Try one reduction (early stopping, mixed precision or a smaller sweep) and measure the difference.
- [ ] Fill in the reporting template, with uncertainty and exclusions.

## Key Takeaways

- Emissions are energy times carbon intensity; measure energy well, then choose intensity carefully.
- CodeCarbon measures NVIDIA GPUs and RAPL-enabled CPUs, but models RAM and often the CPU. Know which is which.
- The same 2.07 kWh job is 73 g CO2e in Sweden and 1.22 kg in Poland: where and when you train can matter more than how.
- An independent `nvidia-smi` log is a cheap way to catch a missing GPU or a mismatched time window.
- Honest reporting states method, location, PUE, uncertainty and boundaries, and never hides the sweeps.

## Wrapping Up and Next Steps

Measuring is not the goal. Measuring is what makes better choices visible. Start small this week: wrap your next training run, read the CSV, and ask whether the numbers make sense. Then add the `nvidia-smi` check, measure one sweep as tasks, and try one change to reduce energy. By the end of the month you will have a habit, a baseline and a reporting paragraph you can stand behind.

And when someone asks what your model cost the planet, you will not need to guess. You will be able to say what you measured, how, and how sure you are. Is there a better answer than that?
