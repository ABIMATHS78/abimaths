## Introduction: What Does "30% Coral Cover" Really Mean?

**Ia ora na! Let's dive in.** Imagine you swim a transect across the lagoon and photograph the reef every few metres, one square quadrat at a time. Back on land you have forty photos and one question from everyone who funds or cares about the reef: how much of it is live coral? Someone answers "about 30%". But how would you know? Did you trace every coral colony with a mouse? Did you guess by eye? And if next year's survey says 26%, has the reef really lost coral, or did you just look at different patches?

This guide shows the method reef scientists have used for decades to answer that question honestly: **random-point counting**. You drop random points on each photo, say what lies under each point, and the share of points on coral estimates the share of the reef covered by coral. Then we add a little AI: a small patch classifier, trained on your own labelled points, that can label new photos for you. Most importantly, we will put a margin of error on every number, so "30%" becomes "30%, give or take 4 points", and you will know which part of your survey that margin comes from.

## Who This Is For and What You Need

This is a beginner guide. You should be comfortable running a Python script and reading a pandas table, but you do not need any background in statistics, computer vision or marine biology. It suits students, volunteer reef monitors, park rangers and data scientists who have been handed a folder of reef photos.

Here is your checklist before we start:

* **Python 3.10 or newer** with `numpy`, `pandas`, `scipy`, `matplotlib` and `Pillow`. For the classifier step you also need `scikit-learn`, `torch` and `torchvision` (the CPU versions are fine).
* **A set of quadrat photos**, taken straight down, one quadrat per photo, with file names that record site, transect and photo number, such as `SITEA_T2_07.jpg`.
* **A spreadsheet program** or a text editor for the labelling sheet.
* **Labelling time:** about an hour for every 20 photos at 50 points each once you are practised; allow twice that for your first survey.

If you would rather use a ready-made tool, the same method is built into **CPCe** (Coral Point Count with Excel extensions, a desktop program from Nova Southeastern University's National Coral Reef Institute) and **CoralNet** ([coralnet.ucsd.edu](https://coralnet.ucsd.edu/)), a free web platform from UC San Diego where you upload photos, label random points and train an automatic classifier. Doing it yourself in Python first means you will understand exactly what those tools are doing.

## Why Random Points Estimate Cover

Before any code, a question for you: if 30% of a photo's area is live coral, and you throw one dart at a random spot on the photo, what is the chance the dart lands on coral?

It is 30%. Now throw 50 darts. On average 15 of them land on coral, and 15 out of 50 is 30%. That is the whole idea. Each random point is a tiny survey of one spot, and the proportion of points on a category is an **unbiased estimate** of the proportion of area covered by that category. You never need to trace an outline.

Two words in that sentence carry all the weight:

* **Random.** The points must be placed by the computer, not by you. If you nudge a point onto the pretty coral head, your estimate drifts upwards.
* **Estimate.** Fifty darts will not land on coral exactly 15 times every time. Sometimes 11, sometimes 19. That wobble is sampling error, and we will measure it.

## Step 1: Drop 50 Random Points on Each Photo

We place points uniformly at random, keeping a small margin away from the edges where the quadrat frame and blurred corners sit. A fixed seed per photo means you get the same points every time you rerun the script, which matters when two people label the same photo.

```python
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw

def random_points(width, height, n=50, margin=0.05, seed=None):
    """n random (x, y) pixel positions, at least `margin` from each edge."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(margin * width, (1 - margin) * width, n)
    ys = rng.uniform(margin * height, (1 - margin) * height, n)
    return np.round(xs).astype(int), np.round(ys).astype(int)

rows = []
out = Path("overlays")
out.mkdir(exist_ok=True)
for i, path in enumerate(sorted(Path("photos").glob("*.jpg"))):
    img = Image.open(path).convert("RGB")
    xs, ys = random_points(*img.size, n=50, seed=1000 + i)
    draw = ImageDraw.Draw(img)
    for k, (x, y) in enumerate(zip(xs, ys), start=1):
        draw.ellipse([x - 12, y - 12, x + 12, y + 12], outline="yellow", width=4)
        draw.text((x + 15, y - 15), str(k), fill="yellow")
        rows.append({"photo": path.stem, "point": k, "x": x, "y": y, "label": ""})
    img.save(out / f"{path.stem}_points.jpg", quality=90)

pd.DataFrame(rows).to_csv("labelling_sheet.csv", index=False)
```

Open one overlay. Do the points look evenly spread? Purely random points sometimes clump and leave gaps. If that bothers you, use **stratified random** points instead: split the photo into a 10 by 5 grid and place one random point inside each cell. It is still random, but spread more evenly, and CPCe and CoralNet both offer it.

## Step 2: Build a Labelling Sheet with Clear Categories

Your sheet now has one row per point, with an empty `label` column. Before anyone fills it in, agree on the categories and write down a rule for each. For a first survey keep it short:

| Code | Category | Rule for the labeller |
|---|---|---|
| `live_coral` | Live coral | Living tissue with normal colour under the point |
| `bleached` | Bleached coral | Living coral that is white or very pale, skeleton still intact |
| `algae` | Algae | Turf, macroalgae or coralline algae, including dead coral covered in turf |
| `sand` | Sand and rubble | Loose sediment or broken coral pieces |
| `other` | Other | Anything else, plus points you cannot see clearly |

Label only what sits **directly under the centre of the point**, not what is nearby. Ask yourself: if the point falls on the edge between a coral and the sand, which one is it really on? Zoom in and decide by the centre pixel, then move on. And what about a dead coral covered in fuzzy turf? Your rule says algae, so it is algae, every time, for every labeller.

A sheet in progress looks like this:

| photo | point | x | y | label |
|---|---|---|---|---|
| SITEA_T1_01 | 1 | 2043 | 1293 | live_coral |
| SITEA_T1_01 | 2 | 3622 | 2385 | sand |
| SITEA_T1_01 | 3 | 719 | 1255 | algae |

Two habits make labels trustworthy. First, have a second person relabel about one photo in ten and compare: where you disagree, sharpen the rule. Second, never look at last year's numbers while labelling this year's photos.

## Step 3: Compute Cover per Photo

Cover per photo is simply the share of that photo's points in each category. The site and transect come from the file name.

```python
sheet = pd.read_csv("labelling_sheet.csv")
sheet[["site", "transect", "n"]] = sheet["photo"].str.split("_", expand=True)

per_photo = (sheet.groupby(["site", "transect", "photo"])["label"]
                  .value_counts(normalize=True)
                  .unstack(fill_value=0) * 100)
print(per_photo.round(1).head(3))
```

On a practice survey made up for this guide, the first three photos at site A gave:

| photo | live_coral | bleached | algae | sand | other |
|---|---|---|---|---|---|
| SITEA_T1_01 | 40.0 | 12.0 | 8.0 | 36.0 | 4.0 |
| SITEA_T1_02 | 26.0 | 0.0 | 36.0 | 34.0 | 4.0 |
| SITEA_T1_03 | 38.0 | 0.0 | 26.0 | 18.0 | 18.0 |

Points with an empty label are left out of these shares, so finish labelling a photo before you trust its row.

Look how much the photos differ: 40%, 26%, 38% live coral, all on the same transect. Is that the points wobbling, or is the reef itself patchy? Both, and the next two steps separate them.

## Step 4: How Wrong Can One Photo Be?

With n points and a true cover p, the number of coral points follows a binomial distribution. An approximate 95% margin of error for one photo is:

```
margin = 1.96 × √( p × (1 − p) / n )
```

Here is what that gives, in percentage points:

| Points per photo | Cover 10% | Cover 30% | Cover 50% |
|---|---|---|---|
| 10 | ±18.6 | ±28.4 | ±31.0 |
| 25 | ±11.8 | ±18.0 | ±19.6 |
| 50 | ±8.3 | ±12.7 | ±13.9 |
| 100 | ±5.9 | ±9.0 | ±9.8 |
| 200 | ±4.2 | ±6.4 | ±6.9 |

So a single photo scored with 50 points and showing 30% coral could truly be anywhere from about 17% to 43%. That sounds terrible. Should you score 200 points per photo? Hold that thought, because a single photo is not what you report.

## Step 5: Cover per Site with a Confidence Interval

A site estimate is the **mean of the photo covers**, and its margin of error comes from how much the photos vary around that mean. The photo, not the point, is your unit of replication: the points inside one photo all describe the same square metre of reef.

```python
from scipy import stats

def site_cover(per_photo, category="live_coral"):
    rows = []
    for site, g in per_photo.groupby(level="site"):
        x = g[category]
        n = len(x)
        mean = x.mean()
        se = x.std(ddof=1) / np.sqrt(n)
        t = stats.t.ppf(0.975, n - 1)
        rows.append({"site": site, "photos": n, "mean_cover": round(mean, 1),
                     "ci_low": round(mean - t * se, 1),
                     "ci_high": round(mean + t * se, 1)})
    return pd.DataFrame(rows)

print(site_cover(per_photo))
```

On the practice survey, with 20 photos per site and 50 points per photo:

| site | photos | mean_cover | ci_low | ci_high |
|---|---|---|---|---|
| SITEA | 20 | 31.7 | 28.2 | 35.2 |
| SITEB | 20 | 18.1 | 13.5 | 22.7 |

Now the honest sentence is: "Live coral cover at site A was 31.7% (95% CI 28.2 to 35.2%)." Notice the interval already includes the point-counting wobble, because each photo's cover carries it, and it includes the reef's patchiness, because the photos differ. One calculation, both sources.

For the full picture, report every category's mean per site:

| site | live_coral | bleached | algae | sand | other |
|---|---|---|---|---|---|
| SITEA | 31.7 | 5.6 | 26.0 | 29.2 | 7.5 |
| SITEB | 18.1 | 1.8 | 47.3 | 26.4 | 6.4 |

What would you ask next about site B? Algae is almost half the bottom there. Is that a change, or has it always been like that? Only a second survey can tell you, and Step 9 shows how to compare them fairly.

## Step 6: How Many Points and How Many Photos?

Here is the question from Step 4 again: more points per photo, or more photos? I simulated a patchy practice reef at about 30% live coral many times and measured the average 95% CI half-width for live coral cover at one site:

| Photos per site | 25 points | 50 points | 100 points |
|---|---|---|---|
| 10 | ±9.0 | ±7.8 | ±7.1 |
| 20 | ±6.0 | ±5.2 | ±4.7 |
| 40 | ±4.1 | ±3.6 | ±3.2 |

Compare 20 photos with 100 points against 40 photos with 50 points. Both mean 2,000 labelled points, the same labelling time. More points per photo gives ±4.7; more photos gives ±3.6. Why? Because the reef's patchiness from one square metre to the next is bigger than the counting wobble inside a photo, and only more photos average out patchiness.

The practical rules that follow:

* **Points:** somewhere between 25 and 50 per photo is usually enough for the common categories. Go higher only if you need a rare category, such as bleaching early in a heatwave.
* **Photos:** spend your extra effort here. Twenty or more per site is a sensible start; run the simulation with your own pilot data to check.
* **Pilot first:** label one site, compute the photo-to-photo spread, and size the rest of the survey from it.

## Step 7: Train a Simple Patch Classifier on Your Labelled Points

Labelling 50 points on 200 photos is 10,000 clicks. Could a model do most of them? CoralNet's approach is a good model to copy: cut a small square patch around each point (224 px by 224 px), turn it into a feature vector with a pretrained network, and train a light classifier on those vectors. CoralNet's own engine uses an EfficientNet-B0 feature extractor, retrained on millions of labelled reef patches, with a small neural network on top; its earlier version used logistic regression. We will use the ImageNet-pretrained EfficientNet-B0 that ships with torchvision and put logistic regression on top. It has never seen a reef, so expect it to be less accurate than CoralNet's, but it is free, runs on a laptop CPU and is a fair first try.

```python
import torch
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

weights = EfficientNet_B0_Weights.DEFAULT
net = efficientnet_b0(weights=weights)
net.classifier = torch.nn.Identity()      # keep the 1,280 features, drop the ImageNet head
net.eval()
prep = weights.transforms()

def patch_features(sheet, half=112):
    feats = []
    for photo, g in sheet.groupby("photo", sort=False):
        img = Image.open(f"photos/{photo}.jpg").convert("RGB")
        patches = [prep(img.crop((x - half, y - half, x + half, y + half)))
                   for x, y in zip(g["x"], g["y"])]
        with torch.no_grad():
            feats.append(net(torch.stack(patches)).numpy())
    return np.vstack(feats)

labelled = sheet.dropna(subset=["label"]).sort_values(["photo", "point"]).reset_index(drop=True)
X = patch_features(labelled)
y = labelled["label"].to_numpy()

split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
train_idx, test_idx = next(split.split(X, y, groups=labelled["photo"]))
clf = LogisticRegression(max_iter=2000, class_weight="balanced")
clf.fit(X[train_idx], y[train_idx])
labelled.loc[test_idx, "pred"] = clf.predict(X[test_idx])
```

Notice the split is **by photo**, not by point. Why does that matter? Points from the same photo share lighting, water colour and often the same coral colony. If some points of a photo are in training and others in testing, the model gets to peek, and its score looks better than it will be on next year's photos.

## Step 8: Compare the Model's Cover with Human Cover

Accuracy per point is not the number you report. Cover is. So compare cover estimates on the held-out photos:

```python
test = labelled.loc[test_idx]
human = test["label"].value_counts(normalize=True) * 100
model = test["pred"].value_counts(normalize=True) * 100
print(pd.DataFrame({"human": human, "model": model,
                    "difference": model - human}).round(1))
print(pd.crosstab(test["label"], test["pred"]))
```

To show how to read the output, here is a simulated run on 10 test photos (500 points) where the model agreed with people on 82% of points:

| category | human | model | difference |
|---|---|---|---|
| live_coral | 38.6 | 38.0 | −0.6 |
| bleached | 8.0 | 8.2 | +0.2 |
| algae | 23.6 | 25.4 | +1.8 |
| sand | 21.2 | 21.6 | +0.4 |
| other | 8.6 | 6.8 | −1.8 |

Wonderful, the cover is within two points everywhere. Or is it? Look at the confusion table for bleached coral: of 40 points people called bleached, the model got 24 right and called 13 live coral. Meanwhile it called 12 live-coral points bleached. The errors cancelled out on this set. In a heatwave year, when there is far more bleached coral, the same confusion would no longer balance, and the model would underestimate bleaching exactly when it matters most.

So the rules for using the model:

* Check every category's difference, not just overall accuracy.
* Keep labelling a random 10% of photos by hand every survey and repeat this comparison.
* For a rare or high-stakes category such as bleaching, have a person review every point the model marks as live or bleached coral.

## Step 9: Compare Two Survey Years Without Fooling Yourself

Say the same six permanent transects at site A were photographed in 2025 and 2026, ten photos each, 50 points per photo. The tempting move is to pool all 3,000 points per year and compare two proportions. On the practice data that says coral fell 4.2 points with a CI of −6.5 to −1.9: a clear loss.

But are 3,000 points really 3,000 independent pieces of evidence? No. The transects are the replicates. Average each transect per year and compare pairs. Here `per_photo_years` is the per-photo table from Step 3 built from both years' sheets, with a `year` column added to the index:

```python
tr = per_photo_years.groupby(["transect", "year"])["live_coral"].mean().unstack()
tr["diff"] = tr[2026] - tr[2025]
d = tr["diff"]
n = len(d)
mean, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
t = stats.t.ppf(0.975, n - 1)
print(tr.round(1))
print(f"change {mean:.1f} points, 95% CI {mean - t*se:.1f} to {mean + t*se:.1f}")
```

| transect | 2025 | 2026 | diff |
|---|---|---|---|
| T1 | 47.6 | 44.8 | −2.8 |
| T2 | 12.6 | 4.8 | −7.8 |
| T3 | 35.8 | 36.2 | +0.4 |
| T4 | 27.8 | 29.8 | +2.0 |
| T5 | 31.4 | 22.4 | −9.0 |
| T6 | 37.0 | 29.2 | −7.8 |

The paired answer is a change of −4.2 points, 95% CI −9.1 to +0.8. Same average, very different confidence. Four transects lost coral and two did not change much. Is that a decline? It may well be, but six transects cannot rule out no change. The honest report says so and recommends more transects next year.

Three more questions to ask before you write "the reef declined":

* Were the photos taken at the same places, at the same season, with similar water clarity?
* Did the same people label both years with the same category rules?
* If a model labelled one year and people labelled the other, did you check the model on that year's photos?

## Common Mistakes

* **Moving points by hand.** Choosing where points go, or "fixing" one that lands on a blurry patch, biases cover. Label unclear points `other` instead.
* **Treating points as replicates.** Pooling every point across photos makes intervals far too narrow. Use photos for a site estimate and transects or sites for comparisons.
* **Too many points, too few photos.** Extra points shrink the counting wobble but not the reef's patchiness.
* **Splitting the classifier's test set by point.** Points from one photo leak information. Split by photo, or better, by transect.
* **Reporting point accuracy only.** A model can be 82% accurate per point and still get one category's cover badly wrong in a different year. Compare cover per category.
* **Changing category rules between years.** If "dead coral with turf" was algae in 2025, it must be algae in 2026.
* **Hiding the uncertainty.** A cover number without a confidence interval invites people to read meaning into noise.

## Action Checklist

* Write a one-line rule for each of your five categories and share it with every labeller.
* Generate 50 random or stratified points per photo with a fixed seed, and save the overlays.
* Label one pilot site, have a second person relabel one photo in ten, and refine the rules.
* Compute cover per photo and per site, with a 95% confidence interval from the photo-to-photo spread.
* Use the pilot spread to decide how many photos each site needs.
* Train the patch classifier, split by photo, and compare cover per category against people.
* Keep hand-labelling a random 10% of photos every survey.
* Compare years with paired transects, and report the change with its interval.

## Key Takeaways

* The share of random points on a category is an unbiased estimate of that category's cover, as long as a computer places the points.
* One photo at 50 points carries a margin of about ±13 points at 30% cover; the site mean over many photos is far tighter.
* The photo is the unit for a site estimate and the transect or site is the unit for comparing years.
* More photos usually beat more points, because reef patchiness is the bigger source of error.
* A patch classifier built from pretrained features and logistic regression can label most points, but check its cover per category every survey, especially for bleaching.

## Wrapping Up

You now have the whole chain: random points, a labelling sheet, cover per photo, an honest interval per site, a model that saves you clicks, and a fair way to compare years. Start small: pick one site, label 20 photos, and write down your first cover estimate with its interval. Then ask yourself the question every good reef scientist asks next: if this number changes next year, how will I know whether it is the reef or my survey? Māuruuru for reading, and see you in the lagoon.
