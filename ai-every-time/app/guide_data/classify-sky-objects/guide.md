## Introduction: Three Kinds of Light in One Dark Sky

**On a clear night in the Atacama desert, every point of light looks the same to the naked eye.** Some of those points are stars in our own galaxy, a few hundred or a few thousand light-years away. Some are whole galaxies, billions of stars blurred into a smudge. And a tiny number are quasars: the blazing centres of distant galaxies, where gas falls into a supermassive black hole and shines so brightly that we see it across most of the universe.

Telling these three apart is one of the oldest sorting jobs in astronomy, and today it is done with machine learning. The surveys are simply too big for human eyes. The new Rubin Observatory in Chile is built to report millions of changes in the sky every night, and somebody, or something, has to decide what each object is.

That is why I love this problem for beginners. It is a real classification task with real data, it fits on a laptop, and it hides every classic lesson of machine learning inside it: how to build features, how to split data honestly, how to read a confusion matrix, what class imbalance does to your scores, and how a single column can make a model look brilliant while teaching it nothing useful.

In this guide you will build your first sky classifier from start to finish. You will download 30,000 objects from the **Sloan Digital Sky Survey (SDSS)** with one SQL query, turn their brightness in five colours into features, train a baseline and a random forest, and read what the confusion matrix is telling you. Every number below comes from running this code on the live SDSS archive in December 2026.

## Who This Guide Is for and What You Need

This guide is for beginners who can write a little Python: import a library, call a function, print a result. You do not need any astronomy. If you have seen a pandas DataFrame before, you are ready. If you have read a SQL `SELECT` before, even better, because we start with one.

By the end you will have:

* a CSV of real sky objects with their colours and true classes,
* a trained classifier with an honest test score,
* a confusion matrix you can explain to someone else,
* and a clear feeling for why "99% accurate" can be the wrong answer.

### What to Install

You need Python 3.12 or newer (the current scikit-learn release, 1.10, requires it). The results below were produced with scikit-learn 1.10 and pandas 3.0. No account or key is needed: the SDSS archive is open to everyone.

```bash
python -m venv sky-env
source sky-env/bin/activate      # on Windows: sky-env\Scripts\activate
pip install pandas scikit-learn matplotlib requests
```

A Jupyter notebook is the most comfortable place to run the steps, but a plain script works too. If you prefer astronomy tools, `pip install astroquery` gives you a second way to download the data, shown below.

## The Data: What the Survey Measured

SDSS has been mapping the sky since 2000 with a 2.5-metre telescope at Apache Point Observatory in New Mexico, and since 2017 also with the 2.5-metre du Pont Telescope at Las Campanas Observatory here in Chile. Its archive is public. The latest release at the time of writing is **Data Release 20 (DR20)**, published in July 2026, and its catalogue can be searched with SQL through a service called **SkyServer**.

Two kinds of measurement matter for us.

**Photometry** is a picture of the sky taken through five filters, named **u, g, r, i and z**. They run from ultraviolet (u) through green (g), red (r) and two near-infrared bands (i and z). For every object, the survey records how bright it looked through each filter.

**Spectroscopy** spreads an object's light into a rainbow and reads its fingerprint. From the spectrum, the pipeline decides the object's **class** (STAR, GALAXY or QSO, the survey's word for quasar) and measures its **redshift**: how much the light has been stretched by the expansion of the universe. Spectra are slow and expensive; pictures are cheap. That is the whole point of our project: **can we predict the class from the cheap pictures alone?**

### Magnitudes, the Backwards Unit

Astronomers measure brightness in **magnitudes**, and the scale runs backwards: a smaller number means a brighter object. A star of magnitude 15 is brighter than one of magnitude 20. Each step of 5 magnitudes is a factor of 100 in brightness. Do not worry about the maths; just remember that "bigger number, fainter object".

### The Columns We Will Download

| Column | What it means |
|---|---|
| `specobjid` | Unique ID of the spectrum |
| `class` | STAR, GALAXY or QSO, decided from the spectrum (our label) |
| `redshift` | How stretched the light is; near 0 for stars, larger for distant objects |
| `u`, `g`, `r`, `i`, `z` | Brightness in each filter, in magnitudes, corrected for dust in our own galaxy |

One trap is already waiting here. In the SDSS tables, the redshift column is called `z`, and so is the z-band magnitude. In the query below I rename them so that `redshift` and `z` can never be confused. Name clashes like this cause real bugs in real projects.

## Step 1: Download 30,000 Objects with One SQL Query

Here is the query. It joins the spectroscopic table (`SpecObj`) to the photometric table (`PhotoObj`) so that each row has a class, a redshift and five magnitudes.

```sql
SELECT TOP 30000
    s.specobjid,
    s.class,
    s.z       AS redshift,
    p.dered_u AS u,
    p.dered_g AS g,
    p.dered_r AS r,
    p.dered_i AS i,
    p.dered_z AS z
FROM SpecObj AS s
JOIN PhotoObj AS p ON s.bestobjid = p.objid
WHERE s.zWarning = 0
  AND p.clean = 1
  AND s.specobjid % 50 = 0
ORDER BY s.specobjid
```

What each line is doing:

* `dered_u` and friends are magnitudes already corrected for dust in the Milky Way, which reddens everything behind it.
* `zWarning = 0` keeps only spectra where the pipeline reported no problems with the redshift and class. We want clean labels.
* `clean = 1` keeps only objects with clean photometry (no saturated pixels, no edge-of-image problems).
* `specobjid % 50 = 0` keeps every fiftieth spectrum, a cheap way to take a smaller sample without asking the server to shuffle millions of rows.
* `ORDER BY` makes the result repeatable. Low IDs come from the older plates, so this sample leans towards the original SDSS spectra. That is fine for learning, and we will come back to what it means.

You can paste this into the SQL search page on the SkyServer website for DR20 and download the result as CSV. Or let Python do it through the SkyServer web service:

```python
import io
import requests
import pandas as pd

URL = "https://skyserver.sdss.org/dr20/SkyServerWS/SearchTools/SqlSearch"
query = open("sky_query.sql").read()   # the SQL above, saved to a file

resp = requests.get(URL, params={"cmd": query, "format": "csv"}, timeout=300)
resp.raise_for_status()

# The first line of the answer is "#Table1"; skip it.
df = pd.read_csv(io.StringIO(resp.text), skiprows=1)
df.to_csv("sky.csv", index=False)
print(len(df), "rows")
```

If you have astroquery installed, this does the same in two lines:

```python
from astroquery.sdss import SDSS
df = SDSS.query_sql(query, data_release=20).to_pandas()
```

A word on limits. The public SQL search is meant for quick queries: it has a time limit and a cap on the number of rows. For hundreds of thousands of objects, create a free account on **CasJobs**, the SDSS batch query service, and run your query there. Also, be kind to a shared, free service: download once, save the CSV, and work from your file.

## Step 2: Look Before You Learn

Never train a model on data you have not looked at. Load the file and ask three questions: how many rows, what do the labels look like, and are there strange values?

```python
import pandas as pd

df = pd.read_csv("sky.csv")
print(df["class"].value_counts())
print(df["class"].value_counts(normalize=True).round(3))
print(df[["u", "g", "r", "i", "z", "redshift"]].describe().round(2))
```

In my download the classes came out like this:

| Class | Objects | Share |
|---|---|---|
| GALAXY | 21,015 | 70.0% |
| STAR | 6,573 | 21.9% |
| QSO | 2,412 | 8.0% |

Look at that last row. **Quasars are only 8% of the data.** This is called **class imbalance**, and it will shape everything that follows. A lazy model that answers "galaxy" for every single object would already be 70% accurate, without learning anything at all.

There is a second, quieter lesson in this table. In the real sky, faint stars and galaxies vastly outnumber quasars. Our 8% is much higher than you would find by pointing a camera at random, because SDSS chose which objects got a spectrum, and it deliberately targeted quasars. **A spectroscopic catalogue is not the sky; it is the sky as the survey chose to measure it.** Remember this when you move a model to new data.

The `describe()` output also shows a maximum u magnitude of 27.8, far fainter than the other filters. Count them with `(df["u"] > 26).sum()`: about 140 objects have u above 26. Those objects were barely detected in the ultraviolet filter, so their u values are noisy. For a first project we keep them; in the exercises you can try removing them.

## Step 3: Turn Five Brightnesses into Colours

Here is the most important idea in this guide. A raw magnitude mostly tells you how **far away** or how **big** an object is. A nearby faint star and a distant bright quasar can have the same r magnitude. That makes raw magnitudes weak features.

What separates the three classes is **colour**: how the brightness changes from one filter to the next. In magnitudes, a colour is simply a subtraction. `u - g` compares ultraviolet to green; `g - r` compares green to red. Because both magnitudes are measured for the same object, distance cancels out, and what remains is the shape of the object's light.

```python
df["u_g"] = df["u"] - df["g"]
df["g_r"] = df["g"] - df["r"]
df["r_i"] = df["r"] - df["i"]
df["i_z"] = df["i"] - df["z"]

colours = ["u_g", "g_r", "r_i", "i_z"]
print(df.groupby("class")[colours + ["redshift"]].median().round(2))
```

My medians:

| Class | u-g | g-r | r-i | i-z | redshift |
|---|---|---|---|---|---|
| GALAXY | 1.73 | 0.89 | 0.42 | 0.31 | 0.12 |
| QSO | 0.22 | 0.14 | 0.15 | 0.05 | 1.20 |
| STAR | 1.43 | 0.66 | 0.25 | 0.13 | -0.00 |

Quasars stand out at once: a very small `u - g`. They are strangely bright in the ultraviolet compared with stars and galaxies, which is exactly how astronomers first hunted for them in photographs decades ago. Galaxies are the reddest. Stars sit in between, along a narrow band. (The star redshift prints as -0.00: a star moving towards us has a tiny negative redshift, and the median rounds to zero.)

Now draw it. The **colour-colour diagram** is the astronomer's favourite plot, and it shows you what the model will see:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 6))
for name, colour in [("GALAXY", "tab:orange"), ("STAR", "tab:blue"), ("QSO", "tab:purple")]:
    part = df[df["class"] == name]
    ax.scatter(part["u_g"], part["g_r"], s=2, alpha=0.3, c=colour, label=name)
ax.set_xlim(-0.5, 3.5)
ax.set_ylim(-0.5, 2.0)
ax.set_xlabel("u - g")
ax.set_ylabel("g - r")
ax.legend(markerscale=6)
plt.show()
```

You will see three clouds. Quasars huddle in the lower left. Stars trace a thin curving line, the **stellar locus**, from hot blue stars to cool red ones. Galaxies spread out to the upper right. Where the clouds overlap, the model will make its mistakes, and you can already guess which ones.

## Step 4: Split Honestly, Then Set a Baseline

A model must be judged on objects it has never seen. We keep a quarter of the data aside as a **test set** and do not touch it until the end.

Because quasars are rare, a plain random split could, by bad luck, put too few of them in the test set. A **stratified split** keeps the class shares the same in both parts.

At first, we leave redshift out. Redshift comes from the spectrum, and the whole point is to classify objects that do not have one yet. We will come back to it in Step 7.

```python
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier

features = colours + ["r"]          # four colours plus one brightness
X = df[features]
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Always 'GALAXY':", round(dummy.score(X_test, y_test), 3))
```

The dummy scores **0.701**. Write that number down. Any model you build has to beat it clearly, and accuracy alone can never tell you whether it does so for the right reasons.

### A First Real Model: Logistic Regression

Logistic regression draws straight boundaries between the classes. It is fast, simple and a good second baseline.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logreg.fit(X_train, y_train)
print(classification_report(y_test, logreg.predict(X_test), digits=3))
```

It reaches about **0.80 accuracy**, but look at the star row: **recall 0.27**. It finds barely a quarter of the stars. The stellar locus is a curved line running right through the galaxy cloud, and straight boundaries cannot follow a curve. The overall score hides a model that is nearly blind to one class.

## Step 5: A Random Forest

A **random forest** is a crowd of decision trees, each trained on a slightly different sample of the data, voting together. Trees cut the space into boxes, so a forest can follow curved, tangled boundaries. It needs no scaling and works well out of the box.

```python
from sklearn.ensemble import RandomForestClassifier

forest = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42
)
forest.fit(X_train, y_train)
pred = forest.predict(X_test)
print(classification_report(y_test, pred, digits=3))
```

My results on the 7,500 test objects:

| Class | Precision | Recall | Test objects |
|---|---|---|---|
| GALAXY | 0.975 | 0.979 | 5,254 |
| QSO | 0.933 | 0.905 | 603 |
| STAR | 0.941 | 0.940 | 1,643 |

Overall accuracy is **0.965**, from colours and one brightness only. What do precision and recall mean?

* **Precision** answers: when the model says "quasar", how often is it right? Here, 93% of the time.
* **Recall** answers: of all the real quasars, how many did the model find? Here, about 90%.

Which one matters depends on the job. If you are choosing targets for an expensive telescope, false alarms waste observing time, so you care about precision. If you are hunting for every rare object, missing one hurts, so you care about recall.

## Step 6: Read the Confusion Matrix

The classification report gives you averages. The **confusion matrix** shows you every single type of mistake. Rows are the true class, columns are what the model predicted.

```python
from sklearn.metrics import ConfusionMatrixDisplay

labels = ["GALAXY", "QSO", "STAR"]
ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=labels)
plt.show()
```

Mine:

| True \ Predicted | GALAXY | QSO | STAR |
|---|---|---|---|
| GALAXY | **5,143** | 27 | 84 |
| QSO | 45 | **546** | 12 |
| STAR | 86 | 12 | **1,545** |

Read it like a story, one row at a time.

1. **The diagonal is the good news.** 5,143 galaxies, 546 quasars and 1,545 stars were classified correctly.
2. **Stars and galaxies swap places most often**: 84 galaxies called stars, 86 stars called galaxies. Some compact galaxies really do look like stars in a picture, and some red stars have galaxy-like colours. These are the overlapping clouds from your diagram.
3. **45 quasars were called galaxies.** Nearby quasars sit inside a bright host galaxy that adds its own light, so their colours drift towards the galaxy cloud.
4. **Quasars and stars rarely mix** (12 each way) in this sample, though at some redshifts quasar colours do cross the stellar locus, and that is a classic problem for quasar hunters.

Divide each diagonal number by its row total and you get the recall from the table above: 546 out of 603 quasars is 0.905. Now you know where those numbers come from.

### Helping the Rare Class

Because quasars are rare, the forest sees few examples of them. You can tell it to treat each class as equally important with `class_weight="balanced"`:

```python
balanced = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=2, class_weight="balanced",
    n_jobs=-1, random_state=42
).fit(X_train, y_train)
print(classification_report(y_test, balanced.predict(X_test), digits=3))
```

In my run, quasar recall rose from 0.905 to **0.929**, and star recall from 0.940 to 0.960, while quasar precision fell from 0.933 to 0.874 and overall accuracy dipped from 0.965 to 0.959. That is the trade: you find more of the rare objects and accept more false alarms. Neither model is "right". The right one is the one that fits your goal. To compare models fairly when classes are imbalanced, look at **balanced accuracy** (`sklearn.metrics.balanced_accuracy_score`), the average of the recalls: 0.942 for the plain forest, 0.950 for the balanced one.

## Step 7: Add Redshift, and Watch the Model Cheat

Now let us do what so many beginners do on their first day: throw in every column we have. Add `redshift` to the features and train again.

```python
features_z = colours + ["r", "redshift"]
Xz_train, Xz_test, y_train, y_test = train_test_split(
    df[features_z], y, test_size=0.25, stratify=y, random_state=42
)
forest_z = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42
).fit(Xz_train, y_train)
pred_z = forest_z.predict(Xz_test)
print(classification_report(y_test, pred_z, digits=3))
print(dict(zip(features_z, forest_z.feature_importances_.round(2))))
```

Accuracy jumps to **0.993**. Star recall reaches 0.999. The feature importances tell you why: **redshift alone carries about 59% of the decision**. It looks wonderful. It is a trap.

To see the trap clearly, forget machine learning and write one rule by hand:

```python
import numpy as np

z = df["redshift"]
rule = np.where(z.abs() < 0.002, "STAR", np.where(z < 0.56, "GALAXY", "QSO"))
print("Hand rule accuracy:", round((rule == df["class"]).mean(), 3))
```

**This three-line rule is 98.0% accurate.** Stars are inside our galaxy, so their redshift is almost exactly zero. Most galaxies in the sample are relatively nearby, and most quasars are far away. The model is not learning what the objects look like. It is reading an answer the spectrum already gave.

Here is why that is cheating for our goal:

* **Redshift comes from the same spectrum that decided the class.** Measuring one gives you the other. It is like predicting whether a student passed an exam by looking at their exam score.
* **The objects we most want to classify have no spectrum.** A new survey photographs hundreds of millions of objects and can take spectra of only a small share. A model that needs redshift cannot run on those objects at all.
* **The shortcut breaks silently.** A model that leans on redshift will fail on faint, distant galaxies or nearby quasars, exactly the interesting cases.

This is a close cousin of **data leakage**: a feature that would not be available, or would not mean the same thing, at the moment you need the prediction. The test score looks perfect because the leak is present in the test set too.

Is redshift always forbidden? No. If your job is to check or clean the labels of objects that already have spectra, using redshift is perfectly fair. The question to ask of every feature is simple: **will I have this column, measured this way, when the model is used for real?** Answer it before you train, not after you celebrate.

## Common Mistakes to Avoid

* **Confusing the two z columns.** Rename redshift on the way in, as we did in the query.
* **Training on raw magnitudes only.** Colours carry the physics; magnitudes mostly carry distance.
* **Splitting without `stratify`.** With rare classes, your test set can end up with too few examples to measure anything.
* **Trusting accuracy alone.** Always compare against the dummy and read recall per class.
* **Tuning on the test set.** If you try many settings, use cross-validation on the training set and touch the test set once, at the end.
* **Forgetting the selection.** Your sample is the objects SDSS chose to observe; the class shares in the wider sky are different.

## Exercises

1. **Change the sample.** Replace `% 50` with `% 37` and change the last line to `ORDER BY s.specobjid DESC`, so you get the newest spectra instead of the oldest. When I tried it, quasars jumped from 8% to about 40% of the sample, because the later surveys targeted them heavily. Retrain: do your scores hold? Then train on the old sample and test on the new one.
2. **Remove the faint ultraviolet.** Drop objects with u above 25 and retrain. Which class benefits most?
3. **Try another model.** Replace the forest with `HistGradientBoostingClassifier` and compare balanced accuracy.
4. **Plot the mistakes.** Draw the colour-colour diagram again, showing only the misclassified test objects. Where do they sit?
5. **Find the faint end.** Split the test set into bright (r below 18) and faint (r of 18 and above) objects and compare recall. Which class suffers most as objects get fainter?

## Your Checklist

1. Install pandas, scikit-learn, matplotlib and requests in a fresh environment.
2. Run the SQL query and save `sky.csv`; rename the redshift column.
3. Count the classes and note how rare quasars are.
4. Build the four colours: u-g, g-r, r-i and i-z.
5. Draw the colour-colour diagram and find the three clouds.
6. Make a stratified train and test split, with redshift left out.
7. Score a dummy baseline, then logistic regression, then a random forest.
8. Read precision and recall per class, and the confusion matrix row by row.
9. Try `class_weight="balanced"` and decide which trade you prefer.
10. Add redshift, see the score jump, and explain to a friend why that is a shortcut.

## Key Takeaways

* SDSS gives anyone a free, labelled sky catalogue; one SQL query brings you tens of thousands of objects.
* **Colours**, the differences between magnitudes, separate stars, galaxies and quasars far better than raw brightness.
* A stratified split and a dummy baseline keep your scores honest when classes are imbalanced.
* A random forest on four colours and one brightness reached 0.965 accuracy, with quasar recall of 0.905.
* The confusion matrix shows which classes are confused and why; per-class recall matters more than overall accuracy.
* Redshift lifted accuracy to 0.993 only because it comes from the same spectrum as the label: a shortcut you cannot use on new objects.

## Wrapping Up

You have just done what survey scientists do every day: asked a question about the sky, pulled the data, built features with physical meaning, trained a model, and then questioned your own success. That last step is the one that makes you a real data scientist. When a score looks too good, it usually is.

Next, try the same project on a sample from a different part of the archive, or read the SDSS DR20 pages at [sdss.org/dr20](https://www.sdss.org/dr20/) to discover what else is in the catalogue. The scikit-learn [user guide on model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) is the best next stop for precision, recall and balanced accuracy. The sky is patient, and so is the data. Keep looking up. ¡Vamos que se puede!
