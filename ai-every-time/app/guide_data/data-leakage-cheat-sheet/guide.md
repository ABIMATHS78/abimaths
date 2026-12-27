## Introduction to Data Leakage

Your model scores 99 percent in cross-validation. Before you celebrate, ask one question: could the model have seen the answer? Most results that look too good are not breakthroughs. They are **data leakage**: information that would not be available at prediction time has slipped into training or evaluation, so the model looks brilliant on paper and disappoints the moment it meets new data.

Leakage is not a rare beginner's slip. In a 2023 paper in the journal *Patterns*, Sayash Kapoor and Arvind Narayanan collected earlier reviews and found leakage in at least 294 published papers across 17 scientific fields, and they describe that number as a lower bound. In their own case study on civil war prediction, the complex models stopped beating simple logistic regression once the leaks were fixed. If it happens in peer-reviewed science, it can happen in your notebook.

This cheat sheet follows the order I always teach: definitions first, then examples, then the traps. You will get a clear definition of leakage, the correct way to split data into training, validation and test sets, and then a reference card of twelve ways models cheat. Each one has its symptom, a short example and the scikit-learn fix, with code you can copy. It ends with warning signs of a result that is too good to be true, a way to hunt for a leak, common mistakes and a checklist to run before you publish any number.

### Who This Cheat Sheet Is for

It is written for data scientists, machine learning engineers, students and researchers who already train models in scikit-learn and want their evaluation numbers to be honest. You should know what `fit`, `predict` and cross-validation are. Every code block was tested with scikit-learn 1.10 and imbalanced-learn 0.14, the current releases in December 2026, and uses only stable parts of their APIs.

## What Data Leakage Is: The Definitions

A model is trained to make predictions about cases it has never seen. An evaluation tries to estimate how well it will do on those future cases. **Leakage** is anything that makes the evaluation easier than the real future will be.

There are two families:

- **Train-test contamination**: information from the evaluation data reaches the training process. Examples: scaling with statistics computed on all rows, the same patient in both sets, or choosing settings by looking at test scores.
- **Target leakage**: a feature contains information about the answer that you will not have when you make a real prediction. Example: predicting whether a loan defaults using a "sent to collections" flag that is only set after the default.

The first family inflates your score through the back door of the evaluation. The second inflates it through the front door of the features, and it survives even a perfect split.

### The One Rule Behind Every Fix

Every fix in this guide is a version of one rule:

> The evaluation must copy the real prediction situation. Anything the model could not know at the moment of a real prediction must not influence training, preprocessing or model choice.

When you are unsure whether something leaks, picture the deployed model on a Monday morning receiving one new case. What does it know? What does it not know yet? Your evaluation must respect exactly that line. Doveryay, no proveryay: trust, but verify.

## Train, Validation and Test: Getting the Split Right

You need three kinds of data, each with one job:

| Set | Job | Who may look at it |
|---|---|---|
| Training set | Fit the model's parameters | The model, freely |
| Validation set (or cross-validation folds) | Choose features, preprocessing and hyperparameters | You, as often as you like |
| Test set | Give one final, unbiased estimate | You, once, at the end |

### Split First, Then Do Everything Else

Split before you explore, clean or engineer anything that learns from the data. Hold the test set out first and put it away.

```python
from sklearn.model_selection import train_test_split

# 1. Hold out the test set first and do not touch it again until the end
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Either split a validation set from what is left...
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=42
)
# ...or, usually better, use cross-validation on X_trainval instead of one validation set
```

`stratify=y` keeps the class balance the same in every part, which matters for imbalanced problems. A plain random split like this is only correct when rows are independent. If rows share a person, a place or a time order, use the group and time splits further down instead.

## The Twelve Leaks at a Glance

Keep this table next to your notebook. The sections below explain each row.

| # | Leak | Typical symptom | Fix in scikit-learn |
|---|---|---|---|
| 1 | Preprocessing fitted on all data | Small, steady optimism | `Pipeline`, `ColumnTransformer` |
| 2 | Target leakage (features from after the outcome) | One feature dominates, near-perfect scores | Remove features not known at prediction time |
| 3 | Duplicates across splits | Test score close to training score | `drop_duplicates()` before splitting |
| 4 | Group leakage (same person in train and test) | Great in CV, poor on new people | `GroupKFold`, `StratifiedGroupKFold` |
| 5 | Time leakage (future predicts past) | Great backtest, poor live results | `TimeSeriesSplit`, split by date |
| 6 | Oversampling before splitting | Recall on the minority class far too high | Resample inside an imbalanced-learn `Pipeline` |
| 7 | Feature selection outside CV | High scores even on noise | Selector inside the `Pipeline` |
| 8 | Tuning on the test set | Test score drops on fresh data | `GridSearchCV` plus nested CV |
| 9 | Reusing the test set | Slow upward drift of the "final" score | Lock the test set, use it once |
| 10 | IDs and timestamps as features | An ID column is "important" | Drop or audit ID-like columns |
| 11 | Augmented copies in different splits | Image model near-perfect in validation | Split by source image, then augment |
| 12 | Target encoding without folds | High-cardinality columns look magical | `TargetEncoder` with `fit_transform` |

## Leaks 1 to 3: Preprocessing, Target Leakage and Duplicates

### 1. Preprocessing Fitted on All the Data

**Symptom:** cross-validation scores a little higher than they should be, with no single obvious culprit.

**Example:** you call `StandardScaler().fit_transform(X)` or impute missing values with the overall median before splitting. The mean, the standard deviation and the median now include the test rows, so each training fold has quietly seen a summary of its own validation fold. With scaling the effect is often small; with imputation, outlier clipping or anything more complex it can be large.

**Fix:** put every step that learns from data inside a `Pipeline`. Cross-validation then refits the whole pipeline on each training fold and only applies it to the validation fold.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric = ["age", "income"]
categorical = ["region"]

preprocess = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
])
model = Pipeline([("prep", preprocess), ("clf", LogisticRegression(max_iter=1000))])

scores = cross_val_score(model, X_trainval, y_trainval, cv=5, scoring="roc_auc")
print(f"AUC {scores.mean():.3f} ± {scores.std():.3f}")
```

The scikit-learn documentation states the rule plainly: never call `fit` on the test data (and `fit_transform` is a `fit` too). A pipeline makes the rule automatic.

### 2. Target Leakage: Features Recorded After the Outcome

**Symptom:** one feature has enormous importance and the model is almost perfect. Often it also makes sense in hindsight, which is why it slips through.

**Examples:**

- Predicting hospital readmission with "discharge summary mentions follow-up visit", written after the readmission was planned.
- Predicting customer churn with "cancellation reason", which only exists for customers who already left.
- Predicting pneumonia with "took antibiotics", when the antibiotics were given because of the diagnosis.

**Fix:** no code can find this for you. For each feature, write down when it is recorded and compare that with the moment the prediction will be made. Build a small data dictionary:

| Feature | Recorded when | Known at prediction time? |
|---|---|---|
| `age` | At sign-up | Yes |
| `num_support_calls_30d` | Rolling, daily | Yes, if computed up to the prediction date |
| `cancellation_reason` | When the customer leaves | No: drop it |

If a feature's value can change after the prediction date, compute it "as of" that date from time-stamped raw data, not from today's database snapshot.

### 3. Duplicates Across Splits

**Symptom:** the test score is almost as high as the training score, especially for flexible models like random forests or nearest neighbours, which can memorise.

**Example:** a dataset scraped twice, sensor readings logged every second that barely change, or the same customer form submitted three times. After a random split, a test row has an identical twin in training, and the model only needs to remember it.

**Fix:** remove exact duplicates before you split, then check that no test row also appears in training.

```python
df = df.drop_duplicates()            # exact duplicate rows, before splitting

key = ["age", "income", "region"]    # the columns that define "the same case"
overlap = train_df.merge(test_df, on=key, how="inner")
print(f"{len(overlap)} test rows also appear in training")
```

Near-duplicates (the same text with different spacing, the same reading rounded differently) need normalisation first: lower-case and strip text, round numbers to the precision that matters, then deduplicate. If duplicates come from the same source entity, treat it as group leakage instead (leak 4).

## Leaks 4 and 5: Groups and Time

### 4. Group Leakage: The Same Patient in Train and Test

**Symptom:** excellent cross-validation, then a sharp drop when the model meets new patients, customers, devices or schools.

**Example:** a dataset of 10,000 medical images from 800 patients. A random split puts images of the same patient on both sides. The model learns to recognise the patient (their anatomy, their scanner, the label written in the corner) rather than the disease. The same happens with several transactions per customer or several recordings per speaker.

**Fix:** decide what one independent unit is (the patient, not the image) and split by that unit. Pass a `groups` array to a group-aware splitter.

```python
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_score

groups = df["patient_id"]

# Cross-validation that never puts one patient in two folds, and keeps class balance
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, groups=groups, cv=cv, scoring="roc_auc")

# A single train/test split by patient
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))
assert set(groups.iloc[train_idx]).isdisjoint(groups.iloc[test_idx])
```

Use `GroupKFold` if class balance is not a concern. The `assert` line is worth keeping in every project: it fails loudly the day someone changes the split.

### 5. Time Leakage: Using the Future to Predict the Past

**Symptom:** a backtest that looks wonderful, followed by live performance that does not.

**Example:** forecasting next week's demand with shuffled K-fold cross-validation. Each training fold contains days after the validation days, so the model "remembers" what happened next. A subtler version is a rolling average or a "total purchases" feature computed over the full history, including the future.

**Fix:** train on the past and validate on the future, in time order. `TimeSeriesSplit` does this, and `gap` leaves a buffer between training and validation when labels need time to become known (for example, a 30-day churn label).

```python
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

df = df.sort_values("date")                     # TimeSeriesSplit assumes rows are in time order
X, y = df[features], df["target"]

tscv = TimeSeriesSplit(n_splits=5, gap=7)        # 7 rows dropped between train and validation
scores = cross_val_score(model, X, y, cv=tscv, scoring="roc_auc")

# The final test set is simply the most recent period
cutoff = "2026-07-01"
train, test = df[df["date"] < cutoff], df[df["date"] >= cutoff]
```

Note that `gap` counts rows, not days. With one row per day they are the same; with many rows per day, split on dates yourself. Every engineered feature must also be computed only from data before each row's own timestamp.

## Leaks 6 and 7: Resampling and Feature Selection

### 6. Oversampling Before Splitting

**Symptom:** recall on the rare class is suspiciously high in validation and collapses in production.

**Example:** you run SMOTE (which makes synthetic minority examples by blending neighbours) or simple random oversampling on the whole dataset, then split. Synthetic points built from a validation row now sit in training, and copies of the same row can land on both sides.

**Fix:** resample only the training part of each fold. A scikit-learn `Pipeline` cannot hold a resampler, but the `Pipeline` from imbalanced-learn can, and it applies the sampler during `fit` only, never when predicting or scoring.

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

imb_model = ImbPipeline([
    ("prep", preprocess),
    ("smote", SMOTE(random_state=42)),
    ("clf", LogisticRegression(max_iter=1000)),
])
scores = cross_val_score(imb_model, X, y, cv=5, scoring="average_precision")
```

Often you do not need resampling at all. `LogisticRegression(class_weight="balanced")` and other models' class weights reweight the loss without creating any rows, and threshold tuning on the validation folds frequently does as well. Always evaluate on the original, unresampled class balance.

### 7. Feature Selection Outside Cross-Validation

**Symptom:** good scores even when the features should carry no signal at all.

**Example:** you pick the 20 features most correlated with the target using all the rows, then cross-validate a model on those 20. The selection step has already looked at the validation folds. With enough candidate features, some will correlate with the target by pure chance, and the model will "find" a pattern in noise. Try it yourself:

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(1)
X = rng.normal(size=(200, 10_000))   # 10,000 columns of pure noise
y = rng.integers(0, 2, size=200)     # random labels: nothing to learn

# Wrong: choose the "best" 20 features using all the rows, then cross-validate
X_top = SelectKBest(f_classif, k=20).fit_transform(X, y)
print("leaky:", cross_val_score(LogisticRegression(), X_top, y, cv=5).mean())

# Right: selection happens inside each fold
pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression())
print("honest:", cross_val_score(pipe, X, y, cv=5).mean())
```

When this was run, the leaky version reported about 0.82 accuracy on random labels; the honest version reported about 0.48, which is chance. Every data-driven choice of features (correlation filters, model-based importance, recursive feature elimination, even "I looked at the plots and dropped the useless ones") belongs inside the pipeline or on training data only. This is exactly the trap that produces impressive results in studies with many genes, pixels or survey questions and few samples.

## Leaks 8 and 9: Tuning and Reusing the Test Set

### 8. Tuning Hyperparameters on the Test Set

**Symptom:** the reported test score is a little better than any honest estimate, and it slips when the model is retrained or deployed.

**Example:** you try ten values of a hyperparameter, score each one on the test set, and report the best test score. You have used the test set to choose the model, so it is now a validation set, and the best of ten noisy scores is biased upwards.

**Fix:** tune with cross-validation on the training data. If you want an unbiased estimate of the whole procedure, including tuning, wrap the search in an outer cross-validation loop. This is **nested cross-validation**.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

model = Pipeline([("prep", preprocess), ("clf", HistGradientBoostingClassifier(random_state=0))])
param_grid = {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31]}

inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=1)   # chooses settings
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=2)   # scores the whole procedure

search = GridSearchCV(model, param_grid, cv=inner, scoring="roc_auc")
nested = cross_val_score(search, X, y, cv=outer, scoring="roc_auc")
print(f"Nested AUC: {nested.mean():.3f} ± {nested.std():.3f}")

search.fit(X, y)   # then fit once on all training data to get the model you ship
```

If your data has groups, both loops must respect them. Turn on metadata routing so the `groups` array reaches the inner search as well:

```python
import sklearn
from sklearn.model_selection import GroupKFold

sklearn.set_config(enable_metadata_routing=True)
search = GridSearchCV(model, param_grid, cv=GroupKFold(n_splits=3), scoring="roc_auc")
nested = cross_val_score(search, X, y, cv=GroupKFold(n_splits=5),
                         scoring="roc_auc", params={"groups": groups})
```

### 9. Reusing the Test Set

**Symptom:** over weeks, the "final" test score creeps up while real-world performance does not.

**Example:** nobody tunes on the test set directly, but the team checks it after every experiment and keeps the changes that improve it. Each look is a tiny decision informed by the test data. After fifty looks, the test set has been fitted by the team, not by the model.

**Fix:** treat the test set like an exam paper:

- Lock it away at the start, ideally in a separate file or table the training code cannot read.
- Make every decision with cross-validation on the training data.
- Look at the test set once, when the model is final, and report that number even if it disappoints.
- If you must keep iterating after that, collect a fresh test set, or keep a second untouched holdout for the very end.

## Leaks 10 to 12: IDs, Augmented Images and Target Encoding

### 10. Leakage Through IDs and Timestamps

**Symptom:** a column that should mean nothing, such as `record_id`, `file_name` or `created_at`, ranks high in feature importance.

**Example:** positive cases were added to the database later than negative ones, so higher IDs mean "positive". Images of sick patients came from one hospital whose file names start with `HOSP_B`. Labels were entered in a batch on one day, so the timestamp separates the classes. The model learns how the data was collected, not the thing you care about.

**Fix:** drop pure identifiers before modelling, and audit anything ID-like. A quick scan scores each column on its own; any single column that predicts the target almost perfectly deserves an explanation.

```python
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

for col in X.select_dtypes("number").columns:
    auc = cross_val_score(DecisionTreeClassifier(max_depth=3), X[[col]].fillna(-999), y,
                          cv=5, scoring="roc_auc").mean()
    flag = "  <-- check this column" if auc > 0.8 else ""
    print(f"{col:<20} {auc:.2f}{flag}")
```

A high score is not proof of a leak; some real features are strong. It is a prompt to ask how the column was created and when.

### 11. Augmented Copies of the Same Image in Different Splits

**Symptom:** an image, audio or text model is almost perfect in validation and ordinary on new data.

**Example:** you flip, rotate and crop each photo to make five versions, save them all as files, and then split the folder at random. A rotated copy of a validation image sits in training. The same happens with crops cut from one large slide or satellite tile, frames taken from one video, and paraphrases of one sentence.

**Fix:** split by the original source first, then augment the training set only, ideally on the fly inside the training loop. If augmented files already exist, record which original each came from and use it as the group.

```python
from sklearn.model_selection import GroupShuffleSplit

# files: one row per image file, with the original it came from
groups = files["source_image_id"]        # or video_id, slide_id, tile_id
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(files, groups=groups))
```

Never augment the validation or test sets for scoring, except for deliberate test-time augmentation that you apply in the same way in production.

### 12. Target Encoding Without Folds

**Symptom:** a high-cardinality categorical column (city, product code, postcode) suddenly carries amazing signal.

**Example:** you replace each category with the average target value for that category, computed on all rows. For a category that appears once, its "average" is its own label. The model reads the answer straight from the feature. In a test with 600 rows, 300 cities and random labels, this naive encoding gave a cross-validated AUC of 0.88, while `TargetEncoder` in a pipeline gave about 0.48, which is chance.

**Fix:** use scikit-learn's `TargetEncoder`, which uses **cross fitting**: during `fit_transform`, each row is encoded with statistics learned from the other folds only, and categories are shrunk towards the overall mean.

```python
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

enc = TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=42))
X_train_enc = enc.fit_transform(X_train[["city"]], y_train)   # cross-fitted: safe for training
X_test_enc = enc.transform(X_test[["city"]])                   # uses encodings learned on all training data
```

One detail catches people: `enc.fit(X, y).transform(X)` is not the same as `enc.fit_transform(X, y)`. The first encodes each training row with statistics that include its own label, which is the leak you were trying to avoid. Inside a `Pipeline`, scikit-learn calls `fit_transform` during training for you, so putting the encoder in the pipeline is the simplest safe choice.

## A Leak-Proof Template

Most projects can start from this skeleton. It combines a locked test set, a group-aware split, a pipeline and cross-validated tuning.

```python
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

# 0. Remove exact duplicates and features not known at prediction time
df = df.drop_duplicates().drop(columns=["record_id", "cancellation_reason"])
X, y, groups = df[features], df["target"], df["customer_id"]

# 1. Lock away the test set, split by customer
outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
dev_idx, test_idx = next(outer.split(X, y, groups=groups))
X_dev, y_dev, g_dev = X.iloc[dev_idx], y.iloc[dev_idx], groups.iloc[dev_idx]

# 2. Every learned step lives in the pipeline; tune with group-aware CV
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
search = GridSearchCV(model, param_grid, cv=cv, scoring="roc_auc")
search.fit(X_dev, y_dev, groups=g_dev)
print("CV AUC:", round(search.best_score_, 3))

# 3. Open the test set once
test_auc = roc_auc_score(y.iloc[test_idx], search.predict_proba(X.iloc[test_idx])[:, 1])
print("Test AUC:", round(test_auc, 3))
```

If your data has a time order, replace steps 1 and 2 with a date cutoff and `TimeSeriesSplit`.

## Too Good to Be True: Warning Signs

Stop and investigate when you see any of these:

- Accuracy or AUC far above published results or what domain experts think is possible.
- Near-perfect scores on a problem humans find hard, such as predicting next month's sales to the unit.
- Validation score almost equal to training score for a flexible model.
- One feature carrying most of the importance, especially an ID, a date or a status field.
- A big drop when you switch from random K-fold to group or time-based splits.
- Scores that barely change when you add noise to the inputs or remove the "best" features.
- A model that does well on random or shuffled labels.
- Strong results in validation, weak results on the first week of real data.

Ask the question I put to every student: your model is 95 percent accurate, but what if 95 percent of the data belongs to one class? Always compare with a trivial baseline such as `DummyClassifier` before believing a number.

## How to Hunt for a Leak

When something looks wrong, work through these steps in order.

1. **Re-read the feature list** with the data dictionary from leak 2. Ask "when is this value known?" for every column.
2. **Inspect feature importance** with `sklearn.inspection.permutation_importance` on the validation folds. Explain the top five features in plain words.
3. **Drop the top feature and refit.** If the score falls off a cliff, that feature deserves a hard look.
4. **Run a shuffled-label test.** `permutation_test_score` refits your full pipeline on shuffled targets. An honest pipeline should score at chance on them; if it does better, information is leaking through the procedure.
5. **Try adversarial validation.** Train a classifier to tell training rows from test rows. An AUC near 0.5 means the two sets look alike; a high AUC means they differ, and the most useful features for telling them apart often point to an ID, a timestamp or a collection artefact.
6. **Switch the split** to group or time-based and compare. A large drop means rows were not independent.

```python
from sklearn.model_selection import permutation_test_score

score, perm_scores, p_value = permutation_test_score(
    model, X, y, cv=5, n_permutations=100, scoring="roc_auc", random_state=0
)
print(f"Real AUC {score:.3f}, shuffled-label AUC {perm_scores.mean():.3f}, p = {p_value:.3f}")
```

## Common Mistakes

- **Cleaning the whole dataset "just once" before splitting.** Imputation, scaling, outlier removal and encoding all learn from data. Put them in the pipeline.
- **Assuming a pipeline fixes everything.** A pipeline stops leaks 1, 6, 7 and 12. It cannot stop target leakage, group leakage, time leakage or duplicates; those need correct features and correct splits.
- **Passing `groups` to the outer loop only.** In nested CV or `GridSearchCV`, the inner splitter needs the groups too, or tuning happens on leaky folds.
- **Shuffling time series.** `KFold(shuffle=True)` on dated rows lets the future train the past.
- **Reporting the best of many test-set runs.** That is tuning on the test set with extra steps.
- **Augmenting before splitting.** Split by original source, then augment training data only.
- **Evaluating on resampled data.** Test on the real class balance that production will see.
- **Trusting a single number.** Report the mean and spread across folds, and compare with a simple baseline.

## Checklist Before You Publish Results

Run this before any number goes into a paper, a slide or a launch decision.

- [ ] I split the data before any exploration or preprocessing that learns from it.
- [ ] The test set was used once, at the end, and the reported test number is that one.
- [ ] Every learned step (imputation, scaling, encoding, selection, resampling) is inside a pipeline.
- [ ] Each feature is known at the moment of a real prediction, and I can say when it is recorded.
- [ ] Exact and near-duplicates were removed before splitting, and I checked for train-test overlap.
- [ ] Rows from the same person, device, site or source image are kept in the same split.
- [ ] Time-ordered data is split by time, with a gap if labels arrive late.
- [ ] ID columns, file names and timestamps are dropped or explained.
- [ ] Target encoding uses cross fitting (`TargetEncoder` in the pipeline).
- [ ] Hyperparameters were tuned with cross-validation, and the estimate includes tuning (nested CV) where it matters.
- [ ] The model beats a `DummyClassifier` or simple baseline, and the gap makes sense.
- [ ] The shuffled-label test scores at chance.
- [ ] I reported the spread across folds, not only the mean.

## Key Takeaways

- **Data leakage** is any information in training or evaluation that the model would not have at prediction time.
- There are two families: train-test contamination and target leakage. Pipelines fix much of the first; only careful thinking about features fixes the second.
- Split first. Hold out the test set before anything learns from the data, and look at it once.
- Split by the real independent unit: the person, the source image or the time period, not the row.
- Put preprocessing, feature selection, resampling and target encoding inside the pipeline so cross-validation refits them on each fold.
- Use nested cross-validation when you need an honest estimate that includes tuning.
- Treat results that look too good as a bug report until you have proved otherwise.

## Wrapping Up

Honest evaluation is not pessimism; it is respect for the people who will rely on your model. Take your most recent project and run the checklist above against it today. Start with the two questions that catch the most leaks: "What is one independent unit in my data?" and "When is each feature recorded?" If you are evaluating a classifier for a high-stakes setting, continue with [Is the Model Good Enough? Evaluating a Medical Screening Classifier](/guides/is-the-model-good-enough-evaluating-a-medical-screening-classifier-from), which picks up where this cheat sheet ends: once the split is honest, how to read the numbers it produces. For the official reference, the scikit-learn page on [common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html) is short and worth reading in full.
