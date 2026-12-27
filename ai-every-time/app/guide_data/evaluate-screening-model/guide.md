## Introduction

A model that is right 98 percent of the time sounds ready for the clinic. In medical screening, it may be useless. Picture a diabetic eye-screening programme where 2 out of every 100 patients have **referable diabetic retinopathy**, the stage of eye disease that needs an eye specialist soon. A "model" that simply says "no disease" to every single patient is right 98 percent of the time, and it misses every person who is going blind. Accuracy alone cannot tell a good screening model from a dangerous one.

This guide walks you through how to judge a **binary screening classifier** properly, using one running example: a model that looks at retinal photographs and flags patients who should see an eye specialist. You will build the confusion matrix by hand, turn it into the four numbers clinicians actually ask about, see why the same model behaves differently in a hospital and in a village clinic, read ROC and precision-recall curves, check whether the model's probabilities can be trusted, put honest error bars on everything, and then choose a threshold together with the doctors who will use it.

This guide is written for machine learning engineers moving into healthcare, data scientists asked to "validate" a model, and clinicians who want to read an evaluation report with confidence. You should be comfortable with basic Python and have met scikit-learn before. Every metric comes with a short code block you can run, a worked example with real numbers, a reporting checklist and the mistakes that most often slip into papers and product decks.

## Why Accuracy Misleads When a Condition Is Rare

Accuracy counts every correct answer the same way, and it is dominated by whichever class is bigger. In screening, the healthy class is almost always much bigger. When 98 out of 100 patients are healthy, a model gets 98 percent accuracy for free before it has learned anything at all.

The second problem is that accuracy treats every mistake as equal. In eye screening, the two kinds of mistake have very different costs:

- **A missed case (false negative)**: a patient with sight-threatening disease is told everything is fine, goes home, and may not be screened again for a year or more. Some of the damage from diabetic retinopathy cannot be reversed.
- **A false alarm (false positive)**: a healthy patient is referred to an eye clinic. This costs a specialist appointment, travel, a day of work and some worry, but the specialist will find nothing and send them home.

Both mistakes matter, and a good evaluation shows both of them separately. That is what the confusion matrix is for.

## The Running Example: A Diabetic Eye-Screening Model

Our model takes a colour photograph of the back of the eye (a **fundus photograph**) and returns a score between 0 and 1. A higher score means the model thinks referable disease is more likely. We turn the score into a decision with a **threshold**: above the threshold, refer to a specialist; below it, re-screen at the routine interval.

To evaluate it, we need a **test set** the model has never seen, with a **reference standard** for every patient: the grade given by experienced human graders, ideally two graders with a senior adjudicator when they disagree. The quality of your evaluation can never be better than the quality of this reference standard.

If you want to follow along without real patient data, this code creates a synthetic test set with scores that behave like a decent screening model. All later code blocks use the `y_true` and `y_prob` arrays it creates. Your printed numbers will not match the round numbers in the worked examples below, which are chosen to keep the arithmetic easy to follow by hand.

```python
import numpy as np

rng = np.random.default_rng(42)

n_patients = 1000
prevalence = 0.20          # a hospital eye clinic: 1 in 5 patients has referable disease
y_true = (rng.random(n_patients) < prevalence).astype(int)

# Diseased patients tend to get higher scores than healthy patients
logit = np.where(y_true == 1, rng.normal(1.2, 1.0, n_patients), rng.normal(-1.2, 1.0, n_patients))
y_prob = 1 / (1 + np.exp(-logit))   # scores between 0 and 1

print(f"{y_true.sum()} diseased patients out of {n_patients}")
```

## Step One: Build the Confusion Matrix

Once you pick a threshold, every patient falls into exactly one of four cells:

1. **True positive (TP)**: has the disease, and the model refers them. Correct.
2. **False negative (FN)**: has the disease, but the model says routine re-screen. A missed case.
3. **False positive (FP)**: healthy, but the model refers them. A false alarm.
4. **True negative (TN)**: healthy, and the model says routine re-screen. Correct.

### A Worked Confusion Matrix

Suppose our test set comes from a hospital clinic: 1,000 patients, 200 with referable disease and 800 without. At a threshold of 0.5 the model gives these results:

- Of the 200 diseased patients, it refers 180 (TP = 180) and misses 20 (FN = 20).
- Of the 800 healthy patients, it refers 80 (FP = 80) and clears 720 (TN = 720).

Accuracy is (180 + 720) / 1,000 = 90 percent. That single number hides the 20 missed patients and the 80 unnecessary referrals. The matrix shows them both.

### The Confusion Matrix in scikit-learn

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

threshold = 0.5
y_pred = (y_prob >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
print(f"TP={tp}  FN={fn}  FP={fp}  TN={tn}")

ConfusionMatrixDisplay.from_predictions(
    y_true, y_pred, display_labels=["No referable DR", "Referable DR"]
)
```

Notice the order: for binary labels `[0, 1]`, scikit-learn returns the cells as TN, FP, FN, TP. Getting this order wrong is one of the most common bugs in evaluation code, so always print the four numbers with their names.

## Step Two: Sensitivity, Specificity, PPV and NPV

The four cells become four rates. Two of them describe the model, and two describe what a result means for the patient in front of you.

### Sensitivity and Specificity: Properties of the Model

- **Sensitivity** (also called recall or true positive rate) = TP / (TP + FN). Of the people who have the disease, how many does the model catch? Here: 180 / 200 = 90 percent.
- **Specificity** (true negative rate) = TN / (TN + FP). Of the people who are healthy, how many does the model correctly clear? Here: 720 / 800 = 90 percent.

Sensitivity and specificity do not depend on how common the disease is in your test set, as long as the kind of patients stays the same. That makes them the main way to compare models.

### PPV and NPV: What a Result Means for a Patient

- **Positive predictive value (PPV)**, also called precision = TP / (TP + FP). If the model refers a patient, how likely is it that they really have the disease? Here: 180 / 260 = 69.2 percent.
- **Negative predictive value (NPV)** = TN / (TN + FN). If the model clears a patient, how likely is it that they are really healthy? Here: 720 / 740 = 97.3 percent.

Patients and referring doctors care about PPV and NPV, because they answer the question "I got this result, so what now?"

### How Prevalence Changes PPV

Now move the same model, with the same 90 percent sensitivity and 90 percent specificity, out of the hospital and into a community screening camp where only 2 percent of patients have referable disease. Screen 10,000 people:

- 200 have the disease. The model catches 180 and misses 20.
- 9,800 are healthy. The model clears 90 percent of them (8,820) and refers 10 percent (980).

PPV falls to 180 / (180 + 980) = 15.5 percent. Roughly five out of six referrals are now false alarms, even though the model has not changed at all.

| Setting | Prevalence | Sensitivity | Specificity | PPV | NPV |
|---|---|---|---|---|---|
| Hospital eye clinic | 20% | 90% | 90% | 69.2% | 97.3% |
| Community screening camp | 2% | 90% | 90% | 15.5% | 99.8% |

This is not a flaw in the model. It is arithmetic. When healthy people vastly outnumber sick people, even a small false positive rate produces many false alarms. Always report PPV and NPV at the prevalence of the place where the model will actually be used, not just at the prevalence of your test set.

### The Four Rates in Python

```python
def rates(tp, fn, fp, tn):
    return {
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "ppv": tp / (tp + fp),
        "npv": tn / (tn + fn),
    }

def ppv_npv_at(prevalence, sensitivity, specificity):
    """PPV and NPV for the same model used where the disease is more or less common."""
    ppv = sensitivity * prevalence / (
        sensitivity * prevalence + (1 - specificity) * (1 - prevalence))
    npv = specificity * (1 - prevalence) / (
        specificity * (1 - prevalence) + (1 - sensitivity) * prevalence)
    return ppv, npv

print(rates(tp=180, fn=20, fp=80, tn=720))
for p in (0.20, 0.02):
    ppv, npv = ppv_npv_at(p, 0.90, 0.90)
    print(f"prevalence {p:.0%}: PPV {ppv:.1%}, NPV {npv:.1%}")
```

## Step Three: Thresholds and the ROC Curve

Every number so far depended on one threshold, 0.5. Nothing is special about 0.5. Lower the threshold and the model refers more people: sensitivity goes up, specificity goes down. Raise it and the opposite happens. The threshold is a dial, and choosing where to set it is a clinical decision, which we will come back to in Step Seven.

### Reading the ROC Curve

The **ROC curve** (receiver operating characteristic) shows every possible threshold at once. For each threshold, it plots the true positive rate (sensitivity) on the vertical axis against the false positive rate (1 minus specificity) on the horizontal axis.

- The bottom-left corner is a threshold so high that nobody is referred.
- The top-right corner is a threshold so low that everybody is referred.
- A perfect model goes straight up to the top-left corner: every diseased patient caught, no false alarms.
- The diagonal line is a coin toss.

### AUC in Plain Words

The **area under the ROC curve (AUC)** summarises the whole curve in one number, usually between 0.5 (no better than chance) and 1 (perfect). It has a friendly meaning: if you pick one diseased patient and one healthy patient at random, the AUC is the chance that the model gives the diseased patient the higher score.

An AUC of 0.95 means the model ranks a random sick patient above a random healthy one 95 times out of 100. AUC is useful for comparing models, but it does not tell you how the model performs at the threshold you will actually use, and it says nothing about whether the scores are good probabilities. Never stop at AUC.

```python
from sklearn.metrics import roc_curve, roc_auc_score, RocCurveDisplay

fpr, tpr, thresholds = roc_curve(y_true, y_prob)
auc = roc_auc_score(y_true, y_prob)
print(f"AUC = {auc:.3f}")

RocCurveDisplay.from_predictions(y_true, y_prob, name="Eye-screening model")

# Sensitivity and specificity at a few candidate thresholds
for t in (0.3, 0.5, 0.7):
    i = np.argmin(np.abs(thresholds - t))
    print(f"threshold {t}: sensitivity {tpr[i]:.1%}, specificity {1 - fpr[i]:.1%}")
```

## Step Four: Precision-Recall Curves for Imbalanced Data

ROC curves can look reassuring even when a model would bury the clinic in false alarms. The false positive rate divides by the large number of healthy patients, so a few hundred extra false alarms barely move the curve.

### Why the PR Curve Helps

The **precision-recall (PR) curve** plots precision (PPV) against recall (sensitivity) at every threshold. Because precision is affected directly by false positives, the PR curve shows the false-alarm problem that the ROC curve hides when the disease is rare.

Its summary number is **average precision (AP)**. The baseline is not 0.5: a model that guesses at random has an AP roughly equal to the prevalence. At 2 percent prevalence, an AP of 0.40 is a big improvement over the 0.02 baseline, even though it sounds low.

```python
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.metrics import PrecisionRecallDisplay

precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)
ap = average_precision_score(y_true, y_prob)
print(f"Average precision = {ap:.3f} (random baseline about {y_true.mean():.3f})")

PrecisionRecallDisplay.from_predictions(y_true, y_prob, name="Eye-screening model")
```

### A Note on Test-Set Prevalence

Like PPV, the PR curve depends on prevalence. A curve drawn on an enriched hospital test set at 20 percent prevalence will look much better than the same model will perform in a 2 percent screening programme. If your test set was enriched with diseased patients, say so, and recompute PPV at the real-world prevalence using the formula in Step Two.

## Step Five: Calibration, or Can the Doctor Trust the Number?

So far we have treated the score as something to rank and cut. But if the model reports "probability of referable disease: 0.30", a doctor will read that as "30 out of 100 patients like this one have the disease." **Calibration** asks whether that is true.

### Why Doctors Need Probabilities They Can Trust

A model can have an excellent AUC and still be badly calibrated. Ranking only needs the order of the scores to be right; calibration needs the values themselves to be right. Calibration matters when scores are shown to clinicians, combined with other risk factors, used to set different thresholds in different clinics, or used to decide how urgently to see someone. Many modern models, especially deep neural networks, tend to be overconfident: their scores crowd near 0 and 1.

### The Reliability Diagram

A **reliability diagram** (calibration curve) groups patients into bins by predicted probability, then plots the average predicted probability in each bin against the fraction who really had the disease. A perfectly calibrated model sits on the diagonal. Points below the diagonal mean the model overstates the risk (it predicts 0.40 where only 0.15 have the disease); points above it mean it understates the risk. An overconfident model shows a typical S shape: above the diagonal at low scores and below it at high scores, because its scores are pushed too far towards 0 and 1.

```python
from sklearn.calibration import calibration_curve, CalibrationDisplay

frac_positive, mean_predicted = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
for pred, obs in zip(mean_predicted, frac_positive):
    print(f"predicted {pred:.2f} -> observed {obs:.2f}")

CalibrationDisplay.from_predictions(y_true, y_prob, n_bins=10, strategy="quantile")
```

Using `strategy="quantile"` puts the same number of patients in each bin, which avoids nearly empty bins at high scores when the disease is rare. On the synthetic data you will see the middle bins sit well below the diagonal (for example, predicted 0.43 but observed 0.14): the model ranks patients well but overstates their risk, exactly the kind of model that needs recalibrating.

### The Brier Score

The **Brier score** is the average squared difference between the predicted probability and what actually happened (1 for disease, 0 for no disease). Lower is better, and 0 is perfect. It rewards both good ranking and good calibration.

To judge it, compare it with a model that always predicts the prevalence. At 20 percent prevalence that lazy model scores 0.2 × 0.8 = 0.16, so your model should be well below 0.16.

```python
from sklearn.metrics import brier_score_loss

brier = brier_score_loss(y_true, y_prob)
p = y_true.mean()
print(f"Brier score = {brier:.3f}   (always-predict-prevalence baseline = {p * (1 - p):.3f})")
```

### Fixing Poor Calibration

If the reliability diagram bends away from the diagonal, you can recalibrate on a separate **calibration set** that was used neither for training nor for final testing. In current scikit-learn, wrap an already-trained model in `FrozenEstimator` and pass it to `CalibratedClassifierCV`. Use `method="sigmoid"` (Platt scaling) for small calibration sets and `method="isotonic"` only when you have plenty of data, because isotonic regression overfits small sets. The scikit-learn documentation for [CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html) shows the full pattern.

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

# model: your trained classifier; X_calib, y_calib: a held-out calibration set
calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")
calibrated.fit(X_calib, y_calib)
y_prob_calibrated = calibrated.predict_proba(X_test)[:, 1]
```

Sigmoid recalibration changes the values of the scores but keeps their order, so AUC stays the same while the reliability diagram and Brier score improve. Isotonic regression keeps the order too but can merge nearby scores into ties, which may shift AUC slightly. Recheck the reliability diagram, Brier score and AUC on the test set afterwards.

## Step Six: Confidence Intervals and Subgroup Checks

A sensitivity of 90 percent measured on 200 diseased patients is not the same as 90 percent measured on 2,000. Every metric you report needs an interval that shows how much it could move with a different sample of patients.

### Bootstrapping a Confidence Interval

The **bootstrap** is a simple, general method: draw a new test set of the same size by sampling patients with replacement, recompute the metric, repeat a couple of thousand times, and take the middle 95 percent of the results.

```python
from sklearn.metrics import recall_score

def bootstrap_ci(y_true, y_prob, metric, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)              # sample patients with replacement
        if len(np.unique(y_true[idx])) < 2:
            continue                             # need both classes in the sample
        scores.append(metric(y_true[idx], y_prob[idx]))
    return np.percentile(scores, [2.5, 97.5])

sens = lambda yt, yp: recall_score(yt, (yp >= 0.5).astype(int))
spec = lambda yt, yp: recall_score(yt, (yp >= 0.5).astype(int), pos_label=0)

print("AUC 95% CI:        ", bootstrap_ci(y_true, y_prob, roc_auc_score))
print("Sensitivity 95% CI:", bootstrap_ci(y_true, y_prob, sens))
print("Specificity 95% CI:", bootstrap_ci(y_true, y_prob, spec))
```

### Resample Patients, Not Images

In eye screening, most patients contribute two eyes and often several photographs per eye. Those images are not independent: both eyes of one patient share their diabetes history, their camera session and often their image quality. If you bootstrap individual images, your intervals will be too narrow. Group by patient ID and resample whole patients, and state clearly whether each metric is reported per eye or per patient.

### Subgroup Checks

An overall sensitivity of 90 percent can hide a group where it is 70 percent. Break your results down by every factor that might change how the images look or how the disease presents:

- Camera model and whether the pupils were dilated
- Hospital or screening site
- Image quality grade, including how many images were ungradable
- Age group and sex
- Ethnicity, which affects the colour of the retina in photographs
- Other eye conditions, such as cataract

Report the number of patients and the confidence interval for each subgroup. Small subgroups will have wide intervals; that is honest, and it tells you where you need more data.

```python
import pandas as pd

# df has one row per patient: y_true, y_prob and columns such as "site" and "camera"
df = pd.DataFrame({"y_true": y_true, "y_prob": y_prob,
                   "site": rng.choice(["Site A", "Site B", "Site C"], len(y_true))})
df["y_pred"] = (df["y_prob"] >= 0.5).astype(int)

def summarise(g):
    tp = ((g.y_pred == 1) & (g.y_true == 1)).sum()
    fn = ((g.y_pred == 0) & (g.y_true == 1)).sum()
    tn = ((g.y_pred == 0) & (g.y_true == 0)).sum()
    fp = ((g.y_pred == 1) & (g.y_true == 0)).sum()
    return pd.Series({"patients": len(g), "diseased": tp + fn,
                      "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp)})

print(df.groupby("site")[["y_true", "y_prob", "y_pred"]].apply(summarise).round(3))
```

## Step Seven: Choose an Operating Point with Clinicians

The **operating point** is the threshold you will actually deploy. It is not a technical detail to tune on your own. It decides how many patients will be missed and how many will be sent on an unnecessary journey, so it belongs in a conversation with the ophthalmologists, the screening programme managers and, ideally, patient representatives.

### Ask the Right Questions

Before you look at any curve, agree on answers to these questions:

1. What is the minimum acceptable sensitivity? Many screening programmes start here: "we must catch at least this share of referable disease."
2. How many referrals can the specialist clinic handle each week?
3. What happens to a patient after a false alarm, and after a missed case? How long until they are screened again?
4. Will a human grader review the model's referrals, its negatives, or a sample of both?

### Put a Cost on Each Mistake

One practical approach is to ask clinicians how many false alarms they would accept to catch one more case. If the team says a missed case is about 20 times worse than a false alarm, you can choose the threshold that minimises expected cost on your validation set:

```python
cost_fn, cost_fp = 20, 1      # agreed with clinicians: a miss is 20 times worse than a false alarm

def expected_cost(threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return cost_fn * fn + cost_fp * fp

candidates = np.linspace(0.01, 0.99, 99)
best = min(candidates, key=expected_cost)
print(f"Lowest-cost threshold: {best:.2f}")

# Alternative rule: highest specificity while sensitivity stays at or above 95%
ok = tpr >= 0.95
i = np.argmax(np.where(ok, 1 - fpr, -1))
print(f"Threshold {thresholds[i]:.2f}: sensitivity {tpr[i]:.1%}, specificity {1 - fpr[i]:.1%}")
```

Choose the threshold on a validation set, then confirm it once on the untouched test set. If you choose it on the test set, the test results will look better than they really are.

### Let scikit-learn Tune and Fix the Threshold

scikit-learn has two helpers for this. [TunedThresholdClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html) searches for the threshold that maximises a score you choose using cross-validation, and `FixedThresholdClassifier` wraps a model with a threshold you have already agreed with clinicians, so the decision rule travels with the model and nobody accidentally falls back to 0.5.

```python
from sklearn.model_selection import FixedThresholdClassifier

screening_model = FixedThresholdClassifier(model, threshold=0.32)   # the agreed operating point
referrals = screening_model.predict(X_new)
```

### A Real-World Reference Point

It helps to know what a regulator-reviewed study looks like. The 2018 pivotal trial of the IDx-DR autonomous system, published in npj Digital Medicine, enrolled 900 adults with diabetes at 10 primary care clinics, where clinic staff who had been through a standard training protocol took the photographs. For detecting more than mild diabetic retinopathy, it reported a sensitivity of 87.2 percent (95 percent CI 81.8 to 91.2) and a specificity of 90.7 percent (95 percent CI 88.3 to 92.7) against a specialist reading centre's grading, beating targets of more than 85 percent and 82.5 percent that had been set before the trial began. Notice what that report includes: pre-specified targets, real clinics, real operators, and confidence intervals.

## Worked Example: From Scores to a Screening Decision

Let us pull the steps together for a district screening programme that will see about 10,000 patients a year at roughly 2 percent prevalence.

1. **Test set**: 1,000 patients from three hospitals not used in training, graded by two graders with adjudication. 200 have referable disease.
2. **Discrimination**: AUC 0.95 with a bootstrap 95 percent interval, and average precision reported alongside its baseline.
3. **Calibration**: the reliability diagram showed overconfidence above 0.7, so the team recalibrated with Platt scaling on a separate calibration set; the Brier score improved and the AUC stayed the same.
4. **Operating point**: clinicians required sensitivity of at least 90 percent and agreed a miss is about 20 times worse than a false alarm. At the chosen threshold, sensitivity was 92 percent and specificity 88 percent.
5. **Real-world translation**: at 2 percent prevalence, of 10,000 patients, about 184 of the 200 with disease would be referred and 16 missed, and about 1,176 healthy patients would be referred. That is about 1,360 referrals a year, roughly 26 a week. The clinic confirmed it could handle that.
6. **Subgroups**: sensitivity was similar across sites, but lower on one older camera model, so the team flagged that camera for replacement and added more of its images to the next training round.

The numbers in step 5 come straight from the formulas in Step Two, and they are the numbers the programme manager actually needs.

## Reporting Checklist

Use this checklist before you share any evaluation of a screening model. For published studies, also follow the reporting guidelines written for this purpose: **TRIPOD+AI** for prediction models and **STARD-AI** for diagnostic accuracy studies that use AI.

- [ ] Describe the test set: where and when patients were recruited, inclusion criteria, cameras, and how many images were ungradable and what happened to them.
- [ ] Describe the reference standard: who graded, how many graders, how disagreements were resolved, and which grading scale was used.
- [ ] Report the confusion matrix with raw counts at the chosen threshold, not only percentages.
- [ ] Report sensitivity, specificity, PPV and NPV with 95 percent confidence intervals.
- [ ] Recompute PPV and NPV at the prevalence of the intended setting.
- [ ] Report AUC and average precision, with intervals, and show both curves.
- [ ] Show a reliability diagram and the Brier score, before and after any recalibration.
- [ ] State whether metrics are per patient or per eye, and resample by patient for intervals.
- [ ] Break down results by site, camera, image quality, age, sex and ethnicity.
- [ ] Explain how the threshold was chosen, who agreed it, and that it was fixed before the final test.
- [ ] Include **external validation** on data from hospitals, cameras or countries the model never saw during development.
- [ ] Plan for **dataset shift**: monitor referral rates, image quality and confirmed cases after deployment, and set a trigger for re-evaluation.

## Common Mistakes

→ Reporting only accuracy or only AUC. Neither tells a clinician how many patients will be missed at the threshold you deploy.

→ Choosing the threshold on the test set and then reporting test performance at that threshold. The results will be optimistic.

→ Quoting PPV from an enriched test set as if it applies to population screening, where the disease is far rarer.

→ Treating images or eyes as independent patients, which makes confidence intervals look much more certain than they are.

→ Quietly dropping ungradable images. In the real world, those patients still need an answer, usually a referral or a repeat photograph, so count them.

→ Assuming a high AUC means good probabilities. Ranking and calibration are separate questions.

→ Testing only on data from the same hospital and camera used for training, then being surprised when performance drops at a new site.

→ Leaving the clinicians out until the end. If they did not help choose the operating point, they will not trust the model's decisions.

## Key Takeaways

- Accuracy is misleading when a condition is rare; start every evaluation from the confusion matrix with raw counts.
- Sensitivity and specificity describe the model; PPV and NPV describe what a result means, and they change with prevalence.
- ROC curves and AUC compare models across all thresholds; precision-recall curves reveal false-alarm problems in imbalanced data.
- Calibration checks whether a predicted probability means what it says; use reliability diagrams, the Brier score and recalibration on a separate set.
- Every number needs a confidence interval and a subgroup breakdown, with patients, not images, as the unit.
- The operating point is a clinical choice made together with clinicians, based on the real cost of a missed case and a false alarm.

## Wrapping Up

A screening model earns trust one honest number at a time. Build the confusion matrix, translate it into the questions doctors and patients ask, check that the probabilities can be believed, put error bars on everything and choose the threshold in the same room as the people who will live with its mistakes. Your next step: take a model you already have, run the code in this guide on its validation set, and fill in the reporting checklist. The gaps you find are your to-do list. First, do no harm. Then, do some good.
