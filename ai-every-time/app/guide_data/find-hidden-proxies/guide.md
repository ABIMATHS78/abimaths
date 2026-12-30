## Introduction

Your team builds a mortgage approval model. Someone in the review meeting says, "We took race out of the data, so the model can't be biased." Everyone nods. Here is the question I want you to sit with: if the model still knows each applicant's census tract, county, income and loan type, how long do you think it takes to work out who is Black and who is white?

On real data the answer is about as long as it takes to fit one model. This idea, that a model is fair because it never sees the protected column, is called **fairness through unawareness**, and it fails whenever other columns carry the same information. Those columns are **proxies**: features that stand in for a protected attribute such as race, sex or age.

This guide shows you how to prove whether your model has proxies, instead of arguing about it. You will train a **proxy detector**, a model that tries to predict the removed attribute from everything you kept. Then you will rank the features that leak the most, look at them closely, measure how much they move approval rates, and decide what to do. Every number below came from running the code on public mortgage data. As always: ask who's in the data, and who isn't.

### Who This Guide Is for

This guide is for data scientists and analysts who build or review scoring models for hiring, lending, insurance or housing, and for risk and compliance people who need to understand what a proxy test shows. You should be comfortable with pandas and with fitting a scikit-learn classifier.

### What You Need

- Python 3.11 or newer with pandas, NumPy and scikit-learn (`pip install pandas numpy scikit-learn`). The code was run with pandas 3.0 and scikit-learn 1.10.
- About 60 MB of disk space for the data and an hour of time.
- The protected attribute for your audit data, kept separately from the model's inputs. You cannot test for a proxy of something you never recorded.

## Why Removing the Column Is Not Enough

A model does not need a column called "race" to sort people by race. It needs any combination of columns that differs between groups. In the United States, decades of segregation and unequal access to credit mean that where people live, what they earn, what kind of loan they get and which schools they attended all differ by race. A flexible model picks up those patterns because they help it predict past outcomes, and past outcomes carry past discrimination.

| Domain | Common proxies | Why they leak |
|---|---|---|
| Lending | ZIP code, census tract, county | Residential segregation |
| Lending | Loan type (for example FHA), income, property value | Unequal wealth and access to credit |
| Hiring | School or university name | School segregation and cost |
| Hiring | Employment gaps | Caregiving (sex), illness (disability), incarceration (race) |
| Hiring | First name, clubs, sports played | Names and activities differ by race and sex |
| Both | Device type, email domain, time of application | Income and age |

Removing the protected column has a second cost: if you also throw it away, you can no longer check anything. Keep it for testing, store it securely and separately, and never feed it to the model.

## The Plan: Seven Steps

1. **Load** audit data that still holds the protected attribute, and note who is missing.
2. Build a **proxy detector** and read its AUC: how much of the removed attribute leaks overall.
3. **Rank features** by how much each one reveals the attribute.
4. **Inspect** the top proxies to understand why they leak.
5. **Measure outcome gaps** with and without the proxies.
6. **Decide**: drop, transform, constrain or keep with a written reason.
7. **Document** it in a one-page proxy report.

## Step 1: Load a Public Lending Dataset

We use the **Home Mortgage Disclosure Act (HMDA)** data, which United States mortgage lenders must report every year and which the FFIEC publishes. Each row is one application, with the action taken, loan details, applicant income, the census tract of the property and the applicant's self-reported race. We take 2024 home purchase applications in Georgia that were either approved and originated or denied. The [HMDA Data Browser API](https://ffiec.cfpb.gov/documentation/api/data-browser/) gives you the filtered file directly:

```bash
curl -L -o ga_2024.csv "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv?states=GA&years=2024&actions_taken=1,3&loan_purposes=1"
```

That file has 154,350 applications. To keep the first test simple, we compare applicants recorded as Black or African American with applicants recorded as white, which leaves 108,018 rows. Black applicants are 30.2 percent of them.

```python
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

raw = pd.read_csv("ga_2024.csv", low_memory=False)
df = raw[raw["derived_race"].isin(["White", "Black or African American"])].copy()
df["black"] = (df["derived_race"] == "Black or African American").astype(int)
df["approved"] = (df["action_taken"] == 1).astype(int)
print(df.groupby("black")["approved"].mean().round(3))   # 0.872 white, 0.756 Black

NUM = ["loan_amount", "income", "property_value", "loan_term",
       "census_tract", "county_code", "tract_to_msa_income_percentage",
       "tract_owner_occupied_units", "tract_median_age_of_housing_units",
       "ffiec_msa_md_median_family_income"]
CAT = ["debt_to_income_ratio", "loan_type", "occupancy_type",
       "applicant_credit_score_type", "aus-1", "preapproval"]
FEATURES = NUM + CAT

X = df[FEATURES].copy()
for c in NUM:
    X[c] = pd.to_numeric(X[c], errors="coerce")
for c in CAT:
    X[c] = X[c].astype(str).astype("category")
A, y = df["black"], df["approved"]

X_tr, X_te, A_tr, A_te, y_tr, y_te = train_test_split(
    X, A, y, test_size=0.3, stratify=A, random_state=0)
```

Notice what is not in `FEATURES`: race, ethnicity, sex and age, plus fields that only exist after a decision, such as interest rate and denial reasons. HMDA also reports each tract's minority population percentage. That is race in aggregate, so it never goes into a model; we use it only to inspect proxies in Step 3. We keep the census tract code as a number, the way many tables store ZIP codes. Neighbouring tracts have neighbouring codes, so a tree model can still learn areas.

### Who Is Missing

Before you trust any result, look at who dropped out. In this file, 28,147 applications have "Race Not Available", and we also set aside Asian applicants, joint applications and smaller groups. Your conclusions cover only the people you kept. Write that down now, not at the end.

## Step 2: Train the Proxy Detector

The test is simple: train a model to predict the protected attribute from the features your real model uses. If it cannot beat a coin flip, little leaks. If it can, the information is there for your approval model to find.

```python
def detector(cols):
    m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0)
    m.fit(X_tr[cols], A_tr)
    return m, roc_auc_score(A_te, m.predict_proba(X_te[cols])[:, 1])

det, auc_all = detector(FEATURES)
print("Proxy detector AUC:", round(auc_all, 3))    # 0.855
```

### Reading the AUC

The **AUC** (area under the ROC curve) is the chance that the detector scores a randomly chosen Black applicant higher than a randomly chosen white applicant. 0.5 means it is guessing. 1.0 means it separates the groups perfectly.

Our detector scored **0.855** on held-out applications. From loan and location fields alone, it ranks a Black applicant above a white one 85.5 percent of the time. There is no official pass mark, but this rough scale, which I use in audits, helps conversations:

| Detector AUC | How much leaks | What to do |
|---|---|---|
| 0.50 to 0.60 | Little | Note it and monitor |
| 0.60 to 0.70 | Moderate | Rank features, check outcome gaps |
| 0.70 to 0.80 | Strong | Investigate before launch |
| Above 0.80 | Very strong | Treat the attribute as available to the model |

Always score the detector on a test set it did not train on. A detector scored on its own training data looks far more powerful than it is.

## Step 3: Rank the Features That Leak

The overall AUC tells you that something leaks. Now find out what. Use three views, because each one can mislead on its own.

- **AUC alone**: train the detector on one feature at a time. Easy to explain to anyone.
- **Mutual information**: how much knowing a feature reduces uncertainty about the attribute. It catches non-linear links and needs no model.
- **Permutation importance**: shuffle one feature in the test set and see how much the full detector's AUC drops. It shows what the detector actually relies on.

```python
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance

single = {c: detector([c])[1] for c in FEATURES}

sample = X_tr.sample(20000, random_state=0)
X_mi = sample.apply(lambda s: s.cat.codes if s.dtype == "category" else s).fillna(-1)
mi = mutual_info_classif(X_mi, A_tr.loc[sample.index],
                         discrete_features=[c in CAT for c in FEATURES], random_state=0)

perm = permutation_importance(det, X_te, A_te, scoring="roc_auc",
                              n_repeats=5, random_state=0, n_jobs=-1)

ranking = pd.DataFrame({"auc_alone": single,
                        "mutual_info": dict(zip(FEATURES, mi)),
                        "perm_drop": dict(zip(FEATURES, perm.importances_mean))})
print(ranking.sort_values("auc_alone", ascending=False).round(3))
```

The top of the table:

| Feature | AUC alone | Mutual information | Permutation drop |
|---|---|---|---|
| Census tract | 0.807 | 0.168 | 0.061 |
| County | 0.769 | 0.101 | 0.042 |
| Area median family income | 0.659 | 0.039 | 0.062 |
| Tract income vs area | 0.656 | 0.032 | 0.015 |
| Tract owner-occupied homes | 0.652 | 0.106 | 0.004 |
| Debt-to-income band | 0.639 | 0.024 | 0.014 |
| Loan type | 0.623 | 0.023 | 0.020 |
| Underwriting system | 0.603 | 0.016 | 0.005 |
| Income | 0.595 | 0.007 | 0.003 |
| Property value | 0.590 | 0.012 | 0.024 |

Census tract on its own reaches 0.807, almost as much as all sixteen features together. The six location features fill most of the top five places in every column.

### Why the Three Columns Disagree

Look at tract owner-occupied homes: high mutual information, almost no permutation drop. When features are correlated, permutation importance splits the credit between them. Shuffle one location feature and the detector leans on the others, so each looks unimportant. Area median family income, which takes one value per metro area, gets a large permutation drop for the opposite reason: it is a cheap way for the detector to know the region. Treat correlated features as a group, and never conclude a feature is harmless from permutation importance alone.

## Step 4: Inspect the Top Proxies

A ranking is not an explanation. Before you decide anything, look at what each proxy encodes.

```python
print(df.groupby("black")["tract_minority_population_percent"].median())

by_county = df.groupby("county_code")["black"].agg(["mean", "size"])
print(by_county[by_county["size"] > 1000].sort_values("mean"))

income = pd.to_numeric(df["income"], errors="coerce")
print(income.groupby(df["black"]).median())
print(pd.crosstab(df["loan_type"], df["black"], normalize="columns"))
```

What we found:

| Proxy | White applicants | Black applicants |
|---|---|---|
| Median minority share of the applicant's tract | 31.4% | 64.8% |
| Median reported income | $103,000 | $87,000 |
| Share with an FHA loan (loan type 2) | 18.5% | 36.9% |
| Share with a conventional loan (loan type 1) | 69.6% | 47.8% |

Among counties with more than 1,000 applications, Black applicants were 5 percent of the applicants in Forsyth and Hall counties and 78 to 80 percent in Rockdale and Clayton counties. Same state, same year, completely different pools.

Now ask three questions about each top proxy:

1. **Is it a legitimate predictor of the outcome?** Income and debt-to-income genuinely relate to whether someone can repay. Census tract relates to repayment mostly through things you could measure directly.
2. **Does it carry history?** A tract's makeup today reflects redlining and lending decisions from decades ago. A model trained on that history learns it.
3. **Is there a less discriminatory alternative?** Could you measure the legitimate part directly, for example the property's appraised value instead of its location?

In hiring, the same questions apply. A school name may stand for skill, or for who could afford to attend. An employment gap may stand for unreliability, or for caring for a child or recovering from an illness. Ask what the feature is meant to measure, and whether there is a fairer way to measure it.

## Step 5: Measure Outcome Gaps With and Without the Proxies

Leakage matters only if it changes decisions. Train the approval model twice, once with all features and once without the six location features, and compare approval rates by group. We set each model's cut-off so it approves the same share of applicants as the training data, so the comparison is fair.

```python
GEO = ["census_tract", "county_code", "tract_to_msa_income_percentage",
       "tract_owner_occupied_units", "tract_median_age_of_housing_units",
       "ffiec_msa_md_median_family_income"]
NO_GEO = [c for c in FEATURES if c not in GEO]

def approval_model(cols):
    m = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0)
    m.fit(X_tr[cols], y_tr)
    cut = np.quantile(m.predict_proba(X_tr[cols])[:, 1], 1 - y_tr.mean())
    score = m.predict_proba(X_te[cols])[:, 1]
    return (score >= cut).astype(int), roc_auc_score(y_te, score)

def gap(pred, groups):
    rates = pd.Series(pred).groupby(groups.values).mean()
    return rates[0], rates[1], rates[0] - rates[1], rates[1] / rates[0]

for name, cols in [("all features", FEATURES), ("no location", NO_GEO)]:
    pred, auc = approval_model(cols)
    print(name, round(auc, 3), [round(v, 3) for v in gap(pred, A_te)])

print("Detector AUC, no location:", round(detector(NO_GEO)[1], 3))   # 0.73
```

| Model | Approval AUC | White approval | Black approval | Gap | Ratio |
|---|---|---|---|---|---|
| All features | 0.883 | 86.2% | 79.3% | 6.9 points | 0.920 |
| No location features | 0.879 | 86.0% | 79.8% | 6.2 points | 0.928 |

Dropping all six location features cost 0.004 of approval AUC and narrowed the gap by 0.7 points. Is that change real or noise? Resample the test set with replacement many times and recompute it each time:

```python
p_all, _ = approval_model(FEATURES)
p_geo, _ = approval_model(NO_GEO)
a = A_te.to_numpy()
rng = np.random.default_rng(0)
change = []
for _ in range(1000):
    i = rng.integers(0, len(a), len(a))
    g_all = p_all[i][a[i] == 0].mean() - p_all[i][a[i] == 1].mean()
    g_geo = p_geo[i][a[i] == 0].mean() - p_geo[i][a[i] == 1].mean()
    change.append(g_all - g_geo)
print(np.percentile(change, [2.5, 97.5]).round(3))   # [0.003 0.011]
```

The 95 percent range runs from 0.3 to 1.1 points, so the change is real but small.

### Why Dropping Was Not Enough

Run the detector again without location and it still scores **0.73**. The leak moved. Permutation importance on the new detector puts property value, loan amount, loan type and debt-to-income band at the top. Remove the strongest proxy and the model leans on the next one, because the information was spread across many features all along. This is the heart of the guide: deleting columns rearranges the leak, it rarely removes it.

### What the Gap Does and Does Not Prove

A 6.9-point gap is not proof of discrimination. HMDA does not include credit scores, and some of the gap may reflect legitimate differences in risk. It is also not proof of fairness when it shrinks. What the test does prove is that the model can tell groups apart without the race column, and how much its decisions move when you take its strongest proxies away. That is the evidence a decision needs.

## Step 6: Decide What to Do

There is no single right answer. Pick per proxy, and write down why.

| Option | When it fits | Watch out for |
|---|---|---|
| **Drop** | The feature adds little accuracy and leaks a lot | The leak moves to other features; re-run the detector |
| **Transform** | The feature has a legitimate core you can measure directly | Coarser versions, like county instead of tract, often still leak |
| **Constrain** | Proxies are spread across many features you need | Mitigation methods trade some accuracy; check each group's errors |
| **Keep and document** | The feature is strongly tied to the outcome and has no fairer substitute | You must be able to justify it and show you looked for alternatives |

For constraining, fairness-aware training such as Fairlearn's reduction methods limits the gap directly instead of guessing which columns cause it. Our guide [Audit a Model for Bias with Fairlearn](/guides/audit-a-model-for-bias-with-fairlearn-a-step-by-step-fairness-check-in-python) walks through it on a credit dataset.

In our example, a reasonable decision is: drop census tract and county, because removing all six location features cost only 0.004 of approval AUC (re-run the comparison with just those two removed to confirm); keep income and debt-to-income, which are core underwriting inputs; test a constrained model to close more of the gap; and document the remaining 0.73 detector AUC as a known limit.

## The Legal Context, Briefly

This is not legal advice; talk to your counsel. In the United States, **disparate impact** is the idea that a neutral-looking practice can be unlawful if it falls more heavily on a protected group and is not justified, or if a less discriminatory alternative exists. That is exactly the kind of practice a proxy creates.

The federal picture has changed a lot since 2025. An April 2025 executive order told federal agencies to deprioritise disparate impact in enforcement. The CFPB removed the effects test from Regulation B, which implements the Equal Credit Opportunity Act, with effect from July 2026, and that rule is being challenged in court. HUD has proposed removing its Fair Housing Act disparate impact rule. At the same time, the Supreme Court recognised disparate impact under the Fair Housing Act in 2015. In employment it has been part of Title VII of the Civil Rights Act since the Supreme Court's 1971 Griggs v. Duke Power decision, and Congress wrote it into the statute in 1991. Many state regulators still use it. New York City requires bias audits for automated hiring tools.

The practical lesson does not change with the politics: courts, states and your own customers can still ask what your model does to different groups. A proxy check is cheap evidence to have.

## Step 7: Write the Proxy Report

Keep it to one page that someone outside the data team can read.

```text
PROXY CHECK REPORT
Model: Mortgage approval model, version 2      Date: [date]
Data: 2024 Georgia HMDA home purchase applications, 108,018 rows
      (white and Black applicants; 28,147 "Race Not Available" excluded)
Protected attribute tested: race (Black vs white). Not used as a model input.

1. How much leaks
   Proxy detector AUC: 0.855 with all features, 0.73 without location.

2. Top proxies
   Census tract (AUC alone 0.807), county (0.769), area income (0.659).
   Cause: residential segregation in where applicants buy homes.

3. Effect on decisions
   Approval gap 6.9 points (all features), 6.2 points (no location).
   Approval AUC 0.883 vs 0.879.

4. Decision
   Drop census tract and county. Keep income and debt-to-income.
   Test a constrained model before launch.

5. Limits
   Only two groups tested. No credit scores in the data.
   Re-run this check at every retrain and every quarter.

Owner: [name]     Reviewer: [name]
```

## Common Mistakes

→ Treating a missing column as proof of fairness. Our model never saw race and still had a 6.9-point gap.

→ Throwing away the protected attribute along with the column. Keep it securely for testing, or you cannot run this check at all.

→ Dropping the top proxy and stopping. Re-run the detector every time you remove something; the leak usually moves.

→ Trusting permutation importance alone. Correlated features hide each other.

→ Scoring the detector on its training data, which inflates the AUC.

→ Ignoring who is missing. Excluded rows, like "Race Not Available", can change the picture.

→ Testing only two groups. Repeat for every group you can, and for combinations such as race and sex.

→ Treating the detector AUC as a legal verdict. It measures leakage, not intent or justification.

## Action Checklist

- [ ] Record the protected attributes for your audit data, stored separately from model inputs.
- [ ] List who is missing from the data and why.
- [ ] Train a proxy detector and report its AUC on held-out data.
- [ ] Rank features by AUC alone, mutual information and permutation importance.
- [ ] Inspect the top five proxies: what they encode, and whether a fairer measure exists.
- [ ] Compare outcome gaps and accuracy with and without the top proxies.
- [ ] Re-run the detector after every removal.
- [ ] Decide per proxy: drop, transform, constrain or keep with a reason.
- [ ] Write the one-page proxy report and get it reviewed.
- [ ] Schedule the check for every retrain.

## What to Do Next

Take a model you already own and run Step 2 this week. It takes ten lines of code and one honest number. If the detector scores above 0.7, work through the ranking and the outcome comparison before your next release, then add a constrained model to the comparison. Removing the race column was never the finish line. It is where the real questions start: who's in the data, who isn't, and what your features already know about them.
