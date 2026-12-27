## Introduction

Picture two neighbours who apply for the same credit card on the same morning. Same income, same spotless repayment record. One gets a yes in seconds. The other gets a polite letter saying no. Nobody at the bank decided that. A model did, and nobody has yet asked whether it treats people like these two neighbours the same way.

A **fairness audit** is how you ask. It is a structured check of whether a model's decisions and mistakes fall evenly across groups of people, such as women and men, or younger and older applicants. You measure, you compare, you decide what to do about any gaps, and you write it all down so others can check your work.

This guide walks you through a complete fairness audit in Python with **Fairlearn**, the open-source fairness toolkit, using a credit-style example on a public dataset. Every number you see below came from running the code in this guide. Before we trust a model, let's ask who it learned from, and who it left out.

### Who This Guide Is for

This guide is for data scientists, machine learning engineers and analysts who already train classifiers with scikit-learn and now need to show that a model is fair enough to ship. It also suits risk, compliance and product people who want to understand what the technical team is measuring and why.

### What You Need

- Python 3.12 or newer. Fairlearn 0.16, released in December 2026, needs it.
- Comfort with pandas and scikit-learn: splitting data, fitting a model, calling `predict`.
- About an hour, and an internet connection the first time, because the dataset downloads from OpenML.

Set up a clean environment first:

```bash
python -m venv fair-env
source fair-env/bin/activate      # on Windows: fair-env\Scripts\activate
pip install fairlearn scikit-learn pandas matplotlib
```

### What You Will Build

By the end you will have a trained baseline model, a table of metrics for every group, two headline fairness numbers you can explain to anyone, a chart, two mitigated models with their accuracy cost, and a one-page audit note. You will also have a small function you can run every month after launch.

## What a Fairness Audit Can and Cannot Prove

Before writing a line of code, be honest with yourself and your stakeholders about what this exercise can deliver. A fairness audit is a measurement, not a certificate.

### What It Can Show

→ Whether the model approves some groups more often than others.
→ Whether the model's mistakes, wrongly approving or wrongly refusing, land more heavily on some groups.
→ How big those gaps are, and whether they shrink when you apply a mitigation technique.
→ What each fix costs in overall accuracy.

### What It Cannot Prove

→ It cannot prove a model is "fair" in every sense. There are several definitions of fairness, and you will see later that they can conflict.
→ It cannot see groups you did not measure. If you only check sex, you know nothing about disability or language.
→ It cannot fix biased labels. If past decisions were unfair and you trained on them, the model can look accurate while repeating that unfairness.
→ It cannot replace judgement about whether the model should be used at all, or whether people can appeal its decisions.

Keep both lists in your audit note. Readers trust an audit more when it states its limits plainly.

## Choosing Sensitive Features

**Sensitive features** are the characteristics you audit by, such as sex, age, race or disability. Fairlearn calls them `sensitive_features`, and every assessment function takes them as an argument.

### Why You Need the Very Data You Want to Protect

Many teams' first instinct is to delete the sensitive column so the model "cannot discriminate". That feels responsible, but it leaves you blind. To check whether women are refused more often than men, you have to know who is a woman and who is a man. So keep sensitive features for the audit, even when you do not feed them to the model. Store them securely, limit who can see them and record why you hold them; laws on collecting and using this data differ by country, so involve your privacy and compliance colleagues early.

### Picking Groups That Make Sense

- Start with the characteristics your local anti-discrimination law protects and those your organisation has committed to.
- Turn continuous values into meaningful bands. We will split age into under 30, 30 to 44, and 45 and over.
- Check group sizes before you trust any number. A group of 40 people gives jumpy results.
- Plan to look at combinations, such as younger women, later in the audit.

## Step One: Train a Baseline with scikit-learn

Our example uses the "default of credit card clients" dataset: 30,000 card holders of a bank in Taiwan from 2005, available through `fairlearn.datasets.fetch_credit_card`. The raw label says whether a client defaulted on the next payment. We flip it so that 1 means "repaid", and treat the model's prediction of 1 as "approve". It is a stand-in for an approval decision, not a real lending system, but it behaves like one.

```python
import pandas as pd
from fairlearn.datasets import fetch_credit_card
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

X, y = fetch_credit_card(return_X_y=True, as_frame=True)

# The raw label is 1 = defaulted. Flip it so 1 = repaid, our "approve".
y = (y.astype(int) == 0).astype(int)

# Sensitive features, kept for the audit
sex = X["SEX"].map({1: "male", 2: "female"}).rename("sex")
age_band = pd.cut(X["AGE"], bins=[0, 29, 44, 120],
                  labels=["under 30", "30-44", "45+"]).rename("age_band")

# The model does not get SEX as an input
X_model = X.drop(columns=["SEX"])

(X_train, X_test, y_train, y_test,
 sex_train, sex_test, age_train, age_test) = train_test_split(
    X_model, y, sex, age_band,
    test_size=0.3, stratify=y, random_state=42)

model = HistGradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
```

On our run this printed an accuracy of 0.824. Your numbers may differ slightly with other library versions, but the pattern should hold. Notice two choices: we split the sensitive features alongside the data so every row stays matched, and we kept age in the model because age is a normal credit input in many places. Whether it should be is a policy question for your organisation, and exactly the kind of thing the audit note records.

## Step Two: Measure Each Group with MetricFrame

`MetricFrame` is the heart of Fairlearn's assessment tools. You give it a set of metrics, the true labels, the predictions and the sensitive feature, and it computes every metric overall and for each group.

```python
from fairlearn.metrics import (MetricFrame, selection_rate, count,
                               false_positive_rate, false_negative_rate)

metrics = {
    "accuracy": accuracy_score,
    "selection_rate": selection_rate,
    "false_positive_rate": false_positive_rate,
    "false_negative_rate": false_negative_rate,
    "count": count,
}

mf_age = MetricFrame(metrics=metrics, y_true=y_test, y_pred=y_pred,
                     sensitive_features=age_test)

print(mf_age.overall.round(3))
print(mf_age.by_group.round(3))
print(mf_age.difference().round(3))   # largest gap between groups
print(mf_age.ratio().round(3))        # smallest group / largest group
```

### Reading the Table

Here is what the `by_group` table showed for age:

| Age band | Accuracy | Approval rate | False positive rate | False negative rate | People |
|---|---|---|---|---|---|
| Under 30 | 0.821 | 0.868 | 0.602 | 0.053 | 2,873 |
| 30-44 | 0.829 | 0.894 | 0.653 | 0.042 | 4,557 |
| 45+ | 0.815 | 0.873 | 0.622 | 0.048 | 1,570 |

In credit language, the **selection rate** is the approval rate. A **false positive** is someone approved who then defaulted, and a **false negative** is someone refused who would have repaid. The harm of a false negative falls on the applicant, who loses access to credit they could handle. The harm of a false positive falls on the lender, and often on the borrower too, who is pushed into debt they cannot carry.

Two things stand out. The 30 to 44 group is approved most often, and it also has the highest false positive rate. And across every group, the model approves about six in ten people who go on to default. That second finding is not a fairness gap at all; it is a weak model for everyone. A good audit reports both.

## Step Three: Demographic Parity and Equalized Odds

Tables of numbers are hard to act on, so most audits summarise them with one or two headline fairness measures. Fairlearn gives you each as a difference and a ratio.

```python
from fairlearn.metrics import (demographic_parity_difference,
                               demographic_parity_ratio,
                               equalized_odds_difference,
                               equalized_odds_ratio)

for name, groups in [("sex", sex_test), ("age band", age_test)]:
    print(name,
          "| DP diff", round(demographic_parity_difference(
              y_test, y_pred, sensitive_features=groups), 3),
          "| DP ratio", round(demographic_parity_ratio(
              y_test, y_pred, sensitive_features=groups), 3),
          "| EO diff", round(equalized_odds_difference(
              y_test, y_pred, sensitive_features=groups), 3),
          "| EO ratio", round(equalized_odds_ratio(
              y_test, y_pred, sensitive_features=groups), 3))
```

For sex we got a demographic parity difference of 0.022 and an equalized odds difference of 0.020. For age band we got 0.026 and 0.051.

### Demographic Parity in Plain Words

**Demographic parity** asks: does every group get approved at the same rate, whatever their repayment history? A difference of 0.026 means the most-approved age band is approved 2.6 percentage points more often than the least-approved one. A ratio of 0.971 means the least-approved group's approval rate is 97.1% of the most-approved group's.

### Equalized Odds in Plain Words

**Equalized odds** asks a sharper question: among people who would repay, is every group approved at the same rate? And among people who would default, is every group wrongly approved at the same rate? It compares the true positive and false positive rates, and reports the bigger of the two gaps. Our age result of 0.051 comes from the false positive rates: 0.653 for 30 to 44 against 0.602 for under 30.

### Differences and Ratios

A difference is easy to picture as percentage points. A ratio is useful when rates are small, because a gap of 0.02 matters far more when approval rates are 0.05 than when they are 0.90. Some teams borrow the "four-fifths rule" from United States employment guidance, flagging any ratio below 0.8. It is a rule of thumb from hiring, not a legal pass mark for credit, so agree your own thresholds and write down why.

| Measure | Question it answers | Fairlearn function | Perfect score | Our age result |
|---|---|---|---|---|
| Demographic parity difference | Are groups approved at the same rate? | `demographic_parity_difference` | 0 | 0.026 |
| Demographic parity ratio | Same, as a proportion | `demographic_parity_ratio` | 1 | 0.971 |
| Equalized odds difference | Are mistakes spread evenly? | `equalized_odds_difference` | 0 | 0.051 |
| Equalized odds ratio | Same, as a proportion | `equalized_odds_ratio` | 1 | 0.922 |
| False negative rate difference | Are good payers refused equally? | `false_negative_rate_difference` | 0 | 0.010 |

### Why You Cannot Satisfy Every Definition at Once

Here is the uncomfortable truth every auditor must explain. In our test data, 79.3% of women repaid against 75.7% of men. When true repayment rates differ between groups, a model that is accurate will approve the groups at different rates, which breaks demographic parity. Force equal approval rates and the model must make more mistakes for someone, which breaks equalized odds. Researchers have shown that, apart from trivial cases, you cannot satisfy every fairness definition at the same time when base rates differ.

So the real question is not "is this model fair?" but "which kind of fairness matters most for this decision, and why?" For credit, many teams care most about equal treatment of people who would actually repay, which points to equalized odds or equal opportunity. Write your choice in the audit note.

## Step Four: Plot the Group Metrics

A chart helps non-technical readers see the gaps in seconds. `MetricFrame.by_group` is a pandas DataFrame, so you can plot it directly.

```python
import matplotlib.pyplot as plt

mf_age.by_group[["accuracy", "selection_rate",
                 "false_positive_rate", "false_negative_rate"]].plot.bar(
    subplots=True, layout=[2, 2], legend=False,
    figsize=[10, 7], rot=0, title="Model metrics by age band")
plt.tight_layout()
plt.savefig("metrics_by_age_band.png", dpi=150)
```

### Make the Chart Honest

- Start the y-axis at zero for rates, or tiny gaps look like cliffs.
- Show group sizes in the caption so readers know which bars rest on fewer people.
- Use the same group order in every chart and table.
- Fairlearn also offers `plot_model_comparison` to plot accuracy against a fairness measure for several models at once.

## Step Five: Mitigate and Count the Cost

Our age gaps are modest, but the false positive gap of 0.051 crosses the 0.05 limit our imaginary bank set itself, so we will try two of Fairlearn's mitigation approaches and see what each costs.

### Post-Processing with ThresholdOptimizer

`ThresholdOptimizer` leaves your trained model alone and learns a separate decision threshold for each group so that the chosen fairness constraint holds as closely as possible.

```python
from fairlearn.postprocessing import ThresholdOptimizer

postprocessed = ThresholdOptimizer(
    estimator=model,
    constraints="equalized_odds",
    objective="accuracy_score",
    predict_method="predict_proba",
    prefit=True,
)
postprocessed.fit(X_train, y_train, sensitive_features=age_train)
y_post = postprocessed.predict(X_test, sensitive_features=age_test,
                               random_state=42)
```

Three things to know. Its predictions are partly randomised, so pass a `random_state` if you want repeatable results. It needs the sensitive feature at prediction time, which means your live system must know each applicant's group and treat groups differently; check with your legal team that this is allowed where you operate. And to keep the example short we fitted the thresholds on the training data. In a real audit, hold back a separate validation set for this step, because a model's scores on the data it learned from are more confident than its scores on new applicants, and thresholds tuned on them can miss on live data.

### Reductions with ExponentiatedGradient

`ExponentiatedGradient` takes the other route. It retrains the model many times with reweighted data and returns a mix of models that meets the constraint during training. It does not need the sensitive feature when making predictions.

```python
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds

reduction = ExponentiatedGradient(
    HistGradientBoostingClassifier(random_state=42),
    constraints=EqualizedOdds(difference_bound=0.01),
)
reduction.fit(X_train, y_train, sensitive_features=age_train)
y_red = reduction.predict(X_test, random_state=42)
```

### Comparing the Results

```python
rows = []
for name, pred in [("Baseline", y_pred),
                   ("ThresholdOptimizer", y_post),
                   ("ExponentiatedGradient", y_red)]:
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "dp_difference": demographic_parity_difference(
            y_test, pred, sensitive_features=age_test),
        "eo_difference": equalized_odds_difference(
            y_test, pred, sensitive_features=age_test),
    })
print(pd.DataFrame(rows).round(3))
```

| Model | Accuracy | Demographic parity difference | Equalized odds difference |
|---|---|---|---|
| Baseline | 0.824 | 0.026 | 0.051 |
| ThresholdOptimizer | 0.823 | 0.002 | 0.020 |
| ExponentiatedGradient | 0.823 | 0.012 | 0.037 |

On this data both methods narrowed the gaps for a tenth of a point of accuracy. ThresholdOptimizer closed more of the gap but needs age at decision time; ExponentiatedGradient closed less but does not.

### Look at Who Pays for the Fix

Overall accuracy hides who carries the cost, so build a `MetricFrame` for the mitigated predictions too. After ThresholdOptimizer, approval rates levelled out at 0.865 for under 30, 0.863 for 30 to 44 and 0.865 for 45 and over. The false positive rate for the 30 to 44 band fell from 0.653 to 0.586. But that band's false negative rate rose from 0.042 to 0.063: more good payers aged 30 to 44 were refused. That may be the right trade, but it is a trade, and the people affected deserve to have it written down. Do not expect it to be this cheap every time. When gaps are large, mitigation can cost real accuracy, and the decision about how much to pay belongs to people, not to the code. Always re-run the full `MetricFrame` on the mitigated model too, because fixing one measure can quietly worsen another.

## Step Six: Write an Audit Note Anyone Can Follow

The audit is not finished until someone outside the data team can read what you did. Aim for one page, short sentences and no unexplained jargon.

### A Template You Can Copy

```text
FAIRNESS AUDIT NOTE
Model: Card approval model, version 3
Date: [date]          Auditor: [name]          Reviewer: [name]

1. What we tested
   Whether approvals and mistakes differ by sex and by age band
   (under 30, 30-44, 45+) on 9,000 held-out applicants.

2. What we found
   - Approval rates were close: 86.8% to 89.4% across age bands.
   - People aged 30-44 who went on to default were approved more often
     (65.3%) than under-30s who defaulted (60.2%). This crossed our
     5-point limit.
   - Across all groups, the model approves about 6 in 10 people who
     later default. This is a model quality problem for everyone.

3. What we decided
   - Use the ExponentiatedGradient model: gap down to 3.7 points,
     accuracy unchanged to two decimal places, no age needed at
     decision time.
   - Improve the model's ability to spot likely defaults before launch.
   - Re-run this audit monthly; alert if any gap passes 5 points.

4. Limits
   We did not test disability, language or income groups, because we
   do not hold that data. Our labels come from past decisions and may
   carry past bias.
```

Notice the structure: what was tested, what was found, what was decided. A reader who stops after three lines still knows the essentials.

## Intersectional Groups and Small Samples

Bias often hides where groups overlap. A model can look fine for women and fine for older people while treating older women badly. Pass several sensitive features to `MetricFrame` as a DataFrame and it reports every combination.

```python
both = pd.DataFrame({"sex": sex_test, "age_band": age_test})

mf_both = MetricFrame(
    metrics={"selection_rate": selection_rate, "count": count},
    y_true=y_test, y_pred=y_pred,
    sensitive_features=both,
)
print(mf_both.by_group.round(3))

# Bootstrap a 95% range for each group's approval rate
mf_ci = MetricFrame(
    metrics=selection_rate, y_true=y_test, y_pred=y_pred,
    sensitive_features=both,
    n_boot=200, ci_quantiles=[0.025, 0.975], random_state=1,
)
low, high = mf_ci.by_group_ci
print(pd.DataFrame({"low": low, "high": high}).round(3))
```

### Why Small Groups Need Caution

Our smallest combination, men aged 45 and over, had 733 people and an approval rate of 0.857, with a bootstrap range of roughly 0.832 to 0.884. The largest, women aged 30 to 44, had 2,694 people and a much tighter range. Every extra feature you add splits the data thinner. Report group sizes beside every number, show uncertainty ranges for small groups, and treat a gap between two overlapping ranges as a reason to collect more data, not as proof either way.

## Monitoring After Launch

A model that passed its audit in December can drift by June. Applicants change, the economy changes, and the people the model refuses never generate repayment data, so its blind spots can grow quietly. Build a small check into your monthly reporting.

```python
def monthly_fairness_check(y_true, y_pred, groups, limit=0.05):
    """Return the month's gaps and whether any crossed the limit."""
    result = {
        "dp_difference": demographic_parity_difference(
            y_true, y_pred, sensitive_features=groups),
        "eo_difference": equalized_odds_difference(
            y_true, y_pred, sensitive_features=groups),
        "smallest_group": int(pd.Series(groups).value_counts().min()),
    }
    result["alert"] = max(result["dp_difference"],
                          result["eo_difference"]) > limit
    return result

print(monthly_fairness_check(y_test, y_pred, age_test))
```

Run on our baseline, it raised an alert because the equalized odds gap of 0.051 passed the 0.05 limit. In production, remember that outcomes arrive late; you only learn who defaulted months after the decision. Track approval rates by group every month, and the error-based measures once outcomes come in.

### What to Watch Each Month

- Approval rate by group, and the demographic parity difference.
- Equalized odds difference once repayment outcomes arrive.
- Group sizes, so a shrinking group does not hide behind noisy numbers.
- Appeals and complaints by group, which often show problems before metrics do.

## Common Mistakes

### Dropping the Feature and Calling the Model Fair

Removing sex or race from the inputs does not make a model fair. Other columns can carry the same information, and you lose the ability to check. Our model never saw sex, yet its approval rates still differed by sex.

### Ignoring Proxies Such as Postcode

A **proxy** is a feature that stands in for a sensitive one. Postcode can track race and income, a first name can hint at sex or ethnicity, and spending patterns can reveal age. A taxi map drawn only in Sandton won't get you around Soweto. Check how well each feature predicts your sensitive features, and ask whether a strong proxy truly belongs in the model.

### Other Traps to Avoid

- Reporting one fairness number and hiding the rest.
- Auditing on training data instead of held-out test data.
- Trusting results for tiny groups without uncertainty ranges.
- Applying a mitigation and never re-checking the other measures.
- Treating the audit as a one-off instead of a monthly habit.

## Fairness Audit Checklist

- [ ] Write down the decision, who it affects and what harm each mistake causes.
- [ ] Choose sensitive features and bands, and record why.
- [ ] Store sensitive data securely, with access limited and the purpose recorded.
- [ ] Train a baseline and keep a held-out test set.
- [ ] Build a `MetricFrame` with accuracy, selection rate, false positive and false negative rates, and counts.
- [ ] Compute demographic parity and equalized odds, as differences and ratios.
- [ ] Choose which fairness definition matters most, and explain why.
- [ ] Plot group metrics with group sizes shown.
- [ ] Check intersectional groups and add bootstrap ranges for small ones.
- [ ] Look for proxies such as postcode.
- [ ] Try at least one mitigation and record its accuracy cost.
- [ ] Re-run the full assessment on the mitigated model.
- [ ] Write the audit note: tested, found, decided, limits.
- [ ] Schedule monthly monitoring with an alert threshold.

## Key Takeaways

- A fairness audit measures how a model's decisions and mistakes fall across groups; it cannot certify a model as fair in every sense.
- You need sensitive features to audit, even when the model does not use them.
- `MetricFrame` gives you every metric per group in one object; demographic parity and equalized odds turn it into headline numbers.
- When base rates differ, fairness definitions conflict, so choose one deliberately and explain why.
- `ThresholdOptimizer` and `ExponentiatedGradient` can narrow gaps; always measure what they cost and re-check everything.
- A clear audit note and monthly monitoring turn a one-off check into accountability.

## Wrapping Up

Go back to those two neighbours with the same income and the same record. A fairness audit will not tell you everything about why one got a yes and the other a no, but it will tell you whether that pattern repeats across whole groups, how big it is, and what fixing it would cost. That is enough to make a decision you can defend in plain words.

Run the code in this guide end to end on the credit dataset, then point it at your own model. Start with one sensitive feature, write your first audit note this week, and put the monthly check in the calendar. For deeper reading, the [Fairlearn user guide on assessment](https://fairlearn.org/main/user_guide/assessment/index.html) and the [user guide on mitigation](https://fairlearn.org/main/user_guide/mitigation/index.html) explain every function used here. Umuntu ngumuntu ngabantu: we grow through each other, and our models should too.
