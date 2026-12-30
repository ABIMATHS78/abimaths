## Introduction: The Model That Memorised the Exam

**Every Thursday evening in Kraków, someone in my workshop trains a model that scores 100% and then fails.** The person stares at the screen: a perfect score on the training data, and then a much worse score on data the model has never seen. "But it was perfect a minute ago!"

That is **overfitting**, and it is the most important idea in machine learning for a beginner to understand. A model that overfits has memorised its training examples instead of learning the pattern behind them. It is like a student who learns last year's exam answers by heart. Give them last year's paper and they get full marks. Give them a new paper on the same topic and they struggle.

The good news is that you do not have to guess whether your model is overfitting. You can **see** it. Two simple plots, the **validation curve** and the **learning curve**, show you in one picture whether your model is too simple, too complex, about right, or hungry for more data.

In this workshop you will train a decision tree at depths from 1 to 20, plot training and validation scores side by side, find the sweet spot, ask whether more data would help, and fix an overfitting tree in three different ways. Every number below comes from running this exact code with scikit-learn 1.10 in December 2026, so you can check your results against mine.

## Who This Guide Is for and What You Need

This guide is for complete beginners who can run a few lines of Python. You do not need any maths beyond "a bigger score is better".

By the end of the hour you will have:

* a validation curve that shows the exact depth where your tree starts to memorise,
* a learning curve that answers "would more data help?",
* a fixed model with an honest test score,
* and a feeling for the four classic curve shapes that you will recognise in every project after this one.

### What to Install

scikit-learn 1.10 needs Python 3.12 or newer. Create a fresh environment and install two libraries:

```bash
python -m venv curves-env
source curves-env/bin/activate      # on Windows: curves-env\Scripts\activate
pip install scikit-learn matplotlib
```

A Jupyter notebook is the most comfortable place to follow along; in a plain script, keep the `plt.show()` lines.

## Three Ideas Before We Start

Let us demystify three words that you will see in every step.

| Idea | Plain meaning | What it tells you |
|---|---|---|
| **Training score** | Accuracy on the examples the model learned from | How well it memorised |
| **Validation score** | Accuracy on examples held back during training | How well it generalises to new data |
| **Cross-validation** | Split the training data into 5 parts, train on 4, score on the fifth, repeat 5 times, average | A steadier validation score than one lucky split |

The whole workshop rests on one sentence: **the gap between the training score and the validation score is the size of the memorising.** A small gap with high scores is what we want. A big gap means overfitting. Two low scores close together mean the model is too simple to learn the pattern at all.

## Step 1: Make a Small Dataset and Lock Away a Test Set

We will use `make_moons`, a small dataset built into scikit-learn: two interleaving half-moons of points in two colours (two classes), with some noise so they overlap. I use it in my workshops because you can draw it, so you can literally see what the model learns. At the end you will repeat everything on a real medical dataset.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=600, noise=0.35, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print(X_train.shape, X_test.shape)   # (480, 2) (120, 2)
```

We now have 480 training points and 120 test points, half of each colour. **Put the test set in a drawer and do not touch it until the very last step.** Every decision we make, which depth, which setting, will use only the training data. If you peek at the test set while choosing, its score stops being honest.

## Step 2: Train One Tree That Is Too Simple and One That Is Too Complex

A decision tree asks a series of yes/no questions, such as "is the first feature greater than 0.3?" The `max_depth` setting limits how many questions in a row it may ask. Depth 1 means one question. No limit means it keeps asking until every training point sits in a pure group. Think of `max_depth` as a dial that turns the model from simple to complex.

```python
from sklearn.tree import DecisionTreeClassifier

for depth in [1, None]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_train, y_train)
    print(depth, model.get_depth(), model.get_n_leaves(),
          round(model.score(X_train, y_train), 3), round(model.score(X_test, y_test), 3))
```

| max_depth | Real depth | Leaves | Training score | Test score |
|---|---|---|---|---|
| 1 | 1 | 2 | 0.787 | 0.775 |
| None (no limit) | 17 | 78 | 1.000 | 0.833 |

Look at the second row. The unlimited tree grew 17 levels deep with 78 leaves, and it gets every single training point right. Then it scores 0.833 on new data. That 17-point gap is memorising.

The first row is the opposite problem. One question cannot follow the curve of the moons, so both scores are low and close together. That is **underfitting**.

(I printed the test score here only to show you the problem. From now on it goes back in the drawer.)

### See It as a Picture

Because our data has two features, you can draw what each tree has learned:

```python
from sklearn.inspection import DecisionBoundaryDisplay

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, depth in zip(axes, [1, 2, 20]):
    model = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_train, y_train)
    DecisionBoundaryDisplay.from_estimator(model, X_train, ax=ax,
                                           response_method="predict", alpha=0.3)
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=10, edgecolor="k")
    ax.set_title(f"max_depth={depth}")
plt.show()
```

| Panel | What you will see |
|---|---|
| max_depth=1 | One straight line across the plot. Many points on the wrong side. |
| max_depth=2 | A few straight edges that roughly follow the two moons. |
| max_depth=20 | Thin slivers and tiny boxes carved around single noisy points. |

Those tiny boxes in the third panel are the memorising, made visible. New points falling inside them will often be wrong.

## Step 3: Draw the Validation Curve

Two trees tell part of the story. The validation curve tells all of it: it trains the tree at every depth from 1 to 20 and records both scores, using 5-fold cross-validation on the training data only.

```python
from sklearn.model_selection import StratifiedKFold, validation_curve

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
depths = np.arange(1, 21)

train_scores, val_scores = validation_curve(
    DecisionTreeClassifier(random_state=0), X_train, y_train,
    param_name="max_depth", param_range=depths, cv=cv, scoring="accuracy")

for d, tr, va in zip(depths, train_scores.mean(axis=1), val_scores.mean(axis=1)):
    print(f"depth {d:2d}  train {tr:.3f}  validation {va:.3f}  gap {tr - va:.3f}")
```

Each result has 5 columns, one per fold, so we average them with `.mean(axis=1)`. Here are my results for selected depths:

| Depth | Training score | Validation score | Gap |
|---|---|---|---|
| 1 | 0.790 | 0.752 | 0.037 |
| 2 | 0.885 | 0.856 | 0.029 |
| 3 | 0.885 | 0.856 | 0.029 |
| 4 | 0.890 | 0.848 | 0.042 |
| 6 | 0.922 | 0.842 | 0.080 |
| 8 | 0.947 | 0.842 | 0.106 |
| 12 | 0.986 | 0.823 | 0.163 |
| 17 to 20 | 1.000 | 0.802 | 0.198 |

To plot it in one line, use the display class:

```python
from sklearn.model_selection import ValidationCurveDisplay

ValidationCurveDisplay.from_estimator(
    DecisionTreeClassifier(random_state=0), X_train, y_train,
    param_name="max_depth", param_range=depths, cv=cv, score_type="both")
plt.show()
```

One small surprise: the legend says "Train" and "Test". In this plot "Test" means the cross-validation folds, not the test set in your drawer. The shaded bands around each line show how much the score varied across the 5 folds.

## Step 4: Read the Curve and Find the Sweet Spot

Read the plot from left to right, like a story.

→ **On the left (depth 1):** both lines are low and close together. The model is too simple. This is the underfitting zone.

→ **Around depth 2 to 3:** the validation line reaches its peak, 0.856, and the gap is the smallest it ever gets. This is the **sweet spot**.

→ **On the right (depth 6 and up):** the training line keeps climbing towards 1.000, but the validation line slowly sinks to 0.802. The lines split apart like the two arms of a pair of scissors opening. This is the overfitting zone.

Depths 2 and 3 tie on validation score. When two settings tie, **choose the simpler one**. A simpler model is easier to explain and usually more robust on new data. So our choice from this curve is `max_depth=2`.

Notice what a single score would have hidden: try only depth 20 and you see 1.000 on training. The curve shows that every depth past 3 scored lower on new data than depth 3 did.

## Step 5: Draw the Learning Curve to Ask "Would More Data Help?"

Before you label another thousand examples, ask the learning curve. It trains the same model on bigger and bigger slices of the training data and plots both scores against the number of examples.

```python
from sklearn.model_selection import LearningCurveDisplay, learning_curve

sizes = np.linspace(0.1, 1.0, 6)
for depth in [1, 2, None]:
    n, tr, va = learning_curve(
        DecisionTreeClassifier(max_depth=depth, random_state=0), X_train, y_train,
        train_sizes=sizes, cv=cv, scoring="accuracy")
    print(depth, n, tr.mean(axis=1).round(3), va.mean(axis=1).round(3))

LearningCurveDisplay.from_estimator(
    DecisionTreeClassifier(max_depth=2, random_state=0), X_train, y_train,
    train_sizes=sizes, cv=cv, score_type="both")
plt.show()
```

With 5 folds, each model trains on at most 4/5 of our 480 points, so the largest size is 384. My results, at the smallest and largest sizes:

| Tree | Examples | Training score | Validation score | Reading |
|---|---|---|---|---|
| depth 1 | 38 | 0.832 | 0.750 | |
| depth 1 | 384 | 0.790 | 0.752 | Flat and low: more data will not help |
| depth 2 | 38 | 0.905 | 0.817 | |
| depth 2 | 384 | 0.885 | 0.856 | Lines meeting: small gains left |
| no limit | 38 | 1.000 | 0.775 | |
| no limit | 384 | 1.000 | 0.802 | Big gap stays: fix the model first |

Here is how to read each one:

* **Depth 1:** the validation score barely moves from 38 to 384 examples. Ten times more data, same result: no amount of data teaches one straight line to follow a curve.
* **Depth 2:** the validation score rises from 0.817 to 0.856 and the gap shrinks to about 0.03. The two lines are nearly meeting. More data might add a little, but we are close to what this model can do.
* **No limit:** the training score sits at 1.000 at every size, and the validation score wobbles around 0.80. More data might slowly narrow the gap, but the cheaper fix is to make the model simpler.

## The Four Classic Shapes

Once you have drawn a few curves, you will see the same four pictures again and again. Keep this table next to your laptop.

| Shape | What the lines do | Diagnosis | What to do |
|---|---|---|---|
| **Underfit** | Both low, close together, flat | Model too simple | More depth or features, a more flexible model |
| **Overfit** | Training high, validation much lower, gap growing | Model memorising | Limit depth, raise min samples per leaf, simplify |
| **Good fit** | Both high, small gap, validation at its peak | About right | Stop tuning, test once, ship |
| **Needs data** | Gap closing, validation still rising at the right edge | Hungry for examples | Collect or label more data |

On a validation curve, the x-axis is model complexity. On a learning curve, it is the number of examples. Always check the axis label before you diagnose.

## Step 6: Fix Overfitting Three Ways

Our unlimited tree overfits. Here are three fixes, from the simplest to the most thorough.

### Fix 1: Limit the Depth

You already found the sweet spot: `max_depth=2`. That is the simplest fix and often the best.

### Fix 2: Require More Samples per Leaf

`min_samples_leaf` says that every leaf must contain at least this many training points. A tree with `min_samples_leaf=20` cannot carve out a tiny box around one noisy point, because a box with fewer than 20 points is not allowed. Draw its validation curve too:

```python
leaves = [1, 2, 5, 10, 20, 40, 80]
tr, va = validation_curve(
    DecisionTreeClassifier(random_state=0), X_train, y_train,
    param_name="min_samples_leaf", param_range=leaves, cv=cv)
```

| min_samples_leaf | Training score | Validation score |
|---|---|---|
| 1 | 1.000 | 0.802 |
| 5 | 0.918 | 0.825 |
| 10 | 0.898 | 0.854 |
| 20 | 0.883 | 0.860 |
| 40 | 0.832 | 0.821 |
| 80 | 0.790 | 0.752 |

Notice that this curve runs the other way round: small values mean a complex tree (overfit, on the left), large values mean a simple tree (underfit, on the right). The peak is at 20.

### Fix 3: Search Both Settings with Cross-Validation

`GridSearchCV` tries every combination and keeps the best cross-validated score. It is a validation curve in two dimensions.

```python
from sklearn.model_selection import GridSearchCV

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=0),
    {"max_depth": [2, 3, 4, 5, 6, 8, None], "min_samples_leaf": [1, 5, 10, 20, 40]},
    cv=cv)
grid.fit(X_train, y_train)
print(grid.best_params_, round(grid.best_score_, 3))
```

My result: `{'max_depth': 5, 'min_samples_leaf': 20}` with a cross-validated score of 0.860. In fact five combinations tie at 0.860, all with `min_samples_leaf=20` or close to it, and `GridSearchCV` simply keeps the first one in its list. Plain `max_depth=2` scored 0.856, a difference far smaller than the fold-to-fold spread, so it would be an equally fair choice. Check `grid.cv_results_` to see ties like this.

### The Final Exam: Open the Drawer Once

Now, and only now, score the chosen model on the test set:

```python
print(round(grid.score(X_test, y_test), 3))   # 0.883
```

The tuned tree scores 0.883 on the 120 test points, against 0.833 for the unlimited tree. Do not read too much into the third decimal: with only 120 test points, one point is almost a whole percentage point, so a difference of 0.01 or 0.02 could be luck. The big picture is what matters: limiting the tree closed most of the gap.

## Mini-Quiz: Name That Curve

Cover the answers and try these. Each describes a plot a workshop participant showed me.

1. A validation curve for tree depth: the training line climbs to 1.0, the validation line peaks at depth 4 and then falls.
2. A learning curve: both lines sit at about 0.65, close together, flat from 100 to 5,000 examples.
3. A learning curve: training 0.95 falling slowly, validation 0.80 rising steadily, still going up at the right edge.
4. A validation curve: training and validation both at 0.97, a gap of 0.01, from depth 3 onwards.

**Answers:** (1) Overfitting past depth 4: choose depth 4. (2) Underfitting: more data will not help; give the model more capacity or better features. (3) Needs data: more examples should keep raising the validation score. (4) Good fit: an easy problem; stop at depth 3, the simplest setting at the top.

## Ask an AI Assistant to Explain Your Plot, Without Letting It Invent Numbers

An AI assistant is a lovely workshop partner for reading curves, but it can describe a plot confidently while getting the numbers wrong, especially from a screenshot. Give it the numbers as text and ask it to stick to them.

**Prompt 1: explain the table**

```
Here is a validation curve from scikit-learn for a decision tree,
5-fold cross-validation, accuracy. Columns: depth, mean training score,
mean validation score.

[paste the printed table here]

Using ONLY these numbers, tell me: where does underfitting end,
where does overfitting start, and which depth would you choose and why?
Quote the exact rows you rely on. If the table is not enough to answer,
say so instead of guessing.
```

**Prompt 2: check my diagnosis**

```
I think this learning curve shows [underfitting / overfitting / needs more data].
Here are the numbers: [paste sizes, training scores, validation scores].
Argue against my diagnosis first, then tell me if it still holds.
Do not invent any score that is not in my data.
```

Then do the important part yourself: check every number in the answer against your own table. If a number is not in your table, the assistant made it up.

## Worked Example: Real Data from a Medical Study

Synthetic moons are perfect for seeing, but let us try real data. scikit-learn includes the Wisconsin breast cancer dataset: 569 tumour samples, 30 measurements each, labelled benign or malignant.

```python
from sklearn.datasets import load_breast_cancer

Xb, yb = load_breast_cancer(return_X_y=True)
tr, va = validation_curve(
    DecisionTreeClassifier(random_state=0), Xb, yb,
    param_name="max_depth", param_range=depths, cv=cv)
```

| Depth | Training score | Validation score |
|---|---|---|
| 1 | 0.925 | 0.888 |
| 4 | 0.987 | 0.928 |
| 5 | 0.992 | 0.928 |
| 8 and up | 1.000 | 0.916 |

Same story, different numbers. The sweet spot is at depth 4 (tied with 5, so choose 4), and past it the tree reaches a perfect training score while validation drops back to 0.916. (In a real project you would lock away a test set first, exactly as in Step 1. Here we use the whole dataset only to keep the example short.)

## Common Mistakes and Troubleshooting

* **Mistake 1: Choosing settings with the test set.** If you look at test scores while picking depth, the test set becomes another validation set and its score is no longer honest. Choose with cross-validation; test once at the end.
* **Mistake 2: Trusting a perfect training score.** 1.000 on training data is not an achievement for a decision tree; it is a warning. Always look at the validation score next to it.
* **Mistake 3: Reading "Test" in the display legend as your test set.** In `ValidationCurveDisplay` and `LearningCurveDisplay`, it means the cross-validation folds.
* **Mistake 4: Forgetting to average the folds.** `validation_curve` returns one column per fold. Use `.mean(axis=1)`, and look at `.std(axis=1)` to see how noisy each point is.
* **Mistake 5: Over-reading tiny differences.** On our curve, the fold-to-fold spread of the validation score was about 0.03. A difference of 0.005 between two depths is noise. Prefer the simpler model.
* **Mistake 6: Collecting more data for an underfitting model.** If the learning curve is flat and low, more data is wasted effort. Change the model first.
* **Mistake 7: Different results every run.** Set `random_state` on the data, the split, the folds and the tree. Without it, your curves will shift each time and you will chase noise.

## Action Checklist

Use this checklist on your next model, whatever it is:

* Lock away a test set before you do anything else.
* Draw a validation curve for the one setting that controls complexity most.
* Read it left to right: underfit zone, sweet spot, overfit zone.
* When settings tie, pick the simpler one.
* Draw a learning curve before collecting more data.
* Name the shape: underfit, overfit, good fit or needs data.
* Fix overfitting with depth limits, min samples per leaf, or a cross-validated grid search.
* Score the test set once, and report it with the cross-validated score next to it.

## Key Takeaways

* Overfitting means memorising the training data instead of learning the pattern; the gap between training and validation scores shows its size.
* A validation curve plots both scores against model complexity and reveals the sweet spot.
* A learning curve plots both scores against the number of examples and answers "would more data help?"
* Four shapes cover most cases: underfit, overfit, good fit and needs data.
* Choose settings with cross-validation, keep the test set for one final, honest check.

## Next Step

Open a notebook tonight and run Steps 1 to 4. It takes about twenty minutes. Then draw the validation curve of any model you have trained before and see where it really sits. To go further, [Data Leakage Cheat Sheet](/guides/data-leakage-cheat-sheet-twelve-ways-models-cheat-in-evaluation-and-how-to-stop) shows the other ways a model can look better than it is, and [Hyperparameter Tuning with Optuna, Checked Twice](/guides/hyperparameter-tuning-with-optuna-checked-twice-search-prune-and-prove-the-gain) takes the search in Step 6 much further. The official [scikit-learn guide to validation curves](https://scikit-learn.org/stable/modules/learning_curve.html) is a good page to bookmark.

Nie od razu Kraków zbudowano: Kraków wasn't built in a day, and neither is your eye for curves. Draw one this week, and the next one will be easier.
