## Introduction to Hyperparameter Tuning You Can Trust

Most tuning reports end with one proud number: the best validation score after a few hundred trials. Few ask the next question. Would that gain survive on data the search never saw? A search that tries hundreds of settings on the same validation folds will always find one that looks better, partly because it is better and partly because it happened to suit those particular folds. The second part disappears in production.

At Baikonur I learned to treat every telemetry reading as a claim to be checked against a second instrument. Hyperparameter tuning deserves the same discipline. **Optuna** is an excellent tool for the search itself: it samples settings intelligently, stops weak trials early and keeps a record you can resume. But the search is only half of the work. The other half is proving that the gain is real.

This guide walks through both halves in order. First the search: the baseline, a cross-validated objective, search spaces, a seeded TPE sampler, pruning and stored studies. Then the checks: a held-out test set, fresh splits with several seeds, nested cross-validation and overfitting to the folds. It ends with parallel runs, common mistakes and a checklist.

### Who This Guide Is for and Prerequisites

This guide is for data scientists and machine learning engineers who already train models in scikit-learn and want their tuning results to hold up. You should be comfortable with `fit`, `predict` and cross-validation. Every code block was run with Optuna 5.1.0 and scikit-learn 1.10, the current releases in December 2026. The examples tune a gradient boosting classifier on a small built-in dataset, but the pattern works for any model.

### The Core Outcome You Will Achieve

By the end you will have a tuning script that can be stopped and resumed, a record of every trial, and three pieces of evidence for any gain you report: the test-set score, the spread of the gain across seeds and splits, and an honest comparison with the cross-validation estimate. Check twice, launch once.

## When Tuning Is Worth It

Tuning is not the first lever to pull. In order of typical impact:

1. **Data quality and the right target.** Fixing labels, leakage and the split usually matters more than any setting.
2. **Features.** Better inputs beat better knobs.
3. **Model family.** Choosing gradient boosting over a linear model, or the reverse, is a bigger decision than any of its settings.
4. **Hyperparameters.** Worth tuning once the first three are settled.

Tune when the evaluation is trustworthy and a small improvement has real value, such as a fraud model where each tenth of a percent is money. Do not tune when the metric is noisier than any gain you could hope for, or before you have looked at the errors the model makes.

### The Baseline You Must Beat

Every study needs a reference point scored exactly like the trials: same data, same folds, same metric. Usually this is the library's default settings, which are often good. If tuning cannot beat them by more than the fold-to-fold noise, you have learned that tuning is not where your next improvement is.

Write down three numbers before you start:

| Number | Where it comes from | Why you need it |
|---|---|---|
| Baseline mean score | Default model, cross-validated | The bar to beat |
| Fold standard deviation | Same cross-validation | The size of the noise |
| Smallest gain that matters | Your business or research context | Stops you chasing gains nobody needs |

## Step 1: Set Up and Lock the Test Set Away

Install the packages and confirm the versions. pandas is optional, but you need it for the results table in Step 4.

```bash
pip install "optuna>=5.1" scikit-learn pandas
python -c "import optuna, sklearn; print(optuna.__version__, sklearn.__version__)"
```

The first thing the script does is split off a test set. From this moment until the final check, nothing in the search may touch `X_test` or `y_test`. Then fix one cross-validation split for the whole search and score the baseline on it.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

X, y = load_breast_cancer(return_X_y=True)  # replace with your own data

# 1. Lock the test set away before anything else
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. One fixed split for the whole search
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

def make_model(params, seed=0):
    return HistGradientBoostingClassifier(random_state=seed, **params)

base_scores = cross_val_score(make_model({}), X_dev, y_dev, cv=cv, scoring="roc_auc")
print(f"Baseline ROC AUC: {base_scores.mean():.4f} +/- {base_scores.std():.4f}")
```

On my run the baseline was 0.9925 with a fold standard deviation of 0.0054. Keep both numbers. Any "improvement" smaller than about 0.005 on this data is inside the noise of a single split.

If your data has groups (several rows per patient) or a time order, use `GroupKFold` or `TimeSeriesSplit` instead. A wrong split makes every later number meaningless.

## Step 2: Write an Objective Function with Cross-Validation

Optuna's unit of work is the **trial**. For each trial, Optuna calls your objective function with a `trial` object, your function asks it for parameter values, trains and scores the model, and returns one number. Optuna then chooses the next parameters based on everything it has seen.

### Designing the Search Space

A search space is a set of `suggest_*` calls. Four rules cover most cases:

- **Log scale for anything that spans orders of magnitude.** Learning rates and regularisation strengths belong on a log scale: `suggest_float("learning_rate", 0.01, 0.3, log=True)`. On a linear scale, about two samples in three would land above 0.1, and the small rates that often work best would rarely be tried.
- **Integers for counts.** `suggest_int` with `step` for coarse grids (number of iterations in steps of 50) or `log=True` for sizes such as leaf counts.
- **Categorical for choices.** `suggest_categorical("class_weight", [None, "balanced"])`.
- **Conditional parameters for settings that only exist sometimes.** Ask for them inside an `if`, so Optuna knows they depend on another choice.

Keep ranges sensible and not too wide. A range that includes absurd values wastes trials. A range that is too narrow hides the optimum at its edge, which you will check for in Step 4.

```python
import optuna
from sklearn.metrics import roc_auc_score

def suggest_params(trial):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_iter": trial.suggest_int("max_iter", 50, 500, step=50),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 64, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 60),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }
    # Conditional parameter: only exists when use_l2 is True
    if trial.suggest_categorical("use_l2", [False, True]):
        params["l2_regularization"] = trial.suggest_float(
            "l2_regularization", 1e-4, 10.0, log=True
        )
    return params

def objective(trial):
    params = suggest_params(trial)
    trial.set_user_attr("model_params", params)
    scores = []
    for step, (tr, va) in enumerate(cv.split(X_dev, y_dev)):
        model = make_model(params).fit(X_dev[tr], y_dev[tr])
        scores.append(roc_auc_score(y_dev[va], model.predict_proba(X_dev[va])[:, 1]))
        trial.report(float(np.mean(scores)), step)  # running mean after each fold
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.mean(scores))
```

Three details matter here:

1. **The objective only sees `X_dev`.** The test set does not exist as far as the search is concerned.
2. **`set_user_attr` stores the exact model settings.** `trial.params` contains the helper choice `use_l2`, which the model does not accept. Storing the final dictionary means you can rebuild the best model without retyping anything.
3. **`trial.report` and `trial.should_prune` enable pruning.** After each fold, the trial reports its running mean. If it is clearly worse than earlier trials at the same step, Optuna stops it and moves on.

If you have preprocessing, build a `Pipeline` with the model inside `make_model`, so it is fitted inside each fold and cannot leak. For neural networks, report after each epoch instead of each fold: the pruner needs intermediate scores at comparable steps.

## Step 3: Create the Study: TPE Sampler, Pruner and SQLite Storage

A **study** is one optimisation run: a direction, a sampler, a pruner and a place to store trials.

```python
optuna.logging.set_verbosity(optuna.logging.WARNING)

study = optuna.create_study(
    study_name="hgb-auc-v1",
    storage="sqlite:///tuning.db",
    load_if_exists=True,
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
)

if len(study.trials) == 0:
    # Trial 0 = the library defaults, scored on the same folds
    study.enqueue_trial({
        "learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31,
        "min_samples_leaf": 20, "class_weight": None, "use_l2": False,
    })

study.optimize(objective, n_trials=100, timeout=30 * 60)
```

### Why Each Setting Matters

| Setting | What it does | What to check |
|---|---|---|
| `TPESampler(seed=42)` | Tree-structured Parzen Estimator, Optuna's default sampler. After some random start-up trials it models which regions score well and samples more there | The seed makes a sequential run repeatable. Parallel runs are not repeatable, even with a seed |
| `MedianPruner(n_startup_trials=10, n_warmup_steps=1)` | Stops a trial whose intermediate score is below the median of earlier trials at the same step | Nothing is pruned in the first 10 trials, and never on the first fold's score alone |
| `storage="sqlite:///tuning.db"` | Writes every trial to a file | You can stop the script and resume it later with the same `study_name` |
| `load_if_exists=True` | Reopens the existing study instead of failing | Change the study name (v1, v2) when you change the search space or the data |
| `enqueue_trial(...)` | Forces the first trial to use the values you give | The defaults are scored on exactly the same folds as every other trial |
| `n_trials=100, timeout=30 * 60` | Stops at 100 trials or 30 minutes, whichever comes first | The time budget is checked between trials, so a slow trial can overrun it |

## Step 4: Read the Results

Read the study in this order: how many trials ran, the best result, which parameters mattered, and the history.

```python
from optuna.trial import TrialState

complete = study.get_trials(states=[TrialState.COMPLETE])
pruned = study.get_trials(states=[TrialState.PRUNED])
print(f"{len(complete)} complete, {len(pruned)} pruned")
print("Trial 0 (defaults):", study.trials[0].value)
print("Best CV score:", round(study.best_value, 4), "in trial", study.best_trial.number)
print("Best params:", study.best_params)
print(optuna.importance.get_param_importances(study))

df = study.trials_dataframe(attrs=("number", "value", "state", "params"))
df = df[df["state"] == "COMPLETE"]  # pruned rows hold a partial score
print(df.sort_values("value", ascending=False).head(10))
```

What to look for:

- **`best_params` and `best_value`.** The best complete trial. Treat `best_value` as optimistic: it is the maximum of many noisy estimates, so it is biased upwards. The checks below measure by how much.
- **Parameter importances.** `get_param_importances` uses the PED-ANOVA evaluator by default in Optuna 5 and returns normalised scores that sum to 1. Parameters with near-zero importance can be fixed at a sensible value in the next study, which makes the search faster.
- **Best values at the edge of a range.** If the best `learning_rate` is 0.0101 and your lower bound is 0.01, the optimum may lie outside the range. Widen it in a new study (with a new name).
- **The optimisation history.** If the best-so-far line is still rising at the end, more trials may help. If it went flat after 30 trials, the remaining 70 bought nothing. With plotly installed, `optuna.visualization.plot_optimization_history(study).show()` draws it, and `plot_param_importances` and `plot_slice` show the rest.
- **The pruning rate.** If almost every trial is pruned, the pruner is too aggressive or the early steps are too noisy: raise `n_warmup_steps` or `n_startup_trials`. If none is pruned, pruning is not saving you any time.

On my 100-trial run, 65 trials completed and 35 were pruned. The best-so-far line reached 0.9945 by trial 10 and crept to 0.9949 at trial 66, so most of the budget bought almost nothing. The best `max_leaf_nodes` was 64, the top of its range: a hint to widen that range if the gain had been worth chasing.

One trap caught me on the first run. A pruned trial's row in the table keeps the last score it reported, which is a partial mean over the first folds. On my study, a pruned trial appeared at the top of the unfiltered table with 0.9964, above the true best complete trial at 0.9949. Always filter to complete trials before you sort.

## Check One: The Held-Out Test Set

Now, and only now, open the test set. Refit both the defaults and the tuned settings on all of the development data and score each once.

```python
best = study.best_trial.user_attrs["model_params"]

tuned = make_model(best).fit(X_dev, y_dev)
default = make_model({}).fit(X_dev, y_dev)

for name, model in [("default", default), ("tuned", tuned)]:
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{name:8s} test ROC AUC: {auc:.4f}")
print(f"tuned    CV estimate:  {study.best_value:.4f}")
```

On my run, the defaults scored 0.9901 on the test set and the tuned model 0.9881, while the cross-validation estimate for the tuned model was 0.9949. Read those three numbers carefully:

1. **The tuned model is worse on the test set, by 0.0020.** The search said +0.0024 over the defaults. The test set says the opposite, although both differences are smaller than the fold noise of 0.0054.
2. **The CV estimate was 0.0068 too optimistic.** That gap is the cost of picking the best of 100 trials on the same five folds.
3. **The decision is not yet clear.** One small test set is noisy too, so one disappointing number does not prove the tuned model is worse. That is exactly why there is a second check.

Rules for the test set:

- Score it **once** per final candidate. If you go back, change the search and score it again, it has become a second validation set and its number is no longer unbiased.
- Report the test score, not the best CV score, as your expected performance.

## Check Two: Seed Spread and a Fresh Split

A single split and a single seed can flatter either model. Re-run the comparison on several new cross-validation splits, with a different model seed each time, and look at the distribution of the gain rather than one number. Use splits the search never used: here, `random_state` values from 100 upwards instead of the search split's 0.

```python
diffs = []
for seed in range(10):
    fresh_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=100 + seed)
    t = cross_val_score(make_model(best, seed), X_dev, y_dev, cv=fresh_cv, scoring="roc_auc")
    b = cross_val_score(make_model({}, seed), X_dev, y_dev, cv=fresh_cv, scoring="roc_auc")
    diffs.append(t.mean() - b.mean())

diffs = np.array(diffs)
print(f"Gain over default: mean {diffs.mean():+.4f}, "
      f"min {diffs.min():+.4f}, max {diffs.max():+.4f}, "
      f"positive in {(diffs > 0).sum()} of {len(diffs)} splits")
```

Both models are scored on the same folds in each round, so each difference is a paired comparison that removes most of the split-to-split noise.

My run printed a mean gain of +0.0011, ranging from -0.0004 to +0.0031, positive in 7 of 10 splits. Together with the test set, the verdict is clear: whatever gain exists is tiny, smaller than the fold noise and less than half of the +0.0024 the search suggested (0.9949 against 0.9925). On this dataset, tuning did not earn its complexity, and I would keep the defaults. That is a perfectly good result of a tuning study, and reporting it honestly is part of the job. How to read your own result:

| Pattern | Meaning | Action |
|---|---|---|
| Gain positive in nearly every split and larger than your smallest gain that matters | A real improvement | Keep the tuned settings |
| Gain positive in most splits but tiny | Real but not useful | Keep the simpler model unless the small gain has value |
| Gain about half positive, half negative | No real improvement | Keep the defaults |
| Gain mostly negative on fresh splits | The search overfitted its folds | Keep the defaults and review the search |

For a model that is deterministic on a given split, as this one is, the spread comes from the splits. For neural networks, random forests and anything with subsampling, the model seed adds its own spread, so vary both.

### Spotting Overfitting to the Validation Folds

Overfitting to the folds means the search has learned the quirks of one split. Four signs:

1. **The best CV score is well above the score on fresh splits or the test set.** Some gap is normal. A gap larger than the fold standard deviation is a warning.
2. **The top trials have very different settings but nearly identical scores.** The surface is flat and the "winner" was picked by noise.
3. **The best trial came very late after a long flat stretch.** After hundreds of trials, a small jump is more likely luck than discovery.
4. **The winner's per-fold scores are uneven.** Check them: re-run its settings with `cross_val_score` on the search split and look at each fold. One unusually high fold carrying the mean is a red flag.

Remedies: use more folds or repeated cross-validation in the objective (`RepeatedStratifiedKFold`), use fewer trials, narrow the search space to the parameters that matter, and prefer simpler settings when scores are tied.

## Nested Cross-Validation for Small Data

With a few hundred or a few thousand rows, a 20 percent test set is expensive and noisy. **Nested cross-validation** estimates the whole procedure, tuning included, without a fixed test set. For each outer fold, a full Optuna search runs on the outer training part only, with its own inner cross-validation, and the winner is scored on the outer test fold it never saw.

```python
def nested_cv(X, y, n_trials=50):
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    outer_scores = []
    for i, (tr, te) in enumerate(outer.split(X, y)):
        X_tr, y_tr = X[tr], y[tr]
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=i)

        def inner_objective(trial):
            params = suggest_params(trial)
            trial.set_user_attr("model_params", params)
            return cross_val_score(
                make_model(params), X_tr, y_tr, cv=inner, scoring="roc_auc"
            ).mean()

        inner_study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=i)
        )
        inner_study.optimize(inner_objective, n_trials=n_trials)
        params = inner_study.best_trial.user_attrs["model_params"]
        model = make_model(params).fit(X_tr, y_tr)
        outer_scores.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
        print(f"outer fold {i}: {outer_scores[-1]:.4f}  params: {params}")
    return np.array(outer_scores)

scores = nested_cv(X, y)
print(f"Nested CV ROC AUC: {scores.mean():.4f} +/- {scores.std():.4f}")
```

Points to understand:

- **Nested CV estimates the procedure, not one model.** Each outer fold may choose different settings. When I ran it on all 569 rows, the five outer folds picked learning rates from 0.03 to 0.30 and leaf counts from 12 to 56. If the winning settings vary that much, the surface is flat and the exact values do not matter much.
- **Compare it with the defaults scored on the same outer folds.** Fit the default model on each outer training part and score it on the same outer test fold. My nested score for "tune, then fit" was 0.9913 +/- 0.0085. The defaults on the same outer folds scored 0.9923 +/- 0.0070. A third independent check, and the same verdict: tuning added nothing here.
- **It is expensive.** Five outer folds times 50 trials times 3 inner folds is 750 model fits. Use it for small data, where fits are cheap and an honest estimate is hard to get any other way.
- **For the final model,** run one more search on all the data with the same procedure, and report the nested CV score as its expected performance.

## Parallel Runs and Time Budgets

**Threads.** `study.optimize(objective, n_jobs=4)` runs trials in threads. Because of Python's global interpreter lock, this only helps when the heavy work releases the lock (many NumPy and scikit-learn routines do, pure Python does not).

**Processes.** For real parallelism, run the same script in several processes that share one storage. The Optuna FAQ does not recommend SQLite for parallel optimisation (it can fail with "database is locked" and is unreliable over network file systems). For several processes on one machine, use the journal file storage. For several machines, use a client/server database such as PostgreSQL or MySQL.

```python
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.study import MaxTrialsCallback

storage = JournalStorage(JournalFileBackend("tuning.log"))
study = optuna.create_study(
    study_name="hgb-auc-v1", storage=storage, load_if_exists=True,
    direction="maximize", sampler=optuna.samplers.TPESampler(),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1),
)
# Each worker stops once the study as a whole has 200 finished trials
# (trials already running elsewhere still finish, so expect a few more)
study.optimize(objective, callbacks=[
    MaxTrialsCallback(200, states=(TrialState.COMPLETE, TrialState.PRUNED))
])
```

Save that in `tune.py` together with the data, `make_model` and `objective` from Steps 1 and 2, and start one copy per CPU core: `python tune.py & python tune.py & python tune.py & wait`. Each worker reads the others' trials from the shared log. A parallel run is not reproducible, even with a seeded sampler, so keep the log.

**Time budgets.** Give every study a `timeout` as well as `n_trials`, decided in advance from the value of the gain. A sensible rhythm: run 30 to 50 trials, read the history and importances, fix the unimportant parameters, then decide whether a second study is worth it.

## Common Mistakes

- **Tuning on the test set**, or checking it after each study and adjusting. Its number is then no longer unbiased.
- **No baseline in the study.** Without the enqueued defaults, you cannot say what tuning added.
- **Changing the split between trials.** Trials scored on different folds are not comparable.
- **Preprocessing fitted outside the folds.** It leaks validation information into every trial.
- **Reusing a study name after changing the search space or data.** Old and new trials mix. Use v1, v2, v3.
- **Sorting the trials table without filtering pruned trials.** Their partial scores can look like winners.
- **Reporting the best CV score as expected performance.** It is the most optimistic number you have.
- **SQLite with many parallel workers.** Use journal storage or a database server.

## The Check-Twice Checklist

Before you start:

- [ ] Test set split off first and not used by the search
- [ ] Cross-validation split fixed for the whole study, and right for the data (groups, time)
- [ ] Preprocessing inside a pipeline fitted per fold
- [ ] Baseline score, fold standard deviation and smallest useful gain written down
- [ ] Learning rates and regularisation on a log scale, ranges sensible
- [ ] Defaults enqueued as trial 0, sampler seeded, study stored with a versioned name
- [ ] Trial count and time budget set

After the search:

- [ ] Complete and pruned counts reasonable
- [ ] Results table filtered to complete trials
- [ ] No best value sitting at the edge of a range
- [ ] History and importances read; unimportant parameters noted

Check one:

- [ ] Defaults and tuned model refitted on all development data and scored once on the test set
- [ ] Gap between the CV estimate and the test score recorded

Check two:

- [ ] Paired comparison on at least 10 fresh splits with different seeds
- [ ] Gain positive in nearly all splits and larger than the smallest useful gain
- [ ] Nested CV used instead of a fixed test set when data is small

Only when every box is ticked do you report the gain, and you report the test score and the spread, not the best CV number.

## Key Takeaways

-> Tuning comes after data, features and model choice, and must beat a baseline scored on the same folds.
-> A cross-validated objective, log-scale ranges, a seeded TPE sampler, a pruner and stored studies make the search efficient and resumable.
-> The best CV score is optimistic by construction. Check one is a locked test set scored once; check two is a paired comparison across fresh splits and seeds.
-> Nested cross-validation gives an honest estimate when data is too small for a test set.
-> "The defaults are good enough" is a valid result of a tuning study.

## Wrapping Up

Optuna makes the search easy, which is exactly why the checks matter: it tries more settings in an afternoon than you could by hand in a month, and some will look good by chance. Put the baseline in the study, lock the test set away, and confirm every gain on splits and seeds the search never saw.

Start with your current model: score the defaults, write down the noise, run 50 trials and do both checks. Whatever the answer, you will know where your next improvement is. Check twice, launch once.
