## Introduction to Feature Engineering for Tabular Data

**Feature engineering** is the quiet step that decides how good your model can be. A model only sees the columns you hand it. If the order time arrives as a text string, the model cannot know that 2 a.m. orders behave differently from 2 p.m. ones. If a customer's join date sits in its own column, the model cannot work out that brand-new customers act differently from loyal ones. You can swap in the fanciest algorithm you like, and it will still be guessing from half the story.

This guide is for self-taught builders, analysts and students who can load a CSV with pandas and have trained a first model in scikit-learn. We will take one raw table of online shop orders and turn it into model-ready features one step at a time: numbers, categories, dates, a text column and a couple of ratios. Everything lives inside a single scikit-learn `Pipeline` with a `ColumnTransformer`, so every step is learned from training data only and nothing leaks. At the end we cross-validate a plain baseline against the engineered version and read the gain from a small table.

Clear basics, no showing off. Every code block was tested with scikit-learn 1.10 and pandas 3.1, the current releases in December 2026.

## You Do Not Need to Be an Expert

Many beginners think the way to a better score is a bigger model. On tabular data (rows and columns, like a spreadsheet) that is rarely true. The model's job is to find patterns in the numbers it receives. Your job is to make those patterns easy to find.

Think of it like giving directions: GPS coordinates and "turn left at the bakery" contain the same information, but one is far easier to use. Feature engineering turns coordinates into landmarks:

* A timestamp becomes "hour of the day" and "weekend or not".
* Two dates become "days since the customer joined".
* A price and a quantity become "price per item".
* A free-text note becomes "does it mention the size?".

None of this needs advanced maths. It needs a little pandas, a few scikit-learn tools and some common sense about the business behind the data.

## What You Need Before You Begin

You need Python 3.12 or newer (scikit-learn 1.10 requires it), a code editor and a terminal. Create a project folder and a virtual environment:

```bash
mkdir feature-lab
cd feature-lab
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install scikit-learn pandas
```

### Make the Practice Data

So that your numbers match mine, we will generate a realistic shop-orders table instead of downloading one. Each row is an order, and the target column `returned` says whether the customer sent it back. Save this as `make_orders.py` and run it once with `python make_orders.py`:

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 6000

hour_p = np.r_[np.full(6, 1.0), np.full(12, 2.0), np.full(6, 3.0)]
hour = rng.choice(24, n, p=hour_p / hour_p.sum())
order_time = (pd.Timestamp("2024-01-01")
              + pd.to_timedelta(rng.integers(0, 730, n), "D")
              + pd.to_timedelta(hour, "h")
              + pd.to_timedelta(rng.integers(0, 60, n), "m"))
days_member = rng.exponential(250, n).round().astype(int)
signup_date = (order_time - pd.to_timedelta(days_member, "D")).normalize()

category = rng.choice(["clothing", "shoes", "electronics", "home", "books", "beauty"],
                      n, p=[0.3, 0.15, 0.15, 0.15, 0.15, 0.1])
city_p = 1 / np.arange(1, 41) ** 1.1
city = rng.choice([f"City {i:02d}" for i in range(1, 41)], n, p=city_p / city_p.sum())
speed = rng.choice(["standard", "express", "next_day"], n, p=[0.6, 0.3, 0.1])
quantity = rng.choice([1, 2, 3, 4], n, p=[0.6, 0.25, 0.1, 0.05])
unit_price = rng.lognormal(3.3, 0.9, n)
price = (unit_price * quantity).round(2)
discount = np.where(rng.random(n) < 0.35, (price * rng.uniform(0.05, 0.6, n)).round(2), np.nan)
guest = rng.random(n) < 0.2
age = np.where(guest | (rng.random(n) < 0.05), np.nan, rng.integers(18, 75, n))
note = rng.choice(["", "", "", "Leave at the door", "Gift, please wrap it",
                   "Not sure about the size, may need to swap",
                   "Please call before delivery", "Fits like my last pair?"], n)

# The hidden rule that decides how likely an order is to come back
cat_effect = pd.Series(category).map({"clothing": 0.9, "shoes": 0.7, "electronics": 0.0,
                                      "home": -0.4, "books": -1.2, "beauty": -0.6})
speed_effect = pd.Series(speed).map({"standard": 0.3, "express": 0.0, "next_day": -0.3})
logit = (cat_effect + speed_effect
         + 0.9 * np.cos(2 * np.pi * (hour - 1) / 24)      # late-night orders
         + 0.25 * (order_time.day_of_week >= 5)             # weekend orders
         - 0.45 * np.log1p(days_member)                     # new customers
         + 0.5 * (np.log(unit_price) - 3.3)                 # expensive items
         + 2.0 * np.nan_to_num(discount) / price            # deep discounts
         + 0.35 * (quantity - 1) + 0.6 * guest
         + 0.9 * pd.Series(note).str.contains("size"))
returned = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

pd.DataFrame({
    "order_id": np.arange(100001, 100001 + n),
    "order_time": order_time.strftime("%Y-%m-%d %H:%M"),
    "signup_date": signup_date.strftime("%Y-%m-%d"),
    "city": city, "category": category, "delivery_speed": speed,
    "quantity": quantity, "price": price, "discount": discount,
    "customer_age": age, "delivery_note": note,
    "refund_amount": np.where(returned == 1, price, 0.0),
    "returned": returned,
}).to_csv("orders.csv", index=False)
print("Saved orders.csv, return rate:", returned.mean().round(3))
```

The hidden rule in the middle is what a real business never shows you. We know it here, which lets us check whether our features recover it. In your own projects you will use your own CSV, and every step below works the same way.

From here on, put every code block in one file called `features.py`, in order, and run it after each step.

## Step 1: Look at the Data First

Never engineer features blind. Spend five minutes looking at three things: the type of each column, how much is missing, and how many distinct values each column has.

```python
import numpy as np
import pandas as pd

df = pd.read_csv("orders.csv")
print(df.head())
print(df.dtypes)
print(df.isna().mean().round(3))   # share of missing values per column
print(df.nunique())                # distinct values per column (cardinality)
```

Here is what the output tells us, column by column:

* **order_time** and **signup_date** are read as text (`str`). They are dates in disguise, and the model cannot use them until we unpack them.
* **discount** is missing in about 65 percent of rows, **customer_age** in about 23 percent, and **delivery_note** is empty in about 38 percent.
* **city** has 40 values, some of them very rare. **category** has 6 and **delivery_speed** has 3.
* **order_id** has 6,000 distinct values, one per row. It is an ID, not a feature.
* **refund_amount** is only filled in after an order has been returned. It is information from the future.

Those last two deserve a quick test, because they are the most common traps. Watch what happens if you feed the refund to a model:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
leaky_score = cross_val_score(LogisticRegression(), df[["refund_amount"]],
                              df["returned"], cv=cv, scoring="roc_auc")
print("With refund_amount:", leaky_score.mean().round(3))
```

You get a perfect 1.0. That is not a great model, it is a cheat: at the moment someone places an order, nobody knows the refund yet. Any time one column scores near perfect on its own, ask "would I know this at prediction time?"

## Step 2: Separate the Target and Drop What Must Not Go In

Now split the table into features `X` and target `y`, and drop the ID and the future column:

```python
y = df["returned"]
X = df.drop(columns=["returned", "refund_amount", "order_id"])
```

We are not making a separate train and test split by hand here. Instead, we will judge every version with the same five-fold cross-validation (`cv` from Step 1). Each fold trains on four fifths of the rows and scores on the remaining fifth, and because all our feature steps sit inside a pipeline, they are re-learned on each training part. If you plan to tune many settings, also keep a final test set aside that you touch only once.

## Step 3: Build a Baseline You Can Beat

Before any clever features, build the simplest honest model. Without a baseline you cannot tell whether your work helped.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

baseline = make_pipeline(
    ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         ["quantity", "price", "discount", "customer_age"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         ["city", "category", "delivery_speed"]),
    ]),
    LogisticRegression(max_iter=1000),
)
base_scores = cross_val_score(baseline, X, y, cv=cv, scoring="roc_auc")
print("Baseline ROC AUC:", base_scores.mean().round(3))
```

The baseline fills missing numbers with the median, scales them, one-hot encodes the categories and ignores the dates and the note. It scores about **0.707** ROC AUC (0.5 is a coin flip, 1.0 is perfect). That is our number to beat.

Why logistic regression? It is fast, easy to read and honest about features: it can only use what you give it. We will check a tree model at the end.

## Step 4: Numbers

Numbers look ready to use, but three questions are worth asking about each numeric column: what does a missing value mean, does the model need scaling, and is the column badly skewed?

### Median Imputation Plus a Missing Flag

Most models cannot take empty cells. `SimpleImputer` fills them, and the median is a safe default because one huge value does not drag it around the way it drags the mean.

But filling a gap hides the fact that there was a gap, and sometimes the gap itself is the signal. In our shop, customers who check out as guests never give their age, and guests return more. Ask the imputer to add a 0/1 flag column for "this was missing":

```python
numbers = Pipeline([
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler()),
])
```

With `add_indicator=True` you get `customer_age` (filled) plus `missingindicator_customer_age` (1 when it was empty). The flag is only added for columns that had missing values during fitting.

### When Missing Means Zero

Not every gap should get the median. In our data, `discount` is empty when there was no discount. Filling it with the median would invent discounts that never happened. Domain sense says the right value is 0, and we will use that when we build the discount ratio in Step 8. Always ask why a value is missing before you pick a fill.

### Scaling Only When the Model Needs It

`StandardScaler` shifts each column to mean 0 and standard deviation 1. Linear models, logistic regression with regularisation, k-nearest neighbours, support vector machines and neural networks care about scale. Tree-based models (random forests, gradient boosting) do not, so for them you can skip scaling. Keeping it in the pipeline does no harm, but it does no good either.

### Log for Skewed Values

Prices are usually skewed: lots of small orders and a long tail of big ones. A few huge values can dominate a linear model. Taking the logarithm squeezes the tail so that the difference between 10 and 20 matters as much as the difference between 100 and 200. Use `np.log1p` (log of 1 + x), which is safe when a value is 0. We will apply it to the price per item in Step 8, which is where the real signal sits.

## Step 5: Categories

Models need numbers, so text categories have to be encoded. Which encoder you choose depends on whether the categories have an order and how many of them there are.

### One-Hot Encoding with Rare Levels Grouped

`OneHotEncoder` makes one 0/1 column per category. It is the default choice for unordered categories like `category` and `city`. Two settings make it safer:

* `handle_unknown` decides what happens when a new city appears in live data that was never seen in training. The default raises an error, which would crash your app. `"ignore"` encodes the newcomer as all zeros.
* `min_frequency` groups rare levels into one "infrequent" column, so a city with three orders does not get its own column to memorise.

When you use `min_frequency`, set `handle_unknown="infrequent_if_exist"` so unseen cities join the rare group:

```python
onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30)
```

With 30 as the cut-off, cities that appear fewer than 30 times share one column called `city_infrequent_sklearn`.

### Ordinal Encoding for Ordered Categories

`delivery_speed` has a natural order: next day is faster than express, which is faster than standard. One-hot encoding throws that order away. `OrdinalEncoder` keeps it, as long as you spell out the order yourself (otherwise it sorts alphabetically, which is meaningless):

```python
from sklearn.preprocessing import OrdinalEncoder

ordered = OrdinalEncoder(categories=[["next_day", "express", "standard"]])
```

This turns the three speeds into 0, 1 and 2: one column instead of three. Only use it when the order is real. Encoding cities as 0 to 39 would tell a linear model that City 39 is "more" than City 1, which is nonsense.

### Target Encoding for Many Levels, Cross-Fitted

When a column has hundreds or thousands of levels (postcodes, product IDs, shop names), one-hot encoding creates too many columns. Target encoding replaces each level with the average target for that level, for example "the return rate in this city", shrunk towards the overall average when a level has few rows.

The danger is obvious once you see it: if a row's own answer is used to compute its city's average, the feature leaks the target. scikit-learn's `TargetEncoder` handles this with cross fitting. During `fit_transform` it splits the training data into folds and encodes each fold using averages learned from the other folds. Inside a pipeline this happens automatically:

```python
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder

city_target = TargetEncoder(cv=KFold(n_splits=5, shuffle=True, random_state=0))
```

Since scikit-learn 1.9 you pass the fold splitter as `cv`. The older `shuffle` and `random_state` arguments are deprecated. One warning: calling `fit(X, y)` and then `transform(X)` on the same rows skips the cross fitting and leaks. Let the pipeline call `fit_transform` for you.

With only 40 cities, one-hot is fine for our data, but we will try target encoding in Step 10 to see the difference.

## Step 6: Dates

Dates are where beginners leave the most signal on the table. A raw timestamp is just a string; the useful parts are hidden inside it.

### Pull Out Parts of the Date

From one timestamp you can get the hour, the day of the week, the month, and whether it was a weekend. Each answers a different business question: are late-night orders different? Are weekends different? Is December different?

### Make Cycles Cyclical

The hour runs 0, 1, 2 ... 23 and then back to 0. As a plain number, 23 and 0 look far apart, yet 11 p.m. and midnight are one hour apart. The fix is to place the hour on a circle with sine and cosine:

* `hour_sin = sin(2 * pi * hour / 24)`
* `hour_cos = cos(2 * pi * hour / 24)`

Now 23:00 and 00:00 sit next to each other, and a linear model can learn a pattern that peaks at night. Do the same for the month (with 12) and the day of the week (with 7) when they matter.

### Days Since

Two dates together often hide the best feature of all: the time between them. Order date minus signup date gives "days as a member". It is skewed (many new customers, a few very old ones), so we take the log.

Here is the date step as a function that takes the two date columns and returns new ones:

```python
def date_features(frame):
    order = pd.to_datetime(frame["order_time"])
    signup = pd.to_datetime(frame["signup_date"])
    hour, month = order.dt.hour, order.dt.month
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
        "is_weekend": (order.dt.day_of_week >= 5).astype(int),
        "log_days_member": np.log1p((order - signup).dt.days.clip(lower=0)),
    }, index=frame.index)

def date_names(transformer, input_features):
    return np.array(["hour_sin", "hour_cos", "month_sin", "month_cos",
                     "is_weekend", "log_days_member"])
```

The second function tells scikit-learn what the new columns are called, so that `get_feature_names_out` works later. The `clip(lower=0)` guards against a bad row where the signup date comes after the order.

A note on "days since": always measure from the moment of prediction (here, the order time), never from today. "Days since signup until today" changes every day and quietly mixes future time into old rows.

## Step 7: Text Columns

You do not need a language model to get value from a short text column. Simple counts and keyword flags go a long way:

```python
def text_features(frame):
    note = frame["delivery_note"].fillna("")
    return pd.DataFrame({
        "note_length": note.str.len(),
        "note_words": note.str.split().str.len(),
        "note_mentions_size": note.str.lower().str.contains("size|fit").astype(int),
    }, index=frame.index)

def text_names(transformer, input_features):
    return np.array(["note_length", "note_words", "note_mentions_size"])
```

`fillna("")` matters: an empty note is read from the CSV as missing, and we want it to count as zero characters. The keyword flag comes from thinking about the business. A customer who writes "not sure about the size" is telling you they might send it back. For longer text, such as reviews, look at `TfidfVectorizer` from `sklearn.feature_extraction.text`, which also slots into a `ColumnTransformer`.

## Step 8: Ratios and Interactions from Domain Sense

Some of the strongest features are combinations of columns that a person would think of naturally:

* **Price per item**: a 100-unit order of four cheap items is very different from one expensive item. `price / quantity` separates them.
* **Discount share**: a 10-unit discount means a lot on a 15-unit order and little on a 500-unit one. `discount / price` makes them comparable.

```python
def ratio_features(frame):
    discount = frame["discount"].fillna(0)     # no discount recorded means 0
    return pd.DataFrame({
        "log_unit_price": np.log1p(frame["price"] / frame["quantity"]),
        "discount_share": discount / frame["price"],
    }, index=frame.index)

def ratio_names(transformer, input_features):
    return np.array(["log_unit_price", "discount_share"])
```

This is where Step 4 pays off: the missing discount becomes 0 for a reason we understand, and the skewed unit price gets its log.

Do not generate every possible product of every pair of columns. That creates hundreds of noisy features. Add a ratio or interaction when you can say in one sentence why it should matter. Tree models find many interactions on their own; linear models need you to spell out the important ones.

## Step 9: Assemble the ColumnTransformer

Now we put every step in one place. A `ColumnTransformer` sends each group of columns to its own recipe and glues the results side by side. Any column not listed (like `price` and `discount` on their own) is dropped by default, which is exactly what we want here.

```python
from sklearn.preprocessing import FunctionTransformer

def recipe(function, names):
    return make_pipeline(FunctionTransformer(function, feature_names_out=names),
                         StandardScaler())

prep = ColumnTransformer([
    ("num", numbers, ["quantity", "customer_age"]),
    ("ratios", recipe(ratio_features, ratio_names), ["price", "quantity", "discount"]),
    ("onehot", onehot, ["city", "category"]),
    ("ordered", ordered, ["delivery_speed"]),
    ("dates", recipe(date_features, date_names), ["order_time", "signup_date"]),
    ("text", recipe(text_features, text_names), ["delivery_note"]),
])

engineered = Pipeline([
    ("prep", prep),
    ("model", LogisticRegression(max_iter=1000)),
])
```

Why go to the trouble of a pipeline instead of adding columns with pandas first? Three reasons:

1. **No leakage.** The median, the scaling statistics, the list of frequent cities and the target averages are learned only from the training part of each fold.
2. **One object to deploy.** You save `engineered` once, and it takes raw orders exactly as they appear in your CSV. There is no separate cleaning script to keep in sync.
3. **Fair comparisons.** Every experiment goes through the same cross-validation, so the numbers are comparable.

You may notice `quantity` appears in two groups. That is fine: a `ColumnTransformer` can send the same column to several recipes.

## Step 10: Cross-Validate and Read the Gain

Score the engineered pipeline with the same folds as the baseline:

```python
eng_scores = cross_val_score(engineered, X, y, cv=cv, scoring="roc_auc")
print("Baseline:  ", base_scores.mean().round(3), "+/-", base_scores.std().round(3))
print("Engineered:", eng_scores.mean().round(3), "+/-", eng_scores.std().round(3))
```

To see whether target encoding helps with the cities, swap the one-hot step for a `TargetEncoder` on `city` only. Because `prep` is a normal object, you can copy it and change one part:

```python
from sklearn.base import clone

prep_te = clone(prep)
prep_te.transformers = [t for t in prep_te.transformers if t[0] != "onehot"] + [
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
    ("city_te", city_target, ["city"]),
]
te_model = Pipeline([("prep", prep_te), ("model", LogisticRegression(max_iter=1000))])
te_scores = cross_val_score(te_model, X, y, cv=cv, scoring="roc_auc")
print("Target-encoded city:", te_scores.mean().round(3))
```

Finally, check that the gain is not just a quirk of logistic regression. Run the same features through a gradient-boosted tree model:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

hgb_base = make_pipeline(
    ColumnTransformer([
        ("num", "passthrough", ["quantity", "price", "discount", "customer_age"]),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         ["city", "category", "delivery_speed"]),
    ]),
    HistGradientBoostingClassifier(random_state=0),
)
hgb_eng = Pipeline([("prep", prep), ("model", HistGradientBoostingClassifier(random_state=0))])
for name, model in [("Trees, raw", hgb_base), ("Trees, engineered", hgb_eng)]:
    print(name, cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean().round(3))
```

Here is what I got (mean ROC AUC over the five folds; the spread between folds was about 0.01):

| Version | Model | ROC AUC |
|---|---|---|
| Baseline: raw numbers and categories | Logistic regression | 0.707 |
| Engineered features | Logistic regression | 0.803 |
| Engineered, city target-encoded | Logistic regression | 0.807 |
| Baseline: raw numbers and categories | Gradient-boosted trees | 0.703 |
| Engineered features | Gradient-boosted trees | 0.781 |

How to read it:

* The engineered features lift logistic regression by about 0.10, far more than the fold-to-fold spread of 0.01. That is a real gain, not noise.
* Target encoding the cities adds a little. With 40 cities either encoder is fine; with 4,000 the target encoder would win clearly.
* The tree model gains too. Trees are clever, but they still cannot read an hour out of a text timestamp or invent "days as a member".
* With these features, the simple linear model beats the trees. Better features beat a fancier model.

### Which Features Did the Work?

A quick way to see which group matters is to remove one group at a time and watch the score drop:

```python
for name, *_ in prep.transformers:
    smaller = clone(prep)
    smaller.transformers = [t for t in smaller.transformers if t[0] != name]
    model = Pipeline([("prep", smaller), ("model", LogisticRegression(max_iter=1000))])
    score = cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean()
    print(f"without {name:8s} {score:.3f}")
```

On this data, removing the date features costs the most (down to 0.742), then the categories (0.750) and the ratios (0.769). Removing the ordered delivery speed costs almost nothing. That tells you where to spend your next hour.

## Step 11: See What the Model Sees

After fitting, ask the pipeline for the names of every column the model receives:

```python
engineered.fit(X, y)
names = engineered.named_steps["prep"].get_feature_names_out()
print(len(names), "features")
coefs = pd.Series(engineered.named_steps["model"].coef_[0], index=names)
print(coefs.sort_values().round(2).tail(8))
```

You get 58 columns with readable names such as `dates__hour_cos`, `num__missingindicator_customer_age` and `onehot__city_infrequent_sklearn`. The prefix is the name of the group in the `ColumnTransformer`. Because every numeric feature was scaled, the size of each coefficient gives a rough idea of its weight. The top of the list holds clothing, shoes, the unit price, `hour_cos` (late-night orders) and the number of words in the note (the wordiest note is the "not sure about the size" one), which matches the hidden rule in `make_orders.py`. At the other end, books and long membership push away from a return. That is a good sign the features capture real patterns.

You will also see three cities (19, 34 and 36) near the top. Our hidden rule gives cities no effect at all, so those weights are noise: small cities where a few returns happened by chance. This is exactly why rare levels need grouping (`min_frequency`) or shrinking (`TargetEncoder`), and why you should never read a single coefficient as a fact about the world.

Make this check a habit. It catches an ID column that slipped in or a category with hundreds of one-hot columns.

## Common Mistakes and How to Avoid Them

Even careful builders hit these. Each one is easy to fix once you know it.

1. **Fitting on all the data.** Running `SimpleImputer().fit(df)` or `StandardScaler().fit(df)` before splitting leaks test information into training. Put every learned step inside the pipeline and let cross-validation fit it.
2. **Keeping ID columns.** Order numbers, customer IDs and row numbers have no meaning, but a model can memorise them, especially trees. Drop them in Step 2.
3. **Using future information.** Refund amounts, "days until churn", final statuses and anything computed after the event must go. If one feature scores near perfect alone, suspect it.
4. **Measuring "days since" from today.** Always measure from the moment the prediction would be made.
5. **Too many one-hot columns.** A column with thousands of levels creates thousands of sparse columns. Use `min_frequency` or a `TargetEncoder`.
6. **Ordinal codes for unordered categories.** Only use `OrdinalEncoder` with a real order that you spell out (trees are the exception, as they cope with arbitrary codes).
7. **Filling every gap with the median.** Ask why the value is missing. Sometimes it means zero, sometimes "unknown", and the gap itself can be the signal.
8. **Not crashing on new categories.** Set `handle_unknown` so live data with a new city does not break your app.
9. **Judging features without a baseline.** Without a baseline score from the same folds, "it feels better" is all you have.
10. **Shuffling time-ordered data.** If you predict the future from the past, use `TimeSeriesSplit` instead of shuffled folds, so the model never trains on later rows than it is tested on.

## Action Checklist for Your Next Tabular Project

Copy this list and work through it on your own data:

* [ ] Looked at `dtypes`, missing shares and `nunique()` for every column.
* [ ] Dropped ID columns and anything not known at prediction time.
* [ ] Built a baseline pipeline and recorded its cross-validated score.
* [ ] Decided, for each column with gaps, whether missing means median, zero or "unknown", and added missing flags where the gap may carry signal.
* [ ] Scaled numbers only if the model needs it; logged skewed money and count columns.
* [ ] One-hot encoded unordered categories with `handle_unknown` and `min_frequency`.
* [ ] Used `OrdinalEncoder` with an explicit order only for truly ordered categories.
* [ ] Used `TargetEncoder` inside the pipeline for very high-cardinality columns.
* [ ] Turned dates into parts, sine and cosine cycles and "days since" from the prediction moment.
* [ ] Added simple counts or keyword flags for short text columns.
* [ ] Added a few ratios or interactions, each with a one-sentence reason.
* [ ] Put everything into one `ColumnTransformer` inside one `Pipeline`.
* [ ] Compared engineered against baseline on the same folds and checked the gain is larger than the fold spread.
* [ ] Printed `get_feature_names_out()` and looked for surprises.

## Key Takeaways

* **Features beat fancier models on tabular data**: in our test, engineered features lifted the score by about 0.10, and a simple linear model beat gradient-boosted trees on raw columns.
* **Look before you engineer**: types, missing values and cardinality tell you what each column needs, and spot IDs and leaks early.
* **Missing values carry meaning**: choose the fill on purpose and add a flag when the gap may be informative.
* **Dates are gold**: hours, weekdays, cycles and "days since" are often the strongest features you have.
* **One pipeline, no leaks**: a `ColumnTransformer` inside a `Pipeline` learns everything from training folds only and gives you one object to deploy.
* **Always measure**: a baseline, the same folds and a remove-one-group check turn guesswork into evidence.

## Wrapping Up and Next Steps

You now have a complete, repeatable recipe for turning a messy table into features a model can actually use, and a way to prove each step earns its place. Try it on a dataset you care about: your own sales records, a public bike-sharing table or a Kaggle competition. Start with the baseline, add one group of features at a time and keep a note of the score after each change.

When you are ready for more, read the scikit-learn user guide on [column transformers](https://scikit-learn.org/stable/modules/compose.html) and [preprocessing](https://scikit-learn.org/stable/modules/preprocessing.html), then learn to tune your pipeline's settings with cross-validated search. Save this guide, share it with a friend who is building their first model, and give your next model better landmarks instead of raw coordinates.
