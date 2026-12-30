## Introduction: A Puzzle About Peeking

Here is a puzzle I like to give at the start of every statistics class. You run an A/B test for 28 days. Every morning you open the dashboard, and the first time the p-value drops below 0.05 you declare a winner and stop. Now the twist: the new version is exactly as good as the old one. Nothing changed. How often do you "win"?

Most people answer 5%. After all, that is what p < 0.05 is supposed to mean. The true answer, which we will simulate in Python later in this guide, is about 28%. More than one test in four declares a winner that does not exist. Run 14 daily looks instead of 28 and it is still about 22%.

This matters more now that teams test AI features constantly: a new prompt, a new model, a new retrieval setting. Each change gets an A/B test, and each test gets checked every morning.

In Hungary we say: *Lassan járj, tovább érsz.* Walk slowly and you get further. This guide walks slowly through one complete A/B test, with every number worked by hand and then checked in code. By the end you will be able to plan a test, size it, run it, read it, and explain to your team why looking early is dangerous and what to do instead.

## Who This Guide Is for and What You Need

This guide is for data scientists, machine learning engineers, product analysts and technical product managers who run experiments and want the reasoning behind the dashboard. It moves quickly through the formulas, but every step is shown.

You need:

- Basic probability: proportions, the normal distribution, what a p-value is.
- Python 3 with three libraries:

```bash
pip install numpy scipy statsmodels
```

- About an hour, and ideally a real test you are planning, so you can swap in your own numbers as you go.

## The Experiment: A New Prompt for Reply Suggestions

Our running example is a customer support tool. When an agent opens a ticket, an AI model suggests a reply. The agent can accept it (send it, perhaps after small edits) or ignore it. The team has written a new system prompt that they believe produces more useful replies.

The numbers we will use:

| Fact | Value |
|---|---|
| Current acceptance rate (control) | 10% of sessions |
| Eligible users entering the test per day | about 2,150 |
| Split | 50/50, randomised by user |
| Smallest lift worth shipping | 1 percentage point (10% to 11%) |

Everything that follows uses these numbers. Replace them with yours.

## Step 1: Write the Hypothesis and Pick One Primary Metric

Before any code, write down what you are testing, in one sentence each:

→ **Change:** the new system prompt for reply suggestions.
→ **Hypothesis:** the new prompt increases the share of sessions where the agent accepts the suggestion.
→ **Primary metric:** acceptance rate per user, over the test window.
→ **Guardrail metrics:** things that must not get worse: thumbs-down rate, latency at the 95th percentile, cost per suggestion.
→ **Decision rule:** ship if acceptance rises with p < 0.05 at the planned end date and no guardrail is significantly worse.

Three details matter more than they look.

### Randomise by user, not by request

If you randomise each request, the same agent sees both prompts within a minute, behaviour leaks across arms, and the observations are no longer independent, which breaks the standard error. Assign each user to one arm, keep them there (a hash of the user ID works well), and analyse per user.

### Choose one primary metric

You will track many numbers. Only one decides the test. Picking the winner from ten metrics afterwards means running ten tests and reporting the best one.

### Write it before you start

Put the plan in a dated document: metric, sample size, end date, decision rule. It removes the choices you would otherwise make after seeing the data.

## Step 2: Choose the Minimum Detectable Effect

The minimum detectable effect (MDE) is the smallest true change you want the test to catch reliably. It is a business decision, not a statistical one. Ask: what is the smallest lift that would justify the work of shipping and maintaining the new prompt?

Here the team says 1 percentage point: from 10% to 11%. That is a 10% relative lift.

Two more choices complete the plan:

- **Significance level, alpha = 0.05.** If there is truly no effect, we accept a 5% chance of a false win.
- **Power = 0.80.** If the true lift is exactly 1 point, we want an 80% chance of detecting it. The other 20% is the chance of a false loss (a missed real effect).

A smaller MDE needs far more users. The sample size grows with one over the MDE squared, so halving the MDE roughly quadruples the test. This is the single most important trade-off in planning.

## Step 3: Work Out the Sample Size by Hand

For comparing two proportions, the sample size per arm is:

```text
n = ( z_a * sqrt(2 * p_bar * (1 - p_bar))
    + z_b * sqrt(p1 * (1 - p1) + p2 * (1 - p2)) )^2  /  (p2 - p1)^2
```

where:

- p1 = 0.10 (control), p2 = 0.11 (the rate we want to detect)
- p_bar = (p1 + p2) / 2 = 0.105
- z_a = 1.96 (two-sided, alpha 0.05)
- z_b = 0.8416 (power 0.80)

Now the arithmetic, slowly:

| Piece | Calculation | Value |
|---|---|---|
| 2 * p_bar * (1 - p_bar) | 2 * 0.105 * 0.895 | 0.18795 |
| square root, times 1.96 | 0.43353 * 1.96 | 0.84972 |
| p1(1-p1) + p2(1-p2) | 0.0900 + 0.0979 | 0.1879 |
| square root, times 0.8416 | 0.43347 * 0.8416 | 0.36481 |
| sum, squared | 1.21453^2 | 1.47508 |
| divided by (0.01)^2 | 1.47508 / 0.0001 | **14,751** |

So we need about **14,751 users per arm**, or about 29,500 in total. We round up to 15,000 per arm.

At about 2,150 eligible users a day, 30,000 users takes 14 days. Conveniently, that is exactly two full weeks. Always run whole weeks if you can: support agents on a Monday behave differently from agents on a Saturday, and a test that covers only part of a week measures part of your users.

## Step 4: Check It with statsmodels

statsmodels solves the same problem with its power functions. It works with Cohen's h, an effect size for proportions based on an arcsine transform, so its answer differs from the hand formula by a few users.

```python
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.power import NormalIndPower

baseline, target = 0.10, 0.11
h = proportion_effectsize(target, baseline)   # Cohen's h
n = NormalIndPower().solve_power(effect_size=h, alpha=0.05,
                                 power=0.80, ratio=1.0,
                                 alternative="two-sided")
print(f"Cohen's h = {h:.4f}, users per arm = {n:,.0f}")

for mde in (0.005, 0.01, 0.02):
    h = proportion_effectsize(baseline + mde, baseline)
    n = NormalIndPower().solve_power(effect_size=h, alpha=0.05, power=0.80)
    print(f"MDE {mde*100:.1f} points: {n:,.0f} per arm")
```

Output:

```text
Cohen's h = 0.0326, users per arm = 14,744
MDE 0.5 points: 57,756 per arm
MDE 1.0 points: 14,744 per arm
MDE 2.0 points: 3,835 per arm
```

14,744 against our 14,751: the same answer. Now the loop: halving the MDE to 0.5 points takes the test from about 15,000 to about 58,000 users per arm, from two weeks to about eight. Show your product manager this table before they ask you to detect "any improvement at all".

The function is documented in the [statsmodels NormalIndPower reference](https://www.statsmodels.org/stable/generated/statsmodels.stats.power.NormalIndPower.solve_power.html).

## Step 5: Run the Test

Running the test well is mostly about not changing anything.

- **Start both arms at the same moment.** Do not compare this week's new prompt with last week's old one.
- **Log exposure, not assignment.** Count a user in the test when they actually see a suggestion. Users who were assigned but never opened a ticket add noise.
- **Pin everything else.** For AI features this means the model version, temperature, retrieval index and any other prompt pieces. If the model provider updates the model halfway through, both arms change at once and your test measures a moving target. Use a dated model version if your provider offers one.
- **Do not stop early and do not extend.** The end date is in the plan. Stopping when it looks good and extending when it looks close are both forms of peeking.
- **Watch for breakage, not results.** Check daily that both arms work: errors, latency, empty suggestions. That is a health check, not a look at the p-value.

## Step 6: Check for Sample Ratio Mismatch First

At the end of the test, before you look at the primary metric, check that the split is what you designed. A 50/50 test should give close to equal numbers of users in each arm. If it does not, something broke: a redirect that drops some users, a bot filter that hits one arm harder, a crash in the new prompt path that stops exposures being logged.

This is a **sample ratio mismatch (SRM)**. A chi-square goodness-of-fit test tells you whether the imbalance is bigger than chance allows.

Suppose a colleague's test ended with 15,400 users in control and 14,600 in treatment:

```python
from scipy.stats import chisquare

stat, p = chisquare([15400, 14600])   # expected 50/50 by default
print(f"chi-square = {stat:.1f}, p = {p:.6f}")
```

```text
chi-square = 21.3, p = 0.000004
```

By hand: the expected count is 15,000 in each arm, so the statistic is (400^2 / 15,000) + (400^2 / 15,000) = 10.67 + 10.67 = 21.3. With one degree of freedom, that is far beyond chance.

Many teams use a strict threshold such as p < 0.001 for this check, because it runs on every test and false alarms are costly. If it fails, **do not read the results**. Find the cause first. An SRM means the two groups may differ in more than the prompt, and no significance test can fix that. Our own test came out at exactly 15,000 and 15,000, so we can continue.

## Step 7: Read the Result with a Two-Proportion z-Test

Here are our results after 14 days:

| Arm | Users | Accepted | Rate |
|---|---|---|---|
| Control (old prompt) | 15,000 | 1,540 | 10.27% |
| Treatment (new prompt) | 15,000 | 1,702 | 11.35% |

The observed lift is 11.35% minus 10.27% = **1.08 percentage points**, a relative lift of about 10.5%.

Is that more than noise? Under the null hypothesis (no difference), both arms share one rate, so we pool them:

| Piece | Calculation | Value |
|---|---|---|
| pooled rate | (1,540 + 1,702) / 30,000 | 0.10807 |
| standard error | sqrt(0.10807 * 0.89193 * (1/15,000 + 1/15,000)) | 0.003585 |
| z | 0.0108 / 0.003585 | **3.01** |
| two-sided p-value | 2 * (1 - Phi(3.01)) | **0.0026** |

A p-value of 0.0026 means: if the new prompt truly made no difference, a gap this large or larger would appear about 26 times in 10,000 tests. That is well below our planned 0.05.

## Step 8: Add the Confidence Interval, and Report Both

The p-value says "probably not zero". The confidence interval says "how big". For the interval we use the unpooled standard error, because we no longer assume the rates are equal:

```text
SE = sqrt(0.1135 * 0.8865 / 15,000 + 0.1027 * 0.8973 / 15,000) = 0.003584
95% CI = 1.08 points +/- 1.96 * 0.358 points = 0.38 to 1.78 points
```

In statsmodels ([proportions_ztest](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportions_ztest.html) and [confint_proportions_2indep](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.confint_proportions_2indep.html)):

```python
from statsmodels.stats.proportion import (proportions_ztest,
                                          confint_proportions_2indep)

accepted = [1702, 1540]        # new prompt first, then control
users    = [15000, 15000]

z, p = proportions_ztest(accepted, users)
low, high = confint_proportions_2indep(accepted[0], users[0],
                                       accepted[1], users[1],
                                       method="wald")
print(f"z = {z:.2f}, p = {p:.4f}")
print(f"difference 95% CI: {low:.2%} to {high:.2%}")
```

```text
z = 3.01, p = 0.0026
difference 95% CI: 0.38% to 1.78%
```

Report it like this: *"The new prompt raised acceptance from 10.27% to 11.35%, a difference of 1.08 points (95% CI 0.38 to 1.78 points, p = 0.0026, 15,000 users per arm, 14 days)."*

Notice that the bottom of the interval, 0.38 points, is below our MDE of 1 point: the data are consistent with a lift smaller than the one we said was worth shipping. The interval lets you have that conversation honestly; a bare "significant!" would hide it.

## The Peeking Trap: Simulate It Yourself

Now back to the opening puzzle. We will simulate thousands of A/A tests, where both arms have the same true acceptance rate of 10%, and compare two analysts:

- The **fixed-horizon** analyst looks once, at the end.
- The **peeking** analyst looks every day and stops at the first p < 0.05.

```python
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(7)

def peeking(days, users_per_day=2150, rate=0.10, sims=20_000):
    half = users_per_day // 2
    # daily accepts in each arm; both arms have the SAME true rate
    a = rng.binomial(half, rate, size=(sims, days)).cumsum(axis=1)
    b = rng.binomial(half, rate, size=(sims, days)).cumsum(axis=1)
    n = half * np.arange(1, days + 1)           # users per arm so far
    pooled = (a + b) / (2 * n)
    z = (b / n - a / n) / np.sqrt(pooled * (1 - pooled) * 2 / n)
    p = 2 * norm.sf(np.abs(z))
    peek_win = (p < 0.05).any(axis=1).mean()    # stop at first p < 0.05
    fixed_win = (p[:, -1] < 0.05).mean()        # look once, at the end
    return peek_win, fixed_win

for days in (7, 14, 28, 56):
    peek, fixed = peeking(days)
    print(f"{days:>2} daily looks: peeking {peek:.1%}, fixed horizon {fixed:.1%}")
```

Output (your last digit may differ slightly with another seed):

```text
 7 daily looks: peeking 16.7%, fixed horizon 5.0%
14 daily looks: peeking 21.6%, fixed horizon 5.1%
28 daily looks: peeking 28.0%, fixed horizon 5.3%
56 daily looks: peeking 32.7%, fixed horizon 5.1%
```

There is the answer to the puzzle. The fixed-horizon analyst is wrong 5% of the time, exactly as promised. The peeking analyst is wrong 22% of the time over two weeks and 28% over four, and the longer they keep looking, the worse it gets. With unlimited looks, the false win rate keeps creeping towards 100%.

### Why it happens

Under no effect, the z-statistic does not sit still. As data arrive it wanders like a random walk, up and down around zero. At any single, pre-chosen moment it is outside plus or minus 1.96 only 5% of the time. But each day gives it a new chance to cross the line, and a wandering path that is checked 28 times has many chances. You are not running one test at the 5% level. You are running 28 correlated tests and keeping the first success.

Early days are the worst: with few users the estimate swings widely, so many false wins happen in the first week, exactly when the team is most excited to look.

## Three Honest Ways to Look Early

Wanting to look is reasonable: a broken feature should be stopped quickly. Here are three honest ways.

### 1. Fixed horizon (the default)

Plan the sample size, run to the end date, look once. Check health daily, not the primary result. It is simple, everyone understands it, and for most product tests it is the right choice.

### 2. Sequential testing with alpha spending

If you must look at the result during the test, decide in advance how many looks you will take and **spend** your 5% across them. The best-known design is O'Brien-Fleming, which is very strict early and close to 1.96 at the end.

For five equally spaced looks at a two-sided overall alpha of 0.05, the standard O'Brien-Fleming boundaries are:

| Look | Share of planned users | Stop if abs(z) is above |
|---|---|---|
| 1 | 20% | 4.56 |
| 2 | 40% | 3.23 |
| 3 | 60% | 2.63 |
| 4 | 80% | 2.28 |
| 5 | 100% | 2.04 |

Each boundary is 2.04 times the square root of (5 / look number). In the same simulation as above, with five equally spaced looks, these boundaries gave a false win rate of 5.1%, while using 1.96 at all five looks gave 14.4%. The price is small: the final boundary is 2.04 instead of 1.96, so you need a few percent more users for the same power.

If you cannot fix the look times in advance, a Lan-DeMets spending function generalises this: it says how much alpha you may have used up by each fraction of the planned sample, whenever the look happens. Many experimentation platforms offer a sequential mode built on ideas like these; read their documentation to see which method they use before you trust their "stop now" signal.

### 3. A Bayesian read

A Bayesian analysis answers a question many people find more natural: given the data, how likely is it that the new prompt is better, and how much would we lose if we shipped it and were wrong? With a flat Beta(1, 1) prior on each rate, the posterior for each arm is a Beta distribution, and a few lines of sampling give both answers:

```python
import numpy as np

rng = np.random.default_rng(1)
control = rng.beta(1 + 1540, 1 + 15000 - 1540, 200_000)
new     = rng.beta(1 + 1702, 1 + 15000 - 1702, 200_000)

print(f"P(new prompt better) = {(new > control).mean():.4f}")
loss = np.maximum(control - new, 0).mean()
print(f"expected loss if we ship = {loss * 100:.5f} points")
```

```text
P(new prompt better) = 0.9988
expected loss if we ship = 0.00012 points
```

Be careful with one popular claim: Bayesian tests are not immune to peeking. If you stop the first time "probability better" passes 95%, you will still ship more no-change features than you expect. A Bayesian read is honest when you fix the stopping rule in advance (for example, a maximum sample size and an expected loss threshold) and report the posterior, not when you use it as a licence to look until it says yes.

## Many Metrics, Many Chances to Be Fooled

Peeking is many looks at one metric. Its twin is one look at many metrics. If you check 20 independent metrics that truly did not change, the chance that at least one shows p < 0.05 is 1 - 0.95^20, about **64%**.

The first defence is the plan: one primary metric decides, guardrails only block. When you do need to test several metrics as equals, adjust the p-values. The Holm method controls the chance of any false win, like Bonferroni, but is never less powerful:

```python
from statsmodels.stats.multitest import multipletests

metrics = ["acceptance", "edits after accept", "thumbs-down",
           "latency p95", "7-day return"]
pvals = [0.0026, 0.031, 0.044, 0.21, 0.62]

reject, adjusted, _, _ = multipletests(pvals, alpha=0.05, method="holm")
for m, p, a, r in zip(metrics, pvals, adjusted, reject):
    print(f"{m:<20} raw {p:.4f}  Holm {a:.4f}  {'significant' if r else '-'}")
```

```text
acceptance           raw 0.0026  Holm 0.0130  significant
edits after accept   raw 0.0310  Holm 0.1240  -
thumbs-down          raw 0.0440  Holm 0.1320  -
latency p95          raw 0.2100  Holm 0.4200  -
7-day return         raw 0.6200  Holm 0.6200  -
```

By hand: sort the p-values, multiply the smallest by 5, the next by 4, and so on, stopping at the first one above 0.05. 0.0026 times 5 is 0.013, a win. 0.031 times 4 is 0.124, so we stop. The "edits" and "thumbs-down" results that looked significant on their own were not, once we account for looking at five metrics. See the [multipletests reference](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html) for other methods.

## What Is Special About Testing AI Features

Everything above applies to any A/B test. AI features add a few traps of their own.

- **Outputs vary run to run.** The same prompt can give a different reply each time. That is part of the variance the test measures, but it means a pilot of a few dozen examples tells you very little. Do your offline evaluation first, then use the A/B test for real behaviour.
- **Novelty effects.** Users may try a new suggestion simply because it is new. Compare week 1 with week 2.
- **Cost and latency are real metrics.** A prompt that is longer or calls a bigger model may win on acceptance and lose on cost. Make them guardrails, and write down in the plan how much extra cost a point of acceptance is worth.
- **The model can change under you.** Pin the version, and note in the plan which version both arms use.

## The Checklist

Before the test:

- [ ] One-sentence change, hypothesis and primary metric written down
- [ ] Guardrail metrics listed
- [ ] Randomisation unit is the user (or account), with sticky assignment
- [ ] MDE agreed with the product owner
- [ ] Sample size calculated (by hand and in code) and rounded up to whole weeks
- [ ] End date and decision rule written in a dated plan
- [ ] Model version and all other settings pinned in both arms

During the test:

- [ ] Daily health checks: errors, latency, exposures per arm
- [ ] No looks at the primary metric's p-value, unless a sequential plan says so

After the test:

- [ ] Sample ratio mismatch check passed
- [ ] z-test and 95% confidence interval for the primary metric
- [ ] Guardrails checked, with Holm if several metrics are judged together
- [ ] Result reported with effect size, interval, p-value, sample size and dates

## Common Mistakes

→ **Stopping at the first p < 0.05.** The peeking trap. Fixed horizon, or a sequential design planned in advance.
→ **Extending a test that is "almost significant".** This is peeking too. If you need more power, plan the next test bigger.
→ **Reading results before the SRM check.** A broken split makes every number after it meaningless.
→ **Choosing the metric afterwards.** With enough metrics, something always "wins".
→ **Reporting only the p-value.** Always give the interval. A tiny, significant lift and a large, uncertain one look identical as p-values.
→ **Reading "not significant" as "no effect".** It means the test could not tell. Check the interval: if it runs from -0.2 to +1.5 points, you have learned little.

## Puzzles to Try

1. Your product manager wants to detect a lift of 0.25 percentage points from a 10% baseline. Roughly how many users per arm will that need?
2. A test shows p = 0.03 for the primary metric on day 6 of a planned 14. Your colleague says, "It is significant, let us ship." What do you say?

Answers:

1. The MDE is a quarter of 1 point, so about 4 x 4 = 16 times 14,751, roughly 236,000 users per arm (the full formula with p2 = 0.1025 gives about 229,000, because the variance changes a little too). At 2,150 users a day, that is well over 200 days. A different metric or a bigger change is probably a better plan.
2. Day 6 of 14 is one of many looks; the 0.03 is not a real 3% false win rate. Keep running to day 14 and decide then, or, if the plan had a sequential design, check the boundary for that look, which would be far stricter than 0.05.

## What to Do Next

1. Take a test you are planning and fill in the plan from Step 1. Calculate its sample size by hand and with statsmodels, and see whether the end date is realistic.
2. Run the peeking simulation with your own traffic and baseline rate. Showing your team their own false win rate is more persuasive than any article.
3. Run an A/A test on your experimentation setup. It is the cheapest way to find broken randomisation, logging gaps and SRM before they ruin a real test.
4. If your team needs early looks, write a sequential design and its boundaries into the plan before the test starts.

Walk slowly, and you will get further. Your test results will too.
