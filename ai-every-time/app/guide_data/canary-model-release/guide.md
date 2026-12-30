## Introduction

Your new fraud model beat the old one by four points of recall in the notebook. Lovely. Now the payments team wants it live before month end, which in Lagos means salary day, when transactions triple, fraudsters get busy and every wrongly declined card is an angry customer on social media. Do you flip the switch and pray? That's today's challenge.

Most bad model releases are not caused by bad models. They are caused by a release with no plan: the new model goes to 100% of traffic in one step, nobody wrote down what "good" looks like, and when the decline rate jumps at 6 p.m. nobody knows whether to roll back or how. This guide gives you a release procedure you can run every time: shadow mode first, promotion gates in writing, a canary that grows from 1% to 100% with sticky routing, automatic rollback triggers you have actually rehearsed, and a watch plan for the first 72 hours.

## Who This Guide Is for and Prerequisites

This guide is for ML engineers, data scientists and backend developers who already have a model serving predictions through an API and now need to replace it safely. The example is a card fraud model, but the same steps work for credit scoring, recommendations, search ranking or an LLM prompt change.

You should be comfortable with Python, a web framework such as **FastAPI**, and reading logs with **pandas**. The code is tool-agnostic on purpose. If you run on Kubernetes or a managed serving platform, the last section shows which steps those tools can do for you. The thinking stays the same.

## The Challenge: Swap the Fraud Model Before Salary Day

Here is the setup we will use throughout:

* **Champion (v6):** the fraud model in production today. It scores every card transaction from 0 to 1. Scores of 0.80 or more are declined; scores between 0.50 and 0.80 go to a manual review queue.
* **Candidate (v7):** the new model. Better recall on last quarter's labelled data, slightly different features, a bigger tree ensemble.
* **Traffic:** about 300,000 transactions on a normal day, close to a million on salary day.
* **The catch:** fraud labels arrive late. A chargeback can take weeks, so you cannot measure real recall during the release. You must decide using proxy signals, and you must decide in advance which ones.

The golden rule: **never let the candidate see salary-day traffic for the first time at 100%.** Plan the release so that the risky stages finish on ordinary days, and the big day arrives with the candidate already proven or already rolled back.

## Step 1: Run the New Model in Shadow Mode

In **shadow mode**, the candidate scores every live transaction, but its score is only logged. The champion still makes every decision. The customer never feels the candidate, and you get a free rehearsal on real traffic: real feature values, real load, real edge cases that your test set never had.

### Wire up the shadow call

The rule for shadow code is simple: it must never slow down, break or change the live response. In FastAPI, a background task runs after the response has been sent, which is exactly what we want.

```python
import json, time, logging
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel

from models import champion, candidate   # your loaded v6 and v7 objects

app = FastAPI()
shadow_log = logging.getLogger("shadow")

class Txn(BaseModel):
    txn_id: str
    user_id: str
    merchant_id: str
    features: dict[str, float]

def decide(score: float) -> str:
    if score >= 0.80:
        return "decline"
    if score >= 0.50:
        return "review"
    return "approve"

def shadow_score(txn: Txn, live_score: float, live_ms: float) -> None:
    try:
        t0 = time.perf_counter()
        s = candidate.score(txn.features)
        shadow_log.info(json.dumps({
            "txn_id": txn.txn_id, "merchant_id": txn.merchant_id,
            "live_model": "v6", "live_score": live_score, "live_ms": live_ms,
            "shadow_model": "v7", "shadow_score": s,
            "shadow_ms": (time.perf_counter() - t0) * 1000,
        }))
    except Exception as exc:          # a shadow failure is logged, never raised
        shadow_log.warning(json.dumps({"txn_id": txn.txn_id, "shadow_error": repr(exc)}))

@app.post("/score")
def score(txn: Txn, background: BackgroundTasks):
    t0 = time.perf_counter()
    s = champion.score(txn.features)
    live_ms = (time.perf_counter() - t0) * 1000
    background.add_task(shadow_score, txn, s, live_ms)
    return {"txn_id": txn.txn_id, "score": s, "decision": decide(s), "model": "v6"}
```

Three things to get right here:

* **No side effects.** The shadow path must not write to the review queue, send alerts, block cards or update customer risk profiles. It only logs.
* **Same features.** Feed the candidate the same feature values the champion saw, from the same feature pipeline. If v7 needs a new feature, compute it in production now, not in a batch job, or your shadow results will lie.
* **Capacity.** Shadow mode doubles your scoring work. On a busy service, run the candidate on its own workers or sample a share of traffic (say 30%) rather than slowing the champion.

### Compare the two models

After a few days of shadow traffic, ideally including a weekend, compare the logs. You are looking at four things: score distribution, agreement at the decision threshold, latency and errors.

```python
import json
import numpy as np
import pandas as pd

rows = [json.loads(line) for line in open("shadow.jsonl")]
df = pd.DataFrame([r for r in rows if "shadow_score" in r])

def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))

live = df["live_score"].apply(lambda s: "decline" if s >= 0.8 else "review" if s >= 0.5 else "approve")
shadow = df["shadow_score"].apply(lambda s: "decline" if s >= 0.8 else "review" if s >= 0.5 else "approve")

print("transactions:", len(df))
print("score PSI:", round(psi(df["live_score"], df["shadow_score"]), 3))
print("decision agreement:", round((live == shadow).mean(), 4))
print("decline rate v6 / v7:", round((live == "decline").mean(), 4), round((shadow == "decline").mean(), 4))
print("p95 / p99 latency v6:", df["live_ms"].quantile([.95, .99]).round(1).tolist())
print("p95 / p99 latency v7:", df["shadow_ms"].quantile([.95, .99]).round(1).tolist())
print("shadow errors:", sum("shadow_error" in r for r in rows))
print(pd.crosstab(live, shadow, rownames=["v6"], colnames=["v7"]))
```

How to read the output:

* **PSI (population stability index)** compares the two score distributions. Under 0.1 means they look alike; 0.1 to 0.25 means a noticeable shift worth explaining; above 0.25 means the candidate behaves very differently. A new model *should* differ a bit, but you should be able to say why.
* **Decision agreement** is the headline. If v6 and v7 agree on 99.3% of decisions, the release is really about the 0.7% where they disagree.
* **The cross-tab** shows those disagreements. Pull a sample of transactions that v6 approves and v7 declines, and give them to your fraud analysts. If the analysts say "yes, these look like fraud", that is your best early evidence that v7 is better. If they look like normal salary spending, you have just saved yourself an outage.
* **Latency** at p95 and p99, not the average. A model that is 20 ms slower at p99 can push the whole payment call over a timeout on a busy evening.

Slice everything by segment as well: new merchants, card-not-present transactions, high amounts, each region. A model can agree overall and still go wrong for one group of customers.

## Step 2: Write the Promotion Gates Down

A **promotion gate** is a written rule that says when the candidate may move to the next stage, and when it must go back. Write the gates before the canary starts, agree them with the fraud operations lead, and keep them in the repository next to the model. Gates decided after you have seen the numbers are not gates; they are excuses.

### Pick the metrics that matter

For our fraud swap, the gates cover three layers: the system, the model and the business.

| Layer | Metric | Gate to promote | Roll back if |
|---|---|---|---|
| System | Error rate of /score | under 0.1% | over 0.5% for 5 minutes |
| System | p99 latency | under 120 ms | over 200 ms for 5 minutes |
| Model | Decline rate vs champion | within ±20% relative | over +50% relative for 15 minutes |
| Model | Review queue share | within ±25% relative | queue grows faster than analysts clear it |
| Model | Score PSI vs shadow baseline | under 0.1 | over 0.25 |
| Business | Customer complaints about declines | no rise | clear rise, confirmed by support |
| Business | Analyst-confirmed fraud in v7-only declines | at least 50% | under 20% |

The numbers in this table are an example, not a standard. Use your own history: look at how much each metric moves on a normal week and set the gates outside that normal wobble.

### Check that you have enough data

Fraud is rare, so small samples fool you. Suppose the normal decline rate is 1.2% and you want to notice if the candidate pushes it up to 1.5%. A common rule of thumb for roughly 80% power at 5% significance is about 16 × p × (1 − p) ÷ δ² transactions per group, where p is the base rate and δ the change you care about:

16 × 0.012 × 0.988 ÷ 0.003² ≈ 21,000 transactions on the canary.

Treat that as a floor. Routing is by user, and one busy user's transactions are not independent, so you need somewhat more than the formula says.

At 1% of 300,000 transactions a day, the canary sees 3,000 a day, so it would take a week to reach that. At 25% the canary sees about 75,000 a day and gets there in well under a day. The lesson: **early stages check safety (errors, latency, wild swings), later stages check quality.** Write the minimum sample for each stage into the gates.

### Put it in a file

```yaml
# release/fraud-v7.yaml
candidate: fraud-v7
champion: fraud-v6
routing_key: user_id
salt: fraud-v7-2026-12
stages:
  - {percent: 1,   min_hours: 24, min_requests: 2000}
  - {percent: 5,   min_hours: 24, min_requests: 15000}
  - {percent: 25,  min_hours: 48, min_requests: 21000}
  - {percent: 100, min_hours: 72, min_requests: 0}
rollback:
  error_rate: 0.005          # over 5 minutes
  p99_ms: 200                # over 5 minutes
  decline_rate_ratio: 1.5    # over 15 minutes
owners: [ml-on-call, fraud-ops-lead]
```

## Step 3: Canary at 1%, 5%, 25% and 100%

A **canary** sends a small share of real traffic to the candidate, whose decisions now count. If something is wrong, only that small share is hurt, and you find out before everyone else is.

### Why routing must be sticky

You could send each request to v7 at random with 1% probability. Don't. A customer could be approved by v6, declined by v7 a minute later for the same kind of purchase, then approved again. That is confusing for the customer, painful for support and messy for your analysis.

**Sticky routing** sends the same user (or merchant) to the same model for the whole release. The standard trick is to hash the routing key into a fixed number of buckets:

```python
import hashlib

def bucket(key: str, salt: str, buckets: int = 10_000) -> int:
    digest = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:8], 16) % buckets

def use_candidate(key: str, percent: float, salt: str) -> bool:
    return bucket(key, salt) < percent * 100     # 1% = buckets 0 to 99
```

This has three nice properties:

* The same user always lands in the same bucket, on every server, after every restart.
* Growing from 1% to 5% keeps the first 1% of users in the canary and adds new ones. Nobody flips back and forth.
* A new salt for the next release picks a different set of users, so the same customers are not always your test group.

Do not use Python's built-in `hash()` for this. String hashing is randomised per process, so two workers would route the same user differently.

### Plug it into the endpoint

```python
from release_config import load_config   # reads release/fraud-v7.yaml plus the live percent

@app.post("/score")
def score(txn: Txn, background: BackgroundTasks):
    cfg = load_config()                       # cached, refreshed every few seconds
    if use_candidate(txn.user_id, cfg.percent, cfg.salt):
        served, name, other = candidate, "v7", champion
    else:
        served, name, other = champion, "v6", candidate
    t0 = time.perf_counter()
    s = served.score(txn.features)
    ms = (time.perf_counter() - t0) * 1000
    background.add_task(log_pair, txn, name, s, ms, other)   # keep scoring the other model in shadow
    return {"txn_id": txn.txn_id, "score": s, "decision": decide(s), "model": name}
```

Here `log_pair` is the `shadow_score` function from Step 1, changed to log the name and score of whichever model served plus the other model's shadow score.

Two details make the rest of the release easy. First, **the live percent comes from configuration, not code**, so changing a stage or rolling back is a config change that takes seconds, not a deploy. Second, **every response records which model served it**, and the other model keeps scoring in shadow, so you can still compare both on every transaction.

### Run the stages

| Stage | Traffic | Minimum time | What you are checking |
|---|---|---|---|
| 1 | 1% | 24 hours | Errors, latency, nothing crazy in declines |
| 2 | 5% | 24 hours | Decline and review rates by segment |
| 3 | 25% | 48 hours | Enough data for the quality gates, analyst review of v7-only declines |
| 4 | 100% | 72 hours watch | Everything, with v6 still warm for rollback |

Plan the calendar backwards from salary day. If salary day is the 28th, the 25% stage should finish by the 26th at the latest. If the gates are not met in time, the candidate waits for next month. A delayed release is cheap; a bad salary day is not.

## Step 4: Automatic Rollback Triggers and a Rehearsed Rollback

A rollback plan that lives only in someone's head fails at 2 a.m. You need two things: triggers that roll back without waiting for a human, and a rollback that the team has actually practised.

### Automatic triggers

Run a small check every minute over recent canary traffic, using the thresholds and windows from your release file (5 minutes for errors and latency, 15 for declines):

```python
def breaches(window: dict, rules: dict) -> list[str]:
    found = []
    if window["requests"] < 200:
        return found                          # too little data to judge
    if window["error_rate"] > rules["error_rate"]:
        found.append(f"error rate {window['error_rate']:.2%}")
    if window["p99_ms"] > rules["p99_ms"]:
        found.append(f"p99 {window['p99_ms']:.0f} ms")
    if window["decline_rate_v7"] > rules["decline_rate_ratio"] * window["decline_rate_v6"]:
        found.append("decline rate far above champion")
    return found

problems = breaches(current_window(), cfg.rollback)
if problems:
    set_canary_percent(0)                     # instant: all traffic back to v6
    page_on_call("fraud-v7 rolled back: " + "; ".join(problems))
```

Mind the volume at 1%. On a normal day the canary sees only about 2 transactions a minute, so a 5-minute window holds about 10 requests and this check stays silent. At the 1% stage, widen the windows to an hour (about 125 requests) and lower the minimum to 100; from 5% (about 10 a minute) the short windows work. One error in a tiny window is noise, so at 1% let a human look at error bursts rather than trusting a percentage.

Keep automatic triggers for clear, fast signals: errors, latency, decline-rate explosions. Leave slower judgement calls, such as "these extra declines look like good customers", to a named human with the authority to roll back without a meeting.

### Rehearse the rollback

Before stage 1, do a rollback drill in staging and once in production at 1%:

1. Set the canary to 1% and confirm v7 is serving some traffic.
2. Force a trigger (lower the latency threshold, and the minimum request count, for a few minutes).
3. Time how long until v6 serves 100% again. It should be seconds, not minutes.
4. Check that no request failed during the switch and that the alert reached the on-call phone.
5. Write down the exact command or config change, and who can run it.

Rollback only works if the champion is still there. Keep v6 deployed, warm and scaled for full traffic until the 72-hour watch is over. If your feature pipeline changed for v7, make sure v6 can still read it.

## Step 5: What to Watch in the First 72 Hours

Reaching 100% is not the finish line. Watch in three windows:

**Hours 0 to 2.** Error rate, p99 latency, CPU and memory on the scoring workers, decline and review rates against the champion's shadow scores. Someone sits with the dashboard.

**Day 1.** The review queue: are analysts keeping up? Customer support tickets that mention declined cards. Segment slices: new merchants, high amounts, card-not-present, each region. A model that is fine overall can still hurt one segment.

**Days 2 and 3.** Analyst outcomes on v7-only declines, early chargeback signals, and score drift as the weekend or salary-day pattern arrives. Compare against the same weekday last week, not just yesterday.

After 72 hours with all gates green, retire the champion's live deployment, but keep its artefact, features and config for at least one more month, because real fraud labels are still arriving.

## Where Platforms Do This for You

You do not have to build all of this by hand. Many tools cover parts of it, but check what they mean by "sticky":

* **Argo Rollouts** (Kubernetes) defines canary steps with `setWeight` and `pause`, and can abort a rollout automatically when an analysis step fails. See the [Argo Rollouts canary docs](https://argoproj.github.io/argo-rollouts/features/canary/). **Flagger** offers similar progressive delivery on top of a service mesh or ingress.
* **KServe** sets the canary share with `canaryTrafficPercent` on an InferenceService; setting it back to 0 sends traffic to the previous model. See the [KServe canary example](https://kserve.github.io/website/docs/model-serving/predictive-inference/rollout-strategies/canary-example).
* **Amazon SageMaker** deployment guardrails shift endpoint traffic in canary or linear steps and roll back automatically when CloudWatch alarms fire during a baking period. See [deployment guardrails](https://docs.aws.amazon.com/sagemaker/latest/dg/deployment-guardrails.html). SageMaker also has shadow tests.
* **Feature flag tools** can do percentage rollouts keyed by user ID, which gives you sticky routing in application code without building the hashing yourself.

Platform canaries usually split traffic by request, not by user. That is fine for a stateless image classifier, but for fraud or credit decisions you probably still want user- or merchant-level stickiness in your own code or flag tool. And no platform writes your gates for you: Step 2 is always your job.

## Release Checklist

Copy this into your release ticket:

* [ ] Candidate artefact, features and config versioned and tagged
* [ ] Shadow mode ran for at least 3 days, including a weekend
* [ ] PSI, decision agreement, latency and errors reviewed, by segment
* [ ] Analysts reviewed a sample of disagreements
* [ ] Promotion gates and rollback triggers written in the release file and agreed
* [ ] Minimum samples per stage calculated
* [ ] Sticky routing key and salt chosen
* [ ] Rollback drill done; time to recover recorded
* [ ] Champion stays warm and scaled until the watch ends
* [ ] Stage calendar finishes before salary day or any peak
* [ ] Named owner on call for each stage
* [ ] 72-hour watch plan and dashboard ready

## Common Mistakes

* **Going straight from notebook to 100%.** Offline metrics do not see production features, latency or new fraud patterns.
* **Shadow code with side effects.** One shadow path that writes to the review queue doubles your analysts' work overnight.
* **Random routing per request.** Customers get inconsistent decisions, and your comparison is muddied.
* **Gates written after the results.** You will always find a reason to promote.
* **Judging recall at 1%.** At small shares you see a handful of fraud cases. Use the early stages for safety only.
* **Deleting the champion on day one.** Then rollback means a redeploy under pressure.
* **Releasing during a peak.** Salary day, Black Friday and festive weekends are for watching, not for changing.

## Practice Tasks

Here is your challenge for the week. Try them in order:

1. **Shadow it.** Take any model you serve (even a toy scikit-learn model behind FastAPI) and add a shadow call for a second version. Confirm with a load test that the live p99 does not change.
2. **Compare it.** Run the comparison script on a day of shadow logs. Write two sentences explaining the PSI and the top disagreement cell.
3. **Gate it.** Write a release file with three stages and rollback rules. Ask a teammate to challenge every number.
4. **Route it.** Use the `bucket` function on 100,000 fake user IDs. Check that 1% and 5% give roughly 1,000 and 5,000 users, and that every user in the 1% group is still in the 5% group.
5. **Break it.** Simulate a latency spike in the canary and prove the trigger sets the percent to 0 within a minute.

## Key Takeaways

* Shadow mode is a free rehearsal on real traffic. Use it to compare distributions, decisions and latency before any customer is affected.
* Write promotion gates and rollback triggers before the canary starts, and size each stage so it has enough data for what it checks.
* Grow the canary from 1% to 5%, 25% and 100% with sticky routing by user or merchant hash.
* Make rollback a config change, automate the clear triggers, and rehearse it.
* Keep the champion warm and watch closely for 72 hours, by segment.

## Wrapping Up

A model is only as good as the way you release it. With shadow mode, written gates, a sticky canary and a rollback you have practised, salary day becomes just another busy day on the dashboard. Pick one model you own, run the practice tasks this week, and share the release file with your team so the next person releasing a model has the same safety net. Onye aghana nwanne ya: nobody gets left behind.
