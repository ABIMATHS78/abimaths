## Introduction: The Night the Assistant Went Quiet

It is a Saturday in high season. Your booking assistant has answered tourists' questions all week: which ferry reaches the island before noon, whether the zip-line tour takes children, what the cancellation rules are. At 9:40 p.m. the answers start taking twenty seconds, then they stop. The on-call engineer opens a laptop and asks the worst question in operations: **"Where do I even start?"**

A runbook answers that question before anyone has to ask it. It is a short, boring document that says what "working" means for your service, which alerts tell you it has stopped working, what to check first for each likely failure, how to fall back or roll back, and who to call. AI services need one more than most, because they fail in ways ordinary web services don't: the model provider throttles you, a prompt change quietly makes answers worse, the search index goes stale, or the bill triples overnight while every dashboard stays green.

My method fits in three steps. Step one: write down what "working" means. Step two: get an alert when it stops. Step three: practise the rollback before you need it. This cheat sheet walks through each step with a real example, then gives you a one-page runbook you can copy and fill in today.

## Who This Guide Is for and Prerequisites

This guide is for engineers, ML engineers and technical leads who run an AI-powered feature in production, or are about to: a chatbot, an assistant, a summariser, anything that calls a large language model and usually a retrieval index.

You need a service that already logs its requests, a metrics tool (Prometheus and Grafana, a cloud monitoring service or an observability platform; the ideas are the same), a paging or alerting tool, and a staging environment where you can break things on purpose. The YAML examples use Prometheus alerting rules because they are open and well documented, but every rule translates directly to other tools.

If you have not set up monitoring for your models yet, read my guide **AI Model Monitoring in Production: Detecting Drift and Degradation** first. If your deploys are still manual, my guide **CI/CD for Machine Learning: Framework and Automated Deployment** covers the pipeline this runbook assumes.

## Core Concepts of an AI Service Runbook

A runbook is not a design document; it is the thing a tired person reads at 3 a.m. Four ideas hold it together:

* **Service level indicator (SLI):** a number that measures what users feel, such as "share of requests answered without error" or "95th percentile time to first word".
* **Service level objective (SLO):** the target for that number over a window, such as "99.5% of requests succeed over 30 days".
* **Error budget:** what the SLO allows to fail. At 99.5%, you may fail 0.5% of requests in the window. Alerts fire when you spend that budget too fast, not when a single request fails.
* **Fallback ladder:** the ordered list of worse-but-safe ways to keep serving users when the normal path breaks, from cached answers down to a human.

For an AI service, add a fifth idea: **correct-looking failure**. A model can return a fast, polite, fully formatted answer that is wrong. Your SLIs must include at least one measure of answer quality, or your dashboards will be green while your customers book the wrong ferry.

## The Example Service: A Tourism Booking Assistant

Throughout this guide we run a fictional assistant for a tour operator in Costa Rica. Swap in your own service as you go.

* **What it does:** answers questions about tours, transport and policies in English and Spanish, and creates booking requests through a tool call to the booking system.
* **How it works:** the question goes to a retrieval index of about 4,000 tour pages and policy documents, the best passages go into a prompt, an LLM API writes the answer with citations, and a booking tool is called when the user confirms.
* **Traffic:** about 20,000 conversations a day in high season.
* **Who runs it:** a team of four engineers with a weekly on-call rotation, plus a customer-service desk that can take over chats.

## Step 1: Write Down What "Working" Means

Start with five to seven SLIs that a user would notice, each with a target and a place where it is measured. Treat the numbers below as examples to adjust, not industry standards.

| SLI | How it is measured | Target (example) |
|---|---|---|
| Availability | Requests that return an answer without a server or provider error | 99.5% over 30 days |
| Time to first word | p95 of time from request to first streamed token | Under 2.5 s |
| Full answer latency | p95 of time to the last token | Under 10 s |
| Grounded answers | Share of sampled answers whose facts appear in the retrieved passages | 95% or more, daily |
| Booking tool success | Booking calls that succeed and match what the user confirmed | 99% or more |
| Index freshness | Age of the newest document in the retrieval index | Under 24 hours |
| Cost per day | LLM and embedding spend, from your own token counts | Under the daily budget, e.g. $150 |

### How to measure grounding without a research project

Grounding is the SLI teams skip because it sounds hard. It isn't. Every hour, take a random sample of 50 answers and run two cheap checks:

1. **Citation check:** every answer must cite at least one passage ID that was actually retrieved for that request. No citation, or an invented one, is a fail.
2. **Fact check:** pull prices, dates, times and tour names out of the answer with a simple pattern or a small model call, and confirm each appears in the cited passages. A price that is not in the source is a fail.

Once a week, a person reads 20 failed and 20 passed answers to make sure the checks still agree with human judgement. That is enough to catch a bad prompt change within an hour.

### Log what you will need later

Each request should log a request ID, timestamp, model name and version, prompt version, index version, retrieved passage IDs, input and output token counts, latency, outcome and whether a fallback was used. Do not log full personal details: mask names, emails and phone numbers before they reach the logs. When something breaks, these fields let you answer "what changed?" in minutes.

## Step 2: Build Three Dashboards, Not Thirty

Build three dashboards and link them from the runbook.

1. **Users' view:** the SLIs from Step 1, each with its target line, for the last 6 hours and the last 30 days. Error budget remaining, as a single number.
2. **Dependencies:** LLM provider error rate split by status code (especially 429 and 5xx), provider latency, retrieval latency and empty-result rate, booking API errors, token usage per minute and spend so far today.
3. **Changes:** a timeline of deploys, prompt versions, model versions, index rebuilds and config flag changes, drawn as markers on top of the error rate and grounding charts.

The third one saves the night: most AI incidents start right after something changed, and a marker next to the spike turns an hour of guessing into a one-minute decision.

## Step 3: Set Alert Rules and Decide Who Gets Paged

A page should mean "a human must act now, or users will be hurt". Everything else is a ticket for working hours. Good alerts are based on how fast you spend the error budget, not on single bad minutes.

The Google SRE Workbook recommends multiwindow, multi-burn-rate alerts. A burn rate of 1 spends exactly the budget over the window; a burn rate of 14.4 spends 2% of a 30-day budget in one hour. Each alert checks a long window and a short window (about one-twelfth as long) so it fires quickly and also stops quickly once the problem ends. Their recommended starting points:

| Severity | Long window | Short window | Burn rate | Budget spent |
|---|---|---|---|---|
| Page | 1 hour | 5 minutes | 14.4 | 2% |
| Page | 6 hours | 30 minutes | 6 | 5% |
| Ticket | 3 days | 6 hours | 1 | 10% |

With our 99.5% target the budget is 0.5%, so the fast-burn page fires when more than 7.2% of requests fail (14.4 x 0.5%) over both the last hour and the last five minutes. Here it is as a Prometheus rule, with a cost alert beside it:

```yaml
groups:
- name: booking-assistant
  rules:
  - alert: AssistantErrorBudgetFastBurn
    expr: |
      (
        sum(rate(assistant_requests_total{outcome="error"}[1h]))
          / sum(rate(assistant_requests_total[1h])) > (14.4 * 0.005)
      )
      and
      (
        sum(rate(assistant_requests_total{outcome="error"}[5m]))
          / sum(rate(assistant_requests_total[5m])) > (14.4 * 0.005)
      )
    labels:
      severity: page
    annotations:
      summary: Booking assistant is spending its error budget 14x too fast
      runbook: https://wiki.example.com/runbooks/booking-assistant#errors

  - alert: AssistantSpendTooHigh
    expr: sum(increase(assistant_llm_cost_usd_total[24h])) > 225
    for: 15m
    keep_firing_for: 30m
    labels:
      severity: page
    annotations:
      summary: LLM spend in the last 24 hours is over 150% of budget
      runbook: https://wiki.example.com/runbooks/booking-assistant#cost
```

Every alert carries a `runbook` link to the exact section to read. An alert without one is an alert nobody knows how to handle.

### The full alert list for our assistant

| Alert | Threshold (example) | Who |
|---|---|---|
| Error budget fast burn | 14.4x over 1 h and 5 min | Page on-call engineer |
| Error budget slow burn | 6x over 6 h and 30 min | Page on-call engineer |
| Time to first word slow | p95 above 5 s for 15 min | Page on-call engineer |
| Grounding drop | Below 90% in two hourly samples in a row | Page on-call, notify product owner |
| Spend too high | Over 150% of daily budget | Page on-call, notify team lead |
| Index stale | Newest document older than 36 h | Ticket |
| Credential or certificate expiry | Less than 14 days left | Ticket; page at 3 days |
| Safety or data-leak report | Any confirmed report | Page on-call and the security contact |

Keep a rota with a primary and a secondary on-call, and write their contact routes in the runbook itself. If the primary does not acknowledge a page within 10 minutes, it goes to the secondary, then to the team lead.

## Step 4: The Top Eight Failure Scenarios

This is the heart of the runbook. For each likely failure, write the symptoms, the first checks (in order, quickest first), one mitigation that buys time, and when to escalate. Keep each row short enough to read on a phone.

| Scenario | Symptoms | First checks | Mitigation | Escalate when |
|---|---|---|---|---|
| 1. Provider outage or rate limits | Spike in 429 or 5xx from the LLM API; latency up | Provider status page; 429 vs 5xx split; did our traffic jump? | Respect retry-after with backoff and jitter; switch to the backup model or provider; turn on cached answers | Over 30 min, or the backup also fails |
| 2. Model or prompt change regression | Grounding or booking success drops right after a change | Changes dashboard: which prompt or model version went live? | Roll back to the last good prompt or model version via config flag | Rollback does not restore the SLIs within 15 min |
| 3. Stale or broken index | Answers cite old prices or say "I don't know" more often; empty retrievals up | Index age; last rebuild job log; empty-result rate | Repoint to the previous index snapshot; rerun the build | Source data feed is down for more than a day |
| 4. Cost spike | Spend alert; token counts per request up | Tokens per request by route; loops in tool calls; one client sending huge volumes | Cap max tokens and tool-call steps; rate-limit the noisy client; use the smaller model | Spend over 200% of budget, or abuse suspected |
| 5. Safety incident | Users or staff report harmful, rude or off-brand answers | Find the conversations by request ID; prompt and model version; was it a prompt injection? | Block the pattern with an input or output filter; hand that topic to humans | Any risk to a person, or press or legal interest |
| 6. Data leak | Personal or internal data appears in an answer or a log | Which documents were retrieved? Who could see them? Is it in logs or caches? | Pull the document from the index; purge caches; restrict the source | Always: security contact and data protection lead, immediately |
| 7. Bad deploy | Errors or crashes right after a release | Deploy marker; error logs; health checks | Roll back the release to the previous build | Rollback fails, or the database changed |
| 8. Dependency expiry | Sudden 401 or 403 errors; TLS errors | API key age and status; certificate dates; billing status with the provider | Rotate the key or certificate from the secret store; fix billing | No one on call has access to rotate it |

For scenario 1, check your own code before blaming the provider: a retry loop can create its own rate-limit storm. For scenario 6, don't act alone: a data leak has legal reporting deadlines in many countries, so the escalation is the mitigation.

## Step 5: Plan the Rollback and the Fallback Ladder

Rollback means "go back to the last version that worked". Fallback means "keep serving users a simpler way while the normal path is broken". You need both, written down, and switchable with a config flag rather than a code deploy.

### What can be rolled back

Version everything that can change behaviour: application build, prompt templates, model name and settings, index snapshot, tool definitions and filters. Keep at least the last three versions of each ready to switch back to. A prompt is code; store it in Git and deploy it with an ID, never edit it live in a console.

### The fallback ladder

Our assistant steps down one rung at a time, and each rung is a flag:

1. **Backup model or provider:** a second model that passed the same evaluation set, used when the primary fails or is throttled.
2. **Smaller, cheaper model:** for cost spikes, or when the large model is slow. Answers are shorter but still grounded.
3. **Cached answers:** the top 300 questions (ferry times, cancellation policy, what to bring) answered from a reviewed cache, refreshed daily.
4. **Search-only mode:** show the three best matching pages with links, no generated text.
5. **Human handoff:** the chat goes to the customer-service desk with the conversation so far, and the user is told honestly that a person will reply.

```python
import os

FLAGS = {
    "model": os.getenv("ASSISTANT_MODEL", "primary"),        # primary | backup | small
    "cache_only": os.getenv("ASSISTANT_CACHE_ONLY") == "1",
    "search_only": os.getenv("ASSISTANT_SEARCH_ONLY") == "1",
    "handoff_all": os.getenv("ASSISTANT_HANDOFF_ALL") == "1",
}

def answer(question: str, session: dict) -> dict:
    if FLAGS["handoff_all"]:
        return handoff(session, reason="incident")
    cached = cache_lookup(question)
    if FLAGS["cache_only"] or (cached and cached["confidence"] > 0.9):
        return cached or handoff(session, reason="no cached answer")
    passages = retrieve(question)
    if FLAGS["search_only"]:
        return {"type": "links", "items": passages[:3]}
    try:
        return generate(question, passages, model=FLAGS["model"])
    except ProviderError:
        if FLAGS["model"] == "primary":
            try:
                return generate(question, passages, model="backup")
            except ProviderError:
                pass
        return cached or {"type": "links", "items": passages[:3]}
```

The functions `cache_lookup`, `retrieve`, `generate` and `handoff` are your own; the point is the order of the checks. Note the automatic step to the backup model inside `except`: a single failed call tries the next rung at once, while the flags let a person hold the service on a lower rung for as long as the incident lasts.

In production, read the flags from your config service so a change takes effect in seconds without a restart. The rule: **every rung must be tested in staging every month**, or it will not work on the night you need it.

## Step 6: Practise It with a Game-Day Drill

A rollback you have never practised is a hope, not a plan. Once a quarter, run a 90-minute game day in staging (or in production with a tiny slice of traffic, once you are confident).

**Roles:** an incident commander who decides, an operator who types, a scribe who writes the timeline, and a facilitator who injects the failures and knows the answers.

**Script:**

1. **(0:00) Brief:** five minutes on the goal. Nobody is being tested; the runbook is.
2. **(0:05) Inject failure A:** block the primary LLM provider's host from staging, or swap in an invalid API key. Measure: did the alert fire? How long until someone opened the right runbook section? Did the switch to the backup model work?
3. **(0:25) Inject failure B:** deploy a prompt version that drops the citation instruction. Measure: did the grounding sample catch it within the hour (speed it up in staging)? Could the operator roll back the prompt with one flag?
4. **(0:45) Inject failure C:** freeze the index build and replay a request that loops through the booking tool. Measure: index-stale ticket, spend alert, max-step cap.
5. **(1:05) Full ladder:** step down every rung, from backup model to human handoff, and back up again. Check the customer-service desk actually receives the chats.
6. **(1:20) Debrief:** what was slow, what was missing from the runbook, who lacked access. Assign fixes with owners and dates.

**Pass criteria (example):** alert within 5 minutes, right runbook section open within 10, mitigation live within 15, rollback complete within 10 minutes of the decision.

## Step 7: Review Every Incident Without Blame

After every page that hurt users, hold a review within five working days. Fix the system, not a person: people hide mistakes from blame and share them with curiosity.

```text
POST-INCIDENT REVIEW
Title:                       Date:            Severity:
Duration (detected -> resolved):
Users affected (how many, how badly):

Summary (three sentences, plain words):

Timeline (UTC):
  hh:mm  what happened / what we saw / what we did

How we detected it (alert, customer, staff?):
What went well:
What was slow or confusing:
Root causes and contributing factors (ask "why" until it's useful):
Was the runbook right? What to change in it:

Actions (each with an owner and a due date):
  1.
  2.
  3.
```

The most valuable line is "Was the runbook right?". Update the runbook in the same week, or the next on-call person inherits the same confusion.

## Worked Practical Example: The Sunday Cost Spike

Here is how the runbook played out in our example service, in one short timeline.

* **06:10** The spend alert fires: $240 in the last 24 hours against a $150 budget. The primary on-call opens the `#cost` runbook section from the link in the alert.
* **06:14** First check: tokens per request by route. The booking route averages 41,000 tokens instead of about 3,000.
* **06:18** Second check: the changes dashboard shows a new tool definition deployed on Saturday evening. Conversations show the model calling the availability tool again and again for the same date.
* **06:21** Mitigation: the engineer lowers the max tool-call steps from 8 to 3 by flag, and rolls the tool definition back to the previous version. Tokens per request drop to normal within minutes.
* **06:40** Grounding and booking success checked: both normal. Incident closed. Total extra spend: about $110.
* **Review:** root cause was a tool description that did not say "returns all slots for the date", so the model kept asking. Actions: add an evaluation case for repeated tool calls, add an alert on tool calls per conversation above 6, and keep the step cap as a permanent guard.

Nothing heroic happened. That is the point.

## Common Mistakes and Troubleshooting Guidance

### Mistake One: Only Monitoring Uptime

The service returns 200 OK while answers are wrong. Always include a quality SLI such as grounding, and a business SLI such as booking success.

### Mistake Two: Alerting on Every Blip

If people get paged for one slow minute, they learn to ignore pages. Use burn-rate alerts, send anything not urgent to tickets, and delete alerts nobody acted on in the last quarter.

### Mistake Three: Editing Prompts Live

A prompt changed in a console has no version, no review and no rollback. Treat prompts, model settings and tool definitions like code.

### Mistake Four: A Fallback That Was Never Turned On

The cache is empty, the backup model's key has expired, the handoff queue goes nowhere. Test every rung monthly.

## The One-Page Runbook Template

Copy this, fill in every blank, and link it from every alert.

```text
RUNBOOK: [service name]            Owner: [team]      Last reviewed: [date]

1. WHAT IT DOES
   [One paragraph. Users, main dependencies: LLM provider, index, tools.]

2. WHAT "WORKING" MEANS (SLIs and targets)
   Availability ...... [99.5% / 30 days]   Time to first word ... [p95 < 2.5 s]
   Grounded answers .. [>= 95% sampled]    Tool success ......... [>= 99%]
   Index freshness ... [< 24 h]            Cost per day ......... [< $___]

3. DASHBOARDS
   Users' view: [link]   Dependencies: [link]   Changes: [link]

4. ALERTS AND PAGING
   Primary on-call: [rota link]   Secondary: [rota link]   Lead: [name, route]
   Unacknowledged after 10 min -> secondary -> lead
   Security contact: [route]      Provider support: [link, account ID]

5. FAILURE SCENARIOS (symptoms / first checks / mitigation / escalate)
   5.1 Provider outage or rate limits
   5.2 Model or prompt change regression
   5.3 Stale or broken index
   5.4 Cost spike
   5.5 Safety incident
   5.6 Data leak  -> security contact immediately
   5.7 Bad deploy
   5.8 Dependency expiry (keys, certificates, billing)

6. ROLLBACK
   App build: [command]   Prompt: [flag]   Model: [flag]   Index: [flag]

7. FALLBACK LADDER (flags)
   backup model -> small model -> cached answers -> search only -> human handoff

8. AFTER THE INCIDENT
   Review within 5 working days. Update this runbook the same week.
```

## Action Checklist

* Write five to seven SLIs with targets, including one quality SLI.
* Log model, prompt and index versions on every request; mask personal data.
* Build the three dashboards and add change markers.
* Set burn-rate alerts, a spend alert and expiry tickets, each with a runbook link.
* Fill in the eight failure scenarios for your service.
* Put every rollback and fallback rung behind a config flag.
* Run a game day this quarter and fix what it finds.
* Hold a blameless review after every user-facing incident.

## Key Takeaways

* A runbook turns "where do I start?" into a checklist a tired person can follow.
* AI services fail while looking healthy, so measure grounding and task success, not only uptime.
* Alert on error budget burn, and give every alert a runbook link.
* Most incidents follow a change; version prompts, models, indexes and tools so you can roll them back.
* Fallbacks only work if you practise them.

## Wrapping Up

Reliability is a habit of writing things down and practising while nothing is on fire. Start small: this week, fill in sections 1, 2 and 6 of the template and put a runbook link on your most important alert. Next month, run your first game day. The night your assistant goes quiet, you will open the runbook, follow the steps and be back in bed before the coffee gets cold. ¡Pura vida! Reliable is beautiful.
