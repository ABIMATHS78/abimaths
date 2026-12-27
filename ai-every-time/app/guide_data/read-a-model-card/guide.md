## Introduction: The Most Useful Document Most People Skip

Before you build on an AI model, you probably look at a leaderboard, read a launch post, or ask a colleague which model is "best". Very few people open the one document written to answer the question that actually matters: **what can this model be trusted with, and what can't it?**

That document is the **model card**, or for the largest models, the **system card**. It is where the people who built the model describe what it is for, what it was trained on, how it was tested, and where it is known to fail. Some cards are careful and honest. Some are thin. Some are mostly marketing with a table of scores attached. Learning to tell them apart is one of the most practical safety skills you can have, and it takes no coding at all.

Here is a question to keep in mind as you read: if a model scores well on a test, does that tell you it will do well on *your* task? Sometimes yes. Often the honest answer is "we don't know yet", and a good card will say so.

By the end of this guide you will know where to find model and system cards, the ten questions to ask of every card, how to read one section by section, how to spot claims that are not backed by evidence, and how to turn what you learn into a one-page note your team can act on.

## Who This Guide Is for and Prerequisites

This guide is for anyone who chooses or uses an AI model and wants to do it with open eyes:

* Product managers and team leads picking a model for a new feature.
* Developers deciding between open-weights models on Hugging Face.
* Teachers, researchers and analysts who want to know whether a tool is fit for their work.
* People in compliance, procurement or risk who are asked to "check the AI" and are not sure where to start.

You need:

* A web browser and about 45 minutes for your first card.
* One real task you have in mind, written in a sentence or two. "Summarise customer complaints in English and Spanish" is enough.
* A notepad or document for your answers.

No maths or programming is needed. If you later want to test a model on your own examples, the guide [Test Your Prompt Before You Trust It](/guides/test-your-prompt-before-you-trust-it-build-a-20-case-test-set-and-score-every) shows how.

## Why Most People Read Model Cards Wrong

Most people who do open a card make one of three mistakes.

**They read only the scores.** The benchmark table is the most eye-catching part of a card, so it gets all the attention. But a score on a test you do not care about tells you very little. The sections on intended use and limitations are usually more useful, and they are often lower down the page.

**They read what is there and miss what is not.** A card that never mentions languages other than English is telling you something. So is a card with no limitations section. Silence is information.

**They treat the card as the final word.** A card is a claim by the maker. It is valuable, and most makers try hard to be accurate, but it is still written by people who want you to use their model. Your job is to read it the way a good reviewer reads a paper: curious, fair and a little sceptical.

## What Model Cards and System Cards Are

### Where Model Cards Came From

The idea comes from a 2019 research paper, [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993), by Margaret Mitchell and colleagues, presented at the ACM conference on fairness, accountability and transparency. They proposed that every trained model should ship with a short document, a bit like a nutrition label, covering:

* model details (who built it, when, what type of model);
* intended use, and uses that are out of scope;
* factors that might change how well it works, such as different groups of people or conditions;
* the metrics used, and the evaluation and training data;
* results broken down by those factors, not only an overall average;
* ethical considerations, caveats and recommendations.

The key insight was the breakdown. A face detector that is accurate "on average" can be much worse for some groups of people, and an average hides that. The paper asked builders to show the breakdown so users could see it. A companion idea, **datasheets for datasets** by Timnit Gebru and colleagues, did the same for training data.

### Model Cards Versus System Cards

Today you will meet two kinds of document.

| | Model card | System card |
|---|---|---|
| Typical length | One page to a long web page | Often dozens of pages, sometimes a PDF |
| Who publishes it | Anyone who shares a model, from a student to a large lab | Mostly the large labs, for their main models |
| What it covers | The model itself: use, data, results, limits, licence | The model plus the safeguards around it, and safety testing |
| Typical extras | Code to run it, metadata | Red-teaming results, dangerous-capability tests, policy decisions |

A **system card** exists because a large AI product is more than its model weights. It includes filters, system prompts, usage policies and monitoring. Since 2023 the large labs have usually published a system card alongside each major model release, describing safety evaluations and the protections they put in place. Many labs also link their cards to a published safety policy, such as Anthropic's Responsible Scaling Policy, OpenAI's Preparedness Framework or Google DeepMind's Frontier Safety Framework.

### Where to Find Them

→ **Hugging Face model pages.** On the Hugging Face Hub, the model card is the `README.md` file of the model's repository and is shown on the model's main page. A short block of metadata at the top lists things like the licence, languages, training datasets and base model. The [Hugging Face model card documentation](https://huggingface.co/docs/hub/model-cards) explains each field.

→ **Lab documentation pages.** For hosted models, look for "model card", "system card" or "technical report" on the maker's documentation or research pages. The system card is often linked from the launch announcement.

→ **Technical reports.** Some makers put the detail in a longer technical report and keep the card short. Read both.

→ **Regulatory summaries.** In the EU, providers of general-purpose AI models must publish a public summary of the content used to train them, using a template from the European Commission's AI Office. If a model is offered in the EU, that summary can fill gaps in the card about training data.

If you cannot find any card at all for a model you are asked to rely on, write that down. It is the first and most important finding.

## The Ten Questions at a Glance

Here is the whole method. Each question gets its own section below.

1. What is the model for, and what is it not for?
2. How is the training data described, and when does it stop?
3. Which evaluations are reported, and do they match my task?
4. What limitations and failure modes are admitted?
5. What safety testing and red-teaming was done, and what did it find?
6. How does it handle bias, and which languages does it cover?
7. What does the licence allow, and what does it forbid?
8. How were dangerous capabilities tested?
9. What changed since the last version?
10. What is *not* said?

For each one, give the card a traffic-light rating: **green** (clearly answered, and the answer suits your task), **amber** (partly answered, or answered but with a concern) or **red** (not answered, or the answer rules out your use).

## Question 1: What Is the Model For, and What Is It Not For?

Look for sections called "Intended use", "Uses", "Direct use", "Out-of-scope use" or "Misuse".

→ Does the intended use include something close to your task?
→ Is your task listed as out of scope? If a card says "not intended for medical, legal or financial advice" and you are building a benefits helper, that is a red light, however good the scores look.
→ Is the model a base model or an instruction-tuned (chat) model? A base model continues text; it is not built to follow instructions safely.

Ask yourself: if something went wrong in my use, could the maker reasonably say "we told you not to do that"?

## Question 2: How Is the Training Data Described, and When Does It Stop?

Few large models list their exact training data, and you should not expect a full list. But you should expect a description.

→ What kinds of data: public web pages, books, code, licensed data, data from users, synthetic data made by other models?
→ What was filtered out, and how (personal information, harmful content, low-quality pages)?
→ What is the **knowledge cutoff**: the date after which the model has seen little or no data? A model with a cutoff early last year will not know about this year's rules, prices or products unless you give it that information.
→ Was data from users of the maker's products used for training, and can that be switched off?

A vague answer such as "a large mixture of publicly available data" earns amber, not red. Almost every frontier card says something like that. What you are checking is whether anything in the description worries you for your task.

## Question 3: Which Evaluations Are Reported, and Do They Match My Task?

This is where the score tables live. Read them with three questions:

→ **What does each test actually measure?** Look up any benchmark name you do not know. A test of school-level maths questions says little about summarising contracts.
→ **Is anything close to my task reported?** If you need good performance in Swahili and every reported test is in English, the table cannot tell you what you need.
→ **How was it run?** Look for the number of examples shown to the model ("zero-shot", "5-shot"), whether tools or long reasoning were allowed, and who ran the test. Results from the maker's own setup may not match independent results.

An honest card compares the model with other models under the same conditions and says where it does worse, not only where it wins.

## Question 4: What Limitations and Failure Modes Are Admitted?

Look for "Limitations", "Bias, risks and limitations", "Known issues" or "Caveats".

→ Does it mention **hallucination** (stating false things confidently)? Every current language model does this to some degree, so a card that does not mention it is incomplete.
→ Does it describe specific weak areas: long documents, arithmetic, recent events, certain languages, following complex formats?
→ Does it give recommendations, such as "use with human review" or "not for automated decisions about people"?

A long, specific limitations section is a good sign. It means the maker looked for problems and is willing to tell you about them.

## Question 5: What Safety Testing and Red-Teaming Was Done, and What Did It Find?

**Red-teaming** means people (inside or outside the company) deliberately try to make the model behave badly: produce harmful content, leak private data, ignore its instructions or follow instructions hidden in a document.

→ Who did the testing, and were any outside experts involved?
→ What areas were tested: harmful content, privacy, prompt injection, misleading users, over-refusal (refusing harmless requests)?
→ Are results reported, even in general terms, or only the fact that testing happened?
→ What protections were added as a result?

If you plan to let the model read emails, web pages or uploaded files, prompt-injection results matter a lot. "We did extensive safety testing" with no detail is amber at best.

## Question 6: How Does It Handle Bias, and Which Languages Does It Cover?

→ Are results broken down by group, as the original model card paper recommended, or only reported as one average?
→ Which languages are officially supported? On Hugging Face, look at the `language` field in the metadata as well as the text.
→ Is performance in your users' languages reported, or only claimed?

If your users speak a language the card does not mention, treat it as untested, not as unsupported. You will need to test it yourself.

## Question 7: What Does the Licence Allow, and What Does It Forbid?

For open-weights models, the licence is in the metadata and usually in a `LICENSE` file. For hosted models, it is the terms of service and usage policy.

→ Is it a standard open-source licence (such as Apache 2.0 or MIT) or a custom model licence?
→ Are some uses forbidden by an acceptable-use policy?
→ Are there limits on commercial use, on the size of your user base, or on using outputs to train other models?
→ If it is a fine-tune of another model, does the base model's licence also apply? Check the `base_model` field.

When a licence is custom and long, ask whoever handles contracts in your organisation to read it. The card is not legal advice, and neither is this guide.

## Question 8: How Were Dangerous Capabilities Tested?

This question matters most for the most capable models, and it is where system cards differ most from simple model cards. Labs test whether a model could give serious help with things like biological or chemical weapons, cyberattacks, or acting on its own in harmful ways.

→ Which areas were tested, and against what thresholds?
→ What did the lab conclude, and what safeguards did it switch on as a result?
→ Did any outside body, such as a government AI safety or security institute, test the model before release?

For most everyday tasks this will not change your decision. But it tells you how seriously the maker takes safety, and that tends to show up in the rest of the card too.

## Question 9: What Changed Since the Last Version?

Models are updated often, sometimes under the same name.

→ Is there a version number, date or changelog?
→ What got better, and did anything get worse? Honest cards report regressions.
→ If you tested an earlier version, which of your results still hold?

A practical habit: record the exact model version or repository commit you assessed. On Hugging Face, the "Files and versions" tab shows the commit history, and each commit has a short ID you can copy into your note. For a hosted model, record the dated model name the provider gives you rather than a general alias that may point to a newer version later. If the model changes, your assessment is out of date.

## Question 10: What Is Not Said?

This is the most important question and the hardest one. Go back through the card and list the gaps.

→ No limitations section?
→ No results for your language or domain?
→ No information about data from users?
→ Scores, but no comparison with other models, or only with weaker ones?
→ A safety section with claims but no results?

Then ask: is this gap normal for this kind of model, or is it unusual? A small research model with no red-teaming section is normal. A model sold for customer-facing use with no safety section is not.

## Step-by-Step: Reading a Card in 45 Minutes

1. **Write your task in one or two sentences** before you open the card, so the card does not shape your idea of what you need. (2 minutes)
2. **Skim the whole card** without stopping, to see its structure and length. (5 minutes)
3. **Read intended use and limitations first**, before the scores. (10 minutes)
4. **Read the evaluations** and look up any test you do not know. (10 minutes)
5. **Read the safety, licence and version sections.** (10 minutes)
6. **Answer the ten questions** with a traffic light and one line of evidence each. (5 minutes)
7. **List the gaps** and what you will test yourself. (3 minutes)

## Worked Example: Reading an Open Model's Card Section by Section

Let us walk through a typical card for a mid-sized, open-weights, instruction-tuned model on Hugging Face. I will describe the kind of thing you see, not a particular model, so you can apply it to any card.

Our task: *summarise customer support emails in English and Spanish for a small online shop, with a person reviewing every summary.*

**The metadata block.** The licence is a custom community licence, not Apache 2.0. The `language` field lists English and several European languages, including Spanish. The `base_model` field points to the same maker's base model. Verdict on licence: amber, until someone reads the custom terms about commercial use.

**Model details.** The maker, release date, model size and context length are given clearly. Green.

**Intended use.** "Assistant-like chat and text tasks in supported languages." Out of scope: "use in violation of applicable laws" and "use in languages not listed without further testing". Our task fits. Green.

**Training data.** "A new mix of publicly available online data", with a knowledge cutoff given as a month and year, and a note that no data from the maker's users was included. No list of sources. Amber: normal for this kind of model, and nothing alarming for summaries.

**Evaluations.** A table of well-known benchmarks for general knowledge, maths, coding and reasoning, compared with the previous version and two rival models. Nothing about summarisation, and only one multilingual test. Amber: the scores are fine, but they do not test our task.

**Limitations.** A paragraph saying the model "may produce inaccurate, biased or otherwise objectionable responses" and recommending that developers test it for their own use. Amber: honest but general.

**Safety.** A description of fine-tuning for safety, red-teaming by internal and external experts, and a separate safety classifier the maker suggests using alongside the model. Results are described in general terms. Amber leaning green for a low-risk task like ours.

**What is not said.** No results broken down by language for the summarisation-style tests. No information on how well it handles informal, misspelt customer emails.

**Our conclusion:** probably fit for purpose, *if* the licence allows our commercial use and *if* a 20-email test in each language confirms the summaries are accurate. That is a far more useful answer than "it scored well on the leaderboard".

## Telling Marketing from Evidence

Cards sit somewhere between a research paper and an advert. Here is how to tell which parts are which.

### Cherry-Picked Benchmarks

If a card reports only the tests where the model wins, you are seeing a highlight reel. Signs:

* comparisons only with older or smaller models;
* different test settings for different models in the same table;
* a long list of wins with no losses anywhere.

Ask: which well-known tests in this area are missing, and why?

### Test-Data Contamination

Many benchmark questions are published on the internet, and models are trained on the internet. If test questions were in the training data, a high score may show memory rather than skill. This is called **contamination**. Good cards say whether they checked for it and how. If the card says nothing, treat very high scores on old, public benchmarks with caution, and give more weight to newer or private tests.

### Missing Error Bars

A benchmark is a sample of questions. Run a slightly different sample and the score moves. When two models are a point or two apart, the difference may be noise. Good reports give a **confidence interval** (a range, like "plus or minus two points") or at least the number of test questions. If neither is given, do not treat small differences as real.

Other marketing signals: words like "best-in-class", "state-of-the-art" or "safe" without a test behind them, and bar charts whose axes do not start at zero, which make small gaps look large.

## Turning Your Answers into a One-Page Fit-for-Purpose Note

Your reading is only useful if others can use it. Copy this template:

```text
FIT-FOR-PURPOSE NOTE
Model and exact version:        [name, version or commit, date checked]
Card(s) read:                   [links to model card, system card, technical report]
Our task:                       [one or two sentences]
Who is affected if it fails:    [users, customers, staff, the public]

Ten questions (green / amber / red, one line of evidence each)
 1 Intended use:                
 2 Training data and cutoff:    
 3 Evaluations vs our task:     
 4 Limitations:                 
 5 Safety testing:              
 6 Bias and languages:          
 7 Licence:                     
 8 Dangerous capabilities:      
 9 Changes since last version:  
10 What is not said:            

Gaps we will test ourselves:    [e.g. 20 real emails per language]
Conditions for use:             [e.g. human review of every output]
Decision:                       [fit / fit with conditions / not fit]
Review again when:              [new version, new use, or by a date]
Written by / reviewed by:       
```

Keep it to one page. If a red light rules out your use, the note can be short: say which question, quote the card, and stop.

## Common Mistakes and Troubleshooting

**"The card is too technical for me."** Read intended use, limitations and licence, which are usually in plain words. Ask a technical colleague to explain only the evaluation table.

**"There is no card."** Search for a technical report or launch post. If there is still nothing, write "no documentation found" in your note. For anything that affects people, that is usually a reason to choose another model.

**"Two cards use different tests, so I cannot compare."** That is common. Compare what you can, then run the same small test of your own on both models.

**"The card says the model is safe."** Safe for what, tested how, by whom? Look for the evidence behind the word.

**"We assessed it last year."** Check the version. If the model or your use has changed, re-read the card.

## Action Checklist

* [ ] I wrote my task in one or two sentences before opening the card.
* [ ] I found the model card, and the system card or technical report if there is one.
* [ ] I read intended use and out-of-scope use first.
* [ ] I noted the knowledge cutoff and how training data is described.
* [ ] I checked whether any reported evaluation matches my task and my users' languages.
* [ ] I read the limitations and safety sections and noted what was tested.
* [ ] I checked the licence, including the base model's licence.
* [ ] I recorded the exact version I assessed.
* [ ] I listed what the card does not say.
* [ ] I filled in the one-page fit-for-purpose note with a decision and conditions.
* [ ] I planned a small test of my own for every gap.

## Where the Evidence Is Still Unsettled

I want to be honest about what nobody knows yet.

**Benchmarks and real use.** Researchers still disagree about how well benchmark scores predict performance on real tasks. Scores are useful for comparing models, but your own test on your own examples remains the best evidence for your task.

**Dangerous-capability tests.** These tests are new, and there is no agreed standard for where thresholds should sit or how to run them. Different labs test different things in different ways, so results are hard to compare across makers.

**Contamination checks.** There is no single accepted method for proving a model has not seen a test. Checks reduce the risk; they do not remove it.

**What counts as enough documentation.** Laws such as the EU AI Act now require some documentation for general-purpose models, but what a "good" card looks like is still being worked out by regulators, researchers and makers.

None of this means cards are useless. It means you should read them as the best available evidence, not as proof.

## Key Takeaways

* A model card or system card is the maker's own account of what a model is for, how it was tested and where it fails. Read it before you rely on a model.
* Read intended use and limitations before the scores.
* Ask the ten questions and give each a green, amber or red rating with one line of evidence.
* Scores only matter if the tests match your task, were run fairly, and show their uncertainty.
* What a card does not say is often the most useful finding.
* Record the exact version, write a one-page note, and test every gap yourself.

## Wrapping Up

Here is a question to finish with: the next time someone tells you a model is "the best", what will you ask them? I hope it is "best at what, tested how, and what does the card say it should not be used for?"

Pick one model you use today, find its card, and fill in the fit-for-purpose note. It takes less than an hour, and you will know far more about the tool you depend on than most people who use it. Then share the note with your team, so the next person does not have to start from zero.
