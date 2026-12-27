## Introduction to Risk Classification Under the EU AI Act

**Risk classification** is the first question the EU AI Act asks about any AI system, and the answer decides almost everything that follows: whether you may use the system at all, whether you face a long list of technical and paperwork duties, or whether you only need to tell people they are talking to a machine. The Act (Regulation (EU) 2024/1689) does not regulate "AI" as one thing. It sorts systems into four groups: prohibited practices, high-risk systems, systems with transparency duties, and everything else, which is most AI in use today.

The question small businesses and developers ask most often is simple: "Is our system high-risk?" Most teams answer it by gut feeling, and gut feeling is wrong in both directions. Some assume their friendly customer chatbot is high-risk and spend months on documents they never needed. Others assume their CV-ranking tool is "just a helper" and discover too late that employment is one of the areas the law names directly.

This guide walks one AI system at a time through the classification, in the order the law itself uses. My motto applies here: read the rule, then the exceptions. You will get seven steps, decision prompts you can copy, five worked examples, a one-page record template and the dates as they stand in December 2026, after the **Digital Omnibus on AI** moved several deadlines.

One plain note before we start: this is a practical method for a first assessment, not legal advice. For a system that touches people's jobs, money, education or safety, have a lawyer check your conclusion.

## Who This Guide Is For and What You Need

This guide is for founders, product managers, developers and compliance leads in small and medium-sized organisations that build, buy or use AI and sell to people in the European Union. You do not need a legal background. You need three things:

1. **One AI system, described in one sentence.** Classification is done per system and per intended purpose, never for "our AI" in general.
2. **The intended purpose.** What is the system for, who uses it, and whose lives does its output affect? The same model can be minimal risk in one product and high-risk in another.
3. **About an hour**, the Act's text open on [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj), and a document where you write down each answer as you go.

Write the purpose down before you start. Here is a template to fill in:

```text
SYSTEM PURPOSE (one paragraph)
- What the system does:            e.g. "ranks job applications by fit to a role"
- Who uses it:                     e.g. "our recruiters"
- Who is affected by its output:   e.g. "job applicants"
- What decision it feeds:          e.g. "who gets invited to interview"
- Where it is used or sold:        e.g. "Belgium, the Netherlands, online across the EU"
```

## Before Step One: Is It an AI System, and What Is Your Role?

### Is It an "AI System" at All?

Article 3(1) defines an AI system as a machine-based system that is designed to operate with varying levels of autonomy, may show adaptiveness after deployment, and **infers** from the input it receives how to generate outputs such as predictions, content, recommendations or decisions. The key word is "infers". A machine learning model, a large language model or a computer vision system infers. A spreadsheet formula or a fixed rule written by a person ("if income is below X, reject") usually does not. The Commission has published guidelines on this definition; when a system sits on the border, read them and record your reasoning.

### Provider or Deployer?

The Act gives different duties to different roles, so name yours for this system:

- **Provider:** you develop the AI system (or have it developed) and place it on the market or put it into service under your own name or trademark. Most high-risk duties fall on providers.
- **Deployer:** you use an AI system under your authority in a professional activity. A bank using a bought credit-scoring tool is a deployer.
- **Importer and distributor:** you bring a non-EU system into the EU, or pass it along the supply chain.

Watch Article 25. A deployer or distributor **becomes a provider** of a high-risk system if they put their own name or trademark on it, make a substantial modification to it, or change the intended purpose of a system so that it becomes high-risk. Wrapping a general chatbot into a tool that screens job applicants is exactly that kind of change.

## Step One: Check the Prohibited Practices (Article 5)

The bans in Article 5 have applied since **2 February 2025**, so check them first. If your system falls under one, the classification ends here: you may not place it on the EU market or use it. The banned practices are:

1. Subliminal, manipulative or deceptive techniques that materially distort behaviour and cause, or are likely to cause, significant harm.
2. Exploiting vulnerabilities due to age, disability or a specific social or economic situation, in a way that causes significant harm.
3. Social scoring that leads to unjustified or disproportionate detrimental treatment.
4. Predicting the risk that a person will commit a crime based solely on profiling or personality traits.
5. Building facial recognition databases through untargeted scraping of images from the internet or CCTV.
6. Emotion recognition in the workplace and in education institutions, except for medical or safety reasons.
7. Biometric categorisation that infers race, political opinions, trade union membership, religious or philosophical beliefs, sex life or sexual orientation.
8. Real-time remote biometric identification in publicly accessible spaces for law enforcement, apart from narrow, authorised exceptions.

The Digital Omnibus on AI added two more bans, which apply from **2 December 2026**: AI systems that generate non-consensual intimate or sexual images of real, identifiable people, and AI systems that generate child sexual abuse material. The Commission has also published guidelines on the prohibited practices with examples.

```text
STEP ONE PROMPT
Does the system do any of the eight (now ten) things in Article 5?
- Yes  -> STOP. Outcome: PROHIBITED. Redesign or abandon.
- No   -> Record "No prohibited practice" and why, then go to Step Two.
```

## Step Two: The Annex I Product Route (Article 6(1))

The first route into high-risk is through product safety law. Under Article 6(1), an AI system is high-risk if **both** of these are true:

1. It is a product, or a safety component of a product, covered by one of the EU laws listed in Annex I. Examples include medical devices, in vitro diagnostic devices, toys, lifts, radio equipment and personal protective equipment. Vehicles, aviation and some transport law sit in a separate section with their own route.
2. That product must undergo a **third-party conformity assessment** under that law (a notified body checks it, not only you).

An AI module that reads X-rays inside a medical device is the classic case. After the omnibus, AI in machinery is handled through the Machinery Regulation rather than directly through the AI Act's high-risk regime, and the definition of a "safety component" was narrowed.

```text
STEP TWO PROMPT
Is the system a product or safety component under an Annex I law,
AND does that law require a third-party conformity assessment?
- Yes to both -> Outcome: HIGH-RISK (Annex I route). Rules apply from 2 Aug 2028.
- Otherwise   -> go to Step Three.
```

## Step Three: The Annex III Use Areas (Article 6(2))

The second route, and the one most small businesses meet, is the list of use areas in Annex III. A system used for one of these purposes is high-risk unless the exemption in Step Four applies. Read the purpose, not the technology.

### The Eight Areas With Examples

| Area | Examples of high-risk uses |
| --- | --- |
| 1. Biometrics | Remote biometric identification; emotion recognition and biometric categorisation (where not banned) |
| 2. Critical infrastructure | Safety components in road traffic or in water, gas, heating or electricity supply |
| 3. Education and vocational training | Deciding admission; evaluating learning outcomes; assessing the level of education a person can access; monitoring students for prohibited behaviour during tests |
| 4. Employment and workers management | Recruiting and selecting (targeted job ads, filtering applications, evaluating candidates); decisions on promotion, termination, task allocation, monitoring and evaluating performance |
| 5. Essential private and public services | Eligibility for public benefits; **creditworthiness and credit scores** (fraud detection excluded); risk and pricing in life and health insurance; triaging emergency calls |
| 6. Law enforcement | Assessing risk of becoming a victim; polygraph-like tools; evaluating evidence reliability |
| 7. Migration, asylum and border control | Assessing security or health risks; examining asylum, visa and residence applications |
| 8. Justice and democratic processes | Helping courts research and interpret facts and law; systems intended to influence elections or voting behaviour |

### How to Read the List

Each area is worded precisely, so compare your purpose with the exact text in Annex III, not with the summary above. "Creditworthiness" covers scoring people, not businesses. "Employment" covers every stage from job advert to dismissal, including tools a manager uses to allocate shifts. If your purpose does not match any line, the system is not high-risk under Annex III, and you skip to Step Five.

```text
STEP THREE PROMPT
Write the exact Annex III point your purpose matches (e.g. "Annex III, point 4(a)").
- A match    -> provisionally HIGH-RISK. Go to Step Four.
- No match   -> go to Step Five.
```

## Step Four: The Article 6(3) Exemption

Article 6(3) lets a provider conclude that an Annex III system is **not** high-risk when it does not pose a significant risk of harm to people's health, safety or fundamental rights, including by not materially influencing the outcome of decision-making. The system must meet at least one of four conditions:

1. It performs a **narrow procedural task**, such as turning unstructured documents into structured data or sorting incoming files into categories.
2. It **improves the result of a human activity already completed**, such as polishing the language of a letter a person wrote.
3. It **detects decision-making patterns or deviations** from earlier patterns, without replacing or influencing the human assessment without proper human review.
4. It performs a **preparatory task** to an assessment that is relevant to an Annex III purpose.

### The Profiling Rule

There is one hard limit: an Annex III system that performs **profiling of natural persons** is always high-risk. Profiling means automated evaluation of personal aspects, such as work performance, economic situation, reliability or behaviour. A tool that scores applicants on predicted job performance profiles them, so the exemption is closed to it.

### Why You Must Still Document and Register

The exemption is not a quiet way out. Under Article 6(4), a provider who relies on it must **document the assessment before** placing the system on the market and hand it over to national authorities on request. Under Article 49(2), the provider must also **register** the system in the EU database. The Commission's omnibus proposal tried to remove that registration duty, but the final Regulation (EU) 2026/1744 kept a simplified registration. Article 6(5) asks the Commission to publish guidelines with practical examples of high-risk and non-high-risk uses; check the current version before you rely on the exemption.

```text
STEP FOUR PROMPT
1. Does the system profile natural persons?     Yes -> HIGH-RISK. Stop here.
2. Which of the four conditions does it meet?   Name it and explain in 3-5 sentences.
3. Could its output materially change the decision about a person?
   - Yes -> HIGH-RISK.
   - No  -> NOT HIGH-RISK under 6(3). Document it and register it (Art. 49(2)).
```

## Step Five: Transparency Duties (Article 50)

Whatever the result so far, check Article 50. Its duties have applied since **2 August 2026** and sit on top of any other outcome: a high-risk chatbot still has to say it is a chatbot.

### What Providers Must Do

- **Chatbots and other systems that interact with people:** design them so people are told they are dealing with an AI system, unless that is obvious from the context.
- **Systems that generate synthetic audio, images, video or text:** mark the output in a machine-readable format so it can be detected as AI-generated. For systems already on the market before 2 August 2026, the omnibus gave until 2 December 2026, so that grace period has now ended.

### What Deployers Must Do

- **Deepfakes:** disclose that image, audio or video content has been artificially generated or manipulated. Artistic, satirical and fictional works get a lighter, non-intrusive disclosure.
- **AI-generated text published to inform the public on matters of public interest:** disclose it, unless a person has reviewed it and someone holds editorial responsibility.
- **Emotion recognition or biometric categorisation (where allowed):** inform the people exposed to it.

If your system has only these duties, the outcome is **limited risk**.

## Step Six: If You Build General-Purpose AI Models

Steps One to Five classify AI systems. A separate chapter of the Act covers **general-purpose AI models**: models trained on large amounts of data that can perform a wide range of tasks, such as the large language models behind chat assistants. These rules have applied since **2 August 2025**, and models placed on the market before that date have until 2 August 2027 to comply.

If you train and release such a model, you must keep technical documentation, give downstream providers the information they need, put in place a policy to respect EU copyright law, and publish a summary of the content used for training using the Commission's template. Models with **systemic risk** (presumed when training compute exceeds 10^25 floating-point operations) carry extra duties: evaluations, adversarial testing, serious incident reporting and cybersecurity. The voluntary General-Purpose AI Code of Practice is one way to show compliance.

Most small businesses do not build these models; they build on top of them. Calling a model through an API makes you, at most, the provider of your own AI system, which you classify with Steps One to Five. Fine-tuning a model can make you a provider of a modified model in some cases, so record what you changed.

## Step Seven: What Follows From Each Outcome

### The Four Outcomes

| Outcome | What it means | Main duties | Applies from |
| --- | --- | --- | --- |
| Prohibited | Banned practice under Article 5 | Do not place on the market or use | 2 Feb 2025 (two new bans: 2 Dec 2026) |
| High-risk | Annex I route or Annex III without exemption | Full high-risk regime for providers; Article 26 duties for deployers | Annex III: 2 Dec 2027; Annex I: 2 Aug 2028 |
| Limited risk | Transparency duties only | Article 50 disclosures and marking | 2 Aug 2026 |
| Minimal risk | None of the above | No specific duties; voluntary codes; AI literacy | Now |

### Duties for High-Risk Providers

Providers of high-risk systems need a risk management system (Article 9), data governance for training, validation and test data (Article 10), technical documentation (Article 11), automatic logging (Article 12), instructions for deployers (Article 13), human oversight by design (Article 14), and accuracy, robustness and cybersecurity (Article 15). They also need a quality management system, a conformity assessment, an EU declaration of conformity, CE marking, registration in the EU database, post-market monitoring and serious incident reporting. The omnibus extended some SME reliefs, such as simplified technical documentation and lower caps on fines, to small mid-cap companies.

### Duties for High-Risk Deployers

Deployers must use the system according to its instructions, assign human oversight to people with the competence and authority to do it, make sure input data under their control is relevant, monitor the system, keep the logs it generates for at least six months, and inform workers and their representatives before using it at work. Public bodies, private bodies providing public services, and deployers of credit-scoring and life or health insurance systems must also carry out a **fundamental rights impact assessment** under Article 27. People affected by a decision based on a high-risk system have a right to an explanation under Article 86.

### The Dates After the Digital Omnibus

The Digital Omnibus on AI, Regulation (EU) 2026/1744, was published in the Official Journal on 24 July 2026. It replaced the original high-risk start dates with fixed ones:

```text
2 Feb 2025   Prohibited practices (Art. 5) and AI literacy (Art. 4) apply
2 Aug 2025   General-purpose AI model rules apply
2 Aug 2026   Transparency duties (Art. 50) apply
2 Dec 2026   Two new bans apply; marking grace period ends for generative systems already on the market
2 Dec 2027   Annex III high-risk rules apply (moved from 2 Aug 2026)
2 Aug 2028   High-risk rules for AI in Annex I products apply (moved from 2 Aug 2027)
```

The delay is not a holiday. A high-risk system needs a risk management process, data governance and technical documentation that take many months to build, and buyers already ask for them in procurement.

### AI Literacy for Every Outcome

Article 4 applies to providers and deployers whatever the risk level. The omnibus softened it: you must take measures to support the AI literacy of your staff and others who operate AI on your behalf, rather than guarantee a set level. In practice that means short, role-based training and a written record of who learned what.

## Worked Example One: A CV Screener

A recruitment agency buys a tool that reads CVs and ranks applicants by predicted fit for each role.

1. AI system? Yes, it infers a ranking from CVs. The agency is the **deployer**; the vendor is the provider.
2. Prohibited? No, unless it analyses candidates' emotions in video interviews, which would be banned emotion recognition at work.
3. Annex I? No.
4. Annex III? Yes, point 4(a): recruitment and selection, filtering applications and evaluating candidates.
5. Exemption? No. Ranking people by predicted fit is profiling, so the system is always high-risk.

**Outcome: high-risk, from 2 December 2027.** The vendor carries the provider duties. The agency must follow the instructions, assign trained human oversight, keep logs and tell applicants that an AI system is used. If the agency rebrands the tool as its own product, it becomes the provider.

## Worked Example Two: A Customer Service Chatbot

An online shop runs a chatbot that answers questions about orders, returns and opening hours, built on a general-purpose model through an API.

1. AI system? Yes. The shop is the **provider** of the chatbot system, because it built and runs it under its name.
2. Prohibited? No.
3. Annex I and Annex III? No. Answering shopping questions is not on either list.
4. Transparency? Yes. People must be told they are chatting with an AI.

**Outcome: limited risk.** Add a clear line such as "You are chatting with our AI assistant" at the start of each conversation, and train the support team that maintains it.

## Worked Example Three: Credit Scoring

A fintech start-up builds a model that scores consumers applying for small loans and sells it to lenders.

1. AI system? Yes. The start-up is the **provider**; each lender is a **deployer**.
2. Prohibited? No.
3. Annex III? Yes, point 5(b): evaluating the creditworthiness of natural persons. The carve-out for fraud detection does not apply, because the purpose is lending decisions.
4. Exemption? No. It profiles applicants' economic situation.

**Outcome: high-risk, from 2 December 2027.** The start-up needs the full provider regime. Lenders must carry out a fundamental rights impact assessment before first use.

## Worked Example Four: Online Exam Proctoring

An edtech company sells software that watches students through their webcams during online exams and flags possible cheating for a teacher to review.

1. AI system? Yes. The company is the **provider**; each school or university is a **deployer**.
2. Prohibited? Only if it infers students' emotions, such as stress, which is banned in education. Remove any such feature.
3. Annex III? Yes, point 3(d): monitoring and detecting prohibited behaviour of students during tests.
4. Exemption? Flagging specific students for suspected cheating materially influences decisions about them, so it fails the test.

**Outcome: high-risk, from 2 December 2027**, with a redesign if any emotion feature exists.

## Worked Example Five: An Internal Meeting Summariser

A consultancy uses an AI tool to summarise internal meeting notes and draft action lists for its own staff.

1. AI system? Yes. The consultancy is a **deployer**.
2. Prohibited? No. Annex I? No. Annex III? No; summarising notes is not about hiring, evaluating or managing workers.
3. Transparency? Not for internal summaries that are not published to inform the public.

**Outcome: minimal risk.** The only duty is AI literacy: show staff how to check summaries for errors and what not to paste in. Re-run the check if someone starts using the summaries to evaluate employees' performance, because that would move the system into Annex III point 4(b).

## A One-Page Classification Record

Keep one record per system and review it whenever the purpose, the users or the model changes. Copy this template:

```text
AI ACT CLASSIFICATION RECORD
System name:                 ______________________
Version and date:            ______________________
Owner:                       ______________________
Intended purpose:            (one paragraph, from the purpose prompt)
Is it an AI system (Art. 3(1))?   Yes / No, because ...
Our role:                    Provider / Deployer / Importer / Distributor
Art. 25 check (rebranding, modification, new purpose): ...

Step 1  Prohibited practice (Art. 5)?        No / Yes: point ...
Step 2  Annex I product, third-party check?  No / Yes: law ...
Step 3  Annex III area?                      No / Yes: point ...
Step 4  Art. 6(3) exemption?                 N/A / Applies: condition ... / Profiling: Yes
        Assessment documented on: ________  Registered in EU database on: ________
Step 5  Art. 50 duties?                      None / Chatbot notice / Output marking / Deepfake / Public-interest text
Step 6  General-purpose AI model provider?   No / Yes: duties ...

OUTCOME:   Prohibited / High-risk / Limited risk / Minimal risk
Applies from: ________
Next actions and owners: ...
AI literacy measures (Art. 4): ...
Reviewed by: ________   Next review date: ________
```

## Common Mistakes

- **Classifying the model instead of the system.** The same model can sit in a minimal-risk summariser and a high-risk hiring tool. Classify each use.
- **Assuming "the vendor handles it".** Deployers of high-risk systems have their own duties, and a deployer who rebrands or repurposes a system becomes its provider.
- **Using the Article 6(3) exemption for profiling systems.** If the system evaluates people's personal aspects, the exemption is closed, however small the tool feels.
- **Treating the exemption as a silent opt-out.** You must document the assessment before launch and register the system.
- **Forgetting transparency for low-risk tools.** A minimal-risk system that talks to customers still has Article 50 duties.
- **Reading the delay as a reprieve.** Annex III rules now apply from 2 December 2027, but the work to meet them takes many months.
- **Doing the check once.** A new feature, such as emotion detection or performance scoring, can move a system into another group.

## Key Takeaways

- Classify one system and one intended purpose at a time, and name your role first.
- Check the bans first, then the Annex I product route, then the Annex III areas, then the Article 6(3) exemption.
- Profiling of people keeps an Annex III system high-risk.
- Relying on the exemption still means documenting the assessment and registering the system.
- Transparency duties under Article 50 have applied since 2 August 2026 and stack on top of other outcomes.
- After the Digital Omnibus on AI, Annex III high-risk rules apply from 2 December 2027 and rules for AI in products from 2 August 2028.
- AI literacy applies to everyone, at every risk level.

## Wrapping Up

Classification is not a one-off legal exercise; it is a design tool. Once you know which group your system falls into, you know which features to drop, which records to start and which deadlines to plan around. Pick the AI system your organisation relies on most, fill in the one-page record this week, and share it with the people who build and use it. Then do the next system. Read the rule, then the exceptions, and write down why.
