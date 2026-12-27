## Introduction to the DPIA for AI Projects

**A Data Protection Impact Assessment (DPIA) is the document that proves you thought about the people inside your data before you switched the system on.** Under Article 35 of the General Data Protection Regulation (GDPR), you must carry one out before any processing that is likely to result in a high risk to people's rights and freedoms. Most AI projects that touch personal data land in that zone: a customer-chat assistant reading account histories, a CV-screening tool ranking applicants, a model scoring which customers might cancel.

Picture a DPIA handed in for review two days before launch. It is forty pages long and describes the server architecture beautifully. It never once mentions the customers. That is the most common way a DPIA fails: it becomes a security questionnaire, when the law asks a different question. What could go wrong for the people whose data this is, and what have you done about it?

This guide is for product managers, engineers, data protection officers and founders who need to write a DPIA for an AI tool and want a method rather than a blank page. You will learn when a DPIA is mandatory, who does what, and seven practical steps from data map to sign-off. You will also get a scoring method, a filled-in example for a customer-chat assistant, and template headings you can copy straight into your own document.

A short, plain note before we start: this is a practical method, not legal advice. For a high-stakes system, have your DPO or a lawyer review the final document.

## When a DPIA Is Mandatory

Article 35(1) sets the general rule: a DPIA is required where processing, in particular using new technologies, is likely to result in a high risk. Article 35(3) then names three situations where a DPIA is always required:

1. A systematic and extensive evaluation of people based on automated processing, including profiling, that produces decisions with legal or similarly significant effects.
2. Processing special category data (Article 9, such as health or biometric data) or criminal offence data (Article 10) on a large scale.
3. Systematic monitoring of a publicly accessible area on a large scale.

### The Nine Criteria and the Two-Criteria Rule of Thumb

The European data protection authorities wrote guidelines on DPIAs (known as WP248 rev.01, endorsed by the European Data Protection Board in 2018). They list nine criteria that signal high risk:

1. Evaluation or scoring, including profiling and predicting.
2. Automated decision-making with legal or similarly significant effect.
3. Systematic monitoring.
4. Sensitive data or data of a highly personal nature.
5. Data processed on a large scale.
6. Matching or combining datasets.
7. Data concerning vulnerable people (employees, children, patients, people in financial difficulty).
8. Innovative use or new technological or organisational solutions.
9. Processing that prevents people from exercising a right or using a service or contract.

The guidelines give a rule of thumb: if your processing meets **two or more** criteria, you should in most cases carry out a DPIA. Many supervisory authorities treat new AI tools as criterion 8 (innovative technology), so a second criterion is often all it takes. A CV-screening tool, for example, ticks evaluation or scoring, vulnerable people (job applicants are in a weaker position) and often large scale.

### National Lists

Each supervisory authority also publishes a list of processing types that always need a DPIA in its country, under Article 35(4). Check the list of the authority where you are established, and of any country where you target people. If you are unsure whether a DPIA is needed, write a short screening note that records the criteria you checked and your conclusion. That note protects you if anyone asks later.

The full guidelines are on the [Article 29 Working Party archive](https://ec.europa.eu/newsroom/article29/items/611236), and the regulation itself is on [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj).

## Who Does What

A DPIA is a team effort, but responsibility does not spread thin. Get the roles right on day one.

- **The controller** (your organisation, if you decide why and how the data is used) owns the DPIA and is accountable for it. Buying an AI tool from a vendor does not transfer this duty.
- **The Data Protection Officer**, if you have one, must be asked for advice under Article 35(2). Record that advice and whether you followed it.
- **Processors and vendors** must help you under Article 28(3)(f). Ask your AI vendor for its documentation: where data is stored, whether your inputs are used for training, retention periods, sub-processors and security certifications.
- **The project owner** writes most of the document, because they know the system.
- **The people affected**, or their representatives, should be consulted where appropriate under Article 35(9). A short survey of customers or a meeting with staff representatives often reveals risks nobody in the project team saw.

Start the DPIA early, while the design can still change. A DPIA written after the build is finished can only document problems, not prevent them.

## Step One: Describe the Processing

Article 35(7)(a) requires a systematic description of the processing and its purposes. This is your data map. Be concrete: name the data fields, the systems and the people.

Answer these questions in writing:

- What is the system for, in one sentence?
- Whose data does it process (customers, applicants, staff, members of the public)?
- What data goes in, what comes out, and where does it travel?
- Which vendors and sub-processors touch it, and in which countries?
- How long is each piece of data kept?
- What is the lawful basis under Article 6, and, for special category data, the condition under Article 9?

Copy this block into your DPIA and fill it in:

```text
SECTION 1: DESCRIPTION OF THE PROCESSING

1.1 Purpose (one sentence):
1.2 People affected (categories and rough numbers):
1.3 Data collected (list each field):
1.4 Data generated by the AI (scores, summaries, labels):
1.5 Data flow (source -> system -> vendor -> output -> storage):
1.6 Vendors and sub-processors (name, role, country):
1.7 Retention period for each data type:
1.8 Lawful basis (Article 6) and, if relevant, Article 9 condition:
1.9 Who can access inputs, outputs and logs:
```

For AI, give special attention to line 1.4. The outputs of a model, such as a risk score or a summary of a complaint, are new personal data about a person. They need a purpose, a retention period and an access policy just like the inputs.

## Step Two: Necessity and Proportionality

Article 35(7)(b) asks whether the processing is necessary and proportionate to its purpose. This is where you challenge your own design.

Ask:

- Could you reach the same goal with less data, or with no personal data at all?
- Is AI genuinely needed, or would a simpler rule or a form do the job?
- Does every field in your data map earn its place?
- Is the retention period the shortest that still works?
- How will people be told about the processing (Articles 13 and 14)?
- How will they exercise their rights: access, correction, objection, and not being subject to a solely automated decision with significant effects (Article 22)?

Write your answers as short reasoned paragraphs, not ticks. "Necessary for the service" is not reasoning. "We send the last three months of billing history, not the full account history, because older bills do not change the answer to billing questions" is reasoning.

## Step Three: Identify the Risks to People

Article 35(7)(c) requires an assessment of the risks to the rights and freedoms of the people concerned. Notice the wording: risks to people, not risks to your company. A data breach matters here because of what it does to the customer, not because of the fine.

For AI tools, work through this list:

- **Inaccuracy:** the model gives wrong information or a wrong score, and someone acts on it.
- **Bias and discrimination:** the system treats groups differently, for example ranking applicants lower because of gaps in employment linked to caring or illness.
- **Lack of transparency:** people cannot find out that AI was involved or why a decision was made.
- **Re-identification:** "anonymised" data can be linked back to individuals.
- **Model memorisation:** a model trained or fine-tuned on personal data reproduces it in its outputs. The European Data Protection Board's [Opinion 28/2024](https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects_en) explains why a model trained on personal data cannot simply be assumed to be anonymous.
- **Function creep:** data collected for one purpose drifts into another, such as chat logs used for staff performance reviews.
- **International transfers:** data goes to a country outside the European Economic Area without a valid transfer mechanism under Chapter V.
- **Security:** prompt injection, leaked logs, over-broad access for staff or vendors.
- **Loss of control:** people cannot correct, delete or object to how their data is used.

Write each risk as a sentence with a cause and a harm: "The assistant may give a customer incorrect information about their payment plan, leading them to miss a payment and incur charges." That sentence is far more useful than the single word "accuracy".

## Step Four: Score Likelihood and Severity

Now rate each risk on two scales. Keep it simple: three levels each are enough and easier to defend than false precision.

```text
LIKELIHOOD                         SEVERITY
1 = Remote   (unlikely to happen)  1 = Minimal     (inconvenience, easily fixed)
2 = Possible (could happen)        2 = Significant (real distress, cost or lost opportunity)
3 = Probable (expected to happen)  3 = Severe      (lasting harm, discrimination, financial loss)

SCORE = LIKELIHOOD x SEVERITY
1-2 = Low     3-4 = Medium     6-9 = High
```

Score each risk twice: once before mitigation (inherent risk) and once after (residual risk). The gap between the two scores is your evidence that the mitigations work.

Base severity on the worst realistic outcome for the most affected person, not the average user. A wrong answer about opening hours is minimal for everyone. A wrong answer about a payment plan is minimal for most customers and significant for a customer who is already struggling to pay.

## Step Five: Plan Your Mitigations

Article 35(7)(d) requires the measures you will take to address each risk. Every risk scored medium or high needs at least one concrete measure with an owner and a date.

These are the mitigations that work best for AI tools:

- **Data minimisation:** send the model only the fields it needs. Strip identifiers from prompts where you can.
- **Retention limits:** delete chat logs and prompts on a schedule, and confirm your vendor does the same.
- **Human review:** a person checks decisions with significant effects before they take effect. Make the review real: give reviewers time, training and the authority to overrule.
- **Vendor terms:** a data processing agreement that states your inputs and outputs are not used to train the vendor's models, sets retention and lists sub-processors.
- **Transfer safeguards:** check whether the vendor relies on an adequacy decision or on standard contractual clauses, and document a transfer impact assessment where needed.
- **Transparency:** tell people when they are talking to an AI, what it does with their data and how to reach a person.
- **Testing:** test accuracy and bias before launch on realistic cases, including edge cases, and record the results.
- **Logging and monitoring:** keep enough logs to investigate complaints and spot drift, without keeping more personal data than you need.
- **Access control:** limit who can read prompts, outputs and logs.
- **Guardrails:** restrict what the tool can do, for example it can explain a payment plan but cannot change one without a person.

Record mitigations in this shape:

```text
RISK R1: Wrong information about payment plans
Inherent score: L3 x S2 = 6 (High)
Mitigations:
  - Assistant answers only from the approved payment-plan policy (owner: product, by launch)
  - Any change to a plan goes to a human agent (owner: operations, by launch)
  - Weekly sample review of 50 conversations for 3 months (owner: quality lead)
Residual score: L1 x S2 = 2 (Low)
```

## Step Six: Sign-Off, Residual Risk and Prior Consultation

When the mitigations are planned, the DPIA goes to sign-off. The decision-maker should be someone senior enough to accept the residual risk on behalf of the organisation, not the person who built the system.

The sign-off records three things: the DPO's advice, whether that advice was followed (and why not, if not), and the decision to proceed, proceed with conditions, or stop.

### When You Must Consult the Supervisory Authority

Article 36 applies when your DPIA shows the processing would still result in a high risk even after your mitigations. In that case you must consult your supervisory authority before you start the processing. The authority has up to eight weeks to give written advice, which it can extend by six weeks for complex processing.

Prior consultation is rare in practice, because most risks can be brought down to medium or low. If you cannot bring a risk down, take that seriously: it often means the design needs to change, not that the paperwork needs to get longer.

```text
SECTION 6: SIGN-OFF

DPO advice (date and summary):
DPO advice followed? Yes / No / Partly. Reasons:
Residual risks remaining at Medium or High:
Prior consultation with supervisory authority needed (Art. 36)? Yes / No. Reason:
Decision: Proceed / Proceed with conditions / Do not proceed
Conditions:
Approved by (name, role, date):
Next scheduled review date:
```

## Step Seven: Keep the DPIA Up to Date

A DPIA is not a launch document you file and forget. Article 35(11) requires a review at least when the risk changes. AI systems change more often than most.

Set review triggers in the DPIA itself:

- You switch model, model version or vendor.
- You add a new data source or a new purpose.
- You extend the tool to new groups of people or new countries.
- Monitoring shows accuracy dropping or complaints rising.
- A data breach or a serious incident involves the system.
- The law or guidance changes.
- A fixed date passes, such as twelve months after sign-off.

Keep a change log at the top of the document so a reader can see what changed and when.

## How the DPIA Links to the EU AI Act

The EU AI Act adds its own assessment for some deployers of high-risk AI systems: the **fundamental rights impact assessment (FRIA)** in Article 27. It applies to bodies governed by public law, private entities providing public services, and deployers of systems that assess creditworthiness or price life and health insurance. After the 2026 amendments to the Act, the obligations for these stand-alone high-risk systems apply from 2 December 2027. Check the current text on [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) before you rely on a date.

### Avoid Doing the Work Twice

Article 27(4) says that if any of the FRIA's obligations are already met through your GDPR DPIA, the FRIA complements that DPIA. In practice, build one document with two layers:

- Use the DPIA's data map, risk register and mitigations as the shared core.
- Add the FRIA's extra items: how and how often the system will be used, the categories of people affected, the risks to fundamental rights beyond data protection (such as non-discrimination or access to services), human oversight measures, and the complaint and remedy arrangements.

The AI Act also tells deployers of high-risk systems to use the provider's instructions for use when carrying out their DPIA (Article 26(9)). Ask your vendor for those instructions early. They are the best source for Step Three.

A private employer using a CV-screening tool is a useful example. Recruitment tools are high-risk under Annex III of the AI Act, but a private employer is not in the FRIA's list of deployers. It still needs a GDPR DPIA, and it still has deployer duties under Article 26, such as human oversight and informing workers' representatives before use.

## Worked Example: A Customer-Chat Assistant

Here is a condensed, filled-in DPIA for a fictional energy supplier. It plans an AI chat assistant on its website that answers billing questions and explains payment plans. The assistant runs on a third-party large language model through the vendor's API.

### Screening

```text
SCREENING
Criteria met (WP248):
  [x] 5 Large scale: about 400,000 customers can use the chat
  [x] 6 Combining datasets: chat text joined with account and billing records
  [x] 7 Vulnerable people: customers in arrears or financial hardship
  [x] 8 Innovative technology: generative AI answering customers
Conclusion: four criteria met. DPIA required.
```

### Description and Necessity

```text
1.1 Purpose: answer billing and payment-plan questions on the website, 24/7.
1.3 Data in: name, account number, last 3 months of bills, payment plan
    status, chat text typed by the customer.
1.4 Data generated: chat transcript, answer text, "handover to agent" flag.
1.5 Flow: website chat -> supplier backend (EU) -> model API (vendor, EU
    region) -> answer -> transcript stored in CRM.
1.6 Vendors: model provider (processor), CRM provider (processor).
1.7 Retention: transcripts 90 days; vendor keeps no prompts after processing
    except abuse-monitoring logs for 30 days, per contract.
1.8 Lawful basis: Article 6(1)(b), necessary to perform the customer contract.
    No Article 9 condition: the assistant is not built to use health data;
    health details a customer types anyway are masked (see R3).
NECESSITY: only 3 months of bills sent, because older bills do not change
billing answers. No payment card data or date of birth sent. Customers can
choose "talk to a person" at any point.
```

### Risk Register

```text
R1 Wrong payment-plan information        L3 x S2 = 6 High   -> L1 x S2 = 2 Low
R2 Customer in hardship not spotted       L2 x S3 = 6 High   -> L1 x S3 = 3 Medium
R3 Customer shares health or debt details L3 x S2 = 6 High   -> L2 x S1 = 2 Low
R4 Vendor uses chats to train models      L2 x S2 = 4 Medium -> L1 x S2 = 2 Low
R5 Transcript leak through staff access   L2 x S2 = 4 Medium -> L1 x S2 = 2 Low
R6 Customer unaware they are chatting
   with AI                                L2 x S2 = 4 Medium -> L1 x S1 = 1 Low
```

### Mitigations and Decision

```text
R1: answers only from the approved policy library; plan changes go to agents.
R2: keyword and intent rules hand over to the vulnerable-customer team when
    words like "can't pay", "bereavement" or "illness" appear; agents trained.
R3: banner asks customers not to share medical details; such text is masked
    in stored transcripts; transcripts deleted after 90 days.
R4: contract clause: no training on inputs or outputs; EU data region.
R5: role-based access to transcripts; access logged and reviewed monthly.
R6: "You are chatting with an AI assistant" shown before the first message.
DPO advice: proceed once R2 handover is tested. Followed.
Residual: R2 remains Medium; accepted by Head of Customer Operations.
Art. 36 consultation: not needed, no residual High risk.
Review: on model or vendor change, or 12 months after launch.
```

Notice R2. It stayed medium, and the DPIA says so honestly. A DPIA where every risk ends at "low" invites suspicion, not confidence.

## Template Headings to Copy

Use these headings for your own DPIA. They follow Article 35(7) and add the practical sections reviewers look for.

```text
0. Document control (version, owner, change log, review date)
1. Screening: criteria checked and conclusion
2. Description of the processing (data map, purposes, lawful basis)
3. Consultation (DPO, vendors, affected people or representatives)
4. Necessity and proportionality
5. Risks to people (cause and harm for each)
6. Risk scoring (inherent and residual)
7. Mitigations (measure, owner, deadline)
8. AI Act layer, if relevant (FRIA items, provider instructions)
9. Sign-off and Article 36 decision
10. Review triggers and monitoring plan
```

## Common Mistakes

These are the mistakes that turn up most often in DPIAs for AI projects:

- **Writing it after launch.** A DPIA must come before the processing starts.
- **Assessing risks to the company instead of risks to people.** Fines and reputation belong in a different register.
- **Copying the vendor's security whitepaper.** Security is one risk among many, and the vendor cannot assess your use of its tool.
- **Vague risks.** "Bias" is a topic. "Applicants with career gaps ranked lower" is a risk you can test.
- **Every residual risk scored low.** Honest medium scores with a clear acceptance decision are more credible.
- **Human review that is only on paper.** If reviewers approve 300 decisions an hour, it is not meaningful oversight.
- **Forgetting AI outputs are personal data.** Scores, summaries and labels need retention and access rules too.
- **No review triggers.** The model changes, the DPIA stays frozen, and it quietly stops describing the real system.

## DPIA Checklist

- [ ] Screened the project against Article 35(3), the nine criteria and your national list
- [ ] Recorded the screening decision, even if no DPIA is needed
- [ ] Named the controller, DPO, project owner and vendors
- [ ] Mapped every data field in and out, including AI outputs
- [ ] Recorded the lawful basis and any Article 9 condition
- [ ] Challenged each field and retention period for necessity
- [ ] Written each risk as a cause and a harm to people
- [ ] Scored inherent and residual risk for each
- [ ] Given every medium or high risk a mitigation, owner and date
- [ ] Confirmed vendor terms on training, retention, sub-processors and transfers
- [ ] Sought the DPO's advice and recorded the response
- [ ] Decided on Article 36 prior consultation
- [ ] Added the AI Act layer if the system is high-risk
- [ ] Set review triggers and a review date

## Key Takeaways

- A DPIA is required before AI processing that is likely to be high risk, and two of the nine criteria usually mean you need one.
- The controller owns the DPIA. Buying the AI from a vendor does not move that duty.
- Describe the processing concretely, including the new personal data the AI generates.
- Write risks as a cause and a harm to people, then score likelihood and severity before and after mitigation.
- Consult the supervisory authority only when high risk remains after mitigation, and treat that as a signal to redesign.
- Build the EU AI Act's fundamental rights impact assessment on top of the DPIA instead of starting again.
- Review the DPIA whenever the model, vendor, data or purpose changes.

## Wrapping Up

A good DPIA is shorter than you fear and more specific than you expect. It answers one question in a way a regulator, a customer and your own engineers can all follow: what could go wrong for the people in this data, and what have you done about it?

Pick the AI project closest to launch in your organisation, open a blank document with the template headings above, and fill in the screening section today. Then book thirty minutes with your DPO for this week. The earlier the DPIA starts, the more it can still change.
