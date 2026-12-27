## Introduction to the AI Reply Kit

It is 8:15 on a Monday morning at a small bakery in Guadalajara. Let's call it Panadería La Espiga. The ovens are hot, the first customers are at the counter, and the inbox already has 23 new emails. "Where is my cake order?" "Can I get my money back for the conchas that arrived squashed?" "How much is a tres leches for 30 people?" "Can we move the birthday order from Saturday to Sunday?" The owner answers them one by one, from scratch, between batches of bread. By lunchtime she has typed "Thank you for your message" forty times.

Here is the thing: most of those emails are the same five or six questions wearing different clothes. An AI assistant can't answer for you, but it can write a solid first draft in seconds, in your voice, using your real prices and policies, so you only read, fix and send.

This guide gives you a complete **reply kit**: a way to sort your inbox, a one-page sheet of facts the AI must use, one reusable prompt, templates for the six most common email types, tone dials, a special prompt for complaints, privacy rules, a 60-second check before sending and a simple tracker to prove the time you save. One rule runs through all of it:

> **The AI drafts. A person checks and presses send. Every time.**

## Who This Guide Is for and Prerequisites

This is for shop owners, bookkeepers and accountants, freelancers, receptionists and anyone who answers customer email for a small business. I will use two running examples: the bakery, and a small bookkeeping office in Zapopan with three staff, which we will call Cuentas Claras.

You need:

- An AI chat assistant (any of the popular ones works). Use a business or team plan if your company has one, and check its data settings before you paste anything (more on that in the privacy section).
- Your email program, open in another window.
- One hour to build the kit, then about ten minutes a week to keep it fresh.

You do not need any technical skills. If you can copy and paste, you can do this. ¡Vámonos!

## The Reply Kit at a Glance

| Part | What it is | Time to build |
|---|---|---|
| 1. Six trays | Sort every email into one of six types | 10 min |
| 2. House facts sheet | One page of policies, hours, prices and tone | 20 min |
| 3. Reply prompt | One prompt with placeholders you reuse | 5 min |
| 4. Templates | A starting reply for each type | 15 min |
| 5. Tone dials | Short add-ons: warmer, firmer, shorter | 2 min |
| 6. 60-second check | Facts, promises, names, links | every email |
| 7. Weekly routine | Update the kit from real emails | 10 min a week |

## Step 1: Sort Your Inbox into Six Trays

Before you write a single prompt, look at your last 50 customer emails. You will find that almost all of them fall into a few types. For most small businesses, these six cover it:

1. **Where is my order?** Delivery status, tracking, "it hasn't arrived".
2. **Refund or return.** Damaged goods, wrong item, change of mind, cancelled service.
3. **Price question.** "How much is…?", quotes, discounts, payment methods.
4. **Complaint.** Something went wrong and the customer is unhappy.
5. **Booking change.** Move, cancel or add to an appointment or an order date.
6. **Everything else.** Partnership offers, job requests, odd questions.

At Cuentas Claras the trays look a little different ("missing document", "deadline question", "invoice query"), and that's fine. Use your own words, but keep it to six or seven trays. More than that and you stop using them.

### Make the Trays Real

Create a label or folder for each tray and sort a week of mail into them. You'll quickly see which trays are biggest (start your templates there). If you want the AI to help sort, paste only subject lines and first sentences, with names removed:

```text
Sort each email below into one of these types: ORDER, REFUND, PRICE,
COMPLAINT, BOOKING, OTHER. If an email fits two types, pick the one
the customer most needs answered and add the second in brackets.
Reply as a table: number | type | one-line reason.

1. "Hi, my order from Tuesday still hasn't arrived..."
2. "How much would a cake for 30 people cost?"
3. ...
```

## Step 2: Write Your House Facts Sheet

This is the most important page in the whole kit. AI assistants are very good at sounding confident, and if they don't know your refund window, they may invent one that sounds reasonable. The fix is simple: give the AI your facts every time and tell it to use nothing else.

Keep it to one page. Here is the bakery's version:

```text
HOUSE FACTS: Panadería La Espiga (updated 1 December 2026)

Hours: Mon-Sat 7:00-20:00, Sun 8:00-14:00. Closed 25 Dec and 1 Jan.
Orders: custom cakes need 48 hours' notice. Orders over 20 people
need a 50% deposit.
Delivery: same day within 5 km if ordered before 12:00. Delivery fee
is shown at checkout. We send a WhatsApp message when the driver leaves.
Refunds: damaged or wrong items -> full refund or replacement if the
customer tells us within 24 hours, with a photo. No refunds on custom
cakes once baking has started (24 hours before pickup).
Booking changes: free up to 24 hours before pickup. Less than 24
hours: we try, but can't promise.
Prices: see the price list pasted below. Never quote a price that is
not on the list; say "I'll confirm the exact price today" instead.
Tone: warm, friendly, short. Use the customer's first name. Sign off
"Un abrazo, Lupita - La Espiga". No exclamation marks in complaints.
Never promise: free items, discounts, delivery times we don't control.

[PRICE LIST]
```

Date it, paste the real price list, and write the "never promise" line: it's the one that saves you from awkward follow-ups.

Cuentas Claras keeps the same structure with different content: office hours, which documents they need for each kind of tax filing, their fee for a late rush job, their response time promise ("within one working day") and a firm line: "Never give tax advice by email; offer a call."

## Step 3: Build Your Reusable Reply Prompt

Now the engine. This one prompt, with placeholders in square brackets, handles most of your email. You fill in the brackets, paste, and get a draft.

```text
You are helping me reply to a customer email for [BUSINESS NAME].

Use ONLY the house facts below. If the answer is not in the house
facts, do not guess: write [CHECK: what I need to confirm] in the
draft so I can fill it in.

Email type: [ORDER / REFUND / PRICE / COMPLAINT / BOOKING / OTHER]
What I want to happen: [e.g. offer a replacement, confirm new date]
Extra details from me: [e.g. order #, what our system shows]

Write a reply that:
- answers the customer's actual question in the first two sentences
- is under [120] words
- uses the customer's first name and our sign-off
- ends with one clear next step for the customer
- makes no promise that is not in the house facts

HOUSE FACTS:
[PASTE HOUSE FACTS]

CUSTOMER EMAIL (personal details removed):
[PASTE EMAIL]
```

Two lines do most of the work here. "What I want to happen" stops the AI from deciding your business policy for you: you decide, it writes. And the `[CHECK: ...]` instruction turns a possible made-up answer into a visible gap you can't miss when you read the draft.

## Step 4: Templates for Each Tray, with Before and After

Templates give the AI a model answer to follow, so your replies sound the same whether you wrote them on a quiet Tuesday or a crazy Saturday. Write one short template for each tray. Here are the bakery's, with a real-life before and after for two of them.

### Where Is My Order?

```text
Hi [Name],
Thanks for checking in. Your order [#] [status from our system].
[What happens next and when, from house facts.]
If it hasn't arrived by [time], reply here and we'll sort it out
straight away.
Un abrazo, Lupita - La Espiga
```

**Before** (written from scratch at 8:15 a.m.):

> Hello, thank you for your message. We have received your enquiry and we are looking into it. Orders usually arrive soon. Please let us know if you have any other questions. Regards.

**After** (AI draft from the template, checked by Lupita):

> Hi Daniela,
> Thanks for checking in. Your order #4471 left the bakery at 11:40 and the driver is about 20 minutes away. You should already have our WhatsApp message from when he set off.
> If it hasn't arrived by 12:30, reply here and we'll sort it out straight away.
> Un abrazo, Lupita - La Espiga

See the difference? The first one says nothing. The second answers the question in one line, gives a time and a next step, and every detail in it matches the house facts (the WhatsApp message goes out when the driver leaves, not when he arrives).

### Refund or Return

```text
Hi [Name],
I'm sorry your [item] arrived [problem]. [Apology in one sentence.]
[Option from house facts: refund or replacement, and how.]
[What we need from them, e.g. a photo, if we don't have it yet.]
Un abrazo, Lupita - La Espiga
```

### Price Question

```text
Hi [Name],
Great question! A [item] for [number] people is [price from list].
[What's included and how much notice we need.]
To book, just reply with your date and pickup time.
Un abrazo, Lupita - La Espiga
```

**Before:** "Prices vary depending on size and design, please call us." (The customer emails a different bakery.)

**After:** "Hi Marco, a tres leches for 30 people is [price from list]. We need 48 hours' notice and a 50% deposit for orders this size. To book, just reply with your date and pickup time."

### Booking Change

```text
Hi [Name],
No problem. [Confirm the change OR explain the 24-hour rule kindly.]
Your new [pickup/appointment] is [day, date, time]. [Anything they
need to know.]
Un abrazo, Lupita - La Espiga
```

The "other" tray gets no template: use the reply prompt or write it yourself. Complaints get their own section below.

## Step 5: Use Tone Dials

Sometimes the draft is right but the feeling is wrong. Instead of rewriting, keep three short "dials" and paste one under the draft:

```text
WARMER: Rewrite this reply to sound warmer and more personal. Keep
every fact, number and promise exactly the same.

FIRMER: Rewrite this reply to be polite but firm. Do not apologise
more than once. Do not offer anything beyond the house facts.

SHORTER: Cut this reply to three sentences or fewer. Keep the answer,
the next step and the sign-off.
```

The "keep every fact exactly the same" line matters. Without it, a "warmer" rewrite can quietly turn "we'll replace it" into "we'll replace it and add a free dessert". Lovely for the customer, not so lovely for your margins.

Use FIRMER when a customer asks for something your policy doesn't allow, and SHORTER on almost everything: customers read on their phones.

## Step 6: Handle Complaints with Care

A complaint is a chance to keep a customer for years, or to lose them in one email. The structure that works is simple: **acknowledge, fix, follow up.**

1. **Acknowledge** what went wrong, in their words, without excuses.
2. **Fix** it with a clear, specific offer from your house facts.
3. **Follow up** by saying what you will do next and when.

Here is the complaint prompt:

```text
Draft a reply to this complaint for [BUSINESS NAME], using ONLY the
house facts below.

Structure:
1. Acknowledge: name the specific problem the customer describes.
   One sincere apology. No excuses, no blaming the driver or the
   system.
2. Fix: offer [MY CHOSEN FIX]. Say exactly what happens and when.
3. Follow up: say when and how we will check back.

Rules: no exclamation marks, under 150 words, no promises beyond
the house facts and my chosen fix. If the customer mentions anything
legal, medical or personal, write [STOP: owner to reply personally]
instead of a draft.

HOUSE FACTS: [PASTE]
COMPLAINT (personal details removed): [PASTE]
```

Notice "[MY CHOSEN FIX]". You decide the fix before the AI writes a word. Maybe it's a replacement, maybe a refund, maybe a call. The AI's job is to say it well.

### When NOT to Use AI

Some emails should never go through the kit. Reply to these yourself, personally, or pass them to the right person:

- **Legal threats** or anything mentioning lawyers, courts or consumer protection complaints. Answer carefully, or get advice first.
- **Sensitive personal matters**: illness, a death in the family, money trouble, anything about a child. A template, however warm, can feel cold here.
- **Health and safety**: allergies, food poisoning, injuries. Take it seriously, gather the facts, and follow your own procedure.
- **Angry regular customers.** Someone who has bought from you for five years deserves to hear from you, not from a draft.

At Cuentas Claras the list also includes: anything about a tax audit, disputes with the tax authority and any question that is really asking for professional advice. Those always become a phone call.

## Step 7: Keep Private Data Out

Here's a simple rule: **don't paste anything into an AI chat that you wouldn't put in a normal email to a stranger.** Before you paste a customer email, remove:

- Card numbers, bank details, CLABE numbers and anything payment-related
- Passwords, login codes or security answers
- Full addresses and phone numbers (keep the first name; that's enough)
- Tax IDs, ID card numbers, dates of birth
- Health information and anything about children

Replace them with labels like `[CARD]`, `[ADDRESS]` or `[PHONE]`. The AI doesn't need them to write a good reply, and you put the real details back yourself if the reply needs them.

Also check your assistant's settings once:

- Find out whether your plan uses your chats to train models, and turn that off if you can. Business and team plans often have stricter defaults, but check rather than assume.
- Know who else can see your chats or projects in a shared account.
- If your business handles sensitive data (health, finance, children), read your provider's business terms or ask your accountant or adviser before using AI with customer email at all.

## Step 8: Save Your Kit So It's One Click Away

A kit you have to hunt for is a kit you stop using. Put the pieces where your hands already are.

**In your AI assistant.** Most assistants let you save standing instructions or create a project (sometimes called a workspace or a custom assistant). Put your house facts sheet and the reply prompt there once, so every new chat starts with them. Then you only paste the email and fill in the type and the fix.

**In your email program.** Save the templates for your final replies too. In Gmail on a computer, turn on Templates under Settings, See all settings, Advanced, then insert one from the compose window's More options menu. Outlook and most help-desk tools have a similar templates feature.

**In one shared document.** Keep a master copy of the whole kit (trays, house facts, prompt, templates, dials, checklist) in a single document with a date at the top. When something changes, you change it there first.

## Step 9: The 60-Second Check Before You Press Send

This is the step nobody wants to skip once they've seen what it catches. Read every draft against four questions:

| Check | Ask yourself | Common slip |
|---|---|---|
| **Facts** | Do prices, dates, hours and policies match the house facts? | An old price, a wrong opening time |
| **Promises** | Did the draft promise anything we don't offer? | "We'll deliver by noon", a free extra |
| **Names** | Right customer name, right order number, right product? | A name from a different email |
| **Links** | Do links and attachments go where they should? | A made-up web address, a missing file |

And two quick extras:

- Search the draft for `[CHECK` and `[STOP`. If either is still there, the email is not ready.
- Read the first two sentences only. Do they answer the customer's question? If not, move the answer up.

Sixty seconds, every email.

### A Worked Example from the Bookkeeping Office

A client writes to Cuentas Claras: "Hi, what do you still need from me for my annual return? And is the deadline still the end of April?"

The AI draft lists three missing documents and states a deadline. In the 60-second check, the bookkeeper spots two problems: the client sent one of those documents last week, and the deadline came from the AI's memory, not the house facts. She fixes the list, writes the deadline from the official source herself, and adds a "Key dates this year" line to the house facts. Two minutes, and the client gets a correct answer.

## Step 10: The Weekly Ten-Minute Routine

Your kit gets better every week if you feed it real emails. Every Friday, put ten minutes in the calendar:

1. **Look at the trays.** Which type was biggest this week? Is there a new type appearing?
2. **Find the drafts you edited most.** If you keep fixing the same thing, fix the template or the house facts instead.
3. **Update the house facts.** New prices, holiday hours, a changed policy. Change the date at the top.
4. **Add one great reply.** If you wrote a reply you're proud of, turn it into a template or add it as an example.
5. **Remove what's stale.** Old promotions and seasonal products are where wrong answers come from.

You can even ask the AI to help with step 2:

```text
Below are 5 AI drafts and the final replies I actually sent (personal
details removed). Compare each pair. List the changes I made most
often, then suggest specific edits to my template or house facts so
future drafts need fewer changes. Do not invent new policies.

DRAFT 1: ...
SENT 1: ...
```

## Step 11: Track the Time You Save

The title promises half the time. Don't take my word for it: measure it. Keep a tiny tracker for two weeks, in a spreadsheet or on paper.

| Week | Emails answered | Minutes spent | Minutes per email | Drafts sent with no edits | Mistakes caught in check |
|---|---|---|---|---|---|
| Before the kit | | | | n/a | n/a |
| Week 1 | | | | | |
| Week 2 | | | | | |

How to fill it in:

- **Before the kit:** for three days, note the time you start and stop answering email and count the emails.
- **With the kit:** do the same, and also count drafts you sent almost unchanged and mistakes your 60-second check caught.
- **Minutes per email** = minutes spent ÷ emails answered.

Two numbers tell you whether the kit works: minutes per email (should drop) and mistakes caught (should fall as your house facts improve). If minutes per email doesn't drop after two weeks, look for a missing fact you keep checking by hand.

## Common Mistakes and How to Avoid Them

### Letting the AI Decide Your Policy

If you paste a refund request and just say "reply to this", the AI chooses the outcome for you. Always fill in "What I want to happen". You are the owner; the AI is the writer.

### Skipping the House Facts

Without your facts, the AI fills gaps with things that sound right. Delivery times, refund windows and prices are where that hurts most. Paste the sheet every time, or save it in a project.

### Sending Without Reading

The kit saves time on writing, not on reading. The moment you start sending unread drafts, you will eventually send a wrong price or a wrong name. The 60-second check stays, forever.

### Over-Apologising and Long Replies

One sincere apology is enough, and the answer belongs in the first two sentences. Use the FIRMER and SHORTER dials.

### Never Updating the Kit

The house facts sheet from January will be wrong by March. Ten minutes on Friday keeps it honest.

## Action Checklist: Your First Week

- [ ] Sorted the last 50 customer emails into six trays
- [ ] Created a label or folder for each tray
- [ ] Wrote a one-page house facts sheet, with a date, a price list and a "never promise" line
- [ ] Saved the reply prompt with placeholders
- [ ] Wrote a template for the order, refund, price and booking trays
- [ ] Saved the three tone dials as snippets
- [ ] Saved the complaint prompt and wrote your own "when NOT to use AI" list
- [ ] Checked your assistant's data settings and removed private details before pasting
- [ ] Put the house facts and prompt in a project or saved instructions
- [ ] Used the 60-second check on every single draft
- [ ] Filled in the time-saved tracker for "before" and Week 1
- [ ] Booked a ten-minute Friday slot to update the kit

## Key Takeaways

- Most customer email falls into six types. Sort first, then build templates for the biggest trays.
- A one-page house facts sheet is what keeps AI drafts correct. Tell the AI to use nothing else and to mark gaps with `[CHECK: ...]`.
- One reusable prompt with placeholders handles most replies. You decide the outcome; the AI writes it.
- Tone dials (warmer, firmer, shorter) fix the feeling without changing the facts.
- Complaints follow acknowledge, fix, follow up, and some emails should never go to an AI at all.
- Remove card numbers and private details before pasting anything.
- A person reads every draft with the 60-second check (facts, promises, names, links) and presses send.
- Update the kit weekly from real emails and measure minutes per email to prove it works.

## Wrapping Up

Back at La Espiga, it's a Monday morning again and there are 23 new emails. This time Lupita sorts them into trays in five minutes, opens her project, and starts with the biggest tray. Order questions go out with tracking times and her usual sign-off. Price questions get real prices from the list. The one complaint gets her full attention, with a draft built on acknowledge, fix, follow up. A message about a customer's allergic reaction skips the kit entirely; she picks up the phone. By the time the second batch of bolillos comes out of the oven, the inbox is done, and every reply was read by a person before it left.

That's the goal: not a robot answering your customers, but you, answering faster and better, with more time for the work you love. Build your house facts sheet today, try the reply prompt on your next five emails, and start your tracker. ¡Échale ganas! Give it your all.
