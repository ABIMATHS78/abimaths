## Introduction to Video Repurposing with AI

Here's a caption an AI wrote for a batik shop: "Discover the timeless beauty of handcrafted batik! ✨ Elevate your wardrobe today!" Here's the one the owner wrote after: "Three days, one canting, and a lot of wax on my fingers. This is how one sarong is made." Spot the difference? The second one is her voice, and it sells.

**Video repurposing** means turning one video you already made into many smaller pieces: short clips, a carousel, a blog post, an email and more. AI can transcribe, find the best moments and draft every format in minutes. It cannot sound like you, know which facts are right or decide what is honest to post. That part stays with you.

This cheat sheet gives you the whole workflow on one page. You get a table that maps each of the ten posts to its prompt and the human edit it needs, a brand-voice snippet to paste into every prompt, copy-ready prompts for each format, a before/after caption, a one-week posting plan, honest AI labelling rules and a quality checklist. Your challenge: by the end of this week, turn one video you already have into ten posts. Jom, let's make one video work ten times harder.

## Who This Cheat Sheet Is For and What You Need

This guide is for small brands, sellers, solo creators and the one person in a small team who "does the socials".

You need:

- **One talking video, 5 to 15 minutes long.** You explaining something you know well: how a product is made, answers to common questions, a story about your business. It can be filmed on a phone.
- **A transcription tool.** Many video editors and most AI assistants can turn speech into text. Use whichever you already have.
- **Any capable AI chat assistant.** Every prompt here is plain text.
- **A simple video editor** for clips and captions, plus a design tool for carousels and quote cards.
- **About three hours** the first time; closer to ninety minutes once your prompts are saved.

No coding. The running example is **Rumah Batik Melur**, a made-up two-person batik shop in Kuala Lumpur. The owner, Kak Ani, recorded a 10-minute video called "How we make one hand-drawn batik sarong", talking through the five stages while she works.

## The Ten Posts at a Glance

The transcript is "post zero": you never publish it as it is, but every other post is built from it.

| # | Output | Where it goes | Built from | Main prompt | Human edit needed |
|---|---|---|---|---|---|
| 0 | Clean transcript | Your files, blog | The whole video | Transcript clean-up | Fix names, batik terms, numbers |
| 1 | Short clip 1 | Reels, TikTok, Shorts | Best story moment | Clip finder + hook | Pick the cut, check captions |
| 2 | Short clip 2 | Reels, TikTok, Shorts | A how-to moment | Clip finder + hook | Pick the cut, check captions |
| 3 | Short clip 3 | Reels, TikTok, Shorts | A surprising fact | Clip finder + hook | Pick the cut, check captions |
| 4 | Carousel | Instagram, LinkedIn | The five stages | Carousel outline | Real photos, slide text, alt text |
| 5 | Blog post | Your website | The whole transcript | Blog draft | Facts, headings, your opinions |
| 6 | Email | Your mailing list | One story + one offer | Email draft | Offer, links, sign-off |
| 7 | Quote card A | Feed, Stories | One strong line | Quote picker | Exact words, design, alt text |
| 8 | Quote card B | Feed, Stories | A second strong line | Quote picker | Exact words, design, alt text |
| 9 | Community question | Feed, groups, Threads | A topic people argue about | Question writer | Make it a real question |
| 10 | Stories poll | Instagram or Facebook Stories | A simple either/or | Poll writer | Check it fits the sticker |

Read the last column twice: it is the difference between "AI content" and content customers trust.

## Step 1: Get a Clean Transcript

Every post copies the transcript, so mistakes here multiply ten times.

1. **Export the transcript with timestamps.** Most tools can export plain text with times, or a caption file such as SRT. Keep the timestamps; you need them to find clips.
2. **Run the clean-up prompt below.** It removes "umm" and false starts without changing meaning.
3. **Fix the words AI always gets wrong.** Names, places, product names and words in your own language. For Kak Ani, that meant "canting" (the small wax pen), "batik tulis" (hand-drawn batik), her shop name and the name of her supplier.
4. **Save two versions:** the raw transcript and the clean one. Quote cards must use the raw words.

### The Transcript Clean-Up Prompt

```
Here is a transcript of a video I recorded, with timestamps.
Clean it up for reading:
- Remove filler words (um, uh, you know) and false starts.
- Fix punctuation and split it into short paragraphs.
- Keep every timestamp at the start of each paragraph.
- Do NOT change the meaning, add facts or rewrite my sentences.
- Keep these words exactly as written: [canting, batik tulis, Rumah Batik Melur].
- At the end, list any words you were unsure about, with their timestamps.

Transcript:
[paste]
```

The list of unsure words is your checklist for step 3.

## Step 2: Write the Brand-Voice Snippet Once

Paste this short block at the top of every prompt. Without it, every output sounds like the same polite robot; with it, drafts start close to your voice.

### The Brand-Voice Snippet Template

```
BRAND VOICE
Brand: [name], [what you sell], [where]
Audience: [who buys, in one line]
We sound: [3 to 5 words]
We never sound: [3 to 5 words]
Words we use: [your real words and phrases]
Words we avoid: [clichés and claims you never make]
Language: [e.g. British English, with Malay words kept as they are]
Emoji: [none / one per post / only these: ...]
Facts: use only facts from the transcript. If something is missing, write [CHECK] instead of guessing.
```

### A Filled-In Example

```
BRAND VOICE
Brand: Rumah Batik Melur, hand-drawn batik sarongs and scarves, Kuala Lumpur
Audience: Malaysians aged 25-45 who want one good piece, not ten cheap ones
We sound: warm, proud, plain-spoken, a little funny
We never sound: luxury-brand, pushy, mystical
Words we use: hand-drawn, canting, wax, our workshop, slowly
Words we avoid: elevate, timeless, discover, unleash, must-have
Language: British English, keep Malay words (batik tulis, kain, Jom)
Emoji: at most one per post
Facts: use only facts from the transcript. If something is missing, write [CHECK] instead of guessing.
```

The last line matters most: it stops the model inventing prices or materials, and gives you a word to search for before publishing.

## Step 3: Find the Moments

Before you write anything, ask the AI to map the video. This one prompt feeds the clips, the quote cards and the community question.

### The Moment-Finder Prompt

```
[paste BRAND VOICE]

Below is the clean transcript of a 10-minute video, with timestamps.
Find:
1. Five moments that work as short clips (20-60 seconds each).
   For each: start and end timestamp, why it works (story, how-to,
   surprise, emotion) and the first sentence spoken.
2. Six lines that work as quote cards. Copy them word for word
   from the transcript. Do not edit them.
3. Three topics where viewers might have opinions or questions.

Return it as three numbered lists.

Transcript:
[paste]
```

Then watch the suggested moments yourself. AI reads words, not faces. Kak Ani's best moment was lifting the boiled cloth with the wax gone; the AI ranked it fourth.

## The Prompts, Output by Output

Paste the brand-voice snippet at the top of each prompt. Ask for three options when you can, then choose and edit one.

### Short Clips 1 to 3: Hooks and Captions

The first second decides whether anyone watches. Start on a strong line, not "So, today I want to show you...".

```
[paste BRAND VOICE]

This is the transcript of a short vertical clip (about 40 seconds)
from our video: [paste the clip's lines]

Write:
- 3 on-screen hooks (max 8 words each) for the first 2 seconds.
  Each from a different angle: curiosity, a number, a confession.
- 1 caption (2 to 4 short lines) that adds context, not a repeat
  of the video, and ends with a simple question.
- 3 to 5 relevant hashtags, no generic ones like #love or #instagood.
```

Human edit: choose the hook, cut the clip to start on that idea, and turn on captions. Read every auto-caption line: names and local words break first. Captions also help people watching with the sound off and viewers who are deaf or hard of hearing.

### Post 4: The Carousel

A carousel works best as a numbered story. The five stages of making a sarong are perfect.

```
[paste BRAND VOICE]

Turn this transcript into a carousel outline of 7 slides:
Slide 1: a cover line (max 8 words) that makes people swipe.
Slides 2-6: one stage each, a short heading (max 5 words) and
one sentence (max 20 words).
Slide 7: a closing line and one call to action.
For each slide, suggest which real photo or video frame to use.
Also write alt text for each slide (one sentence, describing the image).

Transcript:
[paste]
```

Human edit: use your own photos or video frames, not generated images of "batik". Customers buy your real workshop. Check the alt text describes your actual pictures.

### Post 5: The Blog Post

The long version, for search engines and customers who want detail.

```
[paste BRAND VOICE]

Write a blog post of about 800 words from this transcript.
- Title: plain and specific, the way a customer would search.
- An opening paragraph that says what the reader will learn.
- H2 headings for each stage.
- Keep my examples and stories; do not add new facts.
- Mark anything you are not sure about with [CHECK].
- End with a short paragraph linking to the video and the shop.

Transcript:
[paste]
```

Human edit: add one or two opinions only you could write ("I still ruin about one cloth in ten"), check every fact and embed the video. Readers reward real experience, not reworded text.

### Post 6: The Email

Keep it personal: one story, one link.

```
[paste BRAND VOICE]

Write a short email (150-200 words) to our mailing list.
- Subject line: 3 options, under 45 characters each.
- Preview text: one line.
- Body: tell the story from [timestamp] in first person,
  then invite readers to watch the full video.
- One call to action only: [watch the video / visit the shop].
- Sign off as "Ani, Rumah Batik Melur".
```

Human edit: check the offer and links, send a test to yourself, and read it on your phone.

### Posts 7 and 8: Quote Cards

The easiest win, and the easiest place to slip up. Use only lines from the raw transcript, word for word.

```
From the six quote-card lines you found, rank the top three for a
square image card. Criteria: under 20 words, makes sense alone,
sounds like a person, not a slogan. Do not change any words.
For each, write alt text: "Quote card: [the quote]. [Name], [brand]."
```

Human edit: compare each quote with the raw transcript. If the AI tidied the grammar, put your real words back. A quotation mark promises someone said exactly that.

### Post 9: The Community Question

This post is for comments. Ask something people can answer from their own life.

```
[paste BRAND VOICE]

Write 5 community questions based on these topics from our video:
[paste the three topics]
Each question must be answerable in one comment, from personal
experience, without buying anything. No "Agree?" questions.
```

Kak Ani's winner: "What's the oldest piece of batik in your family, and who wore it first?" Reply to every comment in the first hours.

### Post 10: The Stories Poll

```
Write 5 either/or poll questions for Instagram Stories from this
video. Question under 10 words, each option under 3 words.
```

Example: "Which would you wear first?" Options: "Bold florals" / "Soft geometric". Human edit: preview it in the app to make sure the text fits the sticker.

## Sizes and Limits: Check, Don't Guess

Platforms change limits often, and AI models are bad at counting characters and at knowing this month's rules. So:

- **Shape first.** Vertical 9:16 for Reels, TikTok and Shorts; portrait 4:5 or square 1:1 for feed posts and carousels. Keep text away from the edges, where buttons and captions cover it.
- **Check lengths in the app.** At the time of writing, YouTube Shorts can be up to three minutes and Instagram carousels can hold up to 20 photos or videos, but scheduling tools sometimes allow fewer. Open the upload screen or the platform's help page before you plan.
- **Count yourself.** If a caption, subject line or bio has a limit, paste the text into a character counter or a spreadsheet `=LEN()` cell. Do not trust the model's own count.

## Before and After: One Caption

Here is the caption the AI drafted for short clip 1, with the brand-voice snippet but no human edit:

> "Ever wondered how batik is made? 🌸 Watch our artisan bring this stunning sarong to life using traditional techniques passed down for generations! Shop now and own a piece of heritage. #batik #handmade #malaysia #fashion #heritage"

What's wrong:

- "Passed down for generations" is not in the transcript. Kak Ani learned at a workshop in 2015.
- "Artisan" is distant. She is right there, talking.
- "Shop now" on a story clip feels pushy.
- The caption repeats the video instead of adding something.

After Kak Ani's edit (four minutes):

> "This line took me 40 minutes. One slip of the canting and the whole sarong changes. Wax goes on now, colour comes later. Which pattern should I draw next? #BatikTulis #BatikMalaysia #HandDrawn"

Same AI start. The edit made it true, specific and hers.

## A One-Week Posting Plan

Ten posts, seven days, never more than two a day. Adjust the days to when your audience is online; your platform's insights page shows this.

| Day | Post | Why here |
|---|---|---|
| Monday | Short clip 1 (story) + quote card A | Start the week with your strongest moment |
| Tuesday | Carousel (the five stages) | Saves and shares build on Monday's attention |
| Wednesday | Blog post + email | The email sends readers to the blog and the full video |
| Thursday | Short clip 2 (how-to) | A second chance to reach new viewers |
| Friday | Quote card B + community question | Lighter content, more conversation |
| Saturday | Short clip 3 (surprising fact) | Weekend scrolling suits short video |
| Sunday | Stories poll | Low effort, keeps you visible, tells you what to film next |

Batch it: one session to transcribe and find moments, one to draft, one to edit and design, then schedule. Sikit-sikit, lama-lama jadi bukit: one video a week becomes over five hundred posts a year.

## Honest AI Labelling Rules

Drafting captions from your own real video with AI is everyday editing. Making people believe something happened that didn't is different, and platforms treat it differently.

### When the Platform Asks You to Label

The big platforms focus on **realistic** content that could fool people. At the time of writing:

- **YouTube** asks creators to disclose content that is altered or synthetic and seems real, such as making it look as if someone gave advice they didn't give, adding realistic AI footage of a real place, or AI-generated music that is the main focus of the video. Using AI to draft scripts, titles or captions, brainstorming, cloning your own voice for a voiceover or dub, beauty filters, colour fixes and clearly unrealistic content do not need the disclosure. You set it in YouTube Studio when you upload, under the AI use setting.
- **TikTok** requires a label on AI-generated content that shows realistic images, audio or video, and lets you add the "AI-generated" label when you post. It may also label content automatically.
- **Instagram, Facebook and Threads** (Meta) ask you to label photorealistic video or realistic-sounding audio that was digitally created or altered, using the AI label option when you post, and may add an "AI info" label themselves.
- **In the EU**, the AI Act's transparency rules have applied since August 2026: deepfakes must be disclosed, and so must AI-generated text published to inform the public on matters of public interest, unless a person has reviewed it and takes editorial responsibility.

Rules and menu names change, so check each platform's help page about AI disclosure once a quarter. Paid ads often have their own, stricter rules: check the ad platform's policies before you boost a post.

### What That Means for These Ten Posts

| You used AI to... | Platform label? | What to do |
|---|---|---|
| Transcribe, clean up text, draft captions, emails, blog text | Usually no | Edit it and own it. An optional line helps trust |
| Cut clips or auto-generate captions from your real footage | Usually no | Check the captions word by word |
| Generate a realistic image or video of your shop, products or people | Yes | Turn on the label, or better, use real photos |
| Clone your own voice or dub the video into another language | Depends on the platform | YouTube doesn't ask for your own voice; Meta and TikTok ask about realistic AI audio. Saying so in the caption is kind either way |
| Add AI-generated music | On YouTube, yes, if the music is the main focus | Turn on the disclosure and check the music tool's terms |
| Change what someone appears to say or do | Yes, and think twice | Label it, and get their consent first |

### A Simple House Rule for Small Brands

Platform labels are the minimum. Many small brands add a short, honest line so customers never feel tricked:

- On the blog post and email footer: "Drafted with AI from our video, edited and checked by Ani."
- On your website's About page: "We use AI to help draft captions and transcripts. Every post is checked by a person, and every photo of our work is real."
- In captions for anything AI-generated or AI-voiced: "AI-generated image" or "AI voice dub" in plain words, not hidden in hashtags.

The short version: **AI-assisted, human-edited** for text you checked; a clear label for anything realistic that AI made or changed. For credit lines on creative work and the questions to ask about a tool's terms, see [Credit Where It's Due](/guides/credit-where-its-due-a-cheat-sheet-for-disclosing-licensing-and-crediting-ai-in).

## Quality Checklist

Run this before scheduling the week.

Facts and words:

- [ ] Search every draft for [CHECK] and resolve each one
- [ ] Every fact, price, date and material appears in the transcript or you checked it
- [ ] Names, product names and local words spelled correctly everywhere
- [ ] Quote cards match the raw transcript word for word
- [ ] No invented reviews, numbers or "generations of tradition"

Accessibility:

- [ ] Every clip has captions, read and corrected by you
- [ ] Every carousel slide, quote card and image has alt text that describes it
- [ ] Text on images has strong contrast and is large enough to read on a phone
- [ ] Hashtags in camel case where words join (#BatikTulis reads better for screen readers)

Format and honesty:

- [ ] Sizes and lengths checked in the app, not guessed
- [ ] Links work; the email test arrived and looks right on a phone
- [ ] Platform AI labels turned on wherever content is realistic and AI-made or AI-altered
- [ ] Your house line is on the blog post and email
- [ ] Read every caption aloud once: does it sound like you?

## Common Mistakes

### Skipping the Transcript Check

A wrong name in the transcript becomes a wrong name in ten posts.

### Posting All Ten on the Same Day

Followers see the same story ten times and tune out. Spread it over a week.

### Letting AI Choose the Clips Alone

The transcript doesn't show the smile, the reveal or the cat walking across the cloth. Watch the moments before you cut.

### Tidying Quotes

Changing someone's words inside quotation marks, even to fix grammar, is misquoting. Keep it exact or paraphrase without quotes.

### Hiding AI Use in Hashtags

A #AI buried among twenty hashtags is not disclosure. Use the platform's label and a plain line in the caption when it is needed.

## Key Takeaways

- One talking video can feed ten posts; the clean transcript is post zero, so fix names there once.
- Paste the brand-voice snippet into every prompt, and tell the model to write [CHECK] instead of guessing.
- AI drafts; you choose the moments, check the facts, keep quotes exact and add the opinions only you have.
- Check sizes and limits in the app, and count characters yourself.
- Label realistic AI-made or AI-altered content using each platform's tools; use a plain "AI-assisted, human-edited" line for text you drafted with AI and checked.
- Spread the posts over a week, and let the poll and the comments tell you what to film next.

## Wrapping Up and Next Steps

Your homework: pick one talking video you already have, even an old one. Write your brand-voice snippet tonight, it takes fifteen minutes. Tomorrow, run the clean-up and moment-finder prompts. The day after, draft and edit the ten posts and schedule them using the one-week plan.

At the end of the week, look at what worked: which clip was watched to the end, which question got the most comments. Put those lessons, and your best edited lines, into your snippet and your next video. Save this cheat sheet, share the checklist with whoever helps with your socials, and keep going. Sikit-sikit, lama-lama jadi bukit: little by little, a hill.
