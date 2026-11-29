# Writer kit (read this instead of the engine manuals)

## Style guide (python -m nle guide)
# Style guide for issues and guides

Learned from 135 example issues (10 read in full) (trained 2026-11-23). Use it for the shape of new issues and guides, written in the author's own voice about the author's own material.

## Principles
- One promise per issue or guide. The title names it; the subtitle says who it's for or what they'll be able to do.
- Write for one reader, as 'you'. Use 'I' only for experience the author actually gave you.
- Very short paragraphs: one or two sentences, often a single line. Half of them are 12 words or fewer.
- Be exact: menu paths (Settings → Capabilities), prompts to copy, real numbers from the brief, the order of clicks.
- Show, don't describe: a screenshot wherever the reader has to find something on screen, a prompt box whenever they should type something.
- Plain, warm, direct. Confident without hype. Practical steps over opinions.
- Every section earns its place: if a reader could skip it and lose nothing, cut it.

## Structure of an issue
- Open with an intro section of short lines (usually five to fifteen one-line paragraphs): the problem, the payoff, and what's inside as a short list (numbered when it is a sequence). No heading on the intro.
- End the intro with one button (subscribe, or the next step) and a divider (---).
- Body: five to twelve sections. Each opens with a ## heading of three to eight words and ends with a divider.
- Inside a section: short paragraphs, then the thing itself: steps (numbered list), a prompt box, a screenshot slot, a table for comparisons, a callout for the one tip or warning that matters. Use ### headings for items in a series.
- Most sections end with one call to action: subscribe, share it with one person, the next guide, or a related issue. Never two in a row.
- Close with a short 'what to do today' section, one or two buttons and a one-line sign-off in the author's voice.

## Measured shape of the examples
- Length: 2,258 typical (most between 1,950 and 4,305) words.
- Paragraphs: 87 typical (most between 60 and 195) per issue, 12 typical (most between 10 and 18) words each; 55% typical (most between 42% and 71%) of paragraphs are 12 words or fewer.
- Sections (split by dividers): 9 typical (most between 6 and 14); ## headings 6 typical (most between 1 and 13); ### headings 10 typical (most between 0 and 22).
- Per issue: screenshots 18 typical (most between 14 and 59), prompt boxes 2 typical (most between 0 and 23), lists 7 typical (most between 1 and 18), buttons 7 typical (most between 5 and 15), quotes 1 typical (most between 0 and 15).
- Opening: 14 typical (most between 4 and 37) paragraphs before the first divider; 80% include a list, 80% a button.
- Titles: 2 typical (most between 1 and 7) words; 92% end with a full stop; 16% contain a number.
- Subtitles: 8 typical (most between 5 and 13) words; 37% end with a colon that leads into the issue.
- Every issue has a cover image (100%). The site draws a title card when there is none.

## Kinds of issue (pick one)
- `beginner_walkthrough` (From-zero walkthrough): for when the reader has never used the tool or skill. Sections: what it is, in one plain paragraph; how to start (account, settings that matter); the first useful thing to do, step by step; three to five everyday uses, each with a prompt; the mistakes beginners make; what to learn next.
- `setup_steps` (Set-up steps): for when a one-time setup the reader must get right. Sections: why set it up (what it saves); Step 1 ... Step N as ## headings: where to click (screenshot), what to choose, how to check it worked; what to do if something looks different; the first thing to try.
- `use_case_playbook` (One tool, many jobs): for when the reader knows the tool and wants more from it. Sections: the situation each use case solves; one ## section per use case: when to use it, the prompt (prompt box), what you get back, one tip; how to combine them; the one to try first.
- `prompt_guide` (Prompt guide): for when the reader gets weak answers and needs better prompts. Sections: why answers come back generic; the parts of a good prompt; the template (prompt box); variations for common jobs (### per job, each with a prompt box); mistakes to avoid; a ready-to-copy pack.
- `tips_list` (Numbered tips): for when many small, independent improvements. Sections: two or three ## groups; each tip as a ### heading with one to three short paragraphs and, when useful, a prompt box or screenshot; the three tips to start with.
- `comparison` (Review or comparison): for when a new model, feature or tool the reader is deciding about. Sections: what changed, in plain words; what was tested and how (only tests from the brief); results (table); who should use what; how to switch or try it.
- `safety_warning` (Safety warning): for when a real risk readers should protect themselves from. Sections: the risk in one concrete example from the brief; how it works, plainly; how to protect yourself (checklist); what to do if it already happened.
- `essay` (Short essay): for when one idea the author wants to argue, with practical consequences. Sections: the claim; three or four ## sections of reasons, each with an example from the brief; what the reader should do differently.

## Guides (evergreen)
- A guide is evergreen: it stays useful and gets updated, unlike a dated issue.
- Start with who it's for, what they'll have at the end and what they need before starting (a short list).
- Number the main steps in the ## headings ('1. Turn on file creation'). One job per step.
- Each step: what to do, where to click (screenshot slot), what to type (prompt box), how to check it worked.
- Put the one warning that would cost the reader time or money in a [!WARNING] callout, at the step where it matters.
- End with a checklist (- [ ] items) the reader can tick, then a short 'Questions' section (### per question) if the brief answers common questions, then cards to the next guides.

## Titles and subtitles (fill with the brief's specifics)
- Title: [Outcome], from zero.
- Title: [Tool] for [audience].
- Title: How to [specific outcome].
- Title: [Number] [things] that [result].
- Title: Stop [costly habit].
- Title: [One word that names the idea].
- Subtitle: [Who it's for]: [what they'll be able to do].
- Subtitle: Everything you need to [outcome], in [N] steps:
- Subtitle: The [N] [things] I use every week, and exactly how:
- Subtitle: [Pain the reader feels]? Here's the fix, step by step.

## Calls to action
- subscribe: ::subscribe, or ::button[Subscribe](page:subscribe): after the opening and at the end.
- share: a one-line ask to send it to one specific kind of person who needs it.
- next: ::card[guide:<slug>] or ::button[Read <guide>](guide:<slug>) for the natural next step.
- related: ::card[issue:<slug>] when an earlier issue goes deeper.
- download: ::download[<file>](<path>) only for files the author provides.

## Marks you can use in the body
- ## Section heading / ### Item heading. No # (the title is the page heading).
- --- between sections.
- ```prompt <label>\n<the prompt>\n``` for anything the reader should type.
- > [!TIP] / [!NOTE] / [!WARNING] / [!KEY] followed by the text, for one callout per section at most.
- ::screenshot[<exactly what the screenshot must show>] where a screenshot is needed: the author adds the real image.
- ::button[<label>](<target>), ::card[<issue:slug|guide:slug>], ::subscribe, ::download[<label>](<path>).
- Links: [text](https://...) or [text](guide:<slug>), [text](issue:<slug>), [text](page:subscribe).
- - [ ] item for a checklist the reader can tick.
- Tables with | pipes | for comparisons.

## Content rules (always)
- Facts, numbers, names, quotes, prices, dates and links come only from the brief. If a sentence needs one the brief doesn't give, write around it or put [CHECK: what's needed].
- Never invent screenshots: use ::screenshot[...] slots describing exactly what the author must capture. When there is no real screenshot, an app_illustration graphic may show where to click: it is always stamped 'Illustration, not a screenshot' and uses only menu names from the brief.
- Never promise a cadence, a download or a course that the brief doesn't give.
- Never teach cheating on courses, quizzes, certifications or AI detectors, and never suggest fooling anyone.
- No engagement bait, no fake urgency, no fake numbers of readers, likes or results.

## Words that make writing read as AI-generated: never use them
- "delve", "game-changer", "game changer", "unlock the power", "unleash", "in today's fast-paced world", "in today's digital age", "it's important to note", "seamless", "seamlessly", "elevate", "supercharge", "revolutionize", "harness the power", "dive in", "let's dive", "here's the thing", "at the end of the day", "navigate the complexities", "landscape", "tapestry", "testament to", "plays a crucial role", "robust", "cutting-edge", "transformative", "embark", "journey", "realm".
- No em dashes (—): use a colon, a comma or a new sentence. No 'It's not X, it's Y' sentences.


## Front matter: guide
```
+++
title = "Claude, from day one."
subtitle = "Never opened it? Everything you need for your first week, in plain words:"
description = "What Claude is, how it differs from ChatGPT, what the plans cost, chat vs Cowork vs Claude Code, how to ask well, and ten things to try first."
updated = 2026-11-27
status = "draft"
cover = "claude-from-zero/cheat-sheet.webp"
cover_alt = "A one-page Claude cheat sheet: what it is, where to get it, the plans, chat, Cowork and Claude Code, how to ask and what to check"
tags = ["claude", "beginners"]
archetype = "guide"
level = "beginner"
topic = "Claude"
brief = "briefs/claude-from-zero.json"
fact_checks = ["Check the Settings names in your own Claude app: Settings → Your Claude → Instructions, Manage next to Your memory, and Start import (the help pages say the older layout calls Your Claude 'Account').", "Check the + menu in the message box: Add files or photos, Web search, Research and Connectors (in the new Claude experience there is no Web search switch).", "Check the name of the training switch in Settings → Privacy: one help page calls it 'Help improve our AI models', the privacy centre calls it 'Model Improvement'.", "Check that Free accounts can still create projects: the help centre says up to five, while the pricing page lists Projects under Pro."]
+++
```
## Front matter: issue
```
+++
title = "Claude is a toolkit."
subtitle = "Six tools in one app, and how to set each one up:"
description = "Cowork, the model menu, Claude for Excel, plugins and skills, artifacts and projects: when to use each, a first prompt, one tip and a 30-minute set-up."
date = 2026-11-27
status = "draft"
tags = ["claude", "cowork", "productivity"]
archetype = "use_case_playbook"
cover = "claude-set-up-right/toolkit.webp"
cover_alt = "Six cards, one for each part of Claude: Cowork, the right model, Claude for Excel, plugins and skills, artifacts and projects"
brief = "briefs/claude-set-up-right.json"
fact_checks = ["In the message box, check that 'Chat' and 'Cowork' still appear (or that the account has the new Claude experience), and that 'Output' lets you choose a template.", "Check the model menu next to the send button: 'More models', 'Effort' and the levels Low, Medium, High, Extra high and Max, with one marked 'Default'.", "Check the paths Customize → Plugins → Discover → Add and Customize → Skills → + → + Create skill → Upload a skill in the current Claude app.", "In Excel, check that the add-in opens from Home → Add-ins (Windows) or Tools → Add-ins (Mac) after installing 'Claude for Microsoft 365' from Microsoft AppSource."]
+++
You open Claude.

You ask a question.
```
## How a finished piece looks (first lines of a guide in the house style)
```markdown
Everyone seems to be talking about Claude.

You've never opened it.

Or you opened it once, typed a question, and weren't sure what to do next.

That's fine. This guide starts at zero.

I teach people to use AI at work, and my mission is to make data and AI easy for everyone. So: plain words, real steps, no jargon.

**By the end of this guide you'll have:**

- Claude on your phone and your computer, on the right plan
- the few settings that matter, set once
- a simple way to ask that gets good answers
- a clear sense of what to trust and what to check
- ten things to try this week, and one real task done

**You need:** a phone or a computer, and to be 18 or older.

![A one-page Claude cheat sheet for beginners](claude-from-zero/cheat-sheet.webp "Everything in this guide on one page. Keep it next to you in week one.")

::subscribe

---

## 1. Know what Claude is

Claude is an AI assistant made by a company called Anthropic.

Anthropic's help centre describes it as a large language model, trained to be helpful, honest and harmless, with a conversational tone.

In plain words: you write to it the way you'd write to a person, and it writes back.

It can explain, draft, rewrite, summarise, plan and analyse. It can read your files and make new ones: spreadsheets, documents, slides.

A quick question gets a quick answer. A bigger job gets worked through step by step.

Anthropic calls itself a public benefit corporation. Its stated mission is the responsible development of advanced AI for the long-term benefit of humanity.

> [!KEY]
> Treat Claude like a capable new colleague. Give it a proper brief, and check its work before anything goes out under your name.

---

## 2. See how it differs from ChatGPT

It's the first question most people ask.

Here's a fair answer, built only from what each company publishes about its own product.

| | Claude | ChatGPT |
|---|---|---|
| **Free plan** | Yes, with limited usage every 5 hours and every week | Yes, advertised as unlimited text chats with GPT-6, within abuse guardrails |
| **First paid plan** | Pro: $20 a month, or $17 a month paid yearly | Plus: $20 a month |
| **Bigger plans** | Max at $100 and Ultra at $200 a month | Pro 100, Pro 200 and Pro 500, at $100, $200 and $500 a month |
| **Ads** | None: Anthropic has committed to keeping Claude ad-free | May appear on the Free and Go plans |
| **Making pictures** | No photos or illustrations; it makes diagrams, charts and visuals | Image generation on every plan (limited on Free) |
| **Text it takes in at once** | Up to 1M tokens in chat on paid plans, with the newest models | 27K to 128K tokens (GPT Instant) or 256K to 400K (GPT Reasoning), by plan |

For scale, Anthropic says 200K tokens is about 500 pages of text.

What that means for you:

- **You want pictures made?** ChatGPT makes images. Claude doesn't.
- **You work with long documents?** Claude's paid plans take in more text at once.
- **You'd rather not see ads?** Anthropic has promised no ads and no sponsored links in Claude. ([Its announcement](https://www.anthropic.com/news/claude-is-a-space-to-think), and [OpenAI's page on ads](https://help.openai.com/en/articles/20001047-ads-in-chatgpt).)
- **Price?** The first paid step costs the same: $20 a month.

> [!TIP]
```
## Image and graphic marks
- In markdown: ![alt text](<slug>/<name>.webp "caption"). Cover: cover = "<slug>/<name>.webp" and cover_alt.

## Graphic templates and their fields (lpe/templates.py)

### app_illustration  (default theme learn; shapes ['portrait', 'square', 'landscape']; use theme "learn")
A labelled drawing of an app screen with numbered steps: where to click, which switch to turn on, what to type. Always stamped 'Illustration, not a screenshot'; menu names come from the brief.
- title* (string): 3 to 8 words, e.g. 'Where to turn on *Code execution*'. Markup: *word* accent colour, **word** bold, ==word== 
- subtitle (string): Optional one line.
- app* (string): The app and where, e.g. 'Claude desktop app' or 'claude.ai'.
- sidebar (array): Optional left menu, 3 to 8 items.
- sidebar_active (integer): Index of the highlighted sidebar item (0 = first).
- sidebar_mark (integer): Optional index of a sidebar item to circle in red.
- sidebar_step (integer): Step number to show on the circled sidebar item.
- screen (string): The screen's heading, e.g. 'Settings'.
- tabs (array): Optional tabs across the top, 2 to 6.
- tab_active (integer): Index of the selected tab.
- tab_mark (integer): Optional index of a tab to circle in red.
- tab_step (integer): Step number to show on the circled tab.
- menu (array): Optional open menu, 2 to 7 items.
  - label* (string): 1 to 5 words.
  - mark (integer): Step number to show on this item, if the reader clicks it.
- rows (array): Optional settings rows or list items, 1 to 7.
  - label* (string): 1 to 6 words: the setting or item, exactly as named in the brief.
  - detail (string): Optional line under it, at most 12 words.
  - control (string) one of ['toggle_on', 'toggle_off', 'button', 'chevron', 'none']: toggle_on, toggle_off, button, chevron or none
  - button (string): For control 'button': its label.
  - mark (integer): Step number to show on this row, if it's where the reader acts.
- composer (object): 
  - text (string): What the reader types, at most 30 words.
  - placeholder (string): Grey placeholder text when nothing is typed.
  - mark (integer): Step number for typing here.
- path (array): Optional menu path shown as chips, 2 to 5 parts.
- steps* (array): 1 to 4 numbered steps matching the marks.
- note (string): Optional small print. Default: drawn from the official help pages; your screen may differ.
- shape (string) one of ['portrait', 'square', 'landscape']: portrait, square or landscape

### cheatsheet  (default theme cream; shapes ['portrait']; use theme "learn")
The whole guide on one page: 4 to 9 panels, each with steps, bullets, a small table or a prompt to copy.
- title* (string): 2 to 7 words. Wrap the key word in *asterisks* for the accent colour.
- subtitle (string): Optional one line under the title.
- headline_style (string) one of ['serif', 'condensed']: serif (cream look) or condensed (heavy caps)
- number_panels (boolean): Number the panel titles (1., 2., ...).
- headline_in_column (boolean): Put the headline at the top of the first column, beside the panels, instead of across the page. Split it into 
- columns (integer): Number of columns: 1, 2 or 3. Usually 2.
- panels* (array): 4 to 9 panels.
  - title* (string): 2 to 6 words.
  - tone (string) one of ['normal', 'dark', 'accent']: normal, dark (a black warning panel) or accent
  - column (integer): Optional: the column this panel goes in (1, 2 or 3). Set it on every panel, or on none.
  - blocks* (array): 1 to 3 blocks.
    - kind* (string) one of ['text', 'bullets', 'steps', 'table', 'prompt', 'compare', 'note']: text, bullets, steps, table, prompt, compare or note
    - text (string): For text, prompt and note blocks. One or two short lines. Markup: *word* accent colour, **word** bold, ==word=
    - items (array): For bullets and steps: 2 to 6 short lines.
    - header (array): For tables: optional 2 or 3 column titles.
    - rows (array): For tables: 2 to 5 rows of 2 or 3 short cells.
    - old (string): For compare: the weak version.
    - new (string): For compare: the better version.

### roadmap  (default theme cream; shapes ['portrait']; use theme "learn")
A winding path through 3 to 7 numbered stops, from a start box to a black finish box.
- title* (string): 2 to 8 words. Wrap the key word in *asterisks*.
- subtitle (string): Optional second headline line, e.g. '(for your business)'.
- start (object): 
  - heading (string): 
  - lines* (array): 1 to 3 lines.
- stops* (array): 3 to 7 stops.
  - heading* (string): 2 to 4 words.
  - lines* (array): 1 to 3 lines.
  - code (string): Optional command or prompt shown as a monospace chip.
  - result (string): Optional bold outcome line, e.g. 'A draft in 5 minutes.'
- finish (object): 
  - heading (string): 
  - lines* (array): 1 to 3 lines.

### card_grid  (default theme cream; shapes ['portrait']; use theme "learn")
3 to 12 cards: tools, skills or ideas with a name, a tag, one line and an example. 'facets' style explains 2 to 6 features with labelled facets.
- title* (string): Headline. Wrap the key noun in [[double brackets]] for an accent pill.
- subtitle (string): Optional one line.
- style (string) one of ['cards', 'facets']: cards or facets
- numbered (boolean): Show big numbers on the cards.
- cards* (array): 3 to 12 cards.
  - title* (string): 1 to 4 words.
  - tag (string): Optional chip, e.g. a /command.
  - text (string): At most 16 words.
  - quote (string): Optional example in italics, at most 10 words.
  - facets (array): facets style only: 2 to 4 facets.
    - label* (string): e.g. IN PLAIN ENGLISH
    - text* (string): At most 20 words.

### split  (default theme ink; shapes ['portrait']; use theme "learn")
Two opposing lists side by side: delete vs keep, myth vs fact, before vs after.
- title* (string): 2 to 8 words.
- subtitle (string): Optional.
- left* (object): 
  - label* (string): Column heading, e.g. DELETE or KEEP.
  - tone* (string) one of ['bad', 'good', 'neutral', 'accent']: bad (red), good (green), neutral or accent
  - items* (array): 3 to 14 items.
- right* (object): 
  - label* (string): Column heading, e.g. DELETE or KEEP.
  - tone* (string) one of ['bad', 'good', 'neutral', 'accent']: bad (red), good (green), neutral or accent
  - items* (array): 3 to 14 items.
- numbered (boolean): Number the items instead of bullets.

### funnel  (default theme cream; shapes ['portrait']; use theme "learn")
What to stop (a widening stack of red to yellow bars) narrowing into what to do instead (green bars).
- title* (string): 2 to 6 words.
- subtitle (string): Optional, e.g. '(and everyone can tell)'.
- top_label (string): Label for the top stack.
- top_items* (array): 4 to 12 things to stop, the worst first.
- bottom_label (string): Label for the bottom stack.
- bottom_items* (array): 4 to 12 fixes.

### prompt_ladder  (default theme paper; shapes ['portrait']; use theme "learn")
The same request written as a bad, a better and a best prompt, each in a chat box.
- title (string): Optional headline above the boxes.
- rungs* (array): 2 or 3 rungs, worst first.
  - label* (string): e.g. 'Bad prompt'.
  - tone* (string) one of ['bad', 'better', 'best']: bad, better or best
  - prompt* (string): The prompt exactly as typed. New lines allowed. Wrap key phrases in ==double equals== to highlight them.
- model_label (string): Optional text in each box's footer, e.g. 'Opus 5.5 · Medium'.

### prompt_anatomy  (default theme cream; shapes ['portrait']; use theme "learn")
One prompt split into coloured parts: what to delete, what to keep and what to add, with a reason beside each.
- title* (string): Headline. Wrap the key phrase in __double underscores__ for a red underline.
- subtitle (string): Optional line under the title, often in parentheses.
- segments* (array): 2 to 4 segments.
  - tone* (string) one of ['delete', 'keep', 'add']: delete, keep or add
  - label* (string): One word shown beside the block, e.g. DELETE.
  - note* (string): Why, in 3 to 8 words.
  - text* (string): The prompt text of this part (2 to 12 short lines).
- model_label (string): Optional model name shown in the box footer.

### cycle  (default theme cream; shapes ['portrait']; use theme "learn")
5 to 12 cards in a circle around one big central number, joined by arrows, like a curriculum.
- center_big* (string): The big number or 1 to 2 characters, e.g. '11'.
- center_title* (string): 2 to 5 words under it. Markup: *word* accent colour, **word** bold, ==word== highlight, `code` chip.
- center_sub (string): Optional, e.g. '(for free)'.
- items* (array): 5 to 12 items, in order.
  - title* (string): 2 to 5 words.
  - tag (string): Optional small pill, e.g. '8 min read'.
  - text* (string): At most 14 words.

### glossary  (default theme cream; shapes ['portrait']; use theme "learn")
Numbered terms with one-line definitions in two columns (12 to 100 entries).
- title* (string): First headline line.
- title_line2 (string): Optional second line, shown in the accent colour.
- entries* (array): 12 to 100 entries, in alphabetical order.
  - term* (string): 1 to 3 words.
  - definition* (string): At most 12 words.

### link_list  (default theme paper; shapes ['portrait']; use theme "learn")
A library of guides, links or one-line tips. Styles: pinned (white page, red pins), notes (phone notes app), terminal (black, monospace links), doc (plain document with a highlighted title).
- title* (string): 2 to 6 words.
- subtitle (string): Optional one line.
- aside (string): Optional small parenthetical after the title, e.g. '(you didn't know)'.
- style (string) one of ['pinned', 'notes', 'terminal', 'doc']: pinned, notes, terminal or doc
- item_prefix (string): Optional word before each number, e.g. 'Lesson' gives 'Lesson 1:'. Empty for plain numbers.
- numbered (boolean): Number the items.
- groups* (array): 1 to 4 groups; 5 to 25 items in total.
  - label (string): Optional group heading, e.g. 'Level 1'.
  - items* (array): Items in this group.
    - text* (string): The title or tip. **bold** key words in doc style.
    - link (string): Optional link or short URL, exactly as given in the brief.
    - checked (boolean): Notes style: show a filled check.
- footnote (string): Optional one or two lines at the bottom. Markup: *word* accent colour, **word** bold, ==word== highlight, `cod

### big_number  (default theme paper; shapes ['portrait']; use theme "learn")
A bar comparison of 2 to 5 real numbers, with huge figures under the bars and the source.
- title* (string): e.g. '*Team A* vs Team B'. Markup: *word* accent colour, **word** bold, ==word== highlight, `code` chip.
- subtitle (string): What is measured, one line. **bold** one word.
- bars* (array): 2 to 5 bars.
  - label* (string): What this bar is.
  - value* (number): The number used for the bar's height.
  - display* (string): The figure as printed, e.g. '+$15.6B' or '42%'.
  - caption (string): Small line under the figure.
  - highlight (boolean): Draw in the accent colour.
- source* (string): Where the numbers come from. Required: never chart numbers without a source.

### Example spec (app_illustration)
```json
{
 "template": "app_illustration",
 "theme": "learn",
 "data": {
  "title": "Where to turn on *Code execution*",
  "subtitle": "Skills need it. It takes ten seconds.",
  "app": "Claude desktop app",
  "sidebar": [
   "New chat",
   "Chats",
   "Projects",
   "Customize",
   "Settings"
  ],
  "sidebar_active": 4,
  "screen": "Settings",
  "tabs": [
   "General",
   "Account",
   "Capabilities",
   "Connectors"
  ],
  "tab_active": 2,
  "tab_mark": 2,
  "tab_step": 1,
  "rows": [
   {
    "label": "Code execution and file creation",
    "detail": "Lets Claude run code and make files",
    "control": "toggle_on",
    "mark": 2
   },
   {
    "label": "Web search",
    "control": "toggle_on"
   }
  ],
  "path": [
   "Settings",
   "Capabilities"
  ],
  "steps": [
   "Open **Settings**, then **Capabilities**",
   "Switch on **Code execution and file creation**"
  ]
 }
}
```

### Example spec (roadmap)
```json
{
 "template": "roadmap",
 "theme": "learn",
 "data": {
  "title": "Your first *skill* in 5 steps",
  "subtitle": "(about an hour, once)",
  "start": {
   "heading": "Start",
   "lines": [
    "Find the job you've explained to Claude three times."
   ]
  },
  "stops": [
   {
    "heading": "Pick the task",
    "lines": [
     "One skill, one job."
    ],
    "result": "A clear name."
   },
   {
    "heading": "Write SKILL.md",
    "lines": [
     "Name and description between two lines of dashes."
    ],
    "code": "name: weekly-report",
    "result": "Claude knows when to use it."
   },
   {
    "heading": "Write the steps",
    "lines": [
     "Steps, mistakes to avoid, one example."
    ],
    "result": "Under 500 lines."
   },
   {
    "heading": "Zip the folder",
    "lines": [
     "The folder, not the files."
    ],
    "code": "weekly-report/SKILL.md",
    "result": "An upload that works."
   },
   {
    "heading": "Upload and test",
    "lines": [
     "3 requests that should use it, 2 that shouldn't."
    ],
    "result": "A skill you can trust."
   }
  ],
  "finish": {
   "heading": "Done",
   "lines": [
    "Claude does the job your way, every time a request needs it."
   ]
  }
 }
}
```
