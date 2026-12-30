## Introduction

**Your draft is finished, and now it needs a second pair of eyes.** Maybe your writing group meets once a month, maybe your best friend has read chapter three four times already, maybe you cannot afford an editor yet. An AI assistant can be that extra reader at two in the morning. It can also, if you let it, quietly sand every sentence you wrote into the same smooth, beige prose that everyone else's assistant produces.

This guide shows you how to get the first without the second. You will revise your manuscript in four passes, from the biggest questions down to the smallest: **structure**, **scenes**, **lines** and **proofs**. Each pass has copy-ready prompts, an example from a short story, and one rule that runs through all of them:

**The AI critiques. You rewrite.**

The AI asks questions, points at problems and keeps lists. It never hands you replacement sentences, and you never paste its words into your story. That one rule is what keeps the voice yours. As we say in Galway, *tús maith leath na hoibre*: a good start is half the work. A good set of rules before you open the chat is the good start.

### Who This Guide Is For

This guide is for novelists, short story writers, memoirists and anyone revising a long piece of their own creative writing. You do not need any technical skills. If you can copy a prompt into a chat window and paste in a chapter, you are ready.

It is not about generating stories with AI or drafting faster. It assumes the draft already exists and that you wrote it.

### What You Need

- **A complete draft**, or at least a complete section such as a full short story or the first act of a novel. Editing a half-written book with AI usually means polishing chapters you will later cut.
- **An AI chat assistant** that can handle long text, such as ChatGPT, Claude, Gemini or Microsoft Copilot. Any of the big ones will do for this workflow.
- **A separate document** for notes, your style sheet and your continuity log. Keep it apart from the manuscript.
- **Your manuscript saved as a new version** before every pass, such as `story_v3_structure.docx`. You will thank yourself later.

### The Running Example

Throughout this guide we will revise a made-up 6,000-word short story called **"The Last Ferry"**. Nuala, a retired schoolteacher, misses the evening ferry home from the mainland and spends one night in a harbour town with her estranged brother, Declan. The draft has five scenes. It has a good ending and a saggy middle, and the writer suspects Nuala's eyes change colour somewhere around page twelve.

## The One Rule: The AI Critiques, You Rewrite

Before any prompt, decide how you will work. Here is the agreement I make with every assistant, written as a short instruction you paste at the start of each editing chat:

```text
You are an experienced fiction editor reading my own unpublished manuscript.
Your job is to critique, not to write.

Rules:
- Never rewrite my sentences or suggest replacement wording.
- Point to the exact place (quote no more than ten words) and say what the problem is.
- Ask questions where you are unsure what I intended.
- Tell me what is working as well as what is not.
- Keep your notes short, numbered and specific.
- If I ask you to rewrite something, remind me of these rules.
```

Why so strict? Three reasons.

1. **Voice is made of small choices.** Your rhythm, your odd word order, the way your narrator says "grand" when she means the opposite. A suggested rewrite replaces those choices with average ones. Average is the enemy of voice.
2. **Fixing teaches you nothing.** When the AI points and you fix, you learn your own habits. After two chapters you start catching them yourself.
3. **Your name goes on the cover.** Publishers, prizes and literary magazines increasingly ask whether AI wrote any part of a submission. If every sentence is yours, the answer is easy and honest.

The AI is an extremely well-read reader with no taste of its own and no stake in your story. Use it as a reader. Do not use it as a ghostwriter.

## Before You Start: Privacy and Rights for Unpublished Work

Your unpublished manuscript is valuable, and once you paste it into a chat you have handed a copy to a company. Ten minutes on settings is worth it.

### Check Whether Your Chats Train Future Models

Most consumer AI tools have a switch that decides whether your conversations can be used to train future models. Look for it before you upload anything.

| Tool | Where to look (December 2026) | What to choose |
|---|---|---|
| ChatGPT | Settings, then Data controls, then "Improve the model for everyone" | Switch it off |
| Claude | Settings, then Privacy, then the model improvement toggle (often labelled "Help improve Claude") | Switch it off |
| Other assistants | Search the tool's help pages for "training", "data controls" or "activity" | Switch it off if you can |

Menus move, so if the label is different, search the help pages. A few honest caveats:

- Switching training off usually does **not** delete your chats. They stay in your history until you delete them.
- Some tools may still use chats you rate with a thumbs up or thumbs down, or chats flagged by safety systems. Check your tool's help page.
- Work and school accounts often follow different rules set by your organisation. Ask whoever runs the account.

### What Not to Upload

- **Anything that is not yours.** Your writing group's chapters, a friend's manuscript, an editor's private notes. Ask first, every time.
- **Real people's private details.** If your memoir names your neighbour's medical history, change or remove the names before you paste.
- **Material under contract.** If you have a publishing contract, read the clause about AI. Some contracts and many submission guidelines now say how AI can and cannot be used. When in doubt, ask your agent or editor before you upload.

### Keep Your Own Copies

Never edit inside the chat. Your manuscript lives in your own document, saved and backed up. The chat is a reading room, not a filing cabinet.

## Set Up Your Style Sheet

Professional copy editors keep a **style sheet** for every book: a one-page record of decisions about spelling, names, punctuation and facts. It is the single most useful document in revision, and an AI can help you build it.

Start the style sheet with these headings:

- **Spelling and dialect:** for example, Irish English, "realise" not "realize", "colour", "Mam" not "Mom".
- **Names:** every character, place and object, spelled exactly once, with notes.
- **Numbers and dates:** words or digits, how you write times ("half six" in dialogue, "six thirty" in narration).
- **Punctuation:** single or double quotation marks, the Oxford comma, dashes.
- **Voice notes:** things you do on purpose that might look like mistakes. Nuala never uses contractions when she is angry. The narrator writes "says", never "said", because the story is in the present tense.

That last heading is the important one. It protects your deliberate choices. Every time the AI flags one of your deliberate quirks, add it to the voice notes and paste the style sheet into the next chat.

Here is a prompt to draft the first version from your manuscript:

```text
Read the story below and draft a style sheet for it. List:
1. Every character name, place name and named object, with the first chapter or scene it appears in.
2. Any words spelled two different ways (list both spellings and where).
3. How numbers, times and dates are written.
4. The quotation mark and dash style used.
Do not judge or fix anything. Only list what you find.

[Paste your story or chapter here]
```

Check every line it gives you against the manuscript. The AI can miss a name or invent one. The style sheet is yours, and you have the final say on each entry.

## Pass 1: Structure

The structure pass asks the biggest questions. Does the story begin in the right place? Does the middle earn its length? Does the ending pay off what the beginning promised? There is no point fixing commas in a scene you are about to cut.

### Step 1: Extract an Outline From the Draft

Ask the AI to tell you what is actually on the page, not what you meant to write. That gap is where most structural problems hide.

```text
[Paste the editor rules from the start of this chat if needed]

Here is my complete story. Produce a scene-by-scene outline of what is actually on the page.
For each scene give:
- Scene number and a five-word label
- Where and when it happens
- Whose point of view it is in
- What happens, in two sentences
- Roughly how many words it runs
Do not interpret, praise or criticise yet. Only describe.

[Paste your story]
```

For a novel, do this chapter by chapter, and then paste all the chapter outlines into one chat for the big picture.

### Step 2: Ask Pacing and Promise-Payoff Questions

Now give the AI the outline and ask questions about the shape.

```text
Using the outline above, answer these questions about structure. Quote short phrases to show where.
1. Where does the main story question first appear? How many words in is that?
2. Which scenes move the main story forward, and which mostly repeat information we already have?
3. List every promise the story makes to the reader (a question raised, an object noticed, a conflict hinted at). For each one, say where it is paid off, or say "not paid off".
4. Where might a reader's attention drop? Why?
5. What is the strongest scene, and why?
Do not suggest new scenes or new plot events.
```

The last line matters. Left alone, an assistant will happily invent a secret twin or a storm. You want diagnosis, not a new plot.

### Example: "The Last Ferry"

The outline showed the five scenes ran 900, 2,400, 1,100, 800 and 800 words. Scene two, Nuala and Declan's dinner, was 40 per cent of the story. The promise list flagged that Declan pockets a letter in scene one and the letter is never mentioned again.

The AI's note said: *"Promise not paid off: 'Declan folds the letter into his coat' (scene 1)."* It did not say what the letter should contain, and I would not have wanted it to. The writer decided the letter was from their late mother, cut 900 words of small talk from the dinner, and wrote a new 300-word moment where Declan finally hands it over. Every word of that moment is the writer's.

### Structure Pass Checklist

- [ ] The outline matches what you think the story is about, or you know why it does not.
- [ ] The main story question appears early enough for your form (within the first page or two of a short story).
- [ ] Every promise is paid off or deliberately left open.
- [ ] No scene exists only to repeat information.
- [ ] You saved a new version before cutting anything.

## Pass 2: Scenes

Once the shape is right, look inside each scene. A scene works when someone wants something, something stands in the way, and something has changed by the end.

### Goals, Conflict and Change

Paste one scene at a time. A single scene gets far more careful attention than a whole book.

```text
Here is one scene from my story. Answer briefly:
1. What does the point-of-view character want in this scene?
2. What gets in the way?
3. What has changed by the end of the scene (in the situation, a relationship or what the character knows)?
4. If nothing changes, say so plainly.
5. Where does the tension feel strongest, and where does it slacken? Quote up to ten words to show each place.
Do not rewrite anything.

[Paste one scene]
```

If the answer to question three is "nothing", that scene is a candidate for cutting or combining. If the AI's answer to question one is not what you intended, the reader will probably miss it too.

### Build a Continuity Log

Continuity errors are the small slips that pull a reader out of the story: a character's eyes change colour, a Tuesday becomes a Thursday, a dead dog barks in chapter twenty. AI is genuinely good at this boring, careful listing work, because it reads every page with the same attention.

```text
Read the story below and build a continuity log as a table with these columns:
Item | Detail | Where it appears (quote up to eight words)

Track:
- Physical descriptions of every character (eyes, hair, height, age, scars, clothes that matter)
- Every date, day of the week, time of day and season
- How much time passes between scenes
- Ages and years (birth years, how long ago events happened)
- Objects that move between scenes (who has them, where they are)
Then list every place where two details contradict each other.
Do not fix anything.

[Paste your story]
```

Here is part of the log for "The Last Ferry":

| Item | Detail | Where it appears |
|---|---|---|
| Nuala's eyes | grey | "her grey eyes on the water" (scene 1) |
| Nuala's eyes | green | "Declan watches her green eyes narrow" (scene 4) |
| Ferry time | 6.15 pm | "the quarter past six sailing" (scene 1) |
| Ferry time | 6.30 pm | "missed the half six boat" (scene 3) |
| The letter | Declan's coat pocket | scene 1, scene 5 |

Two contradictions, found in under a minute. The writer chose grey eyes and quarter past six, fixed both places and added them to the style sheet. Copy confirmed details into your style sheet so the log becomes the reference for every chapter that follows.

**A warning:** the AI can also report contradictions that are not there, or miss real ones, especially in a very long manuscript. Check every entry against your text before you change a word. For a novel, build the log chapter by chapter and keep the master copy in your own document.

## Pass 3: Lines

This is the pass where voices get lost, so this is where the rule matters most. The AI's job is to point. Your job is to decide.

### Point, Don't Fix

Ask for flags, not edits. Here is the prompt:

```text
Read this passage as a line editor. Do NOT rewrite or suggest new wording.
Flag, with a quote of up to ten words and a one-line reason:
1. Clichés and stock phrases
2. Filter words that put distance between reader and character (she saw, he felt, she noticed, he realised, she heard, he wondered)
3. Words or phrases repeated close together
4. Sentences that are hard to follow on first reading
5. Adverbs propping up a weak verb
Group the flags by type. If a flag might be a deliberate choice, say so.

My style sheet's voice notes, which are deliberate and must not be flagged:
[Paste your voice notes]

[Paste the passage, no more than one scene]
```

### Example: Three Flags

From scene three of "The Last Ferry", the original sentence read: *"Nuala watches the ferry go, and her heart sinks like a stone."* The AI returned this for the scene (shortened):

1. **Cliché:** "her heart sinks like a stone". Common phrase; consider whether it is Nuala's way of seeing.
2. **Filter word:** "She sees the ferry lights pull away". The reader could see the lights directly.
3. **Repetition:** "grey" appears four times in two paragraphs.

Here is what the writer did with them. Notice that the AI wrote none of the new words.

- The cliché became *"The ferry slides out past the pier, taking her bed with it."* That is funnier and more Nuala than any stone.
- The filter sentence became *"The ferry lights pull away."* Shorter, closer.
- Two of the four "greys" went; the other two stayed, because the grey sea and Nuala's grey eyes are meant to echo. That echo went into the voice notes.

You will not accept every flag, and you should not. A flag is a question, not an order. Roughly, I expect to act on half of them.

### Read It Aloud

After the AI pass, read the scene aloud, or let your computer's built-in read-aloud feature read it to you. Your ear catches rhythm problems no checklist can. If a sentence sounds like you on a good day, leave it alone, whatever the AI said.

## Pass 4: Proofs

The final pass is the small stuff: typos, missing words, doubled words, wrong homophones, and inconsistencies against your style sheet. Do it last, after all your rewriting, because every rewrite adds new typos.

```text
Proofread the passage below against my style sheet. List only:
- Typos and misspellings
- Missing or doubled words
- Wrong words that a spellchecker would miss (their/there, loose/lose, peak/peek)
- Places that break the style sheet (spelling, names, numbers, quotation marks, dashes)
- Punctuation errors in dialogue
For each, quote the exact phrase and say what is wrong. Do not change style, word choice or sentence structure. Do not flag anything listed in my voice notes.

Style sheet:
[Paste your style sheet]

[Paste the passage]
```

Work in chunks of one scene or about 2,000 words. Long pastes get skimmed, and the end of a long chapter gets less care than the start.

Then make the corrections yourself in your manuscript. Do not ask the AI to "return the corrected text". It will often change more than it says it changed: a word here, a comma there, a sentence it quietly "improved". If you want proof, paste the original and its "corrected" version into your word processor's compare documents feature (in Microsoft Word, it is Review, then Compare) and count the changes nobody asked for.

### Proof Pass Checklist

- [ ] Every scene proofread after the final rewrite, not before.
- [ ] Every correction made by you, in your own file.
- [ ] Names and spellings checked against the style sheet.
- [ ] One final read on paper or on a different device. Errors hide in familiar layouts.

## When to Stop Listening to the AI

AI feedback has no off switch. Ask for problems and it will always find some, even in a perfect paragraph, because that is what you asked for. Knowing when to stop is a writing skill.

Stop, or at least ignore the note, when:

- **It flags a deliberate choice.** Fragments, dialect, a run-on sentence in a panic scene. Add it to your voice notes and move on.
- **It pushes everything towards the middle.** If the notes would make your quirky narrator sound like a newspaper, they are wrong for your story.
- **It contradicts itself.** Ask the same question twice in fresh chats and you can get different answers. When two runs disagree, trust your own reading.
- **You are on the third pass of the same scene.** Diminishing returns. Send it to a human reader instead.
- **It starts praising everything.** Some assistants drift into flattery over a long chat. Start a fresh chat and paste your editor rules again.
- **Your gut says no.** You know what the story is for. The AI does not.

Human readers still matter. An AI cannot tell you whether a scene made it cry, because it did not. Use the AI to clean up the problems a reader would trip over, so your human readers can spend their attention on the things only people can judge: whether it moves them, whether they believe it, whether they want more.

## Common Mistakes to Avoid

1. **Starting with the line pass.** Polishing sentences in a scene you later cut is wasted work. Go big to small: structure, scenes, lines, proofs.
2. **Pasting the whole novel at once.** Even tools with very long context windows give vaguer notes on huge pastes. Work chapter by chapter, scene by scene for lines and proofs.
3. **Accepting "just a small rewrite".** One suggested sentence becomes a habit. Keep the rule absolute.
4. **Skipping the privacy settings.** Check them before the first upload, not after.
5. **Trusting the continuity log blindly.** Check each contradiction against the text before you change anything.
6. **Forgetting the style sheet.** Without your voice notes, the AI flags your best choices again and again.
7. **Editing inside the chat.** Your manuscript belongs in your own document, versioned and backed up.

## The Four Passes on One Page

| Pass | Question | AI's job | Your job |
|---|---|---|---|
| 1. Structure | Is the shape right? | Outline what is on the page; list promises and payoffs; spot pacing dips | Cut, move and add scenes |
| 2. Scenes | Does each scene change something? | Goals, conflict and change; continuity log | Sharpen or cut scenes; fix contradictions |
| 3. Lines | Is every sentence pulling its weight? | Flag clichés, filter words, repetition | Rewrite in your own words, or keep it |
| 4. Proofs | Is it clean? | List typos and style sheet breaks | Make every correction yourself |

## Key Takeaways

- **The AI critiques, you rewrite.** That single rule protects your voice and keeps your authorship honest.
- **Work from big to small:** structure, scenes, lines, proofs. Never polish what you might cut.
- **A style sheet with voice notes** stops the AI flagging your deliberate choices.
- **A continuity log** catches the eye colours, dates and timelines that slip in a long draft.
- **Point, don't fix:** in the line pass, ask for flags with short quotes, never replacement wording.
- **Check your privacy settings** and never upload work that is not yours to share.
- **Know when to stop.** A flag is a question, not an order.

## Next Step

Take one scene from your current draft, the one you suspect is weakest. Turn off training in your assistant's settings, paste the editor rules, then run the scene prompt from Pass 2: goals, conflict and change. Read the answers, close the chat, and rewrite the scene yourself. One scene tonight, in your own words. Tús maith leath na hoibre.
