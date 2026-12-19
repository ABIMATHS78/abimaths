+++
title = "Play to learn."
subtitle = "You reread your notes and forget them anyway. Here's how to turn any course into a game that sticks:"
description = "Why learning sticks when it works like a game, which parts of a game help you learn, and how to turn your course into a game with AI."
date = 2026-12-19
status = "draft"
cover = "play-to-learn/roadmap.webp"
cover_alt = "A roadmap to turn any course into a game in ten minutes a day: start with one module and your notes closed, collect flashcards, hit quiz blocks, bust myths, beat the boss, come back tomorrow, and it sticks"
tags = ["learning", "ai-skills", "study"]
archetype = "essay"
brief = "briefs/learning-by-playing.json"
fact_checks = ["Check the one-week figures (61% after three tests against 40% after study only) against Roediger and Karpicke's paper, not just the university press release, before publishing.", "Check every prompt in Claude and one other assistant on a real course page, and that 'come back tomorrow' prompts work in a saved project or chat."]
+++
You start a course full of energy.

You watch the videos. You highlight. You reread your notes.

It feels like learning.

A week later, most of it is gone. Halfway through, you stop opening the course at all.

That isn't a character flaw. It's how most of us were taught to study.

This month I turned the courses on my learning platform into a game. Every course became a world on a map. Every module became a level.

Building it made me look hard at one question: why does a game keep you coming back, when a course doesn't?

The answer isn't the points.

**Inside:**

1. Why rereading fools you
2. The three parts of a game that actually help you learn
3. The part that doesn't
4. How to turn any course into a game with AI, in one prompt
5. What I learned when the game met a phone

::subscribe

---

## Rereading feels good and fades

Here's a study I come back to often.

In 2006, two researchers at Washington University, Henry Roediger and Jeffrey Karpicke, gave students a short passage to learn.

Some students read it again and again. Others read it once, then tried to recall it from memory, with no answers to check against.

Tested five minutes later, the rereaders did a little better.

Tested a week later, it flipped.

The students who had pulled the passage out of memory remembered far more. In the university's write-up, the group tested three times remembered **61%** a week later. The group that only studied remembered **40%**.

There's a twist that matters even more.

The rereaders felt *more* confident they'd remember.

> [!KEY]
> Rereading makes material feel familiar. Recalling it from memory makes it stay. The one that feels easier is the one that fades.

That's why the quiz you dread is the most useful part of any course.

And it's the part a good game is built on.

---

## What a game gets right

Think about any game you couldn't put down.

Strip away the art and the music, and three things are left. Each one lines up with something we know about learning.

### 1. You act, you don't watch

In a game, you never just read about the jump. You jump.

Every block you hit is a question you answer. Every enemy is a mistake you've learned to avoid.

In learning terms, that's **retrieval practice**: pulling the idea out of your own head, again and again. It's exactly what the 2006 study tested.

### 2. You come back tomorrow

Games are built to be played a little every day. Streaks, daily quests, a level you can't quite beat yet.

That rhythm is the other strongest finding in learning research: **spacing**.

A 2006 review in *Psychological Bulletin* pulled together 839 tests of spaced study, from 317 experiments. The pattern held: spreading study out over days beats cramming it into one sitting.

Ten minutes a day for a week beats one long Sunday.

### 3. You find out straight away

Miss a jump in a game and you know in half a second. You try again.

Get a quiz question wrong, see why, and try again. The mistake turns into the lesson while it still stings.

---

## What a game gets wrong, if you let it

Now the part people skip.

Points, badges and leaderboards are the most visible part of a game. They're also the weakest part for learning.

The best summary I know is a 2020 meta-analysis by Michael Sailer and Lisa Homner. They pooled the studies on gamified learning.

Gamification helped. But the effects were **small**. The effect on learning held up in the more careful studies. The effect on motivation was less steady. The authors say plainly that we still don't fully know what makes gamification work.

My reading: the game wrapper helps when it gets you doing the right things more often. It doesn't help by itself.

So when I designed the scoring, I made one rule.

**You earn the points for something once.**

Replay a level as often as you like. It's practice. But you can't farm points by repeating what you already know.

> [!WARNING]
> If the points start to matter more than the questions, you're playing the wrong game. Chase the questions you get wrong, not the score.

::button[Write one good prompt first](issue:one-good-prompt)

---

## The game I built

Here's the shape, so you can borrow it.

Each course is a **world**. Each module is a **level**.

In a level you:

1. **Collect flashcards**: the module's key ideas, front and back
2. **Hit quiz blocks**: questions you answer from memory
3. **Bust myths**: the common wrong ideas about the topic, so you can spot them at work
4. **Face the boss**: the module's quiz, at the end

Points buy small perks. A daily streak brings you back. An AI learning companion walks alongside, explaining what you got wrong.

Notice that every part is either recall, spacing or feedback. The map and the points just make you want to do it.

You don't need my platform to learn this way. You need a course, an AI assistant and ten minutes a day.

---

## Turn any course into a game

Pick the course you're taking now. Open one module.

Copy its lesson text or your notes, and give the AI this:

```prompt Turn this module into a level
I'm learning [topic] from a course. Turn this module into a game level I can play with you, here in the chat.

The module: [paste the lesson text or your notes]

Run the level in this order, one step at a time, and wait for my answer each time:
1. Flashcards: show me 5 key ideas as cards, the front only. I say what's on the back, then you show it and tell me if I got it.
2. Quiz blocks: ask me 4 questions I must answer from memory, not multiple choice. Tell me straight away if I'm right, and why.
3. Myth busting: give me 3 statements people often believe about this topic. I say true or false and why.
4. The boss: 5 harder questions that mix the ideas together.

Score me: 10 points per correct answer, 30 per myth busted, 100 for beating the boss (4 out of 5).
Use only what's in the module. If something isn't in it, say so instead of making it up.
At the end, list the ideas I got wrong.
```

That last line is the most important.

The ideas you got wrong are your next session.

> [!TIP]
> Keep your notes closed while you play. The moment you peek, it stops being recall and goes back to rereading.

---

## Come back tomorrow

A level you play once is a quiz. A level you come back to is a game.

The next day, open the same chat or project and run this:

```prompt Replay what I got wrong
Yesterday I played a level on [topic] with you. Here's what I got wrong: [paste the list, or say "it's above"].

Start today's session with those ideas.
Ask me about each one in a new way, from memory.
Then mix in 3 questions from earlier levels I got right, so I don't forget them.
Keep score, and tell me if I've beaten yesterday.
```

Do it again in three days. Then a week.

That's spacing, with almost no effort from you.

If you study a whole course this way, keep it all in one place. [Claude, past the basics](issue:claude-habits) shows how projects keep your notes and chats together.

::subscribe[Get the next issue by email]

---

## When the game met a phone

One more lesson from the build, because it applies to everything you make.

The first version looked great on a laptop.

On a phone, it fell apart. The stops on the map piled on top of each other. You couldn't read a single label.

Many of us learn on our phones. In a queue, on a bus, ten minutes before bed.

So we rebuilt the map for phones: stops spaced out, a map that scrolls and follows you, nothing hiding the button you need.

Here's what I took from it.

**Design for where people actually learn.** If your study plan only works at a desk with two free hours, it won't survive a busy week.

Make your game fit a phone and ten minutes. A level a day, not a course a weekend.

---

## What to do today

Pick one module of a course you've started and stalled on.

Run the first prompt. Play the level with your notes closed.

Save the list of what you got wrong.

Tomorrow, run the second prompt. Then again in three days.

Don't chase the score. Chase the questions you miss. They're where the learning is.

I make AI and data easy for everyone, and the best way I know is to stop watching and start playing.

::button[Turn your learning into proof](issue:proof-over-certificates)

::card[guide:brief-claude-like-a-colleague]

Mojeed
