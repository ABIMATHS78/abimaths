"""Companions reaching out to their learners: a note when a learner comes back to the site, and an email when they've
been away.

Both come from the learner's own companion, the one they chose; a learner who hasn't chosen one hears from the one they
last talked to, else the starter companion whose expertise and interests best match the goals and interests they gave
at sign-up. Each message picks up something specific (their last conversation with the companion, what it remembers
of them, their goals), points to their next lesson (where they left off in a course, the next one, or a good first
lesson their plan opens) and ends with one easy question and three replies they can send with one tap.

Claude writes each one in the companion's voice, when the learner has agreed to AI and the site has Claude; otherwise
a plain note in the same shape is filled in. Either way the companion is kind and encouraging and nothing more: it
never guilts the learner about being away, says it missed them, flirts, claims feelings, or pretends to be human.
Writing one doesn't count against the learner's AI allowance.

- The note: GET /api/companion-note gives the learner's note for today, written when first asked for and again when
  they've chatted with the companion since (at most NOTES_PER_DAY a day). The site shows it once a visit.
- Emails: to learners who said yes to emails with news and offers and confirmed their address (or were brought over
  from the old site, where they agreed to its emails; see campaigns.AGREED), at the hour they chose
  for reminders, once they've been away AWAY_DAYS days: at most EMAILS_PER_WEEK a week, EMAIL_GAP_DAYS apart, never
  the day after another email from AI Every Time, and none after UNANSWERED in a row go unanswered until they're back.
  Each carries the one-click unsubscribe from news and offers.
- Replying: a reply from the note or an email opens the chat with the companion, with the companion's message saved
  into it first (POST /api/companion-notes/{id}/accept), so its answer follows on from what it asked.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formataddr, parseaddr
from urllib.parse import urlencode

import anthropic
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from app import auth, billing, campaigns, catalog, companions, db, digest, learning, llm, reminders, usage
from app.config import settings
from app.persona import Persona
from app.starter_companions import STARTERS

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
User = Depends(auth.current_user)

NOTES_PER_DAY = 3
AWAY_DAYS = 2
EMAILS_PER_WEEK = 2
EMAIL_GAP_DAYS = 3
UNANSWERED = 3
BATCH = 100  # emails a run, so a big send is spread out
RECENT_MESSAGES = 8
OTHER_EMAILS = ("nudge", "follow_up", "campaign")  # news and offers that a companion's email doesn't follow within a day

STYLE = """How to write it:
- Warm, kind and encouraging, in your own voice and style. Use the learner's first name.
- Be specific: pick up one real thing from your last conversation with them, or, if you haven't talked yet, from their goals and interests. Never invent things they said.
- Offer one concrete next step (the lesson below fits well) and end with one easy question.
- Never guilt them about being away, never say you missed them or have been waiting for them, never express romantic or personal feelings, never claim to be human, and never pressure them or invent urgency.
- Plain words, no markdown."""


class NoteDraft(BaseModel):
    bubbles: list[str] = Field(description="Exactly two short chat messages, each under 30 words. The first greets the "
                               "learner by first name and picks up one specific thing; the second offers the next step "
                               "and ends with one easy question.")
    replies: list[str] = Field(description="Exactly three replies the learner could tap, each 2 to 5 words, in their voice "
                               "(\"Yes, show me\", \"Quiz me first\").")


class EmailDraft(BaseModel):
    subject: str = Field(description="Under 60 characters, starting with the learner's first name, specific and curious, "
                         "not clickbait.")
    paragraphs: list[str] = Field(description="Two or three short paragraphs, under 120 words in all, without a greeting "
                                  "or sign-off: what you picked up on, and one idea that helps.")
    question: str = Field(description="One easy question for them, in a sentence or two.")
    replies: list[str] = Field(description="Exactly three answers to the question they could tap, each 2 to 5 words.")
    chat: str = Field(description="The same message as it would read in your chat with them: two or three sentences "
                      "ending with the question.")


# ------------------------------------------------------------------- who, and what to suggest


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", (text or "").lower()) if len(w) > 2} - {
        "and", "the", "for", "with", "how", "want", "learn", "learning", "about", "more", "into", "get", "use", "using",
        "build", "first", "new", "like", "love", "make", "work", "better", "become"}


# What learners write, in the words companions' expertise uses.
ALSO = {"analytics": {"data", "science", "business"}, "analyst": {"data", "science"}, "ml": {"machine", "learning"},
        "llm": {"language", "generative"}, "llms": {"language", "generative"}, "chatgpt": {"generative", "prompt"},
        "python": {"data", "science", "machine"}, "sql": {"data"}, "nlp": {"natural", "language"},
        "vision": {"computer"}, "robots": {"robotics"}, "ethics": {"responsible", "safety"}, "agents": {"agents", "generative"},
        "marketing": {"business", "generative"}, "startup": {"business"}, "doctor": {"healthcare"}, "health": {"healthcare"}}


def match_starter(user: dict) -> dict | None:
    """The starter companion closest to what the learner said they want to learn and enjoy: their goals against its
    expertise and tagline, their interests against its interests. Companions modelled on real people are left out."""
    goals, likes = _words(user.get("goals", "")), _words(user.get("interests", ""))
    goals |= {w for g in goals for w in ALSO.get(g, ())}

    def score(s) -> tuple:
        p = s.persona
        teaches = _words(" ".join(p.expertise) + " " + p.tagline)
        return (3 * len(goals & teaches) + 2 * len(likes & _words(" ".join(p.interests))), s.featured, s.followers)

    for s in sorted((s for s in STARTERS.values() if not s.real_person), key=score, reverse=True):
        if found := companions.starter(s.slug):
            return found
    return None


def companion_for(conn, user: dict) -> dict | None:
    """The companion who reaches out: the learner's own, else the one they last talked to, else the best match."""
    for cid in (user.get("primary_companion_id"),
                (conn.execute("SELECT companion_id FROM messages WHERE user_id = ? ORDER BY id DESC LIMIT 1",
                              (user["id"],)).fetchone() or [None])[0]):
        if cid:
            row = conn.execute("SELECT * FROM companions WHERE id = ?", (cid,)).fetchone()
            if row and not row["removed"] and companions.visible_to(db.row_to_companion(row), user["id"]):
                return db.row_to_companion(row)
    return match_starter(user)


def _lesson(c, m: int, n: int, label: str) -> dict:
    lesson = c.modules[m - 1].lessons[n - 1]
    return {"course": c.title, "slug": c.slug, "m": m, "n": n, "module": c.modules[m - 1].title, "title": lesson.title,
            "minutes": lesson.minutes, "label": label, "url": f"/courses/{c.slug}/module-{m}/lesson-{n}"}


def next_lesson(conn, user: dict, companion: dict) -> dict | None:
    """Where the learner is in a course: the lesson they started, else the one after the last they finished, if their
    plan opens it; else the first lesson they haven't finished of a course their companion teaches or that fits their
    goals (on the free plan, in a first module, which is free)."""
    cat = catalog.data()
    full = billing.unlocked(user, "courses")
    rows = conn.execute("SELECT lesson_id, status FROM lesson_progress WHERE user_id = ? AND lesson_id LIKE 'course-%' "
                        "ORDER BY updated_at DESC", (user["id"],)).fetchall()
    done = {r["lesson_id"] for r in rows if r["status"] == "completed"}
    for r in rows[:1]:
        place = cat.places.get(r["lesson_id"])
        if not place or not place.n:
            continue
        c, m, n = place.course, place.m, place.n
        if r["status"] == "started":
            return _lesson(c, m, n, "Pick up where you left off")
        m, n = (m, n + 1) if n < len(c.modules[m - 1].lessons) else (m + 1, 1)
        if m <= len(c.modules) and (full or m == 1):
            return _lesson(c, m, n, "Next up")
    goals = _words(user.get("goals", "")) | _words(user.get("interests", ""))
    goals |= {w for g in goals for w in ALSO.get(g, ())}

    def fit(c) -> tuple:
        return (companion["slug"] in c.instructors, len(goals & _words(" ".join([c.title, c.category, *c.skills]))),
                c.level == user.get("level"))

    for c in sorted(cat.courses, key=fit, reverse=True):
        for m in range(1, (len(c.modules) if full else 1) + 1):
            for n in range(1, len(c.modules[m - 1].lessons) + 1):
                if catalog.lesson_id(c.slug, m, n) not in done:
                    return _lesson(c, m, n, "A good place to start" if not rows else "Something new to try")
    return None


def _context(conn, user: dict, companion: dict) -> tuple[list[str], list[dict]]:
    memories = [r["fact"] for r in conn.execute("SELECT fact FROM memories WHERE user_id = ? AND companion_id = ? ORDER BY id",
                                                (user["id"], companion["id"]))]
    recent = [dict(r) for r in conn.execute(
        "SELECT role, content, created_at FROM messages WHERE user_id = ? AND companion_id = ? ORDER BY id DESC LIMIT ?",
        (user["id"], companion["id"], RECENT_MESSAGES))][::-1]
    return memories, recent


def _asked(recent: list[dict]) -> str:
    """The last thing the learner asked or said that's worth picking up: not a tapped reply like "Let's pick it up"."""
    return next((m["content"] for m in reversed(recent) if m["role"] == "user"
                 and (len(m["content"].strip()) >= 25 or "?" in m["content"])), "")


def _first(name: str) -> str:
    return (name or "").split(" ")[0] or "there"


def _transcript(persona: Persona, recent: list[dict]) -> str:
    if not recent:
        return "You haven't talked with them yet."
    lines = [f"{'Learner' if m['role'] == 'user' else persona.name}: {m['content'][:500]}" for m in recent]
    return "Your conversation so far, most recent last:\n" + "\n".join(lines)


def _lesson_text(lesson: dict | None) -> str:
    if not lesson:
        return ""
    return (f"A lesson to suggest ({lesson['label']}): {lesson['course']}, module {lesson['m']} ({lesson['module']}), "
            f"lesson {lesson['n']}: {lesson['title']}, {lesson['minutes']} minutes.")


def _system(persona: Persona, user: dict, memories: list[str]) -> list[dict]:
    return [{"type": "text", "text": llm.PLATFORM_RULES + "\n\n" + llm.persona_prompt(persona)},
            {"type": "text", "text": llm.learner_prompt(user, memories, None)}]


def _uses_claude(user: dict) -> bool:
    return not settings.offline and usage.agreed(user) and llm.account_problem is None


def _clean(items: list[str], n: int, most: int) -> list[str]:
    return [re.sub(r"\s+", " ", s).strip()[:most] for s in items if s and s.strip()][:n]


# ----------------------------------------------------------------------- the note


def _note_template(user: dict, persona: Persona, recent: list[dict], lesson: dict | None) -> NoteDraft:
    me, them = _first(persona.name), _first(user["display_name"])
    asked = _asked(recent)
    if asked:
        excerpt = re.sub(r"\s+", " ", asked).strip()
        excerpt = excerpt if len(excerpt) <= 90 else excerpt[:87].rsplit(" ", 1)[0] + "…"
        return NoteDraft(bubbles=[f"Hi {them}! Last time you asked me: “{excerpt}”",
                                  "Want to pick up where we left off, or try something new?"],
                         replies=["Let's pick it up", "Quiz me on it", "Something new"])
    topic = (user.get("goals") or "").strip().rstrip(".") or (lesson["course"] if lesson else persona.expertise[0])
    return NoteDraft(bubbles=[f"Hi {them}! I'm {me}, and I teach {' and '.join(persona.expertise[:2]) or 'AI'}.",
                              f"Want a quick first lesson on {topic[:80]}?"],
                     replies=["Yes, let's start", "What can you teach me?", "Not sure yet"])


async def _write_note(user: dict, persona: Persona, memories: list[str], recent: list[dict], lesson: dict | None) -> NoteDraft:
    if _uses_claude(user):
        prompt = (f"{_transcript(persona, recent)}\n\n{_lesson_text(lesson)}\n\n"
                  f"{user['display_name']} has just opened AI Every Time. Write the short note that pops up from you, "
                  "to start your next conversation.\n\n" + STYLE)
        try:
            draft = await llm.ask(NoteDraft, "low", max_tokens=1500, system=_system(persona, user, memories),
                                  messages=[{"role": "user", "content": prompt}])
            if draft and len(_clean(draft.bubbles, 2, 280)) == 2 and len(_clean(draft.replies, 3, 40)) == 3:
                return NoteDraft(bubbles=_clean(draft.bubbles, 2, 280), replies=_clean(draft.replies, 3, 40))
        except anthropic.APIError as e:
            if not llm.note_account_problem(e):
                log.exception("companion note for user %s failed", user["id"])
    return _note_template(user, persona, recent, lesson)


def _stored(row) -> dict:
    return {"id": row["id"], "companion_id": row["companion_id"], **json.loads(row["body"])}


async def note_for(user: dict) -> dict | None:
    """Today's note for the learner, written now if there isn't one, or if they've chatted with its companion since."""
    today = learning.local_now(user).date().isoformat()
    with db.connect() as conn:
        companion = companion_for(conn, user)
        if companion is None:
            return None
        rows = conn.execute("SELECT * FROM companion_notes WHERE user_id = ? AND kind = 'note' AND day = ? ORDER BY id DESC",
                            (user["id"], today)).fetchall()
        upto = conn.execute("SELECT COALESCE(MAX(id), 0) FROM messages WHERE user_id = ? AND companion_id = ?",
                            (user["id"], companion["id"])).fetchone()[0]
        if rows and rows[0]["companion_id"] == companion["id"] and json.loads(rows[0]["body"]).get("upto") == upto:
            return _stored(rows[0])
        if len(rows) >= NOTES_PER_DAY:
            return _stored(rows[0]) if rows[0]["companion_id"] == companion["id"] else None
        memories, recent = _context(conn, user, companion)
        lesson = next_lesson(conn, user, companion)
    persona = Persona.model_validate(companion["persona"])
    draft = await _write_note(user, persona, memories, recent, lesson)
    body = {"bubbles": draft.bubbles, "replies": draft.replies, "lesson": lesson, "upto": upto}  # the chat as it was
    with db.connect() as conn:
        cur = conn.execute("INSERT INTO companion_notes (user_id, companion_id, kind, day, body, created_at) "
                           "VALUES (?, ?, 'note', ?, ?, ?)", (user["id"], companion["id"], today, json.dumps(body), db.now()))
        return {"id": cur.lastrowid, "companion_id": companion["id"], **body}


@router.get("/companion-note")
async def companion_note(user: dict = User):
    """The note from the learner's companion that pops up once a visit: two short messages, three replies to tap and
    the companion to show. 204 when there's no companion to write it."""
    note = await note_for(user)
    if note is None:
        return Response(status_code=204)
    c = companions.get(note["companion_id"])
    return {"id": note["id"], "bubbles": note["bubbles"], "replies": note["replies"], "lesson": note.get("lesson"),
            "companion": {"id": c["id"], "slug": c["slug"], "updated_at": c["updated_at"],
                          "persona": {"name": c["persona"]["name"]}}}


@router.post("/companion-notes/{note_id}/accept")
def accept(note_id: int, user: dict = User):
    """The learner replied to a note or an email: its message goes into their chat with the companion (once), so the
    reply they send next follows on from it."""
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM companion_notes WHERE id = ? AND user_id = ?", (note_id, user["id"])).fetchone()
        if row is None:
            raise HTTPException(404, "Not found")
        if row["accepted_at"] is None:
            body = json.loads(row["body"])
            for text in body.get("bubbles") or [body.get("chat", "")]:
                if text:
                    conn.execute("INSERT INTO messages (user_id, companion_id, role, content, created_at) "
                                 "VALUES (?, ?, 'assistant', ?, ?)", (user["id"], row["companion_id"], text, db.now()))
            conn.execute("UPDATE companion_notes SET accepted_at = ? WHERE id = ?", (db.now(), note_id))
        slug = conn.execute("SELECT slug FROM companions WHERE id = ?", (row["companion_id"],)).fetchone()[0]
    return {"companion": {"id": row["companion_id"], "slug": slug}}


# ----------------------------------------------------------------------- emails


def _email_template(user: dict, persona: Persona, recent: list[dict], lesson: dict | None) -> EmailDraft:
    me, them = _first(persona.name), _first(user["display_name"])
    asked = _asked(recent)
    if asked:
        excerpt = re.sub(r"\s+", " ", asked).strip()
        excerpt = excerpt if len(excerpt) <= 120 else excerpt[:117].rsplit(" ", 1)[0] + "…"
        opening = f"Last time we talked, you asked me: “{excerpt}” I've been thinking about where we could take it next."
        question, replies = "Shall we pick it up from there, or try something new?", ["Let's pick it up", "Quiz me on it", "Something new"]
    else:
        goal = (user.get("goals") or "").strip().rstrip(".")
        opening = (f"I'm {me}, one of the AI Learning Companions on AI Every Time. I teach "
                   f"{' and '.join(persona.expertise[:2]) or 'AI'}" + (f", and you told us you'd like to {goal[:1].lower() + goal[1:]}." if goal else "."))
        question, replies = "What would you like to get out of it first?", ["Explain the basics", "Give me a project", "Surprise me"]
    paragraphs = [opening]
    if lesson:
        paragraphs.append(f"{lesson['label']}: “{lesson['title']}” in {lesson['course']}. It takes about {lesson['minutes']} minutes, "
                          "and I'm here for any question along the way.")
    subject = f"{them}, shall we pick up where we left off?" if asked else f"{them}, a quick first lesson with {me}?"
    return EmailDraft(subject=subject[:78], paragraphs=paragraphs, question=question, replies=replies,
                      chat=f"{paragraphs[0]} {question}")


async def _write_email(user: dict, persona: Persona, memories: list[str], recent: list[dict], lesson: dict | None) -> EmailDraft:
    if _uses_claude(user):
        prompt = (f"{_transcript(persona, recent)}\n\n{_lesson_text(lesson)}\n\n"
                  f"{user['display_name']} hasn't been on AI Every Time for a few days. Write them a short email from you "
                  "that makes them want to come back and keep learning with you.\n\n" + STYLE)
        try:
            d = await llm.ask(EmailDraft, "low", max_tokens=2500, system=_system(persona, user, memories),
                              messages=[{"role": "user", "content": prompt}])
            if d and d.subject.strip() and _clean(d.paragraphs, 3, 900) and len(_clean(d.replies, 3, 40)) == 3:
                return EmailDraft(subject=re.sub(r"[\r\n]+", " ", d.subject).strip()[:78], paragraphs=_clean(d.paragraphs, 3, 900),
                                  question=d.question.strip()[:400], replies=_clean(d.replies, 3, 40), chat=d.chat.strip()[:900])
        except anthropic.APIError as e:
            if not llm.note_account_problem(e):
                log.exception("companion email for user %s failed", user["id"])
    return _email_template(user, persona, recent, lesson)


def _link(page: str, campaign: str, **params) -> str:
    query = urlencode({**params, "utm_source": "email", "utm_medium": "email", "utm_campaign": campaign})
    return f"{settings.public_url}{page}?{query}"


def compose(user: dict, companion: dict, draft: EmailDraft, lesson: dict | None, note_id: int, token: str) -> EmailMessage:
    """The email, from the companion: its photo and name, the message, the lesson, the question with replies to tap,
    and a button to the chat; the reason it came and a one-click unsubscribe from news and offers at the foot."""
    persona = Persona.model_validate(companion["persona"])
    name, me, them = persona.name, _first(persona.name), _first(user["display_name"])
    msg = EmailMessage()
    msg["Subject"] = draft.subject
    msg["From"] = formataddr((f"{me} from AI Every Time", parseaddr(settings.mail_from)[1] or settings.mail_from))
    msg["To"] = user["email"]
    stop = f"{settings.public_url}/api/email/unsubscribe?token={token}&list=news"
    msg["List-Unsubscribe"] = f"<{stop}>"
    msg["List-Unsubscribe-Post"] = "List-Unsubscribe=One-Click"
    chat = f"/companions/{companion['slug']}"
    reply_links = [(r, _link(chat, "companion-email", note=note_id, draft=r)) for r in draft.replies]
    chat_link = _link(chat, "companion-email", note=note_id)
    lesson_link = _link(lesson["url"], "companion-email") if lesson else ""
    role = "Your AI Learning Companion" if user.get("primary_companion_id") == companion["id"] else "AI Learning Companion"
    reason = campaigns.why_news(user).removeprefix("You get this because ").rstrip(".")
    why = f"{name} is an AI Learning Companion. You get this because {reason}, at most {EMAILS_PER_WEEK} a week from your companion."
    paragraphs = [*draft.paragraphs, *([campaigns.MOVED] if campaigns.not_here_yet(user) else [])]
    text = [f"Hi {them},", *paragraphs]
    if lesson:
        text.append(f"{lesson['label']}: {lesson['course']}, module {lesson['m']}: {lesson['title']} ({lesson['minutes']} min). {lesson_link}")
    text += [draft.question, *(f"{r}: {u}" for r, u in reply_links), f"Chat with {me}: {chat_link}",
             f"{persona.writing_style.signature_phrase}\n{name}, {role} on AI Every Time" if persona.writing_style.signature_phrase
             else f"{name}, {role} on AI Every Time", f"{why} Stop these emails: {stop}"]
    msg.set_content("\n\n".join(text) + "\n")

    e = html.escape
    photo = (f"{settings.public_url}/api/companions/{companion['id']}/avatar" if companions.public(companion)
             else f"{settings.public_url}/static/icons/icon-192.png")
    card = (f'<div style="margin:22px 0;padding:18px;border:1px solid #e3e0ef;border-radius:16px;background:#fbfaff">'
            f'<div style="font-size:11px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#5b4cdb">{e(lesson["label"])}</div>'
            f'<div style="margin-top:6px;font-size:18px;font-weight:800;line-height:1.25">{e(lesson["course"])}</div>'
            f'<div style="margin-top:4px;font-size:14px;color:#6a6780">Module {lesson["m"]}, {e(lesson["module"])} · '
            f'Lesson {lesson["n"]}: {e(lesson["title"])} · {lesson["minutes"]} min</div>'
            f'<a href="{e(lesson_link)}" style="display:inline-block;margin-top:12px;padding:9px 16px;border-radius:999px;'
            f'background:#1d1b2c;color:#fff;font-size:14px;font-weight:700;text-decoration:none">Start the lesson</a></div>'
            if lesson else "")
    chips = "".join(f'<a href="{e(u)}" style="display:inline-block;margin:0 8px 8px 0;padding:9px 14px;border:1.5px solid #cfc8f5;'
                    f'border-radius:999px;color:#4a3cc9;font-size:14px;font-weight:700;text-decoration:none">{e(r)}</a>'
                    for r, u in reply_links)
    sign = e(persona.writing_style.signature_phrase or "")
    msg.add_alternative(
        '<div style="font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;color:#1d1b2c;max-width:560px;margin:0 auto;padding:24px">'
        '<table role="presentation" cellpadding="0" cellspacing="0" width="100%" style="border-radius:16px;background:#f1efff"><tr>'
        f'<td style="padding:16px;width:64px"><img src="{e(photo)}" width="60" height="60" alt="{e(name)}" '
        'style="border-radius:50%;object-fit:cover;border:3px solid #fff;display:block"></td>'
        f'<td style="padding:16px 16px 16px 0"><div style="font-size:17px;font-weight:700">{e(name)}</div>'
        f'<div style="font-size:13px;color:#6a6780">{e(role)}</div></td>'
        f'<td style="padding:16px;text-align:right"><img src="{settings.public_url}/static/icons/icon-192.png" width="36" height="36" alt="AI Every Time"></td>'
        '</tr></table>'
        f"<p>Hi {e(them)},</p>" + "".join(f"<p>{e(p)}</p>" for p in paragraphs) + card +
        f'<p style="font-weight:600">{e(draft.question)}</p>'
        f'<div style="font-size:13px;color:#6a6780">Reply with one tap:</div><div style="margin:8px 0 18px">{chips}</div>'
        f'<a href="{e(chat_link)}" style="display:inline-block;padding:14px 24px;border-radius:999px;background:#6d4aff;'
        f'background-image:linear-gradient(135deg,#e11d74,#6d4aff);color:#fff;font-size:16px;font-weight:800;text-decoration:none">'
        f'Chat with {e(me)} &rarr;</a>'
        f'<div style="margin-top:26px;padding-top:18px;border-top:1px solid #eee;color:#6a6780;font-size:14px">'
        + (f'<i style="display:block;color:#1d1b2c;margin-bottom:8px">{sign}</i>' if sign else "") +
        f'<b style="color:#1d1b2c">{e(name)}</b><br>{e(role)} on AI Every Time</div>'
        f'<p style="margin-top:26px;font-size:12px;color:#888">{e(why)} '
        f'<a href="{e(stop)}" style="color:#888">Stop these emails</a> · '
        f'<a href="{e(_link("/companions", "companion-email"))}" style="color:#888">Change your companion</a></p></div>',
        subtype="html")
    return msg


def due_emails(now: datetime | None = None) -> list[dict]:
    """Learners who should hear from their companion now (see the module's note on when)."""
    now = now or datetime.now(timezone.utc)
    week, gap, day = ((now - timedelta(days=d)).isoformat(timespec="seconds") for d in (7, EMAIL_GAP_DAYS, 1))
    out = []
    with db.connect() as conn:
        rows = conn.execute(
            f"SELECT u.*, (SELECT MAX(day) FROM activity a WHERE a.user_id = u.id) AS last_active, "
            "(SELECT COUNT(*) FROM email_log e WHERE e.user_id = u.id AND e.kind = 'companion' AND e.failed = 0 AND e.sent_at > ?) AS this_week, "
            "(SELECT MAX(sent_at) FROM email_log e WHERE e.user_id = u.id AND e.kind = 'companion' AND e.failed = 0) AS last_sent, "
            f"(SELECT MAX(sent_at) FROM email_log e WHERE e.user_id = u.id AND e.kind IN ({','.join('?' * len(OTHER_EMAILS))})) AS other_sent "
            f"FROM users u WHERE {campaigns.AGREED}", (week, *OTHER_EMAILS)).fetchall()
        for r in rows:
            u = dict(r)
            local = learning.local_now(u, now)
            away_since = u["last_active"] or u["created_at"][:10]
            if (local.hour < reminders.reminder_hour(u) or (local.date() - datetime.fromisoformat(away_since[:10]).date()).days < AWAY_DAYS
                    or u["this_week"] >= EMAILS_PER_WEEK or (u["last_sent"] and u["last_sent"] > gap)
                    or (u["other_sent"] and u["other_sent"] > day)):
                continue
            unanswered = conn.execute("SELECT COUNT(*) FROM email_log WHERE user_id = ? AND kind = 'companion' AND failed = 0 "
                                      "AND sent_at > ?", (u["id"], away_since)).fetchone()[0]
            if unanswered >= UNANSWERED:
                continue
            u["local_day"] = local.date().isoformat()
            out.append(u)
            if len(out) >= BATCH:
                break
    return out


async def send_emails(now: datetime | None = None) -> int:
    """Write and send the companion emails that are due. Each is noted in email_log before it's written, so it goes
    once even across restarts."""
    if not digest.email_available():
        return 0
    sent = 0
    for user in due_emails(now):
        with db.connect() as conn:
            log_id = campaigns._claim(conn, user["id"], "companion", user["local_day"])
            if log_id is None:
                continue
            conn.commit()
            companion = companion_for(conn, user)
            if companion is None:
                conn.execute("UPDATE email_log SET failed = 1 WHERE id = ?", (log_id,))
                continue
            memories, recent = _context(conn, user, companion)
            lesson = next_lesson(conn, user, companion)
            token = digest.ensure_token(conn, user["id"])
        persona = Persona.model_validate(companion["persona"])
        draft = await _write_email(user, persona, memories, recent, lesson)
        with db.connect() as conn:
            note_id = conn.execute("INSERT INTO companion_notes (user_id, companion_id, kind, day, body, created_at) "
                                   "VALUES (?, ?, 'email', ?, ?, ?)", (user["id"], companion["id"], user["local_day"],
                                   json.dumps({"chat": draft.chat, "subject": draft.subject}), db.now())).lastrowid
        try:
            msg = compose(user, companion, draft, lesson, note_id, token)
        except ValueError:  # an address or header an email can't carry
            log.warning("couldn't make a companion email for user %s", user["id"])
            with db.connect() as conn:
                conn.execute("UPDATE email_log SET failed = 1 WHERE id = ?", (log_id,))
            continue
        sent += await asyncio.to_thread(campaigns._send, msg, log_id, user["id"])
    return sent


async def loop() -> None:
    """Every quarter of an hour, the companion emails that are due."""
    while True:
        try:
            await send_emails()
        except Exception:
            log.exception("companion email run failed")
        await asyncio.sleep(campaigns.CHECK_EVERY_SECONDS)
