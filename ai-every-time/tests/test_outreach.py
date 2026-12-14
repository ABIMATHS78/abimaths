"""Companions reaching out (app/outreach.py): the note that pops up when a learner comes back, replying to it, and the
emails a learner's companion sends when they've been away."""
import asyncio
from datetime import datetime, timedelta, timezone

from tests.test_app import signup
from tests.test_starters import by_slug


def me(client) -> dict:
    return client.get("/api/me").json()


def chat(user_id: int, companion_id: int, *lines: tuple[str, str]) -> None:
    from app import db

    with db.connect() as conn:
        for role, text in lines:
            conn.execute("INSERT INTO messages (user_id, companion_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                         (user_id, companion_id, role, text, db.now()))


def test_the_note_picks_up_the_last_chat_and_waits_until_there_is_more(client):
    signup(client)
    kwame = by_slug(client, "kwame-asante")
    assert client.post(f"/api/companions/{kwame['id']}/primary").status_code == 204
    uid = me(client)["id"]
    chat(uid, kwame["id"], ("user", "Why does my house price model score 98% in training but fail on new houses?"),
         ("assistant", "That sounds like overfitting."))
    note = client.get("/api/companion-note").json()
    assert note["companion"]["slug"] == "kwame-asante" and note["companion"]["persona"]["name"] == "Kwame Asante"
    assert len(note["bubbles"]) == 2 and "house price model" in note["bubbles"][0] and note["bubbles"][0].startswith("Hi Ada")
    assert len(note["replies"]) == 3 and note["lesson"]["url"].startswith("/courses/")
    assert client.get("/api/companion-note").json()["id"] == note["id"]  # the same one all day
    chat(uid, kwame["id"], ("user", "What is cross-validation?"), ("user", "Let's pick it up"))
    again = client.get("/api/companion-note").json()
    assert again["id"] != note["id"]  # they talked since: a new one
    assert "cross-validation" in again["bubbles"][0]  # what they asked, not the reply they tapped


def test_replying_puts_the_note_into_the_chat_once(client):
    signup(client)
    kwame = by_slug(client, "kwame-asante")
    client.post(f"/api/companions/{kwame['id']}/primary")
    note = client.get("/api/companion-note").json()
    for _ in range(2):
        r = client.post(f"/api/companion-notes/{note['id']}/accept")
        assert r.status_code == 200 and r.json()["companion"]["slug"] == "kwame-asante"
    messages = client.get(f"/api/companions/{kwame['id']}/messages").json()
    assert [m["content"] for m in messages] == note["bubbles"] and {m["role"] for m in messages} == {"assistant"}
    client.post("/api/auth/logout")
    signup(client, email="kofi@example.com", name="Kofi")
    assert client.post(f"/api/companion-notes/{note['id']}/accept").status_code == 404  # only theirs


def test_without_a_companion_the_best_match_for_their_goals_writes(client):
    from app import db, outreach

    client.post("/api/auth/signup", json={"email": "ada@example.com", "password": "correct horse", "display_name": "Ada",
                                          "goals": "Get into computer vision", "interests": "kayaking", "ai_consent": True})
    user = me(client)
    with db.connect() as conn:
        row = dict(conn.execute("SELECT * FROM users WHERE id = ?", (user["id"],)).fetchone())
        companion = outreach.companion_for(conn, row)
    assert "Computer Vision" in companion["persona"]["expertise"] and not companion["real_person"]
    note = client.get("/api/companion-note").json()
    assert note["companion"]["id"] == companion["id"] and "Computer Vision" in note["bubbles"][0]


def _email_ready(client, monkeypatch):
    """Ada, who said yes to emails, confirmed her address, chose Kwame and was last here five days ago; and an email
    server that keeps what it's given."""
    from app import db, digest
    from app.config import settings

    monkeypatch.setattr(settings, "smtp_host", "smtp.example.com")
    monkeypatch.setattr(settings, "mail_from", "AI Every Time <hello@aieverytime.example>")
    sent = []
    monkeypatch.setattr(digest, "send", sent.append)
    signup(client)
    sent.clear()  # the email confirming her address
    kwame = by_slug(client, "kwame-asante")
    client.post(f"/api/companions/{kwame['id']}/primary")
    uid = me(client)["id"]
    chat(uid, kwame["id"], ("user", "How do I stop my model overfitting?"), ("assistant", "Let's look at your data split."))
    away = (datetime.now(timezone.utc) - timedelta(days=5)).date().isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE users SET marketing_emails = 1, email_confirmed_at = ?, reminder_hour = 0, timezone = 'UTC' "
                     "WHERE id = ?", (db.now(), uid))
        conn.execute("DELETE FROM activity WHERE user_id = ?", (uid,))
        conn.execute("INSERT INTO activity (user_id, day) VALUES (?, ?)", (uid, away))
    return uid, kwame, sent


def test_a_companion_email_comes_from_the_companion_with_a_lesson_and_replies_to_tap(client, monkeypatch):
    from app import outreach

    uid, kwame, sent = _email_ready(client, monkeypatch)
    assert asyncio.run(outreach.send_emails()) == 1
    (msg,) = sent
    assert msg["From"] == "Kwame from AI Every Time <hello@aieverytime.example>" and msg["Subject"].startswith("Ada")
    assert msg["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click" and "list=news" in msg["List-Unsubscribe"]
    page = msg.get_body(("html",)).get_content()
    assert "Kwame Asante" in page and "Your AI Learning Companion" in page and "Reply with one tap" in page
    assert "Start the lesson" in page and "/courses/" in page and "overfitting" in page
    assert "Sankofa" in page  # his signature
    assert "is an AI Learning Companion" in page and "Stop these emails" in page
    # A reply tapped in it opens the chat with the email's message saved there first.
    note_id = int(page.split("note=")[1].split("&")[0])
    client.post(f"/api/companion-notes/{note_id}/accept")
    assert client.get(f"/api/companions/{kwame['id']}/messages").json()[-1]["role"] == "assistant"
    assert asyncio.run(outreach.send_emails()) == 0  # one a day at most


def test_companion_emails_keep_to_the_limits(client, monkeypatch):
    from app import db, outreach

    uid, kwame, sent = _email_ready(client, monkeypatch)
    ago = lambda **kw: (datetime.now(timezone.utc) - timedelta(**kw)).isoformat(timespec="seconds")  # noqa: E731

    def log(*rows):
        with db.connect() as conn:
            conn.execute("DELETE FROM email_log WHERE user_id = ?", (uid,))
            for i, (kind, when) in enumerate(rows):
                conn.execute("INSERT INTO email_log (user_id, kind, key, sent_at) VALUES (?, ?, ?, ?)", (uid, kind, f"k{i}", when))

    log(("companion", ago(days=4)))
    assert asyncio.run(outreach.send_emails()) == 1  # the second this week, three days or more after the first
    log(("companion", ago(days=2)))
    assert asyncio.run(outreach.send_emails()) == 0  # too soon after the last
    log(("companion", ago(days=6)), ("companion", ago(days=3)))
    assert asyncio.run(outreach.send_emails()) == 0  # two this week already
    log(("companion", ago(days=4, hours=1)), ("companion", ago(days=4, hours=2)), ("companion", ago(days=4, hours=3)))
    assert asyncio.run(outreach.send_emails()) == 0  # three unanswered since they were last here
    log(("nudge", ago(hours=3)))
    assert asyncio.run(outreach.send_emails()) == 0  # another email from AI Every Time today
    log()
    with db.connect() as conn:
        conn.execute("INSERT OR IGNORE INTO activity (user_id, day) VALUES (?, ?)", (uid, datetime.now(timezone.utc).date().isoformat()))
    assert asyncio.run(outreach.send_emails()) == 0  # here today: no need
    with db.connect() as conn:
        conn.execute("DELETE FROM activity WHERE user_id = ? AND day = ?", (uid, datetime.now(timezone.utc).date().isoformat()))
        conn.execute("UPDATE users SET marketing_emails = 0 WHERE id = ?", (uid,))
    assert asyncio.run(outreach.send_emails()) == 0  # only to learners who said yes
    with db.connect() as conn:
        conn.execute("UPDATE users SET marketing_emails = 1 WHERE id = ?", (uid,))
    assert asyncio.run(outreach.send_emails()) == 1 and len(sent) == 2


def test_claude_writes_the_note_in_the_companions_voice_with_the_rules(client, monkeypatch):
    from app import llm, outreach
    from app.config import settings

    signup(client)
    kwame = by_slug(client, "kwame-asante")
    client.post(f"/api/companions/{kwame['id']}/primary")
    chat(me(client)["id"], kwame["id"], ("user", "Can you explain gradient descent?"))
    asked = {}

    async def ask(schema, effort, **request):
        asked.update(request, schema=schema)
        return schema(bubbles=["Ada! How did the learning-rate experiment go?", "Want a two-minute way to pick a good one?"],
                      replies=["Yes, show me", "Quiz me first", "Something new"])

    monkeypatch.setattr(settings, "offline", False)
    monkeypatch.setattr(llm, "ask", ask)
    note = client.get("/api/companion-note").json()
    assert note["bubbles"][0] == "Ada! How did the learning-rate experiment go?" and asked["schema"] is outreach.NoteDraft
    system = " ".join(part["text"] for part in asked["system"])
    prompt = asked["messages"][0]["content"]
    assert "Kwame Asante" in system and "Sankofa" in system and "gradient descent" in prompt
    assert "never say you missed them" in prompt and "never claim to be human" in prompt and "never pressure" in prompt
