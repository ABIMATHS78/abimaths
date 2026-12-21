"""The Staff pages' detail, for admins: everything about one person (their account, plan and payments, learning,
game, AI use, community and a timeline of what they've done), every learner's conversations with companions and the
messages in them, the learners who chose a plan and didn't finish paying, and the people behind each number on the
Analytics and AI usage tabs.

Learners are told on the privacy page that admins can read their chats and see what they do here, and that each look
is recorded: opening a person's page or a conversation goes in the decision log (once in half an hour per admin, person
and conversation), naming the person by number, never what they wrote. Conversations open only for an admin signed in
on the site, never with a staff token, so what learners wrote doesn't end up in a tool's hands.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response

from app import auth, billing, catalog, curriculum, db, game, insights, plans, staff, usage
from app.config import settings

router = APIRouter(prefix="/api/staff")
Admin = Depends(auth.require("admin"))
VIEW_LOGGED_FOR = timedelta(minutes=30)  # another look within this isn't logged again
TIMELINE_PAGE = 120
CHAT_PAGE = 200


def signed_in_admin(user: dict = Admin) -> dict:
    """An admin signed in on the site: what learners wrote to companions isn't for staff tokens."""
    if "staff_token_id" in user:
        raise HTTPException(403, "Conversations open only on the Staff pages, signed in, not with a staff token")
    return user


def _since(days: int | None) -> str | None:
    if not days:
        return None
    return (datetime.now(timezone.utc).date() - timedelta(days=days - 1)).isoformat() + "T00:00:00+00:00"


def _viewed(conn, staff_id: int, user_id: int, action: str, note: str) -> None:
    """A look at a learner's details or conversation, for the decision log, unless the same admin logged the same
    look in the last half hour."""
    recent = (datetime.now(timezone.utc) - VIEW_LOGGED_FOR).isoformat(timespec="seconds")
    if conn.execute("SELECT 1 FROM moderation_log WHERE staff_id = ? AND target_type = 'user' AND target_id = ? AND action = ? "
                    "AND (note = ? OR note LIKE ?) AND created_at > ?",
                    (staff_id, user_id, action, note, f"{note} · via token%", recent)).fetchone():
        return
    staff.log(conn, staff_id, "user", user_id, action, note)


def _person_or_404(conn, user_id: int) -> dict:
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "There's no such person: their account may have been deleted")
    return dict(row)


def _companion_names(conn, ids) -> dict[int, dict]:
    ids = sorted({i for i in ids if i})
    if not ids:
        return {}
    return {r["id"]: {"id": r["id"], "slug": r["slug"], "name": r["name"] or "A companion", "flag": r["flag"] or "",
                      "starter": bool(r["is_starter"]), "owner_id": r["owner_id"]}
            for r in conn.execute("SELECT id, slug, is_starter, owner_id, json_extract(persona, '$.name') AS name, "
                                  f"json_extract(persona, '$.flag') AS flag FROM companions WHERE id IN ({','.join('?' * len(ids))})",
                                  ids)}


def lesson_name(lesson_id: str, custom: dict[int, dict] | None = None) -> dict:
    """A lesson's title and where it's from (a course and module, a learning path, or the learner's own path)."""
    if lesson_id.startswith("course-"):
        found = catalog.find_lesson(lesson_id)
        place = catalog.place(lesson_id)
        if found:
            where = f"{place.course.title}, module {place.m}" if place and place.m else found[0].title
            return {"title": found[1].title, "where": where, "course": place.course.slug if place else None}
    elif lesson_id.startswith("custom-"):
        number, _, n = lesson_id[7:].partition("-")
        data = (custom or {}).get(int(number)) if number.isdigit() else None
        if data and n.isdigit() and 0 < int(n) <= len(data.get("lessons", [])):
            return {"title": data["lessons"][int(n) - 1]["title"], "where": f"Their path “{data.get('title', '')}”", "course": None}
        return {"title": "A lesson of their own path", "where": "Their own path", "course": None}
    elif found := curriculum.find_lesson(lesson_id):
        return {"title": found[1].title, "where": found[0].title, "course": None}
    return {"title": lesson_id, "where": "", "course": None}


def _course_title(slug: str) -> str:
    c = catalog.course(slug)
    return c.title if c else slug


def _game_item(item: str) -> str:
    """What a game point was for, in words: '<course>:<module>:<kind>:<n>' or 'daily:<day>'."""
    parts = item.split(":")
    if parts[0] == "daily":
        return "Daily question"
    if len(parts) >= 3:
        kind = {"flash": "flashcard", "right": "quiz block", "try": "quiz block (tried)", "myth": "myth busted",
                "spark": "sparks", "boss": "module-quiz question", "clear": "cleared the level"}.get(parts[2], parts[2])
        return f"{_course_title(parts[0])} · level {parts[1]} · {kind}"
    return item


EMAIL_KINDS = {"follow_up": "a reminder to finish checking out", "nudge": "a weekly email for the free plan",
               "campaign": "an email from staff to everyone on a plan", "companion": "an email from their companion"}


def _cost(rows) -> float:
    total = 0.0
    for r in rows:
        dollars = insights.cost(r["model"], r["input_tokens"], r["output_tokens"], r["cache_read_tokens"], r["cache_write_tokens"])
        total += dollars or 0
    return round(total, 6)


def _streak(days: list[str]) -> tuple[int, int]:
    """The current run of study days (ending today or yesterday, UTC) and the longest run."""
    if not days:
        return 0, 0
    as_dates = sorted({datetime.fromisoformat(d).date() for d in days})
    longest = run = 1
    for a, b in zip(as_dates, as_dates[1:]):
        run = run + 1 if (b - a).days == 1 else 1
        longest = max(longest, run)
    today = datetime.now(timezone.utc).date()
    current = 0
    if (today - as_dates[-1]).days <= 1:
        current = 1
        for a, b in zip(reversed(as_dates[:-1]), reversed(as_dates)):
            if (b - a).days != 1:
                break
            current += 1
    return current, longest


# ----------------------------------------------------------------- a person


@router.get("/people/{user_id}")
def person(user_id: int, user: dict = Admin):
    """Everything about one person, as the Staff pages show it. The look is in the decision log."""
    with db.connect() as conn:
        u = _person_or_404(conn, user_id)
        _viewed(conn, user["id"], user_id, "view:person", "")

        def rows(sql: str, *args) -> list[dict]:
            return [dict(r) for r in conn.execute(sql, (user_id, *args))]

        def one(sql: str, *args):
            return conn.execute(sql, (user_id, *args)).fetchone()[0]

        sub = dict(conn.execute("SELECT * FROM subscriptions WHERE user_id = ?", (user_id,)).fetchone() or {}) or None
        custom = {r["id"]: json.loads(r["data"]) | {"status": r["status"], "created_at": r["created_at"],
                                                     "submitted_at": r["submitted_at"], "reviewed_at": r["reviewed_at"],
                                                     "review_note": r["review_note"]}
                  for r in conn.execute("SELECT * FROM custom_paths WHERE user_id = ? ORDER BY id", (user_id,))}
        study_days = [r["day"] for r in conn.execute("SELECT day FROM activity WHERE user_id = ? ORDER BY day", (user_id,))]
        threads = rows("SELECT companion_id, COUNT(*) AS messages, SUM(role = 'user') AS from_them, MIN(created_at) AS first_at, "
                       "MAX(created_at) AS last_at FROM messages WHERE user_id = ? GROUP BY companion_id ORDER BY last_at DESC")
        memories = {r["companion_id"]: r["n"] for r in conn.execute(
            "SELECT companion_id, COUNT(*) AS n FROM memories WHERE user_id = ? GROUP BY companion_id", (user_id,))}
        designed = rows("SELECT c.id, c.slug, json_extract(c.persona, '$.name') AS name, json_extract(c.persona, '$.flag') AS flag, "
                        "c.is_public, c.hidden, c.removed, c.created_at, c.published_at, "
                        "(SELECT COUNT(*) FROM follows f WHERE f.companion_id = c.id) AS followers, "
                        "(SELECT COUNT(*) FROM posts p WHERE p.companion_id = c.id) AS posts, "
                        "(SELECT COUNT(*) FROM reports r WHERE r.companion_id = c.id) AS reports "
                        "FROM companions c WHERE c.owner_id = ? ORDER BY c.id")
        follows = rows("SELECT f.companion_id, f.created_at FROM follows f WHERE f.user_id = ? ORDER BY f.created_at DESC")
        assessments = rows("SELECT id, kind, title, source_type, source_ref, score, total, time_limit_minutes, created_at, submitted_at, "
                           "companion_id FROM assessments WHERE user_id = ? ORDER BY id DESC")
        decks = [dict(r) for r in conn.execute(
            "SELECT d.id, d.title, d.source_type, d.source_ref, d.created_at, COUNT(c.id) AS cards, "
            "COALESCE(SUM(c.reviews), 0) AS reviews, COALESCE(SUM(c.lapses), 0) AS lapses, "
            "COALESCE(SUM(c.due_at <= ?), 0) AS due, COALESCE(SUM(c.box >= 4), 0) AS learned FROM decks d "
            "LEFT JOIN cards c ON c.deck_id = d.id WHERE d.user_id = ? GROUP BY d.id ORDER BY d.id DESC", (db.now(), user_id))]
        lessons = rows("SELECT lesson_id, status, updated_at FROM lesson_progress WHERE user_id = ? ORDER BY updated_at DESC")
        enrolled = rows("SELECT course_slug, enrolled_at FROM course_enrollments WHERE user_id = ? ORDER BY enrolled_at DESC")
        submissions = rows("SELECT id, course_slug, item, passed, score, created_at FROM course_submissions WHERE user_id = ? "
                           "ORDER BY id DESC")
        certificates = rows("SELECT code, kind, ref, learner_name, issued_at FROM certificates WHERE user_id = ? ORDER BY issued_at DESC")
        ratings = rows("SELECT course_slug, stars, updated_at FROM course_ratings WHERE user_id = ?")
        ai_rows = rows("SELECT kind, units, failed, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, model, "
                       "fallback, created_at FROM ai_usage WHERE user_id = ? ORDER BY id")
        refusals = rows("SELECT hour, reason, count FROM ai_refusals WHERE user_id = ? ORDER BY hour DESC LIMIT 60")
        points = rows("SELECT item, points, created_at FROM game_points WHERE user_id = ? ORDER BY created_at DESC")
        stars = rows("SELECT course_slug, module, stars FROM game_stars WHERE user_id = ? ORDER BY course_slug, module")
        perks = rows("SELECT perk, cost, claimed_at, used_at, note FROM game_perks WHERE user_id = ? ORDER BY id DESC")
        unlocks = rows("SELECT course_slug, module, until FROM game_unlocks WHERE user_id = ?")
        daily = rows("SELECT day, correct FROM game_daily WHERE user_id = ? ORDER BY day DESC")
        invited_by = conn.execute("SELECT u.id, u.display_name FROM referral_invites r JOIN users u ON u.id = r.referrer_id "
                                  "WHERE r.invitee_id = ?", (user_id,)).fetchone()
        friends = rows("SELECT u.id, u.display_name, r.created_at, r.qualified_at, r.subscribed_at FROM referral_invites r "
                       "LEFT JOIN users u ON u.id = r.invitee_id WHERE r.referrer_id = ? ORDER BY r.created_at DESC")
        info = {
            "plan": billing.view(u),
            "sub": {k: sub[k] for k in ("tier", "billing_interval", "status", "seats", "amount_cents", "current_period_start",
                                        "current_period_end", "trial_end", "cancel_at_period_end", "canceled_at", "trial_used",
                                        "grant_tier", "grant_until", "grant_note", "intended_tier", "intended_interval",
                                        "intended_at", "reward_until", "created_at", "updated_at")} | {
                "stripe": bool(sub["stripe_subscription_id"]), "old_site": bool(sub["legacy_id"])} if sub else None,
            "plan_changes": rows("SELECT from_tier, to_tier, event_type, source, created_at FROM subscription_events WHERE user_id = ? "
                                 "ORDER BY id DESC"),
            "payments": rows("SELECT kind, amount_cents, currency, tier, billing_interval, created_at FROM revenue_events "
                             "WHERE user_id = ? ORDER BY id DESC"),
            "emails": rows("SELECT kind, key, sent_at, failed FROM email_log WHERE user_id = ? ORDER BY id DESC"),
        }
        checkout = None
        if sub and sub["intended_tier"]:
            reminded = conn.execute("SELECT sent_at, failed FROM email_log WHERE user_id = ? AND kind = 'follow_up' AND key = ?",
                                    (user_id, sub["intended_at"])).fetchone()
            checkout = {"tier": sub["intended_tier"], "name": plans.plan(sub["intended_tier"]).name,
                        "interval": sub["intended_interval"] or "monthly", "at": sub["intended_at"],
                        "price": plans.plan(sub["intended_tier"]).price(sub["intended_interval"] or "monthly"),
                        "finished": plans.rank(billing.effective_tier(sub)) >= plans.rank(sub["intended_tier"]),
                        "reminded_at": reminded["sent_at"] if reminded and not reminded["failed"] else None}
        community = {
            "designed": designed,
            "follows": follows,
            "reports_made": rows("SELECT companion_id, reason, created_at FROM reports WHERE user_id = ? ORDER BY created_at DESC"),
            "appeals": rows("SELECT companion_id, status, message, decision_note, created_at, decided_at FROM appeals WHERE user_id = ? "
                            "ORDER BY id DESC"),
            "blocked": rows("SELECT u.id, u.display_name, b.created_at FROM blocks b JOIN users u ON u.id = b.blocked_id "
                            "WHERE b.user_id = ? ORDER BY b.created_at DESC"),
            "post_reactions": rows("SELECT e.kind, COUNT(*) AS n FROM engagements e WHERE e.user_id = ? GROUP BY e.kind"),
            "guides_read": rows("SELECT month, COUNT(*) AS n FROM guide_reads WHERE user_id = ? GROUP BY month ORDER BY month DESC"),
            "invited_by": dict(invited_by) if invited_by else None,
            "friends_invited": friends,
            "rewards": rows("SELECT created_at, claimed_at, applied_as FROM referral_rewards WHERE user_id = ? ORDER BY id DESC"),
            "notices": rows("SELECT text, link, created_at, read_at FROM notices WHERE user_id = ? ORDER BY id DESC LIMIT 50"),
            "decisions": rows("SELECT l.action, l.note, l.created_at, s.display_name AS staff_name FROM moderation_log l "
                              "LEFT JOIN users s ON s.id = l.staff_id WHERE l.target_type = 'user' AND l.target_id = ? "
                              "AND l.action NOT LIKE 'view:%' ORDER BY l.id DESC LIMIT 50"),
            "views": rows("SELECT l.action, l.note, l.created_at, s.display_name AS staff_name FROM moderation_log l "
                          "LEFT JOIN users s ON s.id = l.staff_id WHERE l.target_type = 'user' AND l.target_id = ? "
                          "AND l.action LIKE 'view:%' ORDER BY l.id DESC LIMIT 50"),
        }
        devices = rows("SELECT device, created_at, last_sent_at FROM push_subscriptions WHERE user_id = ?")
        primary = conn.execute("SELECT id FROM companions WHERE id = ?", (u["primary_companion_id"],)).fetchone() \
            if u["primary_companion_id"] else None
        notes = {r["companion_id"]: r["n"] for r in conn.execute(
            "SELECT companion_id, COUNT(*) AS n FROM companion_notes WHERE user_id = ? GROUP BY companion_id", (user_id,))}
        names = _companion_names(conn, [t["companion_id"] for t in threads] + [f["companion_id"] for f in follows]
                                 + [a["companion_id"] for a in assessments] + [u["primary_companion_id"]]
                                 + [r["companion_id"] for r in community["reports_made"]]
                                 + [a["companion_id"] for a in community["appeals"]] + list(notes))
        study_plans = rows("SELECT weekly_minutes, created_at FROM study_plans WHERE user_id = ? ORDER BY id DESC")
        reminders_on = bool(u["email_reminders"])

    # Learning, with names for lessons and courses.
    for l in lessons:
        l.update(lesson_name(l["lesson_id"], custom))
    completed = [l for l in lessons if l["status"] == "completed"]
    courses = []
    for e in enrolled:
        c = catalog.course(e["course_slug"])
        total = sum(len(m.lessons) for m in c.modules) if c else None
        done = sum(1 for l in completed if l.get("course") == e["course_slug"])
        mine = [s for s in submissions if s["course_slug"] == e["course_slug"]]
        courses.append({"slug": e["course_slug"], "title": c.title if c else e["course_slug"], "enrolled_at": e["enrolled_at"],
                        "lessons_done": done, "lessons_total": total,
                        "labs_passed": len({s["item"] for s in mine if s["item"] != "project" and s["passed"]}),
                        "labs_total": len(c.modules) if c else None,
                        "project_passed": any(s["item"] == "project" and s["passed"] for s in mine),
                        "attempts": len(mine),
                        "certificate": next((x["code"] for x in certificates if x["kind"] == "course" and x["ref"] == e["course_slug"]), None),
                        "rating": next((r["stars"] for r in ratings if r["course_slug"] == e["course_slug"]), None)})
    for s in submissions:
        s["course"] = _course_title(s["course_slug"])
        s["passed"] = bool(s["passed"])
    for x in certificates:
        x["title"] = _course_title(x["ref"]) if x["kind"] == "course" else (
            catalog.data().tracks_by_slug[x["ref"]].title if x["ref"] in catalog.data().tracks_by_slug else x["ref"])
    submitted = [a for a in assessments if a["submitted_at"] and a["total"]]
    for a in assessments:
        a["companion"] = names.get(a["companion_id"])
        a["percent"] = round(100 * a["score"] / a["total"]) if a["submitted_at"] and a["total"] and a["score"] is not None else None

    # AI use: by kind, by day (the last 30 UTC days), and an estimate of its cost.
    kinds: dict[str, dict] = {}
    for r in ai_rows:
        k = kinds.setdefault(r["kind"], {"kind": r["kind"], "requests": 0, "failed": 0, "units": 0, "tokens": 0, "fallbacks": 0, "rows": []})
        k["requests"] += 1
        k["failed"] += r["failed"]
        k["units"] += r["units"]
        k["fallbacks"] += r["fallback"]
        k["tokens"] += r["input_tokens"] + r["output_tokens"] + r["cache_read_tokens"] + r["cache_write_tokens"]
        k["rows"].append(r)
    for k in kinds.values():
        k["cost"] = _cost(k.pop("rows"))
    today = datetime.now(timezone.utc).date()
    day_list = [(today - timedelta(days=i)).isoformat() for i in range(29, -1, -1)]
    per_day = {d: [0, 0] for d in day_list}
    for r in ai_rows:
        d = r["created_at"][:10]
        if d in per_day and not r["failed"]:
            per_day[d][0] += 1
            per_day[d][1] += r["input_tokens"] + r["output_tokens"] + r["cache_read_tokens"] + r["cache_write_tokens"]
    last_seen = max([x for x in (u["last_signed_in"], study_days[-1] + "T00:00:00+00:00" if study_days else None,
                                 threads[0]["last_at"] if threads else None, ai_rows[-1]["created_at"] if ai_rows else None) if x],
                    default=None)

    # Game Mode.
    earned = sum(p["points"] for p in points)
    by_course: dict[str, int] = {}
    for p in points:
        slug = p["item"].split(":")[0]
        key = "Daily questions" if slug == "daily" else _course_title(slug)
        by_course[key] = by_course.get(key, 0) + p["points"]
    for s in stars:
        s["course"] = _course_title(s["course_slug"])
    for p in perks:
        p["name"] = game.PERK.get(p["perk"], {}).get("name", p["perk"])
    for x in unlocks:
        x["course"] = _course_title(x["course_slug"])

    current, longest = _streak(study_days)
    month_ago = (today - timedelta(days=29)).isoformat()
    return {
        "profile": {
            "id": u["id"], "display_name": u["display_name"], "email": u["email"], "role": auth.role_of(u),
            "fixed_admin": u["email"].lower() in settings.admin_emails, "level": u["level"], "goals": u["goals"],
            "interests": u["interests"], "timezone": u["timezone"], "reminder_hour": u["reminder_hour"],
            "created_at": u["created_at"], "last_signed_in": u["last_signed_in"], "last_seen": last_seen,
            "login_method": u["login_method"], "signup_source": u["signup_source"], "email_confirmed_at": u["email_confirmed_at"],
            "news": bool(u["marketing_emails"]), "reminders": reminders_on, "ai_consent_at": u["ai_consent_at"],
            "ai_off_at": u["ai_off_at"], "ai_allowance": u["ai_allowance"], "ai": usage.status(u), "onboarded": bool(u["onboarded"]),
            "imported": bool(u["legacy_id"]), "referral_code": u["referral_code"],
            "primary_companion": names.get(primary["id"]) if primary else None, "devices": devices,
        },
        "summary": {
            "study_days": len(study_days), "study_days_30": sum(1 for d in study_days if d >= month_ago),
            "streak": current, "longest_streak": longest, "lessons_completed": len(completed), "lessons_started": len(lessons) - len(completed),
            "quizzes": len(submitted), "quiz_average": round(sum(100 * a["score"] / a["total"] for a in submitted) / len(submitted))
            if submitted else None, "messages": sum(t["from_them"] or 0 for t in threads), "conversations": len(threads),
            "points": earned, "balance": earned - sum(p["cost"] for p in perks), "ai_requests": len(ai_rows),
            "ai_cost": round(sum(k["cost"] for k in kinds.values()), 6), "courses": len(enrolled), "certificates": len(certificates),
            "flashcards": sum(d["cards"] for d in decks), "designed": len(designed),
        },
        "study_days": study_days[-400:],
        **info,
        "checkout": checkout,
        "learning": {
            "lessons": lessons, "assessments": assessments, "decks": decks, "courses": courses, "submissions": submissions,
            "certificates": certificates, "study_plans": study_plans,
            "paths": [{"id": f"custom-{i}", "title": d.get("title", ""), "lessons": len(d.get("lessons", [])), "status": d["status"],
                       "created_at": d["created_at"], "submitted_at": d["submitted_at"], "reviewed_at": d["reviewed_at"],
                       "review_note": d["review_note"]} for i, d in custom.items()],
        },
        "game": {"earned": earned, "spent": sum(p["cost"] for p in perks), "by_course": [{"label": k, "points": v} for k, v in
                                                                                     sorted(by_course.items(), key=lambda kv: -kv[1])],
                 "levels": stars, "perks": perks, "unlocks": unlocks,
                 "daily": {"answered": len(daily), "right": sum(d["correct"] for d in daily), "last": daily[0]["day"] if daily else None},
                 "recent": [{"what": _game_item(p["item"]), "points": p["points"], "at": p["created_at"]} for p in points[:30]]},
        "ai": {"kinds": sorted(kinds.values(), key=lambda k: -k["requests"]),
               "days": [{"day": d, "requests": v[0], "tokens": v[1]} for d, v in per_day.items()], "turned_away": refusals},
        "conversations": [t | {"companion": names.get(t["companion_id"]) or {"id": t["companion_id"], "name": "A companion", "flag": ""},
                               "memories": memories.get(t["companion_id"], 0), "notes": notes.get(t["companion_id"], 0)}
                          for t in threads],
        "community": community | {"follows": [f | {"companion": names.get(f["companion_id"])} for f in follows],
                                  "reports_made": [r | {"companion": names.get(r["companion_id"])} for r in community["reports_made"]],
                                  "appeals": [a | {"companion": names.get(a["companion_id"])} for a in community["appeals"]]},
    }


def _timeline(conn, user_id: int, before: str, limit: int) -> list[dict]:
    """What a person did, newest first, before a moment: each event with its kind, what it was and when."""
    events: list[dict] = []

    def add(kind: str, sql: str, make, *args):
        for r in conn.execute(sql, (user_id, *args, before, limit)):
            events.append({"kind": kind, "at": r["at"], **make(r)})

    custom = {r["id"]: json.loads(r["data"]) for r in conn.execute("SELECT id, data FROM custom_paths WHERE user_id = ?", (user_id,))}
    add("joined", "SELECT created_at AS at, signup_source FROM users WHERE id = ? AND created_at < ? LIMIT ?",
        lambda r: {"text": "Made their account" + (f" (came from {r['signup_source']})" if r["signup_source"] else "")})
    add("lesson", "SELECT lesson_id, status, updated_at AS at FROM lesson_progress WHERE user_id = ? AND updated_at < ? "
        "ORDER BY updated_at DESC LIMIT ?",
        lambda r: (lambda n: {"text": f"{'Finished' if r['status'] == 'completed' else 'Started'} the lesson “{n['title']}”",
                              "detail": n["where"]})(lesson_name(r["lesson_id"], custom)))
    add("quiz", "SELECT kind, title, score, total, submitted_at AS at FROM assessments WHERE user_id = ? AND submitted_at IS NOT NULL "
        "AND submitted_at < ? ORDER BY submitted_at DESC LIMIT ?",
        lambda r: {"text": f"Took the {'mock exam' if r['kind'] == 'exam' else 'quiz'} “{r['title']}”",
                   "detail": f"{r['score']} of {r['total']} ({round(100 * r['score'] / r['total']) if r['total'] else 0}%)"})
    add("quiz", "SELECT kind, title, created_at AS at FROM assessments WHERE user_id = ? AND created_at < ? ORDER BY created_at DESC LIMIT ?",
        lambda r: {"text": f"Asked for a {'mock exam' if r['kind'] == 'exam' else 'quiz'}: “{r['title']}”"})
    add("flashcards", "SELECT d.title, d.created_at AS at, (SELECT COUNT(*) FROM cards c WHERE c.deck_id = d.id) AS n FROM decks d "
        "WHERE d.user_id = ? AND d.created_at < ? ORDER BY d.created_at DESC LIMIT ?",
        lambda r: {"text": f"Made a flashcard deck “{r['title']}”", "detail": f"{r['n']} cards"})
    # Chats, a line per companion per day rather than a line per message.
    add("chat", "SELECT m.companion_id, substr(m.created_at, 1, 10) AS day, MAX(m.created_at) AS at, SUM(m.role = 'user') AS sent, "
        "SUM(m.role = 'assistant') AS got, json_extract(c.persona, '$.name') AS name, json_extract(c.persona, '$.flag') AS flag "
        "FROM messages m JOIN companions c ON c.id = m.companion_id WHERE m.user_id = ? GROUP BY m.companion_id, day "
        "HAVING MAX(m.created_at) < ? ORDER BY at DESC LIMIT ?",
        lambda r: {"text": f"Chatted with {r['name']} {r['flag'] or ''}".strip(),
                   "detail": f"{r['sent']} message{'s' if r['sent'] != 1 else ''} from them, {r['got']} from {r['name']}",
                   "companion_id": r["companion_id"]})
    add("course", "SELECT course_slug, enrolled_at AS at FROM course_enrollments WHERE user_id = ? AND enrolled_at < ? "
        "ORDER BY enrolled_at DESC LIMIT ?", lambda r: {"text": f"Enrolled in {_course_title(r['course_slug'])}"})
    add("course", "SELECT course_slug, item, passed, score, created_at AS at FROM course_submissions WHERE user_id = ? AND created_at < ? "
        "ORDER BY created_at DESC LIMIT ?",
        lambda r: {"text": f"Handed in the {'project' if r['item'] == 'project' else 'lab for module ' + r['item'][4:]} of "
                           f"{_course_title(r['course_slug'])}",
                   "detail": ("Passed" if r["passed"] else "Not passed yet") + (f", {r['score']}%" if r["score"] is not None else "")})
    add("certificate", "SELECT kind, ref, issued_at AS at FROM certificates WHERE user_id = ? AND issued_at < ? ORDER BY issued_at DESC LIMIT ?",
        lambda r: {"text": f"Earned the certificate for {_course_title(r['ref']) if r['kind'] == 'course' else r['ref']}"})
    add("game", "SELECT substr(created_at, 1, 10) AS day, MAX(created_at) AS at, SUM(points) AS points, COUNT(*) AS n FROM game_points "
        "WHERE user_id = ? GROUP BY day HAVING MAX(created_at) < ? ORDER BY at DESC LIMIT ?",
        lambda r: {"text": f"Earned {r['points']} points in Game Mode", "detail": f"{r['n']} thing{'s' if r['n'] != 1 else ''} done"})
    add("game", "SELECT perk, cost, claimed_at AS at FROM game_perks WHERE user_id = ? AND claimed_at < ? ORDER BY claimed_at DESC LIMIT ?",
        lambda r: {"text": f"Spent {r['cost']} points on “{game.PERK.get(r['perk'], {}).get('name', r['perk'])}”"})
    add("plan", "SELECT from_tier, to_tier, event_type, source, created_at AS at FROM subscription_events WHERE user_id = ? "
        "AND created_at < ? ORDER BY created_at DESC LIMIT ?",
        lambda r: {"text": f"Plan: {plans.plan(r['from_tier']).name} → {plans.plan(r['to_tier']).name}",
                   "detail": {"new": "new paid plan", "upgrade": "upgrade", "downgrade": "downgrade", "cancel": "cancelled",
                              "reactivate": "came back"}.get(r["event_type"], r["event_type"]) + f" · {r['source']}"})
    add("payment", "SELECT kind, amount_cents, currency, tier, created_at AS at FROM revenue_events WHERE user_id = ? AND created_at < ? "
        "ORDER BY created_at DESC LIMIT ?",
        lambda r: {"text": f"{'Paid' if r['kind'] == 'payment' else 'Was refunded'} {abs(r['amount_cents']) / 100:,.2f} "
                           f"{r['currency'].upper()}", "detail": plans.plan(r["tier"]).name if r["tier"] in plans.TIERS else ""})
    add("checkout", "SELECT intended_tier, intended_interval, intended_at AS at FROM subscriptions WHERE user_id = ? "
        "AND intended_at IS NOT NULL AND intended_at < ? LIMIT ?",
        lambda r: {"text": f"Chose {plans.plan(r['intended_tier']).name} ({r['intended_interval'] or 'monthly'}) and went to checkout"})
    add("email", "SELECT kind, sent_at AS at, failed FROM email_log WHERE user_id = ? AND sent_at < ? ORDER BY sent_at DESC LIMIT ?",
        lambda r: {"text": f"Was sent {EMAIL_KINDS.get(r['kind'], 'an email: ' + r['kind'].replace('_', ' '))}",
                   "detail": "it didn't send" if r["failed"] else ""})
    add("community", "SELECT json_extract(persona, '$.name') AS name, created_at AS at FROM companions WHERE owner_id = ? "
        "AND created_at < ? ORDER BY created_at DESC LIMIT ?", lambda r: {"text": f"Designed a companion, {r['name']}"})
    add("community", "SELECT substr(f.created_at, 1, 10) AS day, MAX(f.created_at) AS at, COUNT(*) AS n, "
        "GROUP_CONCAT(json_extract(c.persona, '$.name'), ', ') AS names FROM follows f JOIN companions c ON c.id = f.companion_id "
        "WHERE f.user_id = ? GROUP BY day HAVING MAX(f.created_at) < ? ORDER BY at DESC LIMIT ?",
        lambda r: {"text": f"Followed {r['names']}" if r["n"] == 1 else f"Followed {r['n']} companions", "detail": r["names"] if r["n"] > 1 else ""})
    add("community", "SELECT json_extract(c.persona, '$.name') AS name, r.reason, r.created_at AS at FROM reports r JOIN companions c "
        "ON c.id = r.companion_id WHERE r.user_id = ? AND r.created_at < ? ORDER BY r.created_at DESC LIMIT ?",
        lambda r: {"text": f"Reported {r['name']}", "detail": r["reason"]})
    add("community", "SELECT data, created_at AS at FROM custom_paths WHERE user_id = ? AND created_at < ? ORDER BY created_at DESC LIMIT ?",
        lambda r: {"text": f"Had a companion design a path: “{json.loads(r['data']).get('title', '')}”"})
    add("ai", "SELECT substr(created_at, 1, 10) AS day, MAX(created_at) AS at, COUNT(*) AS n, SUM(failed) AS failed FROM ai_usage "
        "WHERE user_id = ? GROUP BY day HAVING MAX(created_at) < ? ORDER BY at DESC LIMIT ?",
        lambda r: {"text": f"Made {r['n']} AI request{'s' if r['n'] != 1 else ''}",
                   "detail": f"{r['failed']} failed" if r["failed"] else ""})
    events.sort(key=lambda e: e["at"] or "", reverse=True)
    return events[:limit]


@router.get("/people/{user_id}/activity")
def activity(user_id: int, before: str | None = Query(None, max_length=40), limit: int = Query(TIMELINE_PAGE, ge=10, le=500),
             user: dict = Admin):
    """A person's timeline, newest first, a page at a time: pass the last event's `at` as `before` for the next page."""
    with db.connect() as conn:
        _person_or_404(conn, user_id)
        events = _timeline(conn, user_id, before or "9999", limit + 1)
    return {"events": events[:limit], "more": len(events) > limit}


@router.get("/people/{user_id}/chats/{companion_id}")
def conversation(user_id: int, companion_id: int, before: int | None = Query(None, ge=1),
                 limit: int = Query(CHAT_PAGE, ge=10, le=1000), user: dict = Depends(signed_in_admin)):
    """One learner's conversation with one companion, the latest messages first loaded (older ones with `before`, the
    id of the oldest message shown), with what the companion remembers about them and the notes it sent unasked.
    The look is in the decision log."""
    with db.connect() as conn:
        u = _person_or_404(conn, user_id)
        c = _companion_names(conn, [companion_id]).get(companion_id)
        if c is None:
            raise HTTPException(404, "There's no such companion")
        rows = conn.execute("SELECT id, role, content, reaction, post_id, created_at FROM messages WHERE user_id = ? AND companion_id = ? "
                            "AND id < ? ORDER BY id DESC LIMIT ?", (user_id, companion_id, before or 2**62, limit + 1)).fetchall()
        if not rows and before is None:
            raise HTTPException(404, f"{u['display_name']} hasn't chatted with {c['name']}")
        counts = conn.execute("SELECT COUNT(*), SUM(role = 'user'), MIN(created_at), MAX(created_at) FROM messages WHERE user_id = ? "
                              "AND companion_id = ?", (user_id, companion_id)).fetchone()
        posts = {r["id"]: r["title"] for r in conn.execute(
            f"SELECT id, title FROM posts WHERE id IN ({','.join('?' * len(rows))})", [r["post_id"] for r in rows])} if rows else {}
        memories = [dict(r) for r in conn.execute("SELECT fact, created_at FROM memories WHERE user_id = ? AND companion_id = ? ORDER BY id",
                                                  (user_id, companion_id))]
        notes = [dict(r) for r in conn.execute("SELECT kind, day, body, created_at, accepted_at FROM companion_notes WHERE user_id = ? "
                                               "AND companion_id = ? ORDER BY id DESC LIMIT 30", (user_id, companion_id))]
        others = [dict(r) | {"companion": None} for r in conn.execute(
            "SELECT companion_id, COUNT(*) AS messages, MAX(created_at) AS last_at FROM messages WHERE user_id = ? GROUP BY companion_id "
            "ORDER BY last_at DESC", (user_id,))]
        names = _companion_names(conn, [o["companion_id"] for o in others])
        if before is None:
            _viewed(conn, user["id"], user_id, "view:conversation", f"with {c['name']}")
    messages = [dict(r) | {"post": posts.get(r["post_id"])} for r in reversed(rows[:limit])]
    for o in others:
        o["companion"] = names.get(o["companion_id"])
    return {"person": {"id": u["id"], "display_name": u["display_name"], "email": u["email"]}, "companion": c,
            "messages": messages, "more": len(rows) > limit,
            "counts": {"messages": counts[0], "from_them": counts[1] or 0, "first_at": counts[2], "last_at": counts[3]},
            "memories": memories, "notes": notes, "others": others}


# ------------------------------------------------------------ conversations


@router.get("/conversations")
def conversations(q: str = Query("", max_length=200), companion: int | None = None, days: int = Query(0, ge=0, le=3650),
                  sort: Literal["recent", "messages", "oldest"] = "recent", offset: int = Query(0, ge=0),
                  limit: int = Query(50, ge=1, le=200), user: dict = Admin):
    """Every conversation between a learner and a companion: who, how many messages and when, newest first. What was
    written opens with each one (see conversation()), not here."""
    since = _since(days)
    like = f"%{q.strip().lower()}%"
    where, args = ["1"], []
    if q.strip():
        where.append("(lower(u.email) LIKE ? OR lower(u.display_name) LIKE ? OR lower(json_extract(c.persona, '$.name')) LIKE ?)")
        args += [like, like, like]
    if companion:
        where.append("t.companion_id = ?")
        args.append(companion)
    having = "HAVING MAX(m.created_at) >= ?" if since else ""
    order = {"recent": "last_at DESC", "messages": "messages DESC, last_at DESC", "oldest": "last_at ASC"}[sort]
    base = (f"FROM (SELECT m.user_id, m.companion_id, COUNT(*) AS messages, SUM(m.role = 'user') AS from_them, "
            f"MIN(m.created_at) AS first_at, MAX(m.created_at) AS last_at FROM messages m GROUP BY m.user_id, m.companion_id {having}) t "
            f"JOIN users u ON u.id = t.user_id JOIN companions c ON c.id = t.companion_id WHERE {' AND '.join(where)}")
    params = ([since] if since else []) + args
    with db.connect() as conn:
        total = conn.execute(f"SELECT COUNT(*), COALESCE(SUM(t.messages), 0), COUNT(DISTINCT t.user_id) {base}", params).fetchone()
        rows = conn.execute(f"SELECT t.*, u.display_name, u.email, json_extract(c.persona, '$.name') AS companion_name, "
                            f"json_extract(c.persona, '$.flag') AS flag, c.slug {base} ORDER BY {order} LIMIT ? OFFSET ?",
                            params + [limit, offset]).fetchall()
        choices = [dict(r) for r in conn.execute(
            "SELECT c.id, json_extract(c.persona, '$.name') AS name, json_extract(c.persona, '$.flag') AS flag, COUNT(*) AS conversations "
            "FROM (SELECT DISTINCT user_id, companion_id FROM messages) t JOIN companions c ON c.id = t.companion_id "
            "GROUP BY c.id ORDER BY conversations DESC, name LIMIT 300")]
    return {"total": total[0], "messages": total[1], "learners": total[2], "companions": choices,
            "rows": [{"user_id": r["user_id"], "name": r["display_name"], "email": r["email"],
                      "companion": {"id": r["companion_id"], "name": r["companion_name"] or "A companion", "flag": r["flag"] or "",
                                    "slug": r["slug"]},
                      "messages": r["messages"], "from_them": r["from_them"], "first_at": r["first_at"], "last_at": r["last_at"]}
                     for r in rows]}


# ---------------------------------------------------------------- checkouts


def _unfinished(conn, days: int, tier: str) -> list[dict]:
    """Learners who chose a plan on the pricing page and haven't the plan (or a better one) yet, the latest first."""
    since = _since(days)
    rows = conn.execute("SELECT s.*, u.display_name, u.email, u.created_at AS joined, u.last_signed_in, u.marketing_emails, "
                        "u.email_confirmed_at, u.news_from_old_site, (SELECT COUNT(*) FROM activity a WHERE a.user_id = u.id) AS study_days, "
                        "(SELECT MAX(day) FROM activity a WHERE a.user_id = u.id) AS last_studied, "
                        "(SELECT COUNT(*) FROM messages m WHERE m.user_id = u.id AND m.role = 'user') AS messages, "
                        "(SELECT e.sent_at FROM email_log e WHERE e.user_id = u.id AND e.kind = 'follow_up' AND e.key = s.intended_at "
                        "AND e.failed = 0) AS reminded_at FROM subscriptions s JOIN users u ON u.id = s.user_id "
                        "WHERE s.intended_tier IS NOT NULL" + (" AND s.intended_at >= ?" if since else "")
                        + (" AND s.intended_tier = ?" if tier else "") + " ORDER BY s.intended_at DESC",
                        [x for x in (since, tier) if x]).fetchall()
    out = []
    for r in rows:
        sub = dict(r)
        now_tier = billing.effective_tier(sub)
        if plans.rank(now_tier) >= plans.rank(r["intended_tier"]):
            continue
        interval = r["intended_interval"] or "monthly"
        price = plans.plan(r["intended_tier"]).price(interval)
        news = bool(r["marketing_emails"] and (r["email_confirmed_at"] or r["news_from_old_site"]))
        out.append({"user_id": r["user_id"], "name": r["display_name"], "email": r["email"], "tier": r["intended_tier"],
                    "plan": plans.plan(r["intended_tier"]).name, "interval": interval, "price": price,
                    "monthly": price / 12 if interval == "yearly" else price, "at": r["intended_at"],
                    "now": now_tier, "now_name": plans.plan(now_tier).name, "paid_status": r["status"] if r["stripe_subscription_id"] else None,
                    "trial_used": bool(r["trial_used"]), "news": news, "reminded_at": r["reminded_at"],
                    "joined": r["joined"], "last_signed_in": r["last_signed_in"], "study_days": r["study_days"],
                    "last_studied": r["last_studied"], "messages": r["messages"]})
    return out


TierFilter = Literal["", "digital", "plus", "pro", "insider", "teams"]


@router.get("/checkouts")
def checkouts(days: int = Query(0, ge=0, le=3650), tier: TierFilter = "", user: dict = Admin):
    """Learners who chose a plan but didn't finish paying for it, with what they chose and when, the plan they're on,
    whether the reminder email went, and how much they've used the site; with totals by plan."""
    with db.connect() as conn:
        rows = _unfinished(conn, days, tier)
        everyone = rows if not tier else _unfinished(conn, days, "")
    by_plan: dict[str, dict] = {}
    for r in everyone:
        p = by_plan.setdefault(r["tier"], {"tier": r["tier"], "name": r["plan"], "count": 0, "monthly": 0})
        p["count"] += 1
        p["monthly"] += r["monthly"]
    week = _since(7)
    return {"rows": rows, "total": len(rows), "monthly": round(sum(r["monthly"] for r in rows)),
            "reminded": sum(1 for r in rows if r["reminded_at"]), "can_remind": sum(1 for r in rows if r["news"]),
            "this_week": sum(1 for r in rows if r["at"] >= week), "selling": billing.payments(),
            "by_plan": sorted(by_plan.values(), key=lambda p: plans.rank(p["tier"]))}


@router.get("/checkouts.csv")
def checkouts_csv(days: int = Query(0, ge=0, le=3650), tier: TierFilter = "", user: dict = Admin):
    """The unfinished checkouts as a spreadsheet. Each download is in the decision log."""
    with db.connect() as conn:
        rows = _unfinished(conn, days, tier)
        chosen = ", ".join(x for x in ((f"last {days} days" if days else ""), (f"plan={tier}" if tier else "")) if x)
        staff.log(conn, user["id"], "user", user["id"], "export:checkouts", f"{len(rows)} accounts" + (f" · {chosen}" if chosen else ""))
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Name", "Email", "Chose", "Billing", "Price (USD)", "Chose on", "Plan now", "Reminder email sent", "Agreed to news emails",
                "Joined", "Last signed in", "Study days", "Messages to companions"])
    for r in rows:
        w.writerow([staff._cell(r["name"]), staff._cell(r["email"]), r["plan"], r["interval"].title(), f"{r['price'] / 100:.2f}",
                    (r["at"] or "")[:16].replace("T", " "), r["now_name"], (r["reminded_at"] or "")[:10], "yes" if r["news"] else "no",
                    (r["joined"] or "")[:10], (r["last_signed_in"] or "")[:10], r["study_days"], r["messages"]])
    name = f"aieverytime-unfinished-checkouts-{db.now()[:10]}.csv"
    return Response("﻿" + out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


# ---------------------------------------------------------------- drill-downs


Metric = Literal["joined", "active", "chatting", "companion", "paying", "trialing", "given", "plan", "event", "source", "lessons",
                 "quizzes", "ai", "turned_away", "notifications", "confirmed", "unconfirmed", "news", "imported", "referrers",
                 "designers", "payments", "game", "everyone"]


@router.get("/drill/{metric}")
def drill(metric: Metric, days: int = Query(30, ge=0, le=3650), key: str = Query("", max_length=60), user: dict = Admin):
    """The people behind a number on the Analytics or AI usage tab: each with the figure that put them there, a detail
    and a date, up to 500, the most notable first."""
    since = _since(days) or "0000"
    day0 = since[:10]
    title, value_label, detail_label = "", "", ""
    rows: list[dict] = []
    with db.connect() as conn:
        def people(sql: str, *args) -> list[dict]:
            return [dict(r) for r in conn.execute(sql + " LIMIT 500", args)]

        base = "SELECT u.id, u.display_name AS name, u.email"
        if metric == "joined":
            title, value_label, detail_label = "New learners", "Joined", "Came from"
            rows = people(f"{base}, u.created_at AS value, u.signup_source AS detail, u.created_at AS at FROM users u "
                          "WHERE u.created_at >= ? ORDER BY u.created_at DESC", since)
        elif metric == "everyone":
            title, value_label, detail_label = "Everyone", "Joined", "Came from"
            rows = people(f"{base}, u.created_at AS value, u.signup_source AS detail, u.created_at AS at FROM users u ORDER BY u.id DESC")
        elif metric == "active":
            title, value_label, detail_label = "Learners who studied", "Study days", "Last studied"
            rows = people(f"{base}, COUNT(*) AS value, MAX(a.day) AS detail, MAX(a.day) AS at FROM activity a JOIN users u ON u.id = a.user_id "
                          "WHERE a.day >= ? GROUP BY u.id ORDER BY value DESC, at DESC", day0)
        elif metric in ("chatting", "companion"):
            cid = int(key) if key.isdigit() else 0
            extra, args = ("AND m.companion_id = ?", [since, cid]) if metric == "companion" else ("", [since])
            if metric == "companion":
                c = _companion_names(conn, [cid]).get(cid)
                title = f"Learners who chatted with {c['name'] if c else 'this companion'}"
            else:
                title = "Learners chatting with companions"
            value_label, detail_label = "Questions asked", "Companions"
            rows = people(f"{base}, COUNT(*) AS value, COUNT(DISTINCT m.companion_id) || CASE COUNT(DISTINCT m.companion_id) WHEN 1 "
                          "THEN ' companion' ELSE ' companions' END AS detail, MAX(m.created_at) AS at "
                          f"FROM messages m JOIN users u ON u.id = m.user_id WHERE m.role = 'user' AND m.created_at >= ? {extra} "
                          "GROUP BY u.id ORDER BY value DESC", *args)
            for r in rows:
                r["companion_id"] = int(key) if metric == "companion" and key.isdigit() else None
        elif metric in ("paying", "trialing", "given", "plan"):
            subs = [dict(r) for r in conn.execute("SELECT s.*, u.display_name AS name, u.email FROM subscriptions s "
                                                   "JOIN users u ON u.id = s.user_id")]
            value_label, detail_label = "Plan", "Renews, ends or given until"
            title = {"paying": "Paying members", "trialing": "On a free trial", "given": "With a given plan or reward",
                     "plan": f"On {plans.plan(key).name if key in plans.TIERS else 'a plan'}"}[metric]
            for s in subs:
                paid, now_tier = billing.paid_tier(s), billing.effective_tier(s)
                if metric == "paying" and not (paid != "free" and s["status"] != "trialing"):
                    continue
                if metric == "trialing" and not (paid != "free" and s["status"] == "trialing"):
                    continue
                if metric == "given" and not (paid == "free" and (billing.granted_tier(s) != "free" or billing.reward_tier(s) != "free")):
                    continue
                if metric == "plan" and now_tier != key:
                    continue
                ends = s["trial_end"] if s["status"] == "trialing" and paid != "free" else s["current_period_end"] if paid != "free" \
                    else (s["grant_until"] or s["reward_until"] or "")
                rows.append({"id": s["user_id"], "name": s["name"], "email": s["email"],
                             "value": plans.plan(now_tier).name + (f" · {s['billing_interval']}" if paid != "free" else ""),
                             "detail": (ends or "for good")[:10], "at": s["updated_at"]})
            if metric == "plan" and key == "free":
                rows = people(f"{base}, 'Free' AS value, '' AS detail, u.created_at AS at FROM users u LEFT JOIN subscriptions s "
                              "ON s.user_id = u.id WHERE s.user_id IS NULL ORDER BY u.id DESC") + rows
            rows.sort(key=lambda r: r["at"] or "", reverse=True)
            rows = rows[:500]
        elif metric == "event":
            title = {"new": "New paid plans", "upgrade": "Upgrades", "downgrade": "Downgrades", "cancel": "Cancellations",
                     "reactivate": "Came back"}.get(key, "Plan changes")
            value_label, detail_label = "Change", "How"
            found = conn.execute("SELECT e.*, u.display_name AS name, u.email FROM subscription_events e JOIN users u ON u.id = e.user_id "
                                 "WHERE e.created_at >= ?" + (" AND e.event_type = ?" if key else "") + " ORDER BY e.id DESC LIMIT 500",
                                 [since] + ([key] if key else [])).fetchall()
            rows = [{"id": r["user_id"], "name": r["name"], "email": r["email"],
                     "value": f"{plans.plan(r['from_tier']).name} → {plans.plan(r['to_tier']).name}", "detail": r["source"],
                     "at": r["created_at"]} for r in found]
        elif metric == "source":
            title, value_label, detail_label = f"Came from {key or 'nowhere in particular'}", "Joined", "Came from"
            rows = people(f"{base}, u.created_at AS value, u.signup_source AS detail, u.created_at AS at FROM users u "
                          "WHERE u.created_at >= ? AND u.signup_source = ? ORDER BY u.id DESC", since, "" if key == "direct" else key)
        elif metric == "lessons":
            title, value_label, detail_label = "Learners who finished lessons", "Lessons finished", "Last one"
            rows = people(f"{base}, COUNT(*) AS value, MAX(p.updated_at) AS detail, MAX(p.updated_at) AS at FROM lesson_progress p "
                          "JOIN users u ON u.id = p.user_id WHERE p.status = 'completed' AND p.updated_at >= ? GROUP BY u.id "
                          "ORDER BY value DESC", since)
        elif metric == "quizzes":
            title, value_label, detail_label = "Learners who took quizzes and exams", "Taken", "Average score"
            rows = people(f"{base}, COUNT(*) AS value, CAST(ROUND(AVG(100.0 * a.score / a.total)) AS INTEGER) || '%' AS detail, "
                          "MAX(a.submitted_at) AS at FROM assessments a JOIN users u ON u.id = a.user_id WHERE a.submitted_at >= ? "
                          "AND a.total > 0 GROUP BY u.id ORDER BY value DESC", since)
        elif metric == "ai":
            title, value_label, detail_label = "Learners using the most AI", "AI requests", "Estimated cost"
            found = conn.execute("SELECT u.id, u.display_name AS name, u.email, a.model, COUNT(*) AS n, SUM(a.input_tokens) AS i, "
                                 "SUM(a.output_tokens) AS o, SUM(a.cache_read_tokens) AS cr, SUM(a.cache_write_tokens) AS cw, "
                                 "MAX(a.created_at) AS at FROM ai_usage a JOIN users u ON u.id = a.user_id WHERE a.created_at >= ? "
                                 "GROUP BY u.id, a.model", (since,)).fetchall()
            per: dict[int, dict] = {}
            for r in found:
                p = per.setdefault(r["id"], {"id": r["id"], "name": r["name"], "email": r["email"], "value": 0, "cost": 0.0, "at": r["at"]})
                p["value"] += r["n"]
                p["cost"] += insights.cost(r["model"], r["i"], r["o"], r["cr"], r["cw"]) or 0
                p["at"] = max(p["at"], r["at"])
            rows = sorted(per.values(), key=lambda p: -p["value"])[:500]
            for r in rows:
                r["detail"] = f"${r.pop('cost'):.4f}"
        elif metric == "turned_away":
            title, value_label, detail_label = "Learners who hit their AI limit", "Requests turned away", "Why"
            rows = people(f"{base}, SUM(r.count) AS value, GROUP_CONCAT(DISTINCT r.reason) AS detail, MAX(r.hour) AS at FROM ai_refusals r "
                          "JOIN users u ON u.id = r.user_id WHERE r.hour >= ? GROUP BY u.id ORDER BY value DESC", since[:13])
        elif metric == "notifications":
            title, value_label, detail_label = "Learners with notifications on", "Devices", "Last sent"
            rows = people(f"{base}, COUNT(*) AS value, MAX(p.last_sent_at) AS detail, MAX(p.created_at) AS at FROM push_subscriptions p "
                          "JOIN users u ON u.id = p.user_id GROUP BY u.id ORDER BY at DESC")
        elif metric in ("confirmed", "unconfirmed"):
            title = "Confirmed their email" if metric == "confirmed" else "Haven't confirmed their email"
            value_label, detail_label = "Joined", "Confirmed"
            rows = people(f"{base}, u.created_at AS value, COALESCE(u.email_confirmed_at, '') AS detail, u.created_at AS at FROM users u "
                          f"WHERE u.email_confirmed_at IS {'NOT ' if metric == 'confirmed' else ''}NULL ORDER BY u.id DESC")
        elif metric == "news":
            title, value_label, detail_label = "Agreed to news and offers", "Joined", "Email confirmed"
            rows = people(f"{base}, u.created_at AS value, CASE WHEN u.email_confirmed_at IS NULL THEN 'not yet' ELSE 'yes' END AS detail, "
                          "u.created_at AS at FROM users u WHERE u.marketing_emails = 1 ORDER BY u.id DESC")
        elif metric == "imported":
            title, value_label, detail_label = "Accounts from the old site", "Signed in here", "Last signed in"
            rows = people(f"{base}, CASE WHEN u.password_hash LIKE 'scrypt$%' THEN 'yes' WHEN u.password_hash = '' THEN 'needs a password' "
                          "ELSE 'not yet' END AS value, COALESCE(u.last_signed_in, '') AS detail, u.created_at AS at FROM users u "
                          "WHERE u.legacy_id IS NOT NULL ORDER BY u.last_signed_in DESC")
        elif metric == "referrers":
            title, value_label, detail_label = "Learners who invited friends", "Friends who confirmed", "Invited"
            rows = people(f"{base}, SUM(r.qualified_at IS NOT NULL) AS value, COUNT(*) AS detail, MAX(r.created_at) AS at "
                          "FROM referral_invites r JOIN users u ON u.id = r.referrer_id WHERE r.created_at >= ? GROUP BY u.id "
                          "ORDER BY value DESC, detail DESC", since)
        elif metric == "designers":
            title, value_label, detail_label = "Learners who designed companions", "Companions", "Shared"
            rows = people(f"{base}, COUNT(*) AS value, SUM(c.is_public = 1 AND c.hidden = 0) AS detail, MAX(c.created_at) AS at "
                          "FROM companions c JOIN users u ON u.id = c.owner_id WHERE c.removed = 0 GROUP BY u.id ORDER BY value DESC")
        elif metric == "payments":
            title, value_label, detail_label = "Who paid", "Paid (USD)", "Payments"
            found = people(f"{base}, SUM(e.amount_cents) AS cents, SUM(e.kind = 'payment') AS detail, MAX(e.created_at) AS at "
                           "FROM revenue_events e JOIN users u ON u.id = e.user_id WHERE e.created_at >= ? AND e.currency = 'usd' "
                           "GROUP BY u.id ORDER BY cents DESC", since)
            rows = [r | {"value": f"${r.pop('cents') / 100:,.2f}"} for r in found]
        elif metric == "game":
            title, value_label, detail_label = "Learners playing Game Mode", "Points earned", "Things done"
            rows = people(f"{base}, SUM(g.points) AS value, COUNT(*) AS detail, MAX(g.created_at) AS at FROM game_points g "
                          "JOIN users u ON u.id = g.user_id WHERE g.created_at >= ? GROUP BY u.id ORDER BY value DESC", since)
    timed = metric in ("joined", "active", "chatting", "companion", "event", "source", "lessons", "quizzes", "ai", "turned_away",
                       "referrers", "payments", "game")
    return {"metric": metric, "title": title, "days": days if timed else None, "columns": [value_label, detail_label],
            "rows": [{"id": r["id"], "name": r["name"], "email": r["email"], "value": r.get("value"), "detail": r.get("detail") or "",
                      "at": r.get("at"), "companion_id": r.get("companion_id")} for r in rows],
            "capped": len(rows) >= 500}
