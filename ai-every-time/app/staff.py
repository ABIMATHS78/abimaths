"""Staff tools: moderating reported community companions, second looks at removals the
designer appealed, expert-reviewing learner-made paths before they're shared, and
managing staff roles. Every decision is logged and the affected learner gets a notice
explaining it."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StrictInt

from app import auth, db, guide_gifs, paths, usage
from app.config import settings

router = APIRouter(prefix="/api/staff")
Moderator = Depends(auth.require("moderate"))
Reviewer = Depends(auth.require("review"))
Admin = Depends(auth.require("admin"))


def log(conn, staff_id: int, target_type: str, target_id: int, action: str, note: str = "") -> None:
    """A staff decision, for the decision log. A change a tool made with a staff token says which token."""
    from app import tokens  # imported here: tokens uses this module

    if via := tokens.in_use(conn):
        note = f"{note} · via token “{via}”" if note else f"via token “{via}”"
    conn.execute("INSERT INTO moderation_log (staff_id, target_type, target_id, action, note, created_at) "
                 "VALUES (?, ?, ?, ?, ?, ?)", (staff_id, target_type, target_id, action, note, db.now()))


def notify(conn, user_id: int, text: str, link: str = "") -> None:
    conn.execute("INSERT INTO notices (user_id, text, link, created_at) VALUES (?, ?, ?, ?)", (user_id, text, link, db.now()))


# ------------------------------------------------------------------ guides' motion graphics as GIFs


@router.get("/guide-graphics/{name}.gif")
def guide_graphic_gif(name: str, user: dict = Admin):
    """A guide's motion graphic as an animated GIF, to download (app/guide_gifs.py): made the first time it's asked
    for, then kept."""
    path = guide_gifs.gif(name)
    if path is None:
        raise HTTPException(404, "There's no motion graphic with that name")
    return FileResponse(path, media_type="image/gif", filename=f"{name}.gif", headers={"Cache-Control": "private, max-age=3600"})


# ------------------------------------------------------------------ companions


@router.get("/companions")
def reported_companions(user: dict = Moderator):
    """Community companions with open reports, most reported first. Hidden ones need a decision."""
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT c.*, u.display_name AS designer, COUNT(r.user_id) AS reports, "
            "GROUP_CONCAT(r.reason) AS reasons, MAX(r.created_at) AS last_report "
            "FROM companions c JOIN reports r ON r.companion_id = c.id LEFT JOIN users u ON u.id = c.owner_id "
            "WHERE c.removed = 0 GROUP BY c.id ORDER BY c.hidden DESC, reports DESC, last_report DESC"
        ).fetchall()
    out = []
    for r in rows:
        reasons: dict[str, int] = {}
        for reason in (r["reasons"] or "").split(","):
            reasons[reason] = reasons.get(reason, 0) + 1
        out.append(db.row_to_companion(r) | {"designer": r["designer"], "reports": r["reports"],
                                             "reasons": reasons, "last_report": r["last_report"]})
    return out


class CompanionDecision(BaseModel):
    action: Literal["restore", "dismiss", "remove"]
    note: str = Field("", max_length=500)


@router.post("/companions/{companion_id}")
def decide_companion(companion_id: int, body: CompanionDecision, user: dict = Moderator):
    """restore: unhide and clear reports. dismiss: clear reports on a still-visible companion.
    remove: take it out of the community for good (the designer keeps a private copy)."""
    with db.connect() as conn:
        c = conn.execute("SELECT * FROM companions WHERE id = ?", (companion_id,)).fetchone()
        if c is None or c["is_starter"] or c["removed"]:
            raise HTTPException(404, "Companion not found")
        if body.action == "remove" and not body.note.strip():
            raise HTTPException(422, "Explain to the designer why it was removed")
        name = json.loads(c["persona"])["name"]
        if body.action == "remove":
            conn.execute("UPDATE companions SET is_public = 0, hidden = 1, removed = 1 WHERE id = ?", (companion_id,))
            text = f"{name} was removed from the community after review: {body.note.strip()} It's still yours to use privately."
        else:
            conn.execute("UPDATE companions SET hidden = 0 WHERE id = ?", (companion_id,))
            text = (f"{name} was reviewed after reports and is back in the community." if c["hidden"]
                    else f"Reports about {name} were reviewed. No action was needed.")
        conn.execute("DELETE FROM reports WHERE companion_id = ?", (companion_id,))
        log(conn, user["id"], "companion", companion_id, body.action, body.note.strip())
        if c["owner_id"]:
            if body.action == "remove":
                text += " If you think it was a mistake, you can ask for a second look from its page."
            notify(conn, c["owner_id"], text, paths.companion(c))
    return {"ok": True}


# --------------------------------------------------------------------- appeals


def latest_removal(conn, companion_id: int):
    return conn.execute("SELECT * FROM moderation_log WHERE target_type = 'companion' AND target_id = ? "
                        "AND action = 'remove' ORDER BY id DESC LIMIT 1", (companion_id,)).fetchone()


def moderation_for_owner(companion: dict) -> dict | None:
    """What the designer of a removed companion sees: why, and where their appeal stands."""
    if not companion["removed"]:
        return None
    with db.connect() as conn:
        removal = latest_removal(conn, companion["id"])
        appeal = conn.execute("SELECT status, message, decision_note, created_at, decided_at FROM appeals "
                              "WHERE removal_id = ?", (removal["id"],)).fetchone() if removal else None
    return {"removed_at": removal["created_at"] if removal else None, "note": removal["note"] if removal else "",
            "appeal": dict(appeal) if appeal else None, "can_appeal": removal is not None and appeal is None}


class AppealIn(BaseModel):
    message: str = Field(min_length=10, max_length=1000)


def appeal(user: dict, companion_id: int, body: AppealIn) -> dict:
    """The designer asks for a second look at a removal. One appeal per removal."""
    with db.connect() as conn:
        c = conn.execute("SELECT * FROM companions WHERE id = ?", (companion_id,)).fetchone()
        if c is None or c["owner_id"] != user["id"]:
            raise HTTPException(404, "Companion not found")
        removal = latest_removal(conn, companion_id) if c["removed"] else None
        if removal is None:
            raise HTTPException(409, "Only a companion a moderator removed from the community can be appealed")
        try:
            conn.execute("INSERT INTO appeals (companion_id, user_id, removal_id, message, created_at) VALUES (?, ?, ?, ?, ?)",
                         (companion_id, user["id"], removal["id"], body.message.strip(), db.now()))
        except sqlite3.IntegrityError:  # one appeal per removal
            raise HTTPException(409, "You've already appealed this decision")
    return moderation_for_owner(db.row_to_companion(c))


@router.get("/appeals")
def appeals_queue(status: Literal["open", "upheld", "overturned"] = "open", user: dict = Moderator):
    """Appeals with the removal they're about, oldest first."""
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT a.*, l.staff_id AS removed_by, l.note AS removal_note, l.created_at AS removed_at, "
            "d.display_name AS designer, s.display_name AS removed_by_name, x.display_name AS decided_by_name "
            "FROM appeals a JOIN moderation_log l ON l.id = a.removal_id LEFT JOIN users d ON d.id = a.user_id "
            "LEFT JOIN users s ON s.id = l.staff_id LEFT JOIN users x ON x.id = a.decided_by "
            "WHERE a.status = ? ORDER BY a.id", (status,)).fetchall()
        found = {r["id"]: db.row_to_companion(r) for r in conn.execute(
            f"SELECT * FROM companions WHERE id IN ({','.join('?' * len(rows))})", [r["companion_id"] for r in rows])} if rows else {}
    return [{
        "id": r["id"], "status": r["status"], "message": r["message"], "created_at": r["created_at"],
        "decision_note": r["decision_note"], "decided_at": r["decided_at"], "decided_by": r["decided_by_name"],
        "designer": r["designer"], "companion": found[r["companion_id"]],
        "removal": {"note": r["removal_note"], "at": r["removed_at"], "by": r["removed_by_name"]},
        # A second look means someone other than the moderator who removed it, and not the designer.
        "can_decide": user["id"] not in (r["removed_by"], r["user_id"]),
    } for r in rows]


class AppealDecision(BaseModel):
    decision: Literal["overturn", "uphold"]
    note: str = Field("", max_length=500)


@router.post("/appeals/{appeal_id}")
def decide_appeal(appeal_id: int, body: AppealDecision, user: dict = Moderator):
    """overturn: put the companion back in the community. uphold: the removal stands, and the appeal is closed."""
    note = body.note.strip()
    with db.connect() as conn:
        # Take the write lock first, so two moderators deciding at once can't both act on an open appeal.
        conn.execute("BEGIN IMMEDIATE")
        a = conn.execute("SELECT a.*, l.staff_id AS removed_by FROM appeals a JOIN moderation_log l ON l.id = a.removal_id "
                         "WHERE a.id = ?", (appeal_id,)).fetchone()
        if a is None:
            raise HTTPException(404, "Appeal not found")
        if a["status"] != "open":
            raise HTTPException(409, f"This appeal was already decided ({a['status']})")
        if a["user_id"] == user["id"]:
            raise HTTPException(403, "This is your own appeal. Another moderator will decide it.")
        if a["removed_by"] == user["id"]:
            raise HTTPException(403, "You removed this companion. Ask another moderator to take the second look.")
        if body.decision == "uphold" and not note:
            raise HTTPException(422, "Explain to the designer why the removal stands")
        conn.execute("UPDATE appeals SET status = ?, decided_by = ?, decision_note = ?, decided_at = ? WHERE id = ?",
                     ("overturned" if body.decision == "overturn" else "upheld", user["id"], note, db.now(), appeal_id))
        c = conn.execute("SELECT * FROM companions WHERE id = ?", (a["companion_id"],)).fetchone()
        name = json.loads(c["persona"])["name"]
        if body.decision == "overturn":
            conn.execute("UPDATE companions SET removed = 0, hidden = 0, is_public = 1, published_at = ? WHERE id = ?",
                         (db.now(), c["id"]))
            text = f"Your appeal was accepted: {name} is back in the community." + (f" {note}" if note else "")
        else:
            text = f"Your appeal about {name} had a second look, and the removal stands: {note}"
        log(conn, user["id"], "companion", c["id"], f"appeal:{body.decision}", note)
        notify(conn, a["user_id"], text, paths.companion(c))
    return {"ok": True}


# ---------------------------------------------------------------------- paths


@router.get("/paths")
def review_queue(status: Literal["pending", "approved", "rejected"] = "pending", user: dict = Reviewer):
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT p.*, u.display_name AS owner_name FROM custom_paths p JOIN users u ON u.id = p.user_id "
            "WHERE p.status = ? ORDER BY COALESCE(p.submitted_at, p.created_at)", (status,)).fetchall()
    return [{"id": f"custom-{r['id']}", "owner_name": r["owner_name"], "status": r["status"],
             "submitted_at": r["submitted_at"], "reviewed_at": r["reviewed_at"], "review_note": r["review_note"],
             **json.loads(r["data"])} for r in rows]


class ReviewedLesson(BaseModel):
    title: str = Field(min_length=3, max_length=90)
    objectives: list[str] = Field(min_length=1, max_length=3)
    key_points: list[str] = Field(min_length=2, max_length=5)
    minutes: int = Field(10, ge=5, le=20)


class PathDecision(BaseModel):
    decision: Literal["approve", "reject", "unshare"]
    note: str = Field("", max_length=1000)
    title: str | None = Field(None, min_length=3, max_length=80)
    description: str | None = Field(None, max_length=400)
    # The reviewer's corrected lessons. The count must stay the same so learners' progress still lines up.
    lessons: list[ReviewedLesson] | None = None


def _path_row(conn, path_id: str):
    if not path_id.startswith("custom-") or not path_id[7:].isdigit():
        raise HTTPException(404, "Path not found")
    row = conn.execute("SELECT * FROM custom_paths WHERE id = ?", (int(path_id[7:]),)).fetchone()
    if row is None:
        raise HTTPException(404, "Path not found")
    return row


@router.post("/paths/{path_id}")
def decide_path(path_id: str, body: PathDecision, user: dict = Reviewer):
    with db.connect() as conn:
        row = _path_row(conn, path_id)
        data = json.loads(row["data"])
        expected = "approved" if body.decision == "unshare" else "pending"
        if row["status"] != expected:
            raise HTTPException(409, f"This path is {row['status']}, not {expected}")
        if body.decision != "approve" and not body.note.strip():
            raise HTTPException(422, "Explain the decision to the learner who made the path")
        if row["user_id"] == user["id"] and body.decision == "approve":
            raise HTTPException(403, "Ask another reviewer to approve your own path")
        if body.decision == "approve":
            if body.lessons is not None:
                if len(body.lessons) != len(data["lessons"]):
                    raise HTTPException(422, "Keep the same number of lessons so learners' progress still matches")
                data["lessons"] = [l.model_dump() | {"objectives": [o.strip() for o in l.objectives if o.strip()],
                                                     "key_points": [k.strip() for k in l.key_points if k.strip()]}
                                   for l in body.lessons]
            data["title"] = body.title or data["title"]
            data["description"] = body.description if body.description is not None else data["description"]
            status, text = "approved", f"Your path \"{data['title']}\" passed expert review and is now shared with every learner."
        elif body.decision == "reject":
            status, text = "rejected", f"Your path \"{data['title']}\" wasn't approved for sharing: {body.note.strip()}"
        else:
            status, text = "private", f"Your path \"{data['title']}\" is no longer shared: {body.note.strip()}"
        conn.execute("UPDATE custom_paths SET status = ?, data = ?, review_note = ?, reviewed_by = ?, reviewed_at = ? WHERE id = ?",
                     (status, json.dumps(data), body.note.strip(), user["id"], db.now(), row["id"]))
        if body.decision == "approve" and body.lessons is not None:
            # Cached lesson text was written from the old key points; let companions re-teach from the corrected ones.
            ids = [f"{path_id}-{i + 1}" for i in range(len(data["lessons"]))]
            conn.execute(f"DELETE FROM lesson_content WHERE lesson_id IN ({','.join('?' * len(ids))})", ids)
        log(conn, user["id"], "path", row["id"], body.decision, body.note.strip())
        notify(conn, row["user_id"], text, paths.LEARN)
    return {"ok": True, "status": status}


# ---------------------------------------------------------------------- roles


def _cell(value) -> str:
    """A spreadsheet cell as text: one starting with = + - @ would run as a formula in Excel, so it gets a ' first."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


# The People list's filters, each matched exactly as for the learner themselves (app/billing.py).
PlanFilter = Literal["", "free", "paid", "digital", "plus", "pro", "insider", "teams"]  # the plan they can use now
HowFilter = Literal["", "paying", "given", "reward", "old_site"]  # how they have it
StatusFilter = Literal["", "active", "trialing", "past_due", "cancelling", "ended"]  # their paid subscription's state
STATUS_TEXT = {"active": "Active", "trialing": "Free trial", "past_due": "Payment failed: retrying", "canceled": "Ended",
               "incomplete": "Waiting for payment", "unpaid": "Unpaid", "paused": "Paused"}


def _person(user: dict, sub: dict | None) -> dict:
    """What the People list and its download say about one account's plan: the plan they can use now, each way they
    have one, and their paid subscription (live or ended), worked out by app/billing.py's own rules."""
    from app import billing, plans  # imported here: billing uses this module

    paid, given, reward = billing.paid_tier(sub), billing.granted_tier(sub), billing.reward_tier(sub)
    subscribed = bool(sub and (sub["stripe_subscription_id"] or sub["tier"] != "free"))
    live = subscribed and sub["status"] in billing.LIVE
    return {
        "user": user, "sub": sub, "tier": billing.effective_tier(sub), "paid": paid, "given": given, "reward": reward,
        "subscribed": subscribed, "live": live, "cancelling": bool(live and sub["cancel_at_period_end"]),
        # Brought from the old site and still in use there, as the People list says it ("from the old site"): not a
        # free or ended imported row, nor a plan they've since bought here.
        "old_site": bool(live and sub["legacy_id"] and not (sub["stripe_subscription_id"] and sub["stripe_customer_id"])),
        "plans": plans,
        "news": bool(user.get("marketing_emails") and (user.get("email_confirmed_at") or user.get("news_from_old_site"))),
    }


def _matches(p: dict, plan: str, how: str, status: str, news: bool) -> bool:
    if plan and not (p["tier"] != "free" if plan == "paid" else p["tier"] == plan):
        return False
    if how and not {"paying": p["paid"] != "free", "given": p["given"] != "free", "reward": p["reward"] != "free",
                    "old_site": p["old_site"]}[how]:
        return False
    if status:
        state = p["sub"]["status"] if p["subscribed"] else None
        if not {"active": state == "active" and not p["cancelling"], "trialing": state == "trialing",
                "past_due": state == "past_due", "cancelling": p["cancelling"],
                "ended": p["subscribed"] and not p["live"]}[status]:
            return False
    return not news or p["news"]


def _people(conn, q: str = "", plan: str = "", how: str = "", status: str = "", news: bool = False) -> list[dict]:
    """Everyone matching the search and the filters, staff first, then in the order they joined."""
    like = f"%{q.strip().lower()}%"
    # Only what the filters and the download use, so a big site's every account fits in memory.
    users = conn.execute("SELECT id, email, display_name, role, created_at, marketing_emails, email_confirmed_at, news_from_old_site FROM users "
                         "WHERE lower(email) LIKE ? OR lower(display_name) LIKE ? ORDER BY (role != 'learner') DESC, id",
                         (like, like)).fetchall()
    subs = {r["user_id"]: dict(r) for r in conn.execute(
        "SELECT user_id, tier, billing_interval, status, stripe_subscription_id, stripe_customer_id, current_period_end, "
        "trial_end, cancel_at_period_end, grant_tier, grant_until, reward_until, legacy_id FROM subscriptions")}
    people = (_person(dict(u), subs.get(u["id"])) for u in users)
    return [p for p in people if _matches(p, plan, how, status, news)]


def _filters_note(q: str, plan: str, how: str, status: str, news: bool) -> str:
    """The filters, for the decision log: whether there was a search but never its words, which are often a learner's
    email address, and moderators and reviewers read the log too."""
    chosen = (["a search"] if q.strip() else []) + [f"{k}={v}" for k, v in (("plan", plan), ("how", how), ("status", status)) if v]
    return ", ".join(chosen + (["agreed to news emails"] if news else []))


def _last_day(iso: str | None) -> str:
    """A given plan's last day, as the admin chose it: it's kept as the moment it ends, the next day at midnight."""
    if not iso:
        return ""
    from datetime import datetime, timedelta

    end = datetime.fromisoformat(iso)
    return (end - timedelta(seconds=1)).date().isoformat() if end.time() == end.min.time() else end.date().isoformat()


@router.get("/users.csv")
def export_users(q: str = "", plan: PlanFilter = "", how: HowFilter = "", status: StatusFilter = "", news: bool = False,
                 user: dict = Admin):
    """The accounts the People list's search and filters pick (every account, with none), as a CSV file (admins
    only): name, email, role, when they joined and whether they agreed to news emails, then their plan: the one they
    can use now, how they have it, their paid subscription and its state, and any plan given or rewarded. `news=1`
    keeps only those who agreed, for a mailing. Each download is in the decision log, with its filters."""
    with db.connect() as conn:
        people = _people(conn, q, plan, how, status, news)
        filters = _filters_note(q, plan, how, status, news)
        log(conn, user["id"], "user", user["id"], "export:users" + (":news" if news else ""),
            f"{len(people)} accounts" + (f" · {filters}" if filters else ""))
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Name", "Email", "Role", "Joined", "Agreed to news emails", "Plan", "How they have it", "Paid plan",
                "Billing", "Payment status", "Renews or ends", "Cancelling", "Given plan", "Given until", "Reward until",
                "Plan from the old site"])
    for p in people:
        r, sub, name = p["user"], p["sub"], p["plans"].plan
        ways = [w_ for w_, on in (("Paying", p["paid"] != "free"), ("Given", p["given"] != "free"),
                                  ("Referral reward", p["reward"] != "free")) if on]
        ends = ((sub["trial_end"] or sub["current_period_end"]) if sub["status"] == "trialing" else sub["current_period_end"]) \
            if p["live"] else None
        w.writerow([_cell(r["display_name"]), _cell(r["email"]), auth.role_of(r), (r["created_at"] or "")[:10],
                    "yes" if p["news"] else "no", name(p["tier"]).name, "; ".join(ways) or "Free",
                    name(sub["tier"]).name if p["subscribed"] else "", sub["billing_interval"].title() if p["subscribed"] else "",
                    STATUS_TEXT.get(sub["status"], sub["status"]) if p["subscribed"] else "", (ends or "")[:10],
                    "yes" if p["cancelling"] else "no",
                    name(p["given"]).name if p["given"] != "free" else "",
                    (_last_day(sub["grant_until"]) or "for good") if p["given"] != "free" else "",
                    (sub["reward_until"] or "")[:10] if p["reward"] != "free" else "", "yes" if p["old_site"] else "no"])
    tag = "-".join(v for v in (plan, how, status, "news" if news else "") if v)
    name = f"aieverytime-users{'-' + tag if tag else ''}-{db.now()[:10]}.csv"
    # A byte-order mark so Excel reads names with accents correctly.
    return Response("﻿" + out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


@router.get("/users/count")
def count_users(q: str = "", plan: PlanFilter = "", how: HowFilter = "", status: StatusFilter = "", news: bool = False,
                user: dict = Admin):
    """How many accounts the search and filters pick, and how many of those are on each plan (whatever the plan
    filter says), for the People list."""
    with db.connect() as conn:
        everyone = _people(conn, q, "", how, status, news)
    by_plan = {t: 0 for t in ("free", "digital", "plus", "pro", "insider", "teams")}
    for p in everyone:
        by_plan[p["tier"]] += 1
    total = sum(1 for p in everyone if _matches(p, plan, "", "", False))
    return {"total": total, "by_plan": by_plan, "paid": len(everyone) - by_plan["free"]}


@router.get("/users")
def find_users(q: str = "", plan: PlanFilter = "", how: HowFilter = "", status: StatusFilter = "", news: bool = False,
               offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200), user: dict = Admin):
    """People matching the search and the filters, a page at a time (50 to start with, as before)."""
    with db.connect() as conn:
        page = _people(conn, q, plan, how, status, news)[offset:offset + limit]
        ids = [p["user"]["id"] for p in page]
        full = {r["id"]: dict(r) for r in conn.execute(
            f"SELECT * FROM users WHERE id IN ({','.join('?' * len(ids))})", ids)} if ids else {}
    from app import billing, plans  # imported here: billing uses this module

    out = []
    for p in page:
        r = full[p["user"]["id"]]
        plan_now = billing.view(r)
        out.append({"id": r["id"], "email": r["email"], "display_name": r["display_name"], "role": auth.role_of(r),
                    "fixed": r["email"].lower() in settings.admin_emails, "ai_allowance": r["ai_allowance"],
                    "ai": usage.status(r), "plan": {"tier": plan_now["tier"], "name": plans.plan(plan_now["tier"]).name,
                                                    "subscription": plan_now["subscription"], "grant": plan_now["grant"],
                                                    "reward": plan_now["reward"]},
                    "imported": bool(r["legacy_id"]), "login_method": r["login_method"], "agreed_to_news": p["news"]})
    return out


class RoleChange(BaseModel):
    role: Literal["learner", "reviewer", "moderator", "admin"]


@router.post("/users/{user_id}/role")
def set_role(user_id: int, body: RoleChange, user: dict = Admin):
    with db.connect() as conn:
        target = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if target is None:
            raise HTTPException(404, "User not found")
        if target["email"].lower() in settings.admin_emails:
            raise HTTPException(409, "This admin is set in the server configuration (AIET_ADMIN_EMAILS)")
        if user_id == user["id"]:
            raise HTTPException(409, "Ask another admin to change your own role")
        conn.execute("UPDATE users SET role = ? WHERE id = ?", (body.role, user_id))
        log(conn, user["id"], "user", user_id, f"role:{body.role}")
    return {"id": user_id, "role": body.role}


class AllowanceChange(BaseModel):
    # Required, so a misspelt field can't reset anyone: null for the site's usual allowance, 0 for no
    # limit. Strict, so true and false aren't taken for numbers.
    ai_allowance: StrictInt | None = Field(..., ge=0, le=100_000)


@router.post("/users/{user_id}/allowance")
def set_allowance(user_id: int, body: AllowanceChange, user: dict = Admin):
    """Give a learner a daily AI allowance of their own, for a class or a paid plan, or take it away."""
    value = body.ai_allowance
    with db.connect() as conn:
        target = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if target is None:
            raise HTTPException(404, "User not found")
        if auth.role_of(dict(target)) == "admin":
            raise HTTPException(409, "Admins have no limit on AI requests")
        if target["ai_allowance"] == value:
            return usage.status(dict(target))
        conn.execute("UPDATE users SET ai_allowance = ? WHERE id = ?", (value, user_id))
        log(conn, user["id"], "user", user_id, f"allowance:{'usual' if value is None else value or 'no limit'}")
        notify(conn, user_id, "Your daily AI requests have changed: " + (
            "you're back to the usual allowance." if value is None else "you have no daily limit." if value == 0
            else f"you can now make {value} in any 24 hours."), paths.PROFILE)
        changed = dict(conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())
    return usage.status(changed)


@router.get("/log")
def decisions(kind: Literal["all", "decisions", "views", "exports"] = "all", offset: int = Query(0, ge=0),
              limit: int = Query(100, ge=1, le=500), user: dict = Depends(auth.current_user)):
    """The decision log, newest first: every staff decision, and each time an admin opened a person's details or
    conversation (views) or downloaded a list (exports). Admins also see the name of each person a line is about."""
    if auth.role_of(user) == "learner":
        raise HTTPException(403, "You don't have permission to do that")
    where = {"all": "1", "views": "l.action LIKE 'view:%'", "exports": "l.action LIKE 'export:%'",
             "decisions": "l.action NOT LIKE 'view:%' AND l.action NOT LIKE 'export:%'"}[kind]
    admin = auth.role_of(user) == "admin"
    with db.connect() as conn:
        rows = conn.execute(f"SELECT l.*, u.display_name AS staff_name, "
                            f"{'t.display_name' if admin else 'NULL'} AS target_name FROM moderation_log l "
                            "LEFT JOIN users u ON u.id = l.staff_id "
                            "LEFT JOIN users t ON l.target_type = 'user' AND t.id = l.target_id "
                            f"WHERE {where} ORDER BY l.id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return [dict(r) for r in rows]
