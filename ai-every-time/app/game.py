"""Game Mode: Learning City, the learner's courses as a platform game (static/game/play.html).

Each course is a world on a map, and each module a level: flashcards in blocks, quiz blocks, myths to jump on and
the module quiz as the fog at the end, all from that module. Its instructor writes a level's content once, from the
module's lessons (tutor.design_game_level), and everyone plays the same one; a module can also have content written
by hand in app/game_data/<course>-<module>.json. Modules open as they do on the course page (the first of every
course is free), plus any a perk has opened.

Points are kept here, not in the browser: each thing in a level earns its points once (a quiz block answered wrong
can still earn the rest later, by getting it right), the server checks every answer, and the module quiz's bonus
needs three right answers on record. So replaying a level is practice, and points can't be made up. They buy perks
that change the account for real (PERKS below), each with a limit.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app import auth, billing, catalog, companions, db, plans, tutor
from app.curriculum import lesson_brief

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/game")
User = Depends(auth.current_user)
HAND = Path(__file__).with_name("game_data")
START_COURSE = "ai-for-everyone"  # the world everyone starts with

# What a level holds (static/game/play.html lays out exactly these), and what each thing in it earns.
COUNTS = {"flash": 5, "quiz": 4, "myth": 4, "boss": 4, "spark": 40}
POINTS = {"flash": 20, "right": 50, "try": 10, "myth": 30, "spark": 10, "boss": 50, "clear": 100, "daily": 30, "daily_try": 10}
BOSS_TO_CLEAR = 3

# Perks: what they cost, what they do, and how often. Each is honoured where the thing it changes is decided
# (usage.allowance, billing.guide_access, billing.course_item_open, learning.record_activity, billing's reward plan).
PERKS = [
    {"id": "req", "name": "+5 AI requests today", "text": "Five more chats, lessons or quizzes with your companion in the next 24 hours.", "cost": 150, "icon": "bolt"},
    {"id": "freeze", "name": "Streak freeze", "text": "Miss a day without losing your streak. Keep up to 2.", "cost": 200, "icon": "ice"},
    {"id": "guide", "name": "One extra guide this month", "text": "Read one more guide in full this month, on top of your free ones.", "cost": 400, "icon": "book"},
    {"id": "module", "name": "Open a module for 7 days", "text": "Play and study a locked module of one of your courses for a week.", "cost": 600, "icon": "key"},
    {"id": "plus", "name": "A week of Plus", "text": "Every course, certificates and mock exams, for a week. Once every 90 days.", "cost": 1500, "icon": "crown"},
]
PERK = {p["id"]: p for p in PERKS}
MODULE_DAYS, PLUS_DAYS, PLUS_EVERY_DAYS, MOST_FREEZES, MOST_GUIDES = 7, 7, 90, 2, 3

WAIT_SECONDS = 20  # under the 100 seconds the proxy in front of the site allows a request
_jobs: dict[tuple[str, int], asyncio.Task] = {}
_failed: dict[tuple[str, int], float] = {}
RETRY_SECONDS = 1800


# ------------------------------------------------------------------ points


def balance(user_id: int) -> int:
    with db.connect() as conn:
        earned = conn.execute("SELECT COALESCE(SUM(points), 0) FROM game_points WHERE user_id = ?", (user_id,)).fetchone()[0]
        spent = conn.execute("SELECT COALESCE(SUM(cost), 0) FROM game_perks WHERE user_id = ?", (user_id,)).fetchone()[0]
    return earned - spent


def _award(user_id: int, item: str, points: int) -> int:
    """Record `points` for `item`, if that's more than it has earned before; the points newly earned."""
    with db.connect() as conn:
        before = conn.execute("SELECT points FROM game_points WHERE user_id = ? AND item = ?", (user_id, item)).fetchone()
        if before and before["points"] >= points:
            return 0
        conn.execute("INSERT INTO game_points (user_id, item, points, created_at) VALUES (?, ?, ?, ?) "
                     "ON CONFLICT (user_id, item) DO UPDATE SET points = excluded.points, created_at = excluded.created_at",
                     (user_id, item, points, db.now()))
    return points - (before["points"] if before else 0)


def _earned(user_id: int, prefix: str) -> dict[str, int]:
    with db.connect() as conn:
        rows = conn.execute("SELECT item, points FROM game_points WHERE user_id = ? AND item LIKE ?", (user_id, prefix + "%")).fetchall()
    return {r["item"][len(prefix):]: r["points"] for r in rows}


# ------------------------------------------------------------------ perks, as the rest of the site asks about them


def _perks(user_id: int, perk: str, since: str | None = None) -> list[dict]:
    with db.connect() as conn:
        q = "SELECT * FROM game_perks WHERE user_id = ? AND perk = ?" + (" AND claimed_at >= ?" if since else "")
        return [dict(r) for r in conn.execute(q, (user_id, perk, since) if since else (user_id, perk)).fetchall()]


def _ago(**kw) -> str:
    return (datetime.now(timezone.utc) - timedelta(**kw)).isoformat(timespec="seconds")


def extra_requests(user_id: int) -> int:
    """AI requests a perk adds to the learner's allowance right now (usage.allowance)."""
    return 5 * len(_perks(user_id, "req", _ago(hours=24)))


def extra_guides(user_id: int) -> int:
    """Guides a perk adds to this month's free ones (billing.guide_access)."""
    return len(_perks(user_id, "guide", db.now()[:7]))


def module_open(user_id: int, slug: str, m: int) -> bool:
    """Whether a perk has opened this module of this course for now (billing.course_item_open)."""
    with db.connect() as conn:
        return conn.execute("SELECT 1 FROM game_unlocks WHERE user_id = ? AND course_slug = ? AND module = ? AND until > ?",
                            (user_id, slug, m, db.now())).fetchone() is not None


def use_freeze(conn, user_id: int, yesterday: str, day_before: str) -> bool:
    """A missed day bridged with a banked streak freeze (learning.record_activity): only when the day before it was
    a study day, so the freeze keeps a streak going."""
    if conn.execute("SELECT 1 FROM activity WHERE user_id = ? AND day = ?", (user_id, yesterday)).fetchone():
        return False
    if not conn.execute("SELECT 1 FROM activity WHERE user_id = ? AND day = ?", (user_id, day_before)).fetchone():
        return False
    freeze = conn.execute("SELECT id FROM game_perks WHERE user_id = ? AND perk = 'freeze' AND used_at IS NULL ORDER BY id LIMIT 1",
                          (user_id,)).fetchone()
    if not freeze:
        return False
    conn.execute("UPDATE game_perks SET used_at = ?, note = ? WHERE id = ?", (db.now(), yesterday, freeze["id"]))
    conn.execute("INSERT OR IGNORE INTO activity (user_id, day) VALUES (?, ?)", (user_id, yesterday))
    return True


def _perk_state(user: dict) -> list[dict]:
    """Each perk, and whether the learner can claim it now (and if not, why)."""
    uid, tier = user["id"], billing.tier(user)
    paid_plus = plans.rank(tier) >= plans.rank("plus")
    out = []
    for p in PERKS:
        why = ""
        if p["id"] == "req" and _perks(uid, "req", _ago(hours=24)):
            why = "Claimed today"
        elif p["id"] == "freeze" and sum(1 for x in _perks(uid, "freeze") if not x["used_at"]) >= MOST_FREEZES:
            why = f"You have {MOST_FREEZES} saved"
        elif p["id"] == "guide" and (billing.unlocked(user, "guides") or extra_guides(uid) >= MOST_GUIDES):
            why = "Your plan has every guide" if billing.unlocked(user, "guides") else "The most for this month"
        elif p["id"] == "module" and billing.unlocked(user, "courses"):
            why = "Your plan opens every module"
        elif p["id"] == "plus" and (paid_plus or _perks(uid, "plus", _ago(days=PLUS_EVERY_DAYS))):
            why = "You have Plus or more" if paid_plus else "Once every 90 days"
        out.append(p | {"why": why})
    return out


# ------------------------------------------------------------------ levels


def _hand(slug: str, m: int) -> dict | None:
    path = HAND / f"{slug}-{m}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: data[k] for k in ("flash", "quiz", "myths", "boss")}


def _stored(slug: str, m: int) -> dict | None:
    if found := _hand(slug, m):
        return found
    with db.connect() as conn:
        row = conn.execute("SELECT spec FROM game_levels WHERE course_slug = ? AND module = ?", (slug, m)).fetchone()
    return json.loads(row["spec"]) if row else None


async def _make(slug: str, m: int) -> dict | None:
    pack = None
    try:
        course = catalog.course(slug)
        module = course.modules[m - 1]
        teacher = companions.starter(course.instructor_of(m)) or companions.starter(course.instructors[0])
        briefs = [lesson_brief(l) for l in catalog.find_module(catalog.module_id(slug, m)).lessons]
        pack = await tutor.design_game_level(companions.persona_for(teacher, None), course.title, module.title, briefs)
    except Exception:  # noqa: BLE001 - the map says to try again later
        log.exception("The game level for %s module %s couldn't be made", slug, m)
    if pack is None:
        _failed[(slug, m)] = time.monotonic()
        return None
    with db.connect() as conn:
        conn.execute("INSERT OR REPLACE INTO game_levels (course_slug, module, spec, created_at) VALUES (?, ?, ?, ?)",
                     (slug, m, json.dumps(pack), db.now()))
    return pack


def level_job(slug: str, m: int) -> asyncio.Task | None:
    key = (slug, m)
    if key in _jobs:
        return _jobs[key]
    if time.monotonic() - _failed.get(key, -RETRY_SECONDS) < RETRY_SECONDS:
        return None
    task = asyncio.get_running_loop().create_task(_make(slug, m))
    _jobs[key] = task
    task.add_done_callback(lambda _: _jobs.pop(key, None))
    return task


def _course_or_404(slug: str):
    found = catalog.course(slug)
    if found is None:
        raise HTTPException(404, "Course not found")
    return found


def _open(user: dict, slug: str, m: int) -> bool:
    return billing.course_item_open(user, catalog.lesson_id(slug, m, 1))


def _module_or_error(user: dict, slug: str, m: int):
    course = _course_or_404(slug)
    if not 1 <= m <= len(course.modules):
        raise HTTPException(404, "Module not found")
    if not _open(user, slug, m):
        raise billing.locked("courses")
    return course


# ------------------------------------------------------------------ the API


def _companion(user: dict) -> dict:
    """The learner's own companion, who plays alongside them: their primary one, else the starter course's lead."""
    from app import learning  # imported here: learning imports this module

    c = learning.teacher_for(user, None, None if user.get("primary_companion_id") else catalog.lesson_id(START_COURSE, 1, 1))
    p = c["persona"]
    return {"id": c["id"], "name": p["name"], "first": p["name"].split(" ")[0], "flag": p.get("flag", ""),
            "avatar": f"/api/companions/{c['id']}/avatar?v={c.get('updated_at') or ''}",
            "sig": (p.get("writing_style") or {}).get("signature_phrase", "")}


def _world(user: dict, slug: str) -> dict:
    course = catalog.course(slug)
    cleared = _earned(user["id"], f"{slug}:")
    with db.connect() as conn:
        stars = {r["module"]: r["stars"] for r in conn.execute(
            "SELECT module, stars FROM game_stars WHERE user_id = ? AND course_slug = ?", (user["id"], slug)).fetchall()}
    return {"slug": slug, "title": course.title, "level": course.level, "project": bool(course.project),
            "url": f"/courses/{slug}",
            "modules": [{"m": i, "title": mod.title, "lessons": [l.title for l in mod.lessons],
                         "lab": mod.lab.title if mod.lab else "", "open": _open(user, slug, i),
                         "perk": module_open(user["id"], slug, i) and not billing.unlocked(user, "courses"),
                         "free": i <= billing.FREE_MODULES, "cleared": f"{i}:clear:0" in cleared, "stars": stars.get(i, 0)}
                        for i, mod in enumerate(course.modules, 1)]}


@router.get("/state")
def state(user: dict = User):
    """Everything the map needs: the learner's companion, points, streak, worlds (their courses, the starter course
    first if they have none), perks and today's question."""
    from app import learning

    with db.connect() as conn:
        mine = [r["course_slug"] for r in conn.execute(
            "SELECT course_slug FROM course_enrollments WHERE user_id = ? ORDER BY enrolled_at", (user["id"],)).fetchall()]
        days = {r["day"] for r in conn.execute("SELECT day FROM activity WHERE user_id = ?", (user["id"],)).fetchall()}
        daily = conn.execute("SELECT correct FROM game_daily WHERE user_id = ? AND day = ?", (user["id"], _today(user))).fetchone()
    slugs = [s for s in dict.fromkeys(mine) if catalog.course(s)] or [START_COURSE]
    return {"companion": _companion(user), "points": balance(user["id"]),
            "streak": learning._streak(days, learning.local_now(user).date()),
            "worlds": [_world(user, s) for s in slugs], "perks": _perk_state(user),
            "daily": {"done": daily is not None, "right": bool(daily and daily["correct"])},
            "points_for": POINTS, "plan": billing.tier(user)}


@router.post("/levels/{slug}/{m}")
async def level(request: Request, slug: str, m: int, user: dict = User):
    """A module's level: written by its instructor the first time anyone plays it (the page asks again while it's
    being written), then the same for everyone. What the learner has already earned in it comes with it."""
    _module_or_error(user, slug, m)
    pack = _stored(slug, m)
    if pack is None:
        if request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none"):
            raise HTTPException(403, "Open Game Mode in AI Every Time.")
        job = level_job(slug, m)
        if job is None:
            raise HTTPException(503, "Your companion couldn't build this level just now. Try again in a little while.")
        done, _ = await asyncio.wait({job}, timeout=WAIT_SECONDS)
        if not done:
            return {"pending": True}
        pack = job.result()
        if pack is None:
            raise HTTPException(503, "Your companion couldn't build this level just now. Try again in a little while.")
    return {"pack": pack, "earned": _earned(user["id"], f"{slug}:{m}:"), "counts": COUNTS}


class Score(BaseModel):
    kind: str = Field(pattern=r"^(flash|quiz|myth|spark|boss|clear)$")
    i: int = Field(0, ge=0, le=60)
    choice: int | None = Field(None, ge=0, le=2)
    stars: int = Field(0, ge=0, le=3)
    many: list[int] = Field(default_factory=list, max_length=40)  # sparks, collected since the page last said


@router.post("/levels/{slug}/{m}/score")
def score(slug: str, m: int, body: Score, user: dict = User):
    """Something done in a level. Answers are checked here; each thing earns its points once."""
    from app import learning

    _module_or_error(user, slug, m)
    pack = _stored(slug, m)
    if pack is None:
        raise HTTPException(409, "This level isn't ready yet.")
    k, i, uid, base = body.kind, body.i, user["id"], f"{slug}:{m}:"
    if k == "spark" and body.many:
        if any(not 0 <= n < COUNTS["spark"] for n in body.many):
            raise HTTPException(422, "There's no such thing in this level.")
        got = sum(_award(uid, f"{base}spark:{n}", POINTS["spark"]) for n in set(body.many))
        learning.record_activity(user)
        return {"awarded": got, "right": None, "points": balance(uid)}
    if k != "clear" and i >= COUNTS[k]:
        raise HTTPException(422, "There's no such thing in this level.")
    right = None
    if k in ("quiz", "boss"):
        if body.choice is None:
            raise HTTPException(422, "Choose an answer.")
        q = pack["quiz" if k == "quiz" else "boss"][i]
        right = body.choice == q["ok"]
        worth = (POINTS["right"] if right else POINTS["try"]) if k == "quiz" else (POINTS["boss"] if right else 0)
    elif k == "clear":
        boss = _earned(uid, base + "boss:")
        if sum(1 for v in boss.values() if v >= POINTS["boss"]) < BOSS_TO_CLEAR:
            raise HTTPException(409, "Clear the module quiz first.")
        worth = POINTS["clear"]
        with db.connect() as conn:  # the best stars for the level, for the map (worth no points)
            conn.execute("INSERT INTO game_stars (user_id, course_slug, module, stars) VALUES (?, ?, ?, ?) "
                         "ON CONFLICT (user_id, course_slug, module) DO UPDATE SET stars = MAX(stars, excluded.stars)",
                         (uid, slug, m, max(1, body.stars)))
        i = 0
    else:
        worth = POINTS[k]
    got = _award(uid, f"{base}{k}:{i}", worth) if worth else 0
    learning.record_activity(user)
    return {"awarded": got, "right": right, "points": balance(uid)}


# ------------------------------------------------------------------ the daily question


def _today(user: dict) -> str:
    from app import learning

    return learning.local_now(user).date().isoformat()


def _daily_question(user: dict) -> tuple[str, int, int, dict] | None:
    """Today's question: one from a level of the learner's courses that's ready, the same all day."""
    with db.connect() as conn:
        mine = [r["course_slug"] for r in conn.execute("SELECT course_slug FROM course_enrollments WHERE user_id = ?", (user["id"],)).fetchall()]
    pool = []
    for slug in sorted(set(mine) | {START_COURSE}):
        if (course := catalog.course(slug)) is None:  # a course that has since gone
            continue
        for m in range(1, len(course.modules) + 1):
            if _open(user, slug, m) and (pack := _stored(slug, m)):
                pool += [(slug, m, n, q) for n, q in enumerate(pack["quiz"] + pack["boss"])]
    if not pool:
        return None
    pick = int(hashlib.sha256(f"{user['id']}:{_today(user)}".encode()).hexdigest(), 16) % len(pool)
    return pool[pick]


@router.get("/daily")
def daily(user: dict = User):
    found = _daily_question(user)
    if found is None:
        return {"question": None}
    slug, m, _, q = found
    return {"question": {"q": q["q"], "a": q["a"]}, "course": catalog.course(slug).title, "module": m}


class Answer(BaseModel):
    choice: int = Field(ge=0, le=2)


@router.post("/daily")
def answer_daily(body: Answer, user: dict = User):
    from app import learning

    found = _daily_question(user)
    if found is None:
        raise HTTPException(409, "There's no question today yet. Play a level first.")
    q, day = found[3], _today(user)
    right = body.choice == q["ok"]
    with db.connect() as conn:
        done = conn.execute("INSERT OR IGNORE INTO game_daily (user_id, day, correct) VALUES (?, ?, ?)",
                            (user["id"], day, int(right))).rowcount
    got = _award(user["id"], f"daily:{day}", POINTS["daily"] if right else POINTS["daily_try"]) if done else 0
    learning.record_activity(user)
    return {"right": right, "ok": q["ok"], "why": q["why"], "awarded": got, "points": balance(user["id"])}


# ------------------------------------------------------------------ claiming a perk


class Claim(BaseModel):
    course: str | None = None
    module: int | None = Field(None, ge=2, le=8)


@router.post("/perks/{perk}")
def claim(perk: str, body: Claim | None = None, user: dict = User):
    """Spend points on a perk, which takes effect straight away."""
    p = next((x for x in _perk_state(user) if x["id"] == perk), None)
    if p is None:
        raise HTTPException(404, "There's no such perk.")
    if p["why"]:
        raise HTTPException(409, p["why"])
    body = body or Claim()
    if perk == "module":
        if not body.course or not body.module:
            raise HTTPException(422, "Choose the module to open.")
        course = _course_or_404(body.course)
        if body.module > len(course.modules):
            raise HTTPException(404, "Module not found")
        if _open(user, body.course, body.module):
            raise HTTPException(409, "That module is already open for you.")
    uid = user["id"]
    with db.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")  # check the balance and spend in one go, so two taps can't both spend it
        earned = conn.execute("SELECT COALESCE(SUM(points), 0) FROM game_points WHERE user_id = ?", (uid,)).fetchone()[0]
        spent = conn.execute("SELECT COALESCE(SUM(cost), 0) FROM game_perks WHERE user_id = ?", (uid,)).fetchone()[0]
        if earned - spent < p["cost"]:
            raise HTTPException(409, f"That perk needs {p['cost']} points.")
        note = f"{body.course} module {body.module}" if perk == "module" else ""
        conn.execute("INSERT INTO game_perks (user_id, perk, cost, claimed_at, note) VALUES (?, ?, ?, ?, ?)",
                     (uid, perk, p["cost"], db.now(), note))
        if perk == "module":
            until = (datetime.now(timezone.utc) + timedelta(days=MODULE_DAYS)).isoformat(timespec="seconds")
            conn.execute("INSERT OR REPLACE INTO game_unlocks (user_id, course_slug, module, until) VALUES (?, ?, ?, ?)",
                         (uid, body.course, body.module, until))
        if perk == "plus":  # a week of Plus, after any reward time still to run (as referral rewards are)
            sub = billing.row(conn, uid)
            now = datetime.now(timezone.utc)
            start = max(now, datetime.fromisoformat(sub["reward_until"])) if sub["reward_until"] else now
            before = billing.effective_tier(sub)
            conn.execute("UPDATE subscriptions SET reward_until = ?, updated_at = ? WHERE user_id = ?",
                         ((start + timedelta(days=PLUS_DAYS)).isoformat(timespec="seconds"), db.now(), uid))
            billing._record_change(conn, uid, before, billing.effective_tier(billing.row(conn, uid)), "game")
    return {"points": balance(uid), "perks": _perk_state(user)}
