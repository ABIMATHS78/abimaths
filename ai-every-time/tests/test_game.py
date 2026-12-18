"""Game Mode (app/game.py): levels made from modules, points kept on the server and earned once, the daily question,
and perks that change the account for real."""

import json
from datetime import date, timedelta

from tests.test_billing import me_id, paywall, plan, run, sql  # noqa: F401  (paywall is a fixture)
from tests.test_courses import SLUG
from tests.test_learning import onboard

START = "ai-for-everyone"


def level(client, slug=START, m=1):
    return client.post(f"/api/game/levels/{slug}/{m}", json={})


def score(client, body, slug=START, m=1):
    return client.post(f"/api/game/levels/{slug}/{m}/score", json=body)


def give_points(client, n):
    run("INSERT INTO game_points (user_id, item, points, created_at) VALUES (?, 'test:gift', ?, '2026-01-01')", me_id(client), n)


def test_everyone_starts_in_ai_for_everyone_with_their_companion(client):
    starter = onboard(client)
    s = client.get("/api/game/state").json()
    assert [w["slug"] for w in s["worlds"]] == [START]
    world = s["worlds"][0]
    assert world["title"].startswith("AI for Everyone") and len(world["modules"]) == 4
    assert world["modules"][0]["title"] == "What AI is, and how machines learn" and world["modules"][0]["lessons"]
    assert s["companion"]["id"] == starter["id"] and s["companion"]["avatar"].startswith(f"/api/companions/{starter['id']}/avatar")
    assert s["points"] == 0 and [p["id"] for p in s["perks"]] == ["req", "freeze", "guide", "module", "plus"]
    assert s["daily"] == {"done": False, "right": False}
    # Enrolling in a course makes it a world of its own, in the order they were joined.
    client.post(f"/api/courses/{SLUG}/enroll")
    assert [w["slug"] for w in client.get("/api/game/state").json()["worlds"]] == [SLUG]
    assert client.get("/game").status_code == 200 and client.get("/static/game/play.html").status_code == 200
    client.cookies.clear()
    assert client.get("/api/game/state").status_code == 401


def test_the_first_module_is_the_hand_written_level(client):
    onboard(client)
    from app import game

    r = level(client).json()
    hand = json.loads((game.HAND / f"{START}-1.json").read_text())
    assert r["pack"]["flash"] == hand["flash"] and r["pack"]["boss"] == hand["boss"]
    assert r["earned"] == {} and r["counts"]["spark"] == 40
    assert level(client, "no-such-course").status_code == 404
    assert level(client, START, 9).status_code == 404


def test_points_are_checked_and_earned_once(client):
    onboard(client)
    pack = level(client).json()["pack"]
    assert score(client, {"kind": "flash", "i": 0}).json()["awarded"] == 20
    assert score(client, {"kind": "flash", "i": 0}).json()["awarded"] == 0
    q = pack["quiz"][1]
    wrong = (q["ok"] + 1) % 3
    r = score(client, {"kind": "quiz", "i": 1, "choice": wrong}).json()
    assert r == {"awarded": 10, "right": False, "points": 30}
    assert score(client, {"kind": "quiz", "i": 1, "choice": q["ok"]}).json()["awarded"] == 40  # the rest, once it's right
    assert score(client, {"kind": "quiz", "i": 1, "choice": q["ok"]}).json()["awarded"] == 0
    assert score(client, {"kind": "quiz", "i": 2}).status_code == 422  # an answer is needed
    assert score(client, {"kind": "flash", "i": 5}).status_code == 422
    assert score(client, {"kind": "spark", "many": [0, 1, 1, 2]}).json()["awarded"] == 30
    assert score(client, {"kind": "spark", "many": [2, 40]}).status_code == 422
    assert score(client, {"kind": "myth", "i": 3}).json()["awarded"] == 30
    # The level's bonus needs three of the module quiz's questions answered right, on the server's record.
    assert score(client, {"kind": "clear", "stars": 3}).status_code == 409
    boss = pack["boss"]
    assert score(client, {"kind": "boss", "i": 0, "choice": (boss[0]["ok"] + 1) % 3}).json() == {"awarded": 0, "right": False, "points": 130}
    for i in range(3):
        assert score(client, {"kind": "boss", "i": i, "choice": boss[i]["ok"]}).json()["awarded"] == 50
    r = score(client, {"kind": "clear", "stars": 2}).json()
    assert r["awarded"] == 100 and r["points"] == 380
    assert score(client, {"kind": "clear", "stars": 3}).json()["awarded"] == 0
    assert level(client).json()["earned"]["quiz:1"] == 50
    module = client.get("/api/game/state").json()["worlds"][0]["modules"][0]
    assert module["cleared"] is True and module["stars"] == 3  # the best stars, worth nothing
    assert client.get("/api/game/state").json()["points"] == 380
    # Playing counts as a study day.
    assert sql("SELECT COUNT(*) AS n FROM activity WHERE user_id = ?", me_id(client))[0]["n"] == 1


def test_locked_modules_are_locked_in_the_game_too(client, paywall):
    onboard(client)
    assert level(client, START, 1).status_code == 200
    r = level(client, START, 2)
    assert r.status_code == 402 and r.headers["X-Plan-Needed"] == "plus"
    assert score(client, {"kind": "flash", "i": 0}, START, 2).status_code == 402
    modules = client.get("/api/game/state").json()["worlds"][0]["modules"]
    assert [m["open"] for m in modules] == [True, False, False, False] and modules[0]["free"] is True


def test_a_module_without_a_hand_written_level_gets_one_from_its_instructor(client):
    onboard(client)
    r = level(client, SLUG, 1).json()
    pack = r["pack"]
    assert [len(pack[k]) for k in ("flash", "quiz", "myths", "boss")] == [5, 4, 4, 4]
    assert all(len(q["a"]) == 3 and q["ok"] in (0, 1, 2) for q in pack["quiz"] + pack["boss"])
    stored = sql("SELECT spec FROM game_levels WHERE course_slug = ? AND module = 1", SLUG)
    assert json.loads(stored[0]["spec"]) == pack
    assert level(client, SLUG, 1).json()["pack"] == pack  # made once, then the same for everyone


def test_level_content_is_checked_and_mended():
    from app import tutor

    q = {"q": "Which?", "a": ["One", "Two", "Three"], "ok": 1, "why": "Because."}
    good = {"flash": [{"term": f"Term {i}", "text": "x" * 400} for i in range(6)], "quiz": [q] * 4,
            "myths": [{"myth": "M" * 50, "fact": "F"}] * 4, "boss": [q] * 4}
    pack = tutor.checked_pack(json.dumps(good))
    assert len(pack["flash"]) == 5 and len(pack["flash"][0][1]) <= 220 and len(pack["myths"][0][0]) <= 30
    assert pack["quiz"][0] == {"q": "Which?", "a": ["One", "Two", "Three"], "ok": 1, "why": "Because."}
    assert tutor.checked_pack(json.dumps(good | {"boss": [q] * 3})) is None
    assert tutor.checked_pack(json.dumps(good | {"quiz": [q | {"ok": 3}] * 4})) is None
    assert tutor.checked_pack("not json") is None


def test_the_daily_question_once_a_day(client):
    onboard(client)
    d = client.get("/api/game/daily").json()
    assert len(d["question"]["a"]) == 3 and "ok" not in d["question"] and d["course"].startswith("AI for Everyone")
    r = client.post("/api/game/daily", json={"choice": 0}).json()
    assert r["awarded"] == (30 if r["right"] else 10) and r["ok"] in (0, 1, 2) and r["why"]
    assert client.post("/api/game/daily", json={"choice": r["ok"]}).json()["awarded"] == 0
    assert client.get("/api/game/state").json()["daily"]["done"] is True


def test_perks_cost_points_and_change_the_account(client, paywall, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "plan_allowances", {"free": 1})
    monkeypatch.setattr(settings, "free_guides", 2)
    onboard(client)
    assert client.post("/api/game/perks/req").status_code == 409  # no points yet
    give_points(client, 3000)
    # Five more AI requests for a day, once a day.
    assert client.post("/api/game/perks/req").json()["points"] == 2850
    assert client.get("/api/me").json()["ai_allowance"]["limit"] == 6
    assert client.post("/api/game/perks/req").json()["detail"] == "Claimed today"
    # A module of a course, for a week: the course opens it, and the game.
    lesson = f"/api/lessons/course-{SLUG}-2-1"
    assert client.get(lesson).status_code == 402
    assert client.post("/api/game/perks/module", json={}).status_code == 422
    assert client.post("/api/game/perks/module", json={"course": SLUG, "module": 2}).status_code == 200
    assert client.get(lesson).status_code == 200 and level(client, SLUG, 2).status_code == 200
    assert client.post("/api/game/perks/module", json={"course": SLUG, "module": 2}).json()["detail"] == "That module is already open for you."
    client.post(f"/api/courses/{SLUG}/enroll")
    world = client.get("/api/game/state").json()["worlds"][0]
    assert world["modules"][1]["open"] is True and world["modules"][1]["perk"] is True
    # One more guide this month.
    assert client.post("/api/game/perks/guide").status_code == 200
    assert plan(client)["guides"] == {"limit": 3, "left": 3}
    # A week of Plus, once every 90 days, and not for someone who has it.
    assert client.post("/api/game/perks/plus").json()["points"] == 3000 - 150 - 600 - 400 - 1500
    assert plan(client)["tier"] == "plus" and plan(client)["reward"]["tier"] == "plus"
    state = client.get("/api/game/state").json()
    assert {p["id"]: p["why"] for p in state["perks"]}["plus"] == "You have Plus or more"
    assert {p["id"]: p["why"] for p in state["perks"]}["module"] == "Your plan opens every module"
    assert client.post("/api/game/perks/nothing").status_code == 404
    assert len(sql("SELECT * FROM subscription_events WHERE source = 'game'")) == 1


def test_a_streak_freeze_bridges_a_missed_day(client):
    onboard(client)
    give_points(client, 500)
    uid = me_id(client)
    today = date.today()
    for back in (2, 3):
        run("INSERT INTO activity (user_id, day) VALUES (?, ?)", uid, (today - timedelta(days=back)).isoformat())
    assert client.post("/api/game/perks/freeze").status_code == 200
    assert client.post("/api/game/perks/freeze").status_code == 200
    assert client.post("/api/game/perks/freeze").json()["detail"] == "You have 2 saved"
    level(client)
    score(client, {"kind": "flash", "i": 0})  # today's first study: yesterday is bridged with one freeze
    assert client.get("/api/game/state").json()["streak"] == 4
    used = sql("SELECT used_at, note FROM game_perks WHERE perk = 'freeze' ORDER BY id")
    assert used[0]["note"] == (today - timedelta(days=1)).isoformat() and used[1]["used_at"] is None


def test_the_game_is_in_the_learners_data_export(client):
    onboard(client)
    level(client)
    score(client, {"kind": "flash", "i": 0})
    data = client.get("/api/me/export").json()
    assert data["game_mode"]["points"][0]["item"] == f"{START}:1:flash:0"
