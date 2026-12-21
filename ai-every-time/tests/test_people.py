"""The Staff pages' detail for admins (app/people.py): a person's page and timeline, every conversation and the
messages in it, unfinished checkouts, and the people behind each number. Only admins see any of it; conversations
open only for an admin signed in on the site, never with a staff token; each look is in the decision log."""

from tests.test_app import signup
from tests.test_billing import run, sql
from tests.test_community import as_user
from tests.test_staff import admin_email  # noqa: F401  (a fixture)
from tests.test_staff_tokens import make, tool
from tests.test_usage import chat, starter


def ada_chats(client):
    """Ada joins, picks a starter companion and asks it something; then Boss, an admin, signs in."""
    ada = signup(client)
    companion = starter(client)
    client.post(f"/api/companions/{companion}/primary")
    assert chat(client, companion, "my secret question about pancakes").status_code == 200
    return ada, companion


def test_only_admins_see_people_and_conversations(client, admin_email):  # noqa: F811
    ada, companion = ada_chats(client)
    me = ada["user"]["id"] if "user" in ada else client.get("/api/me").json()["id"]
    for url in (f"/api/staff/people/{me}", f"/api/staff/people/{me}/activity", f"/api/staff/people/{me}/chats/{companion}",
                "/api/staff/conversations", "/api/staff/checkouts", "/api/staff/checkouts.csv", "/api/staff/drill/joined"):
        assert client.get(url).status_code == 403, url
    run("UPDATE users SET role = 'moderator' WHERE id = ?", me)
    for url in (f"/api/staff/people/{me}", f"/api/staff/people/{me}/chats/{companion}", "/api/staff/conversations"):
        assert client.get(url).status_code == 403, url  # moderators look into reports, not people


def test_an_admin_reads_a_person_and_their_conversation_and_it_is_logged(client, admin_email):  # noqa: F811
    _, companion = ada_chats(client)
    ada_id = client.get("/api/me").json()["id"]
    as_user(client, admin_email, "Boss")

    p = client.get(f"/api/staff/people/{ada_id}").json()
    assert p["profile"]["email"] == "ada@example.com" and p["summary"]["messages"] == 1 and p["summary"]["conversations"] == 1
    assert "pancakes" not in str(p)  # the page counts conversations; what was written opens with each one
    assert p["conversations"][0]["companion"]["id"] == companion and p["conversations"][0]["from_them"] == 1
    timeline = client.get(f"/api/staff/people/{ada_id}/activity").json()
    assert {e["kind"] for e in timeline["events"]} >= {"joined", "chat"}

    listing = client.get("/api/staff/conversations").json()
    assert listing["total"] == 1 and listing["rows"][0]["user_id"] == ada_id and "pancakes" not in str(listing)
    assert client.get("/api/staff/conversations?q=nobody-at-all").json()["total"] == 0
    assert client.get(f"/api/staff/conversations?companion={companion}").json()["total"] == 1

    t = client.get(f"/api/staff/people/{ada_id}/chats/{companion}").json()
    assert [m["role"] for m in t["messages"]][:1] == ["user"] and "pancakes" in t["messages"][0]["content"]
    assert t["counts"]["from_them"] == 1 and t["person"]["id"] == ada_id
    client.get(f"/api/staff/people/{ada_id}/chats/{companion}")  # a second look straight after isn't logged again
    client.get(f"/api/staff/people/{ada_id}")

    views = client.get("/api/staff/log?kind=views").json()
    assert sorted(v["action"] for v in views) == ["view:conversation", "view:person"]
    assert all(v["target_id"] == ada_id and v["target_name"] == "Ada" and "pancakes" not in v["note"] for v in views)
    assert client.get("/api/staff/log?kind=decisions").json() == []
    assert client.get(f"/api/staff/people/{ada_id}/chats/999999").status_code == 404
    assert client.get("/api/staff/people/999999").status_code == 404


def test_moderators_see_the_looks_in_the_log_but_not_names(client, admin_email):  # noqa: F811
    _, companion = ada_chats(client)
    ada_id = client.get("/api/me").json()["id"]
    as_user(client, admin_email, "Boss")
    client.get(f"/api/staff/people/{ada_id}/chats/{companion}")
    signup(client, email="mo@example.com", name="Mo")
    run("UPDATE users SET role = 'moderator' WHERE email = 'mo@example.com'")
    log = client.get("/api/staff/log").json()
    assert log[0]["action"] == "view:conversation" and log[0]["target_name"] is None


def test_conversations_never_open_with_a_staff_token(client, admin_email):  # noqa: F811
    _, companion = ada_chats(client)
    ada_id = client.get("/api/me").json()["id"]
    as_user(client, admin_email, "Boss")
    token = make(client)["token"]
    client.cookies.clear()
    assert client.get(f"/api/staff/people/{ada_id}/chats/{companion}", headers=tool(token)).status_code == 403
    assert client.get(f"/api/staff/people/{ada_id}", headers=tool(token)).status_code == 200
    assert client.get("/api/staff/log?kind=views", headers=tool(token)).json()[0]["note"].endswith("via token “Claude Code”")


def test_unfinished_checkouts_list_who_chose_a_plan_and_did_not_pay(client, admin_email):  # noqa: F811
    ada_chats(client)
    ada_id = client.get("/api/me").json()["id"]
    as_user(client, "kofi@example.com", "Kofi")
    kofi_id = client.get("/api/me").json()["id"]
    as_user(client, admin_email, "Boss")
    run("INSERT INTO subscriptions (user_id, created_at, updated_at) SELECT id, created_at, created_at FROM users "
        "WHERE id NOT IN (SELECT user_id FROM subscriptions)")
    run("UPDATE subscriptions SET intended_tier = 'plus', intended_interval = 'yearly', intended_at = ? WHERE user_id = ?",
        "2026-12-20T10:00:00+00:00", ada_id)
    # Kofi chose Plus and then bought Pro: he has a better plan, so his checkout counts as finished.
    run("UPDATE subscriptions SET intended_tier = 'plus', intended_interval = 'monthly', intended_at = ?, tier = 'pro', "
        "status = 'active', stripe_subscription_id = 'sub_k' WHERE user_id = ?", "2026-12-19T10:00:00+00:00", kofi_id)
    run("INSERT INTO email_log (user_id, kind, key, sent_at) VALUES (?, 'follow_up', ?, ?)", ada_id,
        "2026-12-20T10:00:00+00:00", "2026-12-21T11:00:00+00:00")

    c = client.get("/api/staff/checkouts").json()
    assert c["total"] == 1 and c["rows"][0]["user_id"] == ada_id and c["rows"][0]["plan"] == "Plus"
    assert c["rows"][0]["interval"] == "yearly" and c["rows"][0]["reminded_at"] and c["reminded"] == 1
    assert c["rows"][0]["messages"] == 1 and c["by_plan"][0]["count"] == 1
    assert client.get("/api/staff/checkouts?tier=pro").json()["total"] == 0
    p = client.get(f"/api/staff/people/{ada_id}").json()
    assert p["checkout"]["name"] == "Plus" and p["checkout"]["finished"] is False
    csv = client.get("/api/staff/checkouts.csv")
    assert csv.status_code == 200 and "ada@example.com" in csv.text and "kofi@example.com" not in csv.text
    assert client.get("/api/staff/log?kind=exports").json()[0]["action"] == "export:checkouts"
    assert client.get("/api/staff/analytics").json()["overview"]["checkouts_unfinished"] == 1


def test_drill_downs_name_the_people_behind_the_numbers(client, admin_email):  # noqa: F811
    _, companion = ada_chats(client)
    ada_id = client.get("/api/me").json()["id"]
    as_user(client, admin_email, "Boss")
    joined = client.get("/api/staff/drill/joined?days=7").json()
    assert {r["name"] for r in joined["rows"]} == {"Ada", "Boss"} and joined["columns"] == ["Joined", "Came from"]
    chatting = client.get("/api/staff/drill/chatting?days=7").json()
    assert [(r["id"], r["value"]) for r in chatting["rows"]] == [(ada_id, 1)]
    by_companion = client.get(f"/api/staff/drill/companion?days=7&key={companion}").json()
    assert by_companion["rows"][0]["companion_id"] == companion
    ai = client.get("/api/staff/drill/ai?days=7").json()
    assert ai["rows"] and ai["rows"][0]["id"] == ada_id
    for metric in ("active", "paying", "trialing", "given", "lessons", "quizzes", "turned_away", "notifications", "confirmed",
                   "unconfirmed", "news", "imported", "referrers", "designers", "payments", "game", "everyone"):
        assert client.get(f"/api/staff/drill/{metric}?days=30").status_code == 200, metric
    assert client.get("/api/staff/drill/plan?key=free").json()["rows"]
    assert client.get("/api/staff/drill/event?key=new").status_code == 200
    assert client.get("/api/staff/drill/source?key=direct&days=7").json()["rows"]
    assert client.get("/api/staff/drill/nonsense").status_code == 422
    assert client.get("/api/staff/drill/companion?key=abc").json()["rows"] == []


def test_staff_person_pages_load_as_pages(client):
    for address in ("/staff/people/3", "/staff/people/3/chats/12"):
        assert client.get(address).status_code == 200, address
    assert client.get("/staff/people/abc").status_code == 404
