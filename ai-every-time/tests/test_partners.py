"""The partner offers the site pops up: static/partners/partners.json, built from the CJ partner sheet by
scripts/partners/build.py, and shown by partnerOffers in static/app.js."""
import json
import re
from datetime import datetime
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "static"
PARTNERS = json.loads((STATIC / "partners" / "partners.json").read_text())["partners"]


def test_every_partner_is_complete_and_links_through_cj():
    ids = [p["id"] for p in PARTNERS]
    assert len(PARTNERS) >= 80 and len(ids) == len(set(ids))
    css = (STATIC / "styles.css").read_text()
    for p in PARTNERS:
        assert p["name"] and p["pitch"] and p["about"] and p["category"], p["id"]
        assert re.fullmatch(r"https://www\.(jdoqocy|anrdoezrs|tkqlhce|dpbolvw|kqzyfj)\.com/click-\d+-\d+", p["url"]), p["id"]
        assert f".pad.g-{p['group']} {{" in css, p["group"]  # its colour family has colours
        assert p["weight"] >= 1 and re.fullmatch(r"#[0-9a-f]{6}", p["logo_bg"])
        assert p["logo"] is None or (STATIC / p["logo"].removeprefix("/static/")).is_file(), p["id"]
        if offer := p["offer"]:
            assert offer["headline"] and len(offer["headline"]) <= 45, p["id"]  # fits the card on a phone
            assert offer["code"] is None or re.fullmatch(r"[A-Z0-9-]+", offer["code"]), p["id"]
            for key in ("starts", "ends"):
                assert offer[key] is None or datetime.fromisoformat(offer[key]).tzinfo, p["id"]


def test_partners_left_out_stay_out():
    names = {p["name"] for p in PARTNERS}
    assert not names & {"Restoro", "ValueClick Promotions UK", "VCM_SamsungGlobal"}


def test_the_site_serves_them_and_the_app_shows_them(client):
    r = client.get("/static/partners/partners.json")
    assert r.status_code == 200 and r.json()["partners"][0]["url"].startswith("https://")
    logo = next(p["logo"] for p in PARTNERS if p["logo"])
    assert client.get(logo).status_code == 200
    app = (STATIC / "app.js").read_text()
    assert '"/static/partners/partners.json"' in app and "partnerOffers();" in app
    assert 'rel="sponsored noopener"' in app and "Sponsored" in app  # marked as an ad, for people and search engines
