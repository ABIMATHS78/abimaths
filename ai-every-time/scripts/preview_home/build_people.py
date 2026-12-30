"""Build companions.json for the home page preview: every starter companion, with what the page shows and does.

Run from ai-every-time/ with the app's Python:  python scripts/preview_home/build_people.py static/preview/home/live/companions.json
Names, countries, expertise, signature phrases and looks come from app/starter_companions.py; courses come from
app/course_data (the courses each one teaches first, then courses for their expertise).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
from app.starter_companions import STARTERS  # noqa: E402

COURSES = {}
TAUGHT = {}
for f in sorted(Path("app/course_data").glob("*.json")):
    d = json.loads(f.read_text())
    if not isinstance(d, dict) or "modules" not in d:
        continue
    n = sum(len(m["lessons"]) for m in d["modules"])
    COURSES[d["slug"]] = [d["title"], d["category"], d["level"].capitalize(), len(d["modules"]), n]
    for i, who in enumerate(d.get("instructors", [])):
        TAUGHT.setdefault(who, []).append((i, d["slug"]))

FOR = {
    "Data Science": ["data-analysis-python-pandas", "statistics-for-data-science", "data-visualisation-python", "python-for-data-science"],
    "Machine Learning Foundations": ["machine-learning-foundations", "ai-for-everyone", "feature-engineering-model-evaluation", "classical-classification-clustering"],
    "AI Ethics & Safety": ["ai-ethics-governance", "explainable-ai-interpretation", "securing-llm-applications"],
    "AI for Business": ["ai-strategy-for-leaders", "ai-at-work-productivity", "ai-for-small-business"],
    "Prompt Engineering": ["prompt-engineering", "prompting-llm-application-design", "generative-ai-fundamentals"],
    "Large Language Models": ["transformers-and-llms", "fine-tuning-open-llms", "efficient-llm-inference"],
    "Computer Vision": ["computer-vision-cnns", "deep-learning-pytorch", "training-deep-neural-networks"],
    "AI Agents": ["rag-and-agentic-systems", "genai-design-patterns", "prompting-llm-application-design"],
    "Math for AI": ["probability-statistics-foundations", "practical-statistics-data-science", "ml-from-scratch"],
    "Natural Language Processing": ["nlp-foundations-python", "text-representation", "statistical-nlp"],
    "MLOps & Deployment": ["mlops-mlflow", "model-serving-deployment", "ml-monitoring-drift"],
    "Generative AI for Creators": ["generative-ai-fundamentals", "prompt-engineering", "foundation-models-engineering"],
    "Robotics": ["reinforcement-learning", "computer-vision-cnns", "deep-learning-pytorch"],
    "AI Policy & Regulation": ["eu-ai-act-compliance", "ai-ethics-governance", "ai-strategy-for-leaders"],
}
# The eight in the first version keep the courses chosen for them by hand.
KEEP = {
    "amahle-ndlovu": ["ai-for-everyone", "ai-ethics-governance", "explainable-ai-interpretation", "data-analysis-python-pandas", "statistics-for-data-science"],
    "kwame-asante": ["ai-for-everyone", "deep-learning-pytorch", "computer-vision-cnns", "time-series-forecasting", "ai-for-small-business"],
    "annika-lindqvist": ["ai-ethics-governance", "explainable-ai-interpretation", "ai-strategy-for-leaders", "ai-for-everyone", "securing-llm-applications"],
    "arjun-sharma": ["rag-and-agentic-systems", "ai-at-work-productivity", "ai-strategy-for-leaders", "prompt-engineering", "ai-for-small-business"],
    "hiroshi-yamada": ["mlops-mlflow", "model-serving-deployment", "ml-monitoring-drift", "computer-vision-cnns", "ai-for-everyone"],
    "valentina-lopez": ["ai-for-small-business", "data-analysis-python-pandas", "time-series-forecasting", "ai-strategy-for-leaders", "ai-at-work-productivity"],
    "chloe-tremblay": ["transformers-and-llms", "prompting-llm-application-design", "fine-tuning-open-llms", "deep-learning-pytorch", "prompt-engineering"],
    "aroha-ngata": ["ai-ethics-governance", "securing-llm-applications", "explainable-ai-interpretation", "ai-for-everyone", "data-analysis-python-pandas"],
}
TZ = {
    "Afghanistan": "Asia/Kabul", "Algeria": "Africa/Algiers", "Argentina": "America/Argentina/Buenos_Aires", "Australia": "Australia/Sydney",
    "Azerbaijan": "Asia/Baku", "Belgium": "Europe/Brussels", "Bolivia": "America/La_Paz", "Brazil": "America/Sao_Paulo",
    "Burkina Faso": "Africa/Ouagadougou", "Canada": "America/Toronto", "Chile": "America/Santiago", "China": "Asia/Shanghai",
    "Colombia": "America/Bogota", "Costa Rica": "America/Costa_Rica", "Czech Republic": "Europe/Prague", "Côte d'Ivoire": "Africa/Abidjan",
    "Ecuador": "America/Guayaquil", "Egypt": "Africa/Cairo", "Eswatini": "Africa/Mbabane", "Fiji": "Pacific/Fiji", "Finland": "Europe/Helsinki",
    "France": "Europe/Paris", "French Polynesia": "Pacific/Tahiti", "Ghana": "Africa/Accra", "Greece": "Europe/Athens",
    "Guatemala": "America/Guatemala", "Guinea": "Africa/Conakry", "Hawaii / USA Pacific": "Pacific/Honolulu", "Hungary": "Europe/Budapest",
    "Iceland": "Atlantic/Reykjavik", "India": "Asia/Kolkata", "Ireland": "Europe/Dublin", "Italy": "Europe/Rome", "Jamaica": "America/Jamaica",
    "Japan": "Asia/Tokyo", "Jordan": "Asia/Amman", "Kazakhstan": "Asia/Almaty", "Lesotho": "Africa/Maseru", "Malaysia": "Asia/Kuala_Lumpur",
    "Mali": "Africa/Bamako", "Mexico": "America/Mexico_City", "Mongolia": "Asia/Ulaanbaatar", "Morocco": "Africa/Casablanca",
    "Myanmar": "Asia/Yangon", "New Zealand": "Pacific/Auckland", "Nigeria": "Africa/Lagos", "Norway": "Europe/Oslo", "Pakistan": "Asia/Karachi",
    "Peru": "America/Lima", "Poland": "Europe/Warsaw", "Portugal": "Europe/Lisbon", "Romania": "Europe/Bucharest", "Russia": "Europe/Moscow",
    "Russia / Antarctic Station": "Antarctica/Vostok", "Saudi Arabia": "Asia/Riyadh", "Senegal": "Africa/Dakar", "Serbia": "Europe/Belgrade",
    "Slovakia": "Europe/Bratislava", "South Africa": "Africa/Johannesburg", "South Korea": "Asia/Seoul", "Spain": "Europe/Madrid",
    "Sri Lanka": "Asia/Colombo", "Sweden": "Europe/Stockholm", "Sweden / Antarctic Station": "Antarctica/Troll", "Taiwan": "Asia/Taipei",
    "Tajikistan": "Asia/Dushanbe", "Tanzania": "Africa/Dar_es_Salaam", "Thailand": "Asia/Bangkok", "Turkey": "Europe/Istanbul",
    "UAE": "Asia/Dubai", "USA": "America/New_York", "Uzbekistan": "Asia/Tashkent", "Venezuela": "America/Caracas", "Vietnam": "Asia/Ho_Chi_Minh",
    "Zambia": "Africa/Lusaka", "Zimbabwe": "Africa/Harare",
}
WHO = re.compile(r"^\S+ (?:is|was) (?:an? )?(?P<role>[^,.;:]+?) (?:from|in|at|based in|on) (?:the )?(?P<place>[A-ZÀ-Ý][\w'’\-À-ÿ]+(?: [A-ZÀ-Ý][\w'’\-À-ÿ]+)*)")


# ---------------------------------------------------------------- 3D looks
# The Rocketbox people a look can use (GDAI City's wardrobe): faces of each body frame, the ones under a covering, the
# ones whose hair another face can wear.
FACES = {
    "female": ["business_female_01", "business_female_02", "business_female_03", "business_female_04", "female_adult_01",
               "female_adult_02", "female_adult_05", "female_adult_06", "female_adult_07", "female_adult_09", "female_adult_10",
               "female_adult_11", "female_adult_14", "female_adult_15", "female_party_02", "medical_female_02",
               "construction_female_01"],
    "male": ["business_male_01", "business_male_02", "business_male_03", "business_male_04", "business_male_05",
             "business_male_06", "male_adult_02", "male_adult_03", "male_adult_04", "male_adult_05", "male_adult_07",
             "male_adult_08", "male_adult_12", "male_adult_13", "male_adult_14", "male_adult_15", "male_adult_18",
             "male_adult_19", "male_adult_21", "medical_male_03", "construction_male_03"],
}
COVERED = {"female_adult_06", "female_adult_10"}
HAIRLESS = {"female_adult_10", "construction_female_01", "business_male_04", "business_male_05", "business_male_06",
            "male_adult_12", "male_adult_13", "male_adult_14", "male_adult_15", "male_adult_18", "male_adult_19",
            "male_adult_21", "medical_male_03", "construction_male_03"}


def _hex(c, default=""):
    return c.lower() if isinstance(c, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", c or "") else default


def _shade(hexc, k):
    """A colour k times as bright (in linear light): the page lights the 3D clothes, which the photo's colours already are."""
    if not hexc:
        return hexc
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    def srgb(c):
        return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return "#" + "".join(f"{round(max(0, min(1, srgb(lin(int(hexc[i:i + 2], 16) / 255) * k))) * 255):02x}" for i in (1, 3, 5))


def look_for(a):
    """GDAI City's Look (shared/metaverse/look.ts) for a companion, from what was matched to their picture."""
    frame = a["frame"]
    face = a["face"] if a["face"] in FACES[frame] else FACES[frame][0]
    if face in COVERED and a["cover"] == "none":
        face = a["face2"] if a.get("face2") in FACES[frame] and a["face2"] not in COVERED else FACES[frame][0]
    hair = a["hair"] if a["hair"] in ("none", "bald") else ""
    colors = {"skin": _hex(a["skin"]), "hair": _hex(a["hairColour"]), "eyes": _hex(a["eyes"]),
              "shoes": _hex(a["shoesColour"]), "bottom1": _hex(a["trousersColour"])}
    if frame == "female":
        if a["jacket"]:
            top = "business_female_01"
            colors.update(top1=_hex(a["jacketColour"]), top2=_hex(a["shirtColour"]))
        else:
            top = "female_adult_02"
            colors.update(top1=_hex(a["shirtColour"]))
        bottom = "business_female_03" if a.get("skirt") else "business_female_01"
        shoes = "business_female_01"
    else:
        top = "business_male_02"
        if a["jacket"]:
            top = "business_male_01"                    # its tie is a colour of its own (top3): theirs, or none
            colors.update(top1=_hex(a["jacketColour"]), top2=_hex(a["shirtColour"]),
                          top3=_hex(a.get("tie", "")) or _hex(a["shirtColour"]))
        else:
            top = "business_male_06"
            colors.update(top1=_hex(a["shirtColour"]))
        bottom, shoes = "business_male_02", "business_male_01"
    beard = a["beard"] if frame == "male" else "none"
    if beard != "none":
        colors["beard"] = _hex(a["beardColour"], colors["hair"])
    cover = a["cover"] if frame == "female" else "none"
    if cover != "none":
        colors["cover"] = _hex(a["coverColour"])
    lips = max(0.0, min(1.0, float(a.get("lipstick", 0) or 0)))
    if lips > 0.25:
        colors["lips"] = _hex(a["lips"])
    # under the page's light: suits and trousers a little darker, so they come out the photo's colour
    for k in ("top1", "bottom1"):
        if colors.get(k):
            colors[k] = _shade(colors[k], 0.82)
    # the eyelids in their own skin (the stock face's lids are another colour; they show when the eyes close)
    if colors.get("skin"):
        colors["eyeshadow"] = _shade(colors["skin"], 0.8)
    look = {"frame": frame, "face": face, "hair": hair, "outfit": "", "top": top, "bottom": bottom, "shoes": shoes,
            "cover": cover, "hat": "none", "glasses": a["glasses"], "extras": [], "beard": beard,
            "colors": {k: v for k, v in colors.items() if v},
            "makeup": {"lips": round(lips, 2), "eyeshadow": 0.9, "blush": 0},
            "build": {"weight": 0, "muscle": 0, "height": 0}}
    if a.get("gele"):
        look["gele"] = _hex(a["gele"])            # a head-tie GDAI City doesn't have: made in live/person3d.js
    if a.get("hightop"):
        look["hightop"] = _hex(a["hightop"])      # a high-top haircut, made there too
    return look


def courses_for(slug, expertise):
    if slug in KEEP:
        return KEEP[slug]
    out = [c for _, c in sorted(TAUGHT.get(slug, []))]
    lists = [FOR.get(e, []) for e in expertise]
    for i in range(4):
        for lst in lists:
            if i < len(lst):
                out.append(lst[i])
    out += ["ai-for-everyone", "generative-ai-fundamentals", "prompt-engineering"]
    seen, picked = set(), []
    for c in out:
        if c in COURSES and c not in seen:
            seen.add(c); picked.append(c)
    return picked[:5]


def gender_of(p) -> str:
    bio = f" {p.bio.lower()} "
    she = len(re.findall(r"\b(she|her|hers|herself)\b", bio))
    he = len(re.findall(r"\b(he|him|his|himself)\b", bio))
    if she != he:
        return "f" if she > he else "m"
    return "f" if p.voice.pitch > 1 else "m"


people, used = {}, set()
for slug, s in STARTERS.items():
    p, a = s.persona, s.persona.avatar
    m = WHO.match(p.bio)
    if s.real_person:
        role, place = "Modelled on our founder", p.country
    elif m:
        role, place = m["role"].strip(), m["place"].strip()
        role = role[0].upper() + role[1:]
    else:
        role, place = p.expertise[0], p.country
    if len(role) > 34:  # keep the card tidy
        role = p.expertise[0]
    cs = courses_for(slug, p.expertise)
    used.update(cs)
    people[slug] = {
        "name": p.name, "role": role, "city": place if place != p.country else "", "country": p.country,
        "tz": TZ.get(p.country, "UTC"), "tags": p.expertise[:2], "hello": p.writing_style.signature_phrase,
        "spec": {"skin": a.skin, "style": a.hair_style, "hair": a.hair_color, "accessory": a.accessory,
                 "accessoryColour": a.accessory_color, "colours": [a.background, a.shirt]},
        "courses": cs, "real": s.real_person,
        # How they sound when the page reads their lines aloud: their profile's accent, rate and pitch, and whether the
        # browser should pick a woman's or a man's voice (the bio's pronouns; where it has none, the pitch, which is
        # above 1 for the companions written as women).
        "voice": {"lang": p.voice.lang, "rate": p.voice.rate, "pitch": p.voice.pitch, "gender": gender_of(p)},
    }
# Their 3D person (live/person3d.js): built from the GDAI City people (Microsoft Rocketbox, live/people/), with the
# face, hair, colours and clothes matched to their picture (companion_looks.json, see the README).
people_looks = json.loads((Path(__file__).parent / "companion_looks.json").read_text())
# Their own face from their photo, where scripts/preview_home/photo_faces/ has made one (live/faces3d/): the page uses it
# instead of the stock face's own, if it was made for the face the look uses.
LIVE = Path(sys.argv[1]).resolve().parent
photo_faces_index = LIVE / "faces3d" / "index.json"
photo_faces = json.loads(photo_faces_index.read_text()) if photo_faces_index.exists() else {}
for k in people:
    if k in people_looks:
        people[k]["look"] = look_for(people_looks[k])
        pf = photo_faces.get(k)
        if pf and pf["face"] == people[k]["look"]["face"] and (LIVE / pf["tex"]).exists() and (LIVE / pf["shape"]).exists():
            people[k]["look"]["photo"] = pf
            # the skin colour measured on the photo's face as the fit saw it (so the face, neck and hands match it)
            if pf.get("skin"):
                cols = people[k]["look"]["colors"]
                cols["skin"] = pf["skin"]
                cols["eyeshadow"] = _shade(pf["skin"], 0.8)
        # A look made in Blender (scripts/preview_home/blender/: a refined photo face and a high-top), where there is
        # one, kept apart as look.blender: the page uses it only when its address asks (?mojeed=blender), so it can be
        # tried on the live site before it replaces the look everyone sees.
        bl_path = LIVE / "faces3d" / f"{k}-blender.json"
        look = people[k]["look"]
        if bl_path.exists() and look.get("photo"):
            bl = json.loads(bl_path.read_text())
            if all((LIVE / bl[f]).exists() for f in ("tex", "shape")):
                over = {"photo": {f: bl[f] for f in ("tex", "shape", "skin", "blink", "eyeShift") if f in bl}}
                if bl.get("skin"):
                    over["colors"] = {"skin": bl["skin"], "eyeshadow": _shade(bl["skin"], 0.8)}
                # the high-top model where the look has a high-top; else the page makes a simple one
                if look.get("hightop") and bl.get("hightopModel") and (LIVE / bl["hightopModel"]).exists():
                    over["hightopModel"] = bl["hightopModel"]
                if people_looks[k].get("blender") == "default":
                    # made the look everyone sees (companion_looks.json "blender": "default"), as app.js applies it
                    look.update({**over, "colors": {**look["colors"], **over.get("colors", {})},
                                 "photo": {**look["photo"], **over["photo"]}})
                else:
                    look["blender"] = over
missing = [k for k, v in people.items() if not v["city"]]
data = {"people": people, "courses": {c: COURSES[c] for c in sorted(used)}}
Path(sys.argv[1]).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
print(len(people), "companions,", len(used), "courses; no city for", len(missing), ":", missing[:12])
for k in ["amahle-ndlovu", "kwame-asante", "zawadi-mutembo", "mojeed-abisiga", "lasse-makinen"]:
    if k in people:
        print(k, people[k]["role"], "|", people[k]["city"], "|", people[k]["courses"])
