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
# Their own face for the 3D companion, where there's a cut-out of it (cut_heads.py), with the colour of the jacket
# they wear in the picture for the body under it.
HEADS = Path(sys.argv[1]).parent / "heads" / "heads.json"
if HEADS.exists():
    for k, h in json.loads(HEADS.read_text()).items():
        if k in people:
            people[k]["head"] = {"skin": people[k]["spec"]["skin"], "jacket": h["jacket"], "shirt": "#f4f2ee"}
missing = [k for k, v in people.items() if not v["city"]]
data = {"people": people, "courses": {c: COURSES[c] for c in sorted(used)}}
Path(sys.argv[1]).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
print(len(people), "companions,", len(used), "courses; no city for", len(missing), ":", missing[:12])
for k in ["amahle-ndlovu", "kwame-asante", "zawadi-mutembo", "mojeed-abisiga", "lasse-makinen"]:
    if k in people:
        print(k, people[k]["role"], "|", people[k]["city"], "|", people[k]["courses"])
