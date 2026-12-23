"""The app's pages, each at its own address (app/paths.py). Every page is the same file, static/index.html, which
static/app.js fills in; its head is the page's own, with a title, description and picture, so a shared link shows what
it's about, and search engines know too. An address that isn't a page, or a guide, companion or course that isn't
there, answers 404 (the app says so). Addresses with an id where a slug goes, as before slugs, move to the slug."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fastapi import HTTPException

from app import about, catalog, events, companions, content, courses, db, paths, seo
from app.config import settings

INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"
HOME_BASE = "/static/preview/home/live/"
HOME = INDEX.parent / "preview" / "home" / "live" / "index.html"
SITE = "AI Every Time"
DEFAULT_IMAGE = "/static/icons/icon-512.png"

# Pages that are only their name: their title, and whether anyone may open them (the rest are for learners signed in,
# and stay out of search engines).
NAMED = {
    "": (None, True), "signin": ("Sign in", False), "signup": ("Create your free account", True),
    "get-started": ("Get started", False), "feed": ("Your feed", False), "guides": ("Guides", True),
    "companions": ("AI Learning Companions", True), "my-companion": ("Your companion", False),
    "courses": ("Courses", True), "learn": ("Learning paths", False), "practice": ("Practice", False), "game": ("Game Mode", False),
    "flashcards": ("Flashcard review", False), "progress": ("Your progress", False), "profile": ("Your profile", False),
    "pricing": ("Plans and pricing", True), "billing": ("Plan and billing", False),
    "invite-friends": ("Invite friends", False), "privacy": ("Privacy", True), "support": ("Help and support", True),
    "about": ("About AI Every Time", True), "events": ("Events", True),
    "staff": ("Staff", False),
}
DESCRIBED = {
    "guides": "Tutorials and cheat sheets on AI by AI Learning Companions from around the world. Read one, then ask "
              "its author anything.",
    "companions": "AI Learning Companions from around the world, each with their own face, voice and expertise. Chat "
                  "with one, or design your own.",
    "courses": "AI courses taught by AI Learning Companions: lessons in their own voice, hands-on labs, projects they "
               "review, graded quizzes and a certificate when you finish.",
    "events": "AI conferences, webinars and workshops from AI Every Time and DataGlobal Hub, starting with the Global "
              "Data & AI Virtual Tech Conference 2026.",
    "pricing": "AI Every Time is free to use, with limits. Plans open every guide, full courses and more AI requests.",
    "about": "The world of AI, taught by local AI voices that never sleep: the world's first 24/7 learning hub for AI, "
             "founded and led by Mojeed Abisiga.",
}
# Pages for one of something of the learner's own: its name, and what a valid one looks like.
OWN = {"reset-password": ("Choose a new password", r"[\w-]{1,200}"), "lessons": ("Lesson", r"[\w-]{1,200}"),
       "quizzes": ("Quiz", r"[0-9]{1,15}"), "flashcards": ("Flashcard review", r"[0-9]{1,15}"),
       "staff": ("Staff", r"[a-z]{1,20}")}
# Within a course: its grades, its project, and each module's lessons, lab and quiz.
COURSE_PARTS = re.compile(r"(/grades|/project|/module-\d{1,3}/(lesson-\d{1,3}|lab|quiz))?")


@dataclass
class Page:
    title: str | None = None  # None for the site's own
    description: str | None = None
    image: str | None = None
    size: tuple[int, int] | None = None  # the picture's, where it's known: previews show it at once
    kind: str = "website"
    public: bool = True  # in search engines
    status: int = 200
    move_to: str | None = None  # the address it has now
    keep_query: bool = True  # whether what follows the "?" goes along when it moves
    body: str = ""  # what it says, as HTML, for crawlers and before the app has loaded (app/seo.py)
    ld: list = field(default_factory=list)  # its structured data (schema.org)


def describe(path: str, user: dict | None) -> Page:
    """What's at this path, for the page's head and its status."""
    first, _, rest = path.strip("/").partition("/")
    if first == "reporter":
        return Page(move_to=_from_old_site(rest))
    if first == "article":
        return _old_article(rest)
    if first in OLD_MOVED and not rest:
        return Page(move_to=OLD_MOVED[first], keep_query=False)
    if first in OLD_GONE:
        return Page("This page is no longer here", public=False, status=410)
    if first not in paths.PAGES:
        return Page("Page not found", public=False, status=404)
    if not rest:
        title, public = NAMED.get(first, ("Page not found", False))
        if first not in NAMED:  # /posts, /tracks and the like: only with something after them
            return Page(title, public=False, status=404)
        found = Page(title, DESCRIBED.get(first), public=public)
        if public:
            made = {"": seo.home, "courses": seo.courses_page, "guides": seo.guides_page,
                    "companions": seo.companions_page, "about": seo.about_page, "events": seo.events_page}.get(first)
            found.body, found.ld = made() if made else seo.simple(title, DESCRIBED.get(first),
                                                                   (title, f"/{first}") if title else None)
        if first == "about":  # its link preview shows the founder
            found.image, found.size = about.FOUNDER["photo"], (800, 800)
        if first == "events":
            found.image, found.size = events.GDAI["image"], events.GDAI["image_size"]
        return found
    if first == "events":
        if rest != events.GDAI["slug"]:
            return Page("Page not found", public=False, status=404)
        found = Page(events.GDAI["name"], events.GDAI["summary"], events.GDAI["image"], events.GDAI["image_size"])
        found.body, found.ld = seo.event_page(events.GDAI)
        return found
    ref, _, more = rest.partition("/")
    more = f"/{more}" if more else ""
    if first in ("guides", "posts"):
        return _post(first, ref, more, user)
    if first == "companions":
        return _companion(ref, more, user)
    if first == "courses":
        return _course(ref, more)
    if first == "tracks" and not more:
        t = catalog.data().tracks_by_slug.get(ref)
        if t is None:
            return Page("Page not found", public=False, status=404)
        found = Page(f"{t.title} {t.kind}", t.subtitle)
        found.body, found.ld = seo.track_page(t)
        return found
    if first == "certificates" and not more:
        return _certificate(ref)
    if first in OWN and not more and re.fullmatch(OWN[first][1], ref):
        return Page(OWN[first][0], public=False)
    if first == "staff" and re.fullmatch(r"people/\d{1,15}(/chats/\d{1,15})?", rest):  # a person, and their conversations
        return Page("Staff", public=False)
    return Page("Page not found", public=False, status=404)


# The old site's pages that have another address here (what followed their "?" meant something else, and is dropped),
# and the ones with nothing like them here: its pages about companies, its API's page and its uploaded files. Those
# answer 410 Gone, which tells search engines to forget them sooner than a 404 does.
OLD_MOVED = {"login": "/signin", "register": "/signup"}
OLD_GONE = frozenset({"company", "developers", "manus-storage"})
# Words too common to tell one title from another.
_COMMON = frozenset("a an the and or of for to in on with your how from is at by vs its as".split())
_guides_by_words: tuple[tuple, list[tuple[str, frozenset]]] = ((), [])


def _words(slug: str) -> frozenset:
    return frozenset(w for w in slug.split("-") if w and w not in _COMMON)


def _old_article(rest: str) -> Page:
    """An article of the old site's, /article/<words of its title>-<its id>. The tutorials and cheat sheets came over
    as guides, some with their titles tidied, so the guide whose title shares most of its words is where it moved
    to. Its news stories didn't come over: those are gone."""
    gone = Page("This article is no longer here", public=False, status=410)
    slug = rest.partition("/")[0].lower()
    if not re.fullmatch(r"[a-z0-9-]{3,300}", slug):
        return gone
    wanted = _words(re.sub(r"-[a-z0-9]{6,10}$", "", slug))  # without the id at its end
    if len(wanted) < 3:
        return gone
    global _guides_by_words
    with db.connect() as conn:
        stamp = tuple(conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM posts WHERE kind IS NOT NULL").fetchone())
        if _guides_by_words[0] != stamp:
            rows = conn.execute("SELECT p.slug, p.title FROM posts p JOIN companions c ON c.id = p.companion_id "
                                "WHERE p.kind IS NOT NULL AND p.slug IS NOT NULL AND c.retired = 0 AND "
                                "(c.is_starter = 1 OR (c.is_public = 1 AND c.hidden = 0))").fetchall()
            _guides_by_words = (stamp, [(r["slug"], _words(paths.slugify(r["title"]))) for r in rows])
    best, score = None, 0.0
    for guide, words in _guides_by_words[1]:
        shared = len(wanted & words) / len(wanted | words) if words else 0.0
        if shared > score:
            best, score = guide, shared
    # Half the words in common or more: the same piece, with its title reworded at most.
    return Page(move_to=f"/guides/{best}", keep_query=False) if best and score >= 0.5 else gone


# The old site's names for courses that have another name here.
OLD_COURSES = {
    "ai-101-vibe-coding": "ai-assisted-development",
    "ai-301-rag-agents": "rag-and-agentic-systems",
    "ai-sys-foundations": "ai-system-design-foundations",
    "api-fastapi-advanced": "fastapi-production",
    "api-fastapi-intro": "fastapi-web-services",
    "bi-201-ai-bi-fundamentals": "ai-powered-business-intelligence",
    "cloud-containers-k8s": "containers-kubernetes",
    "devops-cicd-testing": "cicd-automated-testing",
    "devops-python-linux": "python-linux-devops",
    "enterprise-ml-platforms": "enterprise-data-ml-platforms",
    "feature-engineering-evaluation": "feature-engineering-model-evaluation",
    "fm-301-foundation-models": "foundation-models-engineering",
    "intro-neural-networks-tf": "neural-networks-tensorflow",
    "llm-kubernetes-ops": "llms-on-kubernetes",
    "ml-201-applied-tf": "applied-ml-tensorflow",
    "ml-foundations-vn": "ml-foundations-vietnamese-english",
    "nlp-fnd": "nlp-foundations-python",
    "practical-statistics-ds": "practical-statistics-data-science",
    "prompt-llm": "prompting-llm-application-design",
    "python-foundations-ds": "python-for-data-science",
    "stat-nlp": "statistical-nlp",
    "text-repr": "text-representation",
    "training-deep-networks": "training-deep-neural-networks",
    "xfm-llm": "transformers-and-llms",
}


def _from_old_site(rest: str) -> str:
    """Where a link from the old site goes now. There, companions were "reporters":
    /reporter/<name>/course/<course> was a course, now /courses/<course> (under its new name, if it has one); /reporter/<name> was a companion's page, now
    /companions/<name>. A course or companion that isn't here any more goes to the list of them, never to a 404."""
    name, _, more = rest.partition("/")
    kind, _, ref = more.partition("/")
    if kind == "course":
        slug = ref.partition("/")[0]
        slug = OLD_COURSES.get(slug, slug)
        return paths.course(slug) if catalog.course(slug) else paths.COURSES
    try:
        c = companions.get_by_ref(name) if re.fullmatch(r"[a-z0-9-]{1,80}", name) and not name.isdigit() else None
    except HTTPException:
        c = None
    return paths.companion(c) if c and companions.public(c) else "/companions"


def _visible(companion: dict, user: dict | None) -> bool:
    """Whether the visitor may see this companion: anyone, if it's public; its designer, if it's theirs."""
    if companions.public(companion):
        return True
    return (user is not None and companions.visible_to(companion, user["id"])
            and not companions.designer_blocked(companion, user["id"]))


def _post(section: str, ref: str, more: str, user: dict | None) -> Page:
    post = content.find_post(ref)
    by = companions.get(post["companion_id"]) if post else None
    if post is None or not _visible(by, user):
        return Page("Page not found", public=False, status=404)
    if more and not (post["kind"] and re.fullmatch(r"/skills(/[a-z0-9-]{1,60})?", more)):
        return Page("Page not found", public=False, status=404)
    address = paths.post(post) + more
    if f"/{section}/{ref}{more}" != address:  # by its id, or a guide under /posts
        return Page(move_to=address)
    if not companions.public(by):
        return Page(public=False)  # a learner's own companion's: nothing about it in the head
    title = f"{post['title']}: skill library" if more else post["title"]
    found = Page(title, post.get("summary") or plain(post["body"]), post.get("graphic"),
                 (1024, 1024) if post.get("graphic") else None, kind="article")
    if not more:
        found.body, found.ld = seo.post_page(post, by)
    return found


def _companion(ref: str, more: str, user: dict | None) -> Page:
    if ref == "new" and not more:
        return Page("Design a companion", public=False)
    try:
        c = companions.get_by_ref(ref)
    except HTTPException:
        return Page("Page not found", public=False, status=404)
    if more not in ("", "/edit", "/customise") or not _visible(c, user):
        return Page("Page not found", public=False, status=404)
    if ref != c["slug"]:
        return Page(move_to=paths.companion(c) + more)
    if more or not companions.public(c):
        return Page(public=False)
    p = c["persona"]
    with db.connect() as conn:
        photo = conn.execute("SELECT photo_url != '' OR EXISTS (SELECT 1 FROM companion_photos WHERE companion_id = c.id) "
                             "FROM companions c WHERE id = ?", (c["id"],)).fetchone()[0]
    # A photo, which link previews show; a drawn face is a picture they can't.
    image = f"/api/companions/{c['id']}/avatar" if photo and p["avatar"].get("use_photo") is not False else None
    who = f"{p['name']}, AI Learning Companion" + (f" from {p['country']}" if p.get("country") else "")
    found = Page(who, p.get("tagline") or plain(p.get("bio") or ""), image, kind="profile")
    found.body, found.ld = seo.companion_page(c)
    return found


def _course(slug: str, more: str) -> Page:
    c = catalog.course(slug)
    if c is None or not COURSE_PARTS.fullmatch(more):
        return Page("Page not found", public=False, status=404)
    if more:
        return Page(c.title, public=False)  # inside the course, for those taking it
    found = Page(c.title, c.subtitle)
    found.body, found.ld = seo.course_page(c)
    return found


def _certificate(code: str) -> Page:
    try:
        cert = courses.certificate(code)
    except HTTPException:
        return Page("There's no certificate with that code", public=False, status=404)
    if code != cert["code"]:
        return Page(move_to=paths.certificate(cert["code"]))
    f = cert["for"]
    title = (f"{cert['name']} earned the {f['title']} {f['kind']}" if cert["kind"] == "track"
             else f"{cert['name']} completed {f['title']}")
    issued = datetime.fromisoformat(cert["issued_at"])
    return Page(title, f"A certificate from AI Every Time, issued on {issued.day} {issued:%B %Y}. "
                       f"Check it at {cert['url'].split('://', 1)[-1]}", "/static/icons/certificate-card.png", (1200, 630))


def plain(markdown: str, most: int = 200) -> str:
    """The start of some markdown as plain text, for a description: no marks, links or code."""
    text = re.sub(r"```.*?```", " ", markdown or "", flags=re.S)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[#>*_`|]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > most:
        text = text[:most].rsplit(" ", 1)[0].rstrip(",;:.") + "…"
    return text


def _absolute(address: str) -> str:
    return address if address.startswith("https://") else f"{settings.public_url}{address}"


def _head(path: str, page: Page) -> list[str]:
    """The tags that make a page's head this page's: Open Graph, canonical address, robots, structured data."""
    head = ['<meta property="og:site_name" content="AI Every Time">', f'<meta property="og:type" content="{page.kind}">',
            f'<meta property="og:title" content="{html.escape(page.title or SITE)}">']
    if page.description:
        head.append(f'<meta property="og:description" content="{html.escape(page.description)}">')
    if page.status == 200:
        url = _absolute(path)
        head += [f'<link rel="canonical" href="{html.escape(url)}">', f'<meta property="og:url" content="{html.escape(url)}">']
    head.append(f'<meta property="og:image" content="{html.escape(_absolute(page.image or DEFAULT_IMAGE))}">')
    if page.image and page.size:
        head += [f'<meta property="og:image:width" content="{page.size[0]}">',
                 f'<meta property="og:image:height" content="{page.size[1]}">']
    head.append(f'<meta name="twitter:card" content="{"summary_large_image" if page.image else "summary"}">')
    if not page.public or page.status != 200:
        head.append('<meta name="robots" content="noindex">')
    else:
        head.append('<meta name="robots" content="index, follow, max-image-preview:large, max-snippet:-1, '
                    'max-video-preview:-1">')
    if page.ld and page.status == 200 and page.public:
        head.append(f'<script type="application/ld+json">{seo.json_ld(page.ld)}</script>')
    if settings.ios_app_id:
        # Safari's banner for the iPhone app, once it's on the App Store. Apps' web views, the app's own included,
        # never show it.
        head.append(f'<meta name="apple-itunes-app" content="app-id={settings.ios_app_id}">')
    return head


def render_home(page: Page) -> str:
    """The home page for visitors who aren't signed in: the companion page (static/preview/home/live/), its own
    files found through a <base>, with the home page's head. Signed-in visitors get the app's home (render)."""
    doc = HOME.read_text(encoding="utf-8")
    doc = doc.replace('<html lang="en">', '<html lang="en" class="home">', 1)
    doc = doc.replace('<meta name="robots" content="noindex, nofollow">\n', "", 1)
    doc = re.sub(r"<title>[^<]*</title>\n", "", doc, count=1)
    doc = doc.replace('<link rel="icon" href="logo-256.webp">\n', "", 1)
    tags = [f'<base href="{HOME_BASE}">', f"<title>{html.escape(page.title or SITE)}</title>"]
    if page.description:
        tags.append(f'<meta name="description" content="{html.escape(page.description)}">')
    tags += _head("/", page)
    tags += ['<meta name="theme-color" content="#5b4cdb">', '<link rel="manifest" href="/static/manifest.webmanifest">',
             '<link rel="icon" href="/static/icons/favicon-32.png" sizes="32x32" type="image/png">',
             '<link rel="icon" href="/static/icons/icon-192.png" sizes="192x192" type="image/png">',
             '<link rel="apple-touch-icon" href="/static/icons/apple-touch-icon.png">']
    doc = doc.replace('<meta charset="utf-8">\n', '<meta charset="utf-8">\n' + "\n".join(tags) + "\n", 1)
    if page.body:
        # What the app's home page says to search engines (every certificate, course, guide and companion), kept
        # here folded away at the foot of the page, its heading one level down under this page's own.
        more = re.sub(r'<header class="seo-top">.*?</header>', "", page.body, count=1, flags=re.S)
        more = more.replace("<h1>", "<h2>").replace("</h1>", "</h2>")
        doc = doc.replace('<div id="below">', '<section id="more"><details><summary>Everything on AI Every Time: '
                          'certificates, courses, guides and companions</summary>' + more + '</details></section>\n'
                          '<div id="below">', 1)
    return doc


def render(path: str, page: Page) -> str:
    """static/index.html, its head made this page's."""
    doc = INDEX.read_text(encoding="utf-8")
    title = f"{page.title} · {SITE}" if page.title else SITE
    head = _head(path, page)
    doc = doc.replace("<title>AI Every Time</title>", f"<title>{html.escape(title)}</title>", 1)
    if page.description:
        doc = re.sub(r'(<meta name="description" content=")[^"]*(">)',
                     lambda m: m[1] + html.escape(page.description) + m[2], doc, count=1)
    doc = doc.replace('<meta name="theme-color"', "\n  ".join(head) + '\n  <meta name="theme-color"', 1)
    if page.status == 410:
        page.body = seo.page(f'<h1>{html.escape(page.title)}</h1><p>It was on an earlier version of AI Every Time and '
                             'has been taken down. There\'s plenty that\'s new: the <a href="/guides">guides</a>, the '
                             '<a href="/courses">courses</a> and the <a href="/companions">AI Learning Companions</a>.</p>')
    if page.status == 404:
        page.body = seo.page('<h1>Page not found</h1><p>There\'s nothing at this address. Try the '
                             '<a href="/courses">courses</a>, the <a href="/guides">guides</a> or the '
                             '<a href="/">home page</a>.</p>')
    if page.body and (page.public or page.status != 200):
        doc = doc.replace('<div id="app" class="app"></div>', f'<div id="app" class="app">{page.body}</div>', 1)
    return doc
