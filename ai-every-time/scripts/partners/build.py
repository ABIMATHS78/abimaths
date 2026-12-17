"""Builds the partner offers the site pops up (static/partners/) from the CJ partner sheet.

    python scripts/partners/build.py path/to/CJ_Partners_Referral_Links.xlsx

The sheet's Partners tab has one CJ referral link per partner, picked as its "How links were picked" tab says (a
current coupon first, then a sale, then the partner's long-lasting Evergreen link), with the partner's logo in each row.
This writes static/partners/partners.json, which the pop-up reads (partnerOffers in static/app.js), and each logo to
static/partners/logos/. The words on each pop-up are COPY's below, not CJ's: CJ's link names are often banner sizes or
internal titles. An offer keeps its headline only while its link is the one in the sheet (OFFERS is keyed by CJ link
ID), so a new sheet with new links falls back to CJ's own title until OFFERS has words for it. Needs openpyxl and
Pillow (pip install -r requirements-dev.txt).
"""
import io
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import openpyxl
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from hooks import HOOKS  # noqa: E402  (the pitch on each card)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "static" / "partners"
CJ_ENDS = "-08:00"  # CJ's start and end dates are midnight Pacific time

# Partners left out, by the sheet's name, and why.
HIDDEN = {
    "ValueClick Promotions UK": "a legacy lead program with no recent earnings; its landing page may be gone",
    "VCM_SamsungGlobal": "a legacy lead program whose landing page (the old Android Market) is gone",
    "Restoro": "the FTC took action against its sales tactics in 2024: not one to put before learners",
}

# CJ's categories: what the pop-up calls each, and its colour family (the .pad.g-* classes in static/styles.css).
CATEGORIES = {
    "Computer SW": ("Software", "software"), "Productivity Tools": ("Productivity", "software"),
    "Web Hosting/Servers": ("Hosting", "cloud"), "Web Tools": ("Website security", "cloud"),
    "Online/Wireless": ("Privacy", "cloud"),
    "Professional": ("Professional training", "learning"), "Books": ("Standards", "learning"),
    "Magazines": ("Reading", "learning"),
    "Email Marketing": ("Email marketing", "business"), "Marketing": ("Marketing", "business"),
    "Business-to-Business": ("Business", "business"), "Telephone Services": ("Business phone", "business"),
    "Consumer Electronics": ("Electronics", "tech"), "Computer HW": ("Power", "tech"),
    "Home Appliances": ("Home tech", "tech"), "Garden": ("Home", "tech"), "Phone Card Services": ("Mobile", "tech"),
    "Games": ("Games", "play"), "Electronic Games": ("Games", "play"), "Toys": ("Collectibles", "play"),
    "Events": ("Tickets", "play"),
    "Travel": ("Travel", "travel"), "Vacation": ("Vacations", "travel"), "Air": ("Flights", "travel"),
    "Rentals": ("Car rental", "travel"),
    "Banking/Trading": ("Finance", "money"), "Credit Reporting and Repair": ("Credit", "money"),
    "Insurance": ("Home warranty", "money"), "Tax Services": ("Taxes", "money"), "Services": ("Legal", "money"),
    "Wellness": ("Health", "life"), "Pets": ("Pets", "life"), "Children": ("Baby", "life"),
    "Vision Care": ("Eyewear", "life"), "Bath & Body": ("Beauty", "life"), "Equipment": ("Medical supplies", "life"),
    "Handbags": ("Fashion", "life"), "Virtual Malls": ("Shopping", "life"),
    "Cars & Trucks": ("Auto", "auto"),
}
# How often each colour family comes up, against the others: what learners of AI, data and software are likeliest to want.
WEIGHTS = {"software": 4, "cloud": 4, "learning": 3, "business": 3, "tech": 2,
           "money": 1, "play": 1, "travel": 1, "life": 1, "auto": 1}

# Each partner, by the sheet's name: the name to show, a short pitch (the headline when there's no offer on) and a line
# about what it is.
COPY = {
    "24-7PressRelease": ("24-7 Press Release", "Get your news in front of the press", "Press release distribution to news sites, media and search engines."),
    "945Industries": ("945Industries", "Handbags with everyday style", "Handbags and accessories for every day."),
    "Abelssoft Int": ("Abelssoft", "Simple tools for a faster PC", "Easy-to-use Windows software to tune, clean and protect your PC."),
    "Aiper": ("Aiper", "Pool cleaning on autopilot", "Cordless robotic pool cleaners that do the work for you."),
    "ALLPOWERS": ("ALLPOWERS", "Power anywhere, off the grid", "Portable power stations and solar panels."),
    "Amazfit US": ("Amazfit", "Smartwatches that go the distance", "Smartwatches and fitness trackers with long battery life."),
    "ANSI": ("ANSI Webstore", "The standards professionals rely on", "ISO, IEC and ANSI standards from the official ANSI Webstore."),
    "Apple Vacations": ("Apple Vacations", "All-inclusive getaways made easy", "Vacation packages with flights and all-inclusive resorts."),
    "Arangrant": ("Arangrant", "Fly business class for less", "Discounted business class flights from the USA."),
    "Arka": ("Arka", "Packaging that makes your brand stand out", "Custom, eco-friendly boxes and mailers for your business."),
    "Ashampoo INT": ("Ashampoo", "Smart software for Windows", "Windows software for burning, backup, photos and PC care."),
    "AWeber": ("AWeber", "Grow your audience with email", "Email marketing, newsletters and automations for creators and small businesses."),
    "Bc Babycare": ("Bc Babycare", "Thoughtful essentials for little ones", "Baby feeding and care essentials."),
    "BeachBound Vacations": ("BeachBound", "Beach vacations, all-inclusive", "Flight and all-inclusive beach vacation packages."),
    "Best Vet Care": ("Best Vet Care", "Pet health, delivered", "Flea, tick and health products for dogs and cats."),
    "Bluetti Global": ("BLUETTI", "Clean power for home and outdoors", "Portable power stations and home backup batteries."),
    "Brain Sensei": ("Brain Sensei", "Pass your PMP the engaging way", "Story-based project management courses and PMP exam prep."),
    "Caribbean Affiliate Program": ("CheapCaribbean", "Caribbean escapes for less", "Flight and all-inclusive Caribbean vacation packages."),
    "Carla Car Rental": ("Carla", "Car rentals, sorted in minutes", "Compare and book rental cars around the world."),
    "Chef's Deal": ("Chef's Deal", "Equip your kitchen like a pro", "Commercial restaurant equipment and supplies."),
    "Choice Home Warranty": ("Choice Home Warranty", "Avoid unexpected repair bills", "Home warranty plans for major systems and appliances."),
    "Contabo COM": ("Contabo", "Powerful servers, honest prices", "VPS, dedicated servers and cloud hosting."),
    "Corel Corporation": ("Corel", "Creative software for every project", "CorelDRAW, PaintShop Pro and more for design and graphics."),
    "CruiseDirect": ("CruiseDirect", "Set sail for less", "Cruise deals on the major cruise lines."),
    "DHGate": ("DHgate", "Shop at wholesale prices", "An online marketplace for wholesale and everyday products."),
    "Diecast": ("Diecast Models Wholesale", "Collectible diecast models", "Diecast car models and collectibles."),
    "EaseUS": ("EaseUS", "Get back the files you lost", "Data recovery, backup and partition software."),
    "E-file.com": ("E-file.com", "File your taxes online", "Simple online federal and state tax filing."),
    "Electronic Express": ("Electronic Express", "Electronics and appliances for less", "Electronics, appliances and home tech."),
    "eReleases Press Release Distribution": ("eReleases", "Press releases that get noticed", "Press release distribution with expert editing and targeted reach."),
    "Expondo GMBH": ("expondo", "Professional equipment for less", "Tools and equipment for workshops, kitchens and businesses."),
    "Fanttik": ("Fanttik", "Smart tools for car and home", "Tire inflators, jump starters and cordless tools."),
    "GameFly - Online Video Game Rentals": ("GameFly", "Play more, spend less", "Video game rentals delivered to your door."),
    "GAMIVO INT": ("GAMIVO", "Game keys for less", "Digital game keys and gift cards at great prices."),
    "HealthLabs.com": ("HealthLabs.com", "Private lab tests, ordered online", "Fast, private and affordable lab testing."),
    "Holiday Autos": ("Holiday Autos", "Car hire for your next trip", "Compare car hire deals around the world."),
    "Infimobile": ("Infimobile", "Stay connected for less", "International calling and mobile services."),
    "Instant Funding": ("Instant Funding", "Trade with a funded account", "Prop trading challenges and funded trader programs."),
    "Intego Antivirus Security": ("Intego", "Mac security made simple", "Antivirus and internet security built for Mac."),
    "KSP Performance": ("KSP Performance", "Performance parts for your ride", "Aftermarket car parts and accessories."),
    "LawDepot": ("LawDepot", "Legal documents in minutes", "Customizable contracts, wills, leases and more."),
    "Magzter - Digital Magazine Newsstand": ("Magzter", "Your favourite magazines in one app", "Digital magazines and newspapers on any device."),
    "Marshall Headphones US": ("Marshall", "Iconic sound, wherever you go", "Headphones and speakers with Marshall's signature sound."),
    "Mavis Tires": ("Mavis Tires & Brakes", "Tires and service near you", "Tires, brakes and auto service."),
    "MFI Medical": ("MFI Medical", "Medical supplies, delivered", "Medical equipment and supplies for home and clinic."),
    "Mobile Pixels": ("Mobile Pixels", "More screens, anywhere", "Portable and multi-screen monitors for laptops."),
    "MOVA North America": ("MOVA", "Smarter cleaning for your home", "Robot vacuums and smart cleaning appliances."),
    "Movavi": ("Movavi", "Video editing anyone can do", "Easy video editing and screen recording software."),
    "Mr Key Shop": ("Mr Key Shop", "Genuine software licenses", "Windows, Office and antivirus licenses, delivered digitally."),
    "myAutoloan.com": ("myAutoLoan", "Compare auto loan offers", "Auto loan offers from multiple lenders in one place."),
    "NordPass": ("NordPass", "One place for all your passwords", "The password manager that keeps your logins secure."),
    "O&O Software": ("O&O Software", "Take control of Windows", "Windows utilities for privacy, defragmentation and backup."),
    "Oedro": ("Oedro", "Gear up your vehicle", "Car floor mats, truck accessories and more."),
    "Oojo": ("Oojo", "Find cheap flights fast", "Compare and book flights worldwide."),
    "OVAGO": ("OVAGO", "Flight deals worth the trip", "Discounted flights for every kind of trip."),
    "Pagely Partner Program": ("Pagely", "WordPress hosting at enterprise scale", "Managed WordPress hosting for high-traffic sites."),
    "Paragon Software Group": ("Paragon Software", "Every drive, working together", "Read and write any drive format, and manage your disks."),
    "Parallels": ("Parallels", "Run Windows on your Mac", "Run Windows apps side by side with macOS."),
    "ParisCityVision.com": ("Paris City Vision", "See Paris and beyond", "Guided tours and day trips from Paris."),
    "Paternity Lab": ("Paternity Lab", "Confidential DNA testing", "Private paternity and DNA testing."),
    "Peekaboo Early Gender DNA Test + empowerDX + SpermCheck Test": ("empowerDX", "Health tests you take at home", "Early gender DNA tests and at-home health tests."),
    "Phone.com Virtual Office": ("Phone.com", "A business phone in your pocket", "Virtual phone numbers and business phone service."),
    "Pinnacle Systems: The #1 Selling Video Editing Software": ("Pinnacle Studio", "Edit videos like a pro", "Video editing software for creators."),
    "PuroAir": ("PuroAir", "Breathe cleaner air at home", "HEPA air purifiers for every room."),
    "Rexing": ("Rexing", "See every mile clearly", "Dash cams and car camera systems."),
    "Roxio: Digital Media Software for both PC & Mac": ("Roxio", "Burn, copy and convert your media", "Software for burning discs and converting video."),
    "Signs, Banners, and Magnets On The Cheap": ("Signs On The Cheap", "Get noticed for less", "Custom signs, banners and magnets for any business."),
    "Silver Gold Bull Profit Trove": ("Silver Gold Bull", "Buy gold and silver online", "Gold and silver bullion and coins."),
    "Skytours US": ("Sky-tours", "Cheap flights worldwide", "Search and book low-cost flights."),
    "SmartBuyGlasses": ("SmartBuyGlasses", "Designer frames for less", "Glasses, sunglasses and contact lenses online."),
    "Sucuri": ("Sucuri", "Keep your website safe", "Website firewall, malware removal and protection."),
    "Surfshark": ("Surfshark", "Browse privately on every device", "A VPN for unlimited devices, with ad blocking built in."),
    "SwitchBot": ("SwitchBot", "Make any home a smart home", "Smart home devices that automate everyday things."),
    "TEAC USA": ("TEAC", "Hi-fi audio, beautifully made", "Turntables, audio equipment and hi-fi components."),
    "Tech For Less": ("Tech For Less", "Same tech, lower price", "Discounted computers and electronics."),
    "Tenergy": ("Tenergy", "Rechargeable power you can count on", "Rechargeable batteries, chargers and power products."),
    "TicketNetwork": ("TicketNetwork", "Your next great night out", "Tickets to concerts, sports and theater."),
    "travelup": ("travelup", "Hotels and flights for less", "Book hotels and flights at great prices."),
    "Treat My UTI": ("Treat My UTI", "UTI treatment from home", "Online consultations and treatment for UTIs."),
    "Undercovertourist.com": ("Undercover Tourist", "Theme park tickets for less", "Discount tickets to Disney, Universal and more."),
    "UNice": ("UNice", "Hair that turns heads", "Human hair wigs and extensions."),
    "UPDF": ("UPDF", "The AI-powered PDF editor", "Edit, convert and chat with your PDFs using AI."),
    "VIP Cars_Global": ("VIP Cars", "Car rentals worldwide", "Compare car rental deals around the world."),
    "WalletHub": ("WalletHub", "Free credit scores and reports", "Free credit scores, reports and money tools."),
    "WellBefore": ("WellBefore", "Everyday health supplies", "Masks, gloves and medical supplies."),
    "WiTopia | SecureMyEmail | personalVPN": ("WiTopia", "Privacy for your email and web", "personalVPN and SecureMyEmail encryption."),
    "Wondershare": ("Wondershare", "Creative software for everyone", "Filmora video editor, PDFelement and more."),
    "YUPLAY": ("YUPLAY", "PC games for less", "Digital PC game keys and deals."),
}

# The headline for each current offer, by CJ link ID: the deal in a few words, as the link's own description gives it.
# None: the link has no offer worth a headline (a plain banner, an offer from years ago, or one whose title and
# description disagree on what it is), so the partner's pitch shows instead. A link not here (a new sheet's) has CJ's
# own title, tidied.
OFFERS = {
    17406541: "Extra 10% off sitewide",                   # ALLPOWERS, XMAS10
    17405647: "Up to 27% off this December",              # Amazfit
    17227600: "5% off ISO and IEC standards",             # ANSI, CC2026 (the code the link's description gives)
    17406353: "Winter sale: up to 55% off vacations",     # Apple Vacations
    17013595: "Extra $40 off business class flights",     # Arangrant, USA40
    15727036: "15% off custom packaging",                 # Arka, ARKA15
    17408020: "New Year sale: $200 off your getaway",     # BeachBound, 200SAVINGS
    17379884: "Holiday special: 25% off + free shipping",  # Best Vet Care (the description's; its title says 35%)
    16981946: "Extra 5% off sitewide",                    # BLUETTI, AFF5OFF
    17407236: "New Year sale: $200 off your getaway",     # CheapCaribbean, 200SAVINGS
    17293335: "20% off VPS hosting",                      # Contabo
    17399680: "$25 off orders over $300",                 # DHgate, DH2026DECSAVE25
    10575894: "Diecast car models on sale",               # Diecast Models Wholesale
    11917168: "Save 20% on your tax filing",              # E-file.com
    16957768: "Flash deals on electronics",               # Electronic Express
    17311529: None,                                       # expondo: a partner banner, no offer
    17401444: "Christmas sale: up to 50% off",            # Fanttik
    17126786: "Up to 60% off for new SMART members",      # GAMIVO, BASKET-SMART
    17391708: "30% off funded trading programs",          # Instant Funding, IFDEAL30 (all but IF Evolve)
    17388893: "Up to 60% off portable monitors",          # Mobile Pixels
    15093900: "Up to 53% off NordPass plans",             # NordPass: 53% off Family, 40% off Personal (2 years)
    17045166: "20% off sitewide",                         # Oedro, OEAFF20
    17157465: "Up to $50 off flights",                    # OVAGO, FALL50
    12519773: "10% off a Mont Saint-Michel day trip",     # Paris City Vision
    10707395: "20% off any plan for a full year",         # Phone.com, THANKFUL20
    17211649: "Up to 75% off dash cams",                  # Rexing
    10852066: None,                                       # Roxio: an offer from 2010
    13287708: "Free shipping on orders over $199",        # Silver Gold Bull
    15310710: "20% off sitewide",                         # SwitchBot, SWITCHBOT20OFF (title says 15%; code and description 20%)
    10891324: "Weekly specials on computers and tech",    # Tech For Less
    15688492: "Up to \u00a311 off hotel stays",          # travelup, LM11 (on bookings over \u00a3200)
    15487360: "Up to 10% + $50 off HD lace wigs",         # UNice
    17236308: "Up to 70% off car rentals",                # VIP Cars
    15273661: None,                                       # WellBefore: not an offer
    13530874: "Extra 5% off Filmora",                     # Wondershare, SAFFX5US
    15868340: "Deals to steal on PC games",               # YUPLAY
}


def tidy(title):
    """CJ's own link title, as a last resort: without banner sizes and shouting."""
    title = re.sub(r"\b\d{2,4}x\d{2,4}\b", "", title or "").strip(" -–")
    return title[:1].upper() + title[1:].lower() if title.isupper() else title


def region_of(countries):
    """Who a link is for, when it's for few places: the pop-up says so beside the offer."""
    places = {c.strip() for c in (countries or "").split(",") if c.strip()}
    return {frozenset({"US"}): "US only", frozenset({"CA", "US"}): "US & Canada", frozenset({"GB"}): "UK only"}.get(frozenset(places))


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def hex_of(rgba):
    return "#{:02x}{:02x}{:02x}".format(*rgba[:3])


def logo(image, path):
    """Save the sheet's logo (150 by 40) as a lossless WebP; return the colour of its background, which its plate takes, so logos
    on a dark or coloured block sit flush."""
    im = Image.open(io.BytesIO(image._data())).convert("RGBA")
    w, h = im.size
    corners = [im.getpixel(p) for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))]
    bg = Counter((255, 255, 255, 255) if c[3] < 128 else c for c in corners).most_common(1)[0][0]
    im.save(path, "WEBP", lossless=True, method=6)
    return hex_of(bg)


def when(value):
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%dT%H:%M:%S") + CJ_ENDS
    return None


def main(sheet: Path) -> None:
    wb = openpyxl.load_workbook(sheet)
    ws = wb["Partners"]
    head = [c.value for c in ws[1]]
    images = {img.anchor._from.row + 1: img for img in ws._images}  # by the sheet's row number
    (OUT / "logos").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "logos").iterdir():  # partners gone from the sheet take their logos with them
        old.unlink()
    partners, missing = [], []
    for r in range(2, ws.max_row + 1):
        row = dict(zip(head, (c.value for c in ws[r])))
        name = row["Partner"]
        if not name or name in HIDDEN:
            continue
        if name not in COPY:
            missing.append(name)
            continue
        shown, pitch, about = COPY[name]
        label, group = CATEGORIES.get(row["Category"], (row["Category"], "life"))
        pid = slug(shown)
        bg = "#ffffff"
        if r in images:
            bg = logo(images[r], OUT / "logos" / f"{pid}.webp")
        link_id = int(row["Link ID"])
        offer = None
        if row["Offer type"] != "Main link (no current deal)":
            headline = OFFERS[link_id] if link_id in OFFERS else tidy(row["Offer / link name"])
            if headline:
                offer = {"headline": headline, "code": (row["Coupon code"] or "").strip() or None,
                         "starts": when(row["Valid from"]), "ends": when(row["Expires"])}
        partners.append({
            "id": pid, "name": shown, "category": label, "group": group, "pitch": pitch, "about": about, "hook": HOOKS[pid],
            "logo": f"/static/partners/logos/{pid}.webp" if r in images else None, "logo_bg": bg,
            "url": row["CJ referral link"], "region": REGIONS.get(name) or region_of(row["Targeted countries"]),
            "weight": WEIGHTS[group], "offer": offer,
        })
    if missing:
        sys.exit(f"No words in COPY for: {', '.join(missing)}. Add them, or to HIDDEN, and run again.")
    (OUT / "partners.json").write_text(json.dumps({"partners": partners}, indent=1, ensure_ascii=False) + "\n")
    offers = sum(1 for p in partners if p["offer"])
    print(f"{len(partners)} partners ({offers} with an offer) in {OUT / 'partners.json'}")


# Links for one country that the sheet doesn't mark as such (their offers are in pounds).
REGIONS = {"travelup": "UK only", "Expondo GMBH": "UK only"}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
