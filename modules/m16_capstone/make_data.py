"""Make the guided capstone's data: messy expense notes, each with the one right JSON record.

    uv run python modules/m16_capstone/make_data.py     # writes data/expenses/ again

The course ships the files this writes; you never need to run it. It's here so you can see how
the data was made (and change it, if you want to try a different mix). It is seeded, so it
always writes the same bytes.

Two training files, the same vendors, one difference:
  dated.jsonl   900 notes, every one with a date (as if exported from a system that required
                one): run 1 trains on it.
  mixed.jsonl   900 notes, about one in five without a date: run 2 trains on it.
The test set has 100 dated and 100 undated notes (its two slices). A quarter of its notes are
from vendors in no training file (UNSEEN), so the test also covers vendors the model never saw.
"""

from __future__ import annotations

import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
OUT = MODULE_DIR / "data" / "expenses"
SEED = 0
SIZES = {"dated": 900, "mixed": 900, "valid": 50, "test_dated": 100, "test_undated": 100}
UNSEEN_SHARE = 0.25  # of each test slice

SYSTEM = (
    "Extract the expense from the user's note as JSON with exactly these keys: "
    '"vendor" (string), "date" ("YYYY-MM-DD" or null), "amount" (number), '
    '"currency" ("USD", "EUR", "GBP", "INR" or "JPY"), '
    '"category" ("meals", "travel", "lodging", "office", "software" or "other"), '
    '"paid_with" ("card", "cash", "transfer" or null). Reply with the JSON only.'
)

SCHEMA = {"fields": [
    {"name": "vendor", "type": "string", "nullable": False},
    {"name": "date", "type": "date", "nullable": True},
    {"name": "amount", "type": "number", "nullable": False},
    {"name": "currency", "type": "enum", "values": ["USD", "EUR", "GBP", "INR", "JPY"],
     "nullable": False},
    {"name": "category", "type": "enum",
     "values": ["meals", "travel", "lodging", "office", "software", "other"], "nullable": False},
    {"name": "paid_with", "type": "enum", "values": ["card", "cash", "transfer"],
     "nullable": True},
]}  # fmt: skip

FIRST = {
    "meals": ["Pret A Manger", "Blue Bottle Coffee", "Nando's", "Joe's Pizza", "Starbucks",
              "Subway"],
    "travel": ["Uber", "Lyft", "Delta", "Amtrak", "Trainline", "Shell"],
    "lodging": ["Marriott", "Hilton", "Airbnb", "Premier Inn", "Holiday Inn"],
    "office": ["Staples", "IKEA", "Amazon", "Ryman", "Office Depot", "Best Buy"],
    "software": ["Figma", "GitHub", "Notion", "Zoom", "Adobe", "Slack"],
    "other": ["FedEx", "Eventbrite", "Udemy", "UPS", "Etsy"],
}  # fmt: skip

MORE = {
    "meals": ["Chipotle", "Itsu", "Wasabi", "Greggs", "Costa Coffee", "Caffe Nero", "Five Guys",
              "Shake Shack", "Panera Bread", "Dunkin'", "Tim Hortons", "Le Pain Quotidien",
              "Honest Burgers", "Pizza Express", "Zizzi", "Byron", "Bao Bar", "Rosa's Thai",
              "Taco Bell", "Haidilao", "Ichiran", "Yoshinoya", "Haldiram's", "Saravana Bhavan",
              "Chaayos", "Paul", "Eataly", "Bistro Verde", "The Copper Kettle",
              "Mamma Mia Trattoria", "Sweetgreen", "Little Lamb", "Kua 'Aina"],
    "travel": ["British Airways", "easyJet", "Lufthansa", "United", "Air India", "Vistara",
               "Eurostar", "Deutsche Bahn", "SNCF", "JR East", "Grab", "Addison Lee", "Hertz",
               "Avis", "Enterprise", "Sixt", "BP", "Chevron", "Esso", "Transport for London",
               "Heathrow Express", "Greyhound", "FlixBus", "Southwest", "JetBlue", "ANA",
               "Swiss", "KLM", "Lime", "Citymapper"],
    "lodging": ["Pullman", "Radisson", "Ibis", "Best Western", "Four Seasons", "Hampton Inn",
                "The Ritz", "ITC Grand", "Oberoi", "Lemon Tree", "Toyoko Inn", "APA Hotel",
                "Motel One", "Generator Hostel", "Booking.com", "Expedia", "Vrbo",
                "Mandarin Oriental", "Courtyard", "Sheraton", "Westin", "Kimpton", "Selina",
                "The Hoxton", "Citizen M", "Moxy", "Zostel"],
    "office": ["WHSmith", "Currys", "Argos", "Walmart", "Target", "Costco", "B&H Photo",
               "Apple Store", "Logitech", "Dell", "Lenovo", "Uniqlo", "Daiso", "Bic Camera",
               "Yodobashi", "Croma", "Reliance Digital", "Flipkart", "Rakuten", "Montblanc",
               "Tiger", "Dunelm", "Paper Source", "Container Store", "Lyreco",
               "Rymans Express", "Bureau Supply Co"],
    "software": ["Atlassian", "Jira", "Confluence", "Dropbox", "Google Workspace",
                 "Microsoft 365", "AWS", "DigitalOcean", "Heroku", "Vercel", "Netlify",
                 "Cloudflare", "Datadog", "Sentry", "Postman", "Canva", "Grammarly",
                 "Loom", "Calendly", "Asana", "Trello", "Basecamp", "Airtable", "Webflow",
                 "Squarespace", "Mailchimp", "Zapier", "Docker", "Twilio", "OpenAI"],
    "other": ["DHL Express", "Royal Mail", "USPS", "Coursera", "edX", "O'Reilly", "Pluralsight",
              "Meetup", "Ticketmaster", "Kickstarter", "Moo", "Vistaprint", "Shutterstock",
              "Getty Images", "Audible", "Kindle", "LinkedIn", "WeWork", "Regus",
              "Parcelforce", "Blurb", "Bookshop.org"],
}  # fmt: skip

UNSEEN = {
    "meals": ["Dishoom", "Sushi Zen", "Leon", "Wagamama"],
    "travel": ["Ola", "IndiGo", "Ryanair", "Bolt"],
    "lodging": ["Taj Hotel", "Novotel", "Hyatt", "Travelodge"],
    "office": ["Muji", "Officeworks", "Paperchase", "Viking Direct"],
    "software": ["JetBrains", "Linear", "Miro", "1Password"],
    "other": ["Post Office", "Udacity", "Hermes", "Printful"],
}  # fmt: skip

VENDORS = {c: FIRST[c] + MORE[c] for c in FIRST}  # the training vendors

WHAT = {
    "meals": ["lunch", "dinner w/ client", "coffees", "team lunch", "breakfast", "sandwich",
              "pizza for the team", "snacks for the workshop", "client dinner", "coffee meeting"],
    "travel": ["ride to the airport", "cab home", "flight to Denver", "train ticket",
               "train to Leeds", "fuel", "taxi", "flight to Pune", "rental car", "bus fare"],
    "lodging": ["hotel, 2 nights", "hotel stay", "apartment for the offsite",
                "room for the night", "3 nights", "accommodation", "hotel for the conference"],
    "office": ["printer ink", "desk lamp", "usb-c cables", "notebooks and pens", "stationery",
               "monitor stand", "keyboard", "whiteboard markers", "a webcam"],
    "software": ["annual seat", "subscription", "team plan", "pro plan, monthly",
                 "license renewal", "yearly plan", "2 seats", "api credits"],
    "other": ["shipping samples", "conference ticket", "online course", "stamps",
              "courier", "business cards", "stock photos", "meetup tickets"],
}  # fmt: skip

CURRENCY_WORDS = {
    "USD": ["$", "USD", "usd", "dollars", "bucks"],
    "EUR": ["€", "EUR", "eur", "euros"],
    "GBP": ["£", "GBP", "gbp", "quid", "pounds"],
    "INR": ["₹", "INR", "Rs", "rs.", "rupees"],
    "JPY": ["¥", "JPY", "yen"],
}  # fmt: skip
PAYMENT_WORDS = {
    "card": ["on the card", "card", "paid by card", "visa", "amex", "corporate card",
             "mastercard", "debit card"],
    "cash": ["cash", "paid cash", "in cash", "out of pocket, cash"],
    "transfer": ["bank transfer", "wire", "paid via transfer", "bacs"],
}  # fmt: skip
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]  # fmt: skip
RANGES = {"meals": (4, 120), "travel": (8, 600), "lodging": (80, 900), "office": (3, 200),
          "software": (5, 400), "other": (5, 300)}  # fmt: skip
PER_USD = {"USD": 1, "EUR": 0.9, "GBP": 0.8, "INR": 85, "JPY": 150}
OPENERS = ["", "", "hey can you log this: ", "expense: ", "pls add ", "note to self - ",
           "for reimbursement: ", "receipt: ", "claim - ", "fyi "]  # fmt: skip
CLOSERS = ["", "", " thx", ".", "!", " - receipt attached", " ta", " cheers", " (work)"]


def amount_text(amount: float, currency: str, rng: random.Random) -> str:
    if currency == "JPY":
        number = f"{int(amount):,}" if rng.random() < 0.5 else str(int(amount))
    elif amount >= 1000 and rng.random() < 0.5:
        number = f"{amount:,.0f}" if amount == int(amount) else f"{amount:,.2f}"
    elif amount == int(amount) and rng.random() < 0.5:
        number = str(int(amount))
    else:
        number = f"{amount:.2f}"
    word = rng.choice(CURRENCY_WORDS[currency])
    if word in "$€£₹¥":
        return word + number if rng.random() < 0.8 else number + word
    return f"{number} {word}" if rng.random() < 0.7 else f"{word} {number}"


def date_text(d: date, rng: random.Random) -> str:
    month = MONTHS[d.month - 1]
    kind = rng.randrange(6)
    if kind == 0:
        return d.isoformat()
    if kind == 1:
        return f"{d.day} {month[:3]} {d.year}"
    if kind == 2:
        return f"{month} {d.day}, {d.year}"
    if kind == 3:
        suffix = "th" if 11 <= d.day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
        return f"{d.day}{suffix} {month.lower()} {d.year}"
    if kind == 4:
        return f"{month[:3].lower()} {d.day} {d.year}"
    return f"{d.year}/{d.month:02d}/{d.day:02d}"


def make_amount(category: str, currency: str, rng: random.Random) -> float:
    usd = round(rng.uniform(*RANGES[category]), rng.choice([0, 2]))
    amount = usd * PER_USD[currency]
    return float(int(amount)) if currency == "JPY" else float(round(amount, rng.choice([0, 2])))


def usual_items(vendor: str, category: str) -> list[str]:
    """The two things a vendor's notes are usually for, the same every time (Delta: flights).
    Real expense notes are like that, and it's what lets a model memorise vendors."""
    return random.Random(f"{SEED}:{vendor}").sample(WHAT[category], 2)


def make_note(vendors: dict[str, list[str]], rng: random.Random, dated: bool | None) -> dict:
    """One note and its record, the vendor drawn from vendors. dated: always a date (True),
    never (False), or four times in five (None)."""
    category = rng.choice(sorted(vendors))
    vendor = rng.choice(vendors[category])
    what = rng.choice(usual_items(vendor, category))
    currency = rng.choice(sorted(CURRENCY_WORDS))
    amount = make_amount(category, currency, rng)
    has_date = rng.random() < 0.8 if dated is None else dated
    when = date(2026, 1, 1) + timedelta(days=rng.randrange(330)) if has_date else None
    paid = rng.choice(sorted(PAYMENT_WORDS)) if rng.random() < 0.75 else None
    a = amount_text(amount, currency, rng)
    v = vendor if rng.random() < 0.6 else vendor.lower()
    shape = rng.randrange(7)
    if shape == 0:
        text = f"{a} at {v} for {what}"
    elif shape == 1:
        text = f"{v} - {what} - {a}"
    elif shape == 2:
        text = f"{what} ({v}) {a}"
    elif shape == 3:
        text = f"paid {v} {a} for {what}"
    elif shape == 4:
        text = f"{what}, {a}, {v}"
    elif shape == 5:
        text = f"{v}: {a} ({what})"
    else:
        text = f"{what} from {v}, {a}"
    if when:
        d = date_text(when, rng)
        text += rng.choice([f" on {d}", f", {d}", f" ({d})", f" — date {d}"])
    if paid:
        p = rng.choice(PAYMENT_WORDS[paid])
        text += rng.choice([f", {p}", f" ({p})", f". {p}"])
    text = rng.choice(OPENERS) + text + rng.choice(CLOSERS)
    if rng.random() < 0.3:
        text = text.lower()
    record = {"vendor": vendor, "date": when.isoformat() if when else None, "amount": amount,
              "currency": currency, "category": category, "paid_with": paid}  # fmt: skip
    return {"text": text, "gold": record}


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def build() -> dict[str, list[dict]]:
    """Every split, in order; no note's text (normalised) appears twice anywhere."""
    rng = random.Random(SEED)
    taken: set[str] = set()

    def draw(vendors, n, dated, slice_name=None):
        rows = []
        while len(rows) < n:
            note = make_note(vendors, rng, dated)
            key = normalise(note["text"])
            if key not in taken:
                taken.add(key)
                rows.append({**note, "slice": slice_name} if slice_name else note)
        return rows

    test = []
    for name, dated in (("dated", True), ("undated", False)):
        n = SIZES[f"test_{name}"]
        unseen = round(n * UNSEEN_SHARE)
        test += draw(VENDORS, n - unseen, dated, name) + draw(UNSEEN, unseen, dated, name)
    rng.shuffle(test)
    return {
        "test": test,
        "valid": draw(VENDORS, SIZES["valid"], None),
        "dated": draw(VENDORS, SIZES["dated"], True),
        "mixed": draw(VENDORS, SIZES["mixed"], None),
    }


TASK_TOML = f"""# The guided capstone task, read by capstone.py. See the README's "Your own task".
name = "expenses"
base = "Qwen/Qwen2.5-1.5B-Instruct"
system = {json.dumps(SYSTEM, ensure_ascii=False)}
valid = "valid.jsonl"
test = "test.jsonl"
slice_key = "slice"     # the test notes are "dated" or "undated"
slice_scores = ["exact", "date"]  # the scores the report shows by slice
scorer = "json_fields"  # every field checked against schema.json
ship = "run2"           # the run export and serve use
entity = "vendor"       # the field whose values the leakage check compares (optional)

[train]                 # one training run per line: name = data file
run1 = "dated.jsonl"
run2 = "mixed.jsonl"

[card]                  # copied into the dataset card
source = "Generated by make_data.py (seeded): made-up notes, real brand names, no real people."
licence = "MIT, as the course code"
limits = "Templated English notes; five currencies; dates in 2026 only; one expense per note."
"""


def main(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in build().items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out / "schema.json").write_text(json.dumps(SCHEMA, indent=2) + "\n")
    (out / "task.toml").write_text(TASK_TOML, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
