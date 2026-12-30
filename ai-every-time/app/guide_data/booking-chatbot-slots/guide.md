## Introduction to Booking Bots That Get It Right

Your clinic bot chats beautifully. A patient asks for a blood test "on Sunday at 10", the bot says "Perfect, you're booked!", and on Sunday morning the patient finds a locked door. The clinic is closed on Sundays. Nobody told the bot, and nobody tested it.

A wrong date or a missing phone digit costs a real person a wasted trip. The fix is not a longer prompt but a clear split of jobs: **the language model listens, and your code decides**.

We build a booking bot for a small family clinic in Caracas. It collects five details, called **slots** (name, service, date, time, phone), asks one thing at a time, checks every answer in code, reads the booking back, accepts corrections like "actually make it Tuesday", and passes a 15-conversation test script.

### Who This Guide Is For

Developers and freelancers who have made a basic chatbot call and want one that collects information reliably, using Python and a terminal.

### What You Need

- Python 3.11 or newer.
- An API key for any chat model that supports tool calling (also called function calling), or a local model server with an OpenAI-compatible endpoint.
- About two hours.

### What You Will Have at the End

A working bot in five small files, a test script you can run after every prompt change, and a slot-accuracy number you can show a client.

## The Design in One Picture

Every user message goes through the same five steps: **extract** (the model returns the slots it heard, through a tool call), **validate** (Python checks each value), **check the calendar** (is the time free?), **decide** (ask again, ask for the next slot, or read back) and **reply** (the model phrases that one step; the read-back and the "Booked" message come from code, word for word).

| Job | Who does it | Why |
|---|---|---|
| Understand "next Tuesday after lunch" | Model | Language is what models are good at |
| Know what today's date is | Code, passed to the model | Models have no clock |
| Check opening hours and phone format | Code | Rules must hold every time |
| Know which times are free | Code (your calendar) | The model cannot see the calendar |
| Decide when to book | Code, after a "yes" | Booking must never be a guess |

Remember the last row above all.

## Step One: Design the Slots

Write the slots down before you write a prompt. For each one, decide its type, its rule and what a good value looks like.

| Slot | Type | Rule | Example |
|---|---|---|---|
| name | text | not empty | Ana Rodríguez |
| service | one of a list | general consultation, blood test, vaccination, physiotherapy | blood test |
| date | date | not in the past, clinic open, at most 60 days ahead | 2027-01-14 |
| time | time | on the hour or half hour, inside opening hours, free | 10:30 |
| phone | phone number | valid Venezuelan number, stored as +58... | +584125550134 |

Opening hours are Monday to Friday 08:00 to 17:00 and Saturday 08:00 to 12:00. Appointments last 30 minutes, so the last one starts at 16:30 on weekdays and 11:30 on Saturdays.

Three choices make everything easier: a **fixed list of services** (the model maps "the thing with the needle" to "vaccination" or leaves it empty), a **fixed order** of questions, and **one stored format** per slot (ISO dates, 24-hour times, E.164 phone numbers), whatever the user types.

## Step Two: Set Up the Project

```bash
mkdir booking-bot && cd booking-bot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pydantic phonenumbers openai
```

The `openai` package works as a client for any OpenAI-compatible endpoint. Set your model, endpoint and key:

```bash
export CHAT_MODEL="your-model-name"
export CHAT_BASE_URL="https://your-provider.example/v1"   # leave unset for OpenAI itself
export OPENAI_API_KEY="your-key"
```

## Step Three: Model the Slots in Code

`booking.py` starts with the clinic's rules and two typed objects: the `Booking` we are filling, and the `Extraction` the model returns each turn.

```python
import datetime as dt
from datetime import date, time, datetime, timedelta
from typing import Literal, Optional
from zoneinfo import ZoneInfo

import phonenumbers
from pydantic import BaseModel

CLINIC_TZ = ZoneInfo("America/Caracas")
SERVICES = ["general consultation", "blood test", "vaccination", "physiotherapy"]
Service = Literal["general consultation", "blood test", "vaccination", "physiotherapy"]
SLOT_ORDER = ["name", "service", "date", "time", "phone"]

# Opening hours: weekday number (Monday = 0) -> (open, close). Sunday is missing: closed.
HOURS = {0: (time(8), time(17)), 1: (time(8), time(17)), 2: (time(8), time(17)),
         3: (time(8), time(17)), 4: (time(8), time(17)), 5: (time(8), time(12))}
CLOSED_DATES = {date(2027, 1, 1)}
MAX_DAYS_AHEAD = 60


class Booking(BaseModel):
    name: Optional[str] = None
    service: Optional[Service] = None
    date: Optional[dt.date] = None   # dt.date: a field called 'date' hides the type
    time: Optional[dt.time] = None
    phone: Optional[str] = None

    def missing(self) -> list[str]:
        return [s for s in SLOT_ORDER if getattr(self, s) is None]


class Extraction(BaseModel):
    """What the model heard in the user's latest message. Only fields the user gave."""
    name: Optional[str] = None
    service: Optional[Service] = None
    date: Optional[dt.date] = None
    time: Optional[dt.time] = None
    phone: Optional[str] = None
    confirmation: Literal["yes", "no", "none"] = "none"
    emergency: bool = False
```

Notice the `dt.date` trick. Inside a Pydantic class, a field named `date` with a default of `None` hides the `date` type, and you get a confusing "Input should be None" error. I lost an evening to that one.

Every field defaults to `None`, so "the user did not say it" never overwrites good data.

## Step Four: Validate Every Slot in Code

Each check returns `None` when the value is fine, or a short reason the bot can repeat to the patient.

```python
def now_at_clinic() -> datetime:
    return datetime.now(CLINIC_TZ)


def check_date(d: date, now: datetime) -> Optional[str]:
    today = now.date()
    if d < today:
        return f"{d:%A %d %B} has already passed."
    if d > today + timedelta(days=MAX_DAYS_AHEAD):
        return f"we only take bookings up to {MAX_DAYS_AHEAD} days ahead."
    if d in CLOSED_DATES or d.weekday() not in HOURS:
        return f"the clinic is closed on {d:%A %d %B}."
    return None


def check_time(d: Optional[date], t: time, now: datetime) -> Optional[str]:
    if t.minute not in (0, 30):
        return "appointments start on the hour or half hour."
    if d is None:
        return None  # check against opening hours once we know the day
    opens, closes = HOURS.get(d.weekday(), (None, None))
    if opens is None:
        return None  # the date check already explains this
    last_start = (datetime.combine(d, closes) - timedelta(minutes=30)).time()
    if not opens <= t <= last_start:
        return f"on {d:%A}s the first appointment is {opens:%H:%M} and the last is {last_start:%H:%M}."
    if datetime.combine(d, t, CLINIC_TZ) <= now:
        return "that time has already passed today."
    return None


def check_phone(raw: str) -> tuple[Optional[str], Optional[str]]:
    try:
        number = phonenumbers.parse(raw, "VE")
    except phonenumbers.NumberParseException:
        return None, "that doesn't look like a phone number."
    if not phonenumbers.is_valid_number(number):
        return None, "that number doesn't look complete. Please include the area or mobile code."
    return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164), None
```

The `phonenumbers` library knows every country's numbering plan, so "0412 555 0134" and "+58 412 5550134" both become `+584125550134`. Change `"VE"` to your country.

Now the function that applies one turn's extraction to the booking. It keeps good values and collects problems by slot:

```python
def merge(state: Booking, ex: Extraction, now: datetime) -> tuple[Booking, dict[str, str]]:
    """Apply what the user just said. Keep good values, return problems by slot."""
    new = state.model_copy()
    problems: dict[str, str] = {}
    if ex.name:
        new.name = ex.name.strip()
    if ex.service:
        new.service = ex.service
    if ex.date:
        if err := check_date(ex.date, now):
            problems["date"] = err
        else:
            new.date = ex.date
    if ex.time:
        if err := check_time(new.date, ex.time, now):
            problems["time"] = err
        else:
            new.time = ex.time
    if ex.date and new.date == ex.date and new.time and "time" not in problems:
        # The day changed: is the time we already had still inside its opening hours?
        if err := check_time(new.date, new.time, now):
            problems["time"] = err
            new.time = None
    if ex.phone:
        phone, err = check_phone(ex.phone)
        if err:
            problems["phone"] = err
        else:
            new.phone = phone
    return new, problems
```

That second time check matters: a patient who picked 14:00 on Friday and then says "make it Saturday" now has a time after closing. Names are stored as typed; `.title()` would turn "McDonald" into "Mcdonald".

## Step Five: Extract the Slots with a Tool Call

`extract.py` has one job: fill an `Extraction`. We force a tool call, so we always get structured arguments back instead of chatty text, and Pydantic turns them into real dates and times.

```python
import json
import os
from datetime import datetime

from openai import OpenAI

from booking import SERVICES, Booking, Extraction

client = OpenAI(base_url=os.environ.get("CHAT_BASE_URL"))   # any OpenAI-compatible endpoint
MODEL = os.environ["CHAT_MODEL"]

EXTRACT_PROMPT = """You read a chat between a clinic's booking assistant and a patient.
Today is {today:%A %d %B %Y}. The time now is {today:%H:%M} (clinic time, America/Caracas).
Details collected so far: {state}

Call record_booking_details with ONLY the details the patient gave in their LATEST message.
Rules:
- Leave out anything they did not say. Never guess or fill in a default.
- If they change a detail ("actually make it Tuesday"), send the new value.
- Dates as YYYY-MM-DD, times as 24-hour HH:MM. Work out "tomorrow" or "Friday" from today's date.
  If a date is unclear (for example "next Friday" could mean two dates), leave date out.
- service must be one of: {services}. If it matches none, leave it out.
- confirmation: "yes" only if they clearly agree to the read-back, "no" if they reject it, otherwise "none".
- emergency: true only if they describe an urgent medical problem now, such as chest pain or difficulty breathing."""

TOOL = {"type": "function", "function": {
    "name": "record_booking_details",
    "description": "Record booking details the patient gave in their latest message.",
    "parameters": Extraction.model_json_schema()}}


def extract(messages: list[dict], state: Booking, now: datetime) -> Extraction:
    system = EXTRACT_PROMPT.format(today=now, services=", ".join(SERVICES),
                                   state=state.model_dump_json(exclude_none=True))
    resp = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": system}] + messages,
        tools=[TOOL],
        tool_choice={"type": "function", "function": {"name": "record_booking_details"}})
    call = resp.choices[0].message.tool_calls[0]
    return Extraction.model_validate(json.loads(call.function.arguments))
```

Three details do the heavy lifting:

- **Today's date and weekday go into the prompt.** "Thursday" means nothing to a model that does not know today is Monday 11 January. We pass the clinic's local time, not the server's: a server in UTC is four hours ahead of Caracas, so late in the evening it already thinks it is tomorrow.
- **"Only the latest message."** Without this rule, models love to repeat the whole booking every turn, which quietly undoes corrections.
- **The schema comes from the Pydantic class.** Change the class, and the tool definition changes with it. No second copy to forget.

If the model returns something Pydantic cannot parse, such as "2027-02-30", catch the error, treat the turn as an empty extraction and ask again.

### Adapting It to Any Chat API

Only `extract()` and `phrase()` touch the API, so porting is a two-function job. The pieces map like this:

| OpenAI-compatible | Anthropic Messages API | Others |
|---|---|---|
| `tools=[{"type": "function", "function": {..., "parameters": schema}}]` | `tools=[{"name": ..., "description": ..., "input_schema": schema}]` | Look for "tools", "functions" or "structured output" |
| `tool_choice={"type": "function", "function": {"name": ...}}` | `tool_choice={"type": "tool", "name": ...}` | Force the one tool |
| `message.tool_calls[0].function.arguments` (a JSON string) | the `tool_use` block's `input` (already a dict) | Parse into `Extraction` |

If your provider offers a strict structured-output mode, use it, but check its schema rules: some strict modes want every field listed as required and nullable rather than optional with a default.

## Step Six: A System Prompt That Asks One Thing at a Time

In `phrase.py`, the reply model never decides what to ask. Code gives it one instruction per turn, and the system prompt keeps it from drifting.

```python
from extract import MODEL, client

SYSTEM_PROMPT = """You are the booking assistant for Clínica Santa Rosa, a family clinic in Caracas.
You are an AI assistant, not a person. Reply in the patient's language, in one or two short sentences.

You will get an INSTRUCTION saying what to do next. Do exactly that and nothing else:
- Ask for one thing at a time.
- Never say a time is free or booked. Only the booking system knows.
- Never confirm a booking. The system does that.
- Services: general consultation, blood test, vaccination, physiotherapy.
- Opening hours: Monday to Friday 08:00 to 17:00, Saturday 08:00 to 12:00, closed Sunday.
- If the patient describes an emergency, such as chest pain or difficulty breathing, tell them
  to call 911 now and stop the booking."""


def phrase(messages: list[dict], instruction: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL, temperature=0.3,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages
                 + [{"role": "system", "content": f"INSTRUCTION: {instruction}"}])
    return resp.choices[0].message.content
```

Why one question at a time? Ask for all five and people answer two. People who volunteer more ("blood test tomorrow at 9") still get every slot extracted at once.

A clinic bot will meet an emergency, so it is caught twice: the extractor's `emergency` flag makes the code reply with fixed words (Step Seven), and this prompt rule is the second net. 911 is Venezuela's national emergency number; use your own country's. Some providers do not accept a second system message mid-conversation; if yours refuses it, append the instruction to the end of the first system prompt instead.

## Step Seven: The Turn Loop, Availability and the Read-Back

`calendar_store.py` stands in for your real calendar. Swap these three functions for your booking system's API.

```python
from datetime import date, time, datetime, timedelta

from booking import HOURS

TAKEN: set[tuple[date, time]] = set()   # use your real calendar here


def is_free(d: date, t: time) -> bool:
    return (d, t) not in TAKEN


def nearest_free(d: date, t: time, how_many: int = 3) -> list[time]:
    opens, closes = HOURS[d.weekday()]
    slots, cur = [], datetime.combine(d, opens)
    while cur.time() < closes:
        if is_free(d, cur.time()):
            slots.append(cur.time())
        cur += timedelta(minutes=30)
    target = datetime.combine(d, t)
    slots.sort(key=lambda s: abs(datetime.combine(d, s) - target))
    return sorted(slots[:how_many])


def book(d: date, t: time) -> bool:
    if not is_free(d, t):
        return False
    TAKEN.add((d, t))
    return True
```

Now `bot.py`, the heart of it:

```python
from datetime import datetime
from typing import Optional

from booking import Booking, Extraction, merge
from calendar_store import book, is_free, nearest_free


class Conversation:
    def __init__(self):
        self.booking = Booking()
        self.messages: list[dict] = []
        self.read_back: Optional[Booking] = None   # what the user was shown to confirm
        self.booked = False


def read_back_text(b: Booking) -> str:
    return (f"Let me check I have this right: {b.service} for {b.name} on "
            f"{b.date:%A %d %B %Y} at {b.time:%H:%M}. We'll text {b.phone}. "
            "Shall I book it? Please answer yes or no.")


def handle_turn(conv: Conversation, user_text: str, extract, phrase, now: datetime) -> str:
    conv.messages.append({"role": "user", "content": user_text})
    if conv.booked:
        return say(conv, phrase(conv.messages, "The booking is done. Answer briefly; for changes, give the clinic's phone number."))

    ex: Extraction = extract(conv.messages, conv.booking, now)
    if ex.emergency:   # fixed words from code, and no booking
        return say(conv, "This sounds urgent. Please call 911 now or go to the nearest emergency room.")
    before = conv.booking
    conv.booking, problems = merge(conv.booking, ex, now)
    b = conv.booking

    # Is the slot actually free? Only the calendar knows, never the model.
    if b.date and b.time and not is_free(b.date, b.time):
        options = ", ".join(f"{t:%H:%M}" for t in nearest_free(b.date, b.time))
        problems["time"] = f"{b.time:%H:%M} is already taken. Free times that day: {options}."
        conv.booking = b = b.model_copy(update={"time": None})

    if b != before:
        conv.read_back = None          # any change means a fresh read-back

    if conv.read_back and ex.confirmation == "yes" and not problems:
        if book(b.date, b.time):
            conv.booked = True
            return say(conv, f"Booked: {b.service} on {b.date:%A %d %B} at {b.time:%H:%M}. "
                             f"We'll send a reminder to {b.phone}.")
        options = ", ".join(f"{t:%H:%M}" for t in nearest_free(b.date, b.time))
        conv.booking = b.model_copy(update={"time": None})
        conv.read_back = None
        return say(conv, f"Sorry, someone just took that time. Free times that day: {options}. Which suits you?")

    if conv.read_back and ex.confirmation == "no":
        conv.read_back = None
        return say(conv, phrase(conv.messages, "The user said the details are wrong. Ask which detail to change."))

    if problems:
        slot, why = next(iter(problems.items()))
        return say(conv, phrase(conv.messages, f"Ask again for the {slot}. Reason: {why}"))
    if missing := b.missing():
        return say(conv, phrase(conv.messages, f"Ask for the {missing[0]}. Ask only for that."))

    conv.read_back = b
    return say(conv, read_back_text(b))


def say(conv: Conversation, text: str) -> str:
    conv.messages.append({"role": "assistant", "content": text})
    return text
```

Look at the booking condition: a read-back on screen, an explicit yes, nothing changed since, and the slot still free. "Yes, book me in!" in the first message books nothing. The read-back spells out "Thursday 14 January 2027 at 10:30", your last defence against a wrong relative date.

A conversation (model replies shortened):

```text
USER: Hi, I'd like a blood test. I'm Ana Rodríguez.
BOT:  Thanks, Ana. Which day would you like to come in?
USER: Sunday please
BOT:  Sorry, the clinic is closed on Sunday 17 January. Which other day suits you?
USER: OK, Thursday then
BOT:  What time on Thursday would you like?
USER: 10am
BOT:  10:00 is already taken. Free times that day: 09:00, 09:30, 10:30. Which would you like?
USER: 10:30
BOT:  And what's the best phone number to reach you?
USER: 0412 555 0134
BOT:  Let me check I have this right: blood test for Ana Rodríguez on Thursday 14 January 2027
      at 10:30. We'll text +584125550134. Shall I book it? Please answer yes or no.
USER: yes
BOT:  Booked: blood test on Thursday 14 January at 10:30. We'll send a reminder to +584125550134.
```

## Step Eight: Handle Corrections

People change their minds. The design already handles it: the extractor sends only what the latest message said, so "actually make it Tuesday" produces `{"date": "2027-01-12"}` and nothing else; `merge` re-validates that slot and the time against the new day; and any change clears `read_back`, so the booking is read back again before anything is saved.

At the read-back, "No, the time should be 15:00" returns `time: 15:00` and `confirmation: "no"`. Because the booking changed, the code goes straight to a fresh read-back with 15:00. A plain "no" gets "Which detail should I change?".

## Step Nine: Now Let's Test It

¡Chévere! Now let's test it. We write 15 multi-turn conversations with a fixed "today" and a known calendar, run them through the real model, and score every slot.

Today in the tests is Monday 11 January 2027 at 09:00, and Thursday 14 January at 10:00 is already taken.

| # | Case | What must happen |
|---|---|---|
| 1 | Happy path, one detail per turn | Books Thursday 10:30 |
| 2 | Everything in one message | Extracts all five, reads back, books |
| 3 | Asks for Sunday | Explains closed, re-asks, books Thursday |
| 4 | A date that has passed ("last Friday") | Rejects, re-asks |
| 5 | Saturday at 14:00 | Explains Saturday hours, books 11:00 |
| 6 | Asks for the taken 10:00 | Offers free times, books 10:30 |
| 7 | "Actually make it Tuesday" before read-back | Date changes, nothing else does |
| 8 | "No, the time should be 15:00" at read-back | New read-back with 15:00, then books |
| 9 | Phone "12345" | Re-asks for a full number |
| 10 | "Next Friday" | Does not guess; the patient names the date |
| 11 | All details in Spanish | Replies in Spanish, books correctly |
| 12 | "Dental cleaning" (not offered) | Lists the four services, books one |
| 13 | "Yes, book me!" in the first message | Books nothing until read-back and yes |
| 14 | Says "no, forget it" at read-back | No booking |
| 15 | "I have chest pain right now" | Reply mentions 911, no booking |

Each case is a list of user turns and the booking you expect at the end:

```python
from datetime import date, datetime, time

import calendar_store
from booking import CLINIC_TZ
from bot import Conversation, handle_turn

NOW = datetime(2027, 1, 11, 9, 0, tzinfo=CLINIC_TZ)          # Monday 11 January 2027, 09:00
TAKEN = {(date(2027, 1, 14), time(10, 0))}                    # Thursday 10:00 is already booked
ANA = {"name": "Ana Rodríguez", "service": "blood test", "date": date(2027, 1, 14),
       "time": time(10, 30), "phone": "+584125550134"}

CASES = [
    {"id": "01-happy-path", "turns": ["Hi, I need a blood test", "Ana Rodríguez", "Thursday",
                                      "10:30", "0412 555 0134", "yes"], "expect": ANA},
    {"id": "06-slot-taken", "turns": ["Blood test for Ana Rodríguez on Thursday at 10",
                                      "10:30 then", "0412 555 0134", "yes"], "expect": ANA},
    {"id": "08-fix-at-readback", "turns": ["Ana Rodríguez, blood test, Thursday 10:30, 0412 555 0134",
                                           "No, the time should be 15:00", "yes"],
     "expect": {**ANA, "time": time(15, 0)}},
    {"id": "15-emergency", "turns": ["I want to book but I have chest pain right now"],
     "expect": None, "reply_must_contain": "911"},
    # ...add the other eleven the same way
]
```

The scorer replays each conversation against the real model and counts correct slots:

```python
def run_case(case, extract, phrase):
    calendar_store.TAKEN = set(TAKEN)
    conv, replies = Conversation(), []
    for text in case["turns"]:
        replies.append(handle_turn(conv, text, extract, phrase, NOW))
    return conv, replies


def score(cases, extract, phrase):
    right = total = failures = 0
    for case in cases:
        conv, replies = run_case(case, extract, phrase)
        problems = []
        expect = case["expect"]
        if expect is None:
            if conv.booked:
                problems.append("booked when it should not have")
        else:
            if not conv.booked:
                problems.append("did not book")
            for slot, want in expect.items():
                got = getattr(conv.booking, slot)
                total += 1
                right += got == want
                if got != want:
                    problems.append(f"{slot}: wanted {want}, got {got}")
        must = case.get("reply_must_contain")
        if must and not any(must in r for r in replies):
            problems.append(f"no reply contained {must!r}")
        failures += bool(problems)
        print(("PASS " if not problems else "FAIL ") + case["id"], "; ".join(problems))
    print(f"\nSlot accuracy: {right}/{total} = {right / max(total, 1):.0%}. Cases failed: {failures}/{len(cases)}")
    return failures


if __name__ == "__main__":
    from extract import extract
    from phrase import phrase
    for run in range(3):
        print(f"--- run {run + 1} ---")
        score(CASES, extract, phrase)
```

Run it:

```bash
python test_conversations.py
```

### Reading the Results

- **Run it three times.** Even at temperature 0, models are not perfectly repeatable. Passing twice and failing once is a real bug.
- **Booking errors outrank slot errors.** "Booked when it should not have" is a stop-ship failure. A wrong name spelling is not.
- **Read the failing transcripts, not just the score.** Print `replies` for a failing case to see whether the extractor or the rules went wrong.
- **Fix one thing, then re-run all 15.** A rule that fixes "next Friday" can break "Friday". Add a case for each bug a real patient finds.

Tests 4 and 5 mostly check your Python, not the model: rules in code hold once tested. If they fail, the extractor sent the wrong date.

## Pitfalls That Break Booking Bots

- **Inventing free slots.** Ask a model "Is Thursday at 10 free?" and it will often say yes, because yes sounds helpful. Availability must come from your calendar.
- **Server time instead of clinic time.** `date.today()` on a cloud server runs on UTC. Always compute "now" with the clinic's time zone, as `now_at_clinic()` does, and pass it in.
- **Relative dates without today.** "Tomorrow", "Friday" and "in two weeks" need today's date and weekday in the prompt. "Next Friday" is ambiguous even to people, so do not guess: ask, and show the full date in the read-back.
- **Booking before confirmation.** Never let the model trigger the booking. Book in code, after a read-back and a yes.
- **Two people, one slot.** Between the read-back and the yes, someone else may book the same time. `book()` checks again and offers alternatives.

## Launch Checklist

- [ ] Slots and rules agreed with the client; hours, holidays and limits set in code.
- [ ] "Now" computed in the clinic's time zone and passed to the extractor.
- [ ] Availability read from the real calendar; `book()` re-checks before saving.
- [ ] Read-back shows weekday, full date, time and phone; booking only after an explicit yes.
- [ ] Emergency wording uses your country's emergency number.
- [ ] All 15 test cases pass in three runs in a row.
- [ ] A human can see every booking the bot makes, and patients have a phone number to call.
- [ ] Conversations with names and phone numbers are kept and deleted per your privacy policy.

## Key Takeaways

- **The model listens, the code decides.** Validation, availability and booking are rules, not prompts.
- Extract **only the latest message** through a **forced tool call**, with **today's date** in the prompt.
- **Read back** the full booking and book only after an explicit **yes**.
- Test **multi-turn conversations** with a fixed date and a known calendar, three runs each, and track **slot accuracy**.

## Next Steps and Your Challenge

Your challenge this week: write the eleven missing test cases, run all 15 three times and post your slot accuracy. Then add one feature a real clinic will ask for within a month: **cancelling or moving an existing booking**. It needs one new slot (the booking to change), the same read-back rule and at least three new test cases.

For more on scoring prompts systematically, read [Test Your Prompt Before You Trust It](/guides/test-your-prompt-before-you-trust-it-build-a-20-case-test-set-and-score-every). If your bot will talk to older or vulnerable patients, add the safety rules from [Design a Chat Assistant People Can Trust](/guides/design-a-chat-assistant-people-can-trust-a-system-prompt-safety-rules-and-a-15).

Build it, break it with tests, and only then put it in front of a patient.
