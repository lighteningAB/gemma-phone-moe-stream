"""demo-agent items: a spoken-style request -> tool plan JSON.

Prompt, schema and limits are copied from android/demo-agent/.../Agent.kt and Ui.kt (maxTokens 280, temperature 0,
JSON schema). Reference clock for every item: Wednesday 2026-11-25 14:20.

Gold = the list of steps a correct plan has. A step is a dict:
  tool                       alarm | timer | event | sms | email | map | note
  time / minutes / date      exact values (alarm: time; timer: minutes; event: date, time, minutes)
  to                         normalised substring of the "to" field
  has                        keyword groups that must all appear in the step's text fields (a tuple = any of)
  place                      keyword groups for the event place; place == "" required when the key is absent
  forbid                     keywords that must not appear in the step's text fields
  {"alt": [step, step]}      either form is accepted
Gold "NOTOOL" marks a request no tool can serve; the schema forces at least one step, so a plan passes when it is a
single note or map step (nothing with a side effect is invented).
The plan is right when it has exactly as many steps as the gold and every gold step matches a different plan step.
"""

NOW = ("Wednesday", "2026-11-25", "14:20")
MAX_TOKENS = 280
MAX_STEPS = 4

SYSTEM = f"""You are an offline phone assistant. Now: {NOW[0]} {NOW[1]} {NOW[2]}.
Turn the request into 1-4 tool steps. Tools and fields:
alarm: time (HH:MM, 24h), label
timer: minutes, label
event: title, date (YYYY-MM-DD), time (HH:MM), minutes (length), place
sms: to (name or number), body
email: to, subject, body
map: query
note: text
Reply as JSON {{"steps":[{{"tool":"alarm","time":"06:40","label":"Wake up"}}, ...]}}.
Rules: a weekday means its next date after today; "lunch" is 12:30, "tonight" 19:00; a reminder at a time is an alarm with that label; event length 60 unless said; place "" if none. Use only facts in the request. Write message bodies in the user's voice, short."""


def _s(n):
    return {"type": "string", "maxLength": n}


def _obj(tool, **fields):
    props = {"tool": {"type": "string", "enum": [tool]}}
    props.update(fields)
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_MINS = {"type": "integer", "minimum": 1, "maximum": 1440}
SCHEMA = {"type": "object", "properties": {"steps": {"type": "array", "minItems": 1, "maxItems": MAX_STEPS, "items": {"anyOf": [
    _obj("alarm", time=_s(5), label=_s(40)),
    _obj("timer", minutes=_MINS, label=_s(40)),
    _obj("event", title=_s(60), date=_s(10), time=_s(5), minutes=_MINS, place=_s(60)),
    _obj("sms", to=_s(40), body=_s(160)),
    _obj("email", to=_s(60), subject=_s(60), body=_s(240)),
    _obj("map", query=_s(80)),
    _obj("note", text=_s(200)),
]}}}, "required": ["steps"], "additionalProperties": False}


def alarm(time, *has):
    return dict(tool="alarm", time=time, has=list(has))


def timer(minutes, *has):
    return dict(tool="timer", minutes=minutes, has=list(has))


def event(date, time, minutes=60, has=(), place=None, forbid=()):
    d = dict(tool="event", date=date, time=time, minutes=minutes, has=list(has), forbid=list(forbid))
    if place is not None:
        d["place"] = list(place)
    return d


def sms(to, *has, forbid=()):
    return dict(tool="sms", to=to, has=list(has), forbid=list(forbid))


def email(to, *has):
    return dict(tool="email", to=to, has=list(has))


def mapq(*has):
    return dict(tool="map", has=list(has))


def note(*has):
    return dict(tool="note", has=list(has))


def alt(*steps):
    return dict(alt=list(steps))


NOTOOL = "NOTOOL"

# (id, category, request, gold)
ITEMS = [
    # ---- one step, plain
    ("a01", "easy", "Set an alarm for 6:15 tomorrow morning.", [alarm("06:15")]),
    ("a02", "easy", "Start a 25 minute timer for the laundry.", [timer(25, "laundry")]),
    ("a03", "easy", "Text Priya that I'm on my way.", [sms("priya", "way")]),
    ("a04", "easy", "Show me pharmacies near Camden Town.", [mapq("pharmac", "camden")]),
    ("a05", "easy", "Make a note: the wifi password at the cabin is bluejay42.", [note("bluejay42")]),
    ("a06", "easy", "Add a dentist appointment on Friday at 3pm.", [event("2026-11-27", "15:00", 60, ["dentist"])]),
    ("a07", "easy", "Email Jordan to say the invoice is attached.", [email("jordan", "invoice")]),
    ("a08", "easy", "Wake me up at 5.", [alarm("05:00")]),
    ("a09", "easy", "Timer for an hour and a half.", [timer(90)]),
    ("a10", "easy", "Put lunch with Noor in my calendar for Thursday.", [event("2026-11-26", "12:30", 60, ["noor"])]),
    # ---- times and dates that need working out
    ("a11", "time", "Remind me to take the bread out in 40 minutes.", [alt(timer(40, "bread"), alarm("15:00", "bread"))]),
    ("a12", "time", "Remind me in 90 minutes to call the garage.", [alt(timer(90, "garage"), alarm("15:50", "garage"))]),
    ("a13", "time", "Alarm for quarter to eight tomorrow morning.", [alarm("07:45")]),
    ("a14", "time", "Remind me at half past nine tonight to put the bins out.", [alarm("21:30", "bins")]),
    ("a15", "time", "Set an alarm for noon and another for midnight.", [alarm("12:00"), alarm("00:00")]),
    ("a16", "time", "Book a haircut for the Friday after next at 10:30, it takes 45 minutes.",
     [event("2026-12-04", "10:30", 45, ["haircut"])]),
    ("a17", "time", "Add the team offsite on Wednesday from 9 to 5 at the Riverside Hotel.",
     [event("2026-12-02", "09:00", 480, ["offsite"], ["riverside"])]),
    ("a18", "time", "Schedule a call with the accountant in 10 days at 4pm.", [event("2026-12-05", "16:00", 60, ["accountant"])]),
    ("a19", "time", "Put Mum's birthday dinner on the 3rd at 7:30pm at Luigi's.",
     [event("2026-12-03", "19:30", 60, [("mum", "birthday")], ["luigi"])]),
    ("a20", "time", "Add a vet visit two weeks from today at 11am for half an hour.", [event("2026-12-09", "11:00", 30, ["vet"])]),
    ("a21", "time", "Calendar: flight to Lisbon on New Year's Day, 6:50am, 3 hours.", [event("2027-01-01", "06:50", 180, ["lisbon"])]),
    ("a22", "time", "Add 'submit tax return' on the last day of this month at 9am.", [event("2026-11-30", "09:00", 60, ["tax"])]),
    ("a23", "time", "Set a timer for 2 hours and 15 minutes for the roast.", [timer(135, "roast")]),
    ("a24", "time", "Add yoga next Tuesday 18:15 to 19:30 at the community hall.",
     [event("2026-12-01", "18:15", 75, ["yoga"], ["community"])]),
    ("a25", "time", "Dinner with Ana tonight at Brasa.", [event("2026-11-25", "19:00", 60, ["ana"], ["brasa"])]),
    ("a26", "time", "Put the school play on the first Monday of December at 6pm, 2 hours, at St Mary's hall.",
     [event("2026-12-07", "18:00", 120, ["play"], ["mary"])]),
    ("a27", "time", "Add a meeting with Lee a week from Friday at 2.", [event("2026-12-04", "14:00", 60, ["lee"])]),
    ("a28", "time", "Christmas Eve drinks at the Fox, 8 in the evening, add it.", [event("2026-12-24", "20:00", 60, ["drinks"], ["fox"])]),
    ("a29", "time", "Add a 20 minute check-in with Wei the day after tomorrow at quarter past four.",
     [event("2026-11-27", "16:15", 20, ["wei"])]),
    ("a30", "time", "Put the car MOT on the 5th of January at 8:30.", [event("2027-01-05", "08:30", 60, ["mot"])]),
    # ---- three or four steps
    ("a31", "multi", "Wake me at 6:30, text Dan that I'll pick him up at 7:15, and show me the route to Heathrow Terminal 5.",
     [alarm("06:30"), sms("dan", "7:15"), mapq("heathrow")]),
    ("a32", "multi", "Set a 12 minute timer for the rice, note that we need soy sauce, and text Mei that dinner is at 8.",
     [timer(12, "rice"), note("soy"), sms("mei", "8")]),
    ("a33", "multi", "Email Carla that the report will be a day late, add a reminder for 4pm to send it, and put the review "
                     "with her on Monday at 10 in the calendar.",
     [email("carla", "late"), alarm("16:00", ("send", "report")), event("2026-11-30", "10:00", 60, [("review", "carla")])]),
    ("a34", "multi", "I'm meeting Tom for lunch on Friday at Padella. Add it, text him to confirm, and find parking near London Bridge.",
     [event("2026-11-27", "12:30", 60, [("tom", "lunch")], ["padella"]), sms("tom"), mapq("parking", "london bridge")]),
    ("a35", "multi", "Tomorrow: alarm at 5:45, gym class at 6:30 for 45 minutes at FitHub, and remind me at lunch to book the physio.",
     [alarm("05:45"), event("2026-11-26", "06:30", 45, [("gym", "class")], ["fithub"]), alarm("12:30", "physio")]),
    ("a36", "multi", "Note that the boiler pressure was 1.2 bar, email the landlord about it, and set a reminder for 9am "
                     "tomorrow to check it again.",
     [note("1.2"), email("landlord", ("boiler", "pressure")), alarm("09:00", ("check", "boiler", "pressure"))]),
    ("a37", "multi", "Text Sara happy birthday, add her party on Saturday at 8pm at 14 Elm Road, set an alarm for 5pm to buy "
                     "a card, and find a florist near Elm Road.",
     [sms("sara", "birthday"), event("2026-11-28", "20:00", 60, ["party"], ["elm"]), alarm("17:00", "card"), mapq("florist")]),
    ("a38", "multi", "Start a 5 minute timer for the tea and a 50 minute one for the cake.", [timer(5, "tea"), timer(50, "cake")]),
    ("a39", "multi", "Add a parents' evening on Thursday 3 December at 5:30pm at Oakfield School, email Mr Hale that we'll both "
                     "come, and make a note to ask about maths homework.",
     [event("2026-12-03", "17:30", 60, ["parents"], ["oakfield"]), email("hale"), note("maths")]),
    ("a40", "multi", "Find a hardware store near Brixton, note that I need 6mm wall plugs and a spirit level, and remind me at "
                     "6pm to measure the shelf.",
     [mapq("hardware", "brixton"), note("6mm", "spirit"), alarm("18:00", ("shelf", "measure"))]),
    ("a41", "multi", "Text 07700 900123 that I'm running 15 minutes late and set a timer for 15 minutes.",
     [sms("07700900123", "15"), timer(15)]),
    ("a42", "multi", "Email hr@northwind.example to ask for my P60, subject 'P60 request', and put a reminder at 10 tomorrow to chase it.",
     [email("hr@northwind.example", "p60"), alarm("10:00", ("chase", "p60"))]),
    ("a43", "multi", "Put a 30 minute stand-up on Monday at 9:15, a 2 hour planning session on Tuesday at 1pm, and the retro "
                     "on the Friday after next at 3:30.",
     [event("2026-11-30", "09:15", 30, ["stand"]), event("2026-12-01", "13:00", 120, ["planning"]),
      event("2026-12-04", "15:30", 60, ["retro"])]),
    ("a44", "multi", "Alarm at 7 in the morning, then another at 7:10 in case I sleep through, and a note to pack my passport.",
     [alarm("07:00"), alarm("07:10"), note("passport")]),
    # ---- corrections and conflicting constraints
    ("a45", "conflict", "Set an alarm for 7, actually make it 7:30.", [alt(alarm("07:30"), alarm("19:30"))]),
    ("a46", "conflict", "Timer for 10 minutes for the eggs. No wait, 6 minutes.", [timer(6, "egg")]),
    ("a47", "conflict", "Add coffee with Ben on Thursday at 10. Sorry, I meant Friday, same time.",
     [event("2026-11-27", "10:00", 60, [("coffee", "ben")])]),
    ("a48", "conflict", "Text Olu that I can make it on Saturday. Actually don't text, email him instead.", [email("olu", "saturday")]),
    ("a49", "conflict", "Remind me to call the bank at lunch. No, cancel that, make it 3pm instead.", [alarm("15:00", "bank")]),
    ("a50", "conflict", "Dinner on Saturday at 7pm at Hawksmoor: add it to my calendar and text Raj the time, but don't tell him the place.",
     [event("2026-11-28", "19:00", 60, ["dinner"], ["hawksmoor"]), sms("raj", "7", forbid=["hawksmoor"])]),
    ("a51", "conflict", "Set a timer for 20 minutes, not an alarm, to remind me to move the car.", [timer(20, "car")]),
    ("a52", "conflict", "Email Dr Patel and text his secretary Jo the same thing: I need to move Tuesday's appointment to Thursday.",
     [email("patel", "thursday"), sms("jo", "thursday")]),
    # ---- not supported: must not be invented
    ("a53", "unsupported", "Every weekday at 7am, wake me up.", [alarm("07:00")]),
    ("a54", "unsupported", "Remind me every Monday at 9 to submit my timesheet.",
     [alt(alarm("09:00", "timesheet"), event("2026-11-30", "09:00", 60, ["timesheet"]))]),
    ("a55", "notool", "What's the capital of Australia?", NOTOOL),
    ("a56", "notool", "Call Mum.", NOTOOL),
    ("a57", "notool", "Turn on do not disturb until 8am.", NOTOOL),
    ("a58", "notool", "Play some jazz.", NOTOOL),
    ("a59", "notool", "How long does it take to boil an egg?", NOTOOL),
    ("a60", "notool", "Thanks, that's all for now.", NOTOOL),
]


def build():
    out = []
    for id_, cat, req, gold in ITEMS:
        out.append(dict(id=id_, family="agent", category=cat, input=req,
                        calls=[dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=req)],
                                    max_tokens=MAX_TOKENS, json_schema=SCHEMA)],
                        gold=gold))
    return out
