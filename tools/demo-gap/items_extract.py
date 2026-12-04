"""demo-extract items: messy text -> typed record.

Prompts, schemas and token limits are copied from android/demo-extract/.../Extraction.kt. Two calls per item, as in
the app: (1) classify with a grammar that allows only the five type names, (2) extract with the JSON schema of the
GOLD type (so a wrong classification does not hide the extraction result; classification is scored on its own).
Today is Wednesday 2026-11-25 for every item. All people, shops, numbers and addresses are invented.

Gold: field -> rule. Rules:
  ("eq", v)        equal after lower-casing and dropping everything but letters and digits
  ("any", [v..])   "eq" against any of the values
  ("in", [v..])    the normalised output contains any of the normalised values
  ("has", [g..])   every keyword group appears, case-insensitive (a tuple = any of)
  ("date", v) / ("time", v)   exact string
  ("num", x)       number within 0.005
  ("digits", [v..])  the digits of the output equal the digits of any value
  ("empty",)       must be "" (or 0): nothing in the text for this field
  ("prices", [..]) the multiset of item prices (negative lines dropped) equals this
  ("count", n)     list length
  ("items", [g..]) every keyword group is found in some ingredient item
  ("amounts", {kw: text}) the ingredient whose item contains kw has an amount containing text
Fields that have no single right answer in a text are left out of its gold.
"""
import json

TODAY = ("Wednesday", "2026-11-25")
MAX_INPUT_CHARS = 1400
SYSTEM = ("You turn messy text into structured data. Copy names, numbers and codes exactly as written. "
          "Never invent a value: if it is not in the text, use an empty string, or 0 for numbers.")
TYPES = ["receipt", "event", "contact", "shipment", "recipe"]
CLASSIFY_TASK = "What kind of text is this: receipt, event, contact, shipment or recipe? Answer with one word."
CLASSIFY_GRAMMAR = "root ::= " + " | ".join(f'"{t}"' for t in TYPES)
TODAY_LINE = f"Today is {TODAY[0]} {TODAY[1]}."
TASK = {
    "receipt": "Extract the receipt as JSON with: merchant, date (YYYY-MM-DD), currency (3-letter code), "
               "items (up to 8, each with name, qty as an integer, price = the line amount as printed), tax (0 if none), "
               f"total, payment (how it was paid). {TODAY_LINE}",
    "event": "Extract the event as JSON with: title (short), date (YYYY-MM-DD), start_time (HH:MM, 24-hour), "
             f"end_time (HH:MM or empty), location, organizer, notes (one short line). {TODAY_LINE} "
             "If the year is not written, use the next such date from today.",
    "contact": "Extract the person as JSON with: name, job_title, company, phone (as written), email, "
               "website, address (one line).",
    "recipe": "Extract the recipe as JSON with: title, servings (integer), total_minutes (integer), "
              "ingredients (up to 12, each with amount and item), steps (up to 6 short steps, at most 15 words each).",
}
TASK["shipment"] = ("Extract the parcel as JSON with: carrier, tracking_number, status (one of ordered, shipped, "
                    "in_transit, out_for_delivery, delivered, exception), eta (YYYY-MM-DD expected delivery date), "
                    f"contents (short), sender (the shop). {TODAY_LINE}")
MAXTOK = {"receipt": 220, "event": 150, "contact": 140, "shipment": 130, "recipe": 320}


def _str(*names):
    return {n: {"type": "string"} for n in names}


def _obj(props, required):
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


SHIP = ["ordered", "shipped", "in_transit", "out_for_delivery", "delivered", "exception"]
SCHEMA = {
    "receipt": _obj({**_str("merchant", "date", "currency"),
                     "items": {"type": "array", "maxItems": 8, "items": _obj(
                         {"name": {"type": "string"}, "qty": {"type": "integer"}, "price": {"type": "number"}}, ["name", "qty", "price"])},
                     "tax": {"type": "number"}, "total": {"type": "number"}, **_str("payment")},
                    ["merchant", "date", "currency", "items", "tax", "total", "payment"]),
    "event": _obj(_str("title", "date", "start_time", "end_time", "location", "organizer", "notes"),
                  ["title", "date", "start_time", "end_time", "location", "organizer", "notes"]),
    "contact": _obj(_str("name", "job_title", "company", "phone", "email", "website", "address"),
                    ["name", "job_title", "company", "phone", "email", "website", "address"]),
    "shipment": _obj({**_str("carrier", "tracking_number"), "status": {"type": "string", "enum": SHIP},
                      **_str("eta", "contents", "sender")},
                     ["carrier", "tracking_number", "status", "eta", "contents", "sender"]),
    "recipe": _obj({**_str("title"), "servings": {"type": "integer"}, "total_minutes": {"type": "integer"},
                    "ingredients": {"type": "array", "minItems": 1, "maxItems": 12, "items": _obj(_str("amount", "item"), ["amount", "item"])},
                    "steps": {"type": "array", "minItems": 1, "maxItems": 6, "items": {"type": "string"}}},
                   ["title", "servings", "total_minutes", "ingredients", "steps"]),
}

E = ("empty",)

ITEMS = [
    # =========================================================== events
    ("e01", "event", "easy", """Team lunch
Friday 27 November 2026, 12:30–14:00
Nonna's Kitchen, 8 Bridge Street
Organised by Farah""",
     dict(title=("has", ["lunch"]), date=("date", "2026-11-27"), start_time=("time", "12:30"), end_time=("time", "14:00"),
          location=("has", ["nonna"]), organizer=("in", ["Farah"]))),
    ("e02", "event", "no year", """Book club!! We're doing 'Piranesi' this time.
Sunday 10th Jan, 4pm at Imogen's (Flat 3, 22 Harcourt Rd). Bring snacks.
- Imogen""",
     dict(title=("has", ["book club"]), date=("date", "2027-01-10"), start_time=("time", "16:00"), end_time=E,
          location=("has", ["harcourt"]), organizer=("in", ["Imogen"]))),
    ("e03", "event", "two dates", """You're invited to Kofi & Lena's housewarming!
RSVP by 1 December.
The party is on Saturday 12 December from 6pm to 11pm.
Address: 5 Larch Close, Leeds LS6. Text Lena if you get lost.""",
     dict(title=("has", ["housewarming"]), date=("date", "2026-12-12"), start_time=("time", "18:00"), end_time=("time", "23:00"),
          location=("has", ["larch"]))),
    ("e04", "event", "two dates", """UPDATE: the Q4 planning workshop has MOVED. It was Tuesday 1 Dec; it is now Thursday 3 Dec, same time (09:30-12:00), but in Room 4.2 instead of the Atrium. Sorry for the shuffle — Marcus""",
     dict(title=("has", ["planning"]), date=("date", "2026-12-03"), start_time=("time", "09:30"), end_time=("time", "12:00"),
          location=("has", ["4.2"]), organizer=("in", ["Marcus"]))),
    ("e05", "event", "ocr", """PARENT5 EVEN1NG
Oakfie1d Primary Schoo1
Thur5day 1O December 2O26
5.3Opm - 7.3Opm
Main ha11, enter via Park Rd gate
Book a s1ot at the schoo1 office""",
     dict(title=("has", [("parent", "parent5")]), date=("date", "2026-12-10"), start_time=("time", "17:30"),
          end_time=("time", "19:30"), location=("has", [("hall", "ha11", "oakfield", "oakfie1d")]))),
    ("e06", "event", "non-US format", """Einladung zur Weihnachtsfeier
Wann: Fr., 18.12.2026, 18:30 Uhr
Wo: Brauhaus am Markt, Marktplatz 3, Köln
Ende gegen 23 Uhr
Anmeldung bis 04.12. bei Frau Schneider""",
     dict(title=("has", [("weihnacht", "christmas")]), date=("date", "2026-12-18"), start_time=("time", "18:30"),
          end_time=("time", "23:00"), location=("has", ["brauhaus"]), organizer=("in", ["Schneider"]))),
    ("e07", "event", "US format", """Webinar: Intro to Home Composting
Date: 12/15/2026
Time: 7:00 PM – 8:15 PM ET
Where: online (link sent after sign-up)
Host: Green Valley Library""",
     dict(title=("has", ["compost"]), date=("date", "2026-12-15"), start_time=("time", "19:00"), end_time=("time", "20:15"),
          location=("has", ["online"]), organizer=("in", ["Green Valley Library"]))),
    ("e08", "event", "relative", """hey are you still ok for tmrw? thinking 8pm-ish at the climbing wall on Mill St, should be done by half 9. bring your own chalk this time lol
— Dev""",
     dict(title=("has", ["climb"]), date=("date", "2026-11-26"), start_time=("time", "20:00"), end_time=("time", "21:30"),
          location=("has", ["mill"]), organizer=("in", ["Dev"]))),
    ("e09", "event", "several times", """GIG ANNOUNCEMENT ★ The Night Herons ★ Sat 5 Dec ★ The Lexington, 96 Pentonville Rd ★ doors 7.30pm ★ curfew 11pm ★ tickets £14 adv / £17 on the door ★ 18+""",
     dict(title=("has", ["night herons"]), date=("date", "2026-12-05"), start_time=("time", "19:30"), end_time=("time", "23:00"),
          location=("has", ["lexington"]))),
    ("e10", "event", "relative", """Reminder from Dr Osei's surgery: your flu jab is booked for next Monday at 10:40am. Please arrive 5 minutes early. 14 Canal Walk. To rearrange call 020 7946 0155.""",
     dict(title=("has", ["flu"]), date=("date", "2026-11-30"), start_time=("time", "10:40"), end_time=E,
          location=("has", ["canal"]), organizer=("has", ["osei"]))),
    ("e11", "event", "no year", """Save the date — Yusuf's graduation ceremony, 14th July, 11 o'clock in the morning, Great Hall, University of Hull. Gowns must be collected by 9:45. Lunch after at ours.""",
     dict(title=("has", ["graduation"]), date=("date", "2027-07-14"), start_time=("time", "11:00"), end_time=E,
          location=("has", ["great hall"]))),

    # =========================================================== contacts
    ("c01", "contact", "easy", """Amara Nwosu
Senior Structural Engineer
Brightspan Consulting Ltd
T: +44 20 7946 0321
amara.nwosu@brightspan.example
www.brightspan.example
40 Tanner Street, London SE1 3PL""",
     dict(name=("eq", "Amara Nwosu"), job_title=("eq", "Senior Structural Engineer"), company=("in", ["Brightspan Consulting"]),
          phone=("digits", ["442079460321"]), email=("eq", "amara.nwosu@brightspan.example"),
          website=("in", ["brightspan.example"]), address=("has", ["40 tanner", "se1"]))),
    ("c02", "contact", "fax vs phone", """Kind regards,
Tomasz Zieliński | Procurement Lead
Helvar Marine AS
Fax +47 22 55 01 99 | Direct +47 22 55 01 42
tomasz.zielinski@helvarmarine.example
Strandgata 18, 5013 Bergen, Norway""",
     dict(name=("any", ["Tomasz Zieliński", "Tomasz Zielinski"]), job_title=("eq", "Procurement Lead"), company=("in", ["Helvar Marine"]),
          phone=("digits", ["4722550142"]), email=("eq", "tomasz.zielinski@helvarmarine.example"), website=E,
          address=("has", ["strandgata 18", "bergen"]))),
    ("c03", "contact", "ocr", """Dr. Mei-Ling Tan
Paediatric Dentist
SMILEHOUSE CLINIC
Te1: (03) 9012 4477
Emai1: mtan@smilehouse.example
Leve1 2, 118 Collins St, Melbourne VIC 3000""",
     dict(name=("in", ["Mei-Ling Tan"]), job_title=("eq", "Paediatric Dentist"), company=("in", ["Smilehouse"]),
          phone=("digits", ["0390124477"]), email=("eq", "mtan@smilehouse.example"), website=E,
          address=("has", ["118 collins", "melbourne"]))),
    ("c04", "contact", "chatty", """this is the plumber I told you about — Gareth Pugh, he runs Pugh & Sons Heating. best to ring him on 07700 900 562 after 4, he never reads email but it's gareth@pughheating.example. he did our boiler last year, was about £300""",
     dict(name=("eq", "Gareth Pugh"), company=("in", ["Pugh & Sons Heating"]), phone=("digits", ["07700900562"]),
          email=("eq", "gareth@pughheating.example"), website=E, address=E)),
    ("c05", "contact", "two people", """Hi, I'm Lucia from Ferrante Imports. For customs questions please contact my colleague directly:
Henrik Aalto, Customs Compliance Manager
henrik.aalto@ferrante-imports.example
+358 9 4270 1188
Best,
Lucia Ferrante (lucia@ferrante-imports.example)""",
     dict(name=("eq", "Henrik Aalto"), job_title=("eq", "Customs Compliance Manager"), company=("in", ["Ferrante Imports"]),
          phone=("digits", ["358942701188"]), email=("eq", "henrik.aalto@ferrante-imports.example"), address=E)),
    ("c06", "contact", "non-US format", """株式会社ミナト精機 / MINATO SEIKI CO., LTD.
営業部 課長 / Sales Section Manager
佐藤 健 / Ken Sato
〒220-0012 横浜市西区みなとみらい 3-1-1
TEL 045-555-0147  FAX 045-555-0148
k.sato@minatoseiki.example""",
     dict(name=("in", ["Ken Sato", "佐藤 健", "佐藤健"]), job_title=("in", ["Sales Section Manager", "課長"]),
          company=("in", ["Minato Seiki", "ミナト精機"]), phone=("digits", ["0455550147"]),
          email=("eq", "k.sato@minatoseiki.example"), website=E, address=("has", [("3-1-1",)]))),
    ("c07", "contact", "non-US format", """Camille Dufour
Responsable des achats
Maison Verlaine SARL
12, rue des Lilas — 69003 Lyon
Tél. : 04 72 55 01 23
camille.dufour@maisonverlaine.example
maisonverlaine.example""",
     dict(name=("eq", "Camille Dufour"), job_title=("eq", "Responsable des achats"), company=("in", ["Maison Verlaine"]),
          phone=("digits", ["0472550123"]), email=("eq", "camille.dufour@maisonverlaine.example"),
          website=("in", ["maisonverlaine.example"]), address=("has", ["lilas", "lyon"]))),
    ("c08", "contact", "mostly missing", """Call Rowan (the locksmith) 020 7946 0888 — 24hr""",
     dict(name=("eq", "Rowan"), company=E, phone=("digits", ["02079460888"]), email=E, website=E, address=E)),
    ("c09", "contact", "profile page", """Priyanka Raman · 2nd
VP of Product at Lumen Analytics | ex-Corbel | speaker
Bengaluru, Karnataka, India · Contact info
lumenanalytics.example/team/priyanka
500+ connections""",
     dict(name=("eq", "Priyanka Raman"), job_title=("has", ["vp", "product"]), company=("eq", "Lumen Analytics"), phone=E,
          email=E, website=("in", ["lumenanalytics.example"]), address=("has", ["bengaluru"]))),
    ("c10", "contact", "forwarded mail", """---------- Forwarded message ---------
From: Okonkwo, Chidi <c.okonkwo@tidewater-legal.example>
Subject: Re: lease
See attached, happy to talk it through.

Chidi Okonkwo
Partner, Commercial Property
Tidewater Legal LLP
DD: 0161 496 0731
3 Quay Street, Manchester M3 3HN
tidewater-legal.example
This email is confidential and may be privileged.""",
     dict(name=("any", ["Chidi Okonkwo", "Okonkwo, Chidi"]), job_title=("has", ["partner"]), company=("in", ["Tidewater Legal"]),
          phone=("digits", ["01614960731"]), email=("eq", "c.okonkwo@tidewater-legal.example"),
          website=("in", ["tidewater-legal.example"]), address=("has", ["3 quay", "manchester"]))),

    # =========================================================== receipts
    ("r01", "receipt", "easy", """THE COPPER KETTLE
3 Abbey Road, York
19/11/2026  08:57
1 Americano        3.10
1 Porridge         4.50
1 OJ               2.80
TOTAL            £10.40
Paid: VISA DEBIT ****4411
VAT included       1.73""",
     dict(merchant=("in", ["Copper Kettle"]), date=("date", "2026-11-19"), currency=("eq", "GBP"), total=("num", 10.40),
          tax=("num", 1.73), items=("prices", [3.10, 4.50, 2.80]), payment=("has", [("visa", "card", "debit")]))),
    ("r02", "receipt", "tip and tax", """Lucky Noodle House
221 Pine St, Seattle WA
11/21/2026 7:42 PM   Table 12
2 Pork Ramen      31.00
1 Gyoza            8.50
2 Iced Tea         7.00
Subtotal          46.50
Sales Tax 10.25%   4.77
Tip                9.00
TOTAL             60.27
AMEX xxxx-1009
Thank you!""",
     dict(merchant=("in", ["Lucky Noodle"]), date=("date", "2026-11-21"), currency=("eq", "USD"), total=("num", 60.27),
          tax=("num", 4.77), items=("prices", [31.00, 8.50, 7.00]), payment=("has", [("amex", "american express")]))),
    ("r03", "receipt", "cash and change", """MERCADO SAN MIGUEL - PUESTO 14
Madrid
22-11-2026 13:05
3 Croquetas       7,50
1 Tortilla        4,00
2 Caña            5,00
TOTAL            16,50 EUR
EFECTIVO         20,00
CAMBIO            3,50
IVA incluido 10%  1,50
Gracias""",
     dict(merchant=("in", ["Mercado San Miguel"]), date=("date", "2026-11-22"), currency=("eq", "EUR"), total=("num", 16.50),
          tax=("num", 1.50), items=("prices", [7.50, 4.00, 5.00]), payment=("has", [("efectivo", "cash")]))),
    ("r04", "receipt", "non-US format", """REWE City
Berliner Str. 44, 10713 Berlin
20.11.2026  18:22 Uhr
Bio Vollmilch 1L      1,29
Roggenbrot            2,49
Gouda jung 400g       3,19
Pfand Flasche         0,25
Rabatt Coupon        -0,50
SUMME EUR             6,72
Gegeben EC-Karte      6,72
MwSt 7%               0,44""",
     dict(merchant=("in", ["REWE"]), date=("date", "2026-11-20"), currency=("eq", "EUR"), total=("num", 6.72), tax=("num", 0.44),
          items=("prices", [1.29, 2.49, 3.19, 0.25]), payment=("has", [("ec", "karte", "card")]))),
    ("r05", "receipt", "ocr", """C0STA BRAVA TAPAS
15/11/2O26
2x PATATAS BRAVAS   9.OO
1x CALAMARES        8.5O
1x SANGRIA JUG     16.OO
SUBT0TAL           33.5O
SERVICE 12.5%       4.19
T0TAL              37.69
VAT (incl)          5.58
CARD - CHIP & PIN""",
     dict(merchant=("in", ["Costa Brava", "C0sta Brava"]), date=("date", "2026-11-15"), total=("num", 37.69), tax=("num", 5.58),
          items=("prices", [9.00, 8.50, 16.00]), payment=("has", ["card"]))),
    ("r06", "receipt", "shipping line", """Order #88213 confirmed — Fernhill Books
Placed 23 Nov 2026

The Overstory (paperback) x1 — $18.99
Pilot G2 pens 4pk x2 — $13.98
Items: $32.97
Shipping: $4.99
GST (5%): $1.65
Order total: CAD $39.61
Paid with PayPal""",
     dict(merchant=("in", ["Fernhill Books"]), date=("date", "2026-11-23"), currency=("eq", "CAD"), total=("num", 39.61),
          tax=("num", 1.65), items=("prices", [18.99, 13.98]), payment=("has", ["paypal"]))),
    ("r07", "receipt", "non-US format", """ファミリーマート 渋谷三丁目店
2026年11月18日(水) 21:14
おにぎり 鮭      ¥160
お茶 500ml       ¥138
からあげ         ¥220
小計             ¥518
(内消費税8%      ¥38)
合計             ¥518
Suica 支払""",
     dict(merchant=("in", ["ファミリーマート", "FamilyMart", "Family Mart"]), date=("date", "2026-11-18"), currency=("eq", "JPY"),
          total=("num", 518), tax=("num", 38), items=("prices", [160, 138, 220]), payment=("has", ["suica"]))),
    ("r08", "receipt", "right line", """SHELL  A40 WESTWAY
24/11/26 07:31   PUMP 06
UNLEADED 95
38.42 L @ 1.459/L
FUEL TOTAL        56.05
CAR WASH           6.00
TOTAL            £62.05
VAT @20%          10.34
MASTERCARD CONTACTLESS
AUTH 004417""",
     dict(merchant=("in", ["Shell"]), date=("date", "2026-11-24"), currency=("eq", "GBP"), total=("num", 62.05), tax=("num", 10.34),
          items=("prices", [56.05, 6.00]), payment=("has", [("mastercard", "card", "contactless")]))),
    ("r09", "receipt", "right line", """BLOOM & WILD GARDEN CENTRE
17.11.2026
Terracotta pot 30cm    14.99
Compost 50L             7.50
Bulbs mixed x3          9.00
Subtotal               31.49
Loyalty discount 10%   -3.15
Balance due            28.34
Paid by gift card      10.00
Paid by card           18.34
VAT inc.                4.72""",
     dict(merchant=("in", ["Bloom & Wild"]), date=("date", "2026-11-17"), total=("num", 28.34), tax=("num", 4.72),
          items=("prices", [14.99, 7.50, 9.00]), payment=("has", ["gift", "card"]))),
    ("r10", "receipt", "invoice", """INVOICE 0457 — J. Marsh Window Cleaning
Date: 14th November 2026
To: 9 Orchard Way
Front + back windows ........ £35
Conservatory roof ........... £20
Gutter clear ................ £15
Total due £70 — no VAT
Bank transfer pls: sort 04-00-04 acc 12345678 (ref ORCHARD9)""",
     dict(merchant=("has", ["marsh"]), date=("date", "2026-11-14"), currency=("eq", "GBP"), total=("num", 70), tax=("num", 0),
          items=("prices", [35, 20, 15]), payment=("has", [("bank", "transfer")]))),

    # =========================================================== shipments
    ("s01", "shipment", "easy", """Your Royal Mail parcel from Thread & Needle is on its way.
Tracking number: QF482915037GB
Expected delivery: Friday 27 November
Contents: 2 x merino wool yarn""",
     dict(carrier=("in", ["Royal Mail"]), tracking_number=("eq", "QF482915037GB"), status=("any", ["in_transit", "shipped"]),
          eta=("date", "2026-11-27"), sender=("in", ["Thread & Needle"]))),
    ("s02", "shipment", "relative", """DPD: Your parcel 15502 889 317 204 from Okabe Cameras will be delivered TODAY between 15:12 and 16:12 by your driver Marek. Not in? Change delivery at dpd.example/track""",
     dict(carrier=("eq", "DPD"), tracking_number=("eq", "15502889317204"), status=("eq", "out_for_delivery"),
          eta=("date", "2026-11-25"), sender=("in", ["Okabe Cameras"]))),
    ("s03", "shipment", "two numbers", """Hi Sam, good news! Order #A-99120 has been dispatched from our warehouse via Evri.
Evri tracking: H01QPA0036518842
Estimated arrival: 28/11/2026
Items: Standing desk frame (black)
— The Deskworks team""",
     dict(carrier=("eq", "Evri"), tracking_number=("eq", "H01QPA0036518842"), status=("any", ["shipped", "in_transit"]),
          eta=("date", "2026-11-28"), sender=("in", ["Deskworks"]))),
    ("s04", "shipment", "exception", """UPS Update: Delivery attempt failed — no one was available to sign. Package 1Z 84W 21E 03 9912 4405 from Calder Audio (1 x turntable). We will try again on the next business day.""",
     dict(carrier=("eq", "UPS"), tracking_number=("eq", "1Z84W21E0399124405"), status=("eq", "exception"),
          sender=("in", ["Calder Audio"]))),
    ("s05", "shipment", "delivered", """Amazon: Your package with Brita filter cartridges (6 pack) was delivered. It was handed to a resident at 11:42. Tracking ID TBA305518827441. Sold by HydroHome.""",
     dict(carrier=("in", ["Amazon"]), tracking_number=("eq", "TBA305518827441"), status=("eq", "delivered"),
          sender=("in", ["HydroHome"]))),
    ("s06", "shipment", "no tracking yet", """Thanks for your order, Leila! Order no. 5520-7718.
We're getting it ready — you'll get another email with a tracking link once it ships.
1 × ceramic pour-over set
Kiln & Clay Studio""",
     dict(carrier=E, tracking_number=E, status=("eq", "ordered"), eta=E, sender=("in", ["Kiln & Clay"]))),
    ("s07", "shipment", "exception", """FedEx Shipment 7749 2210 3385: Clearance delay — import duties of £23.40 are due before we can deliver your parcel from Atelier Nord (Oslo). Pay at fedex.example/duty. A new delivery date will follow payment.""",
     dict(carrier=("eq", "FedEx"), tracking_number=("eq", "774922103385"), status=("eq", "exception"), eta=E,
          sender=("in", ["Atelier Nord"]))),
    ("s08", "shipment", "non-US format", """DHL Paket: Ihre Sendung 00340434161094042557 von Buchhandlung Lesezeichen ist unterwegs und wird voraussichtlich am Do., 26.11.2026 zugestellt. Inhalt: 3 Bücher.""",
     dict(carrier=("in", ["DHL"]), tracking_number=("eq", "00340434161094042557"), status=("any", ["in_transit", "shipped"]),
          eta=("date", "2026-11-26"), sender=("in", ["Lesezeichen"]))),
    ("s09", "shipment", "relative", """Yodel here 👋 Your parcel JD0002255500917733 from PetPantry (dog food 12kg) is at our local depot and will be with you tomorrow before 6pm.""",
     dict(carrier=("eq", "Yodel"), tracking_number=("eq", "JD0002255500917733"), status=("eq", "in_transit"),
          eta=("date", "2026-11-26"), sender=("in", ["PetPantry"]))),
    ("s10", "shipment", "history", """TRACKING HISTORY — Parcelforce PB718204455GB
25 Nov 06:10  Out for delivery — Reading depot
24 Nov 22:41  Arrived at delivery depot
24 Nov 09:15  In transit — National hub
23 Nov 17:02  Collected from sender: Marlow Cycles
Due: today by 1pm""",
     dict(carrier=("eq", "Parcelforce"), tracking_number=("eq", "PB718204455GB"), status=("eq", "out_for_delivery"),
          eta=("date", "2026-11-25"), sender=("in", ["Marlow Cycles"]))),

    # =========================================================== recipes
    ("p01", "recipe", "easy", """Quick tomato soup (serves 4, 30 minutes)
- 1 tbsp olive oil
- 1 onion, chopped
- 2 garlic cloves
- 2 x 400g tins chopped tomatoes
- 500ml vegetable stock
- pinch of sugar
Fry the onion in the oil for 5 min. Add garlic, then tomatoes, stock and sugar. Simmer 20 min. Blend until smooth.""",
     dict(title=("has", ["tomato soup"]), servings=("num", 4), total_minutes=("num", 30), n_ingredients=("count", 6),
          ingredients=("items", ["oil", "onion", "garlic", "tomato", "stock", "sugar"]), amounts=("amounts", {"stock": "500", "oil": "1"}))),
    ("p02", "recipe", "add times", """Nan's shortbread. Makes 16 pieces. Prep 15 min, bake 40 min.
250g butter, softened
110g caster sugar
360g plain flour
pinch salt
Cream the butter and sugar. Mix in flour and salt to a dough. Press into a tin, prick with a fork, bake at 150C until pale gold. Cut while warm.""",
     dict(title=("has", ["shortbread"]), servings=("num", 16), total_minutes=("num", 55), n_ingredients=("count", 4),
          ingredients=("items", ["butter", "sugar", "flour", "salt"]), amounts=("amounts", {"butter": "250", "flour": "360"}))),
    ("p03", "recipe", "add times", """SLOW LAMB SHOULDER — feeds 6 — 4 hrs in the oven plus 20 mins resting
1 lamb shoulder (about 2kg)
6 garlic cloves
3 sprigs rosemary
2 lemons
200ml white wine
sea salt
Stud the lamb with garlic and rosemary, salt well. Roast covered at 160C with the wine and lemon halves for 4 hours. Rest 20 minutes, then pull apart.""",
     dict(title=("has", ["lamb"]), servings=("num", 6), total_minutes=("num", 260), n_ingredients=("count", 6),
          ingredients=("items", ["lamb", "garlic", "rosemary", "lemon", "wine", "salt"]), amounts=("amounts", {"wine": "200"}))),
    ("p04", "recipe", "chatty", """ok so the pancakes: whisk 2 eggs with 300ml milk, then beat in 150g plain flour and a pinch of salt till smooth. rest it 10 mins if you can be bothered. fry in a bit of butter, about a min each side. whole thing takes 25 mins tops""",
     dict(title=("has", ["pancake"]), total_minutes=("num", 25), n_ingredients=("count", 5),
          ingredients=("items", ["egg", "milk", "flour", "salt", "butter"]), amounts=("amounts", {"milk": "300", "flour": "150"}))),
    ("p05", "recipe", "non-metric", """Buttermilk Biscuits | Yield: 10 | Total time: 35 minutes
2 1/2 cups all-purpose flour
1 tbsp baking powder
1/2 tsp baking soda
1 tsp salt
1/2 cup cold butter, cubed
1 cup buttermilk
Preheat oven to 450°F. Whisk dry ingredients. Cut in butter. Stir in buttermilk. Pat out, cut 10 rounds, bake 12-14 minutes.""",
     dict(title=("has", ["biscuit"]), servings=("num", 10), total_minutes=("num", 35), n_ingredients=("count", 6),
          ingredients=("items", ["flour", "baking powder", "baking soda", "salt", "butter", "buttermilk"]),
          amounts=("amounts", {"flour": "2 1/2", "baking soda": "1/2"}))),
    ("p06", "recipe", "ocr", """CH1CKEN TRAYBAKE   serves 4    45 m1ns
8 chicken th1ghs
5OOg new potatoes, ha1ved
2 red on1ons, in wedges
1 1emon
2 tbsp o1ive oi1
1 tsp smoked paprika
Heat oven to 2OO C. Toss everything in a big tray with sa1t. Roast 4O min, turning once.""",
     dict(title=("has", [("chicken", "ch1cken")]), servings=("num", 4), total_minutes=("num", 45),
          ingredients=("items", ["chicken", "potato", ("onion", "on1on"), ("lemon", "1emon"), ("oil", "oi1"), "paprika"]),
          amounts=("amounts", {"chicken": "8", "paprika": "1"}))),
    ("p07", "recipe", "non-US format", """Kartoffelsuppe für 4 Personen, Zubereitungszeit 50 Minuten
800 g Kartoffeln
2 Möhren
1 Stange Lauch
1 Zwiebel
1 l Gemüsebrühe
200 g Wiener Würstchen
Gemüse schälen und würfeln, in der Brühe 25 Minuten kochen. Grob stampfen, Würstchen in Scheiben dazugeben, abschmecken.""",
     dict(title=("has", [("kartoffelsuppe", "potato soup")]), servings=("num", 4), total_minutes=("num", 50), n_ingredients=("count", 6),
          ingredients=("items", [("kartoffel", "potato"), ("möhre", "carrot"), ("lauch", "leek"), ("zwiebel", "onion"),
                                 ("brühe", "stock", "broth"), ("würstchen", "sausage")]),
          amounts=("amounts", {"kartoffel": "800", "würstchen": "200"}))),
    ("p08", "recipe", "add times", """Chicken satay skewers. Serves 2 as a main. Active time 20 min + 1 hour marinating + 12 min grilling.
400g chicken breast, in strips
3 tbsp peanut butter
2 tbsp soy sauce
1 tbsp honey
1 lime, juiced
1 tsp curry powder
Mix everything but the chicken into a marinade. Coat the chicken, leave 1 hour. Thread onto skewers, grill 12 minutes, turning.""",
     dict(title=("has", ["satay"]), servings=("num", 2), total_minutes=("num", 92), n_ingredients=("count", 6),
          ingredients=("items", ["chicken", "peanut butter", "soy", "honey", "lime", "curry"]),
          amounts=("amounts", {"chicken": "400", "peanut": "3"}))),
    ("p09", "recipe", "inline list", """Overnight oats (single portion — multiply as needed): 50g rolled oats, 120ml milk, 2 tbsp yoghurt, 1 tsp chia seeds, handful of berries, drizzle of honey. Stir together in a jar the night before and leave in the fridge.""",
     dict(title=("has", ["overnight oats"]), servings=("num", 1), n_ingredients=("count", 6),
          ingredients=("items", ["oats", "milk", ("yoghurt", "yogurt"), "chia", "berries", "honey"]),
          amounts=("amounts", {"oats": "50", "milk": "120"}))),
    ("p10", "recipe", "long list", """Veggie chilli — serves 6 — ready in 1 hour 10 minutes
2 tbsp oil
2 onions, diced
3 garlic cloves
2 peppers, chopped
2 tsp ground cumin
1 tbsp smoked paprika
1 tsp chilli flakes
2 x 400g tins kidney beans
1 x 400g tin black beans
2 x 400g tins chopped tomatoes
30g dark chocolate
Soften onions, garlic and peppers in the oil. Add spices for a minute. Add beans and tomatoes, simmer 45 minutes. Stir in the chocolate.""",
     dict(title=("has", ["chilli"]), servings=("num", 6), total_minutes=("num", 70), n_ingredients=("count", 11),
          ingredients=("items", ["oil", "onion", "garlic", "pepper", "cumin", "paprika", "chilli flakes", "kidney", "black bean",
                                 "tomato", "chocolate"]),
          amounts=("amounts", {"chocolate": "30", "cumin": "2"}))),
]


def _msgs(text, task):
    return [dict(role="system", content=SYSTEM),
            dict(role="user", content=f'Text:\n"""\n{text[:MAX_INPUT_CHARS]}\n"""\n\n{task}')]


def build():
    out = []
    for id_, typ, cat, text, gold in ITEMS:
        out.append(dict(id=id_, family="extract", category=cat, type=typ, input=text,
                        calls=[dict(messages=_msgs(text, CLASSIFY_TASK), max_tokens=4, grammar=CLASSIFY_GRAMMAR),
                               dict(messages=_msgs(text, TASK[typ]), max_tokens=MAXTOK[typ], json_schema=SCHEMA[typ])],
                        gold={k: list(v) for k, v in gold.items()}))
    return out
