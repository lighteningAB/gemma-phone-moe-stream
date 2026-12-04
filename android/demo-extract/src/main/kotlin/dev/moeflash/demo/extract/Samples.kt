package dev.moeflash.demo.extract

// Built-in messy inputs. All names, numbers and addresses are invented; phone numbers use the UK
// drama ranges and web addresses use the reserved .example domain. [fakeJson] is what the fake
// engine "writes" for the sample; it is what the 26B model is expected to produce, including the
// two places where the app should raise a doubt (the invite's weekday, the dentist's 08/12).

data class Sample(
    val label: String, val type: DocType, val text: String, val fakeJson: String,
    /**
     * A recorded real answer from the small model (E4B) for the same text, used by "Same text on the
     * small model" in fake mode. Only set where one was recorded; never made up.
     */
    val smallJson: String? = null,
)

/** Where the recorded pairs come from (shown in fake mode next to them). */
const val RECORDED_SOURCE = "Recorded example: real 26B and E4B answers from the demo-gap run (results/demo-gap/examples.md, run with today = 25 Nov 2026)"

// The dentist and parcel samples carry dates made at start-up (next Tuesday that is at least two
// days away; today), so they never lie in the past. The recorded pairs keep their own fixed text.
private val TODAY: java.time.LocalDate = java.time.LocalDate.now()
private val DENTIST_DAY: java.time.LocalDate =
    generateSequence(TODAY.plusDays(2)) { it.plusDays(1) }.first { it.dayOfWeek == java.time.DayOfWeek.TUESDAY }
private fun fmt(d: java.time.LocalDate, pattern: String): String =
    d.format(java.time.format.DateTimeFormatter.ofPattern(pattern, java.util.Locale.UK))

val SAMPLES = listOf(
    Sample(
        "Party invite", DocType.EVENT,
        """
        Hi all!!
        So it's finally happening – Maya's 30th 🥂
        Thursday 15th January, from 7pm till late-ish (10.30?)
        @ The Glasshouse, 2 Quay St, top floor – ask for the Rivera table
        Dress code: something sparkly
        Bring nothing but yourselves (ok maybe a card)
        RSVP to Tom by Sun 10 Jan pls x
        """.trimIndent(),
        """{"title": "Maya's 30th birthday", "date": "2027-01-15", "start_time": "19:00", "end_time": "22:30", "location": "The Glasshouse, 2 Quay St, top floor", "organizer": "Tom", "notes": "Dress code: something sparkly. Ask for the Rivera table."}""",
    ),
    Sample(
        "Café receipt", DocType.RECEIPT,
        """
        CORNER BAKERY & CO
        14 Mill Lane, Bristol BS1
        VAT No 284 1123 09
        --------------------------------
        28/11/26        10:42    TILL 2
        2 x FLAT WHITE            7.20
        SOURDOUGH LOAF            4.60
        ALMOND CROISS             3.40
        CINN BUN                  3.20
        --------------------------------
        SUBTOTAL                 18.40
        VAT incl 20%              1.53
        TOTAL GBP                18.40
        CARD ****  CONTACTLESS
        Thank you! See you soon :)
        """.trimIndent(),
        """{"merchant": "Corner Bakery & Co", "date": "2026-11-28", "currency": "GBP", "items": [{"name": "Flat white", "qty": 2, "price": 7.20}, {"name": "Sourdough loaf", "qty": 1, "price": 4.60}, {"name": "Almond croissant", "qty": 1, "price": 3.40}, {"name": "Cinnamon bun", "qty": 1, "price": 3.20}], "tax": 1.53, "total": 18.40, "payment": "Card, contactless"}""",
    ),
    Sample(
        "Business card", DocType.CONTACT,
        """
        HARBOURLINE
           L O G I S T I C S

        Jide Okafor
        Head of Operations

        M  +44 7700 900 418
        E  j.okafor@harbourline.example
        W  harbourline.example

        Unit 7, Avonside Trade Park
        Bristol  BS2 0JX
        """.trimIndent(),
        """{"name": "Jide Okafor", "job_title": "Head of Operations", "company": "Harbourline Logistics", "phone": "+44 7700 900 418", "email": "j.okafor@harbourline.example", "website": "harbourline.example", "address": "Unit 7, Avonside Trade Park, Bristol BS2 0JX"}""",
    ),
    Sample(
        "Dentist text", DocType.EVENT,
        "BRIGHTSMILE DENTAL: Reminder of your appt with Dr Okonjo on Tue ${fmt(DENTIST_DAY, "dd/MM")} at 3:40pm. Pls arrive 10 min " +
            "early. Reply Y to confirm or call 0117 496 0321 to rebook. Txt STOP to opt out",
        """{"title": "Dentist with Dr Okonjo", "date": "$DENTIST_DAY", "start_time": "15:40", "end_time": "", "location": "Brightsmile Dental", "organizer": "Brightsmile Dental", "notes": "Arrive 10 min early; to rebook call 0117 496 0321."}""",
    ),
    Sample(
        "Parcel email", DocType.SHIPMENT,
        """
        Your parcel is on its way!

        Hi there, good news — order #48-2209-117 from Fernleaf Home is out for delivery today.
        Courier: DPD
        Tracking: 1550 8823 4410 76
        Expected: ${fmt(TODAY, "EEE d MMM")}, 13:14–14:14
        Contents: 1 x Linen duvet cover (double), 2 x pillowcases
        Not home? Choose a neighbour or safe place in the app.
        """.trimIndent(),
        """{"carrier": "DPD", "tracking_number": "1550 8823 4410 76", "status": "out_for_delivery", "eta": "$TODAY", "contents": "Linen duvet cover (double), 2 pillowcases", "sender": "Fernleaf Home"}""",
    ),
    Sample(
        "Nan's soup", DocType.RECIPE,
        """
        Nan's lentil soup (makes loads, 4 big bowls)
        - 1 onion, 2 carrots, 2 sticks celery all chopped small
        - glug of olive oil
        - 250g red lentils, rinsed!!
        - 1.2 L veg stock
        - tin of chopped toms
        - 1 tsp cumin, pinch chilli
        Soften veg in oil ~10 min. Add cumin+chilli 1 min. Lentils, stock, toms in, simmer 25 min till lentils collapse. Blitz half, salt + lemon.
        Takes about 45 min all in
        """.trimIndent(),
        """{"title": "Nan's lentil soup", "servings": 4, "total_minutes": 45, "ingredients": [{"amount": "1", "item": "onion, chopped small"}, {"amount": "2", "item": "carrots, chopped small"}, {"amount": "2 sticks", "item": "celery, chopped small"}, {"amount": "a glug", "item": "olive oil"}, {"amount": "250 g", "item": "red lentils, rinsed"}, {"amount": "1.2 L", "item": "vegetable stock"}, {"amount": "1 tin", "item": "chopped tomatoes"}, {"amount": "1 tsp", "item": "cumin"}, {"amount": "a pinch", "item": "chilli"}], "steps": ["Soften the onion, carrots and celery in oil for about 10 minutes.", "Add the cumin and chilli and cook for 1 minute.", "Add lentils, stock and tomatoes; simmer 25 minutes until the lentils collapse.", "Blend half the soup, then season with salt and lemon."]}""",
    ),
    // The two texts below are from the demo-gap set (tools/demo-gap/items_extract.py, e02 and s06).
    // fakeJson is the 26B's recorded answer and smallJson the E4B's, both verbatim.
    Sample(
        "Book club", DocType.EVENT,
        "Book club!! We're doing 'Piranesi' this time. Sunday 10th Jan, 4pm at Imogen's (Flat 3, 22 Harcourt Rd). Bring snacks. - Imogen",
        """{"title": "Book club: Piranesi", "date": "2027-01-10", "start_time": "16:00", "end_time": "", "location": "Imogen's (Flat 3, 22 Harcourt Rd)", "organizer": "Imogen", "notes": "Bring snacks."}""",
        smallJson = """{"title": "Book club: Piranesi", "date": "2026-01-10", "start_time": "16:00", "end_time": "", "location": "Imogen's (Flat 3, 22 Harcourt Rd)", "organizer": "Imogen", "notes": "Bring snacks."}""",
    ),
    Sample(
        "Order email", DocType.SHIPMENT,
        "Thanks for your order, Leila! Order no. 5520-7718. We're getting it ready — you'll get another email with a tracking link once it ships. 1 × ceramic pour-over set Kiln & Clay Studio",
        """{"carrier": "", "tracking_number": "", "status": "ordered", "eta": "", "contents": "1 × ceramic pour-over set", "sender": "Kiln & Clay Studio"}""",
        smallJson = """{"carrier": "", "tracking_number": "5520-7718", "status": "ordered", "eta": "", "contents": "1 × ceramic pour-over set", "sender": "Kiln & Clay Studio"}""",
    ),
)

/** Canned extraction for fake mode when the text is not a sample: the first sample of that type. */
fun fakeJsonFor(type: DocType): String = SAMPLES.first { it.type == type }.fakeJson
