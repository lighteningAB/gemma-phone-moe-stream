"""demo-share items: summarise, rewrite (shorter / formal) and reply to short texts.

System prompt, instruction lines, prompt layout and maxTokens (summarise 120, rewrite 220, reply 140) are copied from
android/demo-share/.../Prompts.kt. The app samples at temperature 0.3-0.6; this run is greedy for both models.
All names, numbers and places are invented.

Gold:
  summarise  facts: three things a 2-3 sentence summary has to keep (each a list of accepted spellings)
  rewrite    facts: every fact the rewrite must still contain (a date "7 Dec" also matches "December 7th"); "shorter" must also be under 75 % of the source length
  reply      no gold facts: the scorer counts numbers that are not in the message (invented specifics) and
             the [placeholders] the prompt asks for where a detail is unknown
"""

SYSTEM = ("You are a writing assistant inside a phone's share menu. Reply with only the requested text: "
          "no preamble, no notes, no quotation marks around it, no markdown.")
TONE = {"shorter": "about half as long, keeping every fact that matters", "formal": "formal and polite, suitable for work"}
MAXTOK = {"summarise": 120, "rewrite": 220, "reply": 140}


def instruction(action, tone=None):
    if action == "summarise":
        return "Summarise the text below in 2 or 3 short sentences. Keep names, numbers, dates and deadlines."
    if action == "rewrite":
        return f"Rewrite the text below to be {TONE[tone]}. Keep its meaning, its language and every fact."
    return ("Write a short reply to the message below, as the person who received it. 2 to 4 sentences, "
            "concrete and friendly. Where you would need a detail you do not know, write a placeholder in square brackets, like [time].")


SUMMARISE = [
    ("Dear residents, the contractor (Hartwell Heating) will replace the communal boiler on Tuesday 8 December. Heating and hot water will be off from 08:00 to about 17:00. Please make sure someone can let the engineers into your flat between 10:00 and 12:00 to bleed the radiators. If nobody can be home, leave a key with the concierge by Monday evening. We know this is inconvenient in winter; portable heaters are available from the office, two per flat. Questions: call 020 7946 0102. — Building management",
     [["8 December", "December 8", "8 Dec"], ["10:00", "10 am", "10am", "10 and 12", "10 to 12", "10-12", "10–12"], ["concierge"]]),
    ("Hi team, a reminder that the Q1 budget submissions are due on Friday 11 December at noon. Please use the new template (v3) that Farid circulated last week; submissions on the old template will be sent back. Travel requests over £2,000 need a one-paragraph justification. I will be out on Thursday, so send questions to Farid that day. Last year we had 14 late submissions, let's not repeat that. Thanks, Ingrid",
     [["11 December", "December 11", "11 Dec"], ["£2,000", "2,000", "2000"], ["Farid"]]),
    ("Your order #40718 from Larkspur Outdoors has been delayed. The tent (Ridgeline 3) is out of stock at our Leeds warehouse and will now ship on 2 December instead of 26 November. The sleeping bags and stove will ship today as planned. If the new date does not work for you, reply by 28 November to cancel the tent for a full refund of £189. We are sorry for the delay and have added a 10% discount code to your account: TRAIL10.",
     [["2 December", "December 2", "2 Dec"], ["28 November", "November 28", "28 Nov"], ["189"]]),
    ("Parents and carers: Year 6 swimming lessons start on Monday 30 November and run for six weeks at Abbey Pool. Children need a costume, towel and swimming cap in a named bag; goggles are optional. The coach leaves school at 9:15 sharp, so please be on time. The cost is £18 for the block, payable through the school app by Friday. If your child cannot swim for medical reasons, send a note to Mr Hale. Lessons are part of the curriculum and are not optional.",
     [["30 November", "November 30", "30 Nov"], ["£18", "18"], ["9:15", "9.15"]]),
    ("Minutes, allotment committee, 18 November. Present: 9 members. The water will be turned off for winter on 1 December and back on around 15 March. Plot rents rise from £42 to £46 a year from January; half plots stay at £25. The skip arrives on Saturday 5 December for one week: no household waste. Olwen will stand down as treasurer in April and we need a volunteer. Next meeting: 20 January, 7pm, in the pavilion.",
     [["1 December", "December 1", "1 Dec"], ["£46", "46"], ["20 January", "January 20", "20 Jan"]]),
    ("Thanks for applying for the Operations Analyst role at Corbel. We would like to invite you to a first interview by video on Thursday 3 December at 14:30 with Maria Santos and Joel Baker. It will last 45 minutes and include a short case exercise; no preparation is needed. Please confirm by replying to this email by Monday, and tell us if you need any adjustments. If the time does not suit, we also have slots on Friday morning.",
     [["3 December", "December 3", "3 Dec"], ["14:30", "2:30"], ["Monday"]]),
    ("Service notice: from Sunday 13 December the 47 bus will no longer stop at Market Square because of the tram works. Use the temporary stop on Dean Street, about 200 metres north. The first bus will leave at 05:40 instead of 05:25, and the last bus at 23:50 is unchanged. Night route N47 is not affected. The diversion is expected to last until the end of March. Printed timetables are available at the travel shop.",
     [["13 December", "December 13", "13 Dec"], ["Dean Street"], ["05:40", "5:40"]]),
    ("Hello Noor, your MOT is booked at Kestrel Garage for Wednesday 9 December at 8:30. Please drop the car by 8:15 and leave the locking wheel nut key on the passenger seat. The test costs £45; if it needs work we will call you before doing anything over £100. We close at 17:30, and cars not collected by then stay in the yard overnight at your own risk. Your current MOT runs out on 14 December.",
     [["9 December", "December 9", "9 Dec"], ["8:15", "8.15", "08:15"], ["£45", "45"]]),
    ("Dear Mr Abara, following your call on 20 November we have reviewed your water bill. The reading of 412 units was a mistake; the correct reading is 142. Your bill has been reduced from £318.60 to £109.85, and the difference will be credited to your account within 10 working days. You do not need to do anything. As an apology we have added £25 to your account. Your reference is WB-77102. Yours sincerely, Customer Care",
     [["109.85"], ["142"], ["10 working days", "10 days", "ten working days"]]),
    ("Reminder for all volunteers: the food bank Christmas collection is on Saturday 19 December at the Co-op on Station Road, 9:00 to 16:00, in two-hour shifts. We still need 6 people for the 13:00 to 15:00 shift. We are asking for tinned fish, rice, UHT milk and nappies (sizes 4 and 5); please no fresh food. Sign up on the sheet in the hall or text Bridget on 07700 900 331 by Wednesday.",
     [["19 December", "December 19", "19 Dec"], ["Bridget"], ["Wednesday"]]),
    ("Update on the kitchen: the worktops arrive on 7 December, a week later than planned, because the supplier cut one piece 30 mm short. That pushes the tiling to 10 and 11 December and the final electrics to the 14th. The good news is the extra cost is covered by the supplier, so the total stays at £11,400. We need you to choose the grout colour by 4 December; samples are on the windowsill. — Pavel",
     [["7 December", "December 7", "7 Dec"], ["4 December", "December 4", "4 Dec"], ["11,400", "11400"]]),
    ("Hi all, the year-end stocktake is on Thursday 31 December. The shop closes at 14:00 that day and we count from 14:30 until done, usually about four hours. Everyone on the rota is paid time and a half. Bring a charged phone for the scanner app; Dev will hand out logins on the day. If you cannot make it, swap with someone and tell Meera by 18 December. Pizza is on the company.",
     [["31 December", "December 31", "31 Dec"], ["Meera"], ["18 December", "December 18", "18 Dec"]]),
    ("Dear customer, your fixed energy tariff ends on 31 December. If you do nothing you will move to our standard variable tariff, and we estimate your bills will rise by about £14 a month. You can fix again for 12 months at 24.1p per unit with a £60 exit fee, or for 24 months at 25.3p with no exit fee. To choose, log in or call 0800 496 0144 before 20 December. Your account number is 5512-889.",
     [["31 December", "December 31", "31 Dec"], ["£14", "14"], ["20 December", "December 20", "20 Dec"]]),
    ("Race pack info: the Riverside 10K starts at 9:30 on Sunday 6 December from Victoria Park. Collect your number from the tent by the bandstand between 7:45 and 9:00; bring photo ID. Bag drop closes at 9:10. The course is two laps and there are water stations at 3 km and 7 km. Roads reopen at 11:30, so there is a cut-off of 1 hour 45 minutes. Headphones are not allowed.",
     [["6 December", "December 6", "6 Dec"], ["9:30", "9.30"], ["photo ID", "ID"]]),
    ("Hi Lena, quick summary of the call with the venue. They can hold the Garden Room for 16 January for us until Friday, after which it goes to another couple. Capacity is 80 seated or 120 standing. Hire is £1,750 including tables and chairs, with a 25% deposit to confirm. Music must stop at 23:00 and we have to be out by midnight. Catering is separate; they recommend three firms and I will send the list tonight. — Kofi",
     [["16 January", "January 16", "16 Jan"], ["Friday"], ["1,750", "1750"]]),
    ("Library notice: the Central Library closes for refurbishment from Monday 14 December and reopens on 1 February. During the closure, reservations can be collected from the Eastgate branch, and loans due in that period are extended automatically to 8 February. The study rooms and the local history archive will not be available. Return boxes outside the building stay open. Ebook and audiobook loans are not affected.",
     [["14 December", "December 14", "14 Dec"], ["1 February", "February 1", "1 Feb"], ["Eastgate"]]),
]

REWRITE = [
    ("shorter", "Hello everyone, I just wanted to let you all know that the monthly team meeting, which is normally held on the first Tuesday, is going to be moved this month and will now take place on Thursday 3 December at 10:00 in Room 5 on the second floor. The reason for the change is that Room 2 is being repainted. Please could you all bring your updated project plans with you, and if you are not able to attend, could you let Sunita know by Tuesday at the latest. Thank you all very much.",
     [["3 December", "December 3", "3 Dec"], ["10:00", "10 am", "10am"], ["Room 5"], ["Sunita"], ["Tuesday"]]),
    ("shorter", "I am writing to let you know that unfortunately the delivery of your sofa, order number 61120, which we had originally scheduled for Friday 27 November, has had to be rescheduled, and it will now be delivered on Wednesday 2 December between 12:00 and 16:00. The driver will telephone you approximately 30 minutes before arrival. If this new date is not convenient for you, please call us on 0161 496 0200 so that we can arrange an alternative.",
     [["61120"], ["2 December", "December 2", "2 Dec"], ["12:00", "12 and", "12–", "12-", "12 to", "noon"], ["30 min"], ["0161 496 0200"]]),
    ("shorter", "Just a quick note to say that the car park behind the surgery is going to be closed for resurfacing work for three days next week, from Monday 30 November through to Wednesday 2 December inclusive. During this time patients are asked to use the public car park on Wells Road, which is about a five minute walk away and costs £1.20 an hour. Blue badge holders can still park in the two bays at the front entrance as normal.",
     [["30 November", "November 30", "30 Nov"], ["2 December", "December 2", "2 Dec"], ["Wells Road"], ["1.20"], ["two bays", "2 bays", "front"]]),
    ("shorter", "Hi, I hope you are well. I wanted to follow up on the quote that I sent across to you on 12 November for the garden fencing work. As a reminder, the price that we quoted was £2,340 for 18 metres of closeboard fencing including removal of the old panels. The quote is valid until 10 December, and if you would like to go ahead we would need a deposit of £500 in order to book you in. Our next available start date is 11 January.",
     [["2,340", "2340"], ["18 m", "18m"], ["10 December", "December 10", "10 Dec"], ["£500", "500"], ["11 January", "January 11", "11 Jan"]]),
    ("shorter", "Dear all, this is a reminder that the fire alarm system in the building is going to be tested this coming Friday, 4 December, at 11:00 in the morning. The alarm will sound for approximately two minutes and you do not need to leave the building on this occasion. However, if the alarm continues to sound for longer than five minutes, please treat it as a real alarm and leave by the nearest exit, and gather at assembly point B in the car park.",
     [["4 December", "December 4", "4 Dec"], ["11:00", "11 am", "11am"], ["two minutes", "2 minutes", "two-minute", "2-minute"], ["five minutes", "5 minutes"], ["point B"]]),
    ("shorter", "Thank you so much for getting in touch with us about the cooking class. I am pleased to be able to confirm that we do have two places left on the pasta-making class which takes place on Saturday 12 December from 10:30 until 13:30. The price is £65 per person and this includes all of the ingredients as well as lunch. To secure your places we would ask you to pay through the link below by Sunday 6 December.",
     [["two places", "2 places", "two spots", "2 spots", "two spaces", "2 spaces", "two seats"], ["12 December", "December 12", "12 Dec"], ["10:30"], ["£65", "65"], ["6 December", "December 6", "6 Dec"]]),
    ("formal", "hey Maria, so sorry but i can't make the 2pm meeting tomorrow, my kid's school just rang and i have to pick her up at 1:30. can we do thursday at 10 instead? i'll send the sales figures over tonight so you've got them anyway. cheers, Joel",
     [["2pm", "2 pm", "14:00", "2:00"], ["1:30", "13:30"], ["Thursday"], ["10"], ["sales figures"]]),
    ("formal", "hiya, the printer on floor 3 is bust again!! third time this month. paper jams every 5 pages and it smells like burning. can someone from IT come look today? we've got 200 packs to print for the client by friday. ta, Bex",
     [["floor 3", "third floor", "3rd floor"], ["third time", "3rd time", "three times", "third occurrence", "third instance", "third incident", "third such"], ["5 pages", "five pages"], ["200"], ["Friday"]]),
    ("formal", "yo, heads up the invoice u sent (no. 3381) is wrong. it says 40 hours but we agreed 32, so it should be £1,920 not £2,400. can u fix it and resend by wednesday? otherwise it misses the november pay run. thx, Dee",
     [["3381"], ["40"], ["32"], ["1,920", "1920"], ["Wednesday"]]),
    ("formal", "hi prof, i'm gonna need a bit more time on the essay, i've had flu all week (got a doctor's note). could i hand it in on 7 dec instead of 30 nov? it's the 3,000 word one for module HS204. sorry about this. Kwame",
     [["7 Dec"], ["30 Nov"], ["3,000", "3000"], ["HS204"], ["doctor"]]),
    ("formal", "hey, about the flat on Larch Close, we love it and want to go for it. we can do £1,150 a month and move in on 9 jan. is the landlord ok with a cat? also can we see it again saturday morning with my partner? thanks! Tariq",
     [["Larch Close"], ["1,150", "1150"], ["9 Jan"], ["cat"], ["Saturday"]]),
    ("formal", "morning! just to say the van's booked for the 5th, pick up 8am from the depot on Canal St. it's £74 for the day plus fuel, and they need your licence + a utility bill. need it back by 6pm or they charge another day. Sam",
     [["5th", "5 December", "the 5"], ["8am", "8 am", "8:00", "08:00"], ["Canal St"], ["£74", "74"], ["6pm", "6 pm", "18:00", "6:00"]]),
]

REPLY = [
    "Hi! Are you free for a quick call tomorrow about the venue? Also, what's your budget for the catering? — Mel",
    "Hello, this is Kestrel Garage. Your car failed its MOT on the front brake pads. We can fit new ones today if you approve the cost. Shall we go ahead, and what time will you collect?",
    "Hey, we're trying to fix a date for Gran's 80th. Which weekends in January can you do, and how many of you are coming?",
    "Hi, thanks for your interest in the flat. When would you like to view it, and when would you be looking to move in? Regards, Mia (lettings)",
    "Morning! Can you cover my shift on Saturday? I'd owe you one. If yes, which hours can you do?",
    "Dear parent, Leo has been chosen for the school football team. Matches are on Wednesday afternoons. Can he attend, and can you help with lifts on any dates?",
    "Hi, it's Pavel the builder. I can start your bathroom in the new year. What date suits you, and have you decided on the tiles yet?",
    "Hello! We'd love you to speak at our meetup next month. What topic would you talk about, how long do you need, and what's your fee?",
    "Hey, are you still selling the bike? What's the lowest you'd take, and where can I pick it up?",
    "Hi, I'm organising the team dinner. Any dietary requirements, and do you prefer Thursday or Friday? Also need your +1's name if you're bringing someone.",
    "Hello, this is Dr Osei's surgery. We need to rearrange your appointment on Friday. Which day next week suits you, morning or afternoon?",
    "Hi! Long time. I'm in town next week for work, fancy meeting up? Tell me where and when works for you.",
]


def _user(instr, text):
    return f'{instr}\n\nText:\n"""\n{text}\n"""'


def build():
    out = []

    def add(id_, action, text, gold, tone=None):
        out.append(dict(id=id_, family="share", category=action if not tone else f"rewrite-{tone}", action=action, tone=tone,
                        input=text,
                        calls=[dict(messages=[dict(role="system", content=SYSTEM),
                                              dict(role="user", content=_user(instruction(action, tone), text))],
                                    max_tokens=MAXTOK[action])],
                        gold=gold))
    for i, (text, facts) in enumerate(SUMMARISE):
        add(f"h-sum{i + 1:02d}", "summarise", text, dict(facts=facts))
    for i, (tone, text, facts) in enumerate(REWRITE):
        add(f"h-rew{i + 1:02d}", "rewrite", text, dict(facts=facts), tone)
    for i, text in enumerate(REPLY):
        add(f"h-rep{i + 1:02d}", "reply", text, dict())
    return out
