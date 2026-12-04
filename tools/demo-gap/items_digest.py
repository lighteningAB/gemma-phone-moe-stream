"""demo-digest items: a batch of 8 notifications -> tier per notification (now / today / later).

System prompt, schema, user-prompt layout and token limit (60 + 40 per notification = 380) are copied from
android/demo-digest/.../Digest.kt. The clock for every batch is Wednesday 14:20. All people, shops and banks are invented.

Each notification: (time, app, title, text, gold tier[, also accepted tier]). The gold follows the tier definitions
in the system prompt: "now" = a person waiting for an answer, a money problem, something starting within the hour;
"today" = should be dealt with today; "later" = promotions, newsletters, routine updates, receipts. Where two tiers
are defensible the second is listed and counted as right in the lenient score only.
"""

NOW_LINE = "Wednesday 14:20"
SYSTEM = ("You sort a person's phone notifications into a short digest. Tiers: \"now\" = needs them within the hour "
          "(a person waiting for an answer, a money problem, something starting soon); \"today\" = should be dealt "
          "with today; \"later\" = can wait (promotions, newsletters, routine updates, receipts). Merge notifications "
          "from the same conversation, or of the same kind, into one item. Answer as JSON: {\"items\": [{\"ids\": "
          "[notification numbers], \"tier\": \"now\" or \"today\" or \"later\", \"line\": one plain sentence of at most "
          "14 words, \"reply\": a short reply they could send, or \"\"}]}. Write a reply only when a person asked them "
          "something. Use every number exactly once. Order items from most to least urgent. Plain text, no emoji.")
SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "minItems": 1, "maxItems": 8, "items": {
    "type": "object", "properties": {
        "ids": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "integer"}},
        "tier": {"type": "string", "enum": ["now", "today", "later"]},
        "line": {"type": "string", "maxLength": 140},
        "reply": {"type": "string", "maxLength": 120}},
    "required": ["ids", "tier", "line", "reply"], "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}

N, T, L = "now", "today", "later"

BATCHES = [
    [("14:12", "Messages", "Mum", "Are you picking Dad up from the station or am I? His train gets in at 3.", N),
     ("13:50", "Northwind Bank", "Card declined", "Your card was declined at TESCO EXPRESS for £23.10. Tap to review.", N),
     ("12:05", "Mail", "Lena Fischer", "Can you confirm the Saturday viewing by tonight? 11:00 works for us.", T),
     ("11:30", "ShopRight", "Flash sale!", "LAST CHANCE: 40% off everything ends in 1 hour. Don't miss out!", L),
     ("10:02", "Parcelpoint", "Delivered", "Your parcel was left in your safe place: porch.", L),
     ("09:15", "Calendar", "Design review", "Today 16:30 to 17:15 · Room 3", T),
     ("08:40", "Northwind Bank", "Statement ready", "Your November statement is ready to view.", L),
     ("13:58", "Photos", "Memories", "See your photos from this week 3 years ago.", L)],

    [("14:15", "Slate", "Dana Okafor", "Prod checkout is throwing 500s, can you look right now?", N),
     ("14:01", "Calendar", "1:1 with Rafael in 15 minutes", "14:30 · Meeting room B", N),
     ("13:20", "Slate", "#random", "Jo: anyone seen the new coffee machine? it has oat milk", L),
     ("12:44", "Mail", "HR Team", "Reminder: submit your timesheet by 18:00 today.", T),
     ("11:10", "News", "Markets", "Shares close higher as rate fears ease.", L),
     ("10:30", "Mail", "Cloudhost", "Receipt for your payment of $12.00.", L),
     ("09:55", "Slate", "Marta", "No rush, but could you review my PR sometime this week?", L, T),
     ("14:05", "Fitband", "Move!", "You have been sitting for 50 minutes. Time to stretch.", L)],

    [("14:18", "Ride", "Your driver is arriving", "Imran in a grey Prius is 2 minutes away.", N),
     ("14:02", "Messages", "Ben", "running 10 min late, save me a seat?", N),
     ("13:15", "Mail", "Airline", "Check-in is now open for your flight tomorrow at 07:10.", T),
     ("12:20", "Chat", "Flat 4B", "Priya: who used the last of the milk", L),
     ("12:22", "Chat", "Flat 4B", "Tom: not me", L),
     ("11:48", "Lingo", "Daily streak", "Keep your 41 day streak alive! 5 minutes is all it takes.", L),
     ("10:10", "Northwind Bank", "Money in", "You received £1,950.00 from ACME PAYROLL.", L),
     ("09:00", "Weather", "Rain from 17:00", "Heavy showers this evening. Take an umbrella.", L, T)],

    [("14:10", "Phone", "Missed call", "Hillside Nursery (2 missed calls)", N),
     ("14:11", "Voicemail", "New voicemail", "Hillside Nursery, 0:42", N),
     ("13:30", "Messages", "Sofia", "Do you still want my old bike? Need to know by tomorrow, someone else asked.", T),
     ("13:02", "Foodly", "Hungry?", "Free delivery on orders over £15 this afternoon only.", L),
     ("11:59", "Mail", "Council Tax", "Your direct debit of £142.00 will be taken on 1 December.", L),
     ("11:20", "Calendar", "Dentist tomorrow", "Tomorrow 09:10 · Elm Street Dental", T, L),
     ("10:45", "Streamly", "New episode", "Season 3, episode 4 of The Harbour is now available.", L),
     ("09:30", "Mail", "Newsletter", "The Weekly Bake: five ways with autumn apples.", L)],

    [("14:16", "Northwind Bank", "Unusual activity", "We blocked a £480.00 payment to ELECTROMART ONLINE. Was this you? Reply in the app.", N),
     ("13:57", "Messages", "Chris", "We're ordering pizza now, what do you want? Sending the order in 5.", N),
     ("13:10", "Mail", "Landlord", "The gas safety engineer needs access on Friday. Please confirm a time slot today if you can.", T),
     ("12:31", "Parcelpoint", "Out for delivery", "Arriving today 16:00 to 18:00. A signature is needed.", T),
     ("12:00", "ShopRight", "Order confirmed", "Thanks! Order 55120 will ship in 2 to 3 days.", L),
     ("11:11", "Social", "Kai liked your photo", "", L),
     ("10:01", "Mail", "Gym", "Your membership renews on 1 January. No action needed.", L),
     ("08:15", "News", "Sport", "United sign striker on a five-year deal.", L)],

    [("14:19", "Home", "Smoke alarm", "Kitchen smoke alarm is sounding.", N),
     ("14:00", "Calendar", "Stand-up", "Tomorrow 09:30 · Video call", L, T),
     ("13:42", "Messages", "Dad", "Photo: look at the size of this marrow!", L),
     ("13:05", "Mail", "School Office", "Trip consent form for Friday must be returned by 9am tomorrow.", T),
     ("12:12", "Northwind Bank", "Low balance", "Your current account is overdrawn by £12.40. Fees apply from tomorrow.", N, T),
     ("11:40", "Home", "Robot vacuum", "Cleaning finished. Dustbin is full.", L),
     ("10:25", "Mail", "Bookshop", "Your pre-order ships next month.", L),
     ("09:05", "Podcasts", "New episode", "Long Story Short: episode 212.", L)],

    [("14:08", "Skyways", "Gate change", "Flight SW418 to Dublin now boards at gate B22, boarding closes 14:55.", N),
     ("14:03", "Messages", "Aisha", "I'm at arrivals, where are you parked?", N),
     ("13:30", "Mail", "Hotel Meridian", "Your booking for tonight is confirmed. Check-in from 15:00.", T, L),
     ("12:50", "Skyways", "Earn double miles", "Book by Sunday and earn double miles on European routes.", L),
     ("12:02", "Mail", "Expenses", "Your claim #4471 was approved and will be paid on Friday.", L),
     ("11:25", "Slate", "Dana Okafor", "Can you send the slides before you land? Client wants them by 6pm.", T),
     ("10:40", "Maps", "Rate your visit", "How was Terminal 2 Coffee?", L),
     ("09:20", "News", "Travel", "Rail fares to rise 4% in March.", L)],

    [("14:17", "Messages", "Unknown number", "Hi it's Karen from next door. Your car alarm has been going off for 10 minutes!", N),
     ("13:48", "Mail", "Power Co", "Your bill of £86.20 is due in 14 days.", L),
     ("13:33", "Chat", "Book Club", "Imogen: I vote for the long one", L),
     ("13:35", "Chat", "Book Club", "Raj: please no", L),
     ("13:01", "Messages", "Tess", "Are we still on for dinner tonight? I need to book the table by 5.", T, N),
     ("12:15", "Updates", "System update", "A software update is ready to install.", L),
     ("11:05", "Mail", "Charity Run", "Thank you for your donation of £10.", L),
     ("10:10", "Calendar", "Pay nursery invoice", "Due today", T)],

    [("14:14", "Medisafe", "Time for your dose", "Amoxicillin 500 mg: 14:15", N),
     ("13:59", "Messages", "Olu", "Quick one: is it 12 or 14 people for the minibus? Booking it now.", N),
     ("13:12", "Mail", "Pharmacy", "Your repeat prescription is ready to collect. We close at 18:00.", T),
     ("12:27", "Fitband", "Weekly report", "You averaged 7,812 steps last week.", L),
     ("11:53", "Mail", "Insurance", "Your policy documents are attached. Keep them for your records.", L),
     ("11:30", "Social", "3 new followers", "", L),
     ("10:48", "ShopRight", "Back in stock", "The item on your wishlist is back in stock.", L),
     ("09:42", "Calendar", "Mum's birthday", "Tomorrow, all day", T)],

    [("14:13", "Slate", "Rafael", "Client is on the line asking for the contract number, do you have it?", N),
     ("14:09", "Mail", "PayFast", "Payment failed: we could not renew your domain. It expires today at 23:59.", N, T),
     ("13:25", "Slate", "#general", "Office closed on 28 December, enjoy the break.", L),
     ("12:58", "Mail", "Recruiter", "Loved your profile! Are you open to new roles?", L),
     ("12:18", "Calendar", "Quarterly review", "Today 17:00 · Boardroom", T),
     ("11:44", "Mail", "Travel desk", "Please approve your train tickets by end of day or the fare is released.", T),
     ("10:31", "News", "Tech", "New phones announced at autumn event.", L),
     ("09:10", "Mail", "Newsletter", "Your Wednesday briefing: five things to know.", L)],

    [("14:06", "Doorbell", "Someone is at the door", "Front door: person detected, pressed the bell.", N),
     ("13:54", "Messages", "Jules", "Can I borrow your drill at the weekend?", L, T),
     ("13:21", "Mail", "Vet", "Milo's vaccination is due. Book an appointment this month.", L),
     ("12:40", "Messages", "Sam", "Boiler man says he can come at 4 today instead of Thursday. OK? He needs an answer by 3.", N),
     ("12:01", "Grocer", "Your order is on the way", "Arriving between 15:00 and 16:00.", T, N),
     ("11:16", "Grocer", "Substitution", "Oat milk was replaced with soya milk.", L),
     ("10:20", "Social", "Event near you", "Winter market this Saturday.", L),
     ("09:33", "Mail", "Receipt", "Your receipt from Corner Bakery: £6.40.", L)],

    [("14:11", "Calendar", "Interview: Northwind", "14:45 · Video call. Link in the invite.", N),
     ("13:40", "Mail", "Northwind Recruiting", "Please bring photo ID to your interview today.", N, T),
     ("13:18", "Messages", "Mum", "Good luck today love xx", L),
     ("12:36", "Jobs", "12 new jobs for you", "Product designer roles near you.", L),
     ("12:09", "Mail", "Library", "2 books are due back tomorrow. Renew online to avoid a fine.", T),
     ("11:27", "Northwind Bank", "Direct debit tomorrow", "£45.00 to Riverside Gym will leave your account tomorrow.", L, T),
     ("10:52", "Music", "Your weekly mix", "New songs picked for you.", L),
     ("09:47", "Mail", "Survey", "Tell us how we did and win a £50 voucher.", L)],

    [("14:04", "Messages", "Nadia", "I'm locked out, are you home?? Standing outside in the rain", N),
     ("13:52", "Home", "Front door", "Front door unlocked by Sam at 13:52.", L),
     ("13:15", "Mail", "Broadband", "Planned maintenance tonight 01:00 to 03:00. Service may drop.", L),
     ("12:45", "Calendar", "Parents' evening", "Today 18:20 · Oakfield School, Room 6", T),
     ("12:10", "Messages", "Coach Dan", "Training is cancelled tonight, pitch is waterlogged.", T, L),
     ("11:34", "ShopRight", "Price drop", "An item in your basket is now £5 cheaper.", L),
     ("10:57", "Mail", "Tax Office", "Your self-assessment return is due by 31 January.", L),
     ("10:02", "Chat", "Family", "Aunt May: lovely to see you all on Sunday!", L)],

    [("14:15", "Parking", "Session ending", "Your parking at Mill Lane expires in 10 minutes. Extend now?", N),
     ("14:02", "Northwind Bank", "Payment received", "£30.00 from J PATEL. Ref: dinner.", L),
     ("13:29", "Messages", "Priya", "Which train are you getting tonight? I'll meet you at the station.", T),
     ("12:55", "Mail", "Garage", "Your car is ready for collection. We close at 17:30 today.", T),
     ("12:13", "Mail", "Car Insurance", "Renewal quote: £412. Your cover ends in 21 days.", L),
     ("11:49", "Games", "Energy full", "Your energy is full! Come back and play.", L),
     ("10:38", "News", "Local", "Roadworks on Mill Lane until Friday.", L),
     ("09:16", "Mail", "Newsletter", "This week in design: type trends.", L)],

    [("14:07", "Mail", "Dr. Osei's Surgery", "Dr Osei can call you at 14:40 today instead of Friday. Reply YES in the next 15 minutes to take the slot.", N),
     ("13:45", "Messages", "Tom", "lol did you see the match last night", L),
     ("13:11", "Mail", "Energy Co", "Please submit a meter reading today to get an accurate bill.", T),
     ("12:39", "Calendar", "Yoga", "Today 18:15 · Community hall", T),
     ("12:04", "Mail", "Bank Rewards", "You have earned 120 points this month.", L),
     ("11:32", "Streamly", "Leaving soon", "3 films on your list leave at the end of the month.", L),
     ("10:49", "Mail", "ShopRight", "URGENT: your basket is about to expire! Complete your order now.", L),
     ("09:58", "Social", "Birthday", "It's Kai's birthday today. Wish him well!", T, L)],

    [("14:18", "Slate", "Marta", "Are you joining? We're all in the 2pm call waiting for you.", N),
     ("14:00", "Calendar", "Budget sync", "Started 20 minutes ago · Video call", N),
     ("13:36", "Mail", "Finance", "Invoices for November must be approved by noon tomorrow.", T),
     ("13:02", "Slate", "#design", "Lee shared a file: moodboard-v3.pdf", L),
     ("12:26", "Mail", "IT Helpdesk", "Your password expires in 9 days.", L),
     ("11:58", "Mail", "Canteen", "Thursday is curry day!", L),
     ("11:03", "Slate", "Rafael", "When you get a sec today, can you send me last week's numbers?", T),
     ("10:14", "Mail", "Conference", "Early bird tickets end on 15 December.", L)],

    [("14:01", "Messages", "Babysitter Ana", "Really sorry, I can't make tonight any more. Can you find someone else?", N, T),
     ("13:47", "Tickets", "Tonight: The Night Herons", "Doors 19:30 at The Lexington. Your tickets are in the app.", T),
     ("13:20", "Mail", "Restaurant", "Reminder: your table for 2 is booked tonight at 18:15.", T),
     ("12:42", "Social", "Tagged", "Jo tagged you in a photo.", L),
     ("12:08", "Northwind Bank", "Card payment", "You paid £4.20 at CORNER BAKERY.", L),
     ("11:36", "Mail", "Tickets", "Rate your last event and help other fans.", L),
     ("10:59", "Messages", "Dan", "Free on Sunday for a kickabout?", L, T),
     ("10:07", "Weather", "Frost tonight", "Temperatures falling to -2 °C overnight.", L, T)],

    [("14:16", "Chat", "Lift share", "Mo: I'm outside your office now, hazards on, can't wait long", N),
     ("13:55", "Mail", "Client: Harlow & Co", "We need the signed NDA back by close of business today to proceed.", T),
     ("13:31", "Slate", "#announcements", "Fire drill tomorrow at 11:00.", L, T),
     ("12:49", "Mail", "Printer", "Toner is low on Floor 2 printer.", L),
     ("12:17", "Calendar", "Lunch with Noor", "Thursday 12:30 · Padella", L),
     ("11:45", "Mail", "Legal", "Updated terms of service take effect 1 January.", L),
     ("11:08", "Mail", "Cloudhost", "ALERT: disk usage on server web-2 is at 97%.", N, T),
     ("10:22", "Slate", "Jo", "happy friday eve eve", L)],

    [("14:12", "Messages", "Sister", "Mum's had a fall, we're at A&E. Call me when you see this.", N),
     ("13:44", "Chat", "Family", "Uncle Rob: photo", L),
     ("13:09", "Mail", "Florist", "Your order will be delivered on Friday.", L),
     ("12:33", "Messages", "Neighbour Karen", "Your recycling bin blew over, I put it back.", L),
     ("12:06", "Mail", "Water Co", "Supply interruption in your street today 15:00 to 17:00.", T),
     ("11:28", "Calendar", "Call plumber", "Today", T),
     ("10:55", "Coupons", "2 for 1", "Two for one on cinema tickets every Wednesday.", L),
     ("10:13", "Mail", "Alumni", "Winter newsletter and reunion dates.", L)],

    [("14:10", "Northwind Bank", "Approve payment?", "Approve £1,200.00 to H&M LETTINGS in the app. This request expires in 5 minutes.", N),
     ("13:58", "Messages", "Letting agent", "Just sent the deposit request, can you approve it now so we can hold the flat?", N),
     ("13:22", "Mail", "Letting agent", "Tenancy agreement attached. Please sign by Friday.", L, T),
     ("12:47", "Mail", "Removals", "Quote for 5 December: £340. Valid for 7 days.", L),
     ("12:11", "Messages", "Dad", "Do you need the van on the 5th? I have to tell work today.", T),
     ("11:39", "Broadband", "Welcome", "Your new router will arrive in 3 to 5 days.", L),
     ("11:02", "Social", "Marketplace", "Someone is interested in your sofa listing.", L, T),
     ("10:26", "News", "Property", "House prices flat for third month.", L)],

    [("14:05", "Calendar", "School pickup", "14:45 · Oakfield Primary, early finish today", N),
     ("13:50", "Messages", "Other parent Hana", "Could you grab Leo too today? I'm stuck at work. Need to tell the school before 2:30.", N),
     ("13:14", "Mail", "School Office", "Christmas fair on 12 December. Volunteers wanted.", L),
     ("12:52", "Mail", "School Office", "Lunch account balance is low: £1.20. Top up before tomorrow.", T),
     ("12:19", "Kids TV", "New", "New episodes of Space Pups.", L),
     ("11:41", "Messages", "Swim Club", "Reminder: no lesson next week.", L),
     ("11:06", "Mail", "Photos Ltd", "School photos are ready to order. 10% off this week.", L),
     ("10:30", "Mail", "Dentist", "Please confirm Leo's appointment tomorrow at 16:00 by replying C.", T)],

    [("14:19", "Messages", "Rafael", "Presenting in 5 and the clicker's dead, do you have the spare?", N),
     ("14:00", "Mail", "Events", "Your badge for tomorrow's summit is attached. Doors open 08:30.", T),
     ("13:38", "Slate", "#summit", "Dana: run-through at 16:00 in the main hall, speakers please attend", T),
     ("13:03", "Mail", "Hotel", "Rate your stay and get 500 points.", L),
     ("12:29", "Slate", "#summit", "Lee: lanyards have arrived", L),
     ("11:51", "Mail", "Catering", "Final numbers needed by 17:00 today.", T),
     ("11:13", "Mail", "Sponsor", "Monthly partner newsletter.", L),
     ("10:37", "Fitband", "Goal reached", "You hit 10,000 steps yesterday.", L)],

    [("14:02", "Mail", "Northwind Bank", "Your new card has been dispatched and will arrive in 3 to 5 working days.", L),
     ("13:56", "Messages", "Eli", "Train's cancelled. Can you pick me up from Reading at 3? Otherwise I'm stuck till 6.", N),
     ("13:28", "Rail", "Disruption", "Delays of up to 60 minutes on the Western line this afternoon.", T, L),
     ("12:54", "Mail", "Rail", "Claim compensation for your delayed journey last week.", L),
     ("12:21", "Messages", "Gran", "Thank you for the card dear.", L),
     ("11:47", "Calendar", "Boiler service", "Today 16:00 to 18:00 · Engineer visit, someone must be in", T),
     ("11:10", "Coupons", "Ends tonight", "£10 off your next shop over £60. Ends at midnight.", L),
     ("10:34", "Mail", "Charity", "Our winter appeal: can you help?", L)],

    [("14:14", "Messages", "Estate agent Mia", "The seller will accept if you confirm in the next half hour, another buyer is waiting. Yes or no?", N),
     ("13:43", "Mail", "Solicitor", "Please send your ID documents today so we can open the file.", T),
     ("13:07", "Mail", "Mortgage Co", "Your agreement in principle is valid for 60 days.", L),
     ("12:35", "Property", "New listings", "5 new homes match your search.", L),
     ("12:00", "Messages", "Partner", "what do you fancy for dinner", T, L),
     ("11:24", "Mail", "Survey Co", "Booking confirmation: survey on Tuesday 1 December.", L),
     ("10:46", "Northwind Bank", "Savings", "Interest of £3.12 was added to your savings.", L),
     ("10:09", "News", "Money", "Rates held at 4%.", L)],

    [("14:17", "Phone", "Missed call", "Dr Patel (surgery)", N, T),
     ("14:17", "Messages", "Surgery", "We tried to call about your test results. Please ring back before 15:00 today.", N),
     ("13:26", "Health", "Sleep", "You slept 6 h 12 min last night.", L),
     ("12:58", "Mail", "Pharmacy", "20% off vitamins this week.", L),
     ("12:23", "Calendar", "Blood test", "Friday 08:20 · Health centre", L),
     ("11:50", "Messages", "Work wife Jen", "Lunch tomorrow? I need to book it today.", T),
     ("11:15", "Mail", "Gym", "Class timetable changes from Monday.", L),
     ("10:41", "Social", "Reel", "A reel you may like.", L)],

    [("14:09", "Slate", "On-call bot", "PAGE: payments API error rate 12%. You are primary on-call. Acknowledge within 10 minutes.", N),
     ("13:53", "Slate", "On-call bot", "Resolved: staging deploy failed (auto-recovered).", L),
     ("13:17", "Mail", "Git", "[repo] CI passed on main.", L),
     ("12:43", "Mail", "Git", "Marta requested your review on #482. Release cut is at 17:00.", T),
     ("12:07", "Slate", "#eng", "Lee: lunch and learn slides are up", L),
     ("11:35", "Calendar", "Release go/no-go", "Today 16:45 · Video call", T),
     ("10:58", "Mail", "Cloudhost", "Your invoice for October is available.", L),
     ("10:21", "Mail", "Security", "Complete your annual security training by 31 December.", L)],

    [("14:13", "Messages", "Courier", "Driver outside with a parcel needing a signature. Will leave in 3 minutes.", N),
     ("13:49", "Parcelpoint", "Delivery tomorrow", "Your parcel from Okabe Cameras arrives tomorrow.", L),
     ("13:16", "ShopRight", "Return received", "We received your return. Refund in 3 to 5 days.", L),
     ("12:41", "Mail", "Okabe Cameras", "How did we do? Review your purchase.", L),
     ("12:05", "Messages", "Sam", "Can you transfer your half of the rent today? Landlord takes it tomorrow morning.", T),
     ("11:33", "Northwind Bank", "Spending summary", "You spent £212 on groceries in November.", L),
     ("10:56", "Calendar", "Bin day", "Tomorrow morning: recycling", T, L),
     ("10:19", "Mail", "Newsletter", "Photo tips: shooting in low light.", L)],

    [("14:03", "Messages", "Teacher Ms Adeyemi", "Leo isn't feeling well and is in the office. Can someone collect him as soon as possible?", N),
     ("13:41", "Mail", "After-school club", "Club is cancelled today, please collect at 15:15.", T, N),
     ("13:04", "Mail", "PTA", "Bake sale rota for next term.", L),
     ("12:37", "Messages", "Partner", "I can do pickup if you're stuck, let me know in the next 10 mins before my meeting", N),
     ("12:02", "Calendar", "Football kit", "Tomorrow: Leo needs kit", T),
     ("11:29", "Kids App", "Reading", "Leo read for 20 minutes yesterday.", L),
     ("10:53", "Mail", "Uniform shop", "Winter coats now in stock.", L),
     ("10:15", "Social", "Group", "New post in Oakfield Parents.", L)],

    [("14:11", "Auction", "Outbid!", "You have been outbid on 'Vintage lamp'. Auction ends in 12 minutes.", N, L),
     ("13:58", "Northwind Bank", "Standing order failed", "Your £650.00 rent payment to H&M LETTINGS failed: insufficient funds.", N),
     ("13:23", "Messages", "Jo", "can you send me that recipe when you get a chance", L, T),
     ("12:48", "Mail", "Letting agent", "Rent is due today. Late fees apply from tomorrow.", T, N),
     ("12:14", "Auction", "Watching", "An item you are watching ends tomorrow.", L),
     ("11:38", "Mail", "Lottery", "Results are in. Check your ticket.", L),
     ("11:01", "Coupons", "Wednesday deals", "Up to 50% off homeware.", L),
     ("10:24", "Podcasts", "New", "The Money Hour: budgeting for winter.", L)],

    [("14:06", "Messages", "Vet reception", "Milo is ready to go home after his op. We need a yes on the pain meds (£38) before 14:30 to dispense them.", N),
     ("13:39", "Mail", "Pet Insurance", "Claim form attached. Submit within 90 days.", L),
     ("13:01", "Calendar", "Collect Milo", "Today 15:30 · Vet", T),
     ("12:34", "PetPantry", "Reorder?", "Running low on dog food? Reorder in one tap.", L),
     ("12:00", "Messages", "Dog walker Ash", "Is Milo OK for walks next week or still resting? No rush.", L, T),
     ("11:26", "Mail", "Kennels", "Christmas boarding: confirm your booking by Friday.", L, T),
     ("10:50", "Social", "Milo's photo", "12 people liked your photo.", L),
     ("10:12", "News", "Pets", "Dog-friendly beaches list updated.", L)],

    [("14:15", "Messages", "Dan", "I'm at the bar, what are you drinking? Ordering now", N),
     ("13:51", "Tickets", "Kick-off 15:00", "Your seat: Block 12, Row F. Gates close 14:50.", N),
     ("13:19", "Transit", "Station busy", "Expect queues at Stadium station before and after the match.", L, T),
     ("12:46", "Messages", "Work: Dana", "Can you look at the deck tonight? Need comments by 9am tomorrow.", T),
     ("12:10", "Sport", "Line-ups", "Starting eleven announced.", L),
     ("11:37", "Bets", "Boost", "Price boost on today's match. 18+", L),
     ("11:00", "Mail", "Fan club", "Membership renewal opens in January.", L),
     ("10:23", "Weather", "Dry", "Dry and cold this afternoon.", L)],

    [("14:08", "Messages", "Flatmate Priya", "Water is coming through the bathroom ceiling!! Do you have the landlord's emergency number?", N),
     ("13:46", "Chat", "Flat 4B", "Tom: who's in tonight?", L, T),
     ("13:12", "Mail", "Landlord", "Annual inspection on 10 December between 10:00 and 12:00.", L),
     ("12:38", "Mail", "Energy Co", "Your tariff ends on 31 December. See your options.", L),
     ("12:03", "Northwind Bank", "Bill split", "Tom requested £18.50 for 'internet'.", T, L),
     ("11:30", "Grocer", "Slots", "Christmas delivery slots open on Monday.", L),
     ("10:54", "Mail", "Contents Insurance", "Your policy renews automatically on 2 January.", L),
     ("10:17", "Streamly", "Continue watching", "Pick up where you left off.", L)],

    [("14:12", "Calendar", "Driving test", "15:10 · Test centre, Mill Road. Bring your licence.", N),
     ("13:57", "Messages", "Instructor Bev", "I'm outside for your warm-up lesson, ready when you are.", N),
     ("13:24", "Mail", "Licensing", "Your theory test certificate expires in 6 months.", L),
     ("12:49", "Messages", "Mum", "Ring me after and tell me how it went!", T, L),
     ("12:15", "Car Share", "Offer", "£10 credit when you refer a friend.", L),
     ("11:42", "Mail", "Insurance", "Learner cover ends tonight at midnight. Renew to stay insured.", T),
     ("11:05", "Social", "Memory", "On this day 2 years ago.", L),
     ("10:28", "News", "Motoring", "Fuel prices dip again.", L)],

    [("14:04", "Mail", "Editor (Hannah)", "We go to print at 15:00. I need your OK on the final proof before then, attached.", N),
     ("13:42", "Mail", "Editor (Hannah)", "Also, can you send a bio and headshot by Friday?", L, T),
     ("13:08", "Messages", "Agent", "Call me today about the festival offer? They want an answer tomorrow.", T),
     ("12:32", "Mail", "Royalties", "Your statement for Q3 is available.", L),
     ("12:01", "Social", "Mention", "A reader mentioned you in a post.", L),
     ("11:27", "Mail", "Bookshop", "Signed copies event: date to be confirmed.", L),
     ("10:51", "Writing App", "Streak", "You wrote 0 words today. Keep your streak!", L),
     ("10:14", "Mail", "Newsletter", "Publishing news round-up.", L)],

    [("14:16", "Northwind Bank", "Is this you?", "Sign-in attempt from a new device in Lagos. If this wasn't you, secure your account now.", N),
     ("13:54", "Mail", "Northwind Bank", "Try our new budgeting tools.", L),
     ("13:21", "Mail", "Streamly", "Your payment method was declined. Update it within 7 days to keep watching.", L, T),
     ("12:45", "Messages", "Chris", "Did you get the tickets for Saturday? They sell out fast, need to know today.", T),
     ("12:12", "Mail", "Tickets", "Presale for The Night Herons starts Friday 10:00.", L),
     ("11:36", "Mail", "Passport Office", "Your application needs a new photo. Upload one within 5 days.", L, T),
     ("10:59", "Calendar", "Renew car tax", "Due today", T),
     ("10:22", "Maps", "Timeline", "Your October timeline is ready.", L)],

    [("14:10", "Messages", "Caterer Lou", "Van's broken down, I'll be an hour late for the 3pm set-up. Is that OK or shall I send someone else? Need to know now.", N),
     ("13:48", "Mail", "Venue", "Reminder: access for tonight's event from 15:00. Out by 23:00.", T),
     ("13:15", "Messages", "DJ Mo", "What time is my soundcheck tonight?", T, N),
     ("12:40", "Mail", "Balloons R Us", "Thanks for your order! Leave us a review.", L),
     ("12:04", "Messages", "Aunt May", "Can't wait for tonight! Is there parking?", T),
     ("11:31", "Mail", "Print shop", "Your banners are ready to collect. Open until 17:00.", T),
     ("10:55", "Coupons", "Party supplies", "15% off next order.", L),
     ("10:18", "Social", "RSVP", "3 more people are going to your event.", L)],
]


def user_prompt(batch):
    lines = [f"It is {NOW_LINE}. Notifications:"]
    for i, n in enumerate(batch):
        s = f"{i + 1}. {n[0]} {n[1]}"
        if n[2].strip():
            s += " · " + n[2][:60]
        if n[3].strip():
            s += ": " + n[3][:140]
        lines.append(s)
    return "\n".join(lines)


def build():
    out = []
    for b, batch in enumerate(BATCHES):
        assert len(batch) == 8, b
        out.append(dict(id=f"d{b + 1:02d}", family="digest", category="batch", input=user_prompt(batch),
                        calls=[dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=user_prompt(batch))],
                                    max_tokens=60 + 40 * len(batch), json_schema=SCHEMA)],
                        gold=dict(tiers=[n[4] for n in batch], alt=[n[5] if len(n) > 5 else None for n in batch])))
    return out
