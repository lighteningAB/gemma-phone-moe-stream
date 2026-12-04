# demo-digest test notes (2026-12-04)

Sample set only. Notification access was not granted and "My notifications" was not opened.

## Fake mode
- `--ez fake true` (25 unsorted, "Sort 25 notifications") and `--ez fake true --ez autorun true`: 4 batches, lines appear one by one, three tiers, reply suggestions with Copy, "Sorted 25 in 1 min 07 s, offline". "Show originals" expands the source notification in place. No crash or exception.
- Faults found and fixed: rows scrolled under the status bar; in dark theme the "Digest" title and the summary headline ("5 need you now, ...") were black on dark.
- Not fixed: a theme switch (configuration change) drops the finished digest and returns to the unsorted list.

## Real mode (26B), sample morning, autorun
Before: MemAvailable 10.73 GB (model unloaded), battery 36.0 C. After: 44.0 C.

- Finished: 4 of 4 batches, 0 failed, 183.3 s wall (app: "Sorted 25 in 3 min 03 s").
- App footer: "1557 tokens read at 16.8 tok/s · 642 written at 5.1 tok/s". Per batch decode 5.30 / 5.18 / 5.01 / 4.97 tok/s (224, 154, 156, 108 tokens); prompt 433, 215 of 415, 200 of 398, 113 of 311 tokens evaluated (the shared system prompt is reused from the cache).
- Result: 3 need you now, 11 for today, 11 can wait; 17 lines; 2 notifications skipped by the model and filed as "left as it came".
- Needs you now: "Ben is running late and needs a seat saved." (reply "Sure, I will save you a seat."), "Your railway ticket payment of £64.20 was declined.", "Design review moved to 15:00 in Room 3."
- Today: "Mum wants a call about Saturday and Lena needs viewing confirmation." (Messages + Mail merged, reply "I will call you soon."), "Parcel delivery requires a signature before 3pm.", "Priya is taking the bins out tonight and wants someone to owe her." (3 chat messages merged), "The boiler technician is coming Thursday morning and Tom is at work.", "Payroll of £2,140.00 received and gym debit scheduled for tomorrow.", "Your parcel was left with neighbor number 12."
- Can wait: rain, rail strike, "Pizza Friday is back and there is a 48-hour coat sale." (two unrelated apps merged), "New podcast episode available and Dad sent a photo." (unrelated, merged), steps, newsletters, plus the two skipped ones.
- Content faults: the two most time-critical notifications, "Dentist in 1 hour" and Dana's request for the Q3 deck before 2pm, were skipped by the model and landed in "Can wait · left as it came" with no reply suggestion. Unrelated senders were merged into one line three times (Mum + Lena, Pizza Friday + coat sale, podcast + Dad's photo); for Mum + Lena the single reply fits only one of them. The other lines are accurate and well worded; no garbled text. Overall the sort is partly useful, not trustworthy for the urgent tier.
- Heat: 36 -> 44 C over the 3-minute run; the chip showed "hot" by the end and decode fell from 5.3 to 5.0 tok/s.

## Second input
Not run. The app has one sample set and the task limits this app to it; a second 3-minute run would have started at 44 C.

## Fixes
- `DigestScreen.kt`: `statusBarsPadding()` moved from the masthead item to the list modifier.
- `MainActivity.kt`: root `Surface(color = background)` so unstyled text follows the theme.

## Not tested
"My notifications" (needs notification access, not granted), the listener, Forget them, Stop, Sort again, Copy, `batch_size` other than 8.
