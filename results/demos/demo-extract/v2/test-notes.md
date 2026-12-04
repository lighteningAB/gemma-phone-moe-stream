# demo-extract (Anything to JSON) round 2 test notes (2026-12-04, a Friday; runs at 22:17-22:49 phone time)

Phone: Android 16, 1260x2800 (360 dp wide), on the charger. Engine service reinstalled from the current build first.
Screenshots are 540 px wide, in this directory. Four fixes were made during the test (see Fixes); runs 1-4a used the
build before the prompt change, runs 4b-8 the build after it.

## Fix made before testing: sample dates

`Samples.kt`: the dentist text and its fake answer now use the next Tuesday that is at least two days away
("Tue 08/12" today), and the parcel email uses today's date ("Expected: Fri 4 Dec"). Both are computed when the app
starts. Checked in fake mode: no flag on either (fake-light-3-done-dentist, fake-light-3-done-parcel). The two recorded
samples (Book club, Order email) keep their fixed text; the comparison panel already labels them "run with today = 25
Nov 2026". The party invite and the café receipt were left as they are (the invite's wrong weekday is the point of the
sample; a receipt is in the past by nature).

## Fake mode (light and dark)

Ran: desk, autorun samples 0, 1, 3, 4, sample 6 and 1 with `--ez compare true`, the sheet (`SheetActivity`, samples 7
and 0) over demo-template, Fields / JSON, Save, the shelf, a theme switch on the desk and on the sheet. No crash or
exception in logcat.

- Desk, both themes: fine (fake-light-1-idle, fake-dark-1-idle-after-switch; the theme switch kept the chosen sample).
- Waiting: type card "Event · Found from a weekday, a date and a time · no model call", then "Filling the event fields ·
  Reading the text · 1 s", field rows as dots that fill as the JSON streams, the source text below (fake-light-2-wait-a,
  -wait-c, fake-light-3-done-bookclub, fake-dark-2-stream).
- Finished: card, yellow highlight and reason on the doubtful date, next-step button, Save / Share / Copy JSON
  (fake-dark-3-done-receipt, fake-light-3-done-dentist, -parcel). JSON view coloured and readable (fake-light-4-json).
- Comparison: "1 field differs. Code checks flag 0 fields on the 26B and 1 field on the E4B", the differing row shaded
  with both values and the E4B's flag, per-model time / tok/s / tokens and the switch time; fake mode labels the pair
  as recorded or as a canned copy (fake-light-5-compare-wait, -done-top, -done, fake-dark-5-compare-canned).
- Shelf: saved rows with type icon, subtitle, time, a warning mark for records with flags, delete (fake-dark-6-shelf);
  "Saved to the shelf" snackbar (fake-dark-4-saved-and-compare). Opening a row shows the record again.
- Sheet over another app: scrim, drag handle, "From Shell · on this phone", the same stages and card
  (fake-dark-7-sheet-wait, fake-dark-7-sheet-done, fake-light-7-sheet-stream, fake-light-7-sheet-done).

Faults found in fake mode:
- Fixed: the Fields / JSON toggle cut its labels to "Fiel" and "JSO" (fake-light-3-done-toggle-cut-before-fix).
- Fixed: in the sheet a wide status chip ("Ready · 12.0 tok/s") pushed the title onto two lines ("Turn into / JSON")
  and the subtitle onto two (fake-dark-7-sheet-compare-before-header-fix).
- Not fixed: the stats line under the card reads "Fields: · 8.0 tok/s · ..." (a stray dot after the label). The
  snackbar is light on the dark theme (Material default). The shelf badge and "Saved" state are fine.

## Real mode

Read = prompt tokens evaluated / prompt tok/s; fill = generated tokens / decode tok/s. Queue wait 0-2 ms in every run.

| # | Input | Type found by | Output correct? | Flags | Wall | Detect | Load | Prompt tok (evaluated) | Generated tok, tok/s | Temp before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | sample 0, party invite (autorun) | rules (event 5, receipt 1) | Yes, all seven fields | 1, correct: "The text says "Thursday 15th January", but Fri 15 Jan 2027 is a Friday." | 34.2 s | none | 0 | 243 (log says 549, see service notes) | 107, 5.12 | 40.0 -> 41.0 C |
| 2 | sample 6, Book club (+ compare) | rules (event 4) | Yes, date 2027-01-10 | 0 | 27.2 s | none | 0 | 197 (141) at 16.1 | 94, 5.14 | 41.0 -> 43.0 C |
| 3 | sample 7, Order email (+ compare) | rules (shipment 5, contact 1) | Yes: no carrier, no tracking number, status ordered. Contents came out as "1 × ceramic pour-over set Kiln & Clay Studio" (the shop name is glued on; the recorded Mac answer did not have it) | 0 | 26.7 s | none | 3.2 s | 193 (193) at 17.0 | 62, 5.31 | 38.0 -> 40.0 C |
| 4a | own receipt with "10% loyalty discount" and "100% recycled paper" (old build) | rules (receipt 5) | Failed: "No usable record. The answer was cut off before the JSON was complete." The 220-token limit was reached before `payment` because the model indented the JSON. The values written so far were right. No crash from the "%" | n/a | 64.6 s | none | 3.5 s | 253 (253) at 17.4 | 220 (limit), 4.74 | 40.0 -> 42.0 C |
| 4b | the same receipt after the fix | rules | Yes: merchant, date 2026-12-03, GBP, four items (2 x inner tube 11.98, brake pads 14.50, labour 22.00, "10% loyalty discount" -4.85), tax 0, total 43.63, "VISA debit ****", "Items add up to 43.63" | 1: "The text says "03/12/26": that could also be Fri 12 Mar 2027. Day and month may be swapped." The ambiguity is real, the year in the message was wrong (should be 12 Mar 2026); fixed afterwards | 31.0 s | none | 0 | 266 (22: the text was still cached from 4a) at 9.2 | 166, 5.88 | 38.0 -> 39.0 C |
| 5 | own event, no year: "hey team - quiz night's back! upstairs at The Wren, 12 March, doors half six, first round 7 sharp. 3 quid a head, teams of up to 6. shout if you're in - Marta" | model (rules: event 1 only) | Date 2027-03-12 right (next 12 March). Title "quiz night", where "The Wren", organiser "Marta", notes "3 quid a head, teams of up to 6". Start 19:00 is the first round; the doors time (18:30) is dropped | 0 | 24.9 s | 5.7 s (answer `event`, 84 of 140 prompt tokens read) | 0 | 214 (105) at 15.9 | 71, 5.75 | 38.0 -> 38.0 C |
| 6 | `ACTION_SEND` text/plain, own business-card text, sheet over demo-template | rules (contact 7) | Yes: name, role "Field Service Lead", company "Tidewater Pumps Ltd.", phone "07700 900152", email, website; address "Not in the text" | 0 | 22.6 s | none | 0 | 169 (113) at 15.0 | 79, 5.32 | 39.0 -> 40.0 C |
| 7 | `ACTION_PROCESS_TEXT`, own parcel text, sheet; theme switched twice during the fill | rules (shipment 8) | Yes: Evri, H01QPA0048812345, out for delivery, expected Fri 4 Dec 2026 ("today"), from "Maple and Finch", contents "Not in the text" | 0 | 21.9 s | none | 0 | 194 (138) at 14.8 | 66, 5.34 | 40.0 -> 40.0 C |
| 8 | sample 6, Book club again with the one-line prompt (+ compare) | rules | Yes, same values as run 2 | 0 | 24.0 s | none | 0 | 210 (154) at 16.1 | 78, 5.41 | 40.0 -> 42.0 C |

No false flags in these runs; the two flags raised on 26B output were both about real ambiguities in the text.

### Comparison with the 4B model: do the recorded differences reproduce on the phone?

| Sample | 26B on the phone | E4B on the phone | Recorded difference reproduced? | E4B flags | Switch | E4B wall | Both |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Book club (run 2, old prompt) | date 2027-01-10 | date 2026-01-10, everything else identical | Yes, exactly | "The text says "Sunday 10th Jan", but Sat 10 Jan 2026 is a Saturday. The text gives no year, and Sat 10 Jan 2026 has passed. The next 10 Jan is Sun 10 Jan 2027." Correct | 4.2 s | 20.8 s (193 tok at 35.3, 94 tok at 8.78) | 48.0 s |
| Order email (run 3, old prompt) | tracking_number "" | tracking_number "5520-7718" | Yes (the difference; both models add the shop name to `contents`, which the recorded answers did not) | "The text calls this the order number, not a tracking number." Correct | 3.7 s | 16.6 s (189 tok at 36.9, 72 tok at 9.59) | 43.4 s |
| Book club (run 8, one-line prompt) | date 2027-01-10 | date 2026-01-10 | Yes | same flag | 4.4 s | 19.4 s (206 tok at 34.1, 78 tok at 8.86) | 43.5 s |

Screens: real-2a-bookclub-switching, real-2b-bookclub-compare, real-3b-order-compare,
real-8-bookclub-compare-one-line-prompt. The Order email comparison was not repeated with the one-line prompt.

### Detect call: how often skipped, and what it costs

- The rules settled the type in 6 of the 7 distinct texts run on the real model (samples and own texts with clear
  cues: invite, book club, order email, receipt, business card, parcel) and in every built-in sample tried in fake
  mode (0, 1, 3, 4, 6, 7). Only the quiz-night text (one date, no weekday, no clock time the rules know) went to the
  model. The rules were right every time they decided.
- With the detect call (run 5): 5.7 s for the call, then a 19.0 s fill that reads 105 of 214 tokens = 24.9 s.
  Without it, texts of similar size took 21.9-27.2 s (runs 2, 6, 7, 8), reading 113-154 tokens. So on the phone the
  detect call costs about 5.7 s and the following fill gets back about 1-3 s of reading: skipping it saves roughly
  3-5 s, not 11 s. Round 1 measured 40.4 s for the invite with detect (11.0 s) and a 2.8 s load; this round 34.2 s
  without detect and without a load.

### Share-in by real intents

`cmd package query-activities` lists `SheetActivity` for both `ACTION_SEND` text/plain and `ACTION_PROCESS_TEXT`
text/plain. Both were started with `am start -a <action> -t text/plain -n .../.SheetActivity --es <extra> '...'` over
demo-template: the sheet appeared over the dimmed caller, started at once and filled (real-6b-send-sheet-done,
real-7a-process-text-dark-mid-fill, real-7c-process-text-done). The log line holds `chars=221` instead of the JSON for
shared text, as designed. The caller label was "From Shell" (adb). Not tested: the system share sheet and the
text-selection menu by touch, and the result of `PROCESS_TEXT` being returned to the caller (the sheet does not
return text).

### Hand-offs

- Calendar (Book club record): Google Calendar opened its new-event sheet with "Book club: Piranesi, 10 January 2027,
  16:00-17:00" (title, date and start right; the end is Calendar's default hour because the text has none). Read from
  the accessibility tree; no screenshot because the calendar behind the sheet shows personal entries. Location and
  notes were not in the visible part of the sheet and were not confirmed. My scroll gesture typed two letters into the
  title; cancelled with "Discard", nothing saved. Back in the app the record was unchanged and the app made no claim
  that anything was added (real-2c-after-calendar-handoff).
- Contact (run 6): Google Contacts opened (`ContactsEditorlite`) but stopped at its own "Choose where to save
  contacts" sheet, which lists the accounts on the phone, as in round 1. Backed out without choosing; nothing saved,
  no screenshot. The pre-filled contact form was again not seen.

### Theme switch mid-fill (run 7)

Dark at 6 s, light at 13 s, during reading and writing. One job in the service log (job 21, `reason=end`), the fields
kept streaming, the record arrived (real-7a, real-7c). A switch on the desk and on a finished sheet in fake mode also
kept the state.

### Fields / JSON toggle and shelf

Toggle switches the card between fields and coloured JSON (fake-light-4-json). Save on a real record: "Saved", and the
shelf lists it first with title, "Sun 10 Jan 2027 · 16:00" and the save time (real-9-shelf); earlier rows and the
round 1 row are kept, the invite row carries its warning mark.

## Fixes (this round)

All in `android/demo-extract/src/main/kotlin/dev/moeflash/demo/extract/`.

1. `Samples.kt`: dentist and parcel dates generated at start-up (see top).
2. `WorkScreen.kt` (`ViewToggle`): segments 88 dp wide with 8 dp padding instead of 76 / 14, so "Fields" and "JSON"
   are whole. Seen fixed on the phone.
3. `SheetActivity.kt`: the engine chip moved to its own line under the sheet title; title and subtitle one line each.
   Seen fixed on the phone.
4. `Extraction.kt`: every fill task now ends with "Write the JSON on one line, without line breaks or indentation.";
   `maxTokens` for receipts 220 -> 300 and recipes 320 -> 400. Reason: run 4a. After the change both models wrote
   one-line JSON (receipt 166 tokens and complete; event 94 -> 78 tokens, 27.2 -> 24.0 s; the Book club difference
   still reproduces). Verified on the phone for receipt, event, contact and shipment; the recipe type was not run.
5. `Extraction.kt` (date check): the "day and month may be swapped" message named the next occurrence of the other
   reading even for a past, fully written date ("03/12/26" -> "Fri 12 Mar 2027"). A past date now keeps its own year
   in the other reading (12 Mar 2026). Built and installed, not re-run on the phone.

## Faults remaining

- Contact hand-off stops at Google Contacts' account chooser on this phone (outside the app).
- "Fields: ·" stray dot in the stats line; light snackbar on the dark theme.
- The event schema has one start time: "doors half six, first round 7" keeps only one of them, with no note.
- The receipt fill is slow even when it works: 166 tokens = 28 s of writing on top of the reading.
- The sample texts outside the two I changed still carry fixed dates (invite: January, RSVP "Sun 10 Jan"; café receipt
  28/11/26). They do not produce "has passed" flags today.

## Kit / service observations (not changed)

- After the cancelled job from the previous app, the next job's log line read `prompt=549/243 tok 12.99 t/s`: more
  tokens "evaluated" than the prompt has, and a prompt speed that does not match the wall time (about 13 s for 243
  tokens). The app's footer showed that figure. Stats after a cancel look wrong.
- The JSON-schema grammar lets the model indent; both models do so by default on the phone, which costs 20-40 % more
  tokens and broke the receipt. Worth a note in the guide or a compact-whitespace grammar option.
- Each comparison leaves the E4B loaded, so the next 26B job pays 3.2-3.5 s of load.

## Not tested

Recipe type on the real model, the "Change" type chips, Stop, Share, Copy JSON, "Share as expense", "Copy tracking
number", deleting from the shelf, typing or pasting into the input slip, the 1400-character cap, rotation, the system
share sheet and the text-selection menu by touch, leaving the app mid-fill, the pre-filled contact form, the
location / notes fields of the calendar form, fix 5 on the phone.
