# demo-extract (Anything to JSON) test notes (2026-12-04)

## Fake mode
- `--ez fake true` (desk: samples, input, type chips, "Turn into JSON") and `--ez fake true --ez autorun true` (party invite: Detect type -> Event, Fill the fields, typed card with the date flagged). Card / JSON toggle, Save ("Saved to the shelf") and the shelf screen work. Light and dark readable; nothing under the system bars. No crash or exception. No fixes needed.
- Minor faults: the Card / JSON toggle draws as two overlapping blobs; the shelf row subtitle is cut ("... saved 4 Dec,"); the date warning reads "The text says Thursday or Sunday, but Fri 15 Jan 2027 is a Friday" because the check also picks up the weekday of the RSVP date ("Sun 10 Jan"); a theme switch recreates the activity and the autorun runs again.

## Real mode (26B)
Run 1, main scenario (`--ez autorun true`, party invite, auto-detect). Before: MemAvailable 10.82 GB (model unloaded), battery 41.0 C.
- Finished, 40.4 s wall including a 2.8 s model load. Detect: 182-token prompt at 17.1 tok/s, answer `event` (1 token), 11.0 s. Fill: 92 of 243 prompt tokens evaluated (cache reuse works), 107 tokens at 5.35 tok/s.
- Output: `{"title": "Maya's 30th", "date": "2027-01-15", "start_time": "19:00", "end_time": "22:30", "location": "The Glasshouse, 2 Quay St, top floor", "organizer": "Tom", "notes": "Dress code: something sparkly; ask for the Rivera table"}`. All fields correct against the invite; the app flagged the date (the invite says Thursday, 15 Jan 2027 is a Friday), 1 field to check.

Run 2, own text by `text_b64`, auto-detect. MemAvailable 4.70 GB (26B loaded), battery 41.0 C at start, 43.0 C at the end.
- Text: "met at the print fair!! / Ingrid Solberg - senior colour technician / Nordlys Print Works AS / ingrid.solberg@nordlysprint.example  /  mob 07700 900461 / Unit 7, Harbour Yard, Leith EH6 6QQ / (she said call after 10, never before)".
- Finished, about 30 s wall. Detect: `contact`, 7.1 s (112 of 168 prompt tokens evaluated). Fill: 38 of 175 evaluated, 102 tokens at 5.47 tok/s.
- Output: name "Ingrid Solberg", job_title "senior colour technician", company "Nordlys Print Works AS", phone "07700 900461", email "ingrid.solberg@nordlysprint.example", website "", address "Unit 7, Harbour Yard, Leith EH6 6QQ". All correct, "Matches the text", website shown as "Not in the text". The "call after 10" remark is dropped (the contact type has no notes field).
- Hand-off: "Add contact" opened Google Contacts (`com.google.android.contacts`, ContactsEditorlite), which first showed "Choose where to save contacts" with the accounts on the phone. Backed out with Back without choosing; nothing saved. No screenshot kept (the sheet lists account addresses), so the pre-filled contact form was not seen.
- No errors, no garbled text.

## Fixes
None.

## Not tested
Calendar hand-off (Google Calendar asks to switch account first, see demo-agent), receipt / shipment / recipe types, the forced-type chips, share-in (`ACTION_SEND`), typing in the input box, Share, Copy JSON, deleting from the shelf, the 1400-character cap.
