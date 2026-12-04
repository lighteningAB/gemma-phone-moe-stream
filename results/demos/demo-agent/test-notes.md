# demo-agent (Errand) test notes (2026-12-04, a Friday; runs at 13:12-13:19)

## Fake mode
- `--ez fake true --ez autorun false` (idle) and `--ez fake true` (sample 0): three cards (06:40 alarm, 12:30 alarm, Fri 11 Dec 19:00 event), marked "Rehearsed · not run", then the reply. No crash or exception.
- Fault found and fixed: in dark theme the title "Errand", the quoted request and the reply were black on near-black.
- Not fixed: a theme switch (configuration change) drops the whole run and returns to the idle screen (fake-light-3b-after-theme-switch.png). The header subtitle is cut ("... no ne...") at this width. The fake plan reports "10 tokens" for a three-step plan (fake engine counting, cosmetic).

## Real mode (26B)
Before run 1: MemAvailable 10.71 GB (model unloaded first), battery 36.0 C. Run 2: 4.70 GB with the 26B loaded, 38.0 C. Run 3: 40.0 C.

| Run | Request | Plan: prompt tok (tok/s), decode tok (tok/s) | Reply: prompt evaluated/total, decode tok (tok/s) | Wall |
| --- | --- | --- | --- | --- |
| 1 | sample 0 (alarm, dentist, dinner), rehearse | 269 (18.7), 80 (5.78), load 3.4 s | 193/458, 25 (4.69) | 51.0 s submit to reply (31.7 s to the cards) |
| 2 | own request, `rehearse false` | 241/271 (18.6), 60 (5.74) | 148/415, 25 (5.40) | 24 s to the cards; reply 13.7 s after the last tap |
| 3 | sample 2 (pasta timer + note), rehearse | 230/260 (18.5), 33 (5.88) | 107/363, 28 (4.92) | 33.1 s submit to reply |

- Plans parsed in all three runs (schema with `anyOf` converted to a grammar without error).
- Run 1 plan: `{"steps":[{"tool":"alarm","time":"06:40","label":"Wake up"},{"tool":"alarm","time":"12:30","label":"call the dentist"},{"tool":"event","title":"dinner with Sam","date":"2026-12-04","time":"19:00","minutes":60,"place":"Dishoom"}]}`. Cards show the two alarms as "Tomorrow, Sat 5 Dec" (correct at 13:15). "Friday" was resolved to today, Fri 4 Dec 19:00 (still in the future at run time); the README and the fake answer expect next Friday (11 Dec). Ambiguous rather than wrong, but it differs from the documented expectation.
- Run 1 reply: "I have set your alarms and scheduled your dinner event. You still need to confirm these actions as they were only rehearsed." First sentence is false for a rehearsal.
- Run 2 request: "Put lunch with the design team on the calendar next Wednesday at 1pm for an hour at the canteen, and save a note that the projector needs a new cable." Plan: event "Lunch with the design team", 2026-12-09 (correct: next Wednesday), 13:00, 60 min, place "canteen"; note "The projector needs a new cable." Correct.
- Run 2 card tap: "Add to calendar" opened Google Calendar (`com.google.android.calendar`). Calendar showed its own "switch account" dialog instead of the event form, so the pre-filled event screen was not seen. Backed out with Back twice without confirming; nothing saved. No screenshot kept (the Calendar screens show account and calendar content). The card then read "Opened in Calendar · save it there". "Save note" worked ("Saved in Errand").
- Run 2 reply: "I've saved your note and created the lunch event. You just need to tap Save on the calendar screen to finish." Useful and accurate to what the app knows.
- Run 3 plan: timer 11 min "Pasta's on", note "we're out of parmesan". Reply: "I've set your 11-minute pasta timer and noted that you're out of parmesan. No further action is needed." Wrong for a rehearsal (nothing was set).
- Fault found and fixed: after the reply finished the list did not scroll to the end; the last lines of the reply and its stats row stayed hidden behind the input bar (real-1-done.png, real-2-done.png; real-2b-done-scrolled.png is after a manual scroll; real-3-done.png is after the fix).
- Decode 4.7-5.9 tok/s, battery rose 36 -> 40 C over three runs.

## Fixes
- `MainActivity.kt`: root `Surface(color = background)` so unstyled text follows the theme in dark mode.
- `Ui.kt`: added `replyGen.phase, planGen.phase` to the keys of the auto-scroll `LaunchedEffect`, so the list scrolls once more when a generation ends.

## Not tested
Alarm, timer, SMS, email and map hand-offs (only the calendar card was tapped; an alarm or timer intent may set it without a confirmation screen). The pre-filled calendar form. Typing with the keyboard. Stop. Samples 1 and 3. Skip.
