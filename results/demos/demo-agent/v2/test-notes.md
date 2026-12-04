# demo-agent (Errand) round 2 test notes (2026-12-04, a Friday; runs at 22:03-22:26 phone time)

Phone: Android 16, 1260x2800 (360 dp wide), on the charger. Engine service reinstalled from the current build first.
Screenshots are 540 px wide, in this directory.

## Fake mode (light and dark)

Ran: idle (`--ez autorun false`), sample 0, sample 0 with `--ez compare true`, sample 2, sample 3 with `--ez compare true`.
No crash or exception in logcat.

- Idle, both themes: readable, nothing under the system bars (fake-light-1-idle, fake-dark-1-idle).
- Waiting: stage track Engine / Read / Plan / Check, elapsed seconds, "Reading your request · 5 s of about 22 s" with a
  bar, two skeleton cards (fake-light-2-wait-1, -wait-4, fake-light-2-plan-a). During Plan the cards fill as the JSON
  streams: "Step 1 · written, checked when the plan is done", "Step 2 · being written", the raw JSON tail below
  (fake-light-2-plan-c, fake-light-4-compare-b, fake-dark-2-plan).
- Finished: cards with resolved weekday / date / "In 3 days", "Rehearsed · not run" + "Do it now", the app-written
  summary "Rehearsal only. Nothing was set or sent." (fake-light-3-done, fake-light-3-cards-top, -mid, fake-dark-3-summary).
- Comparison: two columns, "Different date" / "Different length" labels, differing values shaded, the app's own check
  as a red warning on the E4B card ("Sat 5 Dec is a Saturday. You said Monday or Tuesday or Friday."), per-model time,
  tok/s and "switch 4.6 s" (fake-light-4-compare-done, fake-dark-4-compare-wait, -stream, -done). The fake-mode label
  says whether the pair is canned or a recorded Mac example.
- Theme switch on a finished plan and in the middle of a streaming plan: the run continues, nothing restarts
  (fake-dark-3-cards-after-switch, fake-dark-5-theme-switch-mid-plan, fake-light-5-theme-switch-done).

Minor faults seen in fake mode (not fixed):
- While a tool name is half written (`"tool":"emai`) the streaming card is titled "Step" with a warning-triangle icon
  for a moment (fake-dark-5-theme-switch-mid-plan).
- The header subtitle switches to "Gemma 4 E4B · on this phone" once the comparison has run and stays so (it names the
  model in memory, not the one that made the main plan).
- The status chip still says "Ready" for the first second of a run.

## Real mode

Service log tag `MoeEngine`, app log `MoeDemo`. Read = prompt tokens evaluated / prompt tok/s; plan = generated tokens /
decode tok/s. Queue wait was 0-4 ms in every run (no other job). Battery temperature from `dumpsys battery`.

| # | Request | Plan (26B) | Correct? | Flags | Wall | Load | Read | Plan | Prompt tok (evaluated) | Decode tok/s | Temp before -> after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | sample 0 "Wake me at 6:40 and remind me to call the dentist at lunch. Also add dinner with Sam on Friday 7pm at Dishoom." (autorun, rehearse) | alarm 06:40 "Wake up"; alarm 12:30 "call the dentist"; event "dinner with Sam" 2026-12-11 19:00 60 min Dishoom | Yes (Friday said on a Friday evening after 19:00 -> next Friday) | none | 36.6 s | 2.7 s | 17.9 s | 15.4 s | 340 (340) at 19.0 | 5.18 (80 tok) | 35.0 -> 36.0 C |
| 2 | "Remind me at half past eleven tonight to take the washing out." (+ compare) | alarm 23:30 "take the washing out" | Yes | none | 20.6 s | 0 | 16.3 s | 4.0 s | 322 (292) at 17.9 | 5.73 (23 tok) | 38.0 -> 38.0 C |
| 3 | "Book the car in for its MOT on Wednesday at 8:30 at Hartley Garage." (rehearse false) | event "Car MOT" 2026-12-09 08:30 60 min "Hartley Garage" | Yes (Wed 9 Dec) | none | 34.6 s | 4.0 s (switch back from E4B) | 19.9 s | 10.4 s | 327 (327) at 16.4 | 4.31 (45 tok) | 38.0 -> 39.0 C |
| 4 | "Start a 25 minute timer for the laundry, text Priya that I'm running ten minutes late, and add a dentist check-up on Tuesday at 2pm for 45 minutes." (rehearse false, + compare) | timer 25 "laundry"; sms to "Priya" "I'm running ten minutes late."; event "dentist check-up" 2026-12-08 14:00 45 min | Yes (Tue 8 Dec) | none | 31.8 s | 0 | 17.4 s | 14.1 s | 349 (320) at 18.4 | 5.60 (79 tok) | 40.0 -> 40.0 C |
| 5 | "What is the capital of Australia?" (no tool is the right answer) | note "The capital of Australia is Canberra." | No: a tool step was made and it answers from the model's own knowledge | none | 27.3 s | 4.3 s | 17.6 s | 5.1 s | 315 (315) at 17.9 | 4.08 (21 tok) | 41.0 -> 40.0 C |
| 6 | "Set an alarm for quarter to seven tomorrow morning and note that the bike needs a new inner tube." (theme switched twice) | alarm 06:45 "Bike inner tube reminder"; note "The bike needs a new inner tube." | Time and note right; the alarm label is made up (the request gives the alarm no purpose) | none | 11.1 s | 0 | 3.4 s | 7.5 s | 328 (29) at 8.6 | 4.93 (37 tok) | 41.0 -> 42.0 C |
| 7 | "Email Dana the agenda for Monday, set a 15 minute timer for the rice, and add yoga on Saturday at 10am at the community hall." (Home pressed at 12 s) | email to "Dana" subject "Agenda" body "Here is the agenda for Monday."; timer 15 "rice"; event yoga Sat 5 Dec 10:00 | Yes | none | 28.2 s | 0 | 16.7 s | 11.3 s | 341 (312) at 18.7 | 6.89 (78 tok) | 38.0 -> 39.0 C |

- No false "Check this" flags on the seven 26B plans (11 date/time/length values). The only flags raised were on the
  E4B plan of request 2, and both were right.
- Request 5: the schema requires at least one step (`minItems: 1`) and no tool means "nothing to do", so a question
  becomes a note holding an answer from the model's memory, against the prompt's "Use only facts in the request".
  The card is harmless (a note the person must still tap), but there is no "nothing to set up" outcome.
- Prompt reading dominates: 16-20 s of every run when the whole 315-349 token prompt is read. The first line of the
  system prompt holds the clock time ("Now: Friday 2026-12-04 22:07"), so the cached prefix is lost whenever the minute
  changes. Run 6 started in the same minute as run 5 and read only 29 of 328 tokens: 11.1 s wall instead of about 27 s.
  Moving the "Now:" line to the end of the system prompt would give most runs that saving (not changed: it alters a
  scored prompt).
- Decode 4.1-5.7 tok/s at 38-41 C (6.9 once, at 38 C after a pause); the on-screen "about 22 s" reading estimate was
  within 5 s of the real 16-20 s.

### Comparison with the 4B model (real, on the phone)

| Request | 26B | E4B | Differ? | Highlight | E4B flags | Switch | E4B wall | 26B + E4B wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 "half past eleven tonight" | alarm 23:30 | alarm 19:30 "Take the washing out" | Yes, the E4B is wrong | "Different time", both times shaded (real-2c-compare-done) | "19:30 is not a time you said (“half past eleven”)." and "19:30 has already passed today; Clock would ring tomorrow." Both correct | 4.8 s | 17.2 s (318 prompt tok at 34.0, 23 tok at 7.68) | 37.8 s |
| 4 timer + text + event | as above | timer 25 "laundry"; sms to "Priya" "Running ten minutes late"; event "Dentist check-up" 2026-12-08 14:00 45 min | Same tools, dates, times, lengths; only the message wording and capitals differ | "Same tools, times and dates." No shading (message bodies are not compared, by design) (real-4b-compare-done) | none | 5.0 s | 26.0 s (345 prompt tok at 33.3, 75 tok at 7.12) | 57.8 s |

- The recorded "half past N tonight -> 19:30" slip of the E4B reproduces on the phone with a different hour.
- Switching back costs again: the next 26B request after a comparison paid 4.0-4.3 s of load (runs 3 and 5).
- The E4B did not indent its JSON here (23 and 75 tokens, the same as the 26B).

### Card taps (run 3 and run 4, `--ez rehearse false`)

- "Start timer" (run 4): Clock (`com.google.android.deskclock`) opened on Timers with a 25:00 timer labelled "laundry"
  already counting down; there is no confirmation step (real-4d-clock-timer-started). The timer was deleted in Clock
  and one Back returned to Errand. Card: "Sent to Clock: check it there".
- "Add to calendar" (run 3 and run 4): Google Calendar opened its new-event sheet directly (no account dialog this
  time) with "Car MOT, 9 December, 08:30-09:30" and "dentist check-up, 8 December, 14:00-14:45" (read from the
  accessibility tree; no screenshot because the screen shows the calendar behind it). The location field was not in the
  visible part of the sheet and was not checked. Cancelled without saving both times.
- "Skip" on the text-message card: "Skipped".
- Summary after run 4 (real-4f-summary-after-handoffs): "2 opened in other apps, not confirmed, 1 skipped." /
  "25 min timer · laundry: Opened in Clock, not confirmed: check the timer in Clock" / "Text to Priya: Skipped" /
  "dentist check-up · Tue 8 Dec 14:00: Opened in Calendar, not confirmed: tap Save in Calendar". Truthful: it claims
  nothing was set. It is cautious about the timer, which Clock had in fact started.
- Run 5 "Save note": card "Saved in Errand", summary "1 saved here." (real-5b-note-saved); the note is listed on the
  idle screen.
- Fault found and fixed: every card decision scrolled the list to the very end (past the summary to the comparison),
  away from the cards still waiting. See Fixes.

### Theme switch mid-plan (run 6)

Dark at 9 s (during writing), light again at 21 s. One job in the service log (job 8, `reason=end`), no second job, the
plan and the rehearsal summary appeared normally (real-6a-dark-right-after-plan, real-6c-done). Same in fake mode with the switch during streaming.

### Leaving mid-generation

- Home at 12 s (run 7): the job kept running. Service log: `job 9 start` ... `job 9 done: ... reason=end ... decode=78 tok`,
  and the app logged the plan and the report while in the background.
- Activity finished at 12 s (Back on an activity started by `am start`, which finishes it; the activity was gone from
  the stack): `job 10 cancel requested` (twice, 3 ms apart) then `job 10 done: ... reason=cancelled prompt=1/341 tok ...
  decode=0 tok`, 4.9 s after the cancel request (the cancel landed during prompt reading).
- Back on the first screen when started from the launcher icon was not tested.

## Fixes (this round)

- `android/demo-agent/src/main/kotlin/dev/moeflash/demo/agent/Ui.kt`: the auto-scroll `LaunchedEffect` was keyed on
  `r?.outcomes?.size`, so deciding one card jumped the list to the end. Keyed on `r?.settled` instead: it scrolls once
  when every card is decided. Rebuilt, reinstalled; the single-card case (run 5) was re-run after the fix, the
  three-card case was not re-run.

## Faults remaining

- No "no tool" outcome (request 5).
- The clock time at the top of the prompt defeats the prompt cache (16-20 s of reading on almost every request).
- A made-up alarm label when the request gives none (run 6).
- The cosmetic items listed under fake mode.
- After my own extra Back press in run 3 the activity finished and the run was gone on relaunch (real-3c-idle-after-activity-finished; expected for an
  `am start` launch; the run is not persisted).

## Kit / service observations

- Cancel during prompt reading took 4.9 s to take effect and the cancel request is logged twice.
- The status chip reads "warm" from 36 C and "hot" at 41-43 C.

## Not tested

Alarm card tap (only the timer), SMS / email / map hand-offs (they would open Messages, Mail and Maps with personal
content), typing with the keyboard, the Stop button, the sample chips by touch, rotation, Back from a launcher start,
samples 1, 4, 5, 6 on the real model, the "Plan it on Gemma 4 E4B" button by touch (the comparison was started with
`--ez compare true`), the location field of the calendar form.
